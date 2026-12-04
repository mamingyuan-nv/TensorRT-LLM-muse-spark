# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rejection sampling of a decode step's verify rows from the ranks' vocabulary shards.

The built-in verify of a non-greedy decode step all-gathers the LM head's ``[rows, shard]``
BF16 shards into ``[rows, vocab]``, applies the soft cap (FP32), computes every row's target
distribution with the fused sampler (``fused_compute_probs_from_logits``) and runs flashinfer's
``chain_speculative_sampling`` on it and on the slot-indexed draft distributions. Under top-k
(``1 <= k <= MAX_TOP_K``, no top-p, no min-p) a row's target distribution is zero outside its
``k`` largest soft-capped logits (ties included), and every value those kernels derive from
the row depends only on those elements: ``ShardedVerify`` computes the same tokens and counts
from each rank's own shard.

* ``select`` (every rank, one CTA per row): the shard's ``k`` largest BF16 logits by an
  order-preserving key, ties included, in index order, and the largest key below them,
  published into every rank's copy of a multicast exchange buffer (``ShardedVerifyWorkspace``).
* ``verify`` (every rank, one CTA per request, redundantly): the request's rows from the eight
  shards' candidates -- soft cap, row max, ``w = __expf(scaled - max)``, the ``k``-th largest
  ``w``, the kept mass with the fused sampler's per-thread fold order and cub reductions, the
  probabilities -- then the chain kernel's acceptance draws, residual reductions, uniform and
  deterministic scan on the kept elements. Bitwise the built-in tokens and counts, by
  construction (``_sharded_verify/sharded_verify.cu`` documents the argument) and by test.

Rows without top-k / top-p / min-p (the served traffic: T = 1, top_k 0) take the full-vocabulary path
(``fold`` + ``full_verify``): the fused sampler's per-thread online-softmax folds run across the ranks in
order (each rank continues the previous rank's (max, sum) of every (row, thread) over its own shard; the last
rank block-reduces them and publishes each row's max and total mass), and the chain kernel's residual block sums,
running sum, uniform and crossing scan are rebuilt from per-rank group sums of the rejected row, the crossing
chunk's values sent by the ranks that hold it. Bitwise the built-in tokens and counts as well.

A row is flagged when it cannot be served exactly (a shard with more than ``CAPACITY``
elements at or above its cut, a kept set above ``KEPT_MAX``, a tie of the weight across a
shard's cut, sampling parameters outside the supported set, a CUDA-graph padding request);
``status`` counts them.

The library is CUDA C++ built from ``_sharded_verify/`` with ``torch.utils.cpp_extension``
(no ``--use_fast_math``), one extension per device architecture and source version, as the
head sampler's library is built.
"""

from __future__ import annotations

import functools
import hashlib
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

from tensorrt_llm.mapping import Mapping

from .head_sampler import POLL_TIMEOUT_S, arch_target, cap_constants

SOURCE_DIR = Path(__file__).resolve().parent / "_sharded_verify"
SOURCES = ("sharded_verify.cu",)
NVCC_FLAGS = ("-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo")
LIBRARY_NAME = "musespark_open_sharded_verify"

#: Candidates one rank publishes per row (``kCap``).
CAPACITY = 128
#: Largest top-k served (``kMaxTopK``).
MAX_TOP_K = 64
#: Largest kept set per row (``kKeptMax``).
KEPT_MAX = 256
#: Most verify rows per request.
MAX_ROWS_PER_REQUEST = 8
#: Fewest verify rows of a call: the built-in target distribution runs several CTAs per row
#: up to 32 rows (``kSmallBatchSplitMaxRows``), which this path does not reproduce.
MIN_ROWS = 33
#: The target kernel's block size: 1024 threads up to 128 rows, 512 above.
WIDE_BLOCK_MAX_ROWS = 128
#: Status words: flagged requests, padding requests, poll timeouts, filtered rows on the full path.
STATUS_WORDS = 4
#: Requests per call the full-vocabulary exchange holds (``MUSESPARK_OPEN_TEP8_SHARDED_VERIFY_MAX_REQUESTS``).
FULL_MAX_REQUESTS = 64
DEBUG_REQUEST_WORDS = 16

_LOCK = threading.Lock()
_LOADED: Optional[str] = None


@functools.lru_cache(maxsize=None)
def source_digest() -> str:
    """12 hex digits of SHA-256 over the library's sources and ``NVCC_FLAGS``."""
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    digest.update("\0".join(NVCC_FLAGS).encode())
    return digest.hexdigest()[:12]


def library_name(target: str) -> str:
    return f"{LIBRARY_NAME}_sm{target}_{source_digest()}"


def load_library(verbose: bool = False) -> str:
    """Build (if needed) and load the library once per process; returns its path."""
    global _LOADED
    with _LOCK:
        if _LOADED is None:
            from torch.utils.cpp_extension import load

            target = arch_target()
            path = load(
                name=library_name(target),
                sources=[str(SOURCE_DIR / SOURCES[0])],
                extra_cuda_cflags=list(NVCC_FLAGS)
                + [f"-gencode=arch=compute_{target},code=sm_{target}"],
                is_python_module=False,
                verbose=verbose,
            )
            _LOADED = str(path) if path else library_name(target)
        return _LOADED


def block_words() -> int:
    return int(torch.ops.musespark_open_sharded_verify.block_words())


def probs_block(rows: int) -> int:
    """The built-in target kernel's threads per row for a call of ``rows`` rows."""
    return 1024 if rows <= WIDE_BLOCK_MAX_ROWS else 512


def exchange_words(ranks: int, max_rows: int) -> int:
    return ranks * max_rows * block_words()


def full_words(max_rows: int, max_requests: int) -> int:
    return int(torch.ops.musespark_open_sharded_verify.full_words(max_rows, max_requests))


def total_words(ranks: int, max_rows: int, max_requests: int) -> int:
    """The top-k blocks, then the full-vocabulary regions (at word ``exchange_words``)."""
    return exchange_words(ranks, max_rows) + full_words(max_rows, max_requests)


class LocalExchange:
    """Plain exchange buffers on one device (tests): one copy per simulated rank; ``select`` calls of every
    rank write copy 0 (the top-k path reads copy 0), the full path publishes into every copy."""

    def __init__(self, ranks: int, max_rows: int, device: torch.device, max_requests: int = FULL_MAX_REQUESTS):
        load_library()
        self.ranks = ranks
        self.max_rows = max_rows
        self.max_requests = max_requests
        self.base = exchange_words(ranks, max_rows)
        words = total_words(ranks, max_rows, max_requests)
        self.copies = [torch.full((words,), -1, dtype=torch.int32, device=device) for _ in range(ranks)]
        self.buffer = self.copies[0]
        self.ticket = torch.zeros(1, dtype=torch.int32, device=device)

    @property
    def copy_ptr(self) -> int:
        return self.buffer.data_ptr()

    @property
    def publish_ptrs(self) -> Tuple[int, int]:
        return self.buffer.data_ptr(), 0

    def copy_of(self, rank: int) -> int:
        return self.copies[rank].data_ptr()

    def next_of(self, rank: int) -> int:
        return self.copies[rank + 1].data_ptr() if rank + 1 < self.ranks else 0

    def publish_of(self, rank: int) -> list:
        return [c.data_ptr() for c in self.copies]


class ShardedVerifyWorkspace:
    """The exchange buffer of one tensor-parallel group: a multicast buffer, every rank's copy
    filled with the sentinel; ``select`` stores through the multicast address, ``verify`` reads
    and resets this rank's copy. Construction is collective and succeeds or raises on every rank.
    """

    def __init__(self, mapping: Mapping, max_rows: int, max_requests: int = FULL_MAX_REQUESTS):
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )

        self.ranks = mapping.tp_size
        self.rank = mapping.tp_rank
        self.max_rows = max_rows
        self.max_requests = max_requests
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        comm = _get_mnnvl_workspace_comm(mapping)
        error: Optional[BaseException] = None
        try:
            if torch.cuda.get_device_capability(self.device) != (10, 3):
                raise RuntimeError("the sharded verify runs on SM103 only")
            load_library()
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            raise RuntimeError(
                "[musespark_open] sharded_verify: the library failed to load on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error
        try:
            self.base = exchange_words(self.ranks, max_rows)
            words = total_words(self.ranks, max_rows, max_requests)
            self._buffer = _make_mnnvl_mcast_buffer(comm, words * 4, mapping, mapping.is_multi_node())
            self.copy = self._buffer.get_uc_buffer(self.rank, (words,), torch.int32, 0)
            self._mc = self._buffer.get_mc_buffer((words,), torch.int32, 0)
            self._next = (
                self._buffer.get_uc_buffer(self.rank + 1, (words,), torch.int32, 0)
                if self.rank + 1 < self.ranks
                else None
            )
            self.words = words
            with torch.cuda.device(self.device):
                self.copy.fill_(-1)
                self.status = torch.zeros(STATUS_WORDS, dtype=torch.int32, device=self.device)
                self.ticket = torch.zeros(1, dtype=torch.int32, device=self.device)
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            raise RuntimeError(
                "[musespark_open] sharded_verify: workspace failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error

    @property
    def copy_ptr(self) -> int:
        return self.copy.data_ptr()

    @property
    def publish_ptrs(self) -> Tuple[int, int]:
        return self._mc.data_ptr(), 0

    def nbytes(self) -> int:
        return self.words * 4

    def copy_of(self, rank: int) -> int:
        return self.copy.data_ptr()

    def next_of(self, rank: int) -> int:
        return self._next.data_ptr() if self._next is not None else 0

    def publish_of(self, rank: int) -> list:
        return [self._mc.data_ptr()]


def select(
    exchange,
    rank: int,
    local: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    rows_per_request: int,
    vocab: int,
    slot_ids: Optional[torch.Tensor] = None,
    dummy_slot: int = 0,
    pdl: bool = False,
    force_counter: Optional[torch.Tensor] = None,
) -> None:
    """This rank's candidates of every row of ``local`` (``[rows, shard]`` BF16), published. ``force_counter``
    (the forced acceptance's int64 draw counter) is bumped once, as ``_apply_force_accepted_tokens`` does."""
    p0, p1 = exchange.publish_ptrs
    torch.ops.musespark_open_sharded_verify.select(
        local,
        top_ks,
        top_ps,
        min_ps,
        slot_ids,
        int(dummy_slot),
        int(rank),
        int(rows_per_request),
        int(exchange.max_rows),
        int(vocab),
        p0,
        p1,
        force_counter,
        bool(pdl),
    )


#: Forced-acceptance modes of ``verify``: none, a fixed count, a fixed count plus a pool draw.
FORCE_NONE, FORCE_FIXED, FORCE_FRACTIONAL = 0, 1, 2


def verify(
    exchange,
    rows_per_request: int,
    vocab: int,
    multiplier: float,
    soft_cap: float,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    slot_ids: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    status: torch.Tensor,
    dummy_slot: int = 0,
    debug: Optional[dict] = None,
    pdl: bool = False,
    force: Tuple[int, int, int, float] = (FORCE_NONE, 0, 0, 0.0),
    force_pool: Optional[torch.Tensor] = None,
    force_counter: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(accepted_tokens [B, K + 1] int32, emitted + 1 [B] int32, accepted_token_num [B] int32)``,
    as ``rejection_sampling_one_model`` (and the chain kernel's accepted count) return them. With ``force``
    ``(mode, base_total, max_total, frac)`` not FORCE_NONE, positions 1..K hold the drafts and the counts are
    ``_apply_force_accepted_tokens``' (the pool draw at the counter ``select`` bumped)."""
    requests = int(draft_tokens.shape[0])
    rows = requests * rows_per_request
    m, inv, cap = cap_constants(multiplier, soft_cap)
    dev = draft_tokens.device
    out = torch.empty((requests, rows_per_request), dtype=torch.int32, device=dev)
    accepted = torch.empty(requests, dtype=torch.int32, device=dev)
    emitted = torch.empty(requests, dtype=torch.int32, device=dev)
    d = debug if debug is not None else {}
    torch.ops.musespark_open_sharded_verify.verify(
        int(exchange.copy_ptr),
        int(exchange.ranks),
        int(exchange.max_rows),
        int(rows_per_request),
        int(vocab),
        probs_block(rows),
        m,
        inv,
        cap,
        temperatures,
        top_ks,
        draft_tokens,
        draft_probs,
        slot_ids,
        int(dummy_slot),
        seed,
        offset,
        out,
        accepted,
        emitted,
        status,
        int(POLL_TIMEOUT_S * 1000),
        d.get("kept_idx"),
        d.get("kept_p"),
        d.get("kept_count"),
        d.get("request"),
        int(force[0]),
        int(force[1]),
        int(force[2]),
        float(force[3]),
        force_pool,
        force_counter,
        bool(pdl),
    )
    return out, emitted, accepted


def fold(
    exchange,
    rank: int,
    local: torch.Tensor,
    temperatures: torch.Tensor,
    draft_tokens: torch.Tensor,
    rows_per_request: int,
    multiplier: float,
    soft_cap: float,
    status: torch.Tensor,
    pdl: bool = False,
) -> None:
    """The full path's first kernel: rank ``rank``'s leg of every (row, thread) online-softmax fold, handed on
    to the next rank; the last rank publishes every row's (max, total) and each holder its draft-token logits."""
    m, inv, cap = cap_constants(multiplier, soft_cap)
    torch.ops.musespark_open_sharded_verify.fold(
        local,
        temperatures,
        draft_tokens,
        int(rank),
        int(exchange.ranks),
        int(rows_per_request),
        int(exchange.max_rows),
        int(exchange.max_requests),
        int(exchange.base),
        m,
        inv,
        cap,
        int(exchange.copy_of(rank)),
        int(exchange.next_of(rank)),
        exchange.publish_of(rank),
        status,
        int(POLL_TIMEOUT_S * 1000),
        None,
        bool(pdl),
    )


def full_verify(
    exchange,
    rank: int,
    local: torch.Tensor,
    rows_per_request: int,
    vocab: int,
    multiplier: float,
    soft_cap: float,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    slot_ids: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    status: torch.Tensor,
    debug: Optional[dict] = None,
    pdl: bool = False,
    force: Tuple[int, int, int, float] = (FORCE_NONE, 0, 0, 0.0),
    force_pool: Optional[torch.Tensor] = None,
    force_counter: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The full path's second kernel: ``verify``'s outputs for rows without filters. With the fractional forced
    acceptance the counter is read at the start of every CTA and advanced by the last one (``exchange.ticket``)."""
    m, inv, cap = cap_constants(multiplier, soft_cap)
    requests = int(draft_tokens.shape[0])
    dev = draft_tokens.device
    out = torch.empty((requests, rows_per_request), dtype=torch.int32, device=dev)
    accepted = torch.empty(requests, dtype=torch.int32, device=dev)
    emitted = torch.empty(requests, dtype=torch.int32, device=dev)
    d = debug if debug is not None else {}
    torch.ops.musespark_open_sharded_verify.full_verify(
        local,
        int(rank),
        int(exchange.ranks),
        int(rows_per_request),
        int(exchange.max_rows),
        int(exchange.max_requests),
        int(exchange.base),
        int(vocab),
        m,
        inv,
        cap,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        draft_tokens,
        draft_probs,
        slot_ids,
        seed,
        offset,
        int(exchange.copy_of(rank)),
        exchange.publish_of(rank),
        out,
        accepted,
        emitted,
        status,
        int(POLL_TIMEOUT_S * 1000),
        d.get("request"),
        int(force[0]),
        int(force[1]),
        int(force[2]),
        float(force[3]),
        force_pool,
        force_counter,
        exchange.ticket,
        bool(pdl),
    )
    return out, emitted, accepted


def debug_buffers(requests: int, rows_per_request: int, device: torch.device) -> dict:
    rows = requests * rows_per_request
    return {
        "kept_idx": torch.full((rows, KEPT_MAX), -1, dtype=torch.int32, device=device),
        "kept_p": torch.zeros((rows, KEPT_MAX), dtype=torch.float32, device=device),
        "kept_count": torch.zeros(rows, dtype=torch.int32, device=device),
        "request": torch.zeros((requests, DEBUG_REQUEST_WORDS), dtype=torch.float32, device=device),
    }
