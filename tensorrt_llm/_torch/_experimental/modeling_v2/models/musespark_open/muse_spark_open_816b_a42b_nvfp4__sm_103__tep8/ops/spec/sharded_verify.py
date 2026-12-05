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

A request with a filter on any of its rows (top-k, top-p or min-p, as the fused sampler tests them) is served on
the device from its whole rows, on every rank, after ``full_verify`` (``full_verify``'s ``fallback``): ``fold``
stores such a request's rows of the shard into this rank's peer-readable staging rows; ``filtered_probs`` (one CTA
per row, the built-in's block) gathers each row from the ranks' staging rows, applies the soft cap into the FP32 row
and runs the shipped fused sampler body on it (the built-in ``fused_compute_probs_from_logits`` row); the chain
kernel of ``_sharded_verify/filtered_chain.cu`` (flashinfer's ``ChainSpeculativeSampling`` on the slot's draft row,
built with flashinfer's own JIT flags) writes that request's tokens and counts over ``full_verify``'s. Requests
without a filter leave both kernels at once. The step's path does not depend on its sampling parameters, so a CUDA
graph captured with any parameters serves any other.

A call of at most ``SPLIT_MAX_ROWS`` (32) rows has another built-in target distribution: the fused sampler's multi-CTA
family, which reduces each row in eight contiguous slices of ``vocab / 8`` elements (one 512-thread CTA each) and merges
the eight slice states in slice order. With eight ranks and ``vocab = 8 * shard`` slice ``s`` is rank ``s``'s shard, so
at such row counts (eight ranks only) ``fold`` computes this rank's slice state as the built-in does on the capped row
and publishes it (no rank waits for another), ``full_verify`` merges the eight states in rank order and continues
unchanged, and the fallback runs the shipped multi-CTA kernels (``_sharded_verify/fusedSamplingMultiCta.cuh``) on the
gathered rows. Which family a call takes depends only on its row count, as the built-in launcher decides.

A row of the top-k path is flagged when it cannot be served exactly (a shard with more than ``CAPACITY``
elements at or above its cut, a kept set above ``KEPT_MAX``, a tie of the weight across a
shard's cut, sampling parameters outside the supported set, a CUDA-graph padding request);
``status`` counts them.

The library is CUDA C++ built from ``_sharded_verify/sharded_verify.cu`` (with the fused sampler's headers of
``_head_sampler/``) with ``torch.utils.cpp_extension`` (no ``--use_fast_math``: the sampler library's flags), one
extension per device architecture and source version, as the head sampler's library is built; the chain kernel
of the filtered requests through flashinfer's JIT spec (the flags of flashinfer's own sampling module).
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
#: Headers of ``_sharded_verify/`` the library includes.
HEADERS = ("fusedSamplingMultiCta.cuh",)
#: The fused sampler's headers ``sharded_verify.cu`` includes (``filtered_probs``).
SAMPLER_DIR = Path(__file__).resolve().parent / "_head_sampler"
SAMPLER_HEADERS = ("fusedSamplingKernels.h", "fusedSamplingKernelsInternal.h", "fusedSamplingKernelsCommon.cuh")
NVCC_FLAGS = ("-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo")
LIBRARY_NAME = "musespark_open_sharded_verify"
#: The filtered requests' chain kernel, built through flashinfer's JIT spec.
CHAIN_SOURCE = "filtered_chain.cu"
CHAIN_NAME = "musespark_open_sv_filtered_chain"

#: Candidates one rank publishes per row (``kCap``).
CAPACITY = 128
#: Largest top-k served (``kMaxTopK``).
MAX_TOP_K = 64
#: Largest kept set per row (``kKeptMax``).
KEPT_MAX = 256
#: Most verify rows per request.
MAX_ROWS_PER_REQUEST = 8
#: Fewest verify rows of a call the target head hands to the sharded verify by default: the calls of the built-in
#: target distribution's single-CTA family (more than ``SPLIT_MAX_ROWS`` rows).
MIN_ROWS = 33
#: Most verify rows of a call the built-in target distribution runs several CTAs per row for
#: (``kSmallBatchSplitMaxRows``, over a vocabulary of at least ``kSmallBatchSplitMinVocab``); the full path reproduces
#: that family at such row counts with eight ranks (``SPLIT_RANKS``).
SPLIT_MAX_ROWS = 32
SPLIT_MIN_VOCAB = 65536
SPLIT_RANKS = 8
#: The target kernel's block size: 1024 threads up to 128 rows, 512 above.
WIDE_BLOCK_MAX_ROWS = 128
#: Status words: flagged requests, padding requests, poll timeouts, rows with a filter on the full path (their
#: requests served by the fallback).
STATUS_WORDS = 4
#: Requests per call the full-vocabulary exchange holds (``MUSESPARK_OPEN_TEP8_SHARDED_VERIFY_MAX_REQUESTS``).
FULL_MAX_REQUESTS = 64
DEBUG_REQUEST_WORDS = 16

_LOCK = threading.Lock()
_LOADED: Optional[str] = None
_CHAIN = None


@functools.lru_cache(maxsize=None)
def source_digest() -> str:
    """12 hex digits of SHA-256 over the library's sources and headers, the sampler headers it includes and
    ``NVCC_FLAGS``."""
    digest = hashlib.sha256()
    for name in SOURCES + HEADERS:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    for name in SAMPLER_HEADERS:
        digest.update(name.encode() + b"\0")
        digest.update((SAMPLER_DIR / name).read_bytes())
    digest.update("\0".join(NVCC_FLAGS).encode())
    return digest.hexdigest()[:12]


@functools.lru_cache(maxsize=None)
def chain_digest() -> str:
    """12 hex digits of SHA-256 over the chain kernel's source."""
    return hashlib.sha256((SOURCE_DIR / CHAIN_SOURCE).read_bytes()).hexdigest()[:12]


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
                extra_include_paths=[str(SAMPLER_DIR)],
                is_python_module=False,
                verbose=verbose,
            )
            _LOADED = str(path) if path else library_name(target)
        return _LOADED


def load_chain():
    """Build (if needed) and load the filtered requests' chain kernel once per process (never inside a CUDA-graph
    capture: ``ShardedVerifyWorkspace`` and ``LocalExchange`` load it at construction); returns the module."""
    global _CHAIN
    with _LOCK:
        if _CHAIN is None:
            from flashinfer.jit import env as jit_env
            from flashinfer.jit.core import gen_jit_spec

            from tensorrt_llm._torch.speculative.jit_op_cache import build_and_load

            src = SOURCE_DIR / CHAIN_SOURCE
            spec = gen_jit_spec(
                f"{CHAIN_NAME}_{chain_digest()}", [src], extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR]
            )
            _CHAIN = build_and_load(spec, [src])
        return _CHAIN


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
    rank write copy 0 (the top-k path reads copy 0), the full path publishes into every copy. With ``shard``,
    every simulated rank's staging rows ``[max_rows, shard]`` BF16 (the full path's fallback; with eight ranks its
    kernels of both families are loaded)."""

    def __init__(
        self,
        ranks: int,
        max_rows: int,
        device: torch.device,
        max_requests: int = FULL_MAX_REQUESTS,
        shard: Optional[int] = None,
    ):
        load_library()
        self.ranks = ranks
        self.max_rows = max_rows
        self.max_requests = max_requests
        self.base = exchange_words(ranks, max_rows)
        words = total_words(ranks, max_rows, max_requests)
        self.copies = [torch.full((words,), -1, dtype=torch.int32, device=device) for _ in range(ranks)]
        self.buffer = self.copies[0]
        self.ticket = torch.zeros(1, dtype=torch.int32, device=device)
        self.shard = shard
        self.staging = None
        if shard is not None:
            load_chain()
            self.staging = [
                torch.zeros((max_rows, shard), dtype=torch.bfloat16, device=device) for _ in range(ranks)
            ]
            warm_fallback(self.staging_ptrs(0), torch.device(device), split=ranks == SPLIT_RANKS)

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

    def staging_ptr(self, rank: int) -> int:
        return self.staging[rank].data_ptr() if self.staging is not None else 0

    def staging_ptrs(self, rank: int) -> Optional[list]:
        return [t.data_ptr() for t in self.staging] if self.staging is not None else None


class ShardedVerifyWorkspace:
    """The exchange buffer of one tensor-parallel group: a multicast buffer, every rank's copy
    filled with the sentinel; ``select`` stores through the multicast address, ``verify`` reads
    and resets this rank's copy. With ``shard`` (the full path's fallback), every rank's staging rows
    ``[max_rows, shard]`` BF16 in fabric memory: ``fold`` stores a filtered request's rows of this rank's shard
    into its own, ``filtered_probs`` reads every rank's (unicast peer addresses). ``min_rows``: the fewest rows of the
    calls it will serve; at most ``SPLIT_MAX_ROWS`` needs ``SPLIT_RANKS`` ranks and loads the fallback's multi-CTA
    kernels as well. Construction is collective and succeeds or raises on every rank.
    """

    def __init__(
        self,
        mapping: Mapping,
        max_rows: int,
        max_requests: int = FULL_MAX_REQUESTS,
        shard: Optional[int] = None,
        min_rows: int = MIN_ROWS,
    ):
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
        self.min_rows = min_rows
        self.split = min_rows <= SPLIT_MAX_ROWS
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        comm = _get_mnnvl_workspace_comm(mapping)
        error: Optional[BaseException] = None
        self.shard = shard
        try:
            if torch.cuda.get_device_capability(self.device) != (10, 3):
                raise RuntimeError("the sharded verify runs on SM103 only")
            if self.split and self.ranks != SPLIT_RANKS:
                raise RuntimeError(
                    f"calls of at most {SPLIT_MAX_ROWS} rows need {SPLIT_RANKS} ranks (the built-in's slices)"
                )
            load_library()
            if shard is not None:
                load_chain()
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
            self.staging_bytes = 0
            self.staging_of = None
            if shard is not None:
                self.staging_bytes = max_rows * shard * 2
                self._staging = _make_mnnvl_mcast_buffer(
                    comm, self.staging_bytes, mapping, mapping.is_multi_node()
                )
                self.staging_of = [
                    self._staging.get_uc_buffer(peer, (max_rows * shard,), torch.bfloat16, 0)
                    for peer in range(self.ranks)
                ]
            with torch.cuda.device(self.device):
                self.copy.fill_(-1)
                self.status = torch.zeros(STATUS_WORDS, dtype=torch.int32, device=self.device)
                self.ticket = torch.zeros(1, dtype=torch.int32, device=self.device)
                if self.staging_of is not None:
                    warm_fallback(self.staging_ptrs(self.rank), self.device, split=self.split)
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
        return self.words * 4 + self.staging_bytes

    def copy_of(self, rank: int) -> int:
        return self.copy.data_ptr()

    def next_of(self, rank: int) -> int:
        return self._next.data_ptr() if self._next is not None else 0

    def publish_of(self, rank: int) -> list:
        return [self._mc.data_ptr()]

    def staging_ptr(self, rank: int) -> int:
        return self.staging_of[self.rank].data_ptr() if self.staging_of is not None else 0

    def staging_ptrs(self, rank: int) -> Optional[list]:
        return [t.data_ptr() for t in self.staging_of] if self.staging_of is not None else None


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
    *,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
) -> None:
    """The full path's first kernel: rank ``rank``'s leg of every (row, thread) online-softmax fold, handed on
    to the next rank; the last rank publishes every row's (max, total) and each holder its draft-token logits.
    At most ``SPLIT_MAX_ROWS`` rows (eight ranks): this rank's slice state of every row (the built-in multi-CTA
    family's), published to every rank. With the exchange's staging rows, the rows of a request with a filter
    (``top_ks`` / ``top_ps`` / ``min_ps``) are stored into this rank's staging rows before its states are handed on
    or published (``full_verify``'s fallback)."""
    m, inv, cap = cap_constants(multiplier, soft_cap)
    torch.ops.musespark_open_sharded_verify.fold(
        local,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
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
        int(exchange.staging_ptr(rank)),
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
    fallback: bool = True,
    dummy_slot: int = 0,
    scratch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The full path's second kernel: ``verify``'s outputs for rows without filters (at most ``SPLIT_MAX_ROWS`` rows:
    from the eight slice states ``fold`` published). With the fractional forced
    acceptance the counter is read at the start of every CTA and advanced by the last one (``exchange.ticket``).
    With ``fallback`` (it needs the exchange's staging rows, and ``fold`` given this call's ``top_ks`` / ``top_ps``
    / ``min_ps``), then ``filtered_fallback``: the requests with a filter get the built-in chain's outputs (CUDA-graph
    padding requests, slot ``dummy_slot`` > 0, keep this kernel's). Its two ``[rows, vocab]`` FP32 buffers are
    ``scratch`` (at least ``rows`` rows each), or allocated here before any launch: a device allocation between this
    kernel and the fallback's would wait for this kernel, which waits for the peers."""
    m, inv, cap = cap_constants(multiplier, soft_cap)
    requests = int(draft_tokens.shape[0])
    dev = draft_tokens.device
    staging = exchange.staging_ptrs(rank) if fallback else None
    if fallback and staging is None:
        raise ValueError("[musespark_open] sharded_verify: the filtered-request fallback needs the staging rows")
    out = torch.empty((requests, rows_per_request), dtype=torch.int32, device=dev)
    accepted = torch.empty(requests, dtype=torch.int32, device=dev)
    emitted = torch.empty(requests, dtype=torch.int32, device=dev)
    if fallback:
        scratch = fallback_scratch(requests * rows_per_request, vocab, dev, scratch)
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
    if fallback:
        filtered_fallback(
            staging,
            int(local.shape[1]),
            rows_per_request,
            vocab,
            multiplier,
            soft_cap,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            draft_tokens,
            draft_probs,
            slot_ids,
            seed,
            offset,
            out,
            accepted,
            emitted,
            forced=force[0] != FORCE_NONE,
            pdl=pdl,
            dummy_slot=dummy_slot,
            scratch=scratch,
        )
    return out, emitted, accepted


def warm_fallback(staging_of: list, device: torch.device, split: bool = False) -> None:
    """Launch the fallback's kernels once -- ``filtered_probs`` at both of its blocks (with ``split`` also its
    multi-CTA kernels) and the chain kernel -- on a batch without filters and a vocabulary of one vector per rank
    (``SPLIT_MIN_VOCAB`` for the multi-CTA kernels; every CTA reads its parameters and leaves), and wait for them.
    The first launch of a kernel can load its module, which can wait for the kernels running on the device; within a
    step those are polling the peers. Loading here, outside any step and any CUDA-graph capture, keeps that wait out
    of the step."""
    ranks = len(staging_of)
    # 40 rows: the 1024-thread block; 136 rows: the 512-thread block; 8 rows: the multi-CTA family
    for requests in (5, 17, 1) if split else (5, 17):
        rows = requests * MAX_ROWS_PER_REQUEST
        shard = SPLIT_MIN_VOCAB // ranks if rows <= SPLIT_MAX_ROWS else 4
        vocab = ranks * shard
        temperatures = torch.ones(rows, dtype=torch.float32, device=device)
        top_ks = torch.zeros(rows, dtype=torch.int32, device=device)
        top_ps = torch.ones(rows, dtype=torch.float32, device=device)
        min_ps = torch.zeros(rows, dtype=torch.float32, device=device)
        drafts = torch.zeros((requests, MAX_ROWS_PER_REQUEST - 1), dtype=torch.int32, device=device)
        draft_probs = torch.zeros((1, MAX_ROWS_PER_REQUEST - 1, vocab), dtype=torch.float32, device=device)
        slot_ids = torch.zeros(requests, dtype=torch.int64, device=device)
        seed = torch.zeros(1, dtype=torch.int64, device=device)
        out = torch.zeros((requests, MAX_ROWS_PER_REQUEST), dtype=torch.int32, device=device)
        counts = torch.zeros(requests, dtype=torch.int32, device=device)
        filtered_fallback(
            staging_of, shard, MAX_ROWS_PER_REQUEST, vocab, 1.0, 1.0, temperatures, top_ks, top_ps, min_ps, drafts,
            draft_probs, slot_ids, seed, seed, out, counts, counts.clone(),
        )
    torch.cuda.synchronize(device)


def fallback_scratch(
    rows: int, vocab: int, device: torch.device, scratch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The fallback's ``(capped, probs)`` ``[rows, vocab]`` FP32 buffers: the first ``rows`` rows of ``scratch``, or
    new ones (in a CUDA graph's pool under capture)."""
    if scratch is None:
        return (
            torch.empty((rows, vocab), dtype=torch.float32, device=device),
            torch.empty((rows, vocab), dtype=torch.float32, device=device),
        )
    capped, probs = scratch
    for t in (capped, probs):
        shape_ok = t.dim() == 2 and t.shape[0] >= rows and t.shape[1] == vocab
        if t.dtype != torch.float32 or not shape_ok or not t.is_contiguous():
            raise ValueError(f"[musespark_open] sharded_verify: scratch must be [>= {rows}, {vocab}] FP32 contiguous")
    return capped[:rows], probs[:rows]


def filtered_fallback(
    staging_of: list,
    shard: int,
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
    out: torch.Tensor,
    accepted: torch.Tensor,
    emitted: torch.Tensor,
    forced: bool = False,
    pdl: bool = False,
    dummy_slot: int = 0,
    scratch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> None:
    """The requests with a filter, over ``full_verify``'s outputs (``out`` / ``accepted`` / ``emitted + 1``):

    ``filtered_probs`` -- per row of such a request, the row gathered from the ranks' staging rows
    (``staging_of``, rank order), soft-capped into ``capped`` (the built-in processor's FP32 row) and the shipped
    fused sampler body's target distribution of it into ``probs`` (the built-in ``fused_compute_probs_from_logits``:
    the single-CTA body at the block of the step's row count, or at most ``SPLIT_MAX_ROWS`` rows the multi-CTA family's
    three kernels, slice ``s`` gathered from rank ``s``) -- then the chain kernel of ``filtered_chain.cu`` on ``probs``
    and ``draft_probs[slot_ids, :K]`` with ``seed`` / ``offset`` (``chain_speculative_sampling``, deterministic).
    With ``forced`` only position 0 and the accepted count are written (the forced acceptance's drafts and counts
    stand).
    A CUDA-graph padding request (slot ``dummy_slot`` > 0: nobody reads its outputs, and the built-in zeroes its
    rows instead) is left as it is.
    The two ``[rows, vocab]`` FP32 buffers (``scratch``, or allocated per call: in a CUDA graph's pool under capture)
    are written for the filtered requests' rows only; requests without a filter leave both kernels at once."""
    requests = int(draft_tokens.shape[0])
    rows = requests * rows_per_request
    if requests == 0:
        return
    if draft_probs.dim() != 3 or draft_probs.stride(2) != 1 or draft_probs.stride(1) != vocab:
        raise ValueError("[musespark_open] sharded_verify: draft probs must be [slots, steps, vocab] rows")
    if slot_ids.dtype != torch.int64 or not slot_ids.is_contiguous():
        raise ValueError("[musespark_open] sharded_verify: slot ids must be contiguous int64")
    m, inv, cap = cap_constants(multiplier, soft_cap)
    dev = draft_tokens.device
    capped, probs = fallback_scratch(rows, vocab, dev, scratch)
    torch.ops.musespark_open_sharded_verify.filtered_probs(
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        slot_ids,
        int(dummy_slot),
        list(staging_of),
        int(shard),
        int(rows_per_request),
        int(vocab),
        m,
        inv,
        cap,
        capped,
        probs,
        bool(pdl),
    )
    rc = load_chain().filtered_chain(
        draft_probs.data_ptr(),
        slot_ids.data_ptr(),
        int(draft_probs.stride(0)),
        draft_tokens.data_ptr(),
        probs.data_ptr(),
        top_ks.data_ptr(),
        top_ps.data_ptr(),
        min_ps.data_ptr(),
        int(dummy_slot),
        out.data_ptr(),
        accepted.data_ptr(),
        emitted.data_ptr(),
        requests,
        int(rows_per_request) - 1,
        int(vocab),
        seed.data_ptr(),
        offset.data_ptr(),
        1 if forced else 0,
        bool(pdl),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    if int(rc) != 0:
        raise RuntimeError(f"[musespark_open] sharded_verify: filtered chain launch failed (cudaError {int(rc)})")


def debug_buffers(requests: int, rows_per_request: int, device: torch.device) -> dict:
    rows = requests * rows_per_request
    return {
        "kept_idx": torch.full((rows, KEPT_MAX), -1, dtype=torch.int32, device=device),
        "kept_p": torch.zeros((rows, KEPT_MAX), dtype=torch.float32, device=device),
        "kept_count": torch.zeros(rows, dtype=torch.int32, device=device),
        "request": torch.zeros((requests, DEBUG_REQUEST_WORDS), dtype=torch.float32, device=device),
    }
