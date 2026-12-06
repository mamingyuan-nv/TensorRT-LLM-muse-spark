# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vocabulary-parallel rejection verify of UNFILTERED rows (GEN-STRUCT, 12-05; ``MUSESPARK_OPEN_TEP8_VP_DENSE=1``, default
off).

A rejection-sampled DFlash verify step on a ``vocab_parallel_head`` row whose requests sample the full vocabulary
(top-k off, top-p 1, min-p 0 -- how our GEN serves: ``generation_config`` is not applied), bit for bit the served one
(``fused_compute_probs_from_logits`` on the gathered capped FP32 row, then flashinfer 0.6.18's
``chain_speculative_sampling``, deterministic), without the logits all-gather or any full-vocabulary FP32 pass on one
rank. The kernels (``_vp_rejection/vp_dense.cu``; development: claude-tmp/genstruct1204/vprs/vpd*.cu):

1. stats: the row's online-softmax (M, S) as the probs kernel reduces it -- at <= 32 rows each rank's split partial
   (its shard is the split kernel's slice) merged in slice order; above, the per-thread fold continued rank to rank
   (a ring of 2-float states), rank 7's BlockReduce multicast. q_i = __expf(__fmul_rn(l_i, 1/T) - M) * (1 / S).
2. the owners publish q at the drafts; every rank runs the chain's Philox draws and accept loop;
3. every rank publishes its shard's chunk records of each request's rejected (or bonus) row: whole-chunk sums and
   max-valid indices, and for the two chunks shared with a neighbour its full-warp aggregates and the straddling
   warp's lane partials (flashinfer's BlockReduce<WARP_REDUCTIONS>::Sum<4> decomposed);
4. every rank assembles the chunk sums, the total, u and the stop chunk; the owners publish the stop chunk's values;
   every rank samples it with flashinfer's DeviceSamplingFromProb.

Every rank computes the same outputs. Exchange protocol: one copy per rank, every word the sentinel between calls; a
peer stores into this copy again only in a later step, which it reaches after the step's own group collectives, which
this rank enters only after this call read every word it was sent -- the ``VocabParallelWorkspace`` rule.
"""

from __future__ import annotations

import glob
import hashlib
import os
import threading
from pathlib import Path
from typing import Optional

import torch

ENV = "MUSESPARK_OPEN_TEP8_VP_DENSE"
ENABLED = os.environ.get(ENV, "").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_VP_DENSE_CHECK=1``: every eager verify step at the served sampling parameters also runs the
#: built-in stock verify on the gathered row and compares the real requests' tokens and counts (validation runs only).
CHECK = os.environ.get("MUSESPARK_OPEN_TEP8_VP_DENSE_CHECK", "").strip() == "1"
CHECK_COUNTS = [0, 0]
#: Verify-step decisions by reason ("taken" or the refusal), and the last batch signature found servable.
TAKE_COUNTS: dict = {}
OK_SIGNATURE = [None]
GRAPH_NOTED = [False]
#: Serving steps the CUDA-graph guard sent to the eager built-in path.
GRAPH_DECLINED = [0]
RANKS, SHARD = 8, 25256
VOCAB = RANKS * SHARD
MAX_ROWS, MAX_B = 256, 32
#: ``MUSESPARK_OPEN_TEP8_VP_DENSE_MAX_ROWS`` (default 128): larger verify steps keep the built-in path.
ROW_CAP = max(8, min(MAX_ROWS, int(os.environ.get("MUSESPARK_OPEN_TEP8_VP_DENSE_MAX_ROWS", "128") or 128)))
SOURCE = Path(__file__).with_name("_vp_rejection") / "vp_dense.cu"
_LOCK = threading.Lock()
_MOD = None
#: How the served rows are described in the logs.
ROWS = "unfiltered (top-k off, top-p 1, min-p 0)"


def row_conforms(top_k, top_p, min_p) -> bool:
    """Whether a request's (normalized or raw) sampling parameters are an unfiltered row: the probs kernel's
    needTopK (0 < k < vocab), needTopP (p < 1) and needMinP (min-p > 0) all false."""
    k_off = top_k is None or top_k <= 0 or top_k >= VOCAB
    return k_off and (top_p is None or top_p >= 1.0) and (min_p is None or min_p <= 0.0)


def _first(value):
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) else None
    return value


def request_sampling(request) -> tuple:
    """``(conforms, greedy)`` of a request's sampling parameters (cached on the request)."""
    cached = getattr(request, "py_vp_dense_sampling", None)
    if cached is not None:
        return cached
    from tensorrt_llm.sampling_params import SamplingParams

    sc = request.sampling_config
    temperature, top_k, top_p, min_p = (_first(sc.temperature), _first(sc.top_k), _first(sc.top_p),
                                        _first(sc.min_p))
    greedy = SamplingParams.params_imply_greedy_decoding(temperature=temperature, top_k=top_k, top_p=top_p,
                                                         min_p=min_p, use_beam_search=False)
    state = (row_conforms(top_k, top_p, min_p), greedy)
    try:
        request.py_vp_dense_sampling = state
    except AttributeError:
        pass
    return state


def install_graph_guard(logger) -> None:
    """CUDA-graph replays of a rejection verify step run the captured vocabulary-parallel verify, which serves
    unfiltered rows only. Outside the startup capture passes, a batch whose real generation requests are neither all
    unfiltered nor all greedy (the greedy graphs hold no rejection verify) gets no graph: the step runs eagerly, where
    the refusal check leaves it to the built-in path. Every rank of a TP group sees the same batch, so the decision is
    rank-uniform. Idempotent; class-level (``CUDAGraphRunner.maybe_get_cuda_graph``)."""
    from tensorrt_llm._torch.pyexecutor import cuda_graph_runner as _cgr

    cls = _cgr.CUDAGraphRunner
    builtin = cls.maybe_get_cuda_graph
    if getattr(builtin, "_vp_dense_guard", False):
        return

    def maybe_get_cuda_graph(self, batch, *args, **kwargs):
        if not getattr(self, "_capture_allowed", False):
            try:
                real = [r for r in batch.generation_requests
                        if not (getattr(r, "is_dummy", False) or getattr(r, "is_cuda_graph_dummy", False)
                                or getattr(r, "is_attention_dp_dummy", False))]
                states = [request_sampling(r) for r in real]
                decline = bool(states) and not all(c for c, _ in states) and not all(g for _, g in states)
                why = "requests not " + ROWS
            except Exception as exc:  # noqa: BLE001 - fail safe: no graph
                decline, why = True, f"sampling parameters unreadable ({exc!r})"
            if decline:
                GRAPH_DECLINED[0] += 1
                n = GRAPH_DECLINED[0]
                if n in (1, 10, 100, 1000, 10000) or n % 100000 == 0:
                    logger.warning(f"[musespark_open] vp_dense: a verify step with {why} runs eagerly on the built-in "
                                   f"path, not a CUDA graph ({n} steps)")
                return None, None, None
        return builtin(self, batch, *args, **kwargs)

    maybe_get_cuda_graph._vp_dense_guard = True
    maybe_get_cuda_graph.__wrapped__ = builtin
    cls.maybe_get_cuda_graph = maybe_get_cuda_graph


def _flashinfer_include() -> list:
    import flashinfer

    root = os.path.dirname(flashinfer.__file__)
    return sorted({os.path.dirname(os.path.dirname(p))
                   for p in glob.glob(root + "/**/flashinfer/sampling.cuh", recursive=True)})


def load():
    """Build (once per source digest and arch) and load the kernels."""
    global _MOD
    with _LOCK:
        if _MOD is None:
            from torch.utils.cpp_extension import load as _load

            major, minor = torch.cuda.get_device_capability()
            digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
            _MOD = _load(
                name=f"musespark_open_vp_dense_sm{major}{minor}a_{digest}",
                sources=[str(SOURCE)],
                extra_include_paths=_flashinfer_include(),
                extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr",
                                   f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a",
                                   "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                                   "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                                   "-U__CUDA_NO_BFLOAT16_OPERATORS__"],
                verbose=False,
            )
        return _MOD


class VpRejectionWorkspace:
    """One TP group's exchange buffer (``vpd_parity_words`` words per rank, its multicast view and the next rank's
    unicast view), the scaled-logit scratch and the row statistics. Collective; succeeds or raises on every rank."""

    def __init__(self, mapping, shard: int, max_rows: int = MAX_ROWS):
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )

        self.ranks = mapping.tp_size
        self.rank = mapping.tp_rank
        self.max_rows = min(int(max_rows), MAX_ROWS)
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._comm = _get_mnnvl_workspace_comm(mapping)
        error: Optional[BaseException] = None
        try:
            if self.ranks != RANKS or int(shard) != SHARD:
                raise RuntimeError(f"vp_dense serves TP{RANKS} shards of {SHARD} (got TP{self.ranks}, {shard})")
            self.mod = load()
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(f"[musespark_open] vp_dense: load failed on at least one rank"
                               f"{f' (this rank: {error!r})' if error is not None else ''}") from error
        words = int(self.mod.vpd_parity_words())
        try:
            self._buf = _make_mnnvl_mcast_buffer(self._comm, words * 4, mapping, mapping.is_multi_node())
            self.copy = self._buf.get_uc_buffer(self.rank, (words,), torch.int32, 0)
            self._next = self._buf.get_uc_buffer((self.rank + 1) % self.ranks, (words,), torch.int32, 0)
            self._mc = self._buf.get_mc_buffer((words,), torch.int32, 0)
            with torch.cuda.device(self.device):
                self.copy.fill_(-1)
                self.scratch = torch.empty((self.max_rows, SHARD), dtype=torch.float32, device=self.device)
                self.stats = torch.empty((self.max_rows, 2), dtype=torch.float32, device=self.device)
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(f"[musespark_open] vp_dense: workspace failed on at least one rank"
                               f"{f' (this rank: {error!r})' if error is not None else ''}") from error

    def verify(self, local: torch.Tensor, temperatures: torch.Tensor, multiplier: float, soft_cap: float,
               draft_tokens: torch.Tensor, draft_probs: torch.Tensor, slot_ids: Optional[torch.Tensor],
               seed: torch.Tensor, offset: torch.Tensor):
        """``(tokens [B, S + 1] int32, emitted [B] int32)``: chain_speculative_sampling's output token ids and
        emitted-draft counts for the B requests whose ``(S + 1) B`` verify rows ``local`` holds (BF16 shard rows)."""
        from . import head_sampler as _hs

        rows = local.shape[0]
        B, S = draft_tokens.shape
        assert rows == B * (S + 1) and rows <= self.max_rows and B <= MAX_B and S <= 7, (rows, B, S, self.max_rows)
        m, inv, cap = _hs.cap_constants(multiplier, soft_cap)
        tokens = torch.empty((B, S + 1), dtype=torch.int32, device=local.device)
        accepted = torch.zeros(B, dtype=torch.int32, device=local.device)
        emitted = torch.zeros(B, dtype=torch.int32, device=local.device)
        sid = (slot_ids.to(torch.int32) if slot_ids is not None
               else torch.arange(B, dtype=torch.int32, device=local.device))
        self.mod.vpd_verify(local.contiguous(), temperatures[:rows].contiguous(), m, inv, cap, self.rank,
                            self.copy.data_ptr(), self._mc.data_ptr(), self._next.data_ptr(), self.stats,
                            self.scratch, draft_probs, sid, int(draft_probs.shape[1]),
                            draft_tokens.to(torch.int32).contiguous(), tokens, accepted, emitted,
                            seed.to(torch.int64), offset.to(torch.int64))
        return tokens, emitted
