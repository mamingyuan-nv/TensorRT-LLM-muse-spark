# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert-stream early start: the L2 is asked for the routed experts' FC1 weights as soon as the step's
top-k ids exist, while the placement kernels that still stand between the routing and FC1 run.

On a TEP8 decode step of the NVFP4 layers the expert call (FC1 then FC2, TRTLLM-gen) streams its
weights from HBM at close to the copy rate, and it is the longest part of the layer. Between the
routing kernel, which writes the step's top-k ids, and FC1's first weight load the chain runs only
latency-bound work that reads almost nothing from HBM: ``ring_buddy_assign`` (one program), on
129..256-row steps also the runner's own routing kernel, and FC1's launch and prologue. A weight byte
that reaches the L2 in that window is one FC1 does not wait for later.

What it does, on the NVFP4 two-window calls (``ring_buddy``'s stacked path) of the decode row counts
in ``MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH_ROWS``: right after the routing method's built-in ``apply``
returned the step's top-k ids (before ``ring_buddy_assign`` is launched), a side stream forked from
the current one runs one small kernel that

* reads the top-k ids ([rows, top_k] int32, global expert ids),
* finds which experts of this rank's own block (global ``32 * rank .. 32 * rank + 31``, local ids
  0..31 of the stack ``[own block | predecessor's block]``) are selected,
* and issues ``cp.async.bulk.prefetch.L2`` over the FC1 weight and block scales (``w3_w1_weight``,
  ``w3_w1_weight_scale``) of the first ``k`` of them in ascending local id.

Why those: FC1's grid walks the permuted experts in ascending local id, so the own block's
lowest-numbered selected experts are read first; and the ring placement moves only the
highest-numbered present experts of a block to the successor, so the lowest ones stay on their
owner (the rank that prefetches them). A prefetch that misses (an expert that moved, a line evicted
before FC1 reads it) costs only the bandwidth of an otherwise idle window.

Numerics: none. The kernel reads the top-k ids and the immutable weights and writes nothing anyone
reads (the sink store is never taken); the expert call computes the same bits with or without it.
The fork is a ``dense_gemms`` named fork (``NamedFork``) joined at the end of the target's forward,
so inside a CUDA graph capture it is joined inside the same capture, and the expert call does not
wait for it.

Opt-in, default off: ``MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH=<k>`` (experts per step, 1..8; unset or
0 = off: no fork, no kernel, the image's path exactly), ``MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH_ROWS=
lo:hi`` (decode row counts, default 33:256), ``MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH_PROGRAMS`` (default
38: GB300's TMA prefetch issue rate is about 0.2 TB/s per SM, so ~32 SMs keep up with HBM).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

from ...sm107_defaults import env as _sm107_env
from ..gemm.dense_gemm import _bulk_prefetch_l2

ENV_K = "MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH"
ENV_ROWS = "MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH_ROWS"
ENV_PROGRAMS = "MUSESPARK_OPEN_TEP8_EXPERT_PREFETCH_PROGRAMS"
FORK_NAME = "expert_prefetch"

#: Experts of one rank's own block (tep8: 256 experts over 8 ranks).
BLOCK = 32
#: Bytes one bulk prefetch request covers.
CHUNK = 32768
#: Threads of one program (4 warps): the slot tile of the presence pass and the request lanes.
LANES = 128


def _parse_rows(value: str):
    lo, hi = (int(v) for v in value.split(":"))
    if not 1 <= lo <= hi <= 1024:
        raise ValueError(f"{ENV_ROWS}={value!r}: lo:hi with 1 <= lo <= hi <= 1024")
    return lo, hi


K = int(_sm107_env(ENV_K, "") or 0)
if not 0 <= K <= 8:
    raise ValueError(f"{ENV_K}={K}: 0..8 experts")
ROWS = _parse_rows(_sm107_env(ENV_ROWS, "") or "33:256")
PROGRAMS = int(_sm107_env(ENV_PROGRAMS, "") or 38)


@triton.jit
def _expert_prefetch_kernel(
    sel_ptr,
    n_slots,
    lo,
    w_base,
    w_bytes,
    s_base,
    s_bytes,
    sink_ptr,
    dbg_ptr,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK: tl.constexpr,
    DEBUG: tl.constexpr,
):
    # Presence of the own block's experts among the step's top-k ids (every program alike).
    j = tl.arange(0, BLOCK)
    present = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, n_slots, LANES):
        offs = start + tl.arange(0, LANES)
        sel = tl.load(sel_ptr + offs, mask=offs < n_slots, other=-1)
        hit = ((sel[:, None] - lo) == j[None, :]).to(tl.int32)
        present = tl.maximum(present, tl.max(hit, axis=0))
    pos = tl.cumsum(present, axis=0)  # 1-based rank of each present expert in ascending local id
    chosen = (present > 0) & (pos <= K)
    n_chosen = tl.sum(chosen.to(tl.int32), axis=0)
    if DEBUG:
        if tl.program_id(0) == 0:
            # the chosen local ids, ascending, then -1
            slot = tl.where(chosen, pos - 1, BLOCK)
            tl.store(dbg_ptr + slot, j, mask=chosen)
            tl.store(dbg_ptr + BLOCK, n_chosen)
    w_chunks = (w_bytes + CHUNK - 1) // CHUNK
    s_chunks = (s_bytes + CHUNK - 1) // CHUNK
    per = w_chunks + s_chunks
    total = n_chosen * per
    lane = tl.program_id(0) * LANES + tl.arange(0, LANES)
    step = tl.num_programs(0) * LANES
    for base in range(0, total, step):
        c = (base + lane).to(tl.int64)
        e_idx = (c // per).to(tl.int32)
        r = c % per
        # local id of the e_idx-th chosen expert
        lid = tl.sum(tl.where(chosen[None, :] & (pos[None, :] == (e_idx[:, None] + 1)), j[None, :], 0), axis=1)
        is_w = r < w_chunks
        off = tl.where(is_w, r, r - w_chunks) * CHUNK
        ebytes = tl.where(is_w, w_bytes, s_bytes)
        addr = tl.where(is_w, w_base + lid.to(tl.int64) * w_bytes, s_base + lid.to(tl.int64) * s_bytes) + off
        size = tl.minimum(ebytes - off, CHUNK)
        size = tl.where((c < total) & (size > 0), size, 0).to(tl.int32)
        issued = _bulk_prefetch_l2(addr, size)
        # The asm always yields 0, so this store never happens; it keeps the requests live.
        tl.store(sink_ptr + lane, issued, mask=issued != 0)


def launch(selected: torch.Tensor, rank: int, w: torch.Tensor, s: torch.Tensor, sink: torch.Tensor, k: int = K,
           programs: int = PROGRAMS, dbg: Optional[torch.Tensor] = None) -> None:
    """Issue the L2 prefetch of the FC1 weight + scales of the first ``k`` selected experts of ``rank``'s own
    block (stack rows 0..31 of ``w`` / ``s``, one expert per leading index). ``dbg`` (int32 [33], tests only):
    program 0 writes the chosen local ids and their count."""
    w_bytes = w[0].numel() * w.element_size()
    s_bytes = s[0].numel() * s.element_size()
    _expert_prefetch_kernel[(programs,)](
        selected,
        selected.numel(),
        BLOCK * rank,
        w.data_ptr(),
        w_bytes,
        s.data_ptr(),
        s_bytes,
        sink,
        dbg if dbg is not None else sink,
        K=k,
        CHUNK=CHUNK,
        LANES=LANES,
        BLOCK=BLOCK,
        DEBUG=dbg is not None,
        num_warps=LANES // 32,
    )


class ExpertPrefetch:
    """The fork of one model (``dense_gemms`` named fork, joined at the end of the forward)."""

    def __init__(self, fork) -> None:
        self.fork = fork
        self.calls = 0

    def ask(self, selected: torch.Tensor, rank: int, stacks) -> None:
        rows = int(selected.shape[0])
        if not ROWS[0] <= rows <= ROWS[1]:
            return
        w, s = stacks["w3_w1_weight"], stacks["w3_w1_weight_scale"]
        fork = self.fork

        def run():
            launch(selected, rank, w, s, fork.sink)
        if fork.fork(run, device=selected.device):
            self.calls += 1


_INSTANCE: Optional[ExpertPrefetch] = None


def install(text_model) -> Optional[ExpertPrefetch]:
    """Register the fork in the model's dense GEMM plan (switch on only); returns the instance or None."""
    global _INSTANCE
    if not K:
        return None
    plan = getattr(text_model, "_dense_gemm_plan", None)
    if plan is None or not hasattr(plan, "add_fork"):
        logger.warning(f"[musespark_open] {ENV_K}={K}: no dense GEMM plan to join a fork; expert prefetch off")
        return None
    if _INSTANCE is None:
        _INSTANCE = ExpertPrefetch(plan.add_fork(FORK_NAME, None))
        logger.info(
            f"[musespark_open] expert_prefetch: the first {K} selected own-block experts' FC1 weight + scales "
            f"L2-prefetched on a side stream from the routing to FC1, decode rows {ROWS[0]}..{ROWS[1]}, "
            f"{PROGRAMS} programs"
        )
    return _INSTANCE


def instance() -> Optional[ExpertPrefetch]:
    return _INSTANCE
