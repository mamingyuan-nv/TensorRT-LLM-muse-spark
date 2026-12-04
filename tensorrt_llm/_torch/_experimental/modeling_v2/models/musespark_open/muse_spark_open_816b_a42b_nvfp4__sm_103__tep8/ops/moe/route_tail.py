# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route tail: the TEP8 decode step's chain from the router logits to the expert call's FC1, shortened bit for bit.

Served chain on the main stream (``MUSESPARK_OPEN_SM103_TEP8_F11`` defaults; the pool GEMM and the expert input's
FP4 quantization run beside it on the MoE preparation stream and join before FC1):

* 113..128 rows (the steps the router push's step A cannot keep resident): the routing method's ``_full_routing_kernel``
  (one program per row, 4 warps, a plain launch), then ``ring_buddy_assign`` with ``meta_tile`` (PDL; the placement
  and the prerouted tables), then the prerouted FC1;
* 129..256 rows: the router GEMM and its split-K sum, ``_full_routing_kernel`` (``TORCH_ORDER`` as configured),
  ``ring_buddy_assign``'s wide program (the placement, no tables), then the expert runner's own routing kernel, FC1.

Modes of ``MUSESPARK_OPEN_TEP8_ROUTE_TAIL`` (comma list; ``1`` = ``narrow,wide``; unset / ``0`` = off, and then
nothing here is imported and every call is today's):

* ``wide`` (129..256 rows): ``_ring_buddy_wide_meta_kernel`` = the wide program's placement statement for statement,
  plus ``ring_buddy_assign``'s META table writer at the tile of the stock expert call's tactic, fenced before FC1 may
  launch (``TRIGGER``); the expert call then runs prerouted on those tables, without the runner's routing kernel;
* ``narrow`` (97..128 rows, calls the routing memo does not hold): ``_route_rows_kernel`` = ``_full_routing_kernel``'s
  body launched as a PDL dependent of the logits' producer, releasing the (PDL) placement kernel at once;
* ``push128`` (``ops/moe/router_push``): the router push routes the 113..128-row TP8 calls itself (step A) in a
  per-row-only build whose shared memory, hence residency, is the plain build's.
* ``wide_cuda`` (implies ``wide``): the 129..256-row calls' split-K sum, routing, placement and tables in one CUDA
  kernel after the router GEMM (``ops/moe/route_tail_cuda``; warp-level routing and placement, the served reduction
  orders), instead of the sum, routing and placement kernels.

Why not one kernel: a one-kernel version (one program per row: split-K sum, routing, then the last program to arrive
placing every slot) gave the same bits but was not faster -- the per-row routing (1.9 us; 4.2 with ``TORCH_ORDER``)
and the placement over 1..2k slots in one program (4..5 us at the routing's 4 warps) are latency chains of their own;
fusing only removes the launch boundaries between them (README 11.9).

Values: bit for bit the served chain's. The routing kernels are ``_full_routing_kernel``'s statements at its warps;
the placement and stats are integer functions of the selection; the tables describe the same expert rows (an expert's
rows may sit in any order inside its tiles, as with ``ring_buddy_assign``'s own tables), so the prerouted expert call
computes every routed slot's row as the stock call (device gate ``sol/tools/rtail_m0.py``).
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .ring_buddy_assign import (
    BLOCK,
    EXPERTS,
    META_FIELDS,
    RANKS,
    TOP_K,
    _bit_or,
    _fence_acq_rel_gpu,
    _popc,
    WIDE_NUM_WARPS,
    meta_sizes,
)

ENV = "MUSESPARK_OPEN_TEP8_ROUTE_TAIL"
NARROW_ROWS = range(97, 129)
WIDE_ROWS = range(129, 257)
#: ``_full_routing_kernel``'s warps below 512 rows (``MuseSparkOpenRoutingMethod.apply``).
NUM_WARPS = 4


def _modes(value: Optional[str]) -> frozenset:
    value = "" if value is None else value.strip().lower()
    if value in ("", "0", "off"):
        return frozenset()
    if value in ("1", "on"):
        return frozenset({"narrow", "wide"})
    modes = frozenset(v.strip() for v in value.split(",") if v.strip())
    if not modes <= {"narrow", "wide", "wide_cuda", "push128"}:
        raise ValueError(f"{ENV}={value!r}: expected 0, 1 or a comma list of narrow, wide, wide_cuda, push128")
    if "wide_cuda" in modes:
        modes = modes | {"wide"}
    return modes


_MODES = _modes(os.environ.get(ENV))


def set_modes(value: Optional[str]) -> None:
    """Tests and benches: the bands later calls take (``_modes``)."""
    global _MODES
    _MODES = _modes(value)


def narrow_enabled() -> bool:
    return "narrow" in _MODES


def wide_enabled() -> bool:
    return "wide" in _MODES


def narrow_takes(rows: int) -> bool:
    return "narrow" in _MODES and rows in NARROW_ROWS


def wide_takes(rows: int) -> bool:
    return "wide" in _MODES and rows in WIDE_ROWS


def wide_cuda() -> bool:
    """``wide_cuda``: the wide band's split-K sum, routing, placement and tables in the warp-level kernel
    (``route_tail_cuda``) instead of the router GEMM's sum kernel, the routing kernel and the placement kernel."""
    return "wide_cuda" in _MODES


def gemm_partials(hidden_states: torch.Tensor, weight: torch.Tensor):
    """The router GEMM of a call as ``router_gemm.RouterGemm`` launches it, without its sum: ``(partials, splits)``."""
    from . import router_gemm as _rg

    rows = hidden_states.shape[0]
    split_count = _rg.splits(rows, _rg._sms_of(hidden_states.device.index))
    partials = torch.empty((split_count, rows, EXPERTS), device=hidden_states.device, dtype=torch.float32)
    build = _rg._staged if _rg.staged_takes(rows) else None
    _rg._gemm(_rg.row_tile(rows), build)(hidden_states, weight, partials, split_count)
    return partials, split_count


# ---------------------------------------------------------------------------------------------------------------
# ``_full_routing_kernel``'s body with the row as an argument, statement for statement (the device gate checks the
# bits against the served kernel at every row count).
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _full_routing_row(
    logits,
    bias,
    selected,
    weights,
    eps,
    row,
    EXPERTS: tl.constexpr,
    TORCH_ORDER: tl.constexpr,
):
    # ``_full_routing_kernel``'s body (modeling_musespark_open.py) with ``row`` given.
    tl.static_assert(EXPERTS <= 256)
    expert = tl.arange(0, EXPERTS)
    scores = tl.sigmoid(tl.load(logits + row * EXPERTS + expert))
    ranked = scores + tl.load(bias + expert)
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    sorted_keys = tl.sort(keys, descending=True)
    ids = 255 - (sorted_keys & 0xFFFFFFFF).to(tl.int32)
    if TORCH_ORDER:
        ranked_picked = tl.gather(ranked, ids, axis=0)
        threshold = tl.sum(tl.where(expert == 7, ranked_picked, 0.0), axis=0)
        gather_order = tl.where(
            expert < 8, ids + tl.where(ranked_picked > threshold, 0, 256), 512 + ids
        )
        ids = tl.sort(gather_order, descending=False) % 256
    if TORCH_ORDER:
        slots = tl.arange(0, 8)
        selected_ids = tl.gather(ids, slots, axis=0)
        picked = tl.gather(scores, selected_ids, axis=0)
        normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
        tl.store(selected + row * 8 + slots, selected_ids)
        tl.store(weights + row * 8 + slots, normalized)
    else:
        picked = tl.gather(scores, ids, axis=0)
        picked = tl.where(expert < 8, picked, 0.0)
        normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
        tl.store(selected + row * 8 + expert, ids, expert < 8)
        tl.store(weights + row * 8 + expert, normalized, expert < 8)


@triton.jit
def _route_rows_kernel(
    logits,
    bias,
    selected,
    weights,
    eps,
    EXPERTS: tl.constexpr,
    TORCH_ORDER: tl.constexpr,
):
    """``_full_routing_kernel`` (one program per row, the served warps), launched as a PDL dependent of the logits'
    producer: it waits before its first read and lets its own dependent (the placement) launch at once."""
    gdc_wait()
    gdc_launch_dependents()
    _full_routing_row(logits, bias, selected, weights, eps, tl.program_id(0), EXPERTS=EXPERTS, TORCH_ORDER=TORCH_ORDER)


@triton.jit
def _ring_buddy_wide_meta_kernel(
    selected_ptr,  # [num_slots] int32 global expert ids
    weights_ptr,  # [num_slots] float32 routing weights
    local_ids_ptr,  # [num_slots] int32 out
    weights_bf16_ptr,  # [num_slots] bfloat16 out
    stats_ptr,  # [2 * RANKS] int32 out
    rank,
    num_slots,
    e2p_ptr,
    p2t_ptr,
    c2b_ptr,
    c2m_ptr,
    nnc_ptr,
    tnp_ptr,
    scratch_ptr,  # [4 * BLOCK] int32, the per-expert counters (zeroed here)
    SLOTS: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    """``_ring_buddy_assign_wide_kernel`` (the count rule the served > 128-row call runs, statement for statement),
    then ``_ring_buddy_assign_kernel``'s META table writer with TRIGGER at ``TILE``-token tiles: the stacked two-window
    call's prerouted tables, fenced before FC1 (whose prologue reads them before its dependency wait) may launch."""
    gdc_wait()
    tl.static_assert(BLOCK == 32 and RANKS * BLOCK == EXPERTS, "the tep8 ring of 32-expert blocks")
    s = tl.arange(0, SLOTS)
    smask = s < num_slots
    g = tl.load(selected_ptr + s, mask=smask, other=0)
    w = tl.load(weights_ptr + s, mask=smask, other=0.0)
    experts = tl.arange(0, EXPERTS)
    ranks = tl.arange(0, RANKS)
    counts = tl.histogram(g, EXPERTS) - tl.where(experts == 0, SLOTS - num_slots, 0)
    i_e = experts % BLOCK
    bit_e = tl.where(
        counts > 0,
        tl.full([EXPERTS], 1, tl.uint32) << i_e.to(tl.uint32),
        tl.zeros([EXPERTS], dtype=tl.uint32),
    )
    word = tl.reduce(tl.reshape(bit_e, [RANKS, BLOCK]), 1, _bit_or)  # [RANKS] uint32
    load = _popc(word, False)  # [RANKS]
    span = ranks + 1
    back = (ranks[:, None] - ranks[None, :] + RANKS) % RANKS  # [r, k]
    inarc = back[:, None, :] < span[None, :, None]  # [r, n, k]
    arc = tl.sum(tl.where(inarc, load[None, None, :], 0), axis=2)  # [r, n]
    need = tl.where(
        span[None, :] == RANKS,
        (arc + RANKS - 1) // RANKS,
        (arc + span[None, :]) // (span[None, :] + 1),
    )
    t = tl.max(tl.max(need, axis=1), axis=0)
    x = tl.max(tl.maximum(arc - span[None, :] * t, 0), axis=1)  # [RANKS]
    word_e = tl.reshape(tl.broadcast_to(word[:, None], [RANKS, BLOCK]), [EXPERTS])
    x_e = tl.reshape(tl.broadcast_to(x[:, None], [RANKS, BLOCK]), [EXPERTS])
    blk_e = experts // BLOCK
    above_e = _popc((word_e >> i_e.to(tl.uint32)) >> 1, False)
    er_e = (blk_e + (above_e < x_e).to(tl.int32)) % RANKS
    local_e = tl.where(
        er_e == rank,
        tl.where(blk_e == rank, i_e, BLOCK + i_e),
        2 * BLOCK + experts % (EXPERTS - 2 * BLOCK),
    )
    local = tl.gather(local_e, g, 0)  # [SLOTS]
    tl.store(local_ids_ptr + s, local, mask=smask)
    tl.store(weights_bf16_ptr + s, w.to(tl.bfloat16), mask=smask)

    # META (``_ring_buddy_assign_kernel``): the two-window call's routing tables at TILE-token tiles.
    WIN: tl.constexpr = 2 * BLOCK
    BINS: tl.constexpr = 2 * WIN
    MAXT: tl.constexpr = (SLOTS // 8 + TILE - 1) // TILE
    valid = smask & (local < WIN)
    eid = tl.where(valid, local, WIN)
    ev = tl.arange(0, BINS)
    cnt = tl.where(ev < WIN, tl.histogram(eid, BINS), 0)
    tiles = (cnt + TILE - 1) // TILE
    cta_end = tl.cumsum(tiles, axis=0)
    cta_off = cta_end - tiles
    nnc = tl.sum(tiles, axis=0)
    tl.store(scratch_ptr + ev, tl.zeros([BINS], dtype=tl.int32))
    tl.debug_barrier()
    pos = tl.atomic_add(scratch_ptr + eid, 1, mask=valid, sem="relaxed", scope="cta")
    e2p = tl.where(valid, tl.gather(cta_off, eid, 0) * TILE + pos, -1)
    tl.store(e2p_ptr + s, e2p, mask=smask)
    tl.store(p2t_ptr + e2p, s // 8, mask=valid)
    tt = tl.arange(0, MAXT)
    cta = cta_off[:, None] + tt[None, :]  # [BINS, MAXT]
    cmask = tt[None, :] < tiles[:, None]
    tl.store(c2b_ptr + cta, ev[:, None] + tt[None, :] * 0, mask=cmask)
    tl.store(c2m_ptr + cta, tl.minimum((cta + 1) * TILE, (cta_off * TILE + cnt)[:, None]), mask=cmask)
    tl.store(nnc_ptr, nnc)
    tl.store(tnp_ptr, nnc * TILE)
    tl.debug_barrier()
    _fence_acq_rel_gpu(nnc)
    gdc_launch_dependents()

    from_prev = ((ranks[:, None] + RANKS - 1) % RANKS) == ranks[None, :]
    x_prev = tl.sum(tl.where(from_prev, x[None, :], 0), axis=1)
    tl.store(stats_ptr + ranks, load)
    tl.store(stats_ptr + RANKS + ranks, load - x + x_prev)


# ---------------------------------------------------------------------------------------------------------------
# Host side.
# ---------------------------------------------------------------------------------------------------------------


def route(logits: torch.Tensor, bias: torch.Tensor, eps: float, torch_order: bool, pdl: bool):
    """``(selected, weights)`` as ``routing.apply`` computes them (< 512 rows: ``_full_routing_kernel`` at 4 warps).
    ``pdl``: the same body as a PDL dependent of the logits' producer (``_route_rows_kernel``); else the served kernel
    itself."""
    rows = logits.shape[0]
    assert 0 < rows < 512, rows
    selected = torch.empty((rows, TOP_K), device=logits.device, dtype=torch.int32)
    weights = torch.empty_like(selected, dtype=torch.float32)
    if pdl:
        _route_rows_kernel[(rows,)](
            logits,
            bias,
            selected,
            weights,
            eps,
            EXPERTS=EXPERTS,
            TORCH_ORDER=torch_order,
            num_warps=NUM_WARPS,
            launch_pdl=True,
        )
    else:
        from tensorrt_llm._torch.models.modeling_musespark_open import _full_routing_kernel

        _full_routing_kernel[(rows,)](
            logits,
            bias,
            selected,
            weights,
            eps,
            EXPERTS=EXPERTS,
            TORCH_ORDER=torch_order,
            num_warps=NUM_WARPS,
        )
    return selected, weights


def place_wide(selected: torch.Tensor, weights: torch.Tensor, rank: int, tile: int):
    """``ring_buddy_assign(selected, weights, rank, wide=True)`` plus the prerouted tables at ``tile``: ``(local_ids,
    weights_bf16, stats, meta)``."""
    rows = selected.shape[0]
    device = selected.device
    num_slots = selected.numel()
    local_ids = torch.empty_like(selected, dtype=torch.int32)
    weights_bf16 = torch.empty(selected.shape, dtype=torch.bfloat16, device=device)
    stats = torch.empty(2 * RANKS, dtype=torch.int32, device=device)
    sizes = meta_sizes(rows, 2 * BLOCK, tile)
    meta = {name: torch.empty(count, dtype=torch.int32, device=device) for name, count in sizes.items()}
    scratch = torch.empty(4 * BLOCK, dtype=torch.int32, device=device)
    meta["e2p"] = meta["e2p"].view(rows, TOP_K)
    _ring_buddy_wide_meta_kernel[(1,)](
        selected,
        weights,
        local_ids,
        weights_bf16,
        stats,
        rank,
        num_slots,
        *(meta[name] for name in META_FIELDS),
        scratch,
        SLOTS=max(16, triton.next_power_of_2(num_slots)),
        EXPERTS=EXPERTS,
        RANKS=RANKS,
        BLOCK=BLOCK,
        TILE=tile,
        num_warps=WIDE_NUM_WARPS,
        launch_pdl=True,
    )
    meta["rows"] = rows
    meta["tile"] = tile
    return local_ids, weights_bf16, stats, meta
