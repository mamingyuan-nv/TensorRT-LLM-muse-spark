# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's post-expert finalize of a stack round, pushed straight into each source's combine-in buffer.

``as_kernels.cuh``'s ``fin2_kernel``: one CTA of 128 threads per dispatched row ``s * rmax + c``; each of its top-8
slots whose expert ran on this rank (``index`` in ``[0, gemm2 rows)``) contributes ``w * rmsnorm((1 + gain) *
gemm2_row)``; the FP32 sum is rounded once to BF16. The arithmetic is the sparse finalize's
(``ops/moe/finalize_bf16``'s ``sparse`` / ``hoisted`` kernels) as Triton 3.8 lowers it -- per thread 32 elements
of the 4,096 (the blocked layout: 8 per thread, 4 repetitions), the sum of squares as packed ``f32x2`` FMAs in
the lowering's order, the warp butterfly 16..1, the cross-warp ``(w0 + w2) + (w1 + w3)``, ``div.full.f32`` by
4,096, ``rsqrt.approx.ftz``, the slots accumulated in order by ``fma(normed, w, acc)`` from +0 -- so every stored
value is that kernel's. ``push`` stores a row that has a local slot into its source's ``CIN[parity][me][c]`` (64-bit
stores; a word equal to the combine's sentinel, only possible from a NaN quad, as ``0x7FFF`` x 4) and then resets the
row's dispatch chunks in this rank's LX copy to the sentinel; without ``push`` every row is written to ``out``.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HIDDEN = 4096
TOP_K = 8
#: The combine's CTAs per token in the fused kernel (512 16-B vectors of a row / 128 threads): the stack's
#: ``transport.COMBINE_SPLIT``.
FUSED_COMBINE_SPLIT = 4


@dataclasses.dataclass(frozen=True)
class FusedCombine:
    """The round's combine, run by the finalize's own kernel (gen lever ``a2a_fin_combine``: ``fin2c_kernel``): the
    arguments of ``ops/comm/a2a_stack_combine`` for this rank's ``local_num_tokens`` tokens into ``out``
    (``[local_num_tokens, 4096]`` BF16; None without tokens). The same polls, tree and sentinel restores as that
    combine with split ``FUSED_COMBINE_SPLIT``. ``prefetch`` (gen lever ``a2a_fin_prefetch``, default None): a contiguous
    tensor whose bytes the kernel asks the L2 for right after its dependency wait -- the weight of the projection
    after the combine; nothing is read back, no value changes."""

    workspace: torch.Tensor
    topk_target_offset: int
    topk_send_offset: int
    out: Optional[torch.Tensor]
    local_num_tokens: int
    timeout_cycles: int
    prefetch: Optional[torch.Tensor] = None


class FinalizePush(OpWrapper):
    """``row[t] = round(sum_k [local k] w[t,k] * rmsnorm((1 + gain) * gemm2[index[t,k]]))`` for every dispatched row
    of a round of ``ep_size x runtime_max_tokens_per_rank`` rows, pushed to its source (``push``) or written to
    ``out``.

    Fusion boundary: the expert runner producing ``gemm2`` is before; the stack's combine reading the combine-in
    buffers is after (``push``); with ``push`` the kernel is also the reset owner of the round's LX chunks.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="the smallest stack round at EP8 (160 dispatched rows: the sparse band's first)", spec=dict(rows=160)),
        Cell(why="a decode step of 32 requests per rank (256 dispatched rows)", spec=dict(rows=256)),
        Cell(why="1,024 rows (128 tokens per rank)", spec=dict(rows=1024)),
        Cell(why="the envelope's edge (2,048 rows: a DFlash verify step of 32 requests x 8 rows per rank)",
             spec=dict(rows=2048)),
        Cell(why="sanitized pad rows (every slot -1) among real rows: zeros, not pushed", spec=dict(rows=256, pad_rows=True)),
        Cell(why="wide dynamic range, underflowing and NaN / inf rows (the tree, the div and the rsqrt edges)",
             spec=dict(rows=256, values="edge")),
    )

    note = """
    Bitwise ``finalize_bf16``'s sparse and hoisted kernels (the served band of 160 and more dispatched rows) on
    every row, which the test checks against those kernels and the diag (CRITERIA of the study: 106,496 rows incl.
    wide range, tiny, overflow, NaN / inf). Not the tile kernel's (below 160 rows the built-in sums the slots in
    another order): the stack does not take those rounds. The tree is Triton 3.8's lowering of the sparse kernel;
    a Triton upgrade or a change of that kernel needs the diag again.

    PDL: the gain (a constant parameter) is loaded before ``griddepcontrol.wait``; with ``push`` the trigger follows
    the pushes (a CTA barrier), before the resets; without ``push`` the trigger is at exit (as the Triton kernel's)
    unless ``early_trigger`` (right after the wait).

    ``lean`` (gen lever ``a2a_finalize_lean``, default off): ``fin2_lean_kernel`` -- the same arithmetic in the same
    order, so the same stored values, pushes and resets -- with each slot's row slice loaded when it is reduced
    (``fin2_kernel`` keeps all 8 live: 224 registers, 2 CTAs per SM) and a persistent grid of at most 4 CTAs per SM
    walking the rows (the rows without a local slot no longer cost a CTA each); with ``push`` each CTA triggers after
    its last row's pushes.

    ``combine`` (gen lever ``a2a_fin_combine``, default None): ``fin2c_kernel`` -- the lean finalize's rows (the same
    values, pushes and resets), then, in the same CTAs, the combine's work on this rank's tokens (``shc_combine``'s
    polls, production tree and sentinel restores per token quarter), so the round's combine output is written here and
    the combine kernel is not launched. Needs ``push``; the grid is capped at the co-resident capacity (a CTA polls
    only after its pushes).
    """

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        gemm2_rows: int,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        lx: Optional[torch.Tensor],
        hop: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        push: bool,
        early_trigger: bool = False,
        pdl: bool = True,
        lean: bool = False,
        combine: Optional[FusedCombine] = None,
    ) -> Optional[torch.Tensor]:
        """``gemm2_output`` rows of 4,096 BF16 at unit stride, ``expanded_idx_to_permuted_idx`` / ``routing_weights``
        dense ``[ep * rmax, 8]``; ``lx`` / ``hop`` the symmetric regions (``push``) or None; ``out`` the
        ``[ep * rmax, 4096]`` BF16 output without ``push``. ``lean`` (gen lever ``a2a_finalize_lean``): the same
        values, pushes and resets from ``fin2_lean_kernel`` (fewer registers, a persistent grid). ``combine`` (gen
        lever ``a2a_fin_combine``): the lean finalize and the round's combine in one kernel, the combine output into
        ``combine.out``. Returns ``out``."""
        from ..comm._a2a import library

        lib = library.a2a_stack()
        f = lib.FinalizeArgs()
        f.g2, f.g2_rs = gemm2_output.data_ptr(), gemm2_output.stride(0)
        f.e2p, f.w, f.nw = expanded_idx_to_permuted_idx.data_ptr(), routing_weights.data_ptr(), norm_weight.data_ptr()
        f.out = out.data_ptr() if out is not None else 0
        f.lx0, f.lx_stride = (lx.data_ptr(), lx.stride(0)) if lx is not None else (0, 0)
        f.sy0, f.sy_stride = (hop.data_ptr(), hop.stride(0)) if hop is not None else (0, 0)
        f.eps, f.g2_rows = float(eps), int(gemm2_rows)
        f.me, f.ep, f.rmax, f.par = int(ep_rank), int(ep_size), int(runtime_max_tokens_per_rank), int(parity)
        f.flags, f.meta = 0, 1
        f.trig_mode = 0 if (push or early_trigger) else 1
        stream = torch.cuda.current_stream().cuda_stream
        if combine is not None:
            c = lib.CombineArgs()
            c.ws0, c.ws_stride = combine.workspace.data_ptr(), combine.workspace.stride(0)
            c.sy0, c.sy_stride = f.sy0, f.sy_stride
            c.comb_off = 0
            c.off_topk_target, c.off_topk_send = int(combine.topk_target_offset), int(combine.topk_send_offset)
            tokens = int(combine.local_num_tokens)
            c.out = combine.out.data_ptr() if (combine.out is not None and tokens > 0) else 0
            c.ep, c.me, c.L, c.rmax, c.hidden = f.ep, f.me, tokens, f.rmax, HIDDEN
            c.split, c.sig_fence = FUSED_COMBINE_SPLIT, 0
            c.timeout, c.stamps = int(combine.timeout_cycles), 0
            pf = combine.prefetch
            pf_ptr, pf_bytes = (pf.data_ptr(), pf.numel() * pf.element_size() // 16 * 16) if pf is not None else (0, 0)
            rc = lib.lib.dep8_a2a_stack_finalize_combine(lib.ctypes.byref(f), lib.ctypes.byref(c), pf_ptr,
                                                         pf_bytes if pf_ptr else 0, 1 if pdl else 0, stream)
            if rc != 0:
                raise RuntimeError(f"finalize_push: fused combine launch failed (rc={rc}; < 0: outside the envelope)")
            return out
        launch = lib.lib.dep8_a2a_stack_finalize_lean if lean else lib.lib.dep8_a2a_stack_finalize
        rc = launch(lib.ctypes.byref(f), 1 if push else 0, 1 if pdl else 0, stream)
        if rc != 0:
            raise RuntimeError(f"finalize_push: launch failed (rc={rc}; < 0: outside the kernel's envelope)")
        return out

    def reference(
        self,
        gemm2_output: torch.Tensor,
        gemm2_rows: int,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        lx: Optional[torch.Tensor],
        hop: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        push: bool,
        early_trigger: bool = False,
        pdl: bool = True,
        lean: bool = False,
        combine: Optional[FusedCombine] = None,
    ) -> torch.Tensor:
        """FP64: each local slot's row scaled by ``1 + gain``, RMS-normalized, weighted, summed; rounded once to
        BF16 (the rows the kernel writes or pushes; the regions, parity and launch flags are ignored; with ``combine``
        the combine's output is ``a2a_stack_combine``'s reference on the pushed rows)."""
        rows = routing_weights.reshape(-1, TOP_K).shape[0]
        index = expanded_idx_to_permuted_idx.reshape(rows, TOP_K).long()
        local = (index >= 0) & (index < int(gemm2_rows))
        g = gemm2_output[index.clamp(min=0)][..., :HIDDEN].double() * (norm_weight.double() + 1.0)
        normed = g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)
        w = routing_weights.reshape(rows, TOP_K).double() * local
        return (normed * w[..., None]).sum(dim=1).to(torch.bfloat16)

    def is_valid(
        self,
        gemm2_output: torch.Tensor,
        gemm2_rows: int,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        lx: Optional[torch.Tensor],
        hop: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        push: bool,
        early_trigger: bool = False,
        pdl: bool = True,
        lean: bool = False,
        combine: Optional[FusedCombine] = None,
    ) -> None:
        """The kernel reads one row stride, dense ``[rows, 8]`` index / weight buffers, 4,096 BF16 gain values, and
        writes dense BF16 rows; it bounds the index by ``gemm2_rows`` only."""
        rows = int(ep_size) * int(runtime_max_tokens_per_rank)
        if gemm2_output.dtype != torch.bfloat16 or gemm2_output.stride(-1) != 1 or gemm2_output.shape[-1] < HIDDEN:
            raise ValueError("finalize_push reads BF16 gemm2 rows of >= 4096 elements with unit stride")
        if int(gemm2_rows) > gemm2_output.shape[0]:
            raise ValueError("gemm2_rows bounds the index: it must not exceed the rows gemm2_output holds")
        if expanded_idx_to_permuted_idx.numel() != rows * TOP_K or not expanded_idx_to_permuted_idx.is_contiguous():
            raise ValueError(f"finalize_push reads a dense [{rows}, {TOP_K}] index")
        if routing_weights.numel() != rows * TOP_K or routing_weights.dtype != torch.bfloat16:
            raise ValueError(f"finalize_push reads dense [{rows}, {TOP_K}] BF16 weights")
        if norm_weight.numel() != HIDDEN or norm_weight.dtype != torch.bfloat16:
            raise ValueError("finalize_push reads a BF16 [4096] gain")
        if not push and (out is None or out.dtype != torch.bfloat16 or tuple(out.shape) != (rows, HIDDEN)
                         or not out.is_contiguous()):
            raise ValueError(f"finalize_push without push writes a dense BF16 [{rows}, {HIDDEN}] output")
        if push and (lx is None or hop is None):
            raise ValueError("finalize_push with push stores into the hop region and resets the LX region")
        if combine is not None:
            tokens = int(combine.local_num_tokens)
            if not push:
                raise ValueError("finalize_push's fused combine reduces pushed rows: it needs push")
            if not 0 <= tokens <= int(runtime_max_tokens_per_rank):
                raise ValueError("the fused combine's tokens lie outside 0 .. runtime_max_tokens_per_rank")
            if tokens and (combine.out is None or combine.out.dtype != torch.bfloat16
                           or tuple(combine.out.shape) != (tokens, HIDDEN) or not combine.out.is_contiguous()):
                raise ValueError(f"the fused combine writes a dense BF16 [{tokens}, {HIDDEN}] output")
            if combine.prefetch is not None and (not combine.prefetch.is_contiguous() or combine.prefetch.data_ptr() % 16):
                raise ValueError("the fused combine's L2 prefetch takes a contiguous, 16-byte aligned tensor")


finalize_push = FinalizePush()
