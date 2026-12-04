# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter's weights asked of the L2 while its attention and all-reduces run (opt-in, default off).

``MUSESPARK_OPEN_SM103_TEP8_DRAFTER_L2_PREFETCH`` (sm_103 TEP8 under ``MUSESPARK_OPEN_SM103_TEP8_F11=1``, with
``drafter_block_decode``): in a block decode of the rows it takes (``1``: 40..128 rows, the blocks of 5..16
requests at K + 1 = 8; ``lo-hi``: lo..hi rows), ``block_decode.windowed_block_decode`` forks two L2 prefetches per
layer onto a stream of the drafter's own (``context_kv_fork.fork.dedicated_stream``):

* right after layer l's ``qkv_proj`` GEMM is launched: layer l's ``o_proj`` weight, its MLP convolution's
  ``kernel_projection`` weight, and the first ``MUSESPARK_OPEN_SM103_TEP8_DRAFTER_L2_PREFETCH_GATE_UP_MB`` MiB of its
  ``gate_up_proj`` weight (default 0). In front of those GEMMs run the query/key norm, the window attention, the
  all-reduce, the finish convolution and the norms, which read little from DRAM;
* right after layer l's ``down_proj`` GEMM is launched (its ``FixedTacticLinearMethod`` calls ``after_down``, before
  the all-reduce or the hop): layer l + 1's attention convolution ``kernel_projection`` and ``qkv_proj`` weights,
  ahead of the all-reduce, the finish convolution and the next norm.

Each prefetch is ``ops/gemm/dense_gemm.l2_prefetch`` (one ``cp.async.bulk.prefetch.L2`` per 32 KiB, a grid that exits
once the requests are issued). The side stream waits for the main stream at each fork, so a prefetch starts once
the GEMM launched before it completed and does not share DRAM with it; the main stream waits for the side stream
once, at the end of the forward. A prefetch reads nothing back and writes nothing (its sink is never stored): no
value of the step depends on it, the forward is bitwise the same.
"""

from __future__ import annotations

import functools
import os

import torch
from torch import nn

from tensorrt_llm.logger import logger

from ...sm107_defaults import sm103_tep8_f11 as _sm103_tep8_f11

ENV = "MUSESPARK_OPEN_SM103_TEP8_DRAFTER_L2_PREFETCH"
GATE_UP_ENV = "MUSESPARK_OPEN_SM103_TEP8_DRAFTER_L2_PREFETCH_GATE_UP_MB"
#: The rows ``1`` takes.
DEFAULT_ROWS = (40, 128)


def row_range() -> tuple[int, int] | None:
    """The block rows ``ENV`` asks for, or None (unset, ``0``, or the F11 switch off). The environment only."""
    value = os.environ.get(ENV, "").strip()
    if value in ("", "0") or not _sm103_tep8_f11():
        return None
    if value == "1":
        return DEFAULT_ROWS
    lo, sep, hi = value.partition("-")
    if not (sep and lo.isdigit() and hi.isdigit() and 1 <= int(lo) <= int(hi)):
        raise ValueError(f"{ENV}={value!r}: expected 1 or lo-hi rows")
    return int(lo), int(hi)


def gate_up_mib() -> int:
    """The MiB of each layer's ``gate_up_proj`` weight the first fork also asks for (``GATE_UP_ENV``, default 0)."""
    value = os.environ.get(GATE_UP_ENV, "").strip() or "0"
    if not value.isdigit():
        raise ValueError(f"{GATE_UP_ENV}={value!r}: expected a whole number of MiB")
    return int(value)


class DrafterL2Prefetch:
    """The per-layer prefetch lists, the side stream, and whether the current forward forks."""

    def __init__(self, draft_model: nn.Module, rows: tuple[int, int], gate_up: int) -> None:
        from ...ops.gemm.dense_gemm import PREFETCH_LANES, prefetch_programs
        from ..context_kv_fork.fork import dedicated_stream

        layers = draft_model.model.layers
        self.after_qkv_weights: list[tuple[torch.Tensor, ...]] = []
        self.after_down_weights: list[tuple[torch.Tensor, ...]] = []
        for index, layer in enumerate(layers):
            gate_up_weight = layer.mlp.gate_up_proj.weight
            gate_up_rows = min(
                gate_up_weight.shape[0],
                gate_up * 2**20 // (gate_up_weight.shape[1] * gate_up_weight.element_size()),
            )
            first = [
                layer.self_attn.o_proj.weight,
                draft_model.mlp_convs[index].kernel_projection.weight,
            ]
            if gate_up_rows:
                first.append(gate_up_weight[:gate_up_rows])
            self.after_qkv_weights.append(tuple(first))
            self.after_down_weights.append(
                ()
                if index + 1 == len(layers)
                else (
                    draft_model.attention_convs[index + 1].kernel_projection.weight,
                    layers[index + 1].self_attn.qkv_proj.weight,
                )
            )
        tensors = [t for ts in self.after_qkv_weights + self.after_down_weights for t in ts]
        for t in tensors:
            if not (
                t.is_cuda
                and t.is_contiguous()
                and t.data_ptr() % 16 == 0
                and (t.numel() * t.element_size()) % 16 == 0
            ):
                raise ValueError(
                    f"[musespark_open] {ENV}: a drafter weight is not a contiguous 16-byte aligned CUDA tensor "
                    f"({tuple(t.shape)} {t.dtype})"
                )
        lanes = (
            max(prefetch_programs(t.numel() * t.element_size()) for t in tensors) * PREFETCH_LANES
        )
        self.sink = torch.zeros(lanes, dtype=torch.int32, device=tensors[0].device)
        self.stream = dedicated_stream()
        self.rows = rows
        self.gate_up = gate_up
        #: Whether the forward in progress forks (set by ``begin``, cleared by ``end``).
        self.active = False
        self._forked = False
        #: Prefetch launches issued by this rank (a test counts them).
        self.launches = 0

    def begin(self, rows: int) -> bool:
        """A block decode of ``rows`` rows starts; whether it forks. Rank-uniform."""
        self.active = self.rows[0] <= rows <= self.rows[1]
        self._forked = False
        return self.active

    def _fork(self, tensors: tuple[torch.Tensor, ...]) -> None:
        from ...ops.gemm.dense_gemm import l2_prefetch

        if not tensors:
            return
        main = torch.cuda.current_stream()
        if main == self.stream:
            raise RuntimeError(f"[musespark_open] {ENV}: the drafter runs on its prefetch stream")
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            for tensor in tensors:
                l2_prefetch(tensor, self.sink)
        self._forked = True
        self.launches += len(tensors)

    def after_qkv(self, layer_idx: int) -> None:
        if self.active:
            self._fork(self.after_qkv_weights[layer_idx])

    def after_down(self, layer_idx: int, output: torch.Tensor) -> None:
        """``down_proj``'s post-GEMM hook (``spec_worker.FixedTacticLinearMethod``)."""
        if self.active:
            self._fork(self.after_down_weights[layer_idx])

    def end(self) -> None:
        """The block decode ends: the main stream waits for the prefetch stream if it forked."""
        if self._forked:
            torch.cuda.current_stream().wait_stream(self.stream)
        self._forked = False
        self.active = False


def install(draft_model: nn.Module) -> bool:
    """Attach ``DrafterL2Prefetch`` to the drafter when ``ENV`` asks for it; return whether this call attached it.

    Raises:
        ValueError: when ``ENV`` is set and the drafter lacks the DFlash 2 convolutions or the projections the plan
            prefetches.
    """
    rows = row_range()
    if rows is None or draft_model is None:
        return False
    if draft_model.__dict__.get("_drafter_l2_prefetch") is not None:
        return False
    if not getattr(draft_model, "has_block_conv", False):
        raise ValueError(f"[musespark_open] {ENV}: the drafter has no DFlash 2 block convolutions")
    try:
        state = DrafterL2Prefetch(draft_model, rows, gate_up_mib())
    except AttributeError as error:
        raise ValueError(
            f"[musespark_open] {ENV}: the drafter lacks a prefetched projection ({error})"
        ) from None
    for index, layer in enumerate(draft_model.model.layers):
        layer.mlp.down_proj._after_gemm = functools.partial(state.after_down, index)
    draft_model._drafter_l2_prefetch = state
    logger.info(
        f"[musespark_open] {ENV}: drafter weights prefetched to L2 on block decodes of {rows[0]}..{rows[1]} rows "
        f"(o_proj + MLP coefficients{f' + {state.gate_up} MiB of gate_up' if state.gate_up else ''} after qkv; "
        "next attention coefficients + qkv after down)"
    )
    return True
