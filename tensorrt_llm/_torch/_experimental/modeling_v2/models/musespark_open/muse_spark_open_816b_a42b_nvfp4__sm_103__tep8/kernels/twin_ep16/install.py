# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``twin_ep16``: tep8x2_ep16's expert path (``TRTLLM_TWIN_EP16=builtin|ring`` with ``TRTLLM_TWIN_LOCKSTEP=1``).

Installed at weight load (``weights.install_loaded_features``), after the expert paths whose stacks it reads
(``replicated_experts``: every NVFP4 layer's ``_replicated_experts`` state) and before ``next_qkv_prefetch``'s wrapper,
which then wraps this one. Not a lever of the composition table: it exists only with the executor's twin lockstep,
which pairs this instance with a second one of the same deployment.

* ``Ep16Switch`` (``core._twin_ep16``): ``DecodeTarget`` arms it around a decode forward of ``TRTLLM_TWIN_EP16_ROWS``
  rows when the executor's verdict is a lockstep step -- or when there is no verdict (warmup and graph capture, which
  both instances run alike, in the same order). Armed, the layers' ring-buddy placements are off (their routing gives
  the plain top-8) and every hooked expert call runs over 16 ranks.
* each NVFP4 layer's expert forward (outermost so far): armed and given NVFP4 input with no scheduler finalize, it
  dispatches, places, runs the stacked NVFP4 call over both groups' rows and leaves the routing weights and row masks
  for the finalize; the layers' finalize workspace (``Ep16FinalizeWorkspace``, wrapping the installed one) finalizes the
  call right after it on the exchange. Anything else takes the wrapped forward, as before.

Every decision depends on the row count and the configuration only, so both instances decide alike.
"""

from __future__ import annotations

import contextlib
import types
from typing import Iterator, List, Optional

import torch

from tensorrt_llm._torch.pyexecutor import twin_lockstep
from tensorrt_llm._torch.utils import Fp4QuantizedTensor

from ...ops.moe import twin_ep16 as _ep16

ATTRIBUTE = "_finalize_ar_workspace"
MAX_TOKENS_ATTRIBUTE = "_finalize_ar_max_tokens"


class Ep16Switch:
    """What ``DecodeTarget`` arms (``core._twin_ep16``).

    Armed, the EP16 layers' fused-finalize bound (``_finalize_ar_max_tokens``, 128 at TP8 once finalize_two_shot bounds
    its unarmed calls) is raised to the band's top, so their 129..248-row calls reach the layers' finalize workspace
    (its ``finalize_chunked``) -- the EP16 finalize -- instead of the unfused finalize + all-reduce.
    """

    def __init__(self, workspace: "_ep16.TwinEp16Workspace", states: List[object], band, moes=()) -> None:
        self.workspace = workspace
        self.states = states
        self.moes = list(moes)
        self.lo, self.hi = band
        self.on = False

    def takes(self, rows: int) -> bool:
        if not (self.lo <= rows <= self.hi and self.workspace.takes(rows)):
            return False
        step = twin_lockstep.current_step()
        return step is None or step.lockstep

    @contextlib.contextmanager
    def armed(self) -> Iterator[None]:
        saved = [state.active for state in self.states]
        bounds = [getattr(moe, MAX_TOKENS_ATTRIBUTE, None) for moe in self.moes]
        self.on = True
        for state in self.states:
            state.active = False
        for moe, bound in zip(self.moes, bounds):
            setattr(moe, MAX_TOKENS_ATTRIBUTE, max(bound or 0, self.hi))
        try:
            yield
        finally:
            self.on = False
            for state, active in zip(self.states, saved):
                state.active = active
            for moe, bound in zip(self.moes, bounds):
                if bound is None:
                    delattr(moe, MAX_TOKENS_ATTRIBUTE)
                else:
                    setattr(moe, MAX_TOKENS_ATTRIBUTE, bound)
            if self.workspace.pending is not None:
                self.workspace.pending = None
                raise RuntimeError("tep8x2_ep16: an EP16 expert call had no finalize in its forward")


_NOTED = set()


def _note(message: str) -> None:
    """One INFO line per process and message (Python runs at warmup and capture only)."""
    if message not in _NOTED:
        _NOTED.add(message)
        from tensorrt_llm.logger import logger

        logger.info(f"[musespark_open] tep8x2_ep16: {message}")


def _wrap_experts(moe, switch: Ep16Switch, stacks, stacked_call) -> None:
    experts = moe.experts
    inner = experts.forward
    routing = experts.routing_method
    ws = switch.workspace

    def forward(self, x, router_logits, *args, do_finalize=True, **kwargs):
        if not switch.on:
            return inner(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        why = (
            "a scheduler finalize" if do_finalize or args
            else "BF16 or swizzled input" if not isinstance(x, Fp4QuantizedTensor) or x.is_sf_swizzled
            else "rows above the fused finalize" if x.fp4_tensor.shape[0] > getattr(moe, "_finalize_ar_max_tokens", 128)
            else None
        )
        if why is not None:
            _note(f"an armed expert call took the TEP8 path: {why}")
            return inner(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        rows = x.fp4_tensor.shape[0]
        if ws.pending is not None:
            raise RuntimeError("tep8x2_ep16: an EP16 expert call before the previous one's finalize")
        selected, weights = routing.apply(router_logits)
        if selected.dtype != torch.int32 or weights.dtype != torch.float32 or selected.shape != (rows, 8):
            # Decided by the routing's dtypes, the same on both instances.
            return inner(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        tables = None
        if ws.part is _ep16.Partition.TABLE:
            tables = getattr(moe, "_twin_ep16_tables", None)
            if tables is None:
                raise RuntimeError(f"{_ep16.PARTITION_ENV}=table: layer has no _twin_ep16_tables from a balancer")
        x2, ids2, w2 = ws.dispatch(x, selected.contiguous(), weights.contiguous())
        local, wbf16, mask = ws.place(ids2, w2, tables)
        outputs = stacked_call(stacks, x2, local, wbf16)
        if outputs is None:
            raise RuntimeError("tep8x2_ep16: the stacked NVFP4 call declined the 2R-row call")
        ws.pending = (w2, mask, None, rows)
        _note(f"first EP16 expert call: {rows} rows per group ({ws.part.value} placement)")
        return outputs

    experts.forward = types.MethodType(forward, experts)


def install(text_model, mapping) -> Optional[Ep16Switch]:
    """Hook every NVFP4 layer; returns the switch (also ``text_model._twin_ep16``), or None when the switch is off.

    Raises ``ValueError`` when ``TRTLLM_TWIN_EP16`` is set without the twin lockstep or without the stacks it reads.
    """
    part = _ep16.partition()
    if part is None:
        return None
    twin = twin_lockstep.get()
    if twin is None:
        raise ValueError(f"{_ep16.PARTITION_ENV} needs {twin_lockstep.ENABLE_ENV}=1 (a paired second instance)")
    from ..replicated_experts import ring_buddy as _ring_buddy
    from ...dispatch import LAUNCH_PDL

    layers = []
    for layer in text_model.layers:
        state = getattr(layer.feed_forward, "_replicated_experts", None)
        if state is None or state.kind != "nvfp4":
            continue
        if part is not _ep16.Partition.BUILTIN and state.windows < 2:
            raise ValueError("tep8x2_ep16 ring placement needs replicated_experts' two-window stacks")
        layers.append((layer, state))
    if not layers:
        raise ValueError("tep8x2_ep16: no NVFP4 layer has the replicated_experts stacks it runs on")
    ws = _ep16.TwinEp16Workspace(twin, mapping, part, pdl=LAUNCH_PDL)
    band = _ep16.row_band()
    switch = Ep16Switch(ws, [state for _, state in layers], band, [layer.feed_forward for layer, _ in layers])
    finalize = None
    for layer, state in layers:
        moe = layer.feed_forward
        window = 2 * _ring_buddy.BLOCK if state.windows >= 2 else _ring_buddy.BLOCK
        stacks = state.by_window[window]
        call = _ring_buddy._nvfp4_call(_ring_buddy._backend(moe), moe.experts.routing_method)
        _wrap_experts(moe, switch, stacks, call)
    # One finalize wrapper for every layer (the BF16 layers' calls pass through it).
    wrapped = getattr(text_model.layers[0].feed_forward, ATTRIBUTE, None)
    if wrapped is None:
        raise ValueError("tep8x2_ep16: the layers run no fused finalize workspace to wrap")
    finalize = _ep16.Ep16FinalizeWorkspace(wrapped, ws)
    for layer in text_model.layers:
        if getattr(layer.feed_forward, ATTRIBUTE, None) is not wrapped:
            raise ValueError(f"tep8x2_ep16: layer {layer.layer_idx} calls another finalize workspace")
        setattr(layer.feed_forward, ATTRIBUTE, finalize)
    text_model._twin_ep16 = switch
    # The band's decode graphs now exchange rows with the other instance: a band step forwarding alone runs eagerly.
    twin_lockstep.set_lockstep_graphs(True)
    _ep16.log_once(len(layers), part, band, ws)
    return switch
