# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``twin_ep``: the expert path of tep4x2_ep8 / tep4x4_ep16 (``TRTLLM_TWIN_EP=builtin|pair`` with
``TRTLLM_TWIN_LOCKSTEP=1``, TP4; ``TRTLLM_TWIN_GROUP=4`` for four instances).

Installed at weight load (``weights.install_loaded_features``), after the expert paths whose stacks it reads (the
owner-only window of ``persistent_experts`` / ``bf16_routed_experts``: every NVFP4 layer's ``_replicated_experts``
state) and before ``next_qkv_prefetch``'s wrapper, which then wraps this one. Not a lever of the composition table: it
exists only with the executor's twin lockstep, which pairs this instance with a second one of the same deployment.

* ``TwinEpSwitch`` (``core._twin_ep``): ``DecodeTarget`` arms it around a decode forward of ``TRTLLM_TWIN_EP_ROWS``
  rows when the executor's verdict is a lockstep step -- or when there is no verdict (warmup and graph capture, which
  both instances run alike, in the same order). Armed, every hooked expert call runs over the 8 ranks.
* each NVFP4 layer's expert forward (outermost so far): armed and given NVFP4 input with no scheduler finalize, it
  dispatches, places, runs the stacked NVFP4 call over both groups' rows on the rank's 64-expert window and leaves the
  routing weights and row masks for the finalize; the layers' finalize workspace (``TwinEpFinalizeWorkspace``,
  wrapping the installed one) finalizes the call right after it on the exchange. Anything else takes the wrapped
  forward, as before.

Every decision depends on the row count and the configuration only, so both instances decide alike.
"""

from __future__ import annotations

import contextlib
import types
from typing import Iterator, List, Optional

import torch

from tensorrt_llm._torch.pyexecutor import twin_lockstep
from tensorrt_llm._torch.utils import Fp4QuantizedTensor

from ...ops.moe import twin_ep as _ep

ATTRIBUTE = "_finalize_ar_workspace"
MAX_TOKENS_ATTRIBUTE = "_finalize_ar_max_tokens"


class TwinEpSwitch:
    """What ``DecodeTarget`` arms (``core._twin_ep``).

    Armed, the layers' fused-finalize bound (``_finalize_ar_max_tokens``) is at least the band's top, so their
    129..248-row calls reach the layers' finalize workspace (its ``finalize_chunked``) -- the exchange's finalize --
    instead of the unfused finalize + all-reduce.
    """

    def __init__(self, workspace: "_ep.TwinEpWorkspace", states: List[object], band, moes=()) -> None:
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
                raise RuntimeError("tep4x2_ep8: a twin expert call had no finalize in its forward")


_NOTED = set()


def _note(message: str) -> None:
    """One INFO line per process and message (Python runs at warmup and capture only)."""
    if message not in _NOTED:
        _NOTED.add(message)
        from tensorrt_llm.logger import logger

        logger.info(f"[musespark_open] tep4x2_ep8: {message}")


def _wrap_experts(moe, switch: TwinEpSwitch, stacks, stacked_call) -> None:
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
            else "rows above the fused finalize" if x.fp4_tensor.shape[0] > getattr(moe, MAX_TOKENS_ATTRIBUTE, 128)
            else None
        )
        if why is not None:
            _note(f"an armed expert call took the TEP4 path: {why}")
            return inner(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        rows = x.fp4_tensor.shape[0]
        if ws.pending is not None:
            raise RuntimeError("tep4x2_ep8: a twin expert call before the previous one's finalize")
        selected, weights = routing.apply(router_logits)
        if selected.dtype != torch.int32 or weights.dtype != torch.float32 or selected.shape != (rows, 8):
            # Decided by the routing's dtypes, the same on both instances.
            _note(f"an armed expert call took the TEP4 path: routing {selected.dtype} / {weights.dtype} "
                  f"{tuple(selected.shape)}")
            return inner(x, router_logits, *args, do_finalize=do_finalize, **kwargs)
        x2, ids2, w2 = ws.dispatch(x, selected.contiguous(), weights.contiguous())
        local, wbf16, mask = ws.place(ids2, w2)
        outputs = stacked_call(stacks, x2, local, wbf16)
        if outputs is None:
            raise RuntimeError("tep4x2_ep8: the stacked NVFP4 call declined the 2R-row call")
        ws.pending = (w2, mask, None, rows)
        _note(f"first twin expert call: {rows} rows per group ({ws.part.value} placement)")
        return outputs

    experts.forward = types.MethodType(forward, experts)


def install(text_model, mapping) -> Optional[TwinEpSwitch]:
    """Hook every NVFP4 layer; returns the switch (also ``text_model._twin_ep``), or None when the switch is off.

    Raises ``ValueError`` when ``TRTLLM_TWIN_EP`` is set without the twin lockstep, at a TP size other than 4, or
    without the owner-window stacks it reads.
    """
    part = _ep.partition()
    if part is None:
        return None
    twin = twin_lockstep.get()
    if twin is None:
        raise ValueError(f"{_ep.PARTITION_ENV} needs {twin_lockstep.ENABLE_ENV}=1 (a paired second instance)")
    if int(getattr(mapping, "tp_size", 0) or 0) not in _ep.GROUPS:
        raise ValueError(f"{_ep.PARTITION_ENV} is written for TP{_ep.GROUPS} on this target, not TP{mapping.tp_size}")
    from ..replicated_experts import ring_buddy as _ring_buddy
    from ...dispatch import LAUNCH_PDL

    layers = []
    for layer in text_model.layers:
        state = getattr(layer.feed_forward, "_replicated_experts", None)
        if state is None or state.kind != "nvfp4":
            continue
        if state.block != _ep.EXPERTS // mapping.tp_size or state.rank != mapping.tp_rank:
            raise ValueError(f"tep4x2_ep8: layer {layer.layer_idx}'s stack is not this rank's "
                             f"{_ep.EXPERTS // mapping.tp_size}-expert block")
        layers.append((layer, state))
    if not layers:
        raise ValueError("tep4x2_ep8: no NVFP4 layer has the owner-window stacks it runs on "
                         "(persistent_experts / replicated_experts)")
    ws = _ep.TwinEpWorkspace(twin, mapping, part, pdl=LAUNCH_PDL)
    band = _ep.row_band()
    switch = TwinEpSwitch(ws, [state for _, state in layers], band, [layer.feed_forward for layer, _ in layers])
    for layer, state in layers:
        moe = layer.feed_forward
        # The rank's own block: the first block of every stack (the owner-only window itself at TP4).
        stacks = {name: stack[: state.block] for name, stack in state.stacks.items()}
        call = _ring_buddy._nvfp4_call(_ring_buddy._backend(moe), moe.experts.routing_method)
        _wrap_experts(moe, switch, stacks, call)
    # One finalize wrapper for every layer (the BF16 layers' calls pass through it).
    wrapped = getattr(text_model.layers[0].feed_forward, ATTRIBUTE, None)
    if wrapped is None:
        raise ValueError("tep4x2_ep8: the layers run no fused finalize workspace to wrap")
    finalize = _ep.TwinEpFinalizeWorkspace(wrapped, ws)
    for layer in text_model.layers:
        if getattr(layer.feed_forward, ATTRIBUTE, None) is not wrapped:
            raise ValueError(f"tep4x2_ep8: layer {layer.layer_idx} calls another finalize workspace")
        setattr(layer.feed_forward, ATTRIBUTE, finalize)
    text_model._twin_ep = switch
    # The band's decode graphs now exchange rows with the other instance: a band step forwarding alone runs eagerly.
    twin_lockstep.set_lockstep_graphs(True)
    _ep.log_once(len(layers), part, band, ws)
    return switch
