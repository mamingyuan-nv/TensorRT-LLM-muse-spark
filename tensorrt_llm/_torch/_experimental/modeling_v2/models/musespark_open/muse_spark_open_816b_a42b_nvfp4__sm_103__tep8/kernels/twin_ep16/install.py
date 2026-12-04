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
import os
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
_PREROUTED = os.environ.get(_ep16.PREROUTED_ENV, "0") == "1"
#: ``TRTLLM_TWIN_EP16_PREROUTED_CHECK=1`` (diagnostic, default off; with the prerouted call): every eager prerouted call
#: (warmup, an eager step) also runs the stock call on the same inputs and compares each local slot's FC2 row bytes;
#: at each layer's first, also on synthetic rows of every row count of the band (``_check_prerouted``).
_PREROUTED_CHECK = _PREROUTED and os.environ.get("TRTLLM_TWIN_EP16_PREROUTED_CHECK", "0") == "1"
_CHECKED = {}
_SWEPT = set()
#: (device, rows) -> the expert op's per-slot index scratch of the prerouted call
_DUMMY = {}


def _prerouted_tactic(moe, stacks, x2):
    """The ``(tile, config)`` the stock runner call of these 2R rows on the 64-expert window runs (the autotuner's
    cached choice, else its fallback), or None (tuning, no prerouted op): ring_buddy's lookup without its tile limit."""
    from ..replicated_experts import ring_buddy as _rb

    from ...ops.moe import prerouted_experts as _pr

    if not _pr.available() or _rb._prerouted_ext("moe3") is None:
        return None
    backend = _rb._backend(moe)
    rows = x2.fp4_tensor.shape[0]
    key = ("ep16_tactic", x2.fp4_tensor.device.index, rows)
    if key in _DUMMY:
        return _DUMMY[key]
    from tensorrt_llm._torch.autotuner import AutoTuner

    if AutoTuner.get().is_tuning_mode:
        return None
    ids = torch.zeros((rows, 8), dtype=torch.int32, device=x2.fp4_tensor.device)
    wts = torch.zeros((rows, 8), dtype=torch.bfloat16, device=x2.fp4_tensor.device)
    saved = _rb._prerouted_tile
    _rb._prerouted_tile = lambda r: max(8, 1 << max(-(-r * 8 // 64) - 1, 0).bit_length())  # accept the fallback tile
    try:
        tactic = _rb._stock_tactic(
            x2, x2.scaling_factor.reshape(-1).view(torch.float8_e4m3fn), stacks, ids, wts,
            backend.w3_w1_weight.shape[-2] // 2, stacks["w3_w1_weight"].shape[0],
            moe.experts.routing_method.routing_method_type, _rb._act_type(backend), backend.max_num_tokens)
    finally:
        _rb._prerouted_tile = saved
    if tactic is not None and tactic[0] not in (8, 16, 32, 64, 128):
        tactic = None
    _DUMMY[key] = tactic
    _note(f"prerouted tactic for {rows} rows: {tactic}")
    return tactic


def _prerouted_call(moe, stacks, x2, local, wbf16, meta, tactic):
    """FC1 / FC2 of the 2R-row call on the placement's routing tables (``fp4_block_scale_moe_prerouted``)."""
    from ..replicated_experts import ring_buddy as _rb

    ext = _rb._prerouted_ext("moe3")
    if ext is None:
        return None
    backend = _rb._backend(moe)
    dev = x2.fp4_tensor.device
    rows = x2.fp4_tensor.shape[0]
    dummy = _DUMMY.get((dev, rows))
    if dummy is None:
        dummy = _DUMMY[(dev, rows)] = torch.zeros(rows * 8, dtype=torch.int32, device=dev)
    return ext.moe(
        x2.fp4_tensor, x2.scaling_factor.reshape(-1).view(torch.float8_e4m3fn),
        stacks["w3_w1_weight"], stacks["w3_w1_weight_scale"].view(torch.float8_e4m3fn),
        stacks["w2_weight"], stacks["w2_weight_scale"].view(torch.float8_e4m3fn),
        stacks["fc31_scale_c"], stacks["fc31_alpha"], stacks["fc2_alpha"],
        local, wbf16, meta["e2p"], meta["p2t"], meta["c2b"], meta["c2m"], meta["nnc"], meta["tnp"], dummy,
        256, 8, backend.w3_w1_weight.shape[-2] // 2, 0, stacks["w3_w1_weight"].shape[0],
        tactic[0], tactic[1], _rb._act_type(backend), False)


def _differ(outputs, stock, local, meta):
    """(local slots, slots whose FC2 row differs in any byte): each slot's row looked up through its call's
    expanded-to-permuted index (the prerouted call's e2p table; the stock triple's third tensor)."""
    if not isinstance(stock, (list, tuple)) or len(stock) != 3:
        raise RuntimeError("tep8x2_ep16 prerouted check: the stock call did not return the unfinalized triple")
    here = (local.reshape(-1) < 64).nonzero().flatten()
    a = outputs[0].index_select(0, meta["e2p"].reshape(-1).index_select(0, here).long())
    b = stock[0].index_select(0, stock[2].reshape(-1).index_select(0, here).long())
    return int(here.numel()), int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).any(dim=1).sum())


def _synthetic(x2, rows, seed):
    """``rows`` random rows shaped as ``x2``'s: FP4 bytes, block scales 0.125..0.94 (E4M3 0x20..0x37), uniform top-8
    over the 256 experts and their weights."""
    dev = x2.fp4_tensor.device
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    fp4 = torch.randint(0, 256, (rows,) + tuple(x2.fp4_tensor.shape[1:]), generator=g, device=dev,
                        dtype=torch.int32).to(torch.uint8)
    per = x2.scaling_factor.numel() // x2.fp4_tensor.shape[0]
    shape = (rows * per,) if x2.scaling_factor.dim() == 1 else (rows,) + tuple(x2.scaling_factor.shape[1:])
    sf = torch.randint(0x20, 0x38, shape, generator=g, device=dev, dtype=torch.int32).to(torch.uint8)
    xs = Fp4QuantizedTensor(fp4.view(x2.fp4_tensor.dtype), sf.view(x2.scaling_factor.dtype), is_sf_swizzled=False)
    ids = torch.rand((rows, 256), generator=g, device=dev).argsort(dim=1)[:, :8].to(torch.int32).contiguous()
    w = torch.rand((rows, 8), generator=g, device=dev).float().contiguous()
    return xs, ids, w


def _check_prerouted(moe, stacks, ws, switch, x2, local, wbf16, meta, outputs, stacked_call) -> None:
    """Byte comparison of the prerouted call's FC2 rows with the stock call's on the same inputs, slot by slot.

    Every eager prerouted call: its own rows. Once per layer, at its first: synthetic calls (``_synthetic``, this rank's
    placement of them) of every row count of the band, 2R = 2 lo .. 2 hi in steps of 16, so every tactic, every local
    expert and distinct rows are covered (warmup's rows are all alike). INFO lines with the running totals."""
    from tensorrt_llm.logger import logger

    rows = local.shape[0]
    n, d = _differ(outputs, stacked_call(stacks, x2, local, wbf16), local, meta)
    calls, slots, bad = _CHECKED.get(rows, (0, 0, 0))
    _CHECKED[rows] = (calls + 1, slots + n, bad + d)
    logger.info(f"[musespark_open] tep8x2_ep16: prerouted check, {rows} rows: {calls + 1} calls, {slots + n} local "
                f"slots, {bad + d} differ in any byte of their FC2 row")
    if id(moe) in _SWEPT:
        return
    _SWEPT.add(id(moe))
    sweep = []
    for rows2 in range(2 * switch.lo, 2 * switch.hi + 1, 16):
        xs, ids, w = _synthetic(x2, rows2, 1000003 * rows2 + len(_SWEPT))
        tactic = _prerouted_tactic(moe, stacks, xs)
        if tactic is None:
            sweep.append(f"{rows2}: no tactic")
            continue
        l2, b2, _, meta2 = ws.place(ids, w, None, tactic[0])
        syn = _prerouted_call(moe, stacks, xs, l2, b2, meta2, tactic)
        n, d = _differ(syn, stacked_call(stacks, xs, l2, b2), l2, meta2)
        total = _CHECKED.get(("synthetic", rows2), (0, 0))
        _CHECKED[("synthetic", rows2)] = (total[0] + n, total[1] + d)
        sweep.append(f"{rows2}: {n}/{d}")
    logger.info(f"[musespark_open] tep8x2_ep16: prerouted check, synthetic sweep, layer #{len(_SWEPT)} (2R: local slots / "
                f"differ) " + ", ".join(sweep))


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
        tactic = _prerouted_tactic(moe, stacks, x2) if _PREROUTED else None
        local, wbf16, mask, meta = ws.place(ids2, w2, tables, tactic[0] if tactic else 0)
        outputs = None
        if meta is not None:
            outputs = _prerouted_call(moe, stacks, x2, local, wbf16, meta, tactic)
            if _PREROUTED_CHECK and outputs is not None and not torch.cuda.is_current_stream_capturing():
                _check_prerouted(moe, stacks, ws, switch, x2, local, wbf16, meta, outputs, stacked_call)
        if outputs is None:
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
