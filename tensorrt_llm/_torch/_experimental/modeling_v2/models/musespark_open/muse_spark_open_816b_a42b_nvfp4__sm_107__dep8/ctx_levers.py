# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ctx levers: prefill-step speed levers of the dep8 target, each on only when named.

A ctx lever is not a fast path (the contract of ``gen_levers`` and of ``levers``' lossy levers): it is in no
``dispatch.FAST_PATHS`` entry, no ``TARGET_PATHS`` composition and no ``Plan``, so the plan, the composition log
line and every gate of the accepted compositions are the same with or without it. It is on only for a deployment
whose environment names it::

    MUSESPARK_OPEN_DEP8_CTX_LEVERS=<lever>[,<lever>...]   unset or empty: no ctx lever

Every ctx lever is bitwise: it changes which kernel or kernel configuration computes a result, never the result
(V/ctxkern/PREREG_s8ck.md: each is gated by a bitwise unit cell before any served run).

* ``bf16_expert_tactics``: the two BF16-expert layers (0 and 61: the checkpoint's quantization exclusions, which keep
  the built-in MoE call through FlashInfer's TRTLLM-Gen BF16 MoE) run the FlashInfer BF16 MoE op with the tactic
  ``BF16_EXPERT_TACTICS`` names for the call's dispatched rows instead of the one FlashInfer's autotuner returns.
  Untuned, that autotuner falls back to the tile-64 kernel (``bmm_Bfloat16_..._t128x64x128...``, 1.6-1.8 PF/s at the
  64,000-row prefill call, S8b nsys 977814); tile 128, config 0 computes the same products in the same K order
  (no split-K) and is bitwise equal to it (the s8ck G0 cell, V/out/s8ck/g0bf16fix_*: every band from 2,048 to 8,192
  tokens per rank, uniform and 1.42-hot routing, 0 differing elements, deterministic; the fastest of the 8 tactics the
  runner lists at every band from 16,384 dispatched rows: 64,000 rows 4,733 -> 2,588 us uniform, 6,448 -> 4,009 hot; [128, 0] fastest in 8 of 10 cells, within 0.7 % in the other 2). The tactic is named only inside the two layers' own
  ``run_moe`` (a scoped answer of FlashInfer's ``AutoTuner.choose_one`` for the op ``flashinfer::trtllm_bf16_moe``),
  so no other op and no other layer sees it. A named tactic the runner does not list for the call raises.
* ``finalize_c14``: the MoE finalize of the prefill call (``finalize_in_workspace``'s sparse band, above 512
  dispatched rows) runs the C14 CUDA kernel (``ops/moe/finalize_c14``, port of p2/pf_finalize C14: more rows in
  flight per SM, the same arithmetic operation for operation) instead of the Triton sparse kernel; every other band
  and layout stays ``finalize_bf16``. Bitwise (lab 266/266; the s8ck G0 cell against this tree's Triton kernel); in
  the lab 89-92 vs 170-174 us per 64,000-row call. Installed where ``finalize_in_workspace`` installed
  ``finalize_bf16`` (the flat chain's ``_d8_finalize`` and the BF16-expert layers' ``WorkspaceFinalize.op``); named
  without that fast path, it raises. Its library is built and checked at construction, agreed over the TP group.
* ``fuse_regbal``: the K = 64 build of the ``context_fuse_fmha`` library (the 16 global layers' owned FMHA) carries
  the REGBAL register split (``ops/attention/_fuse_fmha/library.py`` ``REGBAL_DEFINES``; ``setmaxnreg`` 224 / 56):
  the same instructions and math, bitwise equal to the served build (s6d_rb RB-B, 78 rows). The library reads the
  name itself when it is built (``library.regbal_named``); this module only checks, at construction, that the
  composition has ``context_fuse_fmha`` (named without it, it raises).
* ``prep_vec``: every attention module that runs the catalog ``preattn_prep`` (``install_preattn_prep``'s
  ``Dep8Attention._d8_prep``) runs ``ops/attention/preattn_prep_vec`` instead: the same call, whose rows above the
  op's kernel switch (the context steps) run ``_preattn_prep_rows_vec_kernel`` (each lane's eight elements one 16-byte
  load and store instead of eight 2-byte ones; the same arithmetic in the same order), the catalog op itself at or
  below it, with the rows per program its ``PREP_VEC_BANDS`` names (context steps 32 x 4; the gen lever prep_rows' 33..512-row
  verify steps 16 x 2). Bitwise (V/ctxkern/PREREG_s8ck2.md G0: 448 / 448 cells; the gen band's G0: 2,112 / 2,112); 8,000
  rows 107.0 -> 62.9 us RoPE, 94.9 -> 59.7 us NoPE. Named without the ``preattn_prep`` fast path, it raises.

The image's fused Torch-order routing above 128 rows is the gen lever ``route_fused`` (``gen_levers``); a ctx
deployment that wants it names it in ``MUSESPARK_OPEN_DEP8_GEN_LEVERS`` (it reads no role).

An unknown lever raises; nothing is silently ignored. A process with no ctx lever named runs no ctx lever code.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_CTX_LEVERS"

#: Every ctx lever, in install order.
LEVERS: Tuple[str, ...] = ("bf16_expert_tactics", "finalize_c14", "fuse_regbal", "prep_vec")

#: FlashInfer's op name of the BF16 MoE call (``flashinfer.fused_moe.core.trtllm_bf16_moe_op``'s ``choose_one``).
BF16_MOE_OP = "flashinfer::trtllm_bf16_moe"
#: (fewest dispatched rows, (tile, config)): the first entry whose bound the call reaches names its tactic; a call
#: below every bound keeps the autotuner's answer. Entries are admitted only where the lab cell measured the tactic
#: bitwise and faster than the default at the band's ends (PREREG_s8ck G0). 16,384 = 8 ranks x 2,048 tokens.
BF16_EXPERT_TACTICS: Tuple[Tuple[int, Tuple[int, int]], ...] = ((16384, (128, 0)),)
#: The hidden width of the two layers' expert input (the pooled 4,096).
BF16_EXPERT_HIDDEN = 4096


def _items(value) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(part.strip().lower() for part in (value or "").split(",") if part.strip()))


def requested(environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The ctx levers ``ENV`` names, in ``LEVERS`` order.

    Raises:
        ValueError: for a name that is not a ctx lever.
    """
    names = _items(environ.get(ENV))
    unknown = sorted(set(names) - set(LEVERS))
    if unknown:
        raise ValueError(f"{_dispatch.TAG} dep8 {ENV}: not ctx levers {unknown}; the ctx levers are {list(LEVERS)}")
    return tuple(name for name in LEVERS if name in names)


def enabled(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Whether ``ENV`` names the ctx lever ``name``."""
    if name not in LEVERS:
        raise ValueError(f"{_dispatch.TAG} dep8 ctx lever {name!r} does not exist; the ctx levers are {list(LEVERS)}")
    return name in requested(environ)


# ----------------------------------------------------------------------------------------------- bf16_expert_tactics


def bf16_tactic_for(rows: int, table: Sequence[Tuple[int, Tuple[int, int]]] = BF16_EXPERT_TACTICS) -> Optional[Tuple[int, int]]:
    """The tactic the table names for a BF16 MoE call of ``rows`` dispatched rows, or None (the autotuner's)."""
    for low, tactic in sorted(table, reverse=True):
        if rows >= low:
            return tactic
    return None


def _call_rows(inputs: Sequence[Any]) -> int:
    """The dispatched rows of a FlashInfer BF16 MoE call: its 2-D BF16 hidden states (``BF16_EXPERT_HIDDEN`` wide)."""
    for tensor in inputs:
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.dim() == 2
            and tensor.dtype == torch.bfloat16
            and tensor.shape[-1] == BF16_EXPERT_HIDDEN
        ):
            return int(tensor.shape[0])
    raise RuntimeError(f"{_dispatch.TAG} dep8 bf16_expert_tactics: no [rows, {BF16_EXPERT_HIDDEN}] BF16 input in the call")


class Bf16ExpertTactics:
    """The scoped tactic of one BF16-expert layer's FlashInfer MoE call (``bf16_expert_tactics``)."""

    def __init__(self, leaf: Any, table: Sequence[Tuple[int, Tuple[int, int]]] = BF16_EXPERT_TACTICS):
        self.leaf = leaf
        self.table = tuple(table)
        self.run_moe = leaf.run_moe  # the leaf's own bound method
        self.checked: Dict[Tuple[int, Tuple[int, int]], bool] = {}

    def __call__(self, ctx: Any, **kwargs: Any) -> Any:
        from flashinfer.autotuner import AutoTuner

        tuner = AutoTuner.get()
        saved = tuner.__dict__.get("choose_one")  # an instance-level answer someone else set, or None
        base = tuner.choose_one

        def choose_one(custom_op, runners, tuning_config, inputs, **kw):
            if custom_op == BF16_MOE_OP:
                rows = _call_rows(inputs)
                tactic = bf16_tactic_for(rows, self.table)
                if tactic is not None:
                    self._check(runners[0], inputs, rows, tactic)
                    return runners[0], list(tactic)
            return base(custom_op, runners, tuning_config, inputs, **kw)

        tuner.choose_one = choose_one
        try:
            return self.run_moe(ctx, **kwargs)
        finally:
            if saved is None:
                tuner.__dict__.pop("choose_one", None)
            else:
                tuner.choose_one = saved

    def _check(self, runner: Any, inputs: Sequence[Any], rows: int, tactic: Tuple[int, int]) -> None:
        key = (rows, tactic)
        if key in self.checked:
            return
        listed = {tuple(int(v) for v in t) for t in runner.get_valid_tactics(list(inputs), None)}
        if tuple(tactic) not in listed:
            raise RuntimeError(
                f"{_dispatch.TAG} dep8 bf16_expert_tactics: the FlashInfer BF16 MoE runner does not list tactic "
                f"{list(tactic)} for a {rows}-row call (it lists {sorted(listed)})"
            )
        self.checked[key] = True


def install_bf16_expert_tactics(text_model: Any, quant_config: Any) -> Tuple[int, ...]:
    """``bf16_expert_tactics``: the BF16-expert layers' leaf ``run_moe`` runs inside ``Bf16ExpertTactics``. Returns
    the layer indices. Every layer is checked before any changes; the refusal is agreed over the TP group.

    Raises:
        ValueError: when no BF16-expert layer exists, or one's leaf is not FlashInfer's TRTLLM-Gen BF16 MoE.
    """
    from .kernels.flat_moe import bf16_expert_layer
    from .layers import _mapping

    layers = [
        (index, layer.feed_forward)
        for index, layer in enumerate(getattr(text_model, "layers", ()))
        if bf16_expert_layer(index, quant_config)
    ]

    def install():
        refusals = []
        if not layers:
            refusals.append("the model has no BF16-expert layer")
        for index, moe in layers:
            leaf = getattr(getattr(moe, "experts", None), "backend", None)
            if type(leaf).__name__ != "FlashinferTrtllmGenBf16Impl":
                refusals.append(f"layer {index}'s expert leaf is {type(leaf).__name__}, not FlashinferTrtllmGenBf16Impl")
        try:
            from flashinfer.autotuner import AutoTuner  # noqa: F401
        except Exception as exc:  # pragma: no cover - image dependency
            refusals.append(f"flashinfer.autotuner is not importable ({exc})")
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever bf16_expert_tactics cannot serve: " + "; ".join(refusals))
        for _, moe in layers:
            leaf = moe.experts.backend
            if not isinstance(leaf.__dict__.get("run_moe"), Bf16ExpertTactics):
                leaf.run_moe = Bf16ExpertTactics(leaf)
        return tuple(index for index, _ in layers)

    return _dispatch.agreed_install(_mapping(text_model), install)


# ------------------------------------------------------------------------------------------------------ finalize_c14


def install_finalize_c14(text_model: Any) -> int:
    """``finalize_c14``: ``finalize_c14`` replaces ``finalize_bf16`` on every layer ``finalize_in_workspace`` gave it
    (the flat chain's ``_d8_finalize``, the BF16-expert layers' ``WorkspaceFinalize.op``). Returns how many. The library
    is built, loaded and checked (``check_kernel``) on every rank first; the refusal is agreed over the TP group.

    Raises:
        ValueError: when no layer runs ``finalize_bf16`` (``finalize_in_workspace`` is not composed) or the loaded
            kernel is not the measured build.
    """
    from .layers import _mapping
    from .moe import WorkspaceFinalize
    from .ops.moe._finalize_c14 import library as _library
    from .ops.moe.finalize_bf16 import finalize_bf16
    from .ops.moe.finalize_c14 import finalize_c14

    mapping = _mapping(text_model)
    lib = _library.load_agreed(mapping)
    sites = []
    for layer in getattr(text_model, "layers", ()):
        moe = getattr(layer, "feed_forward", None)
        if getattr(moe, "_d8_finalize", None) is finalize_bf16:
            sites.append((moe, "_d8_finalize"))
        hook = getattr(getattr(moe, "experts", None), "unfinalized_combine_fn", None)
        if isinstance(hook, WorkspaceFinalize) and hook.op is finalize_bf16:
            sites.append((hook, "op"))

    def install():
        refusals = []
        if not sites:
            refusals.append("no layer runs finalize_bf16 (the finalize_in_workspace fast path is not composed)")
        why = _library.check_kernel(lib)
        if why is not None:
            refusals.append(why)
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever finalize_c14 cannot serve: " + "; ".join(refusals))
        for obj, attr in sites:
            setattr(obj, attr, finalize_c14)
        return len(sites)

    return _dispatch.agreed_install(mapping, install)


# ---------------------------------------------------------------------------------------------------------- prep_vec


def install_prep_vec(text_model: Any) -> int:
    """``prep_vec``: ``preattn_prep_vec`` replaces the catalog ``preattn_prep`` on every attention module that runs it
    (``Dep8Attention._d8_prep``). Returns how many. The refusal is agreed over the TP group.

    Raises:
        ValueError: when no attention module runs the catalog op (the ``preattn_prep`` fast path is not composed).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep

    from .layers import _mapping
    from .ops.attention.preattn_prep_vec import preattn_prep_vec

    attentions = [
        attention
        for attention in (getattr(layer, "self_attn", None) for layer in getattr(text_model, "layers", ()))
        if getattr(attention, "_d8_prep", None) is preattn_prep
    ]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever prep_vec cannot serve: no attention module runs the catalog "
                "preattn_prep (the preattn_prep fast path is not composed)"
            )
        for attention in attentions:
            attention._d8_prep = preattn_prep_vec
        return len(attentions)

    return _dispatch.agreed_install(_mapping(text_model), install)


# ------------------------------------------------------------------------------------------------------- construct


def construct_ctx_levers(text_model: Any, model_config: Any, plan: Any, environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The ctx levers ``ENV`` names, on the adopted text model (after the plan's construct installers). Returns the
    names it installed or checked; logs one INFO line when any is named.

    Raises:
        ValueError: for an unknown lever, ``fuse_regbal`` named without ``context_fuse_fmha`` in the plan, or an
            installer's (agreed) refusal.
    """
    names = requested(environ)
    if not names:
        return ()
    done = []
    if "bf16_expert_tactics" in names:
        quant_config = getattr(model_config, "quant_config", None)
        indices = install_bf16_expert_tactics(text_model, quant_config)
        done.append("bf16_expert_tactics")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever bf16_expert_tactics: BF16-expert layers {list(indices)} name the FlashInfer "
            f"BF16 MoE tactic {[(low, list(t)) for low, t in BF16_EXPERT_TACTICS]} (fewest dispatched rows, tactic)"
        )
    if "finalize_c14" in names:
        count = install_finalize_c14(text_model)
        done.append("finalize_c14")
        logger.info(f"{_dispatch.TAG} dep8 ctx lever finalize_c14: {count} finalize sites run the C14 kernel in the sparse band")
    if "fuse_regbal" in names:
        if "context_fuse_fmha" not in tuple(getattr(plan, "paths", ()) or ()):
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever fuse_regbal needs the context_fuse_fmha fast path")
        done.append("fuse_regbal")
    if "prep_vec" in names:
        count = install_prep_vec(text_model)
        done.append("prep_vec")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever prep_vec: {count} attention modules run preattn_prep_vec (16-byte accesses "
            "above the kernel switch, bitwise the catalog preattn_prep)"
        )
    logger.info(f"{_dispatch.TAG} dep8 ctx levers ({ENV}): named {list(names)}; installed / checked {done} (CTX LEVER, not a fast path)")
    return tuple(done)
