# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The construct-hook installs of a composition, on the built-in text model.

``adopt_model`` runs the installers of ``CONSTRUCT_INSTALLERS`` whose fast path the plan
carries, in that tuple's order, before the core is re-classed. The order is fixed:
attention mixins on every layer, then the MoE mixin on the NVFP4 layers, then the
communication re-class on every layer's ``experts.comm``, then the logits-processor
re-class, then the side streams and events used inside graphs (created here, never
inside a capture). Each installer checks every layer before it adopts any, so a refusal
leaves the model untouched, and agrees its refusal over the eight ranks
(``dispatch.agreed_install``).

The attention fast paths re-class every layer's built-in ``MuseSparkOpenAttention`` as
``attention.Dep8Attention`` and set one attribute per path on the layers it applies to; the
op modules are imported here, inside the installers, so the target imports without a GPU.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Optional, Tuple

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

def _mapping(model: MuseSparkOpenModel) -> Any:
    """The model's mapping, whose TP group is all eight ranks under attention DP (the group
    every install refusal is agreed over); None for a stand-in without one."""
    mapping = getattr(getattr(model, "model_config", None), "mapping", None)
    if mapping is None and len(getattr(model, "layers", ())):
        mapping = getattr(model.layers[0], "mapping", None)
    return mapping


def _attentions(model: MuseSparkOpenModel) -> list:
    return [layer.self_attn for layer in model.layers]


def install_preattn_prep(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``preattn_prep``: every layer's pre-attention prep runs as the catalog ``preattn_prep``.

    Every layer is checked before any is re-classed, and the refusal is agreed over the
    eight ranks. Returns the op.

    Raises:
        ValueError: if a layer's prep is not the chain the op reproduces, or the built-in
            prep does not run the kernels it reproduces (agreed over the TP group).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        preattn_prep,
    )
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .attention import Dep8Attention, builtin_prep_kernel_mismatch

    attentions = _attentions(model)

    def install():
        mismatch = builtin_prep_kernel_mismatch()
        if mismatch is not None:
            raise ValueError(
                f"{_dispatch.TAG} dep8 preattn_prep reproduces flashinfer's CuTe-DSL RMSNorm and "
                f"cos/sin-cache RoPE, which the built-in prep does not run here: {mismatch}"
            )
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.prep_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 preattn_prep cannot replace the prep of "
                + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_prep = preattn_prep
            attention._d8_pdl = pdl
        return preattn_prep

    op = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 preattn_prep installed: the pre-attention prep of all "
        f"{len(attentions)} layers runs as the catalog preattn_prep (one launch, bitwise the "
        "built-in unfused prep) on projections of 1 to "
        f"{_attention_module().PREP_MAX_ROWS} rows"
    )
    return op


def install_attention_norm_gate(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``attention_norm_gate``: every layer's output norm + gate runs as ``norm_gate_retiled``
    (1..128 rows) or ``rmsnorm_gate`` (above), the built-in model's two bands, bitwise.

    Every layer is checked before any is re-classed; the refusal is agreed over the TP group.
    Returns the two ops.

    Raises:
        ValueError: if a layer's output gate is not the one the ops reproduce.
    """
    from .attention import Dep8Attention
    from .ops.attention.norm_gate_retiled import norm_gate_retiled
    from .ops.attention.rmsnorm_gate import rmsnorm_gate

    attentions = _attentions(model)

    def install():
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.norm_gate_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 attention_norm_gate cannot replace the output gate of "
                + "; ".join(refusals)
            )
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_norm_gate = (norm_gate_retiled, rmsnorm_gate)
        return norm_gate_retiled, rmsnorm_gate

    ops = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 attention_norm_gate installed: the output norm + gate of all "
        f"{len(attentions)} layers runs as norm_gate_retiled at 1..{_attention_module().NORM_GATE_SPLIT}"
        " rows and as rmsnorm_gate above (bitwise the built-in bands)"
    )
    return ops


def install_global_decode_splitkv(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``global_decode_splitkv``: the global (NoPE) layers' pure decode steps run the K/V append
    and the split-KV CuTe decode kernel (``kernels/global_decode_splitkv``).

    Installed on the global layers only; every one is checked before any is re-classed and
    the refusal is agreed over the TP group. Returns the global layers' indices.

    Raises:
        ValueError: if the model has no global layer or one cannot be served.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .attention import Dep8Attention
    from .kernels.global_decode_splitkv import decode as _decode
    from .ops.attention.decode_append_q8 import decode_append_q8
    from .ops.attention.global_decode_splitkv import global_decode_splitkv

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        if not attentions:
            raise ValueError(f"{_dispatch.TAG} dep8 global_decode_splitkv: the model has no global layer")
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.type_refusal(a) or _decode.decode_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_decode_splitkv cannot serve " + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_decode = _decode.LayerDecode(
                attention, decode_append_q8, global_decode_splitkv, pdl
            )
        return tuple(a.layer_idx for a in attentions)

    indices = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 global_decode_splitkv installed: the pure decode steps of the "
        f"{len(indices)} global layers {list(indices)} run the K/V append and the split-KV CuTe "
        "decode kernel (kv splits per batch size from SPLITS_BY_BATCH, fp8-P scale 2^8)"
    )
    return indices


def install_dense_gemm_table(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``dense_gemm_table``: every layer's qkv+gate, attention output, pooler and unpooler ``Linear``
    runs its 1..32-row calls on the kernel ``DENSE_GEMM_TABLE`` names (``kernels/dense_gemm_table``).

    Every projection is checked before any is re-classed; the refusal is agreed over the TP
    group. Returns the census of the text model's ``Linear`` modules outside the table that the
    built-in low-M dispatch can still reach (logged).

    Raises:
        ValueError: if a projection is not the built-in BF16 ``Linear`` of the table's shape.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .kernels.dense_gemm_table import linear as _linear
    from .kernels.dense_gemm_table import table as _table

    def install():
        return _linear.install(model, bool(get_env_enable_pdl()))

    count = _dispatch.agreed_install(_mapping(model), install)
    found = _linear.census(model)
    logger.info(
        f"{_dispatch.TAG} dep8 dense_gemm_table installed: {count} projections ({len(model.layers)} layers x "
        f"qkv, o_proj, pool, unpool) run their 1..{_table.MAX_ROWS}-row calls on named kernels, the same on "
        f"every rank ({_table.describe()}); text-model Linears the built-in low-M dispatch can still "
        f"reach: {_linear.describe_census(found)}"
    )
    return found


def _attention_module():
    from . import attention

    return attention


#: ``(fast path, install(text_model, plan, compute_capability) -> handle)`` for every fast
#: path the ``construct`` hook installs, in install order. The handle is what the core
#: keeps for the targets (``AdoptedLayers.installed``).
CONSTRUCT_INSTALLERS: Tuple[
    Tuple[str, Callable[[MuseSparkOpenModel, "_dispatch.Plan", Optional[Tuple[int, int]]], Any]],
    ...,
] = (
    ("preattn_prep", install_preattn_prep),
    ("attention_norm_gate", install_attention_norm_gate),
    ("global_decode_splitkv", install_global_decode_splitkv),
    ("dense_gemm_table", install_dense_gemm_table),
)


def install_fused_softcap(lm: Any, plan: "_dispatch.Plan", compute_capability=None) -> Any:
    """``fused_softcap``: the causal LM's logits processor runs its epilogue as ``ops/head/softcap``.

    ``lm`` is the built-in causal LM that owns ``logits_processor`` (the shell's ``llm``). The
    refusal is agreed over the TP group. Returns the op.

    Raises:
        TypeError: if the processor is not the built-in ``MuseSparkOpenLogitsProcessor``.
    """
    from .head import Dep8LogitsProcessor
    from .ops.head.softcap import softcap

    processor = getattr(lm, "logits_processor", None)

    def install():
        Dep8LogitsProcessor.adopt(processor)
        processor._d8_softcap = softcap
        return softcap

    op = _dispatch.agreed_install(_mapping(lm.model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 fused_softcap installed: the logits epilogue (FP32 cast, metap multiplier "
        f"{processor.logit_multiplier}, tanh soft cap {processor.soft_cap}) runs as one kernel"
    )
    return op


#: ``(fast path, install(causal_lm, plan, compute_capability) -> handle)`` for the construct-hook
#: fast paths that install on the causal LM's head side (its ``logits_processor``) rather than on
#: the text model, in install order; ``adopt_head`` runs them after ``adopt_model``.
HEAD_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan", Optional[Tuple[int, int]]], Any]], ...] = (
    ("fused_softcap", install_fused_softcap),
)


def adopt_head(
    lm: Any, plan: "_dispatch.Plan", compute_capability: Optional[Tuple[int, int]] = None
) -> Dict[str, Any]:
    """Install ``plan``'s head-side construct fast paths on the causal LM, in install order."""
    installed = {}
    for name, install in HEAD_INSTALLERS:
        if plan.enabled(name):
            installed[name] = install(lm, plan, compute_capability)
    return installed


@dataclasses.dataclass
class AdoptedLayers:
    """What ``adopt_model`` installed: each construct-hook fast path's handle, by name."""

    installed: Dict[str, Any] = dataclasses.field(default_factory=dict)


def adopt_model(
    model: MuseSparkOpenModel,
    plan: "_dispatch.Plan",
    compute_capability: Optional[Tuple[int, int]] = None,
) -> AdoptedLayers:
    """Install ``plan``'s construct-hook fast paths on the built-in text model, in install order.

    Raises:
        TypeError: if ``model`` is not exactly the built-in ``MuseSparkOpenModel``.
        ValueError: if the plan carries a construct-hook fast path without an installer,
            or a fast path of the plan cannot run on this model.
    """
    if type(model) is not MuseSparkOpenModel:
        raise TypeError(
            f"{_dispatch.TAG} dep8 installs on the built-in MuseSparkOpenModel, got "
            f"{type(model).__name__}"
        )
    missing = _dispatch.uninstallable(plan.paths, "construct", CONSTRUCT_INSTALLERS + HEAD_INSTALLERS)
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no construct installer for {missing}")
    adopted = AdoptedLayers()
    for name, install in CONSTRUCT_INSTALLERS:
        if plan.enabled(name):
            adopted.installed[name] = install(model, plan, compute_capability)
    return adopted
