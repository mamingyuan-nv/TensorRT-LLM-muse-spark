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


def install_context_gen_fmha(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``context_gen_fmha``: the global (NoPE) layers' pure context steps on a long prefix run the
    trtllm-gen generation kernel where the cost model predicts a gain (``kernels/context_gen_fmha``).

    Installed on the global layers only; every one is checked before any is re-classed, the
    route's engine entries are checked and flashinfer's trtllm-gen FMHA module is built and
    loaded here (not at the first routed call), and the refusal is agreed over the TP group.
    Returns the global layers' indices.

    Raises:
        ValueError: if the model has no global layer, one cannot be served, or the image
            lacks an entry of the route or cannot build its module.
    """
    from .attention import Dep8Attention
    from .kernels.context_gen_fmha import library as _library
    from .kernels.context_gen_fmha import route as _route
    from .ops.attention.context_gen_fmha import context_gen_fmha

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        if not attentions:
            raise ValueError(f"{_dispatch.TAG} dep8 context_gen_fmha: the model has no global layer")
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.type_refusal(a) or _route.context_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_gen_fmha cannot serve " + "; ".join(refusals)
            )
        missing = _library.missing_engine_entries()
        if missing is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 context_gen_fmha: {missing}")
        try:
            _library.warm_module()
        except Exception as error:  # a JIT build or cubin-index failure, on this rank
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_gen_fmha: flashinfer's trtllm-gen FMHA module "
                f"does not build here ({error!r})"
            ) from error
        kernel = _library.GenRouteKernel(context_gen_fmha)
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_ctx_fmha = _route.LayerContextFmha(attention, kernel)
        return tuple(a.layer_idx for a in attentions)

    indices = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 context_gen_fmha installed: the pure context steps of the "
        f"{len(indices)} global layers {list(indices)} run the trtllm-gen generation kernel where "
        f"the cost model predicts a gain of at least {_route_module().MIN_GAIN} (a prefix of at "
        "least 4 x the chunk), the built-in context kernel otherwise"
    )
    return indices


def install_context_fuse_fmha(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``context_fuse_fmha``: each global layer's context route (``context_gen_fmha``, installed first:
    ``depends_on``) is re-classed so that the owned FUSE kernel is its first choice where FUSE's cost
    model predicts a gain (``kernels/context_fuse_fmha``).

    Builds and loads the kernel's JIT library (the served MMA K, ``route.SERVED_MMA_K``), checks that
    the loaded kernel is the measured build (``library.check_kernel``: that MMA K's registers and local
    memory, the served dynamic shared memory), and runs the fold and the kernel once on a tiny synthetic layer (``kernel.warm_up``) before
    any layer changes; the refusal is agreed over the TP group. Returns the library's description.

    Raises:
        ValueError: if a global layer has no context route of ``context_gen_fmha`` or another head
            geometry, or the library fails to build, load, match the measured kernel or run (agreed
            over the TP group).
    """
    import torch

    from .kernels.context_fuse_fmha import kernel as _kernel
    from .kernels.context_fuse_fmha import route as _route
    from .kernels.context_gen_fmha import route as _gen_route
    from .ops.attention._fuse_fmha import library as _library
    from .ops.attention.context_fuse_fmha import context_fuse_fmha
    from .ops.attention.fold_q8 import fold_q8

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        missing = [
            a.layer_idx
            for a in attentions
            if type(getattr(a, "_d8_ctx_fmha", None)) is not _gen_route.LayerContextFmha
        ]
        if not attentions or missing:
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_fuse_fmha: global layers without the context route: {missing}"
            )
        refusals = [f"layer {a.layer_idx}: {why}" for a in attentions if (why := _route.fuse_refusal(a))]
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 context_fuse_fmha cannot serve " + "; ".join(refusals))
        try:
            lib = _library.library(_route.SERVED_MMA_K)
        except Exception as error:  # a build or load failure on this rank, agreed below
            raise ValueError(f"{_dispatch.TAG} dep8 context_fuse_fmha: the library did not load: {error!r}")
        wrong = _library.check_kernel(lib)
        if wrong is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 context_fuse_fmha: {wrong}")
        try:
            _kernel.warm_up(context_fuse_fmha, fold_q8, lib.mma_k)
        except Exception as error:  # a launch failure on this rank, agreed below
            raise ValueError(f"{_dispatch.TAG} dep8 context_fuse_fmha: the warm-up call failed: {error!r}")
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        fuse = _kernel.FuseKernel(context_fuse_fmha, fold_q8, lib.mma_k, sms)
        first = min(a.layer_idx for a in attentions)
        for attention in attentions:
            _route.LayerContextFmhaFuse.adopt(attention._d8_ctx_fmha, fuse, reporter=attention.layer_idx == first)
        regs, local, static, dyn, *_ = lib.kernel_info()
        return (
            f"library {lib.path.rsplit('/', 1)[-1]} (sources {lib.digest}), MMA K {lib.mma_k}, {regs} registers, "
            f"{local} B local, {static} B static + {dyn} B dynamic shared memory, {sms} SMs"
        )

    described = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 context_fuse_fmha installed: on the pure context steps of the {len(attentions)} "
        f"global layers {[a.layer_idx for a in attentions]} the owned FUSE kernel runs where its cost model "
        f"predicts a gain of at least {_fuse_route_module().MIN_GAIN} over the context route's other choices, "
        f"the context route's own choice otherwise; {described}"
    )
    return described


def _fuse_route_module():
    from .kernels.context_fuse_fmha import route

    return route


def _attention_module():
    from . import attention

    return attention


def _route_module():
    from .kernels.context_gen_fmha import route

    return route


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
    ("context_gen_fmha", install_context_gen_fmha),
    ("context_fuse_fmha", install_context_fuse_fmha),
)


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
    missing = _dispatch.uninstallable(plan.paths, "construct", CONSTRUCT_INSTALLERS)
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no construct installer for {missing}")
    adopted = AdoptedLayers()
    for name, install in CONSTRUCT_INSTALLERS:
        if plan.enabled(name):
            adopted.installed[name] = install(model, plan, compute_capability)
    return adopted
