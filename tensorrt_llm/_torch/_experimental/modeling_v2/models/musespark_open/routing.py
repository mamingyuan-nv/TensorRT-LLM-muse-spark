# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a MuseSparkOpenOmniForCausalLM config lands. Read this file and you know.

``route`` is one forward-reading decision on three facts: the GPU, the model
and the parallel layout (TEP, or DEP: attention data-parallel over 8, 4 or 16 ranks with the experts
EP over the same ranks). When they do not fit, ``route`` raises ``NoTarget``
stating every fact it read. In ``auto`` the engine then uses the built-in
MuseSparkOpen implementation; in ``require`` it raises that error.

The checkpoint publishes ``MuseSparkForConditionalGeneration`` with
``model_type: muse_spark``; the config loader translates that layout into the
flat ``MuseSparkOpenConfig`` and writes ``MuseSparkOpenOmniForCausalLM`` as its
architecture, so ``_router_index`` keys on that name and every criterion below is
read off the flat config.

There is one TEP target per GPU architecture: ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep``
on sm103 and ``muse_spark_open_816b_a42b_nvfp4__sm_107__tep`` on sm107. They share no
code. Each claims every tensor-parallel size of its layout. The DEP target
``muse_spark_open_816b_a42b_nvfp4__sm_107__dep8`` (one target, its compositions per size and per
architecture, sm103 and sm107) claims attention DP over ``_DEP_SIZES`` ranks. Which fast paths a
deployment runs is the target's own decision at construction
(``dispatch.compose``): the composition of its tensor-parallel size when the GPU
topology and the speculative decoding mode are the ones the compositions are
written for, and the built-in forward through the target otherwise. So
``route`` decides on neither the speculative-decoding config nor the GPUs per node
(launcher state: the visible devices, or the tensor-parallel size under Ray),
and a deployment a target serves without fast paths still lands there.

When it returns the sm107 target, ``route`` applies that target's forced-acceptance
policy to the speculative config (``rs_common.apply_forced_policy_to_spec_config``:
under ``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` rejection sampling is off at
TP8, where the ``rejection_sampler`` fast path is built, unless that lever is
turned off; ``rs_common.policy_applies``). It is the engine's own config object,
and this is the one point the target sees it before the model loader deep-copies
the model config for the model. Elsewhere, and on sm103, the config is left as it is.

The quantization is not a criterion either: the open-format translation drops
the inline ``quantization_config`` (``hf_quant_config.json`` is the one copy the
engine reads, into ``ModelConfig.quant_config``), and ``route`` sees only the
pretrained config. An NVFP4 checkpoint is one of the preconditions the target
checks when it is built.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..._router_index import NoTarget

# The GPU architectures routed here, one target each: GB300 (sm103) and Vera Rubin
# (sm107). The sm107 target's compositions need the built-in fused kernels opted in
# (its ``dispatch.SM107_FUSED_KERNELS``).
_SM103 = (10, 3)
_SM107 = (10, 7)
#: The DEP target's architectures: sm103 and sm107, each with its own compositions (the DEP
#: target's ``modeling.TARGET_PATHS``; sm103's leaves out the sm107-only kernels and VR tables).
_DEP8_SMS = (_SM103, _SM107)
#: The attention-DP sizes the DEP target claims: eight ranks (``modeling.TARGET_PATHS``), four ranks
#: (``modeling.TARGET_PATHS_DEP4``), sixteen ranks (``modeling.TARGET_PATHS_DEP16``) and thirty-two ranks
#: (``modeling.TARGET_PATHS_DEP32``).
_DEP_SIZES = (8, 4, 16, 32)

# The checkpoint's config shape, read off the flat config; see the gpt_oss routing
# module for what shape-sniffing does and does not pin. The attention fields fix
# the attention operands, the MoE fields the expert operands, and the last two the
# layer pattern: every fourth layer, counted from the last, is a full-attention
# NoPE layer, and every other layer is a 2048-token sliding-window RoPE layer.
_SHAPE_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_experts",
    "moe_topk",
    "expert_hidden_size",
    "intermediate_size",
    "vocab_size",
    "sliding_window",
    "every_n_layers_nope",
)
_SHAPE = (62, 8192, 128, 16, 64, 256, 8, 4096, 4096, 202048, 2048, 4)


def _tep(m: Any) -> bool:
    """Attention heads tensor-parallel and experts expert-parallel over the same ranks,
    with one expert slice per rank and no attention data parallelism.

    The split decides which weights each rank loads and into which shapes, so it
    selects a target rather than a runtime branch. Any tensor-parallel size.
    """
    return (
        m.world_size == m.tp_size
        and m.moe_ep_size == m.tp_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and not m.enable_attention_dp
    )


def _dep(m: Any) -> bool:
    """Attention data-parallel over eight, four or sixteen ranks (``_DEP_SIZES``), experts EP over the same ranks.

    Attention DP decides which attention weights a rank loads (all 128/16 heads on every
    rank; the built-in model refuses sharded projections under it), so it selects a
    target, as in the deepseek dep4 routing (``models/deepseek_v3/routing.py``).
    """
    return (
        m.world_size in _DEP_SIZES
        and m.tp_size == m.world_size
        and m.moe_ep_size == m.world_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and m.enable_attention_dp
    )


#: GB300 TEP8 F11 (``muse_spark_open_816b_a42b_nvfp4__sm_103__tep8``): opt-in. Unset, sm103 TEP serves the
#: ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep`` target as before.
_SM103_TEP8_F11_ENV = "MUSESPARK_OPEN_SM103_TEP8_F11"


#: TPGEN (12-05): sm103 TEP16 through the F11 target, opt-in on top of the F11 switch (off by default).
_SM103_TEP16_ENV = "MUSESPARK_OPEN_SM103_TEP16"


def _sm103_tep8_f11(m: Any) -> bool:
    """sm103 TEP8 under ``MUSESPARK_OPEN_SM103_TEP8_F11=1``: the GB300 F11 target, its
    ``MUSESPARK_OPEN_SM103_TEP8_*`` / ``MUSESPARK_OPEN_TEP8_*`` switches read as the target reads them.
    TPGEN: also sm103 TEP16 under ``MUSESPARK_OPEN_SM103_TEP16=1`` (its composition is ``TARGET_PATHS[(103, 16)]``)."""
    import os

    if os.environ.get(_SM103_TEP8_F11_ENV, "") != "1":
        return False
    tp = int(m.tp_size)
    return tp == 8 or (tp == 16 and os.environ.get(_SM103_TEP16_ENV, "") == "1")


def apply_deployment_defaults(
    pretrained_config: Any, mapping: Any, compute_capability: Tuple[int, int], facts: Any
) -> None:
    """Before ``route``: the kernel switches this deployment runs unless its environment sets them
    (``deployment_defaults``). For TEP on sm103 / sm107, and on sm103 the DWDP context server and the
    attention-DP generation server."""
    shape = tuple(getattr(pretrained_config, name, None) for name in _SHAPE_FIELDS)
    if shape != _SHAPE:
        return
    cc = tuple(compute_capability)
    if not ((cc == _SM103 and (_tep(mapping) or _dwdp(mapping) or _dep(mapping))) or (cc == _SM107 and _tep(mapping))):
        return
    from . import deployment_defaults

    deployment_defaults.apply(compute_capability, mapping, facts)


def _dwdp(m: Any) -> bool:
    """One TP1 context instance of a DWDP group: all heads and, after the DWDP pull, all experts on one GPU.

    The same per-rank attention as attention DP, with no expert parallelism: DWDP pulls the peers' experts
    instead of dispatching tokens. It selects the DWDP target (``muse_spark_open_816b_a42b_nvfp4__sm_103__dwdp``), checked before
    ``_tep``, which a TP1 mapping also satisfies.
    """
    return (
        m.world_size == 1
        and m.tp_size == 1
        and m.moe_ep_size == 1
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and not m.enable_attention_dp
        and int(getattr(m, "dwdp_size", 1) or 1) > 1
    )


def route(
    pretrained_config: Any,
    mapping: Any,
    compute_capability: Tuple[int, int],
    spec_config: Optional[Any],
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    ``spec_config`` does not take part in the decision (see the module docstring);
    when the sm107 target is returned, its forced-acceptance policy is applied to it
    (at TP8 only).
    Each target is imported where it is returned, so declining costs no import of
    modeling code.

    Raises:
        NoTarget: the deployment is neither target's.
    """
    # A config without one of these fields is another assembly: it reads as None
    # and the shape does not match.
    shape = tuple(getattr(pretrained_config, name, None) for name in _SHAPE_FIELDS)

    # Muse-Spark-Open-816B-A42B on sm103 or sm107, tensor-parallel attention and
    # expert-parallel MoE over the same ranks.
    capability = tuple(compute_capability)

    # Muse-Spark-Open-816B-A42B on sm103 or sm107, data-parallel attention over eight, four or
    # sixteen ranks and expert-parallel MoE over the same ranks (disjoint from _tep: attention DP).
    if shape == _SHAPE and capability in _DEP8_SMS and _dep(mapping):
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8

    # A DWDP TP1 context instance on sm103: the DWDP target.
    if shape == _SHAPE and capability == _SM103 and _dwdp(mapping):
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_103__dwdp.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Dwdp
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Dwdp

    served = capability in (_SM103, _SM107) and shape == _SHAPE and _tep(mapping)
    if not served:
        raise NoTarget(
            f"compute capability {compute_capability}, "
            f"config shape {shape}, parallel ws={mapping.world_size} tp={mapping.tp_size} "
            f"pp={mapping.pp_size} cp={mapping.cp_size} moe_ep={mapping.moe_ep_size} "
            f"moe_tp={mapping.moe_tp_size} attention_dp={mapping.enable_attention_dp}; the "
            "musespark_open targets are Muse-Spark-Open-816B-A42B on sm103 and on sm107, "
            "attention tensor-parallel and the experts expert-parallel over the same ranks at "
            "any size (moe_tp 1, pp 1, cp 1, no attention DP), and DEP8 / DEP4 / DEP16 on sm103 and "
            "sm107 (attention DP over 8, 4 or 16 ranks, the experts EP over the same ranks, moe_tp 1, "
            "pp 1, cp 1)"
        )

    # One line per target, and at this depth, on purpose: the claims suite reads the
    # routed targets off `from .<target>.modeling import <Class>` lines, so the imports
    # cannot be wrapped to fit the line limit.
    if capability == _SM103:
        if _sm103_tep8_f11(mapping):
            # fmt: off
            # isort: off
            from .muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8
            # isort: on
            # fmt: on
            return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_103__tep.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep

    # fmt: off
    # isort: off
    from .muse_spark_open_816b_a42b_nvfp4__sm_107__tep.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep
    # isort: on
    # fmt: on
    from .muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.rs_sampler import rs_common

    major, minor = compute_capability
    rs_common.apply_forced_policy_to_spec_config(
        spec_config, 10 * int(major) + int(minor), mapping.tp_size
    )
    return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep
