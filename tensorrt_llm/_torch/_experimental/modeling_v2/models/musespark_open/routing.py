# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a MuseSparkOpenOmniForCausalLM config lands. Read this file and you know.

``route`` is one forward-reading decision on three facts: the GPU, the model
and the parallel layout. Two targets: TEP (attention tensor-parallel) and the DEP
target (attention data-parallel over eight ranks with the experts EP8 -- DEP8 --, over
four ranks with the experts EP4 -- DEP4 -- or over sixteen ranks with the experts EP16
-- DEP16; one target, its compositions per size).
When the facts fit neither, ``route`` raises ``NoTarget`` stating every fact it read. In ``auto``
the engine then uses the built-in MuseSparkOpen implementation; in ``require``
it raises that error.

The checkpoint publishes ``MuseSparkForConditionalGeneration`` with
``model_type: muse_spark``; the config loader translates that layout into the
flat ``MuseSparkOpenConfig`` and writes ``MuseSparkOpenOmniForCausalLM`` as its
architecture, so ``_router_index`` keys on that name and every criterion below is
read off the flat config.

The TEP target claims every tensor-parallel size of its layout; the DEP target
claims its three layouts (``_DEP_SIZES``). Which fast paths a deployment runs is the target's own
decision at construction
(``dispatch.compose``): the composition of its GPU architecture and
tensor-parallel size when the GPU topology and the speculative decoding mode
are the ones the compositions are written for, and the built-in forward
through the target otherwise. So
``route`` reads neither the speculative-decoding config nor the GPUs per node
(launcher state: the visible devices, or the tensor-parallel size under Ray),
and a deployment the target serves without fast paths still lands here.

The quantization is not a criterion either: the open-format translation drops
the inline ``quantization_config`` (``hf_quant_config.json`` is the one copy the
engine reads, into ``ModelConfig.quant_config``), and ``route`` sees only the
pretrained config. An NVFP4 checkpoint is one of the preconditions the target
checks when it is built.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..._router_index import NoTarget

# The GPU architectures the target is routed on: sm103 and sm107. Each has its own
# compositions (``modeling.TARGET_PATHS``); the sm107 ones need the built-in fused
# kernels opted in (``dispatch.SM107_FUSED_KERNELS``).
_SMS = ((10, 3), (10, 7))
#: The DEP8 target's architectures: sm103 and sm107, each with its own compositions (the DEP8
#: target's ``modeling.TARGET_PATHS``; sm103's leaves out the sm107-only kernels and VR tables).
_DEP8_SMS = ((10, 3), (10, 7))
#: The attention-DP sizes the DEP8 target claims: eight ranks (two nodes of four; ``modeling.TARGET_PATHS``), four
#: ranks (one node of four; ``modeling.TARGET_PATHS_DEP4``) and sixteen ranks (four nodes of four;
#: ``modeling.TARGET_PATHS_DEP16``). The target decides its fast paths per size.
_DEP_SIZES = (8, 4, 16)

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


def route(
    pretrained_config: Any,
    mapping: Any,
    compute_capability: Tuple[int, int],
    spec_config: Optional[Any],
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    ``spec_config`` is part of the routing signature and is not read here (see the
    module docstring). The target is imported where it is returned, so declining
    costs no import of modeling code.
    """
    # A config without one of these fields is another assembly: it reads as None
    # and the shape does not match.
    shape = tuple(getattr(pretrained_config, name, None) for name in _SHAPE_FIELDS)
    cc = tuple(compute_capability)

    # Each import below is one line, and at this depth, on purpose: the claims suite
    # reads the routed targets off `from .<target>.modeling import <Class>` lines, so
    # the import cannot be wrapped to fit the line limit.

    # Muse-Spark-Open-816B-A42B on sm103 or sm107, tensor-parallel attention and
    # expert-parallel MoE over the same ranks.
    if shape == _SHAPE and cc in _SMS and _tep(mapping):
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_103__tep.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep

    # Muse-Spark-Open-816B-A42B on sm103 or sm107, data-parallel attention over eight, four or sixteen ranks
    # and expert-parallel MoE over the same ranks.
    if shape == _SHAPE and cc in _DEP8_SMS and _dep(mapping):
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8

    raise NoTarget(
        f"compute capability {compute_capability}, "
        f"config shape {shape}, parallel ws={mapping.world_size} tp={mapping.tp_size} "
        f"pp={mapping.pp_size} cp={mapping.cp_size} moe_ep={mapping.moe_ep_size} "
        f"moe_tp={mapping.moe_tp_size} attention_dp={mapping.enable_attention_dp}; the "
        "musespark_open targets are Muse-Spark-Open-816B-A42B as TEP (sm103 or sm107, attention "
        "tensor-parallel and the experts expert-parallel over the same ranks at any size, "
        "moe_tp 1, pp 1, cp 1, no attention DP) and DEP8 / DEP4 / DEP16 (sm103 or sm107, attention DP over 8, 4 "
        "or 16 ranks, the experts EP over the same ranks, moe_tp 1, pp 1, cp 1)"
    )
