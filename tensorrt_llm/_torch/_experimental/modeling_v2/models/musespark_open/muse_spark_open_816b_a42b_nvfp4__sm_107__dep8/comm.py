# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE communication of every layer: the built-in one-sided NVLink object, unchanged.

Under attention data parallelism with moe_tp 1 the built-in ``ConfigurableMoE`` of every
layer -- the 60 NVFP4 layers and the two BF16 layers alike -- builds an
``NVLinkOneSided`` communication object (``experts.comm``) that dispatches each rank's
rows to the experts' owners and combines the finalized rows back. Every dispatch and
combine of this target goes through those objects; that is a precondition of every
composition (``dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER``), checked here.

The rule that keeps the eight ranks' collectives symmetric, which every later change to
this communication follows: the protocol of a round is chosen inside the communication
object, from facts every rank agrees on (the round's ``runtime_max_tokens_per_rank``, the
maximum of all ranks' token counts, and the layer's own construction facts), never by
the target that runs the step. Ranks in different phases of one step -- one rank's
``PrefillTarget`` beside another's ``DecodeTarget`` -- then issue the same collectives in
the same order.
"""

from __future__ import annotations

from typing import Any, List, Tuple


def moe_comms(text_model: Any) -> List[Tuple[int, Any]]:
    """``(layer index, the layer's MoE communication object or None)`` for every decoder layer."""
    found = []
    for index, layer in enumerate(text_model.layers):
        experts = getattr(getattr(layer, "feed_forward", None), "experts", None)
        found.append((index, getattr(experts, "comm", None)))
    return found


def every_moe_layer_on_nvlink_one_sided(text_model: Any) -> bool:
    """Whether every decoder layer's MoE communicates through an ``NVLinkOneSided`` object."""
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    comms = moe_comms(text_model)
    return bool(comms) and all(isinstance(comm, NVLinkOneSided) for _, comm in comms)


def describe_moe_comms(text_model: Any) -> str:
    """The communication classes of the layers' MoE, counted, for a log line."""
    counts: dict = {}
    for _, comm in moe_comms(text_model):
        name = "none" if comm is None else type(comm).__name__
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{name} x{count}" for name, count in sorted(counts.items()))
