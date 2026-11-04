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

No fast path is installed at construction yet, so ``CONSTRUCT_INSTALLERS`` is empty and
``adopt_model`` changes nothing: the core runs the built-in modules.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Optional, Tuple

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel

from . import dispatch as _dispatch

#: ``(fast path, install(text_model, plan, compute_capability) -> handle)`` for every fast
#: path the ``construct`` hook installs, in install order. The handle is what the core
#: keeps for the targets (``AdoptedLayers.installed``).
CONSTRUCT_INSTALLERS: Tuple[
    Tuple[str, Callable[[MuseSparkOpenModel, "_dispatch.Plan", Optional[Tuple[int, int]]], Any]],
    ...,
] = ()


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
