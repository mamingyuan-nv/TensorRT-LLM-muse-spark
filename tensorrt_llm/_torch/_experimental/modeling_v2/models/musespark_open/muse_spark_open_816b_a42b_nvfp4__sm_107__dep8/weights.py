# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights this target expects: the Muse Spark Open NVFP4 checkpoint, as the built-in loads it.

The target's module tree is the built-in model's, so the built-in loader maps every
checkpoint tensor: the open-format renames, the stacked NVFP4 experts and their scales,
the head-interleaved query and output-gate projection, and the perception towers when
they are built. Under attention data parallelism every rank loads every attention
weight and the head unsharded, and its own 32 of the 256 experts.

``install_loaded_features`` then runs the installers of the plan's load-hook fast paths
(``LOAD_INSTALLERS``) on a model whose weights are final, collectively, before any
CUDA graph is captured. Each installer is idempotent, because the loader's post-load
walks reach the shell again (``post_load_weights``, ``cache_derived_state``). No
load-hook fast path exists yet, so ``LOAD_INSTALLERS`` is empty.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import dispatch as _dispatch

#: ``(fast path, install(shell, plan))`` for every fast path the ``load`` hook installs, in
#: install order. Each install is collective over the eight ranks and idempotent.
LOAD_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan"], None]], ...] = ()


def load(shell: Any, weights: Any, weight_mapper: Optional[Any] = None) -> Dict[str, int]:
    """Load the checkpoint ``weights`` into ``shell`` with the built-in loader.

    Returns the built-in loader's key-accounting summary.
    """
    return MuseSparkOpenOmniForConditionalGeneration.load_weights(shell, weights, weight_mapper)


def install_loaded_features(shell: Any, plan: "_dispatch.Plan") -> None:
    """Install the plan's load-hook fast paths on a shell whose weights are final, in order.

    Raises:
        ValueError: if the plan carries a load-hook fast path without an installer, or
            an installer refuses (agreed over the eight ranks).
    """
    missing = _dispatch.uninstallable(plan.paths, "load", LOAD_INSTALLERS)
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no load installer for {missing}")
    for name, install in LOAD_INSTALLERS:
        if plan.enabled(name):
            install(shell, plan)
