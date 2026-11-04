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
walks reach the shell again (``post_load_weights``, ``cache_derived_state``):
``expert_tactics`` checks its table against each flat MoE layer's loaded geometry.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import dispatch as _dispatch

def _mapping(shell: Any) -> Any:
    return getattr(getattr(shell, "model_config", None), "mapping", None)


def install_expert_tactics(shell: Any, plan: "_dispatch.Plan") -> None:
    """``expert_tactics``: every flat MoE layer's expert call names its tactic per tuning bucket
    (``kernels.expert_tactics.table``), checked against the runner's valid configurations of the
    layer's loaded geometry once, on every rank, the refusal agreed. Idempotent.

    Raises:
        ValueError: if no layer runs the flat chain, or a table entry is not a valid
            configuration of a layer's runner.
    """
    from tensorrt_llm.logger import logger

    from .kernels.expert_tactics.table import ExpertTactics, check_table
    from .kernels.flat_moe import expert_arguments
    from .moe import Dep8MoE

    moes = [
        (index, layer.feed_forward)
        for index, layer in enumerate(shell.llm.model.layers)
        if isinstance(layer.feed_forward, Dep8MoE)
    ]
    if moes and all(moe._d8_tactics is not None for _, moe in moes):
        return

    def install():
        if not moes:
            raise ValueError(f"{_dispatch.TAG} dep8 expert_tactics: no layer runs the flat MoE chain")
        tables, refusals = [], []
        for index, moe in moes:
            arguments = expert_arguments(moe.experts.backend)
            tactics = ExpertTactics.for_call(arguments)
            bad = check_table(arguments, moe.expert_hidden_size, moe.top_k, tactics)
            if bad:
                refusals.append(f"layer {index}: " + "; ".join(bad))
            tables.append((moe, tactics))
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 expert_tactics cannot serve " + " | ".join(refusals))
        for moe, tactics in tables:
            moe._d8_tactics = tactics
        return tables[0][1]

    tactics = _dispatch.agreed_install(_mapping(shell), install)
    logger.info(
        f"{_dispatch.TAG} dep8 expert_tactics installed: the expert runner of the {len(moes)} flat MoE "
        f"layers takes the named tactic of its tuning bucket ({len(tactics.table)} buckets, "
        f"{min(tactics.table)}..{max(tactics.table)}; bucket 32 {list(tactics.table[32])}), "
        "checked against the runner's valid configurations; another bucket takes the agreed "
        "(BROADCAST) autotuner tactic"
    )


#: ``(fast path, install(shell, plan))`` for every fast path the ``load`` hook installs, in
#: install order. Each install is collective over the eight ranks and idempotent.
LOAD_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan"], None]], ...] = (
    ("expert_tactics", install_expert_tactics),
)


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
