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
walks reach the shell again (``post_load_weights``, ``cache_derived_state``). The one
load-hook fast path is ``vocab_parallel_head`` (``install_vocab_parallel_head``): it keeps
the rank's vocab shard of the loaded head, swaps the vocab-parallel head in and frees the
full head, so the KV-cache estimation that follows the load sees the memory free.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import dispatch as _dispatch

def install_vocab_parallel_head(shell: Any, plan: "_dispatch.Plan") -> None:
    """``vocab_parallel_head``: replace the loaded full LM head by the rank's vocab shard.

    Collective over the eight ranks, in this order on every rank: the refusal, agreed; the
    head library's build and load, agreed; the MNNVL workspace (its allocation is collective);
    the shard copy; the swap of ``shell.llm.lm_head``; the full head's release and the
    allocator's cache, so the memory is free before the KV-cache estimation. The epilogue
    table is built here, eagerly, from the processor's ``softcap`` op (``fused_softcap``).
    Idempotent: a shell whose head is already vocab-parallel is left as it is.

    Raises:
        ValueError: if a rank's head cannot be vocab-parallel (agreed over the TP group).
        RuntimeError: if the library fails to load on a rank (agreed).
    """
    import gc

    import torch

    from .kernels.vocab_parallel_head import head as _head
    from .ops.head._lm_head import library as _library

    lm = shell.llm
    full = lm.lm_head
    if getattr(full, "dep8_vocab_parallel", False):
        return
    model_config = getattr(lm, "model_config", None) or shell.model_config
    mapping = model_config.mapping
    local = _head.refusal(full, model_config)
    if local is None and not hasattr(lm.logits_processor, "epilogue"):
        local = "the logits processor has no fused_softcap epilogue"
    refused = _dispatch.agreed_refusal(mapping, local)
    if refused is not None:
        raise ValueError(f"{_dispatch.TAG} dep8 vocab_parallel_head cannot serve: {refused}")
    lib = _library.load_agreed(mapping)
    weight = full.weight
    device = weight.device
    head = _head.Dep8VocabParallelHead(
        int(full.num_embeddings), int(full.embedding_dim), weight.dtype, mapping, lib, device
    )
    with torch.no_grad():
        head.weight.copy_(weight[head.vocab_start : head.vocab_start + head.vocab_per_rank])
    head.set_epilogue(lm.logits_processor.epilogue)
    freed = weight.numel() * weight.element_size()
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    lm.lm_head = head
    if hasattr(lm, "epilogue"):
        lm.epilogue = [head if m is full else m for m in lm.epilogue]
    del full, weight
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    _head.log_install(head, freed, before - torch.cuda.memory_allocated(device))


#: ``(fast path, install(shell, plan))`` for every fast path the ``load`` hook installs, in
#: install order. Each install is collective over the eight ranks and idempotent.
LOAD_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan"], None]], ...] = (
    ("vocab_parallel_head", install_vocab_parallel_head),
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
