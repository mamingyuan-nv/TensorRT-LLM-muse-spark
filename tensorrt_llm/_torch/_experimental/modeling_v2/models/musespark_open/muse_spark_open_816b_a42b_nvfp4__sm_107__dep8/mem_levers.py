# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gen levers that give a gen rank's memory back to the KV cache (``gen_levers``; each on only when named).

* ``free_stale_attn_scales`` (construct): every layer's ``self_attn.qkv_proj`` / ``o_proj`` is built with the
  checkpoint's global NVFP4 quant config, so its NVFP4 ``create_weights`` registers a uint8 block-scale
  ``weight_scale`` (1 byte per 16 weights: 0.545 + 0.242 GiB over 62 layers); the checkpoint then excludes
  ``self_attn`` (``modeling_utils.apply_quant_config_exclude_modules``) and the module re-creates only a BF16
  ``weight`` (``UnquantizedLinearMethod``), whose ``apply`` never reads ``weight_scale``. The stale block scale is
  unregistered (set to None) on every ``Linear`` whose quant method is unquantized and whose ``weight_scale`` is a
  1-byte tensor; the FP32 scalars beside it (``kv_scales`` etc.: the FP8 KV cache reads ``kv_scales``) are kept.
  No arithmetic changes.
* ``vocab_parallel_embed`` (load): ``kernels/vocab_parallel_embed`` -- the token table's vocab shard per rank in
  MNNVL memory, read in place; bitwise (a copy).
* ``vocab_parallel_head_dflash`` (load): the S8 ``vocab_parallel_head`` collective (``kernels/vocab_parallel_head``)
  as the LM head of a DFlash deployment, raw BF16 out (no ``fused_softcap`` table: the built-in logits processors
  of the target and of the drafter, which shares this module, run unchanged on its output). Bitwise the built-in
  head GEMM wherever both are cuBLAS without split-K (certified by ``test_modeling_v2_dep8_mem_levers.py`` at the
  DFlash row counts). The drafter's head call is a collective: ``speculative/dflash.py`` makes a rank with no
  generation request take part with 0 rows (``collective_over_tp``).

The load installers are collectives over the TP group, called on every rank at the same point (after the target's
load-hook fast paths); the drafter takes the target's modules by reference afterwards
(``load_weights_from_target_model``), and references it already holds are re-pointed here.
"""

from __future__ import annotations

import gc
from typing import Any, Dict, Optional

import torch

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

GIB = float(2**30)


def _mapping(shell: Any) -> Any:
    lm = getattr(shell, "llm", shell)
    config = getattr(lm, "model_config", None) or getattr(shell, "model_config", None)
    return getattr(config, "mapping", None), config


def _nbytes(t: Any) -> int:
    if not isinstance(t, torch.Tensor) or t.device.type == "meta":
        return 0
    return t.numel() * t.element_size()


# ---- free_stale_attn_scales -------------------------------------------------------------------------------------
def stale_attn_scale_modules(text_model: Any):
    """``(name, Linear)`` of every unquantized ``Linear`` under ``text_model`` that still carries a 1-byte
    ``weight_scale`` (construction facts: the quant method's class, the parameter's dtype)."""
    from tensorrt_llm._torch.modules.linear import Linear

    found = []
    for name, module in text_model.named_modules():
        if not isinstance(module, Linear):
            continue
        if type(getattr(module, "quant_method", None)).__name__ != "UnquantizedLinearMethod":
            continue
        scale = module._parameters.get("weight_scale", None)
        if scale is None or scale.element_size() != 1:
            continue
        found.append((name, module))
    return found


def free_stale_attn_scales(text_model: Any) -> Dict[str, Any]:
    """Unregister the stale 1-byte ``weight_scale`` of every unquantized ``Linear`` (see the module docstring).

    Returns ``{"modules": n, "bytes": freed device bytes}``. Idempotent (a second call finds none)."""
    found = stale_attn_scale_modules(text_model)
    freed = 0
    devices = set()
    for _, module in found:
        scale = module._parameters["weight_scale"]
        freed += _nbytes(scale)
        if scale.device.type == "cuda":
            devices.add(scale.device)
        module.register_parameter("weight_scale", None)
        del scale
    count = len(found)
    del found
    if devices:
        gc.collect()
        for device in devices:
            torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return {"modules": count, "bytes": freed}


# ---- shared module swap ------------------------------------------------------------------------------------------
def _repoint(lm: Any, old: Any, new: Any, attrs) -> list:
    """Point every ``attrs`` path of ``lm`` that holds ``old`` at ``new``; the paths re-pointed."""
    done = []
    for path in attrs:
        owner = lm
        parts = path.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part, None)
            if owner is None:
                break
        if owner is not None and getattr(owner, parts[-1], None) is old:
            setattr(owner, parts[-1], new)
            done.append(path)
    return done


_EMBED_PATHS = ("model.embed_tokens", "draft_model.draft_model_full.model.embed_tokens", "draft_model.model.embed_tokens")
_HEAD_PATHS = ("lm_head", "draft_model.lm_head", "draft_model.draft_model_full.lm_head")


def _release(device: torch.device) -> int:
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return before - torch.cuda.memory_allocated(device)


# ---- vocab_parallel_embed ----------------------------------------------------------------------------------------
def install_vocab_parallel_embed(shell: Any) -> Optional[Dict[str, Any]]:
    """Replace the loaded full token table by the rank's vocab shard (collective; idempotent)."""
    from .kernels.vocab_parallel_embed import embed as _embed

    lm = getattr(shell, "llm", shell)
    full = lm.model.embed_tokens
    if getattr(full, "dep8_vocab_parallel_embed", False):
        return None
    mapping, config = _mapping(shell)
    refused = _dispatch.agreed_refusal(mapping, _embed.refusal(full, config))
    if refused is not None:
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever vocab_parallel_embed cannot serve: {refused}")
    weight = full.weight
    device = weight.device
    new = _embed.Dep8VocabParallelEmbedding(int(weight.shape[0]), int(weight.shape[1]), weight.dtype, mapping, device)
    new.load_shard(weight)
    full_bytes = _nbytes(weight)
    paths = _repoint(lm, full, new, _EMBED_PATHS)
    del full, weight
    released = _release(device)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever vocab_parallel_embed installed: vocab rows [{new.vocab_start}, "
        f"{new.vocab_start + new.vocab_per_rank}) of {new.num_embeddings} on rank {new.me}/{new.tp} in MNNVL memory "
        f"({new.shard_bytes / 2**20:.1f} MiB/rank), read in place; re-pointed {paths}; the full table "
        f"({full_bytes / 2**20:.1f} MiB) released (torch allocation -{released / 2**20:.1f} MiB)"
    )
    return {"full_bytes": full_bytes, "released": released, "shard_bytes": new.shard_bytes, "paths": paths}


# ---- vocab_parallel_head_dflash ----------------------------------------------------------------------------------
def install_vocab_parallel_head_dflash(shell: Any) -> Optional[Dict[str, Any]]:
    """Replace the loaded full LM head of a DFlash deployment by the vocab-parallel head (collective; idempotent)."""
    from .kernels.vocab_parallel_head import head as _head
    from .ops.head._lm_head import library as _library

    lm = getattr(shell, "llm", shell)
    full = lm.lm_head
    if getattr(full, "dep8_vocab_parallel", False):
        return None
    mapping, config = _mapping(shell)
    refused = _dispatch.agreed_refusal(mapping, _head.refusal(full, config))
    if refused is not None:
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever vocab_parallel_head_dflash cannot serve: {refused}")
    lib = _library.load_agreed(mapping)
    weight = full.weight
    device = weight.device
    head = _head.Dep8VocabParallelHead(int(full.num_embeddings), int(full.embedding_dim), weight.dtype, mapping, lib,
                                       device)
    with torch.no_grad():
        head.weight.copy_(weight[head.vocab_start: head.vocab_start + head.vocab_per_rank])
    # Every call is a collective over the TP group: the DFlash worker makes a rank with no draft rows take part.
    head.collective_over_tp = True
    full_bytes = _nbytes(weight)
    paths = _repoint(lm, full, head, _HEAD_PATHS)
    del full, weight
    released = _release(device)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever vocab_parallel_head_dflash installed: {_head.describe(head)}; raw BF16 out "
        f"(the built-in logits processors of the target and the drafter run on it); re-pointed {paths}; the full head "
        f"({full_bytes / 2**20:.1f} MiB) released (torch allocation -{released / 2**20:.1f} MiB)"
    )
    return {"full_bytes": full_bytes, "released": released, "paths": paths}


# ---- drafter_tp8 ------------------------------------------------------------------------------------------------
#: The drafter projections drafter_tp8 column-splits, in forward order per layer. Only sites whose built-in GEMM at
#: the verify step's rows (B x 8 > 32) has no split-K, so the column split is bitwise (drafter shard bench,
#: V/e2e_agentx/GEN_VERIFY_B_mem.md); the drafter's fc is called in prefill too (a rank-local row count), so it stays
#: replicated.
DRAFTER_TP8_SITES = ("qkv_proj", "o_proj", "gate_up_proj")


def install_drafter_tp8(shell: Any, sites=DRAFTER_TP8_SITES) -> Optional[Dict[str, Any]]:
    """Column-split the loaded drafter's projections ``sites`` over the TP group (collective; idempotent). Runs only
    once the drafter shares the target's head (``load_weights_from_target_model`` ran: its weights are loaded);
    returns None otherwise or when already installed."""
    from .kernels.adp_column_linear import linear as _cl
    from .ops.head._lm_head import library as _library

    lm = getattr(shell, "llm", shell)
    draft = getattr(lm, "draft_model", None)
    if draft is None or getattr(draft, "collective_modules_in_order", None):
        return None
    full_model = getattr(draft, "draft_model_full", None)
    if full_model is None or getattr(full_model, "lm_head", None) is not lm.lm_head:
        return None  # drafter weights not loaded yet: the post-load walk installs it
    mapping, config = _mapping(shell)
    found = _cl.drafter_sites(draft, sites)
    local = None
    if not mapping.enable_attention_dp or mapping.tp_size <= 1:
        local = "drafter_tp8 splits over attention-DP ranks"
    elif getattr(config, "lora_config", None) is not None:
        local = "the deployment configures LoRA (lora_config); a column-split projection has no LoRA path"
    else:
        for path, linear in found:
            why = "missing" if linear is None else _cl.Dep8AdpColumnLinear.refusal(linear, mapping.tp_size)
            if why is not None:
                local = f"{path}: {why}"
                break
    refused = _dispatch.agreed_refusal(mapping, local)
    if refused is not None:
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever drafter_tp8 cannot serve: {refused}")
    # The fused context K/V weight copies k/v rows out of every layer's qkv_proj: build it before the split.
    draft._build_fused_kv_buffers()
    lib = _library.load_agreed(mapping)
    device = found[0][1].weight.device
    max_k = max(int(l.weight.shape[1]) for _, l in found)
    max_ns = max(int(l.weight.shape[0]) // mapping.tp_size for _, l in found)
    ws = _cl.AdpColumnWorkspace(mapping, lib, max_k, max_ns, device)
    full_bytes = 0
    for _, linear in found:
        full_bytes += _cl.Dep8AdpColumnLinear.adopt(linear, ws)
    draft.collective_modules_in_order = tuple(linear for _, linear in found)
    draft._d8_tp8_workspace = ws
    released = _release(device)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_tp8 installed: {_cl.describe(ws, found)}; sites {list(sites)}; full "
        f"weights {full_bytes / 2**30:.3f} GiB -> shards {full_bytes / mapping.tp_size / 2**30:.3f} GiB (torch allocation "
        f"-{released / 2**20:.1f} MiB)"
    )
    return {"full_bytes": full_bytes, "released": released, "workspace": ws.bytes, "sites": len(found)}
