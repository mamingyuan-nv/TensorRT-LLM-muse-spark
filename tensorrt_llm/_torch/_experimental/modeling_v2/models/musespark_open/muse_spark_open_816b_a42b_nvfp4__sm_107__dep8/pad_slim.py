# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``PadTarget``: the forward of a rank whose batch is only the attention-DP padding reserve (opt-in).

Under attention DP a rank without schedulable work forwards a padding dummy (the padding reserve,
``TRTLLM_ADP_PAD_RESERVE=1``: one generation request under ``ADP_PAD_RESERVE_REQUEST_ID``) so that it
joins every rank's collectives. On a disaggregated context server that dummy runs the decode path
eagerly (no decode CUDA graphs there): about 1,900 launches and 220-280 ms of host time for about
20 ms of GPU work, and since every MoE layer's dispatch waits for every rank's launch, the dummy
rank's host sets the step's floor whenever the working rank's step is shorter (DEP4 ctx torch traces,
pareto_tot/opt section 5.4).

A pad rank's own results are discarded. What other ranks read from it is, per decoder layer:

* the MoE round of that layer -- its rows into the dispatch, the expert runner over the rows the
  other ranks sent to its experts, the finalize and the combine back to their sources;
* on the 16 global layers of a step with an accepted ``ctx_head_split`` plan, the helper's work in
  that layer's attention break: the shares it received (``helper_run``) and its receive parity
  freed (``parity_free``), the step closed after the last global layer (``end_step``);
* the decoder layer's forward hooks (the KV connector's ``wait_for_layer_load`` / ``save_kv_layer``
  registered on every ``DecoderLayer``, and any others): run around the layer's slim body as the
  module call runs them, so a connector's per-layer protocol sees every layer.

``PadTarget`` runs exactly those, in the built-in order, and nothing else: no attention, no norms,
no residual updates. The MoE input of every layer is the pad's normalized embedding (its routing is
the pad's own business: the expert runner's tactic is chosen on agreed facts, the round's maximum
token count, never on per-expert counts, and every real row's expert outputs, finalize and combine
are per row). Every collective is issued by the same calls, with the same shapes (the rank's
token count is unchanged), in the same order as in ``DecodeTarget``; a real rank never takes this
target, so its own forward is unchanged.

On only with ``MUSESPARK_OPEN_DEP8_PAD_SLIM=1`` (read once at construction), and only for an eager
forward (never under a CUDA-graph capture) whose every row is the padding reserve (warm-up dummies
use request id 0, never the reserve's). A pad rank that a plan names as an owner (it cannot be: an
owner has a context chunk) falls back to ``DecodeTarget``.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

from tensorrt_llm._torch.pyexecutor.llm_request import ADP_PAD_RESERVE_REQUEST_ID

#: The opt-in.
ENV = "MUSESPARK_OPEN_DEP8_PAD_SLIM"


def enabled(environ: Any = os.environ) -> bool:
    """Whether ``ENV`` arms the pad target (``1``; ``0`` or unset: off).

    Raises:
        ValueError: for any other value.
    """
    raw = (environ.get(ENV) or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def pad_only(attn_metadata: Any) -> bool:
    """Whether this forward carries only the padding reserve: no context rows, at least one row, every
    request id the reserve's, and not inside a CUDA-graph capture."""
    if attn_metadata.num_contexts != 0:
        return False
    ids = getattr(attn_metadata, "request_ids", None)
    if not ids:
        return False
    if any(int(r) != ADP_PAD_RESERVE_REQUEST_ID for r in ids):
        return False
    return not torch.cuda.is_current_stream_capturing()


def choose(prefill: Any, decode: Any, pad: Optional[Any], attn_metadata: Any) -> Any:
    """The target of a step (Dep8Core._select_target): prefill with any context row, else the pad target when armed
    (pad not None) and the forward carries only the padding reserve, else decode -- the built-in choice whenever
    pad is None, and for every forward with a real request."""
    if attn_metadata.num_contexts != 0:
        return prefill
    if pad is not None and pad_only(attn_metadata):
        return pad
    return decode


def _head_split(core: Any) -> Optional[Any]:
    """The rank's head-split runtime (``ctx_head_split`` sets one object on every global layer), or None."""
    for layer in core.layers:
        hs = getattr(layer.self_attn, "_d8_head_split", None)
        if hs is not None:
            return hs
    return None


def _hooks(layer: Any, pre: bool, output: Any = None) -> None:
    """Run ``layer``'s forward pre- (``pre``) or post-hooks as ``nn.Module.__call__`` runs them around a call; the
    slim body takes no arguments through ``__call__``, so the hooks see an empty argument tuple."""
    hooks = layer._forward_pre_hooks if pre else layer._forward_hooks
    with_kwargs = layer._forward_pre_hooks_with_kwargs if pre else layer._forward_hooks_with_kwargs
    for hook_id, hook in list(hooks.items()):
        if pre:
            hook(layer, (), {}) if hook_id in with_kwargs else hook(layer, ())
        else:
            hook(layer, (), {}, output) if hook_id in with_kwargs else hook(layer, (), output)


class PadTarget:
    """The pad rank's forward: per decoder layer the head-split helper duties (global layers) and the MoE
    round, in the built-in order (see the module docstring)."""

    def __init__(self, core: Any, fallback: Any) -> None:
        self.core = core
        self.fallback = fallback  # DecodeTarget: a pad named as an owner (never expected)
        self.forwards = 0

    def forward(
        self,
        attn_metadata: Any,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        core = self.core
        hs = _head_split(core)
        role = hs.sink.role if hs is not None else None
        if role is not None and role.chunk is not None:
            return self.fallback.forward(attn_metadata, input_ids=input_ids, position_ids=position_ids,
                                         inputs_embeds=inputs_embeds, **kwargs)
        self.forwards += 1
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = core.embed_tokens(input_ids)
        embeds = core.embed_norm(inputs_embeds.to(core.dtype))
        if core.m_emb != 1.0:
            embeds = embeds * core.m_emb
        residual = embeds.to(torch.float32)
        spec_metadata = kwargs.get("spec_metadata")
        if role is not None:
            hs.set_owner_call(None)
        for decoder_layer in core.layers:
            _hooks(decoder_layer, pre=True)
            if role is not None:
                gidx = hs.gidx.get(decoder_layer.layer_idx)
                if gidx is not None:
                    # the layer's attention break of DecodeTarget's path (attention._attn_impl, non-owner)
                    if gidx == 0:
                        hs.log_digest(role)
                    if role.incoming:
                        hs.helper_run(role, gidx)
                    hs.parity_free(role, gidx)
                    if gidx == len(hs.gidx) - 1:
                        hs.end_step()
            decoder_layer.feed_forward(embeds, attn_metadata)
            if spec_metadata is not None:
                spec_metadata.maybe_capture_hidden_states(decoder_layer.layer_idx, residual, None)
            _hooks(decoder_layer, pre=False, output=residual)
        return core.norm(embeds)
