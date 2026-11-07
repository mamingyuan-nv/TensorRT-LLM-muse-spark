# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prefix_trace``: an opt-in, per-request diagnostic line for ctx prefix reuse under attention DP.

Off unless ``MUSESPARK_OPEN_DEP8_PREFIX_TRACE=1`` is set when the manager is built; off, the mixin only forwards
``prepare_context`` (one attribute check). On, the attention-DP rank that admits a context request logs ONE INFO line
when the request's first context chunk is admitted:

    [musespark_open] dep8 prefix_trace rid=<id> rank=<attention-DP rank> conv=<10-hex sha1 of the conversation id or '-'>
    prompt=<prompt tokens> reused=<tokens claimed from the radix tree> raw=<content match before SWA pruning or -1>

``reused`` is the request's context cursor after the claim (what this rank skips); ``raw`` is the radix-tree match
depth before the window pruning (``KvCache._get_num_reusable_tokens_before_pruning``), so ``raw >> reused`` marks a
prefix whose global pages survive but whose sliding-window pages do not, and ``raw == reused == ~128`` with the same
``conv`` on another rank in the previous turn marks a turn routed off its prefix's rank. Nothing the manager computes or
allocates changes: the line reads values after the image's ``prepare_context`` returns. Dummy requests and draft
managers never log.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

from tensorrt_llm.logger import logger

from ...dispatch import TAG

ENV = "MUSESPARK_OPEN_DEP8_PREFIX_TRACE"


def trace_enabled() -> bool:
    """Whether the environment asks for the per-request prefix line."""
    return os.environ.get(ENV, "") == "1"


def conversation_digest(request: Any) -> str:
    """10-hex digest of the request's conversation id, or '-' without one (ids themselves are not logged)."""
    params = getattr(request, "py_conversation_params", None)
    conv_id = getattr(params, "conversation_id", None) if params is not None else None
    if not conv_id:
        return "-"
    return hashlib.sha1(str(conv_id).encode()).hexdigest()[:10]


class PrefixTraceMixin:
    """``prepare_context`` passthrough that logs one prefix-reuse line per admitted first chunk when enabled."""

    def __init__(self, *args, **kwargs):
        self._ptrace = trace_enabled()
        super().__init__(*args, **kwargs)
        if self._ptrace and getattr(self, "is_draft", False):
            self._ptrace = False

    def prepare_context(self, req) -> bool:
        if not self._ptrace:
            return super().prepare_context(req)
        first = bool(getattr(req, "is_first_context_chunk", False)) and not (
            getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False)
        )
        admitted = super().prepare_context(req)
        if first and admitted:
            self._ptrace_line(req)
        return admitted

    def _ptrace_line(self, req) -> None:
        rid = getattr(req, "py_request_id", -1)
        mapping = getattr(self, "mapping", None)
        rank = getattr(mapping, "tp_rank", -1) if mapping is not None else -1
        raw = -1
        kv_cache = getattr(self, "kv_cache_map", {}).get(rid)
        probe = getattr(kv_cache, "_get_num_reusable_tokens_before_pruning", None)
        if probe is not None:
            try:
                raw = int(probe())
            except Exception:  # a diagnostic must never fail admission
                raw = -1
        logger.info(
            f"{TAG} dep8 prefix_trace rid={rid} rank={rank} conv={conversation_digest(req)} "
            f"prompt={getattr(req, 'prompt_len', -1)} reused={getattr(req, 'context_current_position', -1)} raw={raw}"
        )
