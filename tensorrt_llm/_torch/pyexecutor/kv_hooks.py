# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""KV pool hooks: the lifecycle callbacks an external KV pool gets from the PyTorch executor (KV cache manager v2).

A KV pool that lives outside TensorRT-LLM (e.g. atrium: one copy of every KV unit over the deployment's GPUs and host
memory) needs a few points of the request lifecycle; this module is the whole surface. Nothing runs unless
``TRTLLM_KV_HOOKS`` names an implementation:

- a preset: ``atrium`` (= ``atrium.adapters.trtllm:make_hooks``; ``TRTLLM_ATRIUM=1`` is the same), or
- ``<module>:<factory>``: ``factory(executor)`` returns the hooks object, or None to stay off on this executor.

The hooks object implements every method of ``KvPoolHooks`` (duck-typed; checked at load). Call sites:

=====================  ==============================================================================================
``on_enqueue``         rank 0, as requests are taken in (``PyExecutor.enqueue_request(s)``), before the executor queue
``on_rank_states``     attention DP: the rank states every rank gathered this round (``_fetch_new_requests``)
``on_new_requests``    the requests this rank was given this round (fetch)
``filter_schedulable`` the scheduler's candidates each pass (``KVCacheV2Scheduler``): requests left out wait
``before_commit``      a context chunk's forward is queued and its blocks are about to be committed (KVCM v2)
``after_prefill``      the last context chunk is committed (prefill end)
``on_kv_received``     generation: a request's prompt KV arrived from the context server (transfer complete)
``take_over``          a request's cache is being freed (context end, decode end, cancel): True = the pool keeps the
                       cache (the manager detaches it and does not close it)
``shutdown``           executor shutdown
=====================  ==============================================================================================

Optional (a pool that keeps KV in GPU memory between requests implements them; absent = 0 / nothing):

=====================  ==============================================================================================
``reclaimable_pages``  pages of a GPU pool group the pool holds for no running request and gives back on demand:
                       generation admission (fit-aware binding) counts them as room (in-flight KV only); so does
                       the page-budgeted context admission (KVCacheV2Scheduler, with ``on_kv_deficit``)
``on_kv_deficit``      the generation-init headroom gate refused a request for lack of pages in a pool group, or
                       the request's allocation failed after the gate admitted it (the pages missing, with KVCM
                       v2's resume floor): the pool makes room (demotes or drops what it holds) for the next pass.
                       Context: before a scheduler pass allocates context chunks, the pages they could lack (the
                       pass's token budget, with KVCM v2's resume floor, less the free and evictable pages) while the
                       pool holds reclaimable pages: the pool gives them back at once, on the executor thread
``held_prompt_tokens`` context: prompt tokens of a request whose pages the pool already holds for it (a landed
                       prefix): the page-budgeted admission does not claim them again (KVCacheV2Scheduler)
``on_ctx_pass``        after each scheduler pass (KVCacheV2Scheduler): {request id: why it was held} for the
                       context requests the pass left out (token_budget, page_refused, started_bound, ...) and the
                       context requests it scheduled; read-only (metrics)
``ctx_parked``         context, attention-DP late binding: True for an unstarted context request still waiting on the
                       pool (its lookup or its prefix landing); with TLLM_ADP_CTX_LATE_BIND_PARK=<P> it is counted as
                       parked (``adp_router.is_parked_context``): it takes no late-bind room and a rank holds at most
                       P of them (a bounded lookahead that never takes room from ready work)
``ctx_stage``          context, attention-DP late binding with ``TRTLLM_KV_HOOKS_EARLY_STAGE=1``: executor requests just
                       queued that late binding is predicted to bind to this rank (``adp_router.predict_bind_ranks``,
                       the same prediction on every rank); the pool may start their prefix landing now, while they
                       wait in the queue. Called on the predicted rank only, with the full executor request
``ctx_unstage``        the same switch: executor requests this rank was given by ``ctx_stage`` that were bound to
                       another rank; the pool releases what it staged for them
=====================  ==============================================================================================
"""

import importlib
import os
from typing import Optional

__all__ = ["CAPABILITIES", "KvPoolHooks", "PRESETS", "active", "load", "shutdown"]

#: TRTLLM_KV_HOOKS presets
PRESETS = {"atrium": "atrium.adapters.trtllm:make_hooks"}

METHODS = ("on_enqueue", "on_rank_states", "on_new_requests", "filter_schedulable", "before_commit", "after_prefill",
           "on_kv_received", "take_over", "shutdown")

#: optional methods the executor calls when present (a pool can tell which ones this TensorRT-LLM has)
OPTIONAL_METHODS = ("reclaimable_pages", "on_kv_deficit", "held_prompt_tokens", "on_ctx_pass", "ctx_parked", "ctx_stage",
                    "ctx_unstage")

#: uses of the optional methods a pool may need to know this TensorRT-LLM makes (beyond the table above):
#: ``ctx_page_budget_reclaimable`` = the page-budgeted context admission counts ``reclaimable_pages`` as available
#: and a context pass short of pages calls ``on_kv_deficit`` before it allocates; ``ctx_early_stage`` = with
#: ``EARLY_STAGE_ENV`` set, an attention-DP context server calls ``ctx_stage`` / ``ctx_unstage`` on the rank late binding
#: is predicted to bind a queued request to
CAPABILITIES = ("ctx_page_budget_reclaimable", "ctx_early_stage")

#: ``1``: attention-DP context servers with late binding hand queued requests to the hooks' ``ctx_stage`` on their
#: predicted rank (``PyExecutor._issue_early_stages``). Default off.
EARLY_STAGE_ENV = "TRTLLM_KV_HOOKS_EARLY_STAGE"

_active = None


class KvPoolHooks:
    """The callbacks (no-op defaults); an implementation may subclass this or provide the same methods."""

    def on_enqueue(self, requests: list) -> None:
        """Rank 0's ingress (executor requests, before they are queued). May set a request's scheduling params."""

    def on_rank_states(self, all_rank_states: list) -> None:
        """Attention DP: this round's gathered rank states (the router's inputs)."""

    def on_new_requests(self, requests: list) -> None:
        """The LlmRequests this rank was given this round."""

    def filter_schedulable(self, active_requests: list, *, kv_cache_manager, context_init_state: int,
                           wait: bool) -> list:
        """The candidates the scheduler may consider this pass (``wait``: a bounded wait is allowed)."""
        return active_requests

    def before_commit(self, request, kv_cache, *, position: int, last_chunk: bool) -> None:
        """A context chunk up to ``position`` was queued; its blocks are about to be committed."""

    def after_prefill(self, request, kv_cache) -> None:
        """The request's last context chunk is committed."""

    def on_kv_received(self, request) -> None:
        """Generation: the request's prompt KV arrived."""

    def take_over(self, request, kv_cache, *, kv_cache_manager) -> bool:
        """The request's cache (None: it never had one) is being freed; True = keep it (not closed)."""
        return False

    def shutdown(self) -> None:
        """The executor shuts down."""

    def reclaimable_pages(self, pool_group: int) -> int:
        """Optional: pages of ``pool_group`` held for no running request that the pool gives back on demand."""
        return 0

    def on_kv_deficit(self, pool_group: int, pages: int, request) -> None:
        """Optional: generation admission lacks ``pages`` in ``pool_group`` for ``request``; make room."""


def _spec() -> str:
    spec = os.environ.get("TRTLLM_KV_HOOKS", "").strip()
    if not spec and os.environ.get("TRTLLM_ATRIUM", "0") == "1":
        spec = "atrium"
    return PRESETS.get(spec, spec)


def load(executor) -> Optional[object]:
    """The hooks for ``executor`` per TRTLLM_KV_HOOKS (None when unset or when the factory declines). A second
    executor in the process replaces the first one's hooks (which are shut down)."""
    global _active
    spec = _spec()
    if not spec:
        return None
    module, _, factory = spec.partition(":")
    if not module or not factory:
        raise ValueError(f"TRTLLM_KV_HOOKS={spec!r}: expected a preset ({', '.join(PRESETS)}) or <module>:<factory>")
    hooks = getattr(importlib.import_module(module), factory)(executor)
    if hooks is None:
        return None
    missing = [m for m in METHODS if not callable(getattr(hooks, m, None))]
    if missing:
        raise TypeError(f"KV pool hooks {spec}: missing {missing}")
    if _active is not None and _active is not hooks:
        _active.shutdown()
    _active = hooks
    return hooks


def active() -> Optional[object]:
    """The hooks of this process, or None."""
    return _active


def shutdown() -> None:
    global _active
    hooks, _active = _active, None
    if hooks is not None:
        hooks.shutdown()
