# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prefix_trace``: an opt-in, per-request diagnostic line for ctx prefix reuse under attention DP.

Off unless ``MUSESPARK_OPEN_DEP8_PREFIX_TRACE=1`` is set when the executor builds its hooks and managers; off, nothing
is installed (``runtime.make_runtime_hooks`` is unchanged) and the mixin, where ``kv_slot_colocate`` composes it, only
forwards ``prepare_context_cache`` (one attribute check).

On, the manager class carries ``PrefixTraceMixin``: through ``kv_slot_colocate``'s class when that fast path is
engaged, else through ``PrefixTraceClass``, the trace's own ``RuntimeHooks.kv_cache_manager_class`` (served arms that do
not mount the E1/E2 libraries). Each target manager logs once that the trace is on, then ONE INFO line per first-chunk
reuse claim:

    [musespark_open] dep8 prefix_trace rid=<id> rank=<attention-DP rank> conv=<10-hex sha1 of the conversation id or '-'>
    prompt=<prompt tokens> lim=<claim limit or '-'> reused=<tokens claimed> raw=<content match before SWA pruning or -1>

The hook is ``prepare_context_cache``, which every first chunk passes through: ``prepare_context`` calls it, and the
scheduler's paired target/draft path (DFlash) calls it directly with the draft's claim as ``lim``. That path re-claims
only when the two pools disagree, so a request can log a second line (its fallback claim); readers keep the first.
``reused`` is the claim this call returns; ``raw`` is the radix-tree match depth before the window pruning
(``_get_num_reusable_tokens_before_pruning`` of the sequence), so ``raw >> reused`` marks a prefix whose global pages
survive but whose sliding-window pages do not, and ``lim < raw`` a claim the draft pool cut. Nothing the manager
computes or allocates changes: the line reads values after the image's call returns. Dummy requests, draft managers and
the KV-budget estimation manager never log.

The same switch also logs the FIRST ``probe_context_reuse`` result per request, the arrival-time estimate the
scheduler's shortest-prefill-first order ranks it with (``ShortestPrefillFirstOrder._uncached_tokens`` and the
started-context bound memoize that first probe):

    [musespark_open] dep8 prefix_probe rid=<id> rank=<rank> conv=<digest> prompt=<prompt tokens>
    probe=<reusable tokens or '-'> cost=<the scheduler's estimate: prompt - probe (min 1), or the remaining context>

The core's probe returns one depth (the usable, window-pruned match), so no SWA / global split is available at
probe time; the claim line's ``raw`` gives that split later. Read with the claim line: ``probe`` high but ``reused`` low
means the prefix was present on arrival and lost while the request waited; ``probe`` low means it was already unusable.

Host-tier diagnostics under the same switch: the claim line ends with ``lvl=<reused tokens per cache level, GPU
first>`` (the sequence's ``cached_tokens_by_level``: what the claim found on GPU vs onboarded from host), and each target
manager logs its per-level, per-pool-group storage counts once when built and then at most once per
``STATS_INTERVAL_S`` (checked on claims):

    [musespark_open] dep8 kv_levels rank=<rank> level=<cache level> pg=<pool group> slot_bytes=<bytes> total=<slots>
    free=<slots> evictable=<slots> available=<slots> unavailable=<slots>
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any, Dict

from tensorrt_llm.logger import logger

from ...dispatch import TAG

ENV = "MUSESPARK_OPEN_DEP8_PREFIX_TRACE"
STATS_INTERVAL_S = 60.0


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


def _rank(manager: Any) -> int:
    mapping = getattr(manager, "mapping", None)
    return getattr(mapping, "tp_rank", -1) if mapping is not None else -1


class PrefixTraceMixin:
    """``prepare_context_cache`` passthrough that logs one prefix-reuse line per first-chunk claim when enabled."""

    def __init__(self, *args, **kwargs):
        self._ptrace = trace_enabled()
        super().__init__(*args, **kwargs)
        if self._ptrace and (getattr(self, "is_draft", False) or getattr(self, "is_estimating_kv_cache", False)):
            self._ptrace = False
        self._ptrace_stats_due = 0.0
        if self._ptrace:
            logger.info(f"{TAG} dep8 prefix_trace on: {type(self).__name__} rank={_rank(self)}")
            self._ptrace_levels()

    def prepare_context_cache(self, req, reuse_limit=None):
        if not self._ptrace:
            return super().prepare_context_cache(req, reuse_limit)
        first = bool(getattr(req, "is_first_context_chunk", False)) and not (
            getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False)
        )
        reused = super().prepare_context_cache(req, reuse_limit)
        if first and reused is not None:
            self._ptrace_line(req, reuse_limit, reused)
        if time.monotonic() >= self._ptrace_stats_due:
            self._ptrace_levels()
        return reused

    def _ptrace_levels(self) -> None:
        """Per-level, per-pool-group storage counts (one line each); never raises."""
        self._ptrace_stats_due = time.monotonic() + STATS_INTERVAL_S
        try:
            impl = getattr(self, "impl", None)
            num_levels = len(impl.cache_tier_list) if impl is not None else 0
            stats_of = getattr(self, "_get_storage_statistics", None)
            if stats_of is None:
                return
            for level in range(num_levels):
                for pg, st in enumerate(stats_of(level)):
                    logger.info(
                        f"{TAG} dep8 kv_levels rank={_rank(self)} level={level} pg={pg} "
                        f"slot_bytes={sum(int(b) for b in st.slot_sizes)} total={int(st.total)} free={int(st.free)} "
                        f"evictable={int(st.evictable)} available={int(st.available)} unavailable={int(st.unavailable)}"
                    )
        except Exception:  # a diagnostic must never fail the manager
            return

    def probe_context_reuse(self, req):
        reusable = super().probe_context_reuse(req)
        if not self._ptrace or getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False):
            return reusable
        if getattr(req, "py_dep8_probe_logged", False):
            return reusable
        try:
            req.py_dep8_probe_logged = True
        except Exception:  # a request that cannot carry the mark is not logged (no duplicate floods)
            return reusable
        self._ptrace_probe(req, reusable)
        return reusable

    def _ptrace_probe(self, req, reusable) -> None:
        prompt = getattr(req, "prompt_len", -1)
        if reusable is None:
            probe, cost = "-", getattr(req, "context_remaining_length", -1)
        else:
            probe, cost = int(reusable), max(prompt - int(reusable), 1)
        logger.info(
            f"{TAG} dep8 prefix_probe rid={getattr(req, 'py_request_id', -1)} rank={_rank(self)} "
            f"conv={conversation_digest(req)} prompt={prompt} probe={probe} cost={cost}"
        )

    def _ptrace_line(self, req, reuse_limit, reused) -> None:
        rid = getattr(req, "py_request_id", -1)
        raw = -1
        kv_cache = getattr(self, "kv_cache_map", {}).get(rid)
        probe = getattr(kv_cache, "_get_num_reusable_tokens_before_pruning", None)
        if probe is not None:
            try:
                raw = int(probe())
            except Exception:  # a diagnostic must never fail admission
                raw = -1
        lim = "-" if reuse_limit is None else int(reuse_limit)
        lvl = "-"
        try:
            by_level = getattr(kv_cache, "cached_tokens_by_level", None)
            if by_level is not None:
                lvl = "/".join(str(int(x)) for x in by_level) or "-"
        except Exception:
            lvl = "-"
        logger.info(
            f"{TAG} dep8 prefix_trace rid={rid} rank={_rank(self)} conv={conversation_digest(req)} "
            f"prompt={getattr(req, 'prompt_len', -1)} lim={lim} reused={int(reused)} raw={raw} lvl={lvl}"
        )


_TRACED: Dict[type, type] = {}


def traced_class(resolved: type) -> type:
    """``PrefixTraceMixin`` over ``resolved`` (one class per resolved class)."""
    cls = _TRACED.get(resolved)
    if cls is None:
        cls = type(f"Dep8PrefixTrace{resolved.__name__}", (PrefixTraceMixin, resolved), {"__module__": __name__})
        _TRACED[resolved] = cls
    return cls


class PrefixTraceClass:
    """The trace's own ``RuntimeHooks.kv_cache_manager_class`` (installed only when enabled and no other fast path
    sets that field): ``PrefixTraceMixin`` over the executor's ``KVCacheManagerV2``; any other class is kept."""

    def __call__(self, resolved: type, kv_cache_config: Any) -> type:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        if not (isinstance(resolved, type) and issubclass(resolved, KVCacheManagerV2)):
            logger.warning_once(
                f"{TAG} dep8 prefix_trace: the executor resolved {getattr(resolved, '__name__', resolved)}, not "
                "KVCacheManagerV2; no trace",
                key="musespark_open.dep8.prefix_trace.declined",
            )
            return resolved
        return traced_class(resolved)
