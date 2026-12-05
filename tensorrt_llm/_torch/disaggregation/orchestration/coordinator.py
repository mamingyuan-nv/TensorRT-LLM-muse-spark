# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor-facing entry points for disaggregated KV transfer.

The executor loops call the disagg state machine only through a
``DisaggTransferCoordinator``. This module must not import ``PyExecutor`` or
hold a reference to it: services are injected, executor-owned behavior is
reached through the ``interfaces`` Protocols.
"""

import atexit
import os
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from tensorrt_llm._torch.disaggregation import prefix_stream
from tensorrt_llm._torch.disaggregation.base.transfer import get_unique_rid
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    is_disagg_inflight_cancel_enabled,
)
from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.disaggregated_params import PREFIX_STREAM_RETRY_MARKER, DisaggScheduleStyle
from tensorrt_llm.logger import logger

from .admission import DisaggTransferAdmissionController
from .interfaces import ActiveRequestRegistry, ExecutorEffects

if TYPE_CHECKING:
    import torch

    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests


def is_gen_only_no_context_benchmark() -> bool:
    """Whether the ``gen_only_no_context`` benchmark skips KV transfer."""
    return os.getenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY") == "1"


#: TRTLLM_DISAGG_BENCHMARK_GEN_ONLY_FENCE_POLL=1 (default off; read only in the gen_only_no_context benchmark): admit a
#: generation request the way a served receive is admitted. A served receive takes the admission readiness fence and
#: polls it before it publishes the destination (the deferred receive of the overlap loop), so admission never blocks
#: the executor thread; the benchmark instead marked the request transmission-complete at once and so waited on that
#: fence in the KV manager's prepare_resources -- a host block of up to one forward step per admitted request that no
#: served run has (11-21 diag04, job 2069019: 99.7 % of the slow critical windows). With the switch, the request is
#: transmission-complete once its fence has completed, checked where a served receive is published (the iteration's
#: transfer poll and the overlap loop's post-wait publish). Benchmark fidelity only: no effect outside that mode.
GEN_ONLY_FENCE_POLL_ENV = "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY_FENCE_POLL"


def gen_only_polls_admission_fence() -> bool:
    """Whether the gen-only benchmark completes an admitted receive on its polled fence (see the env above)."""
    return is_gen_only_no_context_benchmark() and os.getenv(GEN_ONLY_FENCE_POLL_ENV) == "1"


def uses_async_gen_transfer() -> bool:
    """Whether generation KV transfers can remain in flight across iterations."""
    return (
        not is_gen_only_no_context_benchmark()
        and os.getenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP") != "1"
    )


def transfer_window_bypass_eligible(transceiver, dist, is_kv_manager_v2: bool) -> bool:
    """Whether this runtime may skip the executor-level transfer window.

    ``max_tokens_in_buffer`` describes the C++ transceiver's physical buffer.
    The asynchronous Python transceiver does not consume it, and with KV cache
    manager V2 and PP1 its generation requests stay bounded by the scheduler's
    inline KV admission, so no second budget is applied. Other configurations
    keep the window.
    """
    return (
        transceiver is not None
        and transceiver.consumes_transfer_buffer is False
        and uses_async_gen_transfer()
        and dist.pp_size == 1
        and is_kv_manager_v2
    )


#: The unified KV pool (tensorrt_llm/_torch/pyexecutor/kv_pool; off by default). With it on, a context-only request
#: waits at `send_completed_context` for its prefix load's read-back verdict, and a successful `release_transfer`
#: registers the generation rank as the owner of its blocks (`handoff`). Off: the pool package is never imported.
KV_POOL_ENV = "TRTLLM_KV_POOL"


def kv_pool_on() -> bool:
    return os.environ.get(KV_POOL_ENV, "off").strip() not in ("", "off")


def attach_ctx_usage(request: LlmRequest, response) -> None:
    """Copy gen-first context usage from the transfer aux data onto the response; with prefix streaming, mark the
    request's response as created and carry an E4' release (k) on it."""
    disagg_params = request.py_disaggregated_params
    if disagg_params is not None and disagg_params.ctx_usage is not None:
        response.result.ctx_usage = disagg_params.ctx_usage
    if prefix_stream.enabled():
        request.py_prefix_ctx_responded = True
        # k of the context request (an external pool may set it there, before prefill end): the engine's clamped k
        # once it asked the release verdict, else the request's own (the generation side clamps it again)
        requested = getattr(request, "py_prefix_stream_requested", 0)
        if not requested and disagg_params is not None and getattr(disagg_params, "retry_of", None) is None:
            requested = getattr(disagg_params, "prefix_stream_blocks", 0) or 0
        if requested:
            response.result.prefix_stream_blocks = int(requested)
        released = getattr(request, "py_prefix_stream_released", 0)
        if released:
            response.result.prefix_stream_released = int(released)


class DisaggTransferCoordinator:
    """Disagg transfer entry points used by every executor loop variant.

    Several methods perform rank-consensus collectives inside the transceiver
    or over ``dist``; every rank must call them the same number of times per
    iteration. The loops therefore call them unconditionally and rely on the
    coordinator (or ``NoopDisaggCoordinator``) to be a no-op when
    disaggregation is off.
    """

    # Class-level default, so a coordinator assembled without ``__init__``
    # keeps the blocking receive fence.
    _defer_unready_gen_receives = False
    # g13 (_abandon_unpublished_receive): context peers told / not told about a receive dropped
    # before publication. Class-level so an assembled coordinator counts from zero too.
    _abandoned_cancelled_to_ctx = 0
    _abandoned_notify_failed = 0
    # The unified KV pool's send gate (kv_pool/ctx_side.SendGate); None while the pool is off. Class-level so an
    # assembled coordinator runs the old paths.
    _kv_pool_gate = None

    def __init__(
        self,
        *,
        transceiver,
        transfer_manager,
        kv_cache_manager,
        dist,
        effects: ExecutorEffects,
        registry: ActiveRequestRegistry,
        enable_attention_dp: bool,
        force_terminate_ctx_for_partial_reuse: bool,
        draft_kv_cache_manager=None,
        admission_controller: Optional[DisaggTransferAdmissionController] = None,
        is_kv_manager_v2: bool = False,
        defer_unready_gen_receives: bool = False,
    ) -> None:
        self._transceiver = transceiver
        self._transfers = transfer_manager
        self._kv_cache_manager = kv_cache_manager
        self._draft_kv_cache_manager = draft_kv_cache_manager
        self._dist = dist
        self._effects = effects
        self._registry = registry
        self._enable_attention_dp = enable_attention_dp
        self._force_terminate_ctx_for_partial_reuse = force_terminate_ctx_for_partial_reuse
        # Transfer-window budget; None or a disabled controller means no window.
        self._admission_controller = admission_controller
        self._is_kv_manager_v2 = is_kv_manager_v2
        # Context sends that failed after leaving the transfer manager; applied
        # at the next rank-synchronized error pass.
        self._pending_ctx_transfer_failures: Set[int] = set()
        # Failed context sends whose last claim released after they left the active list: terminated
        # here (see release_transfer); their count and full-attention page estimate feed the warning.
        self._failed_release_terminated = 0
        self._failed_release_pages = 0
        self._failed_release_reported = 0  # the count at the last periodic stats line
        self._failed_release_next_stats = 0.0
        # Timed-out generation requests whose error response waits for the
        # ADP-safe consensus point.
        self._pending_timed_out_requests: List[LlmRequest] = []
        # Requests whose timed-out transfer was already cancelled in flight.
        self._timed_out_ctx_cancelled_ids: Set[int] = set()
        self._timed_out_gen_cancelled_ids: Set[int] = set()
        self._inflight_cancel_unsupported_logged = False
        # TLLM_ADP_ERROR_VOTE_GATE=1 (default off): under multi-rank ADP, decide with one int64 all-gather of
        # the local error count whether any rank has a failed transfer before running the pickled object vote
        # in handle_errors_synced. Same outcome in every case (a vote with no error ids fails nothing); it
        # replaces two MPI calls plus pickling per iteration in the common no-error case. Read once; set it
        # identically on every rank of a server. (Port of GLM-5.3 62ed6c5faf.)
        self._error_vote_int64_gate = os.environ.get("TLLM_ADP_ERROR_VOTE_GATE", "0") == "1"
        # When a forward is still in flight at admission, as under the overlap
        # scheduler, an asynchronous receive whose admission readiness event
        # has not completed is published by a later poll instead of blocking
        # the executor thread on that event.
        self._defer_unready_gen_receives = defer_unready_gen_receives
        # Gen-only benchmark with TRTLLM_DISAGG_BENCHMARK_GEN_ONLY_FENCE_POLL=1: admitted receives wait on their
        # polled fence as served deferred receives do, then complete without a transfer.
        self._gen_only_fence_poll = defer_unready_gen_receives and gen_only_polls_admission_fence()
        # Prepared generation requests awaiting publication, in admission
        # order, each with the readiness event its cache admission recorded.
        self._unpublished_gen_receives: Dict[
            int, Tuple[LlmRequest, Optional["torch.cuda.Event"]]
        ] = {}
        if kv_pool_on():
            self._kv_pool_gate = self._make_kv_pool_gate()
        # Prefix streaming (TRTLLM_PREFIX_STREAM=1, prefix_stream.py): the generation side's landing gate, the
        # context side's release triggers waiting for their request ({unique rid: (blocks, first seen)}), and the
        # context's prefix hold-time record. All None / empty when off.
        self._prefix_gate: Optional[prefix_stream.GenLandingGate] = None
        self._prefix_triggers: Dict[int, Tuple[int, float]] = {}
        self._prefix_released: Set[int] = set()
        self._prefix_hold: Optional[prefix_stream.HoldStats] = None
        if prefix_stream.enabled():
            lander = prefix_stream.get_lander()
            if lander is not None:
                bind = getattr(lander, "bind", None)
                if bind is not None:
                    bind(kv_cache_manager=kv_cache_manager, transceiver=transceiver)
                self._prefix_gate = prefix_stream.GenLandingGate(lander, prefix_stream.deadline_s())
            self._prefix_hold = prefix_stream.HoldStats()
            logger.info(
                f"prefix streaming on: lander {type(lander).__name__ if lander is not None else None}, "
                f"landing deadline {prefix_stream.deadline_s() * 1e3:.0f} ms"
            )
            # the final counts: the periodic line can miss the last events before the process exits
            atexit.register(lambda: logger.info(f"{self.prefix_stream_summary()} (final)"))

    # -- prefix streaming (TRTLLM_PREFIX_STREAM; prefix_stream.py) ----------

    def _gate_prefix_landings(
        self, admitted: List[LlmRequest], fences: Dict[int, Optional["torch.cuda.Event"]]
    ) -> List[LlmRequest]:
        """E3: hand each admitted request that asks for a landed prefix (k > 0) to the lander and hold it, unpublished
        and out of the schedulable range, in the gate; returns the rest, which go on as today."""
        tpb = int(self._kv_cache_manager.tokens_per_block)
        rest = []
        on_retry = getattr(self._prefix_gate.lander, "on_retry", None)
        for req in admitted:
            k = prefix_stream.requested_blocks(req, tpb)
            if k <= 0:
                params = req.py_disaggregated_params
                if on_retry is not None and getattr(params, "retry_of", None) is not None:
                    on_retry(req.py_request_id, req)
                rest.append(req)
                continue
            fence = fences.get(req.py_request_id)
            if req.py_request_id not in fences:
                take = getattr(self._kv_cache_manager, "take_disagg_receive_ready", None)
                fence = take(req) if take is not None else None
            pages = self._transceiver.prefix_block_slots(req, k)
            self._prefix_gate.admit(req, k, pages, fence)
            # As a deferred receive: out of DISAGG_GENERATION_INIT, so the scheduler does not admit it again.
            req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        return rest

    def _advance_prefix_landings(self) -> None:
        """Publish every gated receive whose landing ended: with its k when it landed, with k = 0 (the whole prompt,
        today's hand-off) when it failed or ran past the deadline. Rank-local and non-blocking."""

        def live(req: LlmRequest) -> bool:
            return req.state in (
                LlmRequestState.DISAGG_GENERATION_INIT,
                LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            )

        ready, dropped = self._prefix_gate.advance(live)
        for req in dropped:
            self._abandon_unpublished_receive(req)
        if self._prefix_hold is not None:
            self._prefix_log()
        if not ready:
            return
        defer = self._defer_unready_gen_receives
        published = []
        tpb = int(self._kv_cache_manager.tokens_per_block)
        for req, k, fence in ready:
            released = prefix_stream.released_blocks(req, tpb)
            if released and not k:
                # E4': the context no longer holds [0, k). The receive still leaves them out (the context's request
                # then ends through its normal path); the transfer outcome is reported failed, for the router's retry.
                k = released
                req.py_prefix_stream_unlanded = True
                self._prefix_gate.stats.unlanded_after_release += 1
            req.py_prefix_stream_k = int(k)
            if defer:
                self._unpublished_gen_receives[req.py_request_id] = (req, fence)
            else:
                self._transceiver.request_and_receive_async(req)
                published.append(req)
        if defer:
            self._publish_ready_gen_receives()
        else:
            self._stamp_gen_transfer_start(published)

    def _release_landed_prefixes(self) -> None:
        """E4 at receive: release the full-attention prefix blocks every receiver of a request left out of its table,
        once the request is past its prefill (its last commit and its last forward are done) and sending."""
        now = time.monotonic()
        for unique_rid, k in self._transceiver.take_prefix_release_triggers():
            self._prefix_triggers[unique_rid] = (k, now)
            self._prefix_hold.triggers += 1
        take_conflicts = getattr(self._transceiver, "take_prefix_release_conflicts", None)
        conflicts = take_conflicts() if take_conflicts is not None else []
        if conflicts or getattr(self, "_prefix_conflicts", None):
            self._cancel_release_conflicts(conflicts)
        if self._prefix_triggers:
            by_rid = {get_unique_rid(r): r for r in self._transfers.requests_in_transfer().values()}
            for unique_rid, (k, seen) in list(self._prefix_triggers.items()):
                req = by_rid.get(unique_rid)
                if req is None or req.state != LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS:
                    if now - seen > prefix_stream.TRIGGER_TTL_S:
                        del self._prefix_triggers[unique_rid]
                    continue
                del self._prefix_triggers[unique_rid]
                if req.py_request_id in self._prefix_released:
                    continue
                release = getattr(self._kv_cache_manager, "release_prefix_blocks", None)
                before = self._prefix_available_pages()
                n = release(req, k) if release is not None else 0
                after = self._prefix_available_pages()
                if before is not None and after is not None:
                    self._prefix_hold.available_gain += after - before
                self._prefix_released.add(req.py_request_id)
                req.py_prefix_released_at = now
                start = getattr(req, "py_prefix_prefill_end", None)
                if start is not None:
                    self._prefix_hold.released_ms.append((now - start) * 1e3)
                self._prefix_hold.released_blocks += int(n)
                if release is not None:
                    self._notify_prefix_released(req, int(k))
        self._prefix_log()

    @staticmethod
    def _notify_prefix_released(req: LlmRequest, k: int) -> None:
        """kv_hooks.on_prefix_released(req, k) (optional hook): blocks [0, k) of the full-attention groups went back to
        the cache manager (at receive, or at prefill end)."""
        from tensorrt_llm._torch.pyexecutor import kv_hooks

        hook = getattr(kv_hooks.active(), "on_prefix_released", None)
        if hook is not None:
            hook(req, k)

    def _cancel_release_conflicts(self, conflicts: List[int]) -> None:
        """E4': a receiver asked for blocks this context released at prefill end (a generation server that does not
        land them). Its transfer never started (the sender did not mark the receivers ready); cancel it and fail the
        request, so neither side waits and no released page is read."""
        pending = getattr(self, "_prefix_conflicts", None)
        if pending is None:
            pending = self._prefix_conflicts = set()
        pending.update(conflicts)
        if not pending:
            return
        by_rid = {get_unique_rid(r): r for r in self._transfers.requests_in_transfer().values()}
        for unique_rid in list(pending):
            req = by_rid.get(unique_rid)
            if req is None:
                pending.discard(unique_rid)
                continue
            if not self._transceiver.cancel_request(req):
                continue  # a task is mid-write: next round
            pending.discard(unique_rid)
            self._prefix_hold.release_conflicts += 1
            logger.error(f"prefix streaming: request {req.py_request_id}'s receivers asked for the prefix blocks "
                         "released at prefill end; its transfer is cancelled")
            req.state = LlmRequestState.DISAGG_TRANS_ERROR
            self.release_transfer(req)

    def _prefix_log(self) -> None:
        """The prefix-streaming summary line, at most every prefix_stream.STATS_EVERY_S."""
        now = time.monotonic()
        if now - getattr(self, "_prefix_last_log", 0.0) >= prefix_stream.STATS_EVERY_S:
            self._prefix_last_log = now
            logger.info(self.prefix_stream_summary())

    def _prefix_pages_in_use(self) -> Optional[int]:
        """Pages of the cache manager's GPU pools held by live requests (total - free - evictable), or None."""
        impl = getattr(self._kv_cache_manager, "impl", None)
        stats = getattr(impl, "get_storage_statistics", None)
        if stats is None:
            return None
        return sum(int(s.total) - int(s.available) for s in stats())

    def _prefix_available_pages(self) -> Optional[int]:
        """Free + evictable pages of the cache manager's GPU pools (None when it cannot tell)."""
        impl = getattr(self._kv_cache_manager, "impl", None)
        stats = getattr(impl, "get_storage_statistics", None)
        if stats is None:
            return None
        return sum(int(s.available) for s in stats())

    def _ask_prefix_release_verdict(self, req: LlmRequest) -> None:
        """At prefill end, ask the external judge whether blocks [0, k) may go at once (two leased copies exist
        elsewhere). A yes releases them now with TRTLLM_PREFIX_STREAM_PREFILL_END_RELEASE=1 (E4', before the response
        exists); otherwise it is only counted, and the request keeps its prefix until its receivers leave it out
        (release at receive). Timed: it runs on the executor thread."""
        k = prefix_stream.requested_blocks(req, int(self._kv_cache_manager.tokens_per_block))
        if k <= 0:
            return
        req.py_prefix_stream_requested = int(k)
        t0 = time.perf_counter()
        ok = prefix_stream.get_release_verdict().release_ok(req, k)
        us = (time.perf_counter() - t0) * 1e6
        self._prefix_hold.verdict_us.append(us)
        if us > prefix_stream.VERDICT_BUDGET_US and not getattr(self, "_prefix_verdict_slow_logged", False):
            self._prefix_verdict_slow_logged = True
            logger.warning(f"prefix streaming: a release verdict took {us:.0f} us on the executor thread (budget "
                           f"{prefix_stream.VERDICT_BUDGET_US:.0f} us); it must answer from rank-local state")
        if not ok:
            return
        if prefix_stream.prefill_end_release_enabled() and not getattr(req, "py_prefix_ctx_responded", False):
            self._release_prefix_at_prefill_end(req, k)
            return
        self._prefix_verdict_ok = getattr(self, "_prefix_verdict_ok", 0) + 1
        if self._prefix_verdict_ok == 1:
            logger.warning("prefix streaming: the release verdict allowed a release at prefill end (E4') but "
                           f"{prefix_stream.PREFILL_END_ENV} is off (or the response already left); the prefix is "
                           "released at receive")

    def _release_prefix_at_prefill_end(self, req: LlmRequest, k: int) -> None:
        """E4': release blocks [0, k) of the full-attention groups now, before the context response is created, and
        mark the response (``prefix_stream_released``) so the generation side lands them itself. The transfer worker
        is told, so a receiver that still asks for them gets its transfer cancelled instead of bytes."""
        now = time.monotonic()
        release = getattr(self._kv_cache_manager, "release_prefix_blocks", None)
        if release is None:
            return
        if os.environ.get("TRTLLM_DISAGG_KV_DIGEST_DIR"):
            # the debug KV digest of the pages about to go (the last slice's digest no longer holds [0, k))
            write = getattr(self._transceiver, "_write_kv_digest", None)
            if write is not None:
                write("ctx_prefill_end", req, get_unique_rid(req))
        before = self._prefix_available_pages()
        n = release(req, k)
        after = self._prefix_available_pages()
        if before is not None and after is not None:
            self._prefix_hold.available_gain += after - before
        self._prefix_released.add(req.py_request_id)
        req.py_prefix_released_at = now
        req.py_prefix_stream_released = int(k)
        note = getattr(self._transceiver, "note_prefill_end_release", None)
        if note is not None:
            note(req, int(k))
        self._notify_prefix_released(req, int(k))
        hold = self._prefix_hold
        hold.prefill_end_releases += 1
        hold.released_blocks += int(n)
        start = getattr(req, "py_prefix_prefill_end", None)
        if start is not None:
            hold.released_ms.append((now - start) * 1e3)

    def _mark_unlandable_releases(self, admitted: List[LlmRequest]) -> None:
        """E4' on a generation rank that cannot land (no lander): a request whose context released [0, k) still
        leaves them out of its receive, and its outcome is reported failed, for the router's retry."""
        tpb = int(self._kv_cache_manager.tokens_per_block)
        for req in admitted:
            released = prefix_stream.released_blocks(req, tpb)
            if released:
                req.py_prefix_stream_k = released
                req.py_prefix_stream_unlanded = True
                self._prefix_hold.unlanded_no_lander += 1

    def _note_prefix_transfer_end(self, request: LlmRequest) -> None:
        """At the transfer's release: a request that kept its prefix records its whole hold (today's); one released at
        receive records how much earlier than its transfer end the prefix went (what release at receive saves)."""
        now = time.monotonic()
        start = getattr(request, "py_prefix_prefill_end", None)
        if request.py_request_id in self._prefix_released:
            released_at = getattr(request, "py_prefix_released_at", None)
            if released_at is not None:
                self._prefix_hold.saved_ms.append((now - released_at) * 1e3)
            if start is not None:
                self._prefix_hold.released_to_end_ms.append((now - start) * 1e3)
        elif start is not None:
            self._prefix_hold.to_end_ms.append((now - start) * 1e3)
        self._prefix_released.discard(request.py_request_id)

    def prefix_stream_summary(self) -> Optional[str]:
        """The hold-time and landing summary (None when prefix streaming is off), with the GPU pools' pages in use now
        and at the first summary (a leak check: at idle the two match)."""
        if self._prefix_hold is None:
            return None
        out = self._prefix_hold.summary()
        in_use = self._prefix_pages_in_use()
        if in_use is not None:
            first = self.__dict__.setdefault("_prefix_first_in_use", in_use)
            out += f"; GPU pages in use {in_use} (first summary {first})"
        if self._prefix_gate is not None:
            st = self._prefix_gate.stats
            waits = prefix_stream.HoldStats._pct(st.wait_ms)
            out += (f"; gen gate admitted {st.admitted} landed {dict(st.landed)} failed->k0 {st.fell_back_failed} "
                    f"timeout->k0 {st.fell_back_timeout} dropped {st.dropped} wait ms {waits}; landed requests' "
                    f"hand-off bytes {st.published_bytes} of {st.full_bytes} for their whole prompt; released at "
                    f"prefill end but not landed (rung 3) {st.unlanded_after_release}; deadline ms "
                    f"{prefix_stream.HoldStats._pct(st.deadline_ms)}; cancel -> quiesced ms "
                    f"{prefix_stream.HoldStats._pct(st.quiesce_ms)} pending {self._prefix_gate.cancels_pending()}; "
                    f"freed while held {st.freed_while_held}; landed wait / ETA "
                    f"{prefix_stream.HoldStats._pct(st.landed_over_eta)}; wait ms by outcome "
                    + "; ".join(f"{k} {prefix_stream.HoldStats._pct(v)}" for k, v in sorted(st.wait_ms_by.items())))
        return out

    # -- the unified KV pool (TRTLLM_KV_POOL; kv_pool/ctx_side.py) -----------

    def _make_kv_pool_gate(self):
        """The gate of `send_completed_context`: a finished context-only request whose prefix load is not verified
        yet is held -- DISAGG_CONTEXT_WAIT_SCHEDULER, out of the batch and of the response pass -- and offered again
        every round; a bad verdict fails it through the rank-synchronized error path (spec 2.8), or, in the pool's
        landed-after-H2D mode, restarts it: it recomputes from its prompt (the executor's
        `restart_for_bad_verdict`, an effect)."""
        from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side

        if getattr(self._transceiver, "pipeline_transfer_enabled", False) is True:
            raise ValueError(
                f"{KV_POOL_ENV} needs pipelined KV transfer off: a slice would leave before its load is verified"
            )

        def finished(req: LlmRequest) -> bool:
            return (
                req.is_context_only_request
                and not req.is_finished_due_to_cancellation
                and (req.is_context_finished or req.is_finished_due_to_length)
            )

        def hold(req: LlmRequest):
            state = req.state
            req.state = LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
            return state

        def unhold(req: LlmRequest, state) -> bool:
            # Only a request still held goes back: one cancelled or failed meanwhile keeps the state it has now.
            if req.state != LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER:
                return False
            req.state = state
            return True

        def fail(req: LlmRequest, reason: str) -> None:
            pool = ctx_side.active()
            if pool is not None:
                pool.note_end(req.request_id, "verify_failed")
            logger.error(
                f"[DisaggCoordinator] request {req.py_request_id}: its prefix load failed verification ({reason}); "
                "it fails instead of being sent"
            )
            # Applied by the next rank-synchronized error pass (handle_errors_synced), while the request stays held.
            self._pending_ctx_transfer_failures.add(get_unique_rid(req))

        return ctx_side.SendGate(
            ctx_side.active,
            finished=finished,
            hold=hold,
            unhold=unhold,
            fail=fail,
            rid_of=lambda req: req.request_id,
            key_of=lambda req: req.py_request_id,
            restart=self._effects.restart_for_bad_verdict,
        )

    def _kv_pool_transfer_ended(self, request: LlmRequest, succeeded: bool) -> None:
        """A context send ended: on success the generation rank owns the request's blocks (`handoff`, with the peer
        `_add_req_info` copied and the request's maximum new tokens, the directory's short-decode valve; with the
        readable copy, TRTLLM_KV_POOL_CTX_COPY, its FA pages and their reuse-tree key); otherwise the reason is noted
        for the release of its pages."""
        from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side

        pool = ctx_side.active()
        peers = ctx_side.handoff_table().take(get_unique_rid(request))
        if pool is None:
            return
        if succeeded:
            manager = self._kv_cache_manager  # the chain key: increment 2's tree sample (built only at the hand-off)
            pool.handoff(request.request_id, peers, max_new=getattr(request, "py_max_new_tokens", None),
                         isl=getattr(request, "prompt_len", None),
                         chain_key=lambda: ctx_side.chain_key(manager, request),
                         copy=lambda: ctx_side.copy_key(manager, request, pool.fa_group))
        else:
            pool.note_end(
                request.request_id, "timeout" if getattr(request, "py_kv_transfer_timed_out", False) else "send_failed"
            )

    # -- loop head -----------------------------------------------------------

    @nvtx_range("handle_errors_synced")
    def handle_errors_synced(self) -> None:
        """Rank-safe disagg cache error and poison handler.

        Called from the top of every executor iteration. Buffer poison is
        reduced over the full executor world because one poisoned PP/DP rank
        requires the whole distributed executor to stop. ADP TP ranks then
        vote on failed request IDs and fail matching local replicas together;
        otherwise the downstream ``tp_gather`` in ``_enqueue_responses``
        deadlocks or leaves peer replicas running.
        """
        pending_ids = self.take_pending_context_failures()
        pending_requests = (
            [req for req in self._registry.active_requests() if get_unique_rid(req) in pending_ids]
            if pending_ids
            else []
        )
        for request in pending_requests:
            request.state = LlmRequestState.DISAGG_TRANS_ERROR

        if self.inflight_cancel_active():
            local_poisoned = self._transceiver.has_poisoned_transfer_buffer()
            if self._dist.world_size != 1:
                any_poisoned = bool(self._dist.allreduce(int(local_poisoned), op=ReduceOp.MAX))
            else:
                any_poisoned = local_poisoned
            if any_poisoned:
                self._effects.fail_fatal(
                    "Disagg KV cache transfer buffer is poisoned; process restart is required"
                )
                return

        if not (self._enable_attention_dp and self._dist.world_size != 1):
            if pending_requests:
                self._check_transfer_errors("context requests")
            return

        local_error_requests = [
            req
            for req in self._registry.active_requests()
            if req.state == LlmRequestState.DISAGG_TRANS_ERROR
        ]
        if self._error_vote_int64_gate and not bool(
            self._dist.tp_allgather_int64([len(local_error_requests)]).any()
        ):
            # No rank has a failed transfer: every rank's vote would be empty and nothing would fail.
            return
        local_vote = {
            "error_ids": [self._vote_id(req) for req in local_error_requests],
            "blocked_ids": [
                self._vote_id(req)
                for req in local_error_requests
                if self._is_error_cleanup_blocked(req)
            ],
        }
        all_votes = self._dist.tp_allgather(local_vote)
        voted_error_ids = {rid for vote in all_votes for rid in vote["error_ids"]}
        blocked_error_ids = {rid for vote in all_votes for rid in vote["blocked_ids"]}
        ready_error_ids = voted_error_ids - blocked_error_ids
        if not ready_error_ids:
            return
        local_voted_error_requests = [
            req for req in self._registry.active_requests() if self._vote_id(req) in ready_error_ids
        ]
        logger.warning(
            f"Disagg KV cache transfer error: rank={self._dist.rank} "
            f"local_err_count={len(local_error_requests)}, "
            f"voted_err_count={len(voted_error_ids)}, "
            f"blocked_err_count={len(voted_error_ids & blocked_error_ids)}"
        )
        self._fail_transfer_errors("Disagg KV cache transfer error", local_voted_error_requests)

    @nvtx_range("prepare_context_schedulable")
    def prepare_context_schedulable(self, new_requests: List[LlmRequest]) -> None:
        """Let the transceiver gate generation-first context requests.

        Context-first context requests are schedulable at once; for
        generation-first ones the transceiver decides when the peer is ready.
        """
        gen_first_ctx_requests = [
            req
            for req in new_requests
            if req.is_context_only_request
            and req.py_disaggregated_params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
        ]
        # Always call prepare_context_requests, with new requests or without,
        # so the consensus inside it can promote requests whose peer info has
        # arrived on every rank.
        self._transceiver.prepare_context_requests(gen_first_ctx_requests)

    @nvtx_range("poll_gen_transfers")
    def poll_gen_transfers(self) -> None:
        """Poll receive-side transfers and their timeouts; rank-synchronized."""
        if not uses_async_gen_transfer():
            if self._gen_only_fence_poll and self._unpublished_gen_receives:
                self._publish_ready_gen_receives()
            return
        if self._defer_unready_gen_receives:
            self._publish_ready_gen_receives()
        # Gen-transfer status performs cross-rank consensus internally. Enter
        # it symmetrically; ranks with no ready local future contribute an
        # empty ready set.
        self.reap_gen_receives(0)
        if self.inflight_cancel_active():
            self._cancel_timed_out_gen_transfers()
            self._check_gen_transfer_errors_consensus()

    @nvtx_range("check_transfer_timeouts")
    def check_transfer_timeouts(self, only_with_context_sends: bool = False) -> None:
        """Flag transfers that exceeded ``kv_transfer_timeout_ms``.

        ``only_with_context_sends`` keeps the post-batch call sites gated on an
        in-flight context send, as they were before the extraction.
        """
        if only_with_context_sends and not self._transfers.has_any_inflight_requests():
            return
        timeout_ms = self._transceiver.kv_transfer_timeout_ms
        if timeout_ms is None:
            return

        def flag_if_timed_out(req: LlmRequest, kind: str) -> None:
            if req.py_kv_transfer_start_time is None:
                return
            elapsed_ms = (time.monotonic() - req.py_kv_transfer_start_time) * 1000
            if elapsed_ms > timeout_ms and not req.py_kv_transfer_timed_out:
                verb = (
                    "Requesting cancellation for"
                    if self.inflight_cancel_active()
                    else "Observed timeout on"
                )
                logger.warning(
                    f"{verb} {kind} request {req.py_request_id} due to KV cache "
                    f"transfer timeout: elapsed {elapsed_ms:.0f}ms > "
                    f"kv_transfer_timeout_ms={timeout_ms}ms"
                )
                req.py_kv_transfer_timed_out = True

        # Context requests start their clock on the last chunk, which is also
        # when they enter the transfer manager, so this covers the whole
        # context side.
        for req in self._transfers.requests_in_transfer().values():
            flag_if_timed_out(req, "context")
        for req in self._registry.active_requests():
            if req.is_disagg_generation_transmission_in_progress:
                flag_if_timed_out(req, "generation")

    # -- scheduling ----------------------------------------------------------

    def admit(self, fitting_gen_init: List[LlmRequest]) -> Tuple[List[LlmRequest], bool]:
        """Select the gen-init requests that may start receiving this iteration.

        Returns ``(admitted, blocked_by_active_transfers)``.
        """
        # gen_only_no_context has no CTX worker and does not transfer data.
        # Real synchronous gen_only transfers still honor the budget to bound
        # the number of blocking transfers started in one executor iteration.
        if is_gen_only_no_context_benchmark():
            return fitting_gen_init, False

        if not (self._transfer_window_is_active() and fitting_gen_init):
            return fitting_gen_init, False

        controller = self._admission_controller
        admission_result = controller.select(self._registry.active_requests(), fitting_gen_init)
        if admission_result.deferred_request_count > 0:
            logger.debug(
                "Disagg transfer admission deferred "
                f"{admission_result.deferred_request_count} requests; "
                f"active transfer blocks={admission_result.active_transfer_blocks}, "
                f"admitted transfer blocks={admission_result.admitted_transfer_blocks}, "
                f"budget={controller.max_transfer_blocks}"
            )

        self.revert_deferred_gen_init(fitting_gen_init, admission_result.admitted_requests)

        return (
            admission_result.admitted_requests,
            admission_result.is_blocked_by_active_transfers(),
        )

    def revert_deferred_gen_init(
        self, candidates: List[LlmRequest], admitted: List[LlmRequest]
    ) -> None:
        """Release KV allocated for candidates that were not admitted.

        Scheduler V2 allocates KV while evaluating generation-init requests.
        This reconciliation is required both after transfer-window admission
        and when a PP follower's local candidates differ from the canonical
        schedule propagated by rank 0.
        """
        if not (self._is_kv_manager_v2 and candidates):
            return

        admitted_request_ids = {request.py_request_id for request in admitted}
        deferred_requests = [
            request for request in candidates if request.py_request_id not in admitted_request_ids
        ]
        if deferred_requests:
            self._effects.revert_ctx_alloc(deferred_requests)

    def _transfer_window_is_active(self) -> bool:
        """Whether the executor-level transfer window bounds admission."""
        return (
            self._admission_controller is not None
            and self._admission_controller.enabled()
            and not transfer_window_bypass_eligible(
                self._transceiver, self._dist, self._is_kv_manager_v2
            )
        )

    @nvtx_range("receive_gen_init")
    def receive_gen_init(self, admitted: List[LlmRequest]) -> None:
        """Prepare executor resources for the admitted gen-init requests, then
        start their KV receive in the configured transfer mode."""
        if not admitted:
            return
        defer_unready = self._defer_unready_gen_receives and (
            uses_async_gen_transfer() or self._gen_only_fence_poll
        )
        # Take the admission readiness events first, so preparing resources
        # does not block this thread on them; publication polls them instead.
        fences = self._take_receive_fences(admitted) if defer_unready else {}
        self._effects.prepare_gen_resources(admitted)
        if self._prefix_gate is not None and uses_async_gen_transfer() and not is_gen_only_no_context_benchmark():
            admitted = self._gate_prefix_landings(admitted, fences)
            if not admitted:
                self.reap_gen_receives(0)
                return
        elif self._prefix_hold is not None:
            self._mark_unlandable_releases(admitted)

        # gen_only_no_context has no CTX worker, so mark each request as
        # transmission-complete immediately (with the fence poll: once its
        # admission fence has completed, as a served receive is published).
        if is_gen_only_no_context_benchmark():
            if self._gen_only_fence_poll:
                for req in admitted:
                    self._unpublished_gen_receives[req.py_request_id] = (
                        req,
                        fences.get(req.py_request_id),
                    )
                    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
                self._publish_ready_gen_receives()
                return
            for req in admitted:
                req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
            return

        if not uses_async_gen_transfer():
            # Resources have already been prepared for every request in this
            # batch. Drain all synchronous receives even after one fails so no
            # prepared request is left in DISAGG_GENERATION_INIT.
            for req in admitted:
                self._transceiver.request_and_receive_sync(req)
            self._check_transfer_errors("generation requests")
            return

        if defer_unready:
            for req in admitted:
                self._unpublished_gen_receives[req.py_request_id] = (
                    req,
                    fences.get(req.py_request_id),
                )
            self._publish_ready_gen_receives()
            # A request still waiting leaves DISAGG_GENERATION_INIT as well, so
            # every admitted request ends in the same state on every rank and
            # the scheduler does not admit it again.
            for req in admitted:
                if req.py_request_id in self._unpublished_gen_receives:
                    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        else:
            for req in admitted:
                self._transceiver.request_and_receive_async(req)
            self._stamp_gen_transfer_start(admitted)

        self.reap_gen_receives(0)

    def _take_receive_fences(
        self, requests: List[LlmRequest]
    ) -> Dict[int, Optional["torch.cuda.Event"]]:
        """Take each request's admission readiness event from the cache manager."""
        take = getattr(self._kv_cache_manager, "take_disagg_receive_ready", None)
        if take is None:
            return {}
        return {req.py_request_id: take(req) for req in requests}

    def publish_ready_gen_receives(self) -> None:
        """Rank-local, non-blocking: start each admitted receive whose admission
        readiness event has completed.

        The overlap loop calls this once the previous forward is known to be
        done, so a receive admitted while that forward was in flight starts then
        instead of at the next iteration's poll. No collective runs here; the
        rank-synchronized status poll stays in ``reap_gen_receives``.
        """
        if self._defer_unready_gen_receives and self._unpublished_gen_receives:
            self._publish_ready_gen_receives()

    def _publish_ready_gen_receives(self) -> None:
        """Start the asynchronous receive of each waiting request whose
        admission readiness event has completed.

        RDMA cannot observe stream ordering, so a destination is published
        only after the event its admission recorded. The event is polled,
        never waited on, so the next forward's host work stays overlapped with
        the GPU; and it is never re-recorded, since a newer event would also
        cover every later forward.
        """
        published = []
        for request_id, (req, ready) in list(self._unpublished_gen_receives.items()):
            if req.state not in (
                LlmRequestState.DISAGG_GENERATION_INIT,
                LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            ):
                # Failed or finished before publication; nothing to start. The
                # context peer was never addressed, so tell it (g13).
                del self._unpublished_gen_receives[request_id]
                if not self._gen_only_fence_poll:  # the gen-only benchmark has no context peer
                    self._abandon_unpublished_receive(req)
                continue
            if ready is not None and not ready.query():
                continue
            del self._unpublished_gen_receives[request_id]
            if self._gen_only_fence_poll:
                # Gen-only benchmark: no transfer; the receive is complete once its fence is.
                req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
                continue
            self._transceiver.request_and_receive_async(req)
            published.append(req)
        self._stamp_gen_transfer_start(published)

    def _stamp_gen_transfer_start(self, requests: List[LlmRequest]) -> None:
        """Start the transfer-timeout clock of each receive now in flight."""
        if self._transceiver.kv_transfer_timeout_ms is None:
            return
        for req in requests:
            if req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
                req.py_kv_transfer_start_time = time.monotonic()

    def _abandon_unpublished_receive(self, req: LlmRequest) -> None:
        """Tell the context peer that a receive dropped before publication will never start (g13).

        A request leaves ``_unpublished_gen_receives`` unpublished when it fails or finishes while
        its admission readiness event is pending (``_publish_ready_gen_receives``) or is freed then
        (``forget_request``). Without a published receive it has no recv session, so the normal
        cancel path (``request_cancellation`` -> ``cancel_request``) reaches nobody, and the context
        peer would keep its send session (and a DFlash drafter-state staging slot) until the
        transfer timeout. This sends the CANCEL_SESSION a started receive's cancel sends; it
        carries only the request id, so nothing is published and the fence's ordering guarantee
        (no destination writable before the event completes) is untouched. Idempotent on the peer,
        rank-local, no collective, never raises. A transceiver without
        ``abandon_unpublished_receive`` (the C++ one, test fakes) is left as it was.
        """
        abandon = getattr(self._transceiver, "abandon_unpublished_receive", None)
        if abandon is None:
            return
        try:
            sent = bool(abandon(req))
        except Exception as error:
            sent = False
            logger.warning(
                f"[DisaggCoordinator] could not tell the context peer that unpublished request "
                f"{req.py_request_id} is gone; the transfer timeout releases it: {error!r}"
            )
        if sent:
            self._abandoned_cancelled_to_ctx += 1
        else:
            self._abandoned_notify_failed += 1
        if self._abandoned_cancelled_to_ctx + self._abandoned_notify_failed == 1:
            logger.info(
                f"[DisaggCoordinator] first receive dropped before publication, request "
                f"{req.py_request_id}: "
                + (
                    "cancel sent to the context peer (it retires the send session and frees the "
                    "DFlash staging slot)"
                    if sent
                    else "the context peer was not told (unknown peer or send failed; the transfer "
                    "timeout releases it)"
                )
            )

    def poll_progress_when_idle(self) -> None:
        """Reap completed context KV transfers so their blocks can be freed.

        A synchronous GEN receive blocks rank-locally, so a multi-rank worker
        must not enter the context status collective here. A single-rank
        worker cannot diverge and polls only while a send is in flight.
        """
        gate = getattr(self, "_kv_pool_gate", None)
        if gate is not None and gate.holding():
            # Requests held for their verdict are offered again even when no batch ran.
            self.send_completed_context([])
        uses_synchronous_gen_transfer = (
            not uses_async_gen_transfer() and not is_gen_only_no_context_benchmark()
        )
        should_poll_synchronous_context_status = (
            uses_synchronous_gen_transfer
            and self._dist.world_size == 1
            and self._transfers.has_any_inflight_requests()
        )
        if uses_synchronous_gen_transfer and not should_poll_synchronous_context_status:
            return

        self.reap_context_sends(0)

    # -- batch execution -----------------------------------------------------

    def completed_gen_receives(self, scheduled_batch: "ScheduledRequests") -> List[LlmRequest]:
        """Generation requests in the batch whose KV receive has completed.

        Read-only: the executor prepares batch-level resources for these
        requests while they are still transmission-complete, then calls
        ``try_finish_gen_receive`` for each request in the batch.
        """
        return [
            req
            for req in scheduled_batch.generation_requests
            if req.is_disagg_generation_transmission_complete
        ]

    def try_finish_gen_receive(self, request: LlmRequest) -> bool:
        """Close out a completed KV receive and hand the request to generation.

        Returns False, touching nothing, when the request is no longer
        transmission-complete (batch-level preparation may have failed and
        terminated it). Errors from the transfer side propagate.
        """
        if not request.is_disagg_generation_transmission_complete:
            return False
        if getattr(request, "py_prefix_stream_unlanded", False):
            # E4': never reached (an unlanded receive is reported failed); if it were, its [0, k) pages hold no KV:
            # fail it rather than decode it or commit those pages to the reuse tree.
            self._prefix_hold.unlanded_reached_generation += 1
            logger.error(f"prefix streaming: request {request.py_request_id} reached generation without its released "
                         "prefix landed; failed, not committed")
            request.state = LlmRequestState.DISAGG_TRANS_ERROR
            return False
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        # commit_blocks_for_reuse requires the position to be at the prompt end.
        request.context_current_position = request.prompt_len
        self._transceiver.commit_blocks_for_reuse(request)
        request.py_kv_transfer_start_time = None
        request.py_kv_transfer_timed_out = False
        if self._prefix_gate is not None:
            self._prefix_after_receive(request)
        return True

    def _prefix_after_receive(self, request: LlmRequest) -> None:
        """Hand the lander a request whose prompt KV is complete (landed prefix + received blocks), when it asks for
        them (``after_receive``: a test lander snapshots a prefix there)."""
        k = int(getattr(request, "py_prefix_stream_k", 0) or 0)
        if k > 0:
            published, full = self._transceiver.prefix_stream_bytes(request)
            st = self._prefix_gate.stats
            st.published_bytes += published
            st.full_bytes += full
        hook = getattr(self._prefix_gate.lander, "after_receive", None)
        if hook is None:
            return
        hook(request, self._transceiver.prefix_block_slots(request, -(-int(request.prompt_len) // int(
            self._kv_cache_manager.tokens_per_block))))

    def send_completed_context(self, requests: List[LlmRequest]) -> None:
        """Start async KV sends for finished context-only requests."""
        gate = getattr(self, "_kv_pool_gate", None)
        if gate is not None:
            # Held until their load's read-back verdict; earlier held ones whose verdict came in go out now.
            requests = gate.admit(requests)
        # Do not send more chunks after an in-flight cancellation.
        cancel_pending_ids = set(self._registry.canceled_request_ids())
        bridge_enabled = getattr(self._transceiver, "_fp4_mla_bridge_enabled", False) is True
        for req in requests:
            if not req.is_context_only_request or req.is_finished_due_to_cancellation:
                continue
            request_id = req.parent_request_id if req.is_child else req.py_request_id
            if request_id in cancel_pending_ids:
                continue
            if self._transceiver.has_retired_send_session(req):
                # The peer registration went away with the session, so no
                # further slice can land.
                continue
            if req.is_context_finished or req.is_finished_due_to_length:
                # Forward is done: release the IndexMapper slot on every KV
                # manager that has one so new requests can reuse it. KV blocks
                # stay allocated for the transfer.
                for manager in (self._kv_cache_manager, self._draft_kv_cache_manager):
                    if hasattr(manager, "release_index_slot"):
                        manager.release_index_slot(req.py_request_id)
                # start_transfer commits the request's blocks to the reuse tree
                # and pins them; it must run before respond_and_send_async
                # sends the final slice and (for the Python transceiver) moves
                # the request toward completion.
                self._transfers.start_transfer(req)
                if self._prefix_hold is not None and getattr(req, "py_prefix_prefill_end", None) is None:
                    req.py_prefix_prefill_end = time.monotonic()
                    self._ask_prefix_release_verdict(req)
                self._transceiver.respond_and_send_async(req)
                # Bridge validation can reject before a transfer session exists.
                # Release the claim right away: there is no physical accessor
                # whose retirement the reap could poll.
                if (
                    bridge_enabled
                    and req.state == LlmRequestState.DISAGG_TRANS_ERROR
                    and not self._transceiver.has_inflight_transfer(req)
                ):
                    self.release_transfer(req)
                    continue
                if self._transceiver.kv_transfer_timeout_ms is not None:
                    req.py_kv_transfer_start_time = time.monotonic()
            elif (
                self._transceiver.pipeline_transfer_enabled
                and req.state != LlmRequestState.GENERATION_COMPLETE
            ):
                # Intermediate chunk of a pipelined transfer. GENERATION_COMPLETE
                # means an error path already failed and freed this request, so
                # its chunk bounds are unset.
                self._transceiver.respond_and_send_async(req)
        if self._prefix_hold is not None:
            self._release_landed_prefixes()

    @nvtx_range("reap_context_sends")
    def reap_context_sends(self, at_least: int = 0) -> None:
        """Poll send-side transfers and release settled requests."""
        if self._prefix_hold is not None:
            # also on the idle path (poll_progress_when_idle), where no batch runs send_completed_context
            self._release_landed_prefixes()
        ctx_status = self._transceiver.check_context_transfer_status(at_least)
        failed_req_ids = set(ctx_status.error_request_ids)
        completed_req_ids = set(ctx_status.completed_request_ids) | failed_req_ids

        requests_in_transfer = self._transfers.requests_in_transfer()
        for request_id in completed_req_ids:
            if request_id not in requests_in_transfer:
                if request_id in failed_req_ids:
                    self._pending_ctx_transfer_failures.add(request_id)
                else:
                    logger.warning(f"Request {request_id} not found in transfer manager")
                continue
            request = requests_in_transfer[request_id]
            if request_id in failed_req_ids:
                # Past the context phase: writing the error state here is safe.
                request.state = LlmRequestState.DISAGG_TRANS_ERROR
            self.release_transfer(request)

        # Releases above may have changed the set of requests in transfer.
        requests_in_transfer = self._transfers.requests_in_transfer()
        for request_id in list(requests_in_transfer.keys()):
            request = requests_in_transfer[request_id]
            if (
                not request.py_kv_transfer_timed_out
                or request_id in completed_req_ids
                or request_id in self._timed_out_ctx_cancelled_ids
            ):
                continue
            if not self.request_cancellation(request):
                continue
            if self.inflight_cancel_active():
                self._timed_out_ctx_cancelled_ids.add(request_id)
                logger.warning(
                    f"Cancelled timed-out context KV transfer for request "
                    f"{request.py_request_id}; waiting for C++ transfer status "
                    "to report final cleanup"
                )
            else:
                # Legacy timeout behavior: a queued transfer that can be
                # cancelled is released from the async manager immediately.
                request.py_kv_transfer_start_time = None
                request.state = LlmRequestState.DISAGG_CONTEXT_COMPLETE
                self.release_transfer(request)

        self._check_transfer_errors("context requests")
        self._maybe_log_failed_release_stats()

    @nvtx_range("reap_gen_receives")
    def reap_gen_receives(self, at_least: int = 0) -> None:
        """Poll receive-side transfers; rank-synchronized inside the transceiver."""
        if self._prefix_gate is not None and self._prefix_gate.entries:
            self._advance_prefix_landings()
        elif self._prefix_hold is not None:
            self._prefix_log()
        gen_status = self._transceiver.check_gen_transfer_status(at_least)
        if gen_status.cancelled_requests:
            user_canceled_ids = set(self._registry.canceled_request_ids())
            for req in gen_status.cancelled_requests:
                req_id = req.parent_request_id if req.is_child else req.py_request_id
                if req_id not in user_canceled_ids:
                    req.state = LlmRequestState.DISAGG_TRANS_ERROR
        if not self.inflight_cancel_active():
            self._check_transfer_errors("generation requests")

    def release_transfer(self, request: LlmRequest) -> None:
        """Release one transfer claim and terminate once the last owner releases.

        The transceiver and the KV connector can both hold a claim on the same
        request; ``AsyncTransferManager`` counts them. A request that is still
        active gets its response created here (the transfer completed before
        the response pass could run) and staged for the rank-synchronized
        flush; a failed transfer only releases its claim so the synchronized
        error path can respond once every owner is done.
        """
        transfer_failed = request.state == LlmRequestState.DISAGG_TRANS_ERROR
        if self._prefix_hold is not None:
            self._note_prefix_transfer_end(request)
        if getattr(self, "_kv_pool_gate", None) is not None:
            self._kv_pool_transfer_ended(
                request, not transfer_failed and not getattr(request, "py_kv_transfer_timed_out", False)
            )
        if self._registry.contains(request):
            if transfer_failed:
                self._transfers.end_transfer(request)
                return
            # Create the response while the state is still TRANS_IN_PROGRESS
            # (required by C++ createResult).
            response = request.create_response(False, self._dist.rank)
            if response:
                response.result.cached_tokens = request.cached_tokens
                attach_ctx_usage(request, response)
            released = self._transfers.end_transfer(request)
            if released:
                self._registry.remove(request)
            if response:
                self._effects.stage_transfer_response(
                    request.py_request_id, response, request if released else None
                )
            elif released:
                self._effects.terminate_request(request)
            return
        if self._transfers.end_transfer(request):
            # Skip if the PP=1 early path already terminated this request;
            # under PP>1 that path is off, so terminate here on completion.
            if self._force_terminate_ctx_for_partial_reuse:
                return
            if transfer_failed:
                self._note_failed_release_terminated(request)
            self._effects.terminate_request(request)

    def _note_failed_release_terminated(self, request: LlmRequest) -> None:
        """Count and log a failed send whose last claim released after it left the active list.

        Such a request has no other owner: the synchronized error pass only sees requests still on
        the active list, and the transfer manager just dropped its last claim. Returning without
        terminating it kept its KV pages allocated for good: every failed context send of a
        disaggregated server (seen at 5 ctx : 3 gen, where the UCX cuda_ipc import of a decode peer
        failed on the large transfers) pinned prompt_len / tokens_per_block pages until the pool
        refused everything and the V2 scheduler declared a deadlock (P1 attempt 1, 11-15). The
        error response is the generation side's to send; here the pages are released.
        """
        self._failed_release_terminated += 1
        try:  # the figures are for the log only: never let them stand between the pages and their release
            prompt_len = int(getattr(request, "prompt_len", 0) or 0)
            tokens_per_block = int(getattr(self._kv_cache_manager, "tokens_per_block", 0) or 0)
        except (TypeError, ValueError):
            prompt_len = tokens_per_block = 0
        pages = -(-prompt_len // tokens_per_block) if tokens_per_block > 0 else 0
        self._failed_release_pages += pages
        # A failure storm (the P1 incident: ~60 per worker in two minutes) must not flood the log: the first
        # _FAILED_RELEASE_WARN_FIRST events and then every _FAILED_RELEASE_WARN_EVERY-th are logged one by one;
        # the exact counters stay and the periodic stats line (_maybe_log_failed_release_stats) reports them.
        n = self._failed_release_terminated
        if n <= self._FAILED_RELEASE_WARN_FIRST or n % self._FAILED_RELEASE_WARN_EVERY == 0:
            logger.warning(
                f"[DisaggCoordinator] released the KV pages of failed transfer rid={request.py_request_id} "
                f"(prompt {prompt_len} tokens, ~{pages} full-attention pages; "
                f"{n} failed sends so far, ~{self._failed_release_pages} pages)"
            )

    _FAILED_RELEASE_WARN_FIRST = 10
    _FAILED_RELEASE_WARN_EVERY = 100
    _FAILED_RELEASE_STATS_S = 60.0

    def _maybe_log_failed_release_stats(self) -> None:
        """One INFO line per minute while failed context sends keep being released (nothing when none are)."""
        n = self._failed_release_terminated
        if n == self._failed_release_reported:
            return
        now = time.monotonic()
        if now < self._failed_release_next_stats:
            return
        logger.info(
            f"[DisaggCoordinator] failed context sends released over the last "
            f"{self._FAILED_RELEASE_STATS_S:.0f} s or more: {n - self._failed_release_reported}; "
            f"total {n}, ~{self._failed_release_pages} full-attention pages given back"
        )
        self._failed_release_reported = n
        self._failed_release_next_stats = now + self._FAILED_RELEASE_STATS_S

    # -- timeouts and cancellation -------------------------------------------

    def inflight_cancel_active(self) -> bool:
        """Whether timed-out transfers are cancelled in flight."""
        if not is_disagg_inflight_cancel_enabled():
            return False
        supports = getattr(self._transceiver, "supports_inflight_request_cancellation", None)
        if callable(supports) and supports() is True:
            return True
        if not self._inflight_cancel_unsupported_logged:
            logger.warning(
                "TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL=1 was requested, but "
                f"{type(self._transceiver).__name__} does not advertise in-flight "
                "request cancellation support. Cancellation and transfer-buffer "
                "quarantine are currently scoped to the C++ NIXL transceiver "
                "with the UCX plugin; using the existing timeout and "
                "cancellation behavior for this transceiver."
            )
            self._inflight_cancel_unsupported_logged = True
        return False

    def request_cancellation(self, request: LlmRequest) -> bool:
        """Best-effort cancellation that leaves ownership intact on errors. A request the prefix-landing gate still
        holds (its landing may still write its pages) is cancelled there first and reported not yet safe to free."""
        gate = self._prefix_gate
        if gate is not None and gate.holds(request.py_request_id):
            gate.cancel(request.py_request_id, "dropped")
            return False
        try:
            return self._transceiver.cancel_request(request)
        except Exception as error:
            logger.error(
                f"KV transfer cancellation failed for request "
                f"{request.py_request_id}; will retry: {error}"
            )
            return False

    def fail_timed_out(self, requests: List[LlmRequest]) -> None:
        """Fail generation requests whose transfer timed out.

        Under multi-rank ADP the error response enters a collective, so it is
        deferred to ``handle_timeouts_synced``.
        """
        if self._enable_attention_dp and self._dist.world_size != 1:
            self._pending_timed_out_requests.extend(requests)
            return
        for req in requests:
            self._effects.fail_requests(
                f"Request {req.py_request_id} timed out", [req], charge_budget=False
            )

    def handle_timeouts_synced(self) -> None:
        """ADP-safe drain of the KV-transfer-timeout consensus collective.

        Reached the same number of times on every rank per iteration; non-ADP
        runs failed timeouts inline and the buffer is empty here.
        """
        if not (self._enable_attention_dp and self._dist.world_size != 1):
            return
        timed_out = self._pending_timed_out_requests
        self._pending_timed_out_requests = []
        any_timed_out = bool(self._dist.tp_allgather_int64([bool(timed_out)]).any())
        if any_timed_out:
            self._effects.fail_requests(
                "Request timed out (KV transfer)", timed_out, charge_budget=False
            )

    def take_pending_context_failures(self) -> Set[int]:
        """Drain context sends that failed after leaving the transfer manager."""
        pending = self._pending_ctx_transfer_failures
        self._pending_ctx_transfer_failures = set()
        return pending

    def forget_request(self, request_id: int) -> None:
        """Drop per-request cancellation bookkeeping once the request is freed."""
        self._timed_out_ctx_cancelled_ids.discard(request_id)
        self._timed_out_gen_cancelled_ids.discard(request_id)
        gate = getattr(self, "_kv_pool_gate", None)
        if gate is not None:
            gate.forget(request_id)
        prefix_gate = getattr(self, "_prefix_gate", None)
        if prefix_gate is not None and prefix_gate.holds(request_id):
            # Freed by a path that did not ask request_cancellation (a fatal error): counted; its landing is
            # cancelled and it is dropped, unpublished, once the lander quiesced.
            prefix_gate.forget(request_id)
            logger.warning(f"[DisaggCoordinator] request {request_id} freed while its prefix landing may still write "
                           f"its pages")
        unpublished = self._unpublished_gen_receives.pop(request_id, None)
        if unpublished is not None and not self._gen_only_fence_poll:
            # Freed while its receive waited on the admission fence: never published, so the
            # context peer is told here (g13).
            self._abandon_unpublished_receive(unpublished[0])

    @nvtx_range("cancel_timed_out_gen_transfers")
    def _cancel_timed_out_gen_transfers(self) -> None:
        """Request cancellation for timed-out generation transfers.

        Rank-synchronized: under attention-DP each TP rank owns a different
        request subset, but the later error responses pass through a TP
        collective, so the decision is based on the TP-wide id union rather
        than a rank-local timeout observation.
        """
        timeout_ms = self._transceiver.kv_transfer_timeout_ms
        if timeout_ms is None:
            return

        requests_in_transfer = {
            req.py_request_id: req
            for req in self._registry.active_requests()
            if req.is_disagg_generation_transmission_in_progress
        }
        current_time = time.monotonic()
        for request in requests_in_transfer.values():
            if request.py_kv_transfer_start_time is None:
                continue
            elapsed_ms = (current_time - request.py_kv_transfer_start_time) * 1000
            if elapsed_ms > timeout_ms and not request.py_kv_transfer_timed_out:
                logger.warning(
                    f"Requesting cancellation for generation request "
                    f"{request.py_request_id} due to KV cache transfer timeout"
                )
                request.py_kv_transfer_timed_out = True

        user_canceled_ids = set(self._registry.canceled_request_ids())
        local_timed_out_ids = sorted(
            request_id
            for request_id, request in requests_in_transfer.items()
            if request.py_kv_transfer_timed_out
            and request_id not in user_canceled_ids
            and request_id not in self._timed_out_gen_cancelled_ids
        )

        if self._dist.tp_size > 1:
            any_timed_out = self._dist.tp_allreduce(int(bool(local_timed_out_ids)), op=ReduceOp.MAX)
        else:
            any_timed_out = int(bool(local_timed_out_ids))
        if not any_timed_out:
            return

        if self._dist.tp_size > 1:
            gathered = self._dist.tp_allgather(local_timed_out_ids)
            timed_out_ids = sorted(set().union(*gathered))
        else:
            timed_out_ids = local_timed_out_ids

        for request_id in timed_out_ids:
            request = requests_in_transfer.get(request_id)
            if request is None:
                continue
            # A peer rank may have crossed the timeout first. Mirror the
            # TP-wide decision locally so a failed cancel attempt keeps
            # retrying even if this rank's wall clock had not yet expired.
            request.py_kv_transfer_timed_out = True
            if request_id in self._timed_out_gen_cancelled_ids:
                continue
            if self.request_cancellation(request):
                self._timed_out_gen_cancelled_ids.add(request_id)
                logger.warning(
                    f"Cancelled timed-out generation KV transfer for request "
                    f"{request.py_request_id}; waiting for C++ transfer status "
                    "to report final cleanup"
                )

    @nvtx_range("check_gen_transfer_errors_consensus")
    def _check_gen_transfer_errors_consensus(self) -> None:
        """Flush generation transfer errors through a TP-uniform path."""
        error_requests = [
            req for req in self._requests_in_error_state() if req.is_generation_only_request
        ]
        local_needs_flush = bool(error_requests)
        if self._dist.tp_size > 1:
            any_needs_flush = self._dist.tp_allreduce(int(local_needs_flush), op=ReduceOp.MAX)
        else:
            any_needs_flush = int(local_needs_flush)
        if not any_needs_flush:
            return
        self._fail_transfer_errors("Error in kv cache transfer for generation requests", error_requests)

    # -- transfer errors -----------------------------------------------------

    def _check_transfer_errors(self, kind: str) -> None:
        """Fail requests whose transfer errored, rank-locally.

        Under multi-rank ADP this is a no-op: errors are handled by
        ``handle_errors_synced`` at the loop top.
        """
        if self._enable_attention_dp and self._dist.world_size != 1:
            return
        error_requests = self._requests_in_error_state()
        if error_requests:
            self._fail_transfer_errors(f"Error in kv cache transfer for {kind}", error_requests)

    def _fail_transfer_errors(self, error_msg: str, requests: List[LlmRequest]) -> None:
        """Fail requests whose transfer errored. A generation request whose context released its prefix at prefill
        end (E4') fails with PREFIX_STREAM_RETRY_MARKER instead: the router runs it again through a context with the
        whole prompt (rung 3). The split reads only the request's params, so every rank of a TP instance agrees."""
        retry, other = [], []
        if self._prefix_hold is not None:
            tpb = int(self._kv_cache_manager.tokens_per_block)
            for req in requests:
                gen_only = getattr(req, "is_generation_only_request", False) is True
                (retry if gen_only and prefix_stream.released_blocks(req, tpb) else other).append(req)
        else:
            other = requests
        if retry:
            self._effects.fail_requests(
                f"{PREFIX_STREAM_RETRY_MARKER} the prefix released at the context's prefill end was not landed on "
                "this generation server; retry the request through a context server",
                retry,
                charge_budget=False,
            )
        if other:
            self._effects.fail_requests(error_msg, other, charge_budget=False)

    def _requests_in_error_state(self) -> List[LlmRequest]:
        return [
            req
            for req in self._registry.active_requests()
            if req.state == LlmRequestState.DISAGG_TRANS_ERROR
            and not self._is_error_cleanup_blocked(req)
        ]

    def _is_error_cleanup_blocked(self, request: LlmRequest) -> bool:
        """Whether a failed request must wait: the cancel path owns it, or a
        transfer owner still holds its context blocks."""
        if self._vote_id(request) in self._registry.canceled_request_ids():
            return True
        return (
            getattr(request, "is_context_only_request", False) is True
            and request.py_request_id in self._transfers.requests_in_transfer()
        )

    @staticmethod
    def _vote_id(request: LlmRequest) -> int:
        return request.parent_request_id if request.is_child else request.py_request_id

    # -- loop tail -----------------------------------------------------------

    def pace_idle(self) -> None:
        """Sleep briefly when only a KV transfer completing can make progress.

        Call this at the end of an iteration that queued nothing, after the
        pass has drained its ready work, so the pending-transfer check sees the
        state that work left behind. The check is rank-local; the sleep only
        paces and never gates a collective.
        """
        # Context sends are tracked by the transfer manager; generation
        # receives live in the request state, so both directions are covered.
        waiting_on_transfer = self._transfers.has_any_inflight_requests() or any(
            req.is_disagg_generation_init_state or req.is_disagg_generation_transmission_in_progress
            for req in self._registry.active_requests()
        )
        if waiting_on_transfer:
            time.sleep(0.001)


class NoopDisaggCoordinator(DisaggTransferCoordinator):
    """Coordinator used when the executor has no KV cache transceiver.

    A null object: no state, no dependencies, no side effects. The loops call
    every entry point unconditionally, so each one is a no-op here. Transceiver
    enablement is rank-uniform within a collective group, so every rank skips
    the same collectives symmetrically.
    """

    def __init__(self) -> None:
        super().__init__(
            transceiver=None,
            transfer_manager=None,
            kv_cache_manager=None,
            dist=None,
            effects=None,
            registry=None,
            enable_attention_dp=False,
            force_terminate_ctx_for_partial_reuse=False,
        )

    def handle_errors_synced(self) -> None:
        return None

    def admit(self, fitting_gen_init: List[LlmRequest]) -> Tuple[List[LlmRequest], bool]:
        return fitting_gen_init, False

    def revert_deferred_gen_init(
        self, candidates: List[LlmRequest], admitted: List[LlmRequest]
    ) -> None:
        return None

    def receive_gen_init(self, admitted: List[LlmRequest]) -> None:
        return None

    def publish_ready_gen_receives(self) -> None:
        return None

    def completed_gen_receives(self, scheduled_batch: "ScheduledRequests") -> List[LlmRequest]:
        return []

    def try_finish_gen_receive(self, request: LlmRequest) -> bool:
        return False

    def prepare_context_schedulable(self, new_requests: List[LlmRequest]) -> None:
        return None

    def poll_gen_transfers(self) -> None:
        return None

    def poll_progress_when_idle(self) -> None:
        return None

    def check_transfer_timeouts(self, only_with_context_sends: bool = False) -> None:
        return None

    def send_completed_context(self, requests: List[LlmRequest]) -> None:
        return None

    def reap_context_sends(self, at_least: int = 0) -> None:
        return None

    def reap_gen_receives(self, at_least: int = 0) -> None:
        return None

    def release_transfer(self, request: LlmRequest) -> None:
        raise RuntimeError(
            "release_transfer has no transceiver to serve; connector-only "
            "releases are handled by the executor"
        )

    def inflight_cancel_active(self) -> bool:
        return False

    def request_cancellation(self, request: LlmRequest) -> bool:
        return True

    def fail_timed_out(self, requests: List[LlmRequest]) -> None:
        # Without a transceiver no request can time out on a KV transfer.
        return None

    def handle_timeouts_synced(self) -> None:
        return None

    def take_pending_context_failures(self) -> Set[int]:
        return set()

    def forget_request(self, request_id: int) -> None:
        return None

    def pace_idle(self) -> None:
        return None
