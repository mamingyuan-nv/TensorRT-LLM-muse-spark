# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming, phase A prototype (``TRTLLM_PREFIX_STREAM=1``; off by default, and off changes nothing).

The generation server lands a request's cached prefix into its own pages itself (an external lander, e.g. from a
copy staged on the generation node's host), so the context->generation hand-off carries only the blocks past it.

* E2, hand-off from an offset. ``DisaggregatedParams.prefix_stream_blocks`` asks for k whole blocks of prefix to be
  landed on the generation side. Once they landed, the generation side publishes its receive with the
  full-attention groups' ordinals ``[0, k)`` set to -1, so the existing positional intersection on the sender moves
  only blocks >= k. Sliding-window groups are never masked: the window travels as today.
* E3, admission waits for the landing. A generation request with k > 0 is held, unpublished and unschedulable, until
  the injected lander reports its landing ``DONE``; ``FAILED`` or the deadline publishes it with k = 0, which is
  today's full hand-off. Nothing waits forever, and no collective is added (the gate is rank-local; the transfer
  consensus that gates TRANS_COMPLETE is unchanged).
* E4, release at receive. When every receiver of a context request has published its table, the context computes
  the leading run of -1 its receivers' full-attention tables share, k_ctx, and its executor thread releases those
  blocks (``KvCache.release_block_pages``) of the full-attention groups. The receivers' tables are the landing
  confirmation: a receiver publishes k > 0 only after its landing completed.
* E4' (release at prefill end) is not implemented. Its seams are here: ``ReleaseVerdict`` (the context asks an
  external judge at prefill end, on its executor thread, timed), ``DisaggregatedParams.prefix_stream_blocks`` on the
  context's response, and the landing ladder's rungs in ``LandingState`` (1: the staged copy over C2C, 2: the main
  copy over the NIC; then 3: the router's retry through a context with k = 0, 4: an error). A retry carries
  ``DisaggregatedParams.retry_of``: it asks for no landing, and the lander hears of it through ``on_retry``.

The lander is injected: ``set_lander(obj)`` or ``TRTLLM_PREFIX_STREAM_LANDER=module:attr`` (a callable returning the
lander, or the lander itself).
"""

from __future__ import annotations

import collections
import enum
import importlib
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

ENV = "TRTLLM_PREFIX_STREAM"
LANDER_ENV = "TRTLLM_PREFIX_STREAM_LANDER"
DEADLINE_ENV = "TRTLLM_PREFIX_STREAM_DEADLINE_MS"
#: E4' (release at prefill end) on the context: release [0, k) right away when the ReleaseVerdict says yes
PREFILL_END_ENV = "TRTLLM_PREFIX_STREAM_PREFILL_END_RELEASE"
#: the ReleaseVerdict to install (``module:attr``: a verdict object, or a callable returning one)
VERDICT_ENV = "TRTLLM_PREFIX_STREAM_VERDICT"
DEFAULT_DEADLINE_MS = 200.0
#: Seconds a release trigger waits for its context request (it may arrive before the prefill ended).
TRIGGER_TTL_S = 120.0
#: Seconds between hold-time summary log lines (TRTLLM_PREFIX_STREAM_STATS_S).
STATS_EVERY_S = float(os.environ.get("TRTLLM_PREFIX_STREAM_STATS_S", "30"))
#: a ReleaseVerdict query runs on the context's executor thread at prefill end and must answer from rank-local
#: state; one slower than this is logged (once)
VERDICT_BUDGET_US = 100.0

_ENABLED: Optional[bool] = None


def enabled() -> bool:
    """Whether prefix streaming is on (read once per process)."""
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get(ENV, "0").strip() == "1"
    return _ENABLED


def prefill_end_release_enabled() -> bool:
    """E4' on (prefix streaming on and TRTLLM_PREFIX_STREAM_PREFILL_END_RELEASE=1)."""
    return enabled() and os.environ.get(PREFILL_END_ENV, "0").strip() == "1"


def _reset_for_tests(value: Optional[bool] = None) -> None:
    global _ENABLED, _LANDER, _VERDICT_LOADED
    _ENABLED = value
    _LANDER = None
    _VERDICT_LOADED = False


def deadline_s() -> float:
    try:
        return float(os.environ.get(DEADLINE_ENV, DEFAULT_DEADLINE_MS)) / 1e3
    except ValueError:
        return DEFAULT_DEADLINE_MS / 1e3


class LandingState(enum.Enum):
    """What a lander reports for one request, by the failure ladder's rung that served it: the staged copy over C2C
    (rung 1), the main copy over the NIC (rung 2), or neither (FAILED). After FAILED, release at receive publishes
    k = 0 (the context still holds the prefix); after an E4' release the router retries the request through a
    context with k = 0 (rung 3), and a retry that fails is an error (rung 4)."""

    PENDING = "pending"
    DONE_STAGED = "done_staged"  # rung 1: the staged copy on this node's host, over C2C
    DONE_REMOTE = "done_remote"  # rung 2: the main copy, over the NIC
    FAILED = "failed"  # no landing: k = 0 here (release at receive), or the router's retry (rungs 3 / 4, E4')
    CANCELLED = "cancelled"  # after cancel(): every transfer the lander posted for the request has ended

    @property
    def done(self) -> bool:
        return self in (LandingState.DONE_STAGED, LandingState.DONE_REMOTE)


class Lander:
    """Interface of an external lander (duck-typed; this class only documents it).

    ``start`` is called on the executor thread once the request's pages exist; ``pages`` maps each full-attention
    layer group id to the page (slot) index of every block ordinal 0..k-1. ``ready_event`` (a CUDA event or None) is
    the admission fence: the pages may be written only after it. ``poll`` must not block. ``cancel`` is called when a
    request leaves the gate unlanded (deadline, cancellation); a lander must stop writing the pages before it returns
    or before the next ``poll`` of any request, whichever the implementation can guarantee: after ``cancel`` the pages
    go to the transfer (k = 0). A page id of -1 is a block this rank already holds (its own prefix-cache hit): it is
    not written. ``after_receive`` (optional) is called when a request's receive completed, with the same page map for
    blocks 0..n-1 (test hook). ``on_retry(request_id, req)`` (optional, must not block) is called at admission for a
    request that retries an earlier attempt (``DisaggregatedParams.retry_of`` = that attempt's disaggregated request
    id): it asks for no landing (the whole prompt travels), and an external pool attaches it to the first attempt's
    landing grant instead of opening another."""

    #: True: ``cancel`` never blocks, and ``poll`` returns CANCELLED once every transfer posted for the request has
    #: ended (a cancel before anything was posted: CANCELLED at the next poll). The gate then keeps the request's pages
    #: until CANCELLED. False (default): the lander is quiesced when ``cancel`` returns.
    reports_cancelled = False

    def start(self, request_id: int, req: Any, k: int, pages: Dict[int, List[int]],
              ready_event: Any) -> Optional[float]:
        """Begin landing; return the expected seconds to completion (the gate's deadline is then max(floor, 1.5 x
        ETA)), or None (the floor, TRTLLM_PREFIX_STREAM_DEADLINE_MS, default 200 ms)."""
        raise NotImplementedError

    def poll(self, request_id: int) -> LandingState:
        raise NotImplementedError

    def cancel(self, request_id: int) -> None:
        raise NotImplementedError


_LANDER: Any = None


def set_lander(lander: Any) -> None:
    global _LANDER
    _LANDER = lander


def get_lander() -> Any:
    """The injected lander, or one built from ``TRTLLM_PREFIX_STREAM_LANDER`` (``module:attr``), or None."""
    global _LANDER
    if _LANDER is None:
        spec = os.environ.get(LANDER_ENV, "").strip()
        if spec:
            mod, _, attr = spec.partition(":")
            obj = getattr(importlib.import_module(mod), attr or "make_lander")
            _LANDER = obj() if callable(obj) and not hasattr(obj, "poll") else obj
    return _LANDER


class ReleaseVerdict:
    """E4' seam (not used by release-at-receive): asked at the context's prefill end whether blocks [0, k) of a
    request may be released right away (two leased copies exist elsewhere). The default says no."""

    def release_ok(self, req: Any, k: int) -> bool:  # noqa: ARG002
        return False


_VERDICT: ReleaseVerdict = ReleaseVerdict()
_VERDICT_LOADED = False


def set_release_verdict(verdict: ReleaseVerdict) -> None:
    global _VERDICT, _VERDICT_LOADED
    _VERDICT = verdict
    _VERDICT_LOADED = True


def get_release_verdict() -> ReleaseVerdict:
    """The installed verdict: set_release_verdict's, else one built once from TRTLLM_PREFIX_STREAM_VERDICT, else the
    default (no)."""
    global _VERDICT, _VERDICT_LOADED
    if not _VERDICT_LOADED:
        _VERDICT_LOADED = True
        spec = os.environ.get(VERDICT_ENV, "").strip()
        if spec:
            mod, _, attr = spec.partition(":")
            obj = getattr(importlib.import_module(mod), attr or "make_verdict")
            _VERDICT = obj if hasattr(obj, "release_ok") and not isinstance(obj, type) else obj()
    return _VERDICT


# ----------------------------------------------------------------------------------------------- block arithmetic
def requested_blocks(req: Any, tokens_per_block: int) -> int:
    """k the request asks for, clamped so that the block holding the last prompt token always travels: k <=
    (prompt_len - 1) // tokens_per_block (with P mod tokens_per_block != 0 the boundary block holds prefix and new
    tokens; the context sends it whole)."""
    params = getattr(req, "py_disaggregated_params", None)
    k = getattr(params, "prefix_stream_blocks", None) if params is not None else None
    if not k or getattr(params, "retry_of", None) is not None:  # a retry takes the whole prompt in the hand-off
        return 0
    prompt_len = int(getattr(req, "prompt_len", 0) or 0)
    if prompt_len <= 0 or tokens_per_block <= 0:
        return 0
    return max(0, min(int(k), (prompt_len - 1) // int(tokens_per_block)))


def released_blocks(req: Any, tokens_per_block: int) -> int:
    """k the context released at prefill end (E4'), from the request's params (``prefix_stream_released``); 0 when it
    did not. Such a request must never ask the context for blocks [0, k)."""
    params = getattr(req, "py_disaggregated_params", None)
    if params is None or not getattr(params, "prefix_stream_released", None):
        return 0
    k = getattr(params, "prefix_stream_blocks", None) or 0
    prompt_len = int(getattr(req, "prompt_len", 0) or 0)
    if prompt_len <= 0 or tokens_per_block <= 0:
        return 0
    return max(0, min(int(k), (prompt_len - 1) // int(tokens_per_block)))


def is_full_attention_group(layer_group: Any) -> bool:
    """A paged attention layer group without a sliding window (transceiver page-table layer group)."""
    from tensorrt_llm._torch.disaggregation.resource.page import CacheKind

    return getattr(layer_group, "kind", None) == CacheKind.PAGED and getattr(
        layer_group, "sliding_window_size", None
    ) is None


def full_attention_layer_groups(layer_groups: Sequence[Any]) -> List[int]:
    return [i for i, lg in enumerate(layer_groups) if is_full_attention_group(lg)]


def mask_full_attention(cached_tokens_per_lg: List[int], layer_groups: Sequence[Any], landed_tokens: int) -> List[int]:
    """The receiver's per-layer-group cached-token counts with the full-attention groups raised to ``landed_tokens``
    (E2): those ordinals become -1 in its published table."""
    out = list(cached_tokens_per_lg)
    for i, lg in enumerate(layer_groups):
        if i < len(out) and is_full_attention_group(lg):
            out[i] = max(int(out[i]), int(landed_tokens))
    return out


def leading_holes(block_ids: Any) -> int:
    """Length of the leading run of -1 (negative) entries of a positional block table."""
    a = np.asarray(block_ids, dtype=np.int64)
    if a.size == 0:
        return 0
    nz = np.flatnonzero(a >= 0)
    return int(a.size if nz.size == 0 else nz[0])


def receivers_released_prefix(
    infos: Sequence[Any],
    self_layer_groups: Sequence[Any],
    pool_mapping_of: Callable[[Any], Dict[Tuple[int, int], Tuple[int, int]]],
) -> int:
    """k_ctx: the prefix every receiver's full-attention tables leave out (E4 trigger). ``infos`` are the receivers'
    RecvReqInfo; ``pool_mapping_of(info)`` maps (self lg, pool) -> (peer lg, pool) as the sender's pairing does. Only
    the sender's full-attention groups count; 0 when any receiver wants block 0."""
    full = set(full_attention_layer_groups(self_layer_groups))
    if not full or not infos:
        return 0
    k: Optional[int] = None
    for info in infos:
        tables = info.block_ids_per_layer_groups
        for (self_lg, _pi), (peer_lg, _ppi) in pool_mapping_of(info).items():
            if self_lg not in full or peer_lg >= len(tables):
                continue
            h = leading_holes(tables[peer_lg])
            k = h if k is None else min(k, h)
            if k == 0:
                return 0
    return int(k or 0)


# ------------------------------------------------------------------------------------------- generation-side gate
@dataclass
class _Entry:
    req: Any
    k: int
    deadline: float
    fence: Any
    started: float
    # a cancel was issued (deadline, FAILED, or the request left): the pages stay held until the lander quiesced
    cancelling: str = ""  # "", "timeout", "failed", "dropped"
    cancel_at: float = 0.0
    quiesced: bool = False
    eta: Optional[float] = None  # the lander's expected seconds (None: it gave none)


@dataclass
class GateStats:
    admitted: int = 0
    landed: Dict[str, int] = field(default_factory=lambda: collections.Counter())
    fell_back_failed: int = 0
    fell_back_timeout: int = 0
    dropped: int = 0
    wait_ms: List[float] = field(default_factory=list)
    published_bytes: int = 0  # hand-off bytes the landed requests' receives asked for
    full_bytes: int = 0  # what their whole prompt would have been
    unlanded_after_release: int = 0  # E4' requests not landed here: failed for the router's retry (rung 3)
    wait_ms_by: Dict[str, List[float]] = field(default_factory=dict)  # admission -> outcome, per outcome
    quiesce_ms: List[float] = field(default_factory=list)  # cancel -> CANCELLED (quiescing landers)
    deadline_ms: List[float] = field(default_factory=list)  # each admitted request's deadline (from the lander's ETA)
    freed_while_held: int = 0  # requests freed while their landing could still write their pages (must stay 0)
    landed_over_eta: List[float] = field(default_factory=list)  # landed requests: wait / the lander's ETA


class GenLandingGate:
    """E3 on the generation side (executor thread, rank-local, never blocks): requests with k > 0 wait here,
    unpublished, until their landing is done (publish with k) or failed / past the deadline (publish with k = 0).

    Deadline: ``max(deadline, 1.5 x ETA)`` when the lander's ``start`` returns an ETA in seconds, else ``deadline``.

    Cancel completion. A lander that sets ``reports_cancelled = True`` has a non-blocking ``cancel``, and ``poll``
    returns ``CANCELLED`` once every transfer it posted for the request has ended. With such a lander, a request whose
    landing is cancelled (deadline), FAILED (the gate cancels it too), or that left (cancelled, failed elsewhere) stays
    in the gate until ``CANCELLED``: it is published (k = 0) or handed back as dropped only then, and ``holds`` keeps
    its pages from being freed (``DisaggTransferCoordinator.request_cancellation``). A lander without the flag is
    treated as quiesced when ``cancel`` returns, as before.
    """

    ETA_FACTOR = 1.5

    def __init__(self, lander: Any, deadline: float, clock: Callable[[], float] = time.monotonic):
        self.lander = lander
        self.deadline = deadline
        self.clock = clock
        self.quiesce = bool(getattr(lander, "reports_cancelled", False))
        self.entries: Dict[int, _Entry] = {}
        self.stats = GateStats()

    def __contains__(self, request_id: int) -> bool:
        return request_id in self.entries

    def holds(self, request_id: int) -> bool:
        """The gate still owns this request's pages: its landing may still write them (unpublished, or a cancel that
        has not quiesced). They must not be freed or reused."""
        return request_id in self.entries

    def admit(self, req: Any, k: int, pages: Dict[int, List[int]], fence: Any) -> None:
        rid = req.py_request_id
        now = self.clock()
        eta = self.lander.start(rid, req, k, pages, fence)
        budget = self.deadline
        if eta is not None:
            budget = max(self.deadline, self.ETA_FACTOR * float(eta))
        self.entries[rid] = _Entry(req, k, now + budget, fence, now, eta=None if eta is None else float(eta))
        self.stats.admitted += 1
        self.stats.deadline_ms.append(budget * 1e3)

    def cancel(self, request_id: int, why: str = "dropped") -> None:
        """Cancel a held request's landing (once per request); it leaves the gate once the lander quiesced. A request
        that left (``why`` "dropped") is handed back as dropped even when its landing was cancelled before (deadline,
        FAILED): it is then not published."""
        e = self.entries.get(request_id)
        if e is None:
            return
        if e.cancelling:
            if why == "dropped":
                e.cancelling = why
            return
        self.lander.cancel(request_id)
        e.cancelling = why
        e.cancel_at = self.clock()
        if not self.quiesce:
            e.quiesced = True

    def forget(self, request_id: int) -> None:
        """The request's pages were freed by a path that did not wait for the gate (it must not happen: counted, as
        ``freed_while_held``). Its landing is cancelled; the entry is dropped once the lander quiesced."""
        if request_id in self.entries:
            self.stats.freed_while_held += 1
            self.cancel(request_id, "dropped")

    def cancels_pending(self) -> int:
        """Cancelled landings the lander has not reported ended yet (their pages stay held)."""
        return sum(1 for e in self.entries.values() if e.cancelling and not e.quiesced)

    def advance(self, live: Callable[[Any], bool]) -> Tuple[List[Tuple[Any, int, Any]], List[Any]]:
        """(ready, dropped): ready = (req, k to publish with, fence); dropped = requests that left (``live`` false),
        handed back only once nothing can write their pages any more."""
        ready, dropped = [], []
        now = self.clock()
        for rid, e in list(self.entries.items()):
            if not e.cancelling:
                if not live(e.req):
                    self.cancel(rid, "dropped")
                else:
                    st = self.lander.poll(rid)
                    if st.done:
                        self._finish(rid, e, e.k, st.value, now, ready)
                        continue
                    if st == LandingState.FAILED:
                        self.stats.fell_back_failed += 1
                        self.cancel(rid, "failed")
                    elif now >= e.deadline:
                        self.stats.fell_back_timeout += 1
                        self.cancel(rid, "timeout")
                    else:
                        continue
            # a cancel is out: wait for the lander's CANCELLED (or nothing, for a lander that quiesces in cancel)
            if self.quiesce and not e.quiesced:
                if self.lander.poll(rid) != LandingState.CANCELLED:
                    continue
                # (a cancel issued in this same pass is stamped after ``now``)
                self.stats.quiesce_ms.append(max(0.0, now - e.cancel_at) * 1e3)
            e.quiesced = True
            if e.cancelling == "dropped":
                del self.entries[rid]
                dropped.append(e.req)
                self.stats.dropped += 1
            else:
                self._finish(rid, e, 0, e.cancelling, now, ready)
        return ready, dropped

    def _finish(self, rid: int, e: _Entry, k: int, outcome: str, now: float, ready: list) -> None:
        if k:
            self.stats.landed[outcome] += 1
        del self.entries[rid]
        waited = (now - e.started) * 1e3
        if k and e.eta:
            self.stats.landed_over_eta.append(waited / (e.eta * 1e3))
        self.stats.wait_ms.append(waited)
        self.stats.wait_ms_by.setdefault(outcome, []).append(waited)
        ready.append((e.req, k, e.fence))


# --------------------------------------------------------------------------------------------- context-side queue
class ReleaseTriggers:
    """Thread-safe hand-off of E4 triggers (unique rid, k_ctx) from the transfer worker to the executor thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._q: Deque[Tuple[int, int]] = collections.deque()

    def push(self, unique_rid: int, k: int) -> None:
        with self._lock:
            self._q.append((int(unique_rid), int(k)))

    def drain(self) -> List[Tuple[int, int]]:
        with self._lock:
            out = list(self._q)
            self._q.clear()
        return out


class HoldStats:
    """How long a context request holds its prefix pages after its prefill ended: to the E4 release (released) or
    to the transfer's release (held to the end, as today). Logged as percentiles every STATS_EVERY_S."""

    def __init__(self) -> None:
        self.released_ms: List[float] = []
        self.to_end_ms: List[float] = []
        self.saved_ms: List[float] = []  # released at receive: release -> the transfer's end, held no longer
        self.released_to_end_ms: List[float] = []  # the same requests' prefill end -> transfer end (their hold today)
        self.released_blocks = 0
        self.available_gain = 0  # free + evictable pages the releases added to the GPU pools
        self.triggers = 0  # E4 triggers the transfer worker reported
        self.verdict_us: List[float] = []  # each prefill-end ReleaseVerdict query, on the executor thread
        self.prefill_end_releases = 0  # E4': releases at prefill end (ctx)
        self.release_conflicts = 0  # E4': receivers that asked for released blocks; their transfer was cancelled
        self.unlanded_no_lander = 0  # E4': released requests a generation rank without a lander could not land
        self.unlanded_reached_generation = 0  # E4': must stay 0 (an unlanded request is failed, never decoded)
        self._last_log = time.monotonic()

    @staticmethod
    def _pct(v: List[float]) -> str:
        if not v:
            return "n=0"
        a = np.asarray(v)
        return (f"n={a.size} p50={np.percentile(a, 50):.1f} p90={np.percentile(a, 90):.1f} "
                f"p99={np.percentile(a, 99):.1f} max={a.max():.1f} mean={a.mean():.1f}")

    def summary(self) -> str:
        return (f"prefix_stream ctx hold (prefill end -> prefix pages released) ms: E4 {self._pct(self.released_ms)}; "
                f"held to transfer end {self._pct(self.to_end_ms)}; E4-released requests' prefill end -> transfer "
                f"end (their hold without E4) {self._pct(self.released_to_end_ms)}; E4 release -> transfer end (hold "
                f"saved) {self._pct(self.saved_ms)}; released pages {self.released_blocks}, "
                f"available pages gained {self.available_gain}; triggers {self.triggers}; release verdict queries us "
                f"{self._pct(self.verdict_us)}; released at prefill end {self.prefill_end_releases}, conflicts "
                f"{self.release_conflicts}, unlanded without a lander {self.unlanded_no_lander}, unlanded reaching "
                f"generation {self.unlanded_reached_generation}")

    def maybe_log(self, log: Callable[[str], None], force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_log >= STATS_EVERY_S:
            self._last_log = now
            log(self.summary())
