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

"""
Attention Data Parallelism (ADP) abstractions.

Provides RankState and ADPRouter interface for distributing
new requests across ADP ranks.

Protocol:
    1. Each rank builds its local RankState
    2. All ranks exchange RankState via allgather
    3. ADPRouter.route_requests() distributes new requests

Includes:
    - DefaultADPRouter: load-balanced min-heap routing (on a context server optionally by remaining context work,
      with a per-round new-request cap: _ctx_route_knobs)
    - KVCacheAwareADPRouter: cache-aware routing that factors in
      prefix match length from the KV cache radix tree
"""

from __future__ import annotations

import heapq
import math
import os
import random
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, namedtuple
from dataclasses import MISSING, astuple, dataclass, field, fields, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from tensorrt_llm.logger import logger

from ..llm_request import LlmRequestState

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    from ..executor_request_queue import RequestQueueItem

HeapVal = namedtuple("HeapVal", ["num_tokens", "num_requests", "rank", "request_list"])

# Fair queueing for context admission (TLLM_ADP_CTX_LATE_BIND=<U>, default 0 = off; read identically on every rank,
# set it on the context server only). New requests stay in the waiting queue every rank shares (FCFS) and are bound to
# a rank only while that rank holds fewer than U unstarted context requests (CONTEXT_INIT first chunks: queued, held
# by an admission policy, or parked on a prefix load). A rank that cannot start what it has takes nothing more, so
# work queued behind a long prefill on one rank goes to a rank that will start it (V/e2e_agentx/fq/DESIGN.md).
# Placement only: which rank computes a request and when it is bound; no request's tokens or numerics change.
CTX_LATE_BIND_ENV = "TLLM_ADP_CTX_LATE_BIND"


def ctx_late_bind_slots() -> int:
    """Unstarted context requests a rank may hold under late binding; 0 = late binding off."""
    raw = os.environ.get(CTX_LATE_BIND_ENV, "0") or "0"
    try:
        return max(int(raw), 0)
    except ValueError as exc:
        raise ValueError(f"{CTX_LATE_BIND_ENV} must be a non-negative integer, got {raw!r}") from exc


# Parked requests off the late-bind room (TLLM_ADP_CTX_LATE_BIND_PARK=<P>, default 0 = off; read identically on every
# rank, with TLLM_ADP_CTX_LATE_BIND only): a context request parked on its prefix load or bind
# (DISAGG_GENERATION_TRANS_IN_PROGRESS) takes no late-bind room -- a rank's room is U less its unstarted requests that
# are not parked -- and P bounds only the loads a rank holds parked at once: a rank parking P takes nothing new. So a
# rank whose loads are in flight keeps being bound ready work and each step takes all of it up to the budget (D 2226008
# with in-pass loads off: ranks with U requests parked took nothing, the pool's ctx steps 12.4k tokens against off's
# 18.4k). Placement only: which rank computes a request and when it is bound; no request's tokens or numerics change.
CTX_LATE_BIND_PARK_ENV = "TLLM_ADP_CTX_LATE_BIND_PARK"


def ctx_late_bind_park() -> int:
    """Loads a rank may hold parked under late binding with parked requests off the room; 0 = off (they count)."""
    raw = (os.environ.get(CTX_LATE_BIND_PARK_ENV, "0") or "0").strip()
    try:
        return max(int(raw), 0)
    except ValueError as exc:
        raise ValueError(f"{CTX_LATE_BIND_PARK_ENV} must be a non-negative integer, got {raw!r}") from exc


def is_parked_context(request) -> bool:
    """A context request parked on an asynchronous prefix load or its bind (DISAGG_GENERATION_TRANS_IN_PROGRESS), or
    an unstarted one an external KV pool still prepares (kv_hooks ``ctx_parked``: its lookup or prefix landing)."""
    if request.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS:
        return True
    hooks = _kv_pool_hooks()
    return (hooks is not None and request.state == LlmRequestState.CONTEXT_INIT and request.is_first_context_chunk
            and bool(hooks.ctx_parked(request)))


def _kv_pool_hooks():
    """The active KV pool hooks when they implement ``ctx_parked``, else None."""
    from .. import kv_hooks

    hooks = kv_hooks.active()
    return hooks if hooks is not None and hasattr(hooks, "ctx_parked") else None


def is_unstarted_context(request, parked_count: bool = True) -> bool:
    """A context request that has not run a chunk yet (it may hold a claim, an allocation or a parked prefix load).

    A request parked on an asynchronous prefix load is in DISAGG_GENERATION_TRANS_IN_PROGRESS until its load lands
    (KvCacheConnectorManager parks it there and returns it to CONTEXT_INIT), so that state counts too: otherwise a
    rank whose loads are in flight reports no unstarted work and is bound U more (AUDIT_L2 BUG-LOW-1). Only a context
    server uses late binding, where nothing else enters that state. `parked_count` False (CTX_LATE_BIND_PARK_ENV):
    a parked request is not counted here -- `late_bind_room` bounds parked loads on their own.
    """
    if is_parked_context(request):
        return parked_count
    return request.state == LlmRequestState.CONTEXT_INIT and request.is_first_context_chunk


def predict_bind_ranks(all_rank_states: "list[RankState]", room: Optional[List[int]],
                       items: List[Tuple[int, int]]) -> Dict[int, int]:
    """The rank a context server's late binding is likely to bind each queued request to (TRTLLM_KV_POOL_EARLY_LOOKUP:
    the rank that looks it up early). ``items``: (queue item id, prompt tokens) in queue order. Each goes, among the
    ranks with late-bind room left (every rank when none has any), to the one of least active tokens, then fewest
    requests -- the balance's key -- with ties by id (TLLM_ADP_ROUTE_TIE_ROTATE's rule), and takes its tokens and one
    room there. A prediction from this round's allgathered states, the same on every rank; the binding itself is the
    router's (a different rank is counted, not corrected)."""
    n = len(all_rank_states)
    if n == 0:
        return {}
    load = [float(s.num_active_tokens) for s in all_rank_states]
    count = [int(s.num_active_requests) for s in all_rank_states]
    left = list(room) if room is not None else [float("inf")] * n  # no room list: no late-bind cap
    out: Dict[int, int] = {}
    for item_id, tokens in items:
        ranks = [r for r in range(n) if left[r] > 0] or list(range(n))
        first = int(item_id) % n
        rank = min(ranks, key=lambda r: (load[r], count[r], (r - first) % n))
        out[int(item_id)] = all_rank_states[rank].rank
        load[rank] += max(int(tokens), 0)
        count[rank] += 1
        left[rank] -= 1
    return out


def late_bind_room(all_rank_states: "list[RankState]", slots: int, park: int = 0) -> List[int]:
    """Per rank, how many new requests it may be bound this round: ``slots`` minus its unstarted context requests;
    with ``park`` (CTX_LATE_BIND_PARK_ENV) those are the unparked ones and a rank holding ``park`` parked takes none."""
    if not park:
        return [max(slots - state.num_unstarted_ctx, 0) for state in all_rank_states]
    return [0 if state.num_parked_ctx >= park else max(slots - state.num_unstarted_ctx, 0)
            for state in all_rank_states]


def unplaced_requests(new_requests: List, placement: Dict[int, List]) -> List:
    """The requests of ``new_requests`` that ``placement`` put on no rank, in their original (queue) order."""
    placed = {id(item) for items in placement.values() for item in items}
    return [item for item in new_requests if id(item) not in placed]


# Fit-aware late binding on the generation server (TLLM_ADP_GEN_FIT_BIND=1, default off; read identically on every rank,
# set it on the generation server only, with TLLM_ADP_ROUTE_BY_HELD_KV=1). Today a new generation request is bound to a
# rank at once by the held-KV key and, when that rank's KV pool cannot admit it yet (the gen-init headroom gate), it
# waits there while another rank may have room (11-17 D1 1975495: of the rank-steps with >= 3 bound requests waiting,
# 66 % had another rank below 0.80 KV utilization). With the knob, every rank reports in the rank-state allgather how
# many KV pages a new request may still take on it (its free pages minus the gate's growth reserve for every request
# holding or waiting for KV there), and a request is bound only to a rank where it fits now -- the held-KV key decides
# among those; a request that fits nowhere stays at the front of the shared waiting queue (arrival order). A request
# left unbound for TLLM_ADP_GEN_FIT_BIND_MAX_ROUNDS placement rounds (default 200, ~10 s of decode steps) reserves the
# rank with the most room: no other request is bound there until it fits and is bound, so the largest requests cannot
# starve behind a stream of smaller ones. A safety net, not a tuning knob: in the trace replay of D1's gen stream
# (analysis_gen_perf/tools/gen_place_sim.py) at 8 % above D1's rate, gen-wait p90 is 0.90 s without it, 1.50 s at 200
# rounds and 2.55 s at 40, and binding a starving request at once to the roomiest rank was worse still. Placement
# only: which rank decodes a request and when it is bound; no token or numeric changes.
GEN_FIT_BIND_ENV = "TLLM_ADP_GEN_FIT_BIND"
GEN_FIT_BIND_MAX_ROUNDS_ENV = "TLLM_ADP_GEN_FIT_BIND_MAX_ROUNDS"
GEN_FIT_BIND_DEFAULT_MAX_ROUNDS = 200


def gen_fit_bind() -> bool:
    """Whether fit-aware late binding on the generation server is requested (TLLM_ADP_GEN_FIT_BIND=1)."""
    raw = (os.environ.get(GEN_FIT_BIND_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{GEN_FIT_BIND_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


# Pool holds in the held-KV key (TLLM_ADP_ROUTE_HELD_POOL=1, default off; read identically on every rank, generation
# server with TLLM_ADP_ROUTE_BY_HELD_KV=1 only). With the unified KV pool's pull write-back
# (TRTLLM_KV_POOL_GEN_WRITEBACK=pull) a finished request's prompt pages stay on its rank until the movers have pulled
# them (kv_pool gen_side `take`):
# taken pages, but no active request, so the held-KV key saw an empty rank and its lowest-rank tie-break sent every
# idle-round request to rank 0 (smoke 2203562: rank 0 held 44 finished chains = 162,751 pages, 88.5 % of its FA pool,
# the other 15 ranks none). With the knob each rank reports the KV it holds for the pool (gen_side.held_kv_tokens) in
# the rank-state allgather, and the key counts it beside the active requests' KV -- the mean KV per request that scales
# the KV term stays the active requests' own. Placement only: which rank decodes a request; no token changes.
ROUTE_HELD_POOL_ENV = "TLLM_ADP_ROUTE_HELD_POOL"


def route_held_pool() -> bool:
    """Whether the held-KV key counts the pool's held pages (TLLM_ADP_ROUTE_HELD_POOL=1)."""
    raw = (os.environ.get(ROUTE_HELD_POOL_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ROUTE_HELD_POOL_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


# Exact ties of the held-KV placement rotate (TLLM_ADP_ROUTE_TIE_ROTATE=1, default off; read identically on every
# rank, generation server with TLLM_ADP_ROUTE_BY_HELD_KV=1 only). Without it a tie -- equal load, held KV and count,
# as every idle rank is -- goes to the lowest rank, so a stretch of single requests that finish before the next one
# comes all go to rank 0 (smoke 2203562 with the pool's holds outside the key: rank 0 held 88.5 % of its pool). With
# it the tie goes to the rank that comes first from (request queue id mod ranks): the same on every rank (the id is
# in the round's shared list), no state, and a stream of single requests goes round robin. Placement only.
ROUTE_TIE_ROTATE_ENV = "TLLM_ADP_ROUTE_TIE_ROTATE"


def route_tie_rotate() -> bool:
    """Whether exact ties of the held-KV placement rotate by request id (TLLM_ADP_ROUTE_TIE_ROTATE=1)."""
    raw = (os.environ.get(ROUTE_TIE_ROTATE_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{ROUTE_TIE_ROTATE_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def _pool_held_kv_tokens() -> int:
    """The KV tokens this rank holds for the unified pool (kv_pool gen_side), 0 without a generation pool."""
    from ..kv_pool import gen_side

    pool = gen_side.active()
    return int(pool.held_kv_tokens()) if pool is not None else 0


def gen_fit_bind_max_rounds() -> int:
    """Placement rounds a request may stay unbound under fit-aware late binding (0: never forced)."""
    raw = (os.environ.get(GEN_FIT_BIND_MAX_ROUNDS_ENV, "") or "").strip()
    if not raw:
        return GEN_FIT_BIND_DEFAULT_MAX_ROUNDS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{GEN_FIT_BIND_MAX_ROUNDS_ENV} must be a non-negative integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{GEN_FIT_BIND_MAX_ROUNDS_ENV} must be a non-negative integer, got {raw!r}")
    return value


@dataclass(frozen=True)
class GenFitCost:
    """What one new generation request costs in a rank's full-attention pages under the gen-init headroom gate (the
    same on every rank: model and scheduler configuration only).

    A request of ``P`` prompt tokens needs ``ceil((P + extra_tokens) / tokens_per_block) + 1`` pages per full-attention
    life cycle (the gate's ``prompt_pages``; ``extra_tokens`` = the draft tokens + the manager's extra allocation
    tokens) and, once admitted, reserves ``growth_pages`` more per life cycle for its growth (``growth_pages``). The
    rank-state room (``RankState.kv_room_pages``) already excludes the new request's own growth reserve, so a request
    fits when its prompt pages are at most the room, and binding it takes its prompt pages plus one growth reserve (the
    next request's own reserve) from the room. Sliding-window pools are counted in requests
    (``RankState.kv_room_slots``).
    """

    tokens_per_block: int
    extra_tokens: int
    growth_pages: int

    def prompt_pages(self, num_tokens: int) -> int:
        tpb = max(int(self.tokens_per_block), 1)
        return -(-(int(num_tokens) + int(self.extra_tokens)) // tpb) + 1

    def bind_pages(self, num_tokens: int) -> int:
        return self.prompt_pages(num_tokens) + int(self.growth_pages)


def gen_fit_room_of_gate(gate, growth_tokens: int) -> Tuple[int, int]:
    """``(kv_room_pages, kv_room_slots)`` of one rank from its gen-init headroom gate (``scheduler_v2._GenInitHeadroom``
    after the requests holding KV and those bound and waiting were committed): the full-attention pages per life cycle
    a new request's prompt may still take after its own growth reserve (the least over the pool groups that hold a
    full-attention life cycle; -1 without such a group), and how many more requests every sliding-window-only pool
    group can take (-1 without one). A negative value from the arithmetic means nothing fits (reported as 0)."""
    big = 1 << 40
    pages = None
    slots = None
    for pg, free in gate.free.items():
        windows = gate.windows[pg]
        avail = int(free) - int(gate.reserve[pg])
        full = sum(1 for w in windows if w is None)
        if full:
            # Pages of the group's sliding life cycles (if any) at their saturated span, then per full life cycle.
            sliding_pages = sum(-(-min(big, int(w) + gate.tpb) // gate.tpb) + 1 for w in windows if w is not None)
            room = (avail - gate.growth_pages(pg, growth_tokens) - sliding_pages) // full
            pages = room if pages is None else min(pages, room)
        else:
            per_request = gate.prompt_pages(pg, big) + gate.growth_pages(pg, growth_tokens)
            room = avail // max(per_request, 1)
            slots = room if slots is None else min(slots, room)
    return (-1 if pages is None else max(int(pages), 0), -1 if slots is None else max(int(slots), 0))


@dataclass
class GenFitRound:
    """One placement round's view of fit-aware late binding: every rank's KV room (from the rank-state allgather,
    consumed as requests are bound this round), the per-request page cost, and how many rounds each unbound request
    (by queue item id) has already waited. Every rank builds the same object from the same allgathered states."""

    cost: GenFitCost
    room_pages: List[int]
    room_slots: List[int]
    rounds: Dict[int, int]
    max_rounds: int

    def fits(self, rank: int, num_tokens: int) -> bool:
        """Whether a request of ``num_tokens`` prompt tokens can be admitted on ``rank`` now (unknown room: yes)."""
        pages, slots = self.room_pages[rank], self.room_slots[rank]
        if pages >= 0 and self.cost.prompt_pages(num_tokens) > pages:
            return False
        return slots < 0 or slots >= 1

    def take(self, rank: int, num_tokens: int) -> None:
        """Account a request bound to ``rank`` this round: its prompt pages and one growth reserve, and one slot. A
        known room stays known (at least 0): only the payload's -1 means unknown."""
        if self.room_pages[rank] >= 0:
            self.room_pages[rank] = max(self.room_pages[rank] - self.cost.bind_pages(num_tokens), 0)
        if self.room_slots[rank] >= 0:
            self.room_slots[rank] = max(self.room_slots[rank] - 1, 0)

    def reserve(
        self, ordered: List, counts: List[int], cap: int, room_left: Optional[List[int]]
    ) -> Tuple[Set[int], Set[int]]:
        """``(reserved ranks, starving item ids)`` of this round: every request unbound for ``max_rounds`` rounds or
        more (oldest first) that fits on no rank below ``cap`` now reserves the not yet reserved rank with the most room
        (then the fewest requests, then the lowest rank). A reserved rank takes no other request this round."""
        reserved: Set[int] = set()
        starving: Set[int] = set()
        if self.max_rounds <= 0:
            return reserved, starving
        waiting = [(self.rounds.get(_item_id(item), 0), _item_id(item), num_tokens)
                   for num_tokens, _, item in ordered if self.rounds.get(_item_id(item), 0) >= self.max_rounds]
        for _, key, num_tokens in sorted(waiting, key=lambda w: (-w[0], w[1])):
            starving.add(key)
            open_ranks = [r for r, count in enumerate(counts)
                          if count < cap and (room_left is None or room_left[r] > 0)]
            if any(self.fits(r, num_tokens) for r in open_ranks):
                continue
            best = None
            for rank in open_ranks:
                if rank in reserved:
                    continue
                candidate = (-self.room_pages[rank], counts[rank], rank)
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                reserved.add(best[2])
        return reserved, starving

    def note_round(self, new_requests: List, placement: Dict[int, List]) -> None:
        """After the round: a bound request forgets its count, an unbound one waited one more round."""
        placed = {id(item) for items in placement.values() for item in items}
        if len(self.rounds) > 100_000:
            self.rounds.clear()  # ids of requests cancelled while waiting never come back; bound the table
        for item in new_requests:
            key = _item_id(item)
            if id(item) in placed:
                self.rounds.pop(key, None)
            else:
                self.rounds[key] = self.rounds.get(key, 0) + 1


def _item_id(req_item) -> int:
    """The queue item's request id (the same on every rank)."""
    return int(getattr(req_item, "id", 0))


# Generation rank hints (TLLM_ADP_GEN_RANK_HINT=1, default off; read identically on every rank, set it on the generation
# server only, with TLLM_ADP_ROUTE_BY_HELD_KV=1). The disaggregated router may name the attention-DP rank it expects a
# generation request to go to (DisaggregatedParams.gen_rank_hint, chosen at context dispatch so that an external KV pool
# can stage the request's prefix toward that rank's node). The held-KV placement takes the hinted rank when it is open
# (below the request cap, with late-binding room, and, under fit-aware binding, the request fits there) and its load is
# within TLLM_ADP_GEN_RANK_HINT_SLACK requests (default 1) of the load of the rank the key picks; otherwise it places
# the request as usual and the hint counts as broken. The rule reads only the request and the gathered rank states, so
# every rank takes the same decision. Placement only: which rank decodes a request; no token or numeric changes.
GEN_RANK_HINT_ENV = "TLLM_ADP_GEN_RANK_HINT"
GEN_RANK_HINT_SLACK_ENV = "TLLM_ADP_GEN_RANK_HINT_SLACK"
#: the hint's granularity in ranks (default 1): G > 1 takes the best rank of the hinted rank's group of G consecutive
#: ranks (2: the two GPUs of one Grace, 4: one tray on a 4-GPU-per-node mapping), within the same slack
GEN_RANK_HINT_GROUP_ENV = "TLLM_ADP_GEN_RANK_HINT_GROUP"


def gen_rank_hint_group() -> int:
    """Ranks per hint group (TLLM_ADP_GEN_RANK_HINT_GROUP, default 1: the hinted rank itself)."""
    return max(int(os.environ.get(GEN_RANK_HINT_GROUP_ENV, "1") or "1"), 1)


def gen_rank_hint_slack() -> Optional[float]:
    """The slack, in requests, of honored generation rank hints (TLLM_ADP_GEN_RANK_HINT=1); None: hints ignored."""
    if (os.environ.get(GEN_RANK_HINT_ENV, "0") or "0").strip() != "1":
        return None
    return float(os.environ.get(GEN_RANK_HINT_SLACK_ENV, "1") or "1")


def _gen_rank_hint(req_item) -> Optional[int]:
    """The attention-DP rank the disaggregated router hinted for this request, or None."""
    params = getattr(getattr(req_item, "request", None), "py_disaggregated_params", None)
    hint = getattr(params, "gen_rank_hint", None) if params is not None else None
    return None if hint is None else int(hint)


class RankHintStats:
    """Counts of the generation rank hints the held-KV placement saw (the same on every rank)."""

    def __init__(self) -> None:
        self.honored = 0
        self.broken_load = 0  # the hinted rank was open but more than the slack above the rank the key picked
        self.broken_closed = 0  # the hinted rank was full, had no late-binding room, or the request did not fit there
        self._last_log = 0.0
        self._exit_hook = False

    def summary(self) -> str:
        return (f"ADP gen rank hints: honored {self.honored}, broken by load {self.broken_load}, broken (rank closed) "
                f"{self.broken_closed}")

    def note(self, dist) -> None:
        """Log every 30 s on rank 0, and once at exit on every rank (to compare the ranks' counts)."""
        if not self._exit_hook:
            import atexit

            self._exit_hook = True
            rank = getattr(dist, "rank", 0)
            atexit.register(lambda: logger.info(f"{self.summary()} (final, rank {rank})"))
        now = time.monotonic()
        if getattr(dist, "rank", 0) == 0 and now - self._last_log >= 30.0:
            self._last_log = now
            logger.info(self.summary())


RANK_HINT_STATS = RankHintStats()


#: TLLM_ADP_PLACEMENT_LOG=<N>: rank 0 logs its first N held-KV placement rounds (diagnostic; 0 = off).
_PLACEMENT_LOG = [int(os.environ.get("TLLM_ADP_PLACEMENT_LOG", "0") or "0")]


def _held_kv_tokens(request) -> int:
    """KV tokens a request holds: prompt + generated (``max_beam_num_tokens``); its prompt if that is unknown."""
    num_tokens = getattr(request, "max_beam_num_tokens", None)
    if isinstance(num_tokens, int):
        return num_tokens
    return int(request.py_orig_prompt_len)


def _num_input_tokens(request) -> int:
    """Token count via the cheap num_input_tokens accessor (avoids materializing
    input_token_ids); 0 when request is None."""
    if request is None:
        return 0
    num_input_tokens = getattr(request, "num_input_tokens", None)
    if isinstance(num_input_tokens, int):
        return num_input_tokens
    return len(getattr(request, "input_token_ids", []))


def is_retiring_request(request) -> bool:
    """True if ``request`` has produced its final token and is being torn down."""
    return request.state == LlmRequestState.GENERATION_TO_COMPLETE


def build_active_requests_for_overlap(active_requests):
    """Return ``active_requests`` without the requests that are already retiring."""
    return [req for req in active_requests if not is_retiring_request(req)]


def count_retiring_requests(active_requests) -> int:
    """Count the retiring requests in ``active_requests``."""
    return sum(1 for req in active_requests if is_retiring_request(req))


@dataclass
class RankIterStatsPayload:
    """Per-rank IterationStats payload piggybacked on the ADP allgather."""

    has_iter_stats: int = 0
    iter_stats_iter: int = -1
    num_context_requests: int = 0
    num_ctx_tokens: int = 0
    num_ctx_kv_tokens: int = 0
    num_gen_requests: int = 0
    num_gen_kv_tokens: int = 0
    num_paused_requests: int = 0
    num_paused_kv_tokens: int = 0

    def serialize(self) -> list[int]:
        """Serialize to a flat list for allgather transport."""
        return list(astuple(self))

    @classmethod
    def deserialize(cls, data: list[int]) -> RankIterStatsPayload:
        """Deserialize a flat payload, filling omitted trailing defaults."""
        values = list(data)
        payload_fields = fields(cls)
        if len(values) > len(payload_fields):
            raise ValueError(
                f"RankIterStatsPayload has {len(values)} fields, expected at most "
                f"{len(payload_fields)}"
            )
        for field_info in payload_fields[len(values) :]:
            if field_info.default is not MISSING:
                values.append(field_info.default)
            elif field_info.default_factory is not MISSING:
                values.append(field_info.default_factory())
            else:
                raise ValueError(
                    f"RankIterStatsPayload is missing required field {field_info.name}"
                )
        return cls(*values)


@dataclass
class RankState:
    """Per-rank state information shared via allgather before request assignment.

    Each rank populates its local RankState, then all ranks exchange states
    via allgather. The collected list[RankState] is the input to
    ADPRouter.
    """

    rank: int
    num_active_requests: int = 0
    num_active_tokens: int = 0
    num_retiring_requests: int = 0
    iter_stats: RankIterStatsPayload = field(default_factory=RankIterStatsPayload)
    # Unstarted context requests (is_unstarted_context); exchanged only under TLLM_ADP_CTX_LATE_BIND.
    num_unstarted_ctx: int = 0
    # Parked context requests (is_parked_context); exchanged only under TLLM_ADP_CTX_LATE_BIND_PARK (with late binding).
    num_parked_ctx: int = 0
    # Fit-aware late binding (TLLM_ADP_GEN_FIT_BIND): full-attention pages a new request may still take on this rank,
    # and new requests its sliding-window pools may still take (``gen_fit_room_of_gate``); -1 = unknown (no filter).
    # Exchanged only under the knob.
    kv_room_pages: int = -1
    kv_room_slots: int = -1
    # The KV tokens this rank holds for the unified pool (finished requests' pages until their pulls land,
    # gen_side.held_kv_tokens); exchanged only under TLLM_ADP_ROUTE_HELD_POOL.
    pool_held_tokens: int = 0

    def copy_iter_stats_from(self, iter_stats_payload: RankIterStatsPayload | None) -> None:
        if iter_stats_payload is None:
            return
        self.iter_stats = replace(iter_stats_payload)

    def serialize(self) -> list[int]:
        """Serialize to a flat list for allgather transport."""
        late = ([self.num_unstarted_ctx] + ([self.num_parked_ctx] if ctx_late_bind_park() else [])
                if ctx_late_bind_slots() else [])
        fit = [self.kv_room_pages, self.kv_room_slots] if gen_fit_bind() else []
        pool = [self.pool_held_tokens] if route_held_pool() else []
        return [
            self.rank,
            self.num_active_requests,
            self.num_active_tokens,
            self.num_retiring_requests,
            *late,
            *fit,
            *pool,
            *self.iter_stats.serialize(),
        ]

    @classmethod
    def deserialize(cls, data: list[int]) -> RankState:
        """Deserialize from a flat list received via allgather."""
        values = list(data)
        rank_state_prefix_field_count = 4
        rank_state_fields = fields(cls)[:rank_state_prefix_field_count]
        num_unstarted_ctx = 0
        if ctx_late_bind_slots():
            # Every rank reads the same knob, so the field after the prefix is the unstarted count.
            if len(values) <= rank_state_prefix_field_count:
                raise ValueError("RankState payload is missing num_unstarted_ctx (TLLM_ADP_CTX_LATE_BIND is set)")
            num_unstarted_ctx = values.pop(rank_state_prefix_field_count)
        num_parked_ctx = 0
        if ctx_late_bind_slots() and ctx_late_bind_park():
            # Every rank reads the same knobs: the parked count follows the unstarted one.
            if len(values) <= rank_state_prefix_field_count:
                raise ValueError("RankState payload is missing num_parked_ctx (TLLM_ADP_CTX_LATE_BIND_PARK is set)")
            num_parked_ctx = values.pop(rank_state_prefix_field_count)
        kv_room_pages = kv_room_slots = -1
        if gen_fit_bind():
            # Every rank reads the same knob: the two room fields follow the prefix (and the unstarted count).
            if len(values) <= rank_state_prefix_field_count + 1:
                raise ValueError(
                    "RankState payload is missing kv_room_pages / kv_room_slots (TLLM_ADP_GEN_FIT_BIND is set)"
                )
            kv_room_pages = values.pop(rank_state_prefix_field_count)
            kv_room_slots = values.pop(rank_state_prefix_field_count)
        pool_held_tokens = 0
        if route_held_pool():
            # Every rank reads the same knob: the pool's held tokens follow the prefix (and the fields above).
            if len(values) <= rank_state_prefix_field_count:
                raise ValueError("RankState payload is missing pool_held_tokens (TLLM_ADP_ROUTE_HELD_POOL is set)")
            pool_held_tokens = values.pop(rank_state_prefix_field_count)
        max_field_count = rank_state_prefix_field_count + len(fields(RankIterStatsPayload))
        if len(values) < 1:
            raise ValueError("RankState payload is missing required field rank")
        if len(values) > max_field_count:
            raise ValueError(
                f"RankState payload has {len(values)} fields, expected at most {max_field_count}"
            )
        rank_values = values[:rank_state_prefix_field_count]
        for field_info in rank_state_fields[len(rank_values) :]:
            if field_info.default is not MISSING:
                rank_values.append(field_info.default)
            elif field_info.default_factory is not MISSING:
                rank_values.append(field_info.default_factory())
            else:
                raise ValueError(f"RankState payload is missing required field {field_info.name}")
        return cls(
            rank=rank_values[0],
            num_active_requests=rank_values[1],
            num_active_tokens=rank_values[2],
            num_retiring_requests=rank_values[3],
            iter_stats=RankIterStatsPayload.deserialize(values[rank_state_prefix_field_count:]),
            num_unstarted_ctx=num_unstarted_ctx,
            num_parked_ctx=num_parked_ctx,
            kv_room_pages=kv_room_pages,
            kv_room_slots=kv_room_slots,
            pool_held_tokens=pool_held_tokens,
        )


class ADPRouter(ABC):
    """Abstract interface for distributing new requests across ADP ranks.

    This is an **instance-level** router: it distributes requests across the
    DP ranks within a single instance (e.g., one mpirun job controlling 8 GPUs
    that together form a single logical server).

    In disaggregated serving architectures, a separate higher-level router
    orchestrates traffic across multiple instances (e.g., routing between
    prefill and decode instances). That cross-instance routing is outside
    the scope of this class.

    Interface:
        Input:  list[RankState], list[Request]
        Output: dict[rank, list[Request]]
    """

    needs_prefix_matches: bool = False
    #: Fit-aware late binding (TLLM_ADP_GEN_FIT_BIND), installed by the executor on a generation server: the rank's
    #: ``(kv_room_pages, kv_room_slots)`` from its active requests, and the per-request page cost. None: off.
    kv_room_fn = None
    gen_fit: Optional[GenFitCost] = None
    gen_fit_max_rounds: int = 0

    def __init__(self, dist: Distributed, has_seq_slot_headroom: bool = False):
        self.dist = dist
        self.exclude_retiring_requests = has_seq_slot_headroom
        # Fit-aware late binding: placement rounds each unbound request (by queue item id) has stayed unbound. Every
        # rank sees the same rounds, queue and rank states, so every rank keeps the same counts.
        self._gen_fit_rounds: Dict[int, int] = {}

    @classmethod
    def create(
        cls,
        dist: "Distributed",
        has_seq_slot_headroom: bool,
        kv_cache_manager=None,
        attention_dp_config=None,
        async_transfer_manager=None,
    ) -> "ADPRouter":
        """Factory method to create the appropriate ADP router.

        Args:
            dist: Distributed communicator.
            has_seq_slot_headroom: Whether the executor's sequence-slot pool was
                sized with the extra overlap headroom.
            kv_cache_manager: KV cache manager instance (may be None).
            attention_dp_config: AttentionDpConfig instance (may be None).
            async_transfer_manager: PyExecutor's AsyncTransferManager, used by
                KVCacheAwareADPRouter to account for KV-transfer-in-progress
                requests in per-rank load.  Ignored by DefaultADPRouter.

        Returns:
            A KVCacheAwareADPRouter if config requests it and the
            kv_cache_manager has block reuse enabled; DefaultADPRouter
            otherwise.
        """
        if (
            attention_dp_config is not None
            and attention_dp_config.kv_cache_routing_conversation_affinity
        ):
            # Explicit conversation_id -> rank affinity. Independent of the KV
            # cache manager (works with or without block reuse, though it is
            # most beneficial with reuse on), so it is checked before the
            # KV-cache-aware path and takes precedence when both are enabled.
            return ConversationAwareADPRouter(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                max_sessions=attention_dp_config.kv_cache_routing_max_sessions,
                fair_share_multiplier=attention_dp_config.kv_cache_routing_fair_share_multiplier,
                new_conv_placement=attention_dp_config.kv_cache_routing_new_conv_placement,
            )

        if (
            attention_dp_config is not None
            and attention_dp_config.enable_kv_cache_aware_routing
            and kv_cache_manager is not None
            and kv_cache_manager.enable_block_reuse
        ):
            return KVCacheAwareADPRouter(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                kv_cache_manager=kv_cache_manager,
                load_balance_weight=attention_dp_config.kv_cache_routing_load_balance_weight,
                match_rate_threshold=attention_dp_config.kv_cache_routing_match_rate_threshold,
                fair_share_multiplier=attention_dp_config.kv_cache_routing_fair_share_multiplier,
                cold_start_warmup=attention_dp_config.kv_cache_routing_cold_start_warmup,
                async_transfer_manager=async_transfer_manager,
                account_for_in_transfer=attention_dp_config.kv_cache_routing_account_for_in_transfer,
            )

        return DefaultADPRouter(dist=dist, has_seq_slot_headroom=has_seq_slot_headroom)

    @abstractmethod
    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        """Create local RankState from current rank's active and new requests.

        Args:
            active_requests: Currently active LlmRequests on this rank.
            new_requests: New requests popped from the waiting queue.

        Returns:
            RankState for this rank, to be serialized and allgathered.
        """
        raise NotImplementedError

    def gather_all_rank_states(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem] | None = None,
        iter_stats_payload: RankIterStatsPayload | None = None,
    ) -> list[RankState]:
        """Build local RankState, allgather across DP ranks, return all states.

        Args:
            active_requests: Currently active LlmRequests on this rank.
            new_requests: New requests popped from the waiting queue.
                Currently unused; reserved for future routers that need
                new-request info (e.g. KV-cache-aware routing).
            iter_stats_payload: Completed previous-iteration stats payload to
                piggyback on this allgather, if one is pending.
        """
        if self.exclude_retiring_requests:
            active_requests_for_overlap = build_active_requests_for_overlap(active_requests)
            num_retiring_requests = len(active_requests) - len(active_requests_for_overlap)
        else:
            active_requests_for_overlap = active_requests
            num_retiring_requests = 0
        local_state = self.create_rank_state(active_requests_for_overlap, new_requests or [])
        local_state.num_retiring_requests = num_retiring_requests
        room_fn = getattr(self, "kv_room_fn", None)
        if room_fn is not None and gen_fit_bind():
            # Fit-aware late binding: this rank's KV room (every request on it counts, retiring ones still hold pages).
            local_state.kv_room_pages, local_state.kv_room_slots = room_fn(active_requests)
        if ctx_late_bind_slots():
            park = ctx_late_bind_park()
            local_state.num_unstarted_ctx = sum(
                1 for req in active_requests_for_overlap if is_unstarted_context(req, parked_count=not park)
            )
            if park:
                local_state.num_parked_ctx = sum(1 for req in active_requests_for_overlap if is_parked_context(req))
        local_state.copy_iter_stats_from(iter_stats_payload)
        responses = self.dist.tp_allgather(local_state.serialize())
        return [RankState.deserialize(data=resp) for resp in responses]

    @staticmethod
    def _assign_explicit_dp_ranks(
        requests: List["RequestQueueItem"],
        all_ranks_new_requests: Dict[int, List["RequestQueueItem"]],
        all_ranks_num_active_requests: List[int],
        max_num_active_requests: int,
        room_left: Optional[List[int]] = None,
    ) -> List["RequestQueueItem"]:
        """Place requests carrying an explicit ``attention_dp_rank`` on that rank
        (while it is under ``max_num_active_requests``, and under late binding
        while ``room_left`` has room for it) and return the rest for
        load-balanced assignment. Mutates the ``all_ranks_*`` accumulators (and
        ``room_left``) in place. Shared by Default and ConversationAware routers.
        """
        remaining: List["RequestQueueItem"] = []
        for req_item in requests:
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            target_dp_rank = (
                scheduling_params.attention_dp_rank if scheduling_params is not None else None
            )
            if (
                target_dp_rank is not None
                and all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests
                and (room_left is None or room_left[target_dp_rank] > 0)
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                all_ranks_new_requests[target_dp_rank].append(req_item)
                if room_left is not None:
                    room_left[target_dp_rank] -= 1
            else:
                remaining.append(req_item)
        return remaining

    @staticmethod
    def _expected_num_active_requests(
        all_ranks_num_active_requests: List[int],
        num_new_requests: int,
        tp_size: int,
        *,
        multiplier: float = 1.0,
        hard_cap: Optional[int] = None,
    ) -> int:
        """Loose per-rank target = ``multiplier * ceil(fair-share)``, floored at the
        busiest rank's current load and optionally capped at ``hard_cap``
        (``max_num_active_requests``). It is the soft cap that bounds per-rank
        assignment so no rank exceeds the returned value -- the ADP padding
        invariant asserted in py_executor._pad_attention_dp_dummy_request.
        """
        fair_share = (
            sum(all_ranks_num_active_requests) + num_new_requests + tp_size - 1
        ) // tp_size
        expected = max(
            math.ceil(multiplier * fair_share),
            max(all_ranks_num_active_requests),
        )
        return min(expected, hard_cap) if hard_cap is not None else expected

    @abstractmethod
    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        """Assign new requests to ranks based on gathered rank states.

        Args:
            all_rank_states: State of all ranks (from allgather).
            new_requests: New RequestQueueItems to distribute.
            max_num_active_requests: Maximum active requests per rank.
            rank_room: Late binding (TLLM_ADP_CTX_LATE_BIND): at most rank_room[r] new requests go to rank r; a
                request that fits on no rank is left out of the placement (the caller puts it back in the waiting
                queue). None: no such limit.

        Returns:
            Tuple of:
                - dict mapping rank -> list of assigned requests
                - expected_num_active_requests per rank after assignment
        """
        raise NotImplementedError


class DefaultADPRouter(ADPRouter):
    """Default heap-based request router.

    Distributes requests across tensor parallel ranks for attention DP.
    It first tries to assign requests to their target dp_rank (if specified
    and has capacity), then balances the remaining requests across all ranks.

    Algorithm:
        1. Sort requests so non-relaxed (strict dp_rank) requests come first.
        2. For each request with a target_dp_rank, assign it to that rank if
           the rank has not reached max_num_active_requests.
        3. Balance remaining unscheduled requests across ranks using a min-heap
           keyed on (num_active_tokens, num_active_requests), so ranks with
           fewer tokens get more requests. Requests are sorted by token count
           (descending) for better load balancing.

    On a context server (the GLM-5.3 plain-router levers, 2aa147c7aa + 54a2fa00c2, read by ``_ctx_route_knobs``):
    with TLLM_ADP_ROUTE_BY_REMAINING=1 a rank's tokens are the context work its bound requests still have
    (``_remaining_ctx_work``) and a new request counts one chunk, min(prompt, TLLM_ADP_ROUTE_NEW_REQ_TOKENS), since
    its cache hit is known only once its owner looks it up; with TLLM_ADP_NEW_REQ_CAP_PER_RANK=1 no rank takes more
    than ceil(new / open ranks) of a round's new requests while another open rank is below that.
    """

    def __init__(self, dist: Distributed, has_seq_slot_headroom: bool = False):
        super().__init__(dist, has_seq_slot_headroom)
        self._knobs = _ctx_route_knobs()
        if getattr(dist, "rank", 0) != 0:
            return
        if self._knobs.held_kv and self._knobs.by_remaining:
            logger.warning(
                "DefaultADPRouter: TLLM_ADP_ROUTE_BY_HELD_KV ignored: TLLM_ADP_ROUTE_BY_REMAINING is set (a context-server "
                "knob; held KV is for the generation server)"
            )
        elif self._knobs.held_kv and not getattr(dist, "has_cp_helix", False):
            logger.info(
                "DefaultADPRouter: held-KV placement (TLLM_ADP_ROUTE_BY_HELD_KV): longest new request first to the rank "
                "of least max(held KV / (cap x mean KV per request), slots used / cap) below max_num_active_requests"
                + ("; held KV counts the KV pool's held pages (TLLM_ADP_ROUTE_HELD_POOL)" if route_held_pool() else "")
                + ("; exact ties rotate by request id (TLLM_ADP_ROUTE_TIE_ROTATE)" if route_tie_rotate() else "")
            )
        if self._knobs.by_remaining or self._knobs.count_cap:
            weight = (
                f", weighed by (K + depth) / K with K = {self._knobs.cost_k}; a new request's chunk at the end of its "
                "prompt" if self._knobs.cost_k else ""
            )
            logger.info(
                "DefaultADPRouter: route by remaining context work "
                + (
                    f"on (bound requests count the context tokens they still compute{weight}; a new request counts "
                    f"min(prompt, {self._knobs.new_req_tokens}))"
                    if self._knobs.by_remaining
                    else "off"
                )
                + f"; per-round new-request cap per rank {'on' if self._knobs.count_cap else 'off'} "
                "(TLLM_ADP_ROUTE_BY_REMAINING, TLLM_ADP_NEW_REQ_CAP_PER_RANK)"
            )
        if self._knobs.claim_cap:
            logger.warning(
                "DefaultADPRouter: TLLM_ADP_NEW_CLAIM_CAP_PER_RANK set but without effect: it needs per-rank prefix matches, "
                "which only KVCacheAwareADPRouter (attention_dp_config.enable_kv_cache_aware_routing) gathers"
            )

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        elif self._knobs.by_remaining:
            num_active_tokens = sum(_remaining_ctx_work(req, self._knobs.cost_k) for req in active_requests)
        elif self._knobs.held_kv:
            num_active_tokens = sum(_held_kv_tokens(req) for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        pool_held = (
            _pool_held_kv_tokens()
            if self._knobs.held_kv and not self._knobs.by_remaining and route_held_pool()
            else 0
        )
        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=num_active_tokens,
            pool_held_tokens=pool_held,
        )

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]
        all_ranks_num_active_tokens = [s.num_active_tokens for s in all_rank_states]
        room_left = list(rank_room) if rank_room is not None else None

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None or scheduling_params.attention_dp_rank is None:
                return True
            val = scheduling_params.attention_dp_relax
            return True if val is None else val

        sorted_requests = sorted(new_requests, key=get_relax_value)

        remaining_unscheduled = self._assign_explicit_dp_ranks(
            sorted_requests,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
            room_left,
        )

        num_new_requests_all_ranks = len(remaining_unscheduled)
        # Cap at max_num_active_requests so the per-rank target never
        # exceeds what the rank can physically schedule.
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            num_new_requests_all_ranks,
            tp_size,
            hard_cap=max_num_active_requests,
        )

        if self._knobs.held_kv and not self._knobs.by_remaining and not self.dist.has_cp_helix:
            fit = None
            if self.gen_fit is not None and gen_fit_bind():
                fit = GenFitRound(
                    cost=self.gen_fit,
                    room_pages=[s.kv_room_pages for s in all_rank_states],
                    room_slots=[s.kv_room_slots for s in all_rank_states],
                    rounds=self._gen_fit_rounds,
                    max_rounds=self.gen_fit_max_rounds,
                )
            pool_held = [s.pool_held_tokens for s in all_rank_states] if route_held_pool() else None
            hint_slack = gen_rank_hint_slack()
            placed = self._place_by_held_kv(
                remaining_unscheduled,
                all_ranks_new_requests,
                all_ranks_num_active_requests,
                all_ranks_num_active_tokens,
                max_num_active_requests,
                expected_num_active_requests,
                room_left,
                fit=fit,
                pool_held=pool_held,
                rank_hint_slack=hint_slack,
                rank_hint_group=gen_rank_hint_group(),
            )
            if hint_slack is not None:
                RANK_HINT_STATS.note(self.dist)
            if fit is not None:
                fit.note_round(remaining_unscheduled, placed[0])
            self._log_placement_round(new_requests, remaining_unscheduled, all_rank_states, all_ranks_num_active_requests,
                                      all_ranks_num_active_tokens, placed[0], pool_held)
            return placed

        all_ranks_new_requests = self._balance_requests_across_ranks(
            remaining_unscheduled,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            all_ranks_num_active_tokens,
            expected_num_active_requests,
            room_left,
        )

        return all_ranks_new_requests, expected_num_active_requests

    def _log_placement_round(self, new_requests, unscheduled, all_rank_states, counts, tokens, placement,
                             pool_held=None) -> None:
        """TLLM_ADP_PLACEMENT_LOG=<N> (diagnostic, default 0): rank 0 logs the first N placement rounds of the generation-server
        placement (held KV): each new request's token count and each rank's (count, held KV tokens) before it."""
        if _PLACEMENT_LOG[0] <= 0 or not unscheduled or getattr(self.dist, "rank", 0) != 0:
            return
        _PLACEMENT_LOG[0] -= 1
        new_tokens = [_num_input_tokens(item.request) for item in unscheduled]
        logger.info(
            f"ADP placement round: {len(new_tokens)} new ({len(new_requests) - len(unscheduled)} with an explicit rank), "
            f"tokens {sorted(new_tokens, reverse=True)[:16]} (sum {sum(new_tokens)}); before: counts {counts} held KV "
            f"{tokens}" + (f" pool held KV {pool_held}" if pool_held is not None else "")
            + f"; placed counts {[len(placement[s.rank]) for s in all_rank_states]}"
        )

    @staticmethod
    def _place_by_held_kv(
        new_requests: List,
        all_ranks_new_requests: Dict[int, List],
        all_ranks_num_active_requests: List[int],
        all_ranks_num_active_tokens: List[int],
        max_num_active_requests: int,
        expected_num_active_requests: int,
        room_left: Optional[List[int]] = None,
        fit: Optional["GenFitRound"] = None,
        pool_held: Optional[List[int]] = None,
        tie_rotate: Optional[bool] = None,
        rank_hint_slack: Optional[float] = None,
        hint_stats: Optional[RankHintStats] = None,
        rank_hint_group: int = 1,
    ) -> Tuple[Dict[int, List], int]:
        """Held-KV placement (TLLM_ADP_ROUTE_BY_HELD_KV) of the requests without an explicit rank: balance the binding one
        of a rank's two resources, its KV and its request slots.

        Load of rank r after taking a request of x tokens = max((held[r] + x) / (cap * m), (count[r] + 1) / cap), with
        cap = ``max_num_active_requests`` and m = the mean KV per request over the held and this round's new requests
        (cap * m = what a full rank holds on average). Requests go longest first (stable on ties) to the rank of smallest
        (load, held, count, rank) whose count is below cap (and with late-binding room). While requests are small the slot
        term decides (every rank keeps taking its share of the stream, so no rank keeps free slots for the large requests
        that come later: the 11-11 gated-fill overflow, GEN mgK32 1740670); large requests go by KV. Only the round's own
        requests and the ranks' current state are used; the context-server per-round count cap
        (TLLM_ADP_NEW_REQ_CAP_PER_RANK) does not apply here. Returns the placement and the expected per-rank count: at least
        every rank's count after it (the padding invariant).

        ``fit`` (TLLM_ADP_GEN_FIT_BIND): a rank is a candidate for a request only where the request fits now
        (``GenFitRound.fits``: its prompt pages within the rank's KV room and a sliding-window slot left; a rank whose
        room is unknown always fits), and binding takes the request's pages and a slot from that rank's room. A request
        that fits on no rank is left unplaced (the caller puts it back in the waiting queue). A request unbound for
        ``max_rounds`` rounds that fits nowhere reserves the rank with the most room (``GenFitRound.reserve``): no other
        request is bound there until it fits there (or elsewhere) and is bound.

        ``pool_held`` (TLLM_ADP_ROUTE_HELD_POOL): per rank the KV tokens it holds for the unified pool (pull
        write-back). They count in each rank's held KV -- in the load and its tie-break -- but not in the mean KV per
        request (they are no request): an idle rank holding pool pages is no longer an empty rank.

        ``tie_rotate`` (TLLM_ADP_ROUTE_TIE_ROTATE; None: the env): an exact tie of (load, held, count) goes to the rank
        first from the request's queue id mod the ranks, not to the lowest rank.

        ``rank_hint_slack`` (TLLM_ADP_GEN_RANK_HINT; None: hints ignored): a request whose disaggregated params name a
        rank (``gen_rank_hint``) goes there when that rank is a candidate and its load is at most ``rank_hint_slack /
        cap`` (that many requests' share) above the picked rank's; otherwise as usual, the hint counted broken
        (``hint_stats``, default ``RANK_HINT_STATS``). With ``rank_hint_group`` G > 1 the hint stands for its group of
        G consecutive ranks, and the group's best candidate is what must be within the slack.
        """
        rotate = route_tie_rotate() if tie_rotate is None else bool(tie_rotate)
        counts = list(all_ranks_num_active_requests)
        held = list(all_ranks_num_active_tokens)
        pool = list(pool_held) if pool_held is not None else [0] * len(held)
        for rank, placed in all_ranks_new_requests.items():
            held[rank] += sum(_num_input_tokens(item.request) for item in placed)
        ordered = sorted(
            ((_num_input_tokens(item.request), position, item) for position, item in enumerate(new_requests)),
            key=lambda entry: (-entry[0], entry[1]),
        )
        cap = max(int(max_num_active_requests), 1)
        mean_kv = (sum(held) + sum(entry[0] for entry in ordered)) / max(sum(counts) + len(ordered), 1)
        full_kv = cap * max(mean_kv, 1.0)
        reserved, starving = fit.reserve(ordered, counts, cap, room_left) if fit is not None else (set(), set())
        stats = hint_stats if hint_stats is not None else RANK_HINT_STATS
        for num_tokens, _, req_item in ordered:
            best = None
            open_ranks = False
            hint = _gen_rank_hint(req_item) if rank_hint_slack is not None else None
            hint_key = None
            hint_lo = hint - hint % rank_hint_group if hint is not None else -1
            hint_hi = hint_lo + rank_hint_group
            may_use_reserved = _item_id(req_item) in starving
            first = _item_id(req_item) % len(counts) if rotate and counts else 0
            for rank, count in enumerate(counts):
                if count >= cap or (room_left is not None and room_left[rank] <= 0):
                    continue
                open_ranks = True
                if fit is not None and (not fit.fits(rank, num_tokens) or (rank in reserved and not may_use_reserved)):
                    continue
                kv = held[rank] + pool[rank]
                key = (max((kv + num_tokens) / full_kv, (count + 1) / cap), kv, count, (rank - first) % len(counts),
                       rank)
                if hint_lo <= rank < hint_hi and (hint_key is None or key < hint_key):
                    hint_key = key
                if best is None or key < best:
                    best = key
            if best is None and fit is not None and open_ranks:
                continue  # fits nowhere yet (or only on a reserved rank): stays unbound, back to the waiting queue
            if best is None:
                if room_left is not None or fit is not None:
                    break  # late binding: no rank has room; the caller puts the rest back in the waiting queue
                raise RuntimeError(
                    f"held-KV placement: no rank below max_num_active_requests ({max_num_active_requests}) for "
                    f"{len(new_requests)} new requests (counts {counts})"
                )
            if hint is not None:
                if hint_key is not None and hint_key[0] <= best[0] + rank_hint_slack / cap:
                    best = hint_key
                    stats.honored += 1
                elif hint_key is None:
                    stats.broken_closed += 1
                else:
                    stats.broken_load += 1
            rank = best[-1]
            all_ranks_new_requests[rank].append(req_item)
            counts[rank] += 1
            held[rank] += num_tokens
            if room_left is not None:
                room_left[rank] -= 1
            if fit is not None:
                fit.take(rank, num_tokens)
        return all_ranks_new_requests, max(expected_num_active_requests, max(counts))

    def _balance_requests_across_ranks(
        self,
        new_requests: List,
        all_ranks_new_requests: Dict[int, List],
        all_ranks_num_active_requests: List[int],
        all_ranks_num_active_tokens: List[int],
        expected_num_active_requests: int,
        room_left: Optional[List[int]] = None,
    ) -> Dict[int, List]:
        """Balance requests across ranks for attention DP.

        Uses a heap-based algorithm to distribute requests evenly across ranks,
        prioritizing ranks with fewer tokens for better load balancing.

        Args:
            new_requests: List of new requests to distribute.
            all_ranks_new_requests: Dict mapping rank to list of already assigned
                requests (will be extended in-place).
            all_ranks_num_active_requests: Number of active requests per rank.
            all_ranks_num_active_tokens: Number of active tokens per rank.
            expected_num_active_requests: Target number of active requests per rank.
            room_left: Late binding: new requests each rank may still take (mutated); a rank without room takes
                none, and requests left when no rank has room are not placed.

        Returns:
            Updated all_ranks_new_requests dict with new requests distributed.
        """
        if not new_requests:
            return all_ranks_new_requests

        all_ranks_new_requests_heap = [
            HeapVal(all_ranks_num_active_tokens[tp_rank], val, tp_rank, [])
            for tp_rank, val in enumerate(all_ranks_num_active_requests)
        ]

        all_ranks_new_requests_heap = [
            val
            for val in all_ranks_new_requests_heap
            if val.num_requests < expected_num_active_requests
            and (room_left is None or room_left[val.rank] > 0)
        ]

        all_ranks_new_scheduled_requests = {
            val.rank: val.request_list for val in all_ranks_new_requests_heap
        }

        heapq.heapify(all_ranks_new_requests_heap)

        counted = [(self._new_request_tokens(item.request), item) for item in new_requests]
        counted.sort(key=lambda item: item[0], reverse=True)

        # Per-round cap (TLLM_ADP_NEW_REQ_CAP_PER_RANK): a rank at the cap waits in `capped` until every open rank is.
        cap = None
        if self._knobs.count_cap and all_ranks_new_requests_heap:
            cap = -(-len(counted) // len(all_ranks_new_requests_heap))
        capped = []
        for token_count, req_item in counted:
            if not all_ranks_new_requests_heap and capped:
                # Every open rank is at the cap: lift it for the rest of this round.
                for val in capped:
                    heapq.heappush(all_ranks_new_requests_heap, val)
                capped, cap = [], None
            if room_left is not None and not all_ranks_new_requests_heap:
                break  # late binding: no rank has room; the rest go back to the waiting queue
            val = heapq.heappop(all_ranks_new_requests_heap)
            val = val._replace(
                num_tokens=val.num_tokens + token_count,
                num_requests=val.num_requests + 1,
            )

            val.request_list.append(req_item)
            if room_left is not None:
                room_left[val.rank] -= 1
            if val.num_requests < expected_num_active_requests and (
                room_left is None or room_left[val.rank] > 0
            ):
                if cap is not None and len(val.request_list) >= cap:
                    capped.append(val)
                else:
                    heapq.heappush(all_ranks_new_requests_heap, val)

        for rank, reqs in all_ranks_new_scheduled_requests.items():
            all_ranks_new_requests[rank].extend(reqs)

        return all_ranks_new_requests

    def _new_request_tokens(self, request) -> float:
        """A new request's weight in the balance: its prompt, or by remaining work one chunk of it (see the class).

        With TLLM_ADP_ROUTE_COST_K the chunk is weighed at the END of the prompt, depth = prompt - chunk: a continuation
        turn's prefix comes from the cache and only its tail is computed, so on a model with full-attention layers a
        new 8k chunk of a 500k prompt costs ~(K + 500k) / K times a fresh one. Uses only the prompt length (known at
        routing); the real remaining work replaces it once the owner rank has looked the prefix up (by remaining)."""
        tokens = _num_input_tokens(request)
        if not self._knobs.by_remaining:
            return tokens
        chunk = min(tokens, self._knobs.new_req_tokens)
        return _ctx_work(chunk, tokens - chunk, self._knobs.cost_k)


def _ctx_route_knobs() -> SimpleNamespace:
    """The routers' opt-in context-server knobs, all default off and read identically on every rank (DefaultADPRouter
    reads the count cap, by-remaining, its new-request tokens and K; the claim cap needs KVCacheAwareADPRouter's
    per-rank matches).

    TLLM_ADP_NEW_REQ_CAP_PER_RANK=1    no rank takes more than ceil(new / eligible ranks) of a round's new requests while
                                       another eligible rank is below that (GLM 54a2fa00c2, ported to this router).
    TLLM_ADP_NEW_CLAIM_CAP_PER_RANK=1  when the best-scoring rank would claim more matched prefix tokens this round than
                                       ceil(total / eligible ranks), take the best-scoring rank that stays within it among
                                       those whose match is within one block of the best one's (reuse is never given up).
                                       A first chunk's claim costs host time per matched block on its rank, and under
                                       attention DP every rank waits for the slowest (CTX_EFFICIENCY.md headline).
    TLLM_ADP_ROUTE_BY_REMAINING=1      a rank's load is the context tokens its bound requests still have to compute, not
                                       their prompts (GLM 2aa147c7aa, ported to this router).
    TLLM_ADP_ROUTE_COST_K=<K>          with the above, remaining tokens weigh (K + their mean depth) / K, the equal-cost
                                       chunking model (K = TLLM_V2_CTX_COST_KV_OFFSET), here and in the new-request score
                                       (DefaultADPRouter: a new request's chunk sits at the end of its prompt).
    TLLM_ADP_ROUTE_NEW_REQ_TOKENS=<N>  DefaultADPRouter by remaining: a new request counts min(prompt, N), default 8192
                                       (GLM 2aa147c7aa: one chunk; its cache hit is unknown until its owner looks it up).
    TLLM_ADP_ROUTE_BY_HELD_KV=1        (generation server) held-KV placement (``_place_by_held_kv``): a rank's load is the
                                       larger of its KV (prompt + generated of its active requests, plus the request) over
                                       cap x the mean KV per request and its slots used over cap (cap = max active
                                       requests per rank); longest new request first to the least-loaded rank. Yields to
                                       TLLM_ADP_ROUTE_BY_REMAINING (context servers).
    """
    env = os.environ.get
    cost_k = int(env("TLLM_ADP_ROUTE_COST_K", "0") or "0")
    return SimpleNamespace(
        count_cap=env("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "0") == "1",
        claim_cap=env("TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "0") == "1",
        by_remaining=env("TLLM_ADP_ROUTE_BY_REMAINING", "0") == "1",
        held_kv=env("TLLM_ADP_ROUTE_BY_HELD_KV", "0") == "1",
        cost_k=max(cost_k, 0),
        new_req_tokens=max(int(env("TLLM_ADP_ROUTE_NEW_REQ_TOKENS", "8192") or "8192"), 1),
    )


def _ctx_work(tokens: float, depth: float, cost_k: int) -> float:
    """Context work of ``tokens`` new tokens after ``depth`` cached ones: the tokens, or with ``cost_k`` > 0 the tokens
    weighed by (K + their mean depth) / K."""
    if tokens <= 0:
        return 0.0
    if cost_k <= 0:
        return float(tokens)
    return tokens * (cost_k + depth + tokens / 2.0) / cost_k


def _remaining_ctx_work(req, cost_k: int) -> int:
    """Context work a bound request still has: 0 unless it is in CONTEXT_INIT, else its prompt past the cached prefix
    and the chunks already run (``_ctx_work`` with ``cost_k``). With an external KV pool (kv_hooks ``ctx_parked``)
    an unstarted request the pool still prepares counts 0, as a connector's load in DISAGG_GENERATION_TRANS_IN_PROGRESS
    does, and a prefix the pool landed for it (``held_prompt_tokens``) counts as cached."""
    if req.state != LlmRequestState.CONTEXT_INIT:
        return 0
    done = max(req.context_current_position, req.cached_tokens)
    hooks = _kv_pool_hooks() if done == 0 and req.is_first_context_chunk else None
    if hooks is not None:
        if hooks.ctx_parked(req):
            return 0
        held = getattr(hooks, "held_prompt_tokens", None)
        done = int(held(req)) if held is not None else 0
    return int(_ctx_work(max(req.py_orig_prompt_len - done, 0), done, cost_k))


class KVCacheAwareADPRouter(ADPRouter):
    """KV cache-aware request router for attention data parallelism.

    Routes requests considering both load balance and KV cache prefix match
    length on each rank. When a request's prefix is already cached on a rank,
    that rank is preferred to avoid redundant prefill computation.

    Scoring: score(rank, request) = effective_tokens + β * normalized_load
    where:
        effective_tokens  = input_tokens - prefix_match_length
        normalized_load   = rank_active_tokens / max(total_active_tokens, req_tokens) * req_tokens
    Lower score = better rank.

    The load term is normalized by the total active tokens across eligible
    ranks (floored at req_tokens) so that both terms remain on the same
    scale regardless of absolute load levels.

    Requires a KV cache manager with enable_block_reuse=True.
    Falls back to load-based routing when no cache hits exist.
    """

    needs_prefix_matches: bool = True

    def __init__(
        self,
        dist: "Distributed",
        kv_cache_manager,
        has_seq_slot_headroom: bool = False,
        load_balance_weight: float = 1.0,
        match_rate_threshold: float = 0.1,
        fair_share_multiplier: float = 2.0,
        cold_start_warmup: bool = False,
        async_transfer_manager=None,
        account_for_in_transfer: bool = False,
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self.kv_cache_manager = kv_cache_manager
        self.load_balance_weight = load_balance_weight
        self.match_rate_threshold = match_rate_threshold
        self.fair_share_multiplier = fair_share_multiplier
        self._all_ranks_prefix_matches: List[Dict[int, int]] = []
        # Cold-start warmup: ranks not yet targeted through this router.
        # Empty set disables warmup; see ``route_requests``.
        self._pending_warmup_ranks: Set[int] = (
            set(range(self.dist.mapping.dp_size)) if cold_start_warmup else set()
        )
        # Requests still sending KV to GEN are invisible in active_requests;
        # when ``account_for_in_transfer`` is True, fold them back in via the
        # transfer manager (see create_rank_state). Disabled by default
        # because counting them inflates num_active_requests reported to the
        # inference loop, which then skips the idle-fetch wait and yields
        # empty fetch cycles.
        self.account_for_in_transfer = account_for_in_transfer
        self.async_transfer_manager = async_transfer_manager
        #: Intra-worker shared L1 (TRTLLM_KV_L1_PEER; set by the executor once every rank mapped the others' KV
        #: pools): a prefix cached on any rank of the worker is reachable from every rank, so every rank is scored
        #: with the worker-wide (max over ranks) match and the load term decides; among equal scores the rank with
        #: the least to copy (the donor itself first) wins. False: the scoring above, unchanged.
        self.peer_l1_scoring = False
        #: With it: reach(request item, worker-wide match, rank's own match) -> the match to score the rank with,
        #: the worker-wide one only when a peer load would be routed for it (`L1PeerService.reach`); None: always.
        self.peer_l1_reach = None
        #: With it: timer(phase, seconds, items) of the prefix probes and their allgather (`PeerStats.add_phase`).
        self.peer_l1_timer = None

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        # Remaining-to-compute tokens for a live request (net of KV cache
        # hits), matching the (req_tokens - match_len) scale used by
        # route_requests scoring.
        knobs = _ctx_route_knobs()

        def _active_tokens(req) -> int:
            if self.dist.has_cp_helix:
                return max(req.total_input_len_cp - req.cached_tokens, 0)
            if knobs.by_remaining:
                return _remaining_ctx_work(req, knobs.cost_k)
            return max(req.py_orig_prompt_len - req.cached_tokens, 0)

        num_active_tokens = sum(_active_tokens(req) for req in active_requests)
        n_active_for_state = len(active_requests)

        # Fold in requests mid KV-transfer to GEN; they are removed from
        # active_requests but still counted as per-rank load. Gated behind
        # ``account_for_in_transfer`` because the inflated active count
        # makes the inference loop's idle-fetch wait expire even when no
        # request is actually runnable, causing empty fetch cycles.
        if self.account_for_in_transfer and self.async_transfer_manager is not None:
            in_transfer = self.async_transfer_manager.requests_in_transfer()
            num_active_tokens += sum(_active_tokens(r) for r in in_transfer.values())
            n_active_for_state += len(in_transfer)

        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=n_active_for_state,
            num_active_tokens=num_active_tokens,
        )

    def gather_prefix_matches(
        self,
        new_requests: list[RequestQueueItem],
    ) -> None:
        """Probe local radix tree for each new request, allgather across ranks.

        Populates self._all_ranks_prefix_matches for use by route_requests.
        Must be called after new_requests are available and before route_requests.
        """
        timer = self.peer_l1_timer
        started = time.perf_counter() if timer is not None else 0.0
        local_matches: list[int] = []
        for index, req_item in enumerate(new_requests):
            req = req_item.request
            if req is None:
                local_matches.extend([req_item.id, 0])
                continue
            input_tokens = getattr(req, "input_token_ids", None) or []
            probe_tokens = input_tokens[:-1] if len(input_tokens) > 1 else []
            lora_config = getattr(req, "lora_config", None)
            lora_task_id = lora_config.task_id if lora_config is not None else None
            # cache_salt scopes block reuse on the backend; passing None for
            # non-salted requests is a no-op.
            cache_salt = getattr(req, "cache_salt", None)
            match_len = self.kv_cache_manager.probe_prefix_match_length(
                probe_tokens,
                lora_task_id,
                cache_salt=cache_salt,
            )
            local_matches.extend([req_item.id, match_len])

        probed = time.perf_counter() if timer is not None else 0.0
        all_data = self.dist.tp_allgather(local_matches)
        if timer is not None:
            timer("probe", probed - started, len(new_requests))
            timer("allgather", time.perf_counter() - probed)

        self._all_ranks_prefix_matches = []
        for rank_data in all_data:
            matches: Dict[int, int] = {}
            for i in range(0, len(rank_data), 2):
                matches[rank_data[i]] = rank_data[i + 1]
            self._all_ranks_prefix_matches.append(matches)

    def _score_rank(
        self,
        req_tokens: int,
        match_len: int,
        rank_active_tokens: float,
        load_denom: float,
    ) -> float:
        """Score a candidate rank for a request (lower is better).

        Args:
            req_tokens: Total input tokens of the request.
            match_len: Prefix match length on this rank's radix tree.
            rank_active_tokens: Active tokens currently on this rank.
            load_denom: Normalization denominator for the load term.

        Returns:
            Score combining cache miss cost and load penalty.
        """
        effective = req_tokens - match_len
        normalized_load = rank_active_tokens / load_denom * req_tokens
        return effective + self.load_balance_weight * normalized_load

    @staticmethod
    def _prefix_fingerprint(token_ids, num_tokens: int = 64) -> tuple:
        """Return a hashable fingerprint from the first num_tokens tokens.

        Requests sharing the same fingerprint likely belong to the same
        conversation / prefix group and benefit from being routed to the
        same rank.
        """
        if not token_ids:
            return ()
        return tuple(token_ids[:num_tokens])

    def _match_len(self, rank: int, req_id: int) -> int:
        matches = self._all_ranks_prefix_matches
        return matches[rank].get(req_id, 0) if rank < len(matches) else 0

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]
        all_ranks_num_active_tokens = [float(s.num_active_tokens) for s in all_rank_states]
        # Late binding (TLLM_ADP_CTX_LATE_BIND): new requests each rank may still take this round.
        room_left = list(rank_room) if rank_room is not None else None

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None or scheduling_params.attention_dp_rank is None:
                return True
            val = scheduling_params.attention_dp_relax
            return True if val is None else val

        sorted_requests = sorted(new_requests, key=get_relax_value)
        knobs = _ctx_route_knobs()
        cost_k = knobs.cost_k if knobs.by_remaining else 0

        # Strict ``attention_dp_rank`` is honoured first; relaxed requests
        # fall back to the smallest unwarmed rank until every rank has been
        # targeted, seeding the shared system prompt before scoring would
        # otherwise pin all traffic to the first warm rank.
        remaining_unscheduled = []
        for req_item in sorted_requests:
            scheduled = False
            target_dp_rank = None
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is not None:
                target_dp_rank = scheduling_params.attention_dp_rank
            if target_dp_rank is None and self._pending_warmup_ranks:
                # Smallest-first: deterministic across DP ranks.
                target_dp_rank = min(self._pending_warmup_ranks)
            if (
                target_dp_rank is not None
                and all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests
                and (room_left is None or room_left[target_dp_rank] > 0)
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                if room_left is not None:
                    room_left[target_dp_rank] -= 1
                # Keep token tally in sync with the soft-balancing phase.
                matched = self._match_len(target_dp_rank, req_item.id)
                effective = max(_num_input_tokens(req_item.request) - matched, 0)
                if knobs.cost_k and knobs.by_remaining:
                    effective = _ctx_work(effective, matched, knobs.cost_k)
                all_ranks_num_active_tokens[target_dp_rank] += effective
                scheduled = True
                all_ranks_new_requests[target_dp_rank].append(req_item)
                # Only mark a rank as warmed once a request actually landed
                # there; saturated picks stay pending for a later call.
                self._pending_warmup_ranks.discard(target_dp_rank)

            if not scheduled:
                remaining_unscheduled.append(req_item)

        # Group requests by prefix fingerprint so related turns of the same
        # conversation see each other's load-tracker updates; longer ISL
        # first within a group.
        def _sort_key(req_item):
            tokens = getattr(req_item.request, "input_token_ids", []) if req_item.request else []
            return (self._prefix_fingerprint(tokens), -len(tokens))

        remaining_unscheduled = sorted(remaining_unscheduled, key=_sort_key)

        # Loose cap at fair_share_multiplier * ceil(total / tp_size): safety
        # net against runaway concentration, still loose enough that cache
        # affinity wins in the common case.  Hard-cap additionally at
        # max_num_active_requests so the per-rank target never exceeds what
        # the rank can physically schedule (matches DefaultADPRouter).
        num_new_requests_all_ranks = len(remaining_unscheduled)
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            num_new_requests_all_ranks,
            tp_size,
            multiplier=self.fair_share_multiplier,
            hard_cap=max_num_active_requests,
        )
        eligible_ranks = [
            rank
            for rank in range(tp_size)
            if all_ranks_num_active_requests[rank] < expected_num_active_requests
            and (room_left is None or room_left[rank] > 0)
        ]

        # Opt-in per-round spreading of new requests and of their prefix claims (see _ctx_route_knobs).
        round_new = [0] * tp_size
        round_claim = [0] * tp_size
        count_cap = claim_cap = None
        if eligible_ranks and knobs.count_cap:
            count_cap = -(-len(remaining_unscheduled) // len(eligible_ranks))
        if eligible_ranks and knobs.claim_cap:
            total_claim = sum(
                max(self._match_len(r, item.id) for r in eligible_ranks) for item in remaining_unscheduled
            )
            claim_cap = -(-total_claim // len(eligible_ranks))
        block = getattr(self.kv_cache_manager, "tokens_per_block", 32) or 32

        for req_item in remaining_unscheduled:
            if not eligible_ranks:
                break

            req_tokens = _num_input_tokens(req_item.request)
            req_id = req_item.id

            # Shuffle eligible ranks per decision so score ties fall to a
            # uniform random pick instead of "lowest index wins" (which
            # starves high-index ranks during cold start).  Seed with
            # req_id so every TP rank produces the same permutation --
            # route_requests runs locally on every rank with no broadcast,
            # so divergence would deadlock the distributed protocol.
            iter_ranks = list(eligible_ranks)
            random.Random(req_id).shuffle(iter_ranks)
            if count_cap is not None:
                below = [r for r in iter_ranks if round_new[r] < count_cap]
                iter_ranks = below or iter_ranks  # every rank capped: the cap is lifted for this request
            best_rank = iter_ranks[0]
            best_score = float("inf")

            # Normalize per-rank active_tokens by the total load across
            # eligible ranks (floored to req_tokens to avoid ~0 division),
            # so the load penalty is scale-invariant.
            total_load = sum(all_ranks_num_active_tokens[r] for r in eligible_ranks)
            load_denom = max(total_load, float(req_tokens))

            # Per-rank prefix match lengths, reused by gate + scoring +
            # post-decision bookkeeping.
            match_lens = {r: self._match_len(r, req_id) for r in eligible_ranks}
            # The match each rank is scored with: its own, or under the shared L1 the
            # worker-wide one (any rank, eligible or not, can be the donor).
            score_lens = match_lens
            copy_tokens = None
            if self.peer_l1_scoring:
                worker_match = max(
                    (self._match_len(r, req_id) for r in range(len(self._all_ranks_prefix_matches))),
                    default=0,
                )
                reach = self.peer_l1_reach
                score_lens = {
                    r: max(match_lens[r], reach(req_item, worker_match, match_lens[r]) if reach else worker_match)
                    for r in eligible_ranks
                }
                copy_tokens = {r: score_lens[r] - match_lens[r] for r in eligible_ranks}

            # Cache-affinity gate: below the threshold, zero out match_len
            # so routing is driven purely by load.
            max_match_for_req = max(score_lens.values(), default=0)
            cache_affinity_active = (
                max_match_for_req / max(req_tokens, 1)
            ) > self.match_rate_threshold

            if cost_k:
                req_work = _ctx_work(req_tokens, 0, cost_k)
                load_denom = max(total_load, req_work)

            def _score(rank):
                match_len = score_lens[rank] if cache_affinity_active else 0
                if not cost_k:
                    return self._score_rank(req_tokens, match_len, all_ranks_num_active_tokens[rank], load_denom)
                work = _ctx_work(max(req_tokens - match_len, 0), match_len, cost_k)
                return work + self.load_balance_weight * all_ranks_num_active_tokens[rank] / load_denom * req_work

            def _key(rank, score):
                # Tie-break on active_tokens to spread traffic when scores
                # collide; cache-affinity wins are unaffected (lower score). Under
                # the shared L1, first on the tokens the rank would copy from a peer.
                if copy_tokens is None:
                    return (score, all_ranks_num_active_tokens[rank])
                return (score, copy_tokens[rank], all_ranks_num_active_tokens[rank])

            scores = {}
            for rank in iter_ranks:
                score = scores[rank] = _score(rank)
                if _key(rank, score) < _key(best_rank, best_score):
                    best_score = score
                    best_rank = rank

            if claim_cap is not None and round_claim[best_rank] + match_lens[best_rank] > claim_cap:
                floor = match_lens[best_rank] - block
                within = [
                    r for r in iter_ranks if match_lens[r] >= floor and round_claim[r] + match_lens[r] <= claim_cap
                ]
                if within:
                    best_rank = min(within, key=lambda r: (scores[r], all_ranks_num_active_tokens[r]))

            all_ranks_new_requests[best_rank].append(req_item)
            all_ranks_num_active_requests[best_rank] += 1
            round_new[best_rank] += 1
            round_claim[best_rank] += match_lens[best_rank]

            effective_added = max(req_tokens - score_lens[best_rank], 0)
            if cost_k:
                effective_added = _ctx_work(effective_added, score_lens[best_rank], cost_k)
            all_ranks_num_active_tokens[best_rank] += effective_added

            # Progressive eviction: rank leaves eligibility once it hits
            # the cap (or, under late binding, uses its room) for the rest of this batch.
            if room_left is not None:
                room_left[best_rank] -= 1
            if all_ranks_num_active_requests[best_rank] >= expected_num_active_requests or (
                room_left is not None and room_left[best_rank] <= 0
            ):
                eligible_ranks.remove(best_rank)

        logger.debug(
            f"[adp_router] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]}"
        )

        return all_ranks_new_requests, expected_num_active_requests


class ConversationAwareADPRouter(ADPRouter):
    """Pins each conversation to a single attention-DP rank: the first request
    of a conversation is placed by ``new_conv_placement`` (``round_robin`` by
    default, ``least_queued``, or ``least_tokens``), and every later request with
    the same ``conversation_id`` returns to that rank, keeping the conversation's
    KV-cache prefix on one rank. Requests without a ``conversation_id`` fall
    back to the same ``new_conv_placement`` policy.
    """

    # Default LRU cap on the conversation->rank map (entries are ~tens of
    # bytes each). Bounds memory on long-running servers as conversations churn.
    DEFAULT_MAX_SESSIONS = 1 << 16

    def __init__(
        self,
        dist: "Distributed",
        has_seq_slot_headroom: bool = False,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        fair_share_multiplier: float = 2.0,
        new_conv_placement: str = "round_robin",
    ):
        super().__init__(dist, has_seq_slot_headroom=has_seq_slot_headroom)
        self._conv_to_rank: "OrderedDict[str, int]" = OrderedDict()
        self._max_sessions = max(1, int(max_sessions))
        self._fair_share_multiplier = max(1.0, float(fair_share_multiplier))
        self._new_conv_placement = (
            new_conv_placement
            if new_conv_placement in ("round_robin", "least_queued", "least_tokens")
            else "round_robin"
        )
        self._round_robin_cursor = 0

    def create_rank_state(
        self,
        active_requests: list[LlmRequest],
        new_requests: list[RequestQueueItem],
    ) -> RankState:
        if self.dist.has_cp_helix:
            num_active_tokens = sum(req.total_input_len_cp for req in active_requests)
        else:
            num_active_tokens = sum(req.py_orig_prompt_len for req in active_requests)
        return RankState(
            rank=self.dist.tp_rank,
            num_active_requests=len(active_requests),
            num_active_tokens=num_active_tokens,
        )

    @staticmethod
    def _conversation_id(req_item) -> "str | None":
        # Read routing affinity before ExecutorRequest is merged into LlmRequest.
        req = req_item.request
        if req is None:
            return None
        scheduling_params = getattr(req, "py_scheduling_params", None)
        affinity_id = getattr(scheduling_params, "subagent_affinity_id", None)
        if affinity_id:
            return affinity_id
        conversation_params = req.py_conversation_params
        if conversation_params is None:
            return None
        return conversation_params.conversation_id

    def _record_target_rank(self, conv_id: str, rank: int) -> None:
        """Bind/refresh the rank a conversation is pinned to (LRU-touch + evict)."""
        self._conv_to_rank[conv_id] = rank
        self._conv_to_rank.move_to_end(conv_id)
        while len(self._conv_to_rank) > self._max_sessions:
            self._conv_to_rank.popitem(last=False)

    def _assign_new_conversation_explicit_dp_ranks(
        self,
        requests: List["RequestQueueItem"],
        all_ranks_new_requests: Dict[int, List["RequestQueueItem"]],
        all_ranks_num_active_requests: List[int],
        max_num_active_requests: int,
    ) -> List["RequestQueueItem"]:
        """Place explicit first turns and establish their affinity binding.

        Once a conversation is bound, its recorded rank takes precedence over
        later explicit rank hints. Requests whose explicit target is full remain
        eligible for the normal affinity/load-balanced path below.
        """
        remaining: List["RequestQueueItem"] = []
        for req_item in requests:
            conv_id = self._conversation_id(req_item)
            if conv_id is not None and conv_id in self._conv_to_rank:
                remaining.append(req_item)
                continue

            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            target_dp_rank = (
                scheduling_params.attention_dp_rank if scheduling_params is not None else None
            )
            if (
                target_dp_rank is not None
                and all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests
            ):
                all_ranks_num_active_requests[target_dp_rank] += 1
                all_ranks_new_requests[target_dp_rank].append(req_item)
                if conv_id is not None:
                    self._record_target_rank(conv_id, target_dp_rank)
            else:
                remaining.append(req_item)
        return remaining

    def route_requests(
        self,
        all_rank_states: list[RankState],
        new_requests: list[RequestQueueItem],
        max_num_active_requests: int,
        rank_room: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, List[RequestQueueItem]], int]:
        if rank_room is not None:
            raise ValueError(
                f"{CTX_LATE_BIND_ENV} is not supported with conversation-affinity routing (the executor turns it off)"
            )
        tp_size = len(all_rank_states)
        all_ranks_new_requests: Dict[int, List[RequestQueueItem]] = {
            s.rank: [] for s in all_rank_states
        }
        all_ranks_num_active_requests = [s.num_active_requests for s in all_rank_states]

        def get_relax_value(req_item):
            scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
            if scheduling_params is None:
                return True
            return scheduling_params.attention_dp_relax

        sorted_requests = sorted(new_requests, key=get_relax_value)

        # 1) Honour an explicit attention_dp_rank for a new conversation and
        #    record that placement. Existing conversations keep their binding.
        remaining_unscheduled = self._assign_new_conversation_explicit_dp_ranks(
            sorted_requests,
            all_ranks_new_requests,
            all_ranks_num_active_requests,
            max_num_active_requests,
        )

        # Only allgathered state and broadcast requests enter the estimate;
        # local KV statistics would make ranks disagree on placement.
        token_load: list[int] = []
        if self._new_conv_placement == "least_tokens":
            token_load = [0] * tp_size
            for state in all_rank_states:
                token_load[state.rank] = state.num_active_tokens + sum(
                    _num_input_tokens(item.request) for item in all_ranks_new_requests[state.rank]
                )

        # 2) Soft cap for spreading new conversations across ranks, clamped to
        #    per-rank slot capacity so no placement path can overfill a rank.
        #    Sticky returns gate on the hard cap and may still exceed this cap,
        #    so the returned value is re-bumped after the loop.
        expected_num_active_requests = self._expected_num_active_requests(
            all_ranks_num_active_requests,
            len(remaining_unscheduled),
            tp_size,
            multiplier=self._fair_share_multiplier,
            hard_cap=max_num_active_requests,
        )

        def _least_loaded(soft_cap: int) -> int:
            """Lowest-active rank under soft_cap (deterministic), else global min."""
            cands = [r for r in range(tp_size) if all_ranks_num_active_requests[r] < soft_cap]
            if not cands:
                cands = list(range(tp_size))
            return min(cands, key=lambda r: (all_ranks_num_active_requests[r], r))

        def _next_rr(soft_cap: int) -> int:
            """Round-robin to the next rank under soft_cap; advance the cursor."""
            for _ in range(tp_size):
                r = self._round_robin_cursor % tp_size
                self._round_robin_cursor = (self._round_robin_cursor + 1) % tp_size
                if all_ranks_num_active_requests[r] < soft_cap:
                    return r
            return _least_loaded(soft_cap)

        def _least_active_tokens(soft_cap: int) -> int:
            """Shared active prompt load plus this call's admissions."""
            cands = [r for r in range(tp_size) if all_ranks_num_active_requests[r] < soft_cap]
            rank = min(
                cands or range(tp_size),
                key=lambda r: (
                    token_load[r],
                    all_ranks_num_active_requests[r],
                    (r - self._round_robin_cursor) % tp_size,
                ),
            )
            self._round_robin_cursor = (rank + 1) % tp_size
            return rank

        for req_item in remaining_unscheduled:
            conv_id = self._conversation_id(req_item)
            rank = None

            if conv_id is not None and conv_id in self._conv_to_rank:
                target_rank = self._conv_to_rank[conv_id]
                # Sticky: return the conversation to its target rank while that
                # rank is under the HARD cap (max_num_active_requests), NOT the
                # soft fair-share `expected`. Stickiness wins over balance so a
                # conversation's KV prefix stays resident on one rank instead of
                # migrating when the rank gets moderately busy.
                if all_ranks_num_active_requests[target_rank] < max_num_active_requests:
                    rank = target_rank
                    self._record_target_rank(conv_id, target_rank)  # LRU touch
                # else: target saturated this batch -> fall through to overflow
                # WITHOUT rebinding, so the conversation returns next batch.

            if rank is None:
                # First turn of a new conversation, sticky-overflow, or no
                # conversation_id -> spread under the soft cap using the
                # configured count- or token-based placement strategy.
                if self._new_conv_placement == "least_tokens":
                    rank = _least_active_tokens(expected_num_active_requests)
                elif self._new_conv_placement == "least_queued":
                    rank = _least_loaded(expected_num_active_requests)
                else:
                    rank = _next_rr(expected_num_active_requests)
                if conv_id is not None and conv_id not in self._conv_to_rank:
                    # Bind this new conversation to its first-turn rank.
                    self._record_target_rank(conv_id, rank)

            all_ranks_new_requests[rank].append(req_item)
            all_ranks_num_active_requests[rank] += 1
            if self._new_conv_placement == "least_tokens":
                token_load[rank] += _num_input_tokens(req_item.request)

        # Sticky returns use the hard cap, so a rank may now exceed the pre-loop
        # soft `expected`. Re-bump so the returned value covers the actual
        # per-rank max -- _pad_attention_dp_dummy_request compares `expected`
        # against each rank's routable active count.
        expected_num_active_requests = max(
            expected_num_active_requests, max(all_ranks_num_active_requests)
        )

        logger.debug(
            f"[adp_router][conv] new_reqs_per_rank="
            f"{[len(all_ranks_new_requests[r]) for r in range(tp_size)]} "
            f"tracked_convs={len(self._conv_to_rank)}"
        )

        return all_ranks_new_requests, expected_num_active_requests
