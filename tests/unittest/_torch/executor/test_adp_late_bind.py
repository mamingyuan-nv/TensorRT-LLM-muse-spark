# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for fair queueing of context admission: late binding (TLLM_ADP_CTX_LATE_BIND=<U>, default off).

A new request stays in the waiting queue every rank shares until a rank holding fewer than U unstarted context
requests can take it. Covered here (router side, no GPU): the rank-state field is exchanged only with the knob on and
round-trips; the room per rank; unstarted counting; both routers never place more than a rank's room, leave the rest
unplaced in queue order, and pick among the ranks with room exactly as without the knob; conversation-affinity
routing refuses a room; and default-off identity: with the knob unset, and with a room that never binds, the
KV-cache-aware and default routers make the same decisions as s8qa4 1869a3b's adp_router.py over replayed random inputs.
The scheduler-side replay of the pinned-rank tail is test_scheduler_v2_late_bind.py.
"""

import hashlib
import importlib.util
import os
import random
import sys
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as ar
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ConversationAwareADPRouter,
    DefaultADPRouter,
    KVCacheAwareADPRouter,
    RankIterStatsPayload,
    RankState,
)

pytestmark = pytest.mark.cpu_only

KNOB = "TLLM_ADP_CTX_LATE_BIND"
OTHER_KNOBS = ("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "TLLM_ADP_ROUTE_BY_REMAINING",
               "TLLM_ADP_ROUTE_COST_K")
# s8qa4 1869a3b's scheduler/adp_router.py (the base of branch s8fq), for the default-off identity tests.
BASE_SHA256 = "e5fd6e20d3da92f285f2da23fff9bee701168bbb458feb9d8d1a62a216df0acc"
BASE_CANDIDATES = (
    os.environ.get("TLLM_TEST_BASE_ADP_ROUTER_S8QA4", ""),
    "/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027/_an/dep8_v2/e2e_agentx/fq/rt/adp_router_s8qa4_1869a3b.py",
)


@pytest.fixture(autouse=True)
def _knobs_off(monkeypatch):
    for k in (KNOB,) + OTHER_KNOBS:
        monkeypatch.delenv(k, raising=False)


def _load_base():
    for path in BASE_CANDIDATES:
        if path and os.path.exists(path):
            data = open(path, "rb").read()
            assert hashlib.sha256(data).hexdigest() == BASE_SHA256, path
            name = "tensorrt_llm._torch.pyexecutor.scheduler._fq_base_adp_router"
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("s8qa4 1869a3b adp_router.py not reachable")


class _MockRequest(MagicMock):
    @property
    def num_input_tokens(self):
        return len(self.input_token_ids)


def _dist(tp_size=4):
    dist = MagicMock()
    dist.tp_rank = 0
    dist.rank = 0
    dist.tp_size = tp_size
    dist.has_cp_helix = False
    dist.mapping.dp_size = tp_size
    dist.tp_allgather = lambda data: [list(data) for _ in range(tp_size)]
    return dist


def _item(req_id, num_tokens):
    item = MagicMock()
    item.id = req_id
    item.child_req_ids = None
    sp = MagicMock()
    sp.attention_dp_rank = None
    sp.attention_dp_relax = True
    item.request = _MockRequest()
    item.request.py_scheduling_params = sp
    item.request.input_token_ids = range(num_tokens)
    item.request.py_orig_prompt_len = num_tokens
    return item


def _kv_router(mod=None, tp_size=4):
    cls = mod.KVCacheAwareADPRouter if mod is not None else KVCacheAwareADPRouter
    manager = MagicMock()
    manager.tokens_per_block = 32
    return cls(dist=_dist(tp_size), kv_cache_manager=manager)


def _default_router(mod=None, tp_size=4):
    cls = mod.DefaultADPRouter if mod is not None else DefaultADPRouter
    return cls(dist=_dist(tp_size))


def _states(active, tokens, cls=RankState, unstarted=None):
    states = [cls(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(len(active))]
    for r, n in enumerate(unstarted or []):
        states[r].num_unstarted_ctx = n
    return states


def _route(router, states, items, matches=None, cap=1000, room=None):
    if matches is not None:
        router._all_ranks_prefix_matches = matches
    kwargs = {} if room is None else {"rank_room": room}
    assign, expected = router.route_requests(states, items, max_num_active_requests=cap, **kwargs)
    return {it.id: rank for rank, lst in assign.items() for it in lst}, assign, expected


def _per_rank(pos, tp_size=4):
    out = [0] * tp_size
    for r in pos.values():
        out[r] += 1
    return out


def _ctx(first=True, state=LlmRequestState.CONTEXT_INIT):
    return Mock(state=state, is_first_context_chunk=first, py_orig_prompt_len=1000, cached_tokens=0,
                context_current_position=0)


class TestKnobAndRankState:
    def test_knob_parsing(self, monkeypatch):
        assert ar.ctx_late_bind_slots() == 0
        monkeypatch.setenv(KNOB, "4")
        assert ar.ctx_late_bind_slots() == 4
        monkeypatch.setenv(KNOB, "")
        assert ar.ctx_late_bind_slots() == 0
        monkeypatch.setenv(KNOB, "four")
        with pytest.raises(ValueError, match=KNOB):
            ar.ctx_late_bind_slots()

    def test_payload_unchanged_with_the_knob_off(self):
        state = RankState(rank=3, num_active_requests=5, num_active_tokens=700, num_retiring_requests=1)
        state.num_unstarted_ctx = 9  # not exchanged while the knob is off
        payload = state.serialize()
        assert payload[:4] == [3, 5, 700, 1] and len(payload) == 4 + len(RankIterStatsPayload().serialize())
        back = RankState.deserialize(payload)
        assert back.num_unstarted_ctx == 0 and back.num_active_tokens == 700

    def test_unstarted_count_round_trips_with_the_knob_on(self, monkeypatch):
        monkeypatch.setenv(KNOB, "2")
        state = RankState(rank=1, num_active_requests=4, num_active_tokens=9, num_retiring_requests=0)
        state.num_unstarted_ctx = 3
        state.iter_stats = RankIterStatsPayload(has_iter_stats=1, iter_stats_iter=7, num_context_requests=2)
        payload = state.serialize()
        assert payload[:5] == [1, 4, 9, 0, 3]
        back = RankState.deserialize(payload)
        assert (back.rank, back.num_active_requests, back.num_active_tokens, back.num_unstarted_ctx) == (1, 4, 9, 3)
        assert back.iter_stats.iter_stats_iter == 7 and back.iter_stats.num_context_requests == 2
        with pytest.raises(ValueError, match="num_unstarted_ctx"):
            RankState.deserialize([1, 4, 9, 0])

    def test_gather_counts_unstarted_contexts_only_with_the_knob_on(self, monkeypatch):
        reqs = [
            _ctx(),  # queued first chunk
            _ctx(),  # held / parked first chunk: still unstarted
            _ctx(first=False),  # started (a chunk ran)
            _ctx(first=False, state=LlmRequestState.GENERATION_IN_PROGRESS),
        ]
        router = _default_router()
        assert router.gather_all_rank_states(reqs)[0].num_unstarted_ctx == 0
        monkeypatch.setenv(KNOB, "4")
        states = router.gather_all_rank_states(reqs)
        assert [s.num_unstarted_ctx for s in states] == [2] * 4
        assert ar.late_bind_room(states, 4) == [2] * 4
        assert ar.late_bind_room(states, 1) == [0] * 4

    def test_a_request_parked_on_an_async_prefix_load_counts_against_the_room(self, monkeypatch):
        # KvCacheConnectorManager parks an async prefix load in DISAGG_GENERATION_TRANS_IN_PROGRESS until it lands
        # (AUDIT_L2 BUG-LOW-1): without counting it, a rank with U parked loads reports 0 and is bound U more.
        parked = [_ctx(state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS) for _ in range(3)]
        assert all(ar.is_unstarted_context(r) for r in parked)
        monkeypatch.setenv(KNOB, "5")
        states = _default_router().gather_all_rank_states(parked + [_ctx(), _ctx(first=False)])
        assert [s.num_unstarted_ctx for s in states] == [4] * 4  # every rank gets the same allgathered count
        assert ar.late_bind_room(states, 5) == [1] * 4

    def test_a_bind_time_prefetch_holds_its_late_binding_slot(self):
        # Scheduler TRTLLM_SCHED_BIND_PREFETCH: a request whose prefix load started at bind time (py_bind_prefetch)
        # keeps its late-binding slot while parked and once landed (it takes no started-context slot instead).
        parked = _ctx(state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
        landed = _ctx()
        for r in (parked, landed):
            r.py_bind_prefetch = True
            assert ar.is_unstarted_context(r)

    def test_unplaced_keeps_queue_order(self):
        items = [_item(i, 10) for i in range(5)]
        placement = {0: [items[3]], 1: [items[0]], 2: []}
        assert [it.id for it in ar.unplaced_requests(items, placement)] == [1, 2, 4]


class TestKVCacheAwareRoom:
    def test_never_exceeds_a_ranks_room_and_leaves_the_rest_unplaced(self):
        items = [_item(i, 5_000) for i in range(6)]
        pos, assign, _ = _route(_kv_router(), _states([0, 0, 0, 0], [0, 0, 0, 0]), items, [{}] * 4,
                                room=[0, 2, 1, 0])
        assert _per_rank(pos) == [0, 2, 1, 0]
        left = ar.unplaced_requests(items, assign)
        assert len(left) == 3 and [it.id for it in left] == sorted(it.id for it in left)

    def test_the_loaded_rank_without_room_gets_nothing_under_the_count_cap(self, monkeypatch):
        # The pinned-rank tail: rank 0 runs a deep prefill and holds one unstarted request; with the per-round count
        # cap a burst of 4 still puts one on it. With room 0 there, it does not.
        monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
        items = [_item(i, 3_000) for i in range(4)]
        states = _states([2, 0, 0, 0], [200_000, 0, 0, 0])
        pinned, _, _ = _route(_kv_router(), states, items, [{}] * 4)
        assert _per_rank(pinned) == [1, 1, 1, 1]
        pos, assign, _ = _route(_kv_router(), _states([2, 0, 0, 0], [200_000, 0, 0, 0]), items, [{}] * 4,
                                room=[0, 1, 1, 1])
        assert _per_rank(pos) == [0, 1, 1, 1] and len(ar.unplaced_requests(items, assign)) == 1

    def test_choice_among_ranks_with_room_is_the_routers_own(self):
        # Rank 2 holds the request's prefix; with room there it wins exactly as without a room.
        items = [_item(0, 100_000)]
        matches = [{}, {}, {0: 90_000}, {}]
        free, _, _ = _route(_kv_router(), _states([1] * 4, [10_000] * 4), items, matches)
        roomy, _, _ = _route(_kv_router(), _states([1] * 4, [10_000] * 4), items, matches, room=[1, 1, 1, 1])
        assert free == roomy == {0: 2}
        moved, _, _ = _route(_kv_router(), _states([1] * 4, [10_000] * 4), items, matches, room=[1, 1, 0, 1])
        assert moved[0] != 2

    def test_explicit_rank_respects_the_room(self):
        item = _item(0, 1_000)
        item.request.py_scheduling_params.attention_dp_rank = 1
        item.request.py_scheduling_params.attention_dp_relax = False
        pos, _, _ = _route(_kv_router(), _states([0] * 4, [0] * 4), [item], [{}] * 4, room=[1, 0, 1, 1])
        assert pos[0] != 1
        pos, _, _ = _route(_kv_router(), _states([0] * 4, [0] * 4), [item], [{}] * 4, room=[0, 1, 0, 0])
        assert pos == {0: 1}


class TestDefaultRouterRoom:
    def test_room_limits_and_no_crash_when_every_room_is_used(self):
        items = [_item(i, 1_000 * (i + 1)) for i in range(7)]
        pos, assign, expected = _route(_default_router(), _states([0, 3, 0, 1], [0, 9_000, 0, 500]), items,
                                       room=[1, 0, 2, 1])
        assert _per_rank(pos) == [1, 0, 2, 1]
        assert len(ar.unplaced_requests(items, assign)) == 3
        assert expected >= max(c + n for c, n in zip([0, 3, 0, 1], _per_rank(pos)))

    def test_zero_room_everywhere_places_nothing(self):
        items = [_item(i, 100) for i in range(3)]
        pos, assign, _ = _route(_default_router(), _states([0] * 4, [0] * 4), items, room=[0, 0, 0, 0])
        assert pos == {} and len(ar.unplaced_requests(items, assign)) == 3


def test_conversation_affinity_refuses_a_room():
    router = ConversationAwareADPRouter(dist=_dist(), max_sessions=8, fair_share_multiplier=2.0,
                                        new_conv_placement="least_tokens")
    with pytest.raises(ValueError, match=KNOB):
        router.route_requests(_states([0] * 4, [0] * 4), [_item(0, 10)], 8, rank_room=[1, 1, 1, 1])


class TestDefaultOffIdentity:
    """Unset knob, and a room that never binds (each rank's room >= the round's requests): s8qa4's decisions."""

    @staticmethod
    def _rounds(seed, tp=8):
        rng = random.Random(seed)
        req_id = 0
        for _ in range(60):
            active = [rng.randint(0, 40) for _ in range(tp)]
            tokens = [rng.randint(0, 2_000_000) for _ in range(tp)]
            n = rng.randint(0, 12)
            items = [_item(req_id + i, rng.randint(50, 300_000)) for i in range(n)]
            req_id += n
            matches = [{it.id: rng.choice([0, 0, rng.randint(0, 250_000)]) for it in items} for _ in range(tp)]
            yield active, tokens, items, matches, rng.choice([32, 128]), n

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    @pytest.mark.parametrize("knobs", [(), ("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "TLLM_ADP_NEW_CLAIM_CAP_PER_RANK")])
    def test_kv_aware_identical_to_the_base_router(self, seed, knobs, monkeypatch):
        B = _load_base()
        for k in knobs:
            monkeypatch.setenv(k, "1")
        new, old, roomy = _kv_router(tp_size=8), _kv_router(B, tp_size=8), _kv_router(tp_size=8)
        for active, tokens, items, matches, cap, n in self._rounds(seed):
            a = _route(new, _states(active, tokens), items, matches, cap)[0]
            b = _route(old, _states(active, tokens, B.RankState), items, matches, cap)[0]
            c = _route(roomy, _states(active, tokens), items, matches, cap, room=[n] * 8)[0]
            assert a == b == c

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_default_identical_to_the_base_router(self, seed):
        B = _load_base()
        new, old, roomy = _default_router(tp_size=8), _default_router(B, tp_size=8), _default_router(tp_size=8)
        for active, tokens, items, _, cap, n in self._rounds(seed):
            a = _route(new, _states(active, tokens), items, None, cap)[1]
            b = _route(old, _states(active, tokens, B.RankState), items, None, cap)[1]
            c = _route(roomy, _states(active, tokens), items, None, cap, room=[n] * 8)[1]
            ids = lambda assign: {r: [it.id for it in lst] for r, lst in assign.items()}  # noqa: E731
            assert ids(a) == ids(b) == ids(c)

    def test_rank_state_payload_identical_to_the_base(self):
        B = _load_base()
        reqs = [_ctx(), _ctx(first=False)]
        new = _default_router(tp_size=2).gather_all_rank_states(reqs)
        old = _default_router(B, tp_size=2).gather_all_rank_states(reqs)
        assert [s.serialize() for s in new] == [s.serialize() for s in old]
