# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DefaultADPRouter on a context server: the GLM-5.3 plain-router levers (2aa147c7aa + 54a2fa00c2) ported next to the
existing KVCacheAwareADPRouter knobs (V/oci1109/ROUND1.md B), and the KV-aware router's pool probe by request id (C).

TLLM_ADP_ROUTE_BY_REMAINING: a rank's load is the context work its bound requests still have; a new request counts
min(prompt, TLLM_ADP_ROUTE_NEW_REQ_TOKENS). TLLM_ADP_NEW_REQ_CAP_PER_RANK: at most ceil(new / open ranks) new requests per
rank per round while another open rank is below that, lifted once every open rank is capped. Default-off identity: with
the knobs unset the router decides exactly as bc6439c's over replayed random inputs. No GPU required.
"""

import hashlib
import importlib.util
import os
import random
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as router_module
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter, RankState

pytestmark = pytest.mark.cpu_only

KNOBS = ("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "TLLM_ADP_ROUTE_BY_REMAINING",
         "TLLM_ADP_ROUTE_COST_K", "TLLM_ADP_ROUTE_NEW_REQ_TOKENS",
         "TLLM_ADP_ROUTE_BY_HELD_KV")
# s8gb300 bc6439c's scheduler/adp_router.py (the base of s8gb300-sys), for the default-off identity test.
BASE_SHA256 = "7d9385efe260810e7205d79fe0eb40da716c82a1d09b04851c7bd4d99e7d0c08"
BASE_CANDIDATES = (
    os.environ.get("TLLM_TEST_BASE_ADP_ROUTER_SYS", ""),
    "/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027/_an/dep8_v2/oci1109/round1/"
    "adp_router_bc6439c.py",
)


@pytest.fixture(autouse=True)
def _knobs_off(monkeypatch):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)


def _dist(tp_size=4, rank=1):
    dist = MagicMock()
    dist.rank = rank
    dist.tp_rank = rank
    dist.tp_size = tp_size
    dist.has_cp_helix = False
    return dist


def _item(req_id, num_tokens):
    request = SimpleNamespace(num_input_tokens=num_tokens,
                              py_scheduling_params=SimpleNamespace(attention_dp_rank=None, attention_dp_relax=True))
    return SimpleNamespace(id=req_id, request=request)


def _bound(prompt, position=0, cached=0, state=LlmRequestState.CONTEXT_INIT):
    return SimpleNamespace(state=state, py_orig_prompt_len=prompt, context_current_position=position,
                           cached_tokens=cached)


def _states(active, tokens):
    return [RankState(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(len(active))]


def _route(router, states, items, cap=1000, room=None):
    assign, expected = router.route_requests(states, items, max_num_active_requests=cap, rank_room=room)
    return {it.id: rank for rank, lst in assign.items() for it in lst}, expected


def _per_rank(placement, tp_size=4):
    out = [0] * tp_size
    for rank in placement.values():
        out[rank] += 1
    return out


# ---- by remaining ----


def test_rank_state_counts_remaining_context_work(monkeypatch):
    active = [
        _bound(100_000, position=90_000),                      # 10k left
        _bound(50_000, cached=45_000),                         # 5k left (cached prefix)
        _bound(120_000, state=LlmRequestState.GENERATION_IN_PROGRESS),  # context done: 0
        _bound(80_000, state=LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS),  # sending its KV: 0
    ]
    assert DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens == 350_000  # prompts
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    assert DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens == 15_000
    monkeypatch.setenv("TLLM_ADP_ROUTE_COST_K", "100000")
    expected = int(router_module._ctx_work(10_000, 90_000, 100_000)) + int(router_module._ctx_work(5_000, 45_000, 100_000))
    assert DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens == expected


def test_a_rank_whose_requests_are_done_with_context_is_idle(monkeypatch):
    """Rank 0 holds a 120k prompt that finished its context; rank 1 still has 20k to compute. By prompt length the
    new request goes to rank 1, by remaining work to rank 0."""
    states = _states([1, 1], [120_000, 20_000])
    remaining = _states([1, 1], [0, 20_000])
    items = [_item(7, 60_000)]
    assert _route(DefaultADPRouter(_dist(2)), states, items)[0] == {7: 1}
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    assert _route(DefaultADPRouter(_dist(2)), remaining, items)[0] == {7: 0}


def test_a_new_request_counts_one_chunk(monkeypatch):
    """By remaining, two new requests of 200k and 6k each count min(prompt, 8192): they spread over two equal ranks
    by count, not 200k against 6k."""
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    router = DefaultADPRouter(_dist(2))
    assert router._new_request_tokens(_item(1, 200_000).request) == 8192
    assert router._new_request_tokens(_item(2, 6_000).request) == 6_000
    monkeypatch.setenv("TLLM_ADP_ROUTE_NEW_REQ_TOKENS", "4096")
    assert DefaultADPRouter(_dist(2))._new_request_tokens(_item(1, 200_000).request) == 4096
    # rank 0 carries 3k of remaining work: the 8192-token request goes to rank 1, the 6k one to rank 0.
    placed, _ = _route(DefaultADPRouter(_dist(2)), _states([0, 0], [3_000, 0]), [_item(1, 200_000), _item(2, 6_000)])
    assert placed == {1: 1, 2: 0}


def test_a_new_request_chunk_is_weighed_at_the_end_of_its_prompt(monkeypatch):
    """With TLLM_ADP_ROUTE_COST_K a new request's chunk sits at depth prompt - chunk (its prefix comes from the cache), so a
    deep continuation outweighs a fresh prompt of the same chunk; a prompt within one chunk keeps depth 0."""
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    monkeypatch.setenv("TLLM_ADP_ROUTE_COST_K", "92000")
    router = DefaultADPRouter(_dist(2))
    deep = router._new_request_tokens(_item(1, 500_000).request)
    assert deep == router_module._ctx_work(8192, 500_000 - 8192, 92000)
    assert router._new_request_tokens(_item(2, 6_000).request) == router_module._ctx_work(6_000, 0, 92000)
    assert router._new_request_tokens(_item(3, 8192).request) == router_module._ctx_work(8192, 0, 92000)
    assert deep > 6 * router._new_request_tokens(_item(4, 8192).request)
    # rank 0 has 30k of work, rank 1 none. Weighed: the deep chunk (~52k) takes rank 1, so the fresh 8k request goes to
    # rank 0 and the tiny one to rank 1. Unweighed (one chunk = 8192 tokens): deep and fresh both land on rank 1.
    items = [_item(5, 500_000), _item(6, 8_000), _item(7, 100)]
    placed, _ = _route(DefaultADPRouter(_dist(2)), _states([1, 0], [30_000, 0]), items)
    assert placed == {5: 1, 6: 0, 7: 1}
    monkeypatch.setenv("TLLM_ADP_ROUTE_COST_K", "0")
    placed, _ = _route(DefaultADPRouter(_dist(2)), _states([1, 0], [30_000, 0]), items)
    assert placed == {5: 1, 6: 1, 7: 0}


# ---- per-round new-request cap ----


def test_count_cap_spreads_a_round(monkeypatch):
    """Rank 0 is idle, the others carry 50k each: without the cap rank 0 takes what the fair-share bound allows."""
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    states = _states([0, 1, 1, 1], [0, 50_000, 50_000, 50_000])
    items = [_item(i, 20_000) for i in range(8)]
    base, _ = _route(DefaultADPRouter(_dist()), states, items)
    assert _per_rank(base)[0] > 2
    monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    capped, _ = _route(DefaultADPRouter(_dist()), states, items)
    assert _per_rank(capped) == [2, 2, 2, 2]


def test_count_cap_lifts_once_every_open_rank_is_capped(monkeypatch):
    """Late binding: rank 0 (3 active) has room for one new request, rank 1 for five; cap = ceil(4 / 2) = 2. Rank 1
    takes 2 and is capped, rank 0 takes 1 and is full, so the cap lifts and rank 1 takes the last one: nothing is left
    unplaced that the room allows."""
    monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    placed, _ = _route(DefaultADPRouter(_dist(2)), _states([3, 0], [0, 0]), [_item(i, 1000) for i in range(4)],
                       room=[1, 5])
    assert _per_rank(placed, 2) == [1, 3]


def test_late_binding_still_leaves_requests_unplaced_without_room(monkeypatch):
    monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    placed, _ = _route(DefaultADPRouter(_dist(2)), _states([0, 0], [0, 0]), [_item(i, 1000) for i in range(5)],
                       room=[1, 2])
    assert _per_rank(placed, 2) == [1, 2]


def test_placement_is_the_same_on_every_rank(monkeypatch):
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    rng = random.Random(3)
    for _ in range(50):
        tokens = [rng.randrange(0, 200_000) for _ in range(8)]
        active = [rng.randrange(0, 6) for _ in range(8)]
        items = [_item(i, rng.randrange(1, 300_000)) for i in range(rng.randrange(1, 20))]
        placements = {str(sorted(_route(DefaultADPRouter(_dist(8, rank)), _states(active, tokens), items)[0].items()))
                      for rank in range(8)}
        assert len(placements) == 1


# ---- engagement and inert knobs ----


def test_engagement_and_inert_knob_lines(monkeypatch):
    infos, warnings = [], []
    monkeypatch.setattr(router_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    monkeypatch.setattr(router_module.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))
    DefaultADPRouter(_dist(rank=0))
    assert infos == [] and warnings == []  # off: nothing
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    monkeypatch.setenv("TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "1")
    DefaultADPRouter(_dist(rank=1))
    assert infos == [] and warnings == []  # rank 0 only
    DefaultADPRouter(_dist(rank=0))
    (line,) = infos
    assert "route by remaining context work on" in line and "min(prompt, 8192)" in line
    assert "new-request cap per rank on" in line
    (warning,) = warnings
    assert "TLLM_ADP_NEW_CLAIM_CAP_PER_RANK set but without effect" in warning


# ---- default-off identity with the base router ----


def _load_base():
    for path in BASE_CANDIDATES:
        if path and os.path.exists(path):
            data = open(path, "rb").read()
            assert hashlib.sha256(data).hexdigest() == BASE_SHA256, path
            name = "tensorrt_llm._torch.pyexecutor.scheduler._sys_base_adp_router"
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("bc6439c adp_router.py not reachable")


def _outcome(router, states, items, cap, room):
    """The placement, or the exception type (both routers raise alike when the ranks cannot take the round)."""
    try:
        return _route(router, states, items, cap, room)
    except IndexError:
        return "IndexError"


def test_default_off_identity_with_the_base_router():
    base = _load_base()
    rng = random.Random(11)
    for trial in range(300):
        tp = rng.choice([2, 4, 8])
        tokens = [rng.randrange(0, 300_000) for _ in range(tp)]
        active = [rng.randrange(0, 6) for _ in range(tp)]
        items = [_item(i, rng.randrange(1, 300_000)) for i in range(rng.randrange(0, 24))]
        room = [rng.randrange(0, 4) for _ in range(tp)] if trial % 2 else None
        cap = rng.choice([6, 8, 1000])
        base_states = [base.RankState(rank=s.rank, num_active_requests=s.num_active_requests,
                                      num_active_tokens=s.num_active_tokens) for s in _states(active, tokens)]
        assert (_outcome(DefaultADPRouter(_dist(tp)), _states(active, tokens), items, cap, room)
                == _outcome(base.DefaultADPRouter(_dist(tp)), base_states, items, cap, room))
        bound = [_bound(rng.randrange(1, 200_000), position=rng.randrange(0, 100)) for _ in range(rng.randrange(0, 6))]
        assert (DefaultADPRouter(_dist(tp)).create_rank_state(bound, []).num_active_tokens
                == base.DefaultADPRouter(_dist(tp)).create_rank_state(bound, []).num_active_tokens)


# ---- generation server: rank load by held KV (TLLM_ADP_ROUTE_BY_HELD_KV) ----


def test_held_kv_rank_state_counts_prompt_plus_generated(monkeypatch):
    active = [SimpleNamespace(py_orig_prompt_len=100_000, max_beam_num_tokens=101_500, state=LlmRequestState.GENERATION_IN_PROGRESS),
              SimpleNamespace(py_orig_prompt_len=50_000, max_beam_num_tokens=50_200, state=LlmRequestState.GENERATION_IN_PROGRESS)]
    assert DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens == 150_000  # prompts (default)
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_HELD_KV", "1")
    assert DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens == 151_700


def test_held_kv_large_requests_go_by_kv(monkeypatch):
    """Two ranks, equal counts, rank 0 holds more KV; two large new requests: the KV term decides, the largest goes to the
    rank holding less, and the second goes to the other rank (KV balanced after the first)."""
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_HELD_KV", "1")
    states = _states([3, 3], [400_000, 300_000])
    placed, expected = _route(DefaultADPRouter(_dist(2)), states, [_item(0, 150_000), _item(1, 140_000)], cap=32)
    assert placed == {0: 1, 1: 0}
    assert expected >= 4


def test_held_kv_small_requests_follow_the_slot_term(monkeypatch):
    """Two ranks with equal counts whose KV is below what their used slots average (cap x mean KV): small requests are
    decided by the slot term and alternate, so neither rank keeps free slots for later (larger) arrivals. Least held KV
    first would give rank 0 the first six (300 k + 6 x 10 k = 360 k)."""
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_HELD_KV", "1")
    router = DefaultADPRouter(_dist(2))
    counts, held = [4, 4], [300_000, 360_000]
    for i in range(6):
        placed, _ = _route(router, _states(counts, held), [_item(i, 10_000)], cap=32)
        counts[placed[i]] += 1
        held[placed[i]] += 10_000
        assert abs(counts[0] - counts[1]) <= 1
    assert counts == [7, 7]


def test_held_kv_respects_the_cap_and_room_and_reports_the_padding_count(monkeypatch):
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_HELD_KV", "1")
    states = _states([4, 1, 1], [100, 900_000, 900_000])
    items = [_item(i, 1_000) for i in range(5)]
    placed, expected = _route(DefaultADPRouter(_dist(3)), states, items, cap=4)
    per = _per_rank(placed, 3)
    assert per[0] == 0 and sum(per) == 5 and max(c + p for c, p in zip([4, 1, 1], per)) <= 4
    assert expected >= 4
    placed, _ = _route(DefaultADPRouter(_dist(3)), _states([0, 0, 0], [0, 0, 0]), items, cap=8, room=[1, 0, 1])
    assert sorted(_per_rank(placed, 3)) == [0, 1, 1]  # late binding: two placed, the rest left out


def test_held_kv_replays_the_mgk32_fill_within_the_pool(monkeypatch):
    """The recorded mgK32 fill order (rounds; sizes grow over the fill) replayed through the router: no rank above 4.90 M tokens at
    32 per rank (round6/gen_place_replay.py: 4.54 M; step cost 5.36 M, logged overflow). Skipped without the record."""
    path = os.environ.get("TLLM_TEST_MGK32_PLACEMENT", "/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/"
                          "si_static_1027/_an/dep8_v2/oci1109/round6/data/mgK32_1740670_placement.txt")
    if not os.path.exists(path):
        pytest.skip("no mgK32 placement record")
    import re
    with open(path) as handle:
        rounds = [[int(x) for x in m.group(1).split(",") if x.strip()]
                  for m in (re.search(r"tokens \[([\d, ]*)\]", line) for line in handle) if m][1:]  # [0]: warm-up
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_HELD_KV", "1")
    router = DefaultADPRouter(_dist(8))
    counts, held, rid = [0] * 8, [0] * 8, 0
    for toks in rounds:
        items = [_item(rid + k, t) for k, t in enumerate(toks)]
        placed, _ = _route(router, _states(counts, held), items, cap=32)
        for it in items:
            counts[placed[it.id]] += 1
            held[placed[it.id]] += it.request.num_input_tokens
        rid += len(toks)
    assert counts == [32] * 8
    assert max(held) <= 4_900_000, held


def test_held_kv_yields_to_by_remaining(monkeypatch):
    """On a context server (by remaining) a stray TLLM_ADP_ROUTE_BY_HELD_KV does not change the rank loads."""
    active = [_bound(100_000, position=90_000)]
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
    base = DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens
    monkeypatch.setenv("TLLM_ADP_ROUTE_BY_HELD_KV", "1")
    assert DefaultADPRouter(_dist()).create_rank_state(active, []).num_active_tokens == base == 10_000
