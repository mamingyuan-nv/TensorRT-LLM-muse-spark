# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for KVCacheAwareADPRouter's opt-in context-server knobs (ctx-efficiency P12/R8, branch s8cert).

TLLM_ADP_NEW_REQ_CAP_PER_RANK (per-round new-request cap), TLLM_ADP_NEW_CLAIM_CAP_PER_RANK (per-round matched-prefix claim
spreading among reuse-equivalent ranks), TLLM_ADP_ROUTE_BY_REMAINING and TLLM_ADP_ROUTE_COST_K (rank load by remaining
context work, optionally depth-weighted). Covered: the count cap spreads a round's new requests and lifts when every rank is
capped; the claim cap spreads equal-match (pool-like) claims, never moves a request off the only rank holding its prefix,
and lifts when no reuse-equivalent rank fits; remaining-work and cost-weighted rank states; determinism; and default-off
identity: with every knob unset the router makes the same decisions as s8main 512c88c's adp_router.py over replayed random inputs.
No GPU required.
"""

import hashlib
import importlib.util
import os
import random
import sys
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import KVCacheAwareADPRouter, RankState

pytestmark = pytest.mark.cpu_only

KNOBS = ("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "TLLM_ADP_ROUTE_BY_REMAINING",
         "TLLM_ADP_ROUTE_COST_K")
# s8main 512c88c's scheduler/adp_router.py (the base of branch s8certm), for the default-off identity test.
BASE_SHA256 = "ec66cc75470042774fd2efa222de56e05a0e7969b68c4c710d20c1c2ea8c136f"
BASE_CANDIDATES = (
    os.environ.get("TLLM_TEST_BASE_ADP_ROUTER", ""),
    "/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027/_an/dep8_v2/ctxeff/rt/adp_router_s8main_512c88c.py",
)


@pytest.fixture(autouse=True)
def _knobs_off(monkeypatch):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)


def _load_base():
    for path in BASE_CANDIDATES:
        if path and os.path.exists(path):
            data = open(path, "rb").read()
            assert hashlib.sha256(data).hexdigest() == BASE_SHA256, path
            name = "tensorrt_llm._torch.pyexecutor.scheduler._ctxeff_base_adp_router"
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("s8main 512c88c adp_router.py not reachable")


class _MockRequest(MagicMock):
    @property
    def num_input_tokens(self):
        return len(self.input_token_ids)


def _mock_dist(tp_size=4):
    dist = MagicMock()
    dist.tp_rank = 0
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


def _router(mod=None, tp_size=4):
    cls = (mod.KVCacheAwareADPRouter if mod is not None else KVCacheAwareADPRouter)
    manager = MagicMock()
    manager.tokens_per_block = 32
    return cls(dist=_mock_dist(tp_size), kv_cache_manager=manager)


def _states(active, tokens, cls=RankState):
    return [cls(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(len(active))]


def _route(router, states, items, matches, cap=1000):
    router._all_ranks_prefix_matches = matches
    assign, _ = router.route_requests(states, items, max_num_active_requests=cap)
    return {it.id: rank for rank, lst in assign.items() for it in lst}


def _per_rank(pos, tp_size=4):
    out = [0] * tp_size
    for r in pos.values():
        out[r] += 1
    return out


class TestCountCap:
    def test_spreads_a_rounds_new_requests(self, monkeypatch):
        # Rank 0 holds every prefix and is idle: without the cap it takes the round (up to the fair-share bound).
        items = [_item(i, 20_000) for i in range(8)]
        matches = [{i: 19_000 for i in range(8)}] + [{} for _ in range(3)]
        base = _route(_router(), _states([0, 4, 4, 4], [0, 50_000, 50_000, 50_000]), items, matches)
        assert _per_rank(base)[0] > 2
        monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
        capped = _route(_router(), _states([0, 4, 4, 4], [0, 50_000, 50_000, 50_000]), items, matches)
        assert max(_per_rank(capped)) == 2  # ceil(8 / 4)

    def test_lifts_when_every_rank_is_capped(self, monkeypatch):
        monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
        items = [_item(i, 1_000) for i in range(5)]
        pos = _route(_router(tp_size=2), _states([0, 0], [0, 0]), items, [{}, {}])
        assert len(pos) == 5 and sorted(_per_rank(pos, 2)) == [2, 3]


class TestClaimCap:
    def test_spreads_equal_match_claims(self, monkeypatch):
        # Pool-like: every rank can serve each request's 100k prefix. Rank 0 is the least loaded, so all four stack there.
        items = [_item(i, 110_000) for i in range(4)]
        matches = [{i: 100_000 for i in range(4)} for _ in range(4)]
        states = _states([2, 2, 2, 2], [0, 400_000, 400_000, 400_000])
        base = _route(_router(), states, items, matches)
        assert _per_rank(base)[0] >= 3
        monkeypatch.setenv("TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "1")
        spread = _route(_router(), _states([2, 2, 2, 2], [0, 400_000, 400_000, 400_000]), items, matches)
        assert _per_rank(spread) == [1, 1, 1, 1]

    def test_never_moves_a_request_off_the_only_rank_with_its_prefix(self, monkeypatch):
        monkeypatch.setenv("TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "1")
        # Two deep requests whose prefixes live only on rank 2: the cap (ceil(200k / 4) = 50k) is exceeded, but no other
        # rank's match is within a block of rank 2's, so both stay on rank 2.
        items = [_item(0, 105_000), _item(1, 105_000)]
        matches = [{}, {}, {0: 100_000, 1: 100_000}, {}]
        pos = _route(_router(), _states([1, 1, 1, 1], [10_000] * 4), items, matches)
        assert pos == {0: 2, 1: 2}

    def test_is_deterministic(self, monkeypatch):
        monkeypatch.setenv("TLLM_ADP_NEW_CLAIM_CAP_PER_RANK", "1")
        monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
        rng = random.Random(5)
        items = [_item(i, rng.randint(1_000, 300_000)) for i in range(12)]
        matches = [{i: rng.randint(0, 200_000) for i in range(12)} for _ in range(8)]
        a = _route(_router(tp_size=8), _states([3] * 8, [rng.randint(0, 10**6) for _ in range(8)]), items, matches)
        rng = random.Random(5)
        items2 = [_item(i, rng.randint(1_000, 300_000)) for i in range(12)]
        matches2 = [{i: rng.randint(0, 200_000) for i in range(12)} for _ in range(8)]
        b = _route(_router(tp_size=8), _states([3] * 8, [rng.randint(0, 10**6) for _ in range(8)]), items2, matches2)
        assert a == b


class TestRemainingWork:
    @staticmethod
    def _req(state, prompt, pos, cached):
        return Mock(state=state, py_orig_prompt_len=prompt, context_current_position=pos, cached_tokens=cached)

    def test_rank_state_counts_remaining_context(self, monkeypatch):
        reqs = [
            self._req(LlmRequestState.CONTEXT_INIT, 100_000, 60_000, 40_000),  # 40k left
            self._req(LlmRequestState.CONTEXT_INIT, 50_000, 0, 30_000),  # 20k left past the cached prefix
            self._req(LlmRequestState.GENERATION_IN_PROGRESS, 80_000, 80_000, 0),  # done with context
        ]
        router = _router()
        assert router.create_rank_state(reqs, []).num_active_tokens == 60_000 + 20_000 + 80_000  # off: prompt - cached
        monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
        assert router.create_rank_state(reqs, []).num_active_tokens == 40_000 + 20_000
        monkeypatch.setenv("TLLM_ADP_ROUTE_COST_K", "100000")
        # 40k at depth 60k: 40k x (100k + 60k + 20k) / 100k = 72k; 20k at depth 30k: 20k x (100k + 30k + 10k) / 100k = 28k
        assert router.create_rank_state(reqs, []).num_active_tokens == 72_000 + 28_000

    def test_cost_form_prefers_the_rank_with_less_depth_weighted_work(self, monkeypatch):
        monkeypatch.setenv("TLLM_ADP_ROUTE_BY_REMAINING", "1")
        monkeypatch.setenv("TLLM_ADP_ROUTE_COST_K", "100000")
        # Rank 0 has the 90k match, rank 1 none: the cost of computing the 100k prefix at depth dominates, so rank 0 wins.
        pos = _route(_router(tp_size=2), _states([1, 1], [50_000, 40_000]), [_item(0, 100_000)], [{0: 90_000}, {}])
        assert pos == {0: 0}


class TestDefaultOffIdentity:
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_identical_to_the_base_router(self, seed):
        B = _load_base()
        rng = random.Random(seed)
        new_router, old_router = _router(tp_size=8), _router(B, tp_size=8)
        req_id = 0
        for _ in range(60):
            active = [rng.randint(0, 40) for _ in range(8)]
            tokens = [rng.randint(0, 2_000_000) for _ in range(8)]
            items = [_item(req_id + i, rng.randint(50, 300_000)) for i in range(rng.randint(0, 12))]
            req_id += len(items)
            matches = [{it.id: rng.choice([0, 0, rng.randint(0, 250_000)]) for it in items} for _ in range(8)]
            cap = rng.choice([32, 128])
            a = _route(new_router, _states(active, tokens), items, matches, cap)
            b = _route(old_router, _states(active, tokens, B.RankState), items, matches, cap)
            assert a == b
        reqs = [Mock(py_orig_prompt_len=100, cached_tokens=60), Mock(py_orig_prompt_len=7, cached_tokens=0)]
        assert new_router.create_rank_state(reqs, []).num_active_tokens == old_router.create_rank_state(reqs, []).num_active_tokens
