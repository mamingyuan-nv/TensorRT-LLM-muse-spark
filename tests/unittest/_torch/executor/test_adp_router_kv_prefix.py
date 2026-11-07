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
"""Mock unit tests for the default-off ``kv_prefix`` placement of ConversationAwareADPRouter.

kv_prefix places a request whose conversation is not pinned yet on the rank holding its longest usable cached prefix
(KVCacheAwareADPRouter's score, soft cap and match gate); pinned conversations route as before. Covered: placement on
the matching rank and binding there; the soft cap moving it off a saturated holder, and load outweighing a weak match;
the match gate falling back to load; pinned requests never probed (symmetric allgather); fallback without block reuse;
config plumbing; determinism across ranks; and default-off identity: with any other placement the edited router makes
the same decisions as the image's adp_router.py over replayed random router inputs. No GPU required.
"""

import hashlib
import importlib.util
import os
import random
import sys
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ADPRouter,
    ConversationAwareADPRouter,
    DefaultADPRouter,
    RankState,
)
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

pytestmark = pytest.mark.cpu_only

# The image's scheduler/adp_router.py (fc6d7acc84), for the default-off identity test.
PRISTINE_SHA256 = "f5fbe6029c2cc47c6b84b3a37afb65d9112216eda3f4d8512bff9b634a5fb470"
PRISTINE_CANDIDATES = (
    os.environ.get("TLLM_TEST_PRISTINE_ADP_ROUTER", ""),
    "/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027/_an/dep8_r1/tooling/pristine_src/"
    "source/TensorRT-LLM/tensorrt_llm/_torch/pyexecutor/scheduler/adp_router.py",
)


class _MockRequest(MagicMock):
    @property
    def num_input_tokens(self):
        return len(self.input_token_ids)


def _mock_dist(tp_rank=0, tp_size=1):
    dist = MagicMock()
    dist.tp_rank = tp_rank
    dist.tp_size = tp_size
    dist.has_cp_helix = False
    dist.tp_allgather = lambda data: [list(data) for _ in range(tp_size)]
    return dist


def _item(req_id, conversation_id, num_tokens=10):
    item = MagicMock()
    item.id = req_id
    item.child_req_ids = None
    sp = MagicMock()
    sp.attention_dp_rank = None
    sp.attention_dp_relax = True
    sp.subagent_affinity_id = None
    item.request = _MockRequest()
    item.request.py_scheduling_params = sp
    item.request.py_conversation_params = (
        None if conversation_id is None else ConversationParams(conversation_id=conversation_id)
    )
    # A range, not a list: only its length and leading slice are read, and the replay tests build
    # hundreds of requests of up to 300k tokens.
    item.request.input_token_ids = range(num_tokens)
    item.request.py_orig_prompt_len = num_tokens
    item.request.lora_config = None
    item.request.cache_salt = None
    return item


def _kv_manager(block_reuse=True):
    m = MagicMock()
    m.enable_block_reuse = block_reuse
    return m


def _kvp_router(tp_size=4, lbw=1.0, threshold=0.1, multiplier=2.0, manager=None):
    return ConversationAwareADPRouter(
        dist=_mock_dist(tp_size=tp_size),
        fair_share_multiplier=multiplier,
        new_conv_placement="kv_prefix",
        kv_cache_manager=manager if manager is not None else _kv_manager(),
        load_balance_weight=lbw,
        match_rate_threshold=threshold,
    )


def _states(active, tokens):
    return [
        RankState(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(len(active))
    ]


def _route(router, states, items, cap=1000):
    assign, expected = router.route_requests(states, items, max_num_active_requests=cap)
    pos = {it.id: rank for rank, lst in assign.items() for it in lst}
    return pos, expected


def _matches(tp_size, req_id, per_rank):
    return [{req_id: per_rank[r]} for r in range(tp_size)]


class TestKvPrefixPlacement:
    def test_places_on_matching_rank_and_binds(self):
        """A 9k usable match on rank 3 beats load: the sibling lands on rank 3 and the conversation binds there."""
        router = _kvp_router()
        req = _item(7, "sibling-2", num_tokens=17600)
        router._all_ranks_prefix_matches = _matches(4, 7, [128, 128, 128, 9000])
        pos, _ = _route(router, _states([1, 1, 1, 2], [1000, 1000, 1000, 4000]), [req])
        assert pos[7] == 3
        assert router._conv_to_rank["sibling-2"] == 3
        # Its next turn is sticky (no probe needed): returns to rank 3 under the hard cap.
        pos2, _ = _route(router, _states([1, 1, 1, 9], [0, 0, 0, 90000]), [_item(8, "sibling-2", num_tokens=20000)])
        assert pos2[8] == 3

    def test_soft_cap_moves_off_the_holder_and_load_can_outweigh(self):
        """Rank 3 holds the prefix but is at the soft cap -> another rank; a heavily loaded holder also loses."""
        router = _kvp_router()
        router._all_ranks_prefix_matches = _matches(4, 1, [128, 128, 128, 9000])
        # fair share = ceil((5 + 1) / 4) = 2, soft cap = max(2 * 2, 5) = 5: rank 3 (5 active) is not eligible.
        pos, _ = _route(router, _states([0, 0, 0, 5], [300, 200, 100, 0]), [_item(1, "x", num_tokens=17600)])
        assert pos[1] == 2  # least loaded eligible rank
        router2 = _kvp_router()
        router2._all_ranks_prefix_matches = _matches(4, 1, [128, 128, 128, 9000])
        pos2, _ = _route(router2, _states([1, 1, 1, 1], [1000, 1000, 1000, 30000]), [_item(1, "y", num_tokens=17600)])
        assert pos2[1] != 3  # 8600 + 30000/33000*17600 > 17472 + 1000/33000*17600

    def test_below_match_gate_is_load_only(self):
        """A 128-token universal prefix (0.7 % of the request) is below the 10 % gate: placement by load."""
        router = _kvp_router()
        router._all_ranks_prefix_matches = _matches(4, 1, [0, 0, 0, 128])
        pos, _ = _route(router, _states([1, 1, 1, 1], [5000, 100, 3000, 9000]), [_item(1, "z", num_tokens=17600)])
        assert pos[1] == 1

    def test_pinned_requests_are_not_probed(self):
        """gather_prefix_matches probes only unpinned requests; pinned ones contribute 0 (symmetric allgather)."""
        manager = _kv_manager()
        manager.probe_prefix_match_length.side_effect = lambda tokens, lora, cache_salt=None: len(tokens) // 2
        router = _kvp_router(manager=manager)
        router._record_target_rank("A", 2)
        a, b, c = _item(1, "A", num_tokens=100), _item(2, "B", num_tokens=60), _item(3, None, num_tokens=40)
        router.gather_prefix_matches([a, b, c])
        assert manager.probe_prefix_match_length.call_count == 2
        probed = [len(call.args[0]) for call in manager.probe_prefix_match_length.call_args_list]
        assert probed == [59, 39]  # the last prompt token is never probed
        assert router._all_ranks_prefix_matches[0] == {1: 0, 2: 29, 3: 19}
        assert len(router._all_ranks_prefix_matches) == 4

    def test_probe_is_capped(self):
        manager = _kv_manager()
        manager.probe_prefix_match_length.return_value = 0
        router = _kvp_router(manager=manager)
        router.gather_prefix_matches([_item(1, "long", num_tokens=ConversationAwareADPRouter.KV_PREFIX_PROBE_MAX_TOKENS + 500)])
        assert len(manager.probe_prefix_match_length.call_args.args[0]) == ConversationAwareADPRouter.KV_PREFIX_PROBE_MAX_TOKENS

    def test_without_block_reuse_falls_back_to_least_tokens(self):
        router = _kvp_router(manager=_kv_manager(block_reuse=False))
        assert router._new_conv_placement == "least_tokens"
        assert router.needs_prefix_matches is False
        no_manager = ConversationAwareADPRouter(dist=_mock_dist(tp_size=4), new_conv_placement="kv_prefix")
        assert no_manager._new_conv_placement == "least_tokens"

    def test_config_and_factory(self):
        cfg = AttentionDpConfig(
            enable_kv_cache_aware_routing=True,
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_new_conv_placement="kv_prefix",
            kv_cache_routing_load_balance_weight=0.5,
            kv_cache_routing_match_rate_threshold=0.2,
        )
        cfg = AttentionDpConfig.model_validate(cfg.model_dump())
        manager = _kv_manager()
        router = ADPRouter.create(
            dist=_mock_dist(tp_size=8), has_seq_slot_headroom=True, kv_cache_manager=manager, attention_dp_config=cfg
        )
        assert isinstance(router, ConversationAwareADPRouter)
        assert router.needs_prefix_matches is True and router.kv_cache_manager is manager
        assert (router._load_balance_weight, router._match_rate_threshold) == (0.5, 0.2)

    def test_create_rank_state_net_of_cached_tokens(self):
        router = _kvp_router()
        state = router.create_rank_state([Mock(py_orig_prompt_len=100, cached_tokens=80)], [])
        assert state.num_active_tokens == 20

    def test_deterministic_across_ranks(self):
        def run():
            router = _kvp_router(tp_size=8)
            rng = random.Random(3)
            items = [_item(i, rng.choice(["a", "b", "c", None, f"n{i}"]), rng.randint(100, 40000)) for i in range(40)]
            router._all_ranks_prefix_matches = [{i: rng.choice([0, 128, 5000]) for i in range(40)} for _ in range(8)]
            return _route(router, _states([rng.randint(0, 20) for _ in range(8)], [rng.randint(0, 900_000) for _ in range(8)]), items, cap=32)

        assert run() == run()


def _load_pristine():
    for path in PRISTINE_CANDIDATES:
        if path and os.path.isfile(path):
            digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
            if digest != PRISTINE_SHA256:
                pytest.fail(f"{path} is not the image's adp_router.py (sha256 {digest})")
            name = "tensorrt_llm._torch.pyexecutor.scheduler._pristine_adp_router"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
    pytest.skip("the image's adp_router.py is not reachable (set TLLM_TEST_PRISTINE_ADP_ROUTER)")


class TestDefaultOffIdentity:
    """Any placement other than kv_prefix: decisions identical to the image's router over replayed inputs."""

    @staticmethod
    def _replay(make_router, rank_state_cls, seed, tp_size=8):
        rng = random.Random(seed)
        router = make_router()
        convs = [f"c{i}" for i in range(30)]
        log = []
        req_id = 0
        for _ in range(60):
            active = [rng.randint(0, 40) for _ in range(tp_size)]
            tokens = [rng.randint(0, 2_000_000) for _ in range(tp_size)]
            states = [rank_state_cls(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(tp_size)]
            items = []
            for _ in range(rng.randint(0, 12)):
                items.append(_item(req_id, rng.choice(convs + [None, None, f"new{req_id}"]), rng.randint(50, 300_000)))
                req_id += 1
            assign, expected = router.route_requests(states, items, max_num_active_requests=rng.choice([32, 128]))
            log.append((sorted((r, [it.id for it in lst]) for r, lst in assign.items()), expected))
        return log, dict(router._conv_to_rank) if hasattr(router, "_conv_to_rank") else None

    @pytest.mark.parametrize("placement", ["round_robin", "least_queued", "least_tokens"])
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_conversation_router_identical(self, placement, seed):
        P = _load_pristine()
        new = self._replay(
            lambda: ConversationAwareADPRouter(dist=_mock_dist(tp_size=8), new_conv_placement=placement, max_sessions=64),
            RankState, seed)
        old = self._replay(
            lambda: P.ConversationAwareADPRouter(dist=_mock_dist(tp_size=8), new_conv_placement=placement, max_sessions=64),
            P.RankState, seed)
        assert new == old

    def test_factory_identical_for_our_ctx_config(self):
        """Our ctx config (affinity + kv-cache-aware flags, least_tokens) builds the same router state as the image's."""
        P = _load_pristine()
        cfg = AttentionDpConfig(
            enable_kv_cache_aware_routing=True,
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_new_conv_placement="least_tokens",
            enable_balance=True,
            batching_wait_iters=0,
            timeout_iters=4,
        )
        kw = dict(dist=_mock_dist(tp_size=8), has_seq_slot_headroom=True, kv_cache_manager=_kv_manager(), attention_dp_config=cfg)
        new, old = ADPRouter.create(**kw), P.ADPRouter.create(**kw)
        assert type(new).__name__ == type(old).__name__ == "ConversationAwareADPRouter"
        for attr in ("_max_sessions", "_fair_share_multiplier", "_new_conv_placement", "needs_prefix_matches",
                     "exclude_retiring_requests"):
            assert getattr(new, attr) == getattr(old, attr), attr
        assert new.kv_cache_manager is None
        reqs = [Mock(py_orig_prompt_len=100, cached_tokens=60), Mock(py_orig_prompt_len=7, cached_tokens=0)]
        assert new.create_rank_state(reqs, []).num_active_tokens == old.create_rank_state(reqs, []).num_active_tokens == 107

    @pytest.mark.parametrize("seed", [0, 1])
    def test_default_router_identical(self, seed):
        P = _load_pristine()
        rng = random.Random(seed)
        for _ in range(40):
            tp = 8
            active = [rng.randint(0, 10) for _ in range(tp)]
            tokens = [rng.randint(0, 9000) for _ in range(tp)]
            items = [_item(i, None, rng.randint(1, 5000)) for i in range(rng.randint(0, 20))]
            a_new, e_new = DefaultADPRouter(dist=_mock_dist(tp_size=tp)).route_requests(
                [RankState(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(tp)], items, 12)
            a_old, e_old = P.DefaultADPRouter(dist=_mock_dist(tp_size=tp)).route_requests(
                [P.RankState(rank=r, num_active_requests=active[r], num_active_tokens=tokens[r]) for r in range(tp)], items, 12)
            assert e_new == e_old
            assert {r: [it.id for it in l] for r, l in a_new.items()} == {r: [it.id for it in l] for r, l in a_old.items()}
