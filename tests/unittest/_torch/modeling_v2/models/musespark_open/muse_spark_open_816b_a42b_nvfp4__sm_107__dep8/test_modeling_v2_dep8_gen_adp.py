# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``kv_balanced_adp`` (s8gw): step-cost attention-DP placement in the engine's ``DefaultADPRouter``.

* The lever: registered, not a fast path; its tokens-per-request value (default 68,000, the env override, refusals);
  its installer needs attention DP and turns the router's step-cost placement on in this process.
* Off (the default): ``DefaultADPRouter`` places exactly as the image's count-balanced router (hand cases with the
  documented outcome; the gate's ID-B lane compares the whole module with the image's).
* On: every new request is placed exactly once, unchanged (placement only); no rank passes
  ``max_num_active_requests``; the returned expected count covers every rank (the ADP padding invariant); the same
  inputs give the same placement (every rank computes it alone); a rank holding more KV gets fewer new requests; the
  per-request weight trades a request against its KV tokens; equal requests on equal ranks balance counts; explicit
  ``attention_dp_rank`` requests keep their rank; a rank's state counts held KV (prompt + generated tokens); the
  factory still builds a ``DefaultADPRouter`` (the light broadcast checks the router's exact type).
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
)
from tensorrt_llm._torch.pyexecutor.scheduler import adp_router

ENV = gen_levers.ENV
TOK_ENV = gen_levers.ADP_REQUEST_TOKENS_ENV
M = 1_000_000


@pytest.fixture(autouse=True)
def _placement_off():
    adp_router.set_step_cost_placement(None)
    yield
    adp_router.set_step_cost_placement(None)


def _dist(rank=0):
    return SimpleNamespace(has_cp_helix=False, tp_rank=rank, rank=rank)


def _router():
    return adp_router.DefaultADPRouter(dist=_dist(), has_seq_slot_headroom=False)


def _item(tokens, rid, dp_rank=None):
    params = None if dp_rank is None else SimpleNamespace(attention_dp_rank=dp_rank, attention_dp_relax=False)
    return SimpleNamespace(request=SimpleNamespace(num_input_tokens=tokens, py_scheduling_params=params), id=rid)


def _states(counts, tokens):
    return [adp_router.RankState(rank=r, num_active_requests=c, num_active_tokens=t)
            for r, (c, t) in enumerate(zip(counts, tokens))]


def _route(counts, tokens, items, cap=32):
    placed, expected = _router().route_requests(_states(counts, tokens), items, cap)
    return {r: [i.id for i in reqs] for r, reqs in placed.items()}, expected


# ------------------------------------------------------------------------------------------------------- the lever


def test_lever_is_registered_and_not_a_fast_path():
    assert "kv_balanced_adp" in gen_levers.LEVERS
    assert "kv_balanced_adp" not in dispatch.FAST_PATH_NAMES
    assert gen_levers.ADP_REQUEST_TOKENS == 68_000


def test_request_tokens_value_and_refusals():
    assert gen_levers.adp_request_tokens({}) is None
    assert gen_levers.adp_request_tokens({ENV: "kv_balanced_adp"}) == 68_000
    assert gen_levers.adp_request_tokens({ENV: "kv_balanced_adp", TOK_ENV: "50000"}) == 50_000
    assert gen_levers.adp_request_tokens({ENV: "kv_balanced_adp", TOK_ENV: "0"}) == 0
    with pytest.raises(ValueError, match="without the gen lever kv_balanced_adp"):
        gen_levers.adp_request_tokens({TOK_ENV: "50000"})
    with pytest.raises(ValueError, match="non-negative"):
        gen_levers.adp_request_tokens({ENV: "kv_balanced_adp", TOK_ENV: "-1"})
    with pytest.raises(ValueError, match="not an integer"):
        gen_levers.adp_request_tokens({ENV: "kv_balanced_adp", TOK_ENV: "6e4"})


def test_installer_needs_attention_dp_and_turns_placement_on():
    off = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=False))
    with pytest.raises(ValueError, match="needs attention DP"):
        gen_levers.install_kv_balanced_adp(off, 68_000)
    assert adp_router.step_cost_placement() is None
    on = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=True))
    gen_levers.install_kv_balanced_adp(on, 68_000)
    assert adp_router.step_cost_placement() == 68_000


def test_construct_installs_it_when_named_and_refuses_a_stray_value():
    on = SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=True), spec_config=None)
    assert gen_levers.construct_gen_levers(None, on, None, {ENV: "kv_balanced_adp", TOK_ENV: "60000"}) == ("kv_balanced_adp",)
    assert adp_router.step_cost_placement() == 60_000
    adp_router.set_step_cost_placement(None)
    with pytest.raises(ValueError, match="without the gen lever"):
        gen_levers.construct_gen_levers(None, on, None, {TOK_ENV: "60000"})
    assert adp_router.step_cost_placement() is None


def test_set_step_cost_placement_refuses_bad_values():
    for bad in (-1, 1.5, "68000"):
        with pytest.raises(ValueError):
            adp_router.set_step_cost_placement(bad)


# ------------------------------------------------------------------------------------- off: the image's placement


def test_off_is_count_balanced_with_prompt_token_tie_break():
    # 8 ranks, rank 3 holds one request fewer; the default fills it first, then ties go to the fewer prompt tokens.
    counts = [4, 4, 4, 3, 4, 4, 4, 4]
    tokens = [9 * M, 1 * M, 2 * M, 8 * M, 3 * M, 4 * M, 5 * M, 6 * M]
    placed, expected = _route(counts, tokens, [_item(100_000, "a")])
    assert placed[3] == ["a"] and expected == 4
    placed, expected = _route([4] * 8, tokens, [_item(100_000, "a"), _item(50_000, "b")])
    assert placed[1] == ["a"] and placed[2] == ["b"] and expected == 5


def test_off_rank_state_counts_prompt_tokens():
    reqs = [SimpleNamespace(py_orig_prompt_len=1000, max_beam_num_tokens=1500)]
    assert _router().create_rank_state(reqs, []).num_active_tokens == 1000


# -------------------------------------------------------------------------------------------- on: step-cost placement


def test_on_rank_state_counts_held_kv_tokens():
    adp_router.set_step_cost_placement(68_000)
    reqs = [SimpleNamespace(py_orig_prompt_len=1000, max_beam_num_tokens=1500),
            SimpleNamespace(py_orig_prompt_len=2000, max_beam_num_tokens=None)]  # unknown: its prompt
    assert _router().create_rank_state(reqs, []).num_active_tokens == 3500


def test_on_a_rank_holding_more_kv_gets_no_request_until_the_others_catch_up():
    adp_router.set_step_cost_placement(68_000)
    counts = [4] * 8
    tokens = [3 * M] + [M] * 7
    items = [_item(100_000, f"r{i}") for i in range(14)]
    placed, expected = _route(counts, tokens, items)
    assert placed[0] == []
    assert sorted(len(v) for r, v in placed.items() if r) == [2] * 7
    assert expected == max(4 + len(v) for v in placed.values())


def test_on_the_request_weight_trades_a_request_against_its_kv():
    # rank 0: 10 requests, 1.00 M tokens; rank 1: 14 requests, 0.95 M. Load with 68k per request: 1.68 M vs 1.902 M.
    adp_router.set_step_cost_placement(68_000)
    placed, _ = _route([10, 14], [1_000_000, 950_000], [_item(10_000, "a")])
    assert placed[0] == ["a"]
    adp_router.set_step_cost_placement(0)  # KV only
    placed, _ = _route([10, 14], [1_000_000, 950_000], [_item(10_000, "a")])
    assert placed[1] == ["a"]


def test_on_equal_requests_on_equal_ranks_balance_counts():
    adp_router.set_step_cost_placement(68_000)
    placed, expected = _route([5] * 8, [M] * 8, [_item(50_000, i) for i in range(20)])
    assert sorted(len(v) for v in placed.values()) == [2, 2, 2, 2, 3, 3, 3, 3]
    assert expected == 8


def test_on_longest_first_and_stable_ties():
    adp_router.set_step_cost_placement(68_000)
    items = [_item(10_000, "short"), _item(500_000, "long"), _item(10_000, "short2")]
    placed, _ = _route([0, 0], [0, 0], items)
    assert placed[0] == ["long"]
    assert placed[1] == ["short", "short2"]


def test_on_explicit_rank_requests_keep_their_rank_and_count_their_tokens():
    adp_router.set_step_cost_placement(68_000)
    items = [_item(2 * M, "pinned", dp_rank=1), _item(100_000, "free")]
    placed, _ = _route([1, 1], [0, 0], items)
    assert placed[1] == ["pinned"] and placed[0] == ["free"]


def test_on_no_rank_passes_the_cap_and_a_full_server_raises():
    adp_router.set_step_cost_placement(68_000)
    placed, expected = _route([31, 30], [0, 10 * M], [_item(1000, i) for i in range(3)])
    assert len(placed[0]) == 1 and len(placed[1]) == 2 and expected == 32
    with pytest.raises(RuntimeError, match="no rank below max_num_active_requests"):
        _route([32, 32], [0, 0], [_item(1000, "x")])


def test_on_random_cases_place_each_request_once_unchanged_within_caps_deterministically():
    adp_router.set_step_cost_placement(68_000)
    rng = random.Random(20261108)
    for _ in range(2000):
        tp = rng.choice([2, 4, 8])
        cap = rng.choice([8, 16, 32])
        counts = [rng.randint(0, cap - 1) for _ in range(tp)]
        tokens = [c * rng.randint(1_000, 300_000) for c in counts]
        room = sum(cap - c for c in counts)
        items = [_item(rng.choice([2_000, 90_000, 300_000, 733_000]) + rng.randint(0, 999), i)
                 for i in range(rng.randint(0, min(room, 40)))]
        snapshot = [(i.id, i.request.num_input_tokens) for i in items]
        placed, expected = _router().route_requests(_states(counts, tokens), list(items), cap)
        again, expected2 = _router().route_requests(_states(counts, tokens), list(items), cap)
        flat = [i for reqs in placed.values() for i in reqs]
        assert sorted(id(i) for i in flat) == sorted(id(i) for i in items)  # each exactly once, the same objects
        assert [(i.id, i.request.num_input_tokens) for i in items] == snapshot  # untouched
        finals = [counts[r] + len(placed[r]) for r in range(tp)]
        assert max(finals) <= cap and expected >= max(finals) and expected <= cap
        assert {r: [i.id for i in v] for r, v in placed.items()} == {r: [i.id for i in v] for r, v in again.items()}
        assert expected == expected2


def test_on_the_factory_still_builds_a_default_router():
    adp_router.set_step_cost_placement(68_000)
    cfg = SimpleNamespace(kv_cache_routing_conversation_affinity=False, enable_kv_cache_aware_routing=False)
    router = adp_router.ADPRouter.create(dist=_dist(), has_seq_slot_headroom=False, kv_cache_manager=None,
                                         attention_dp_config=cfg)
    assert type(router) is adp_router.DefaultADPRouter
