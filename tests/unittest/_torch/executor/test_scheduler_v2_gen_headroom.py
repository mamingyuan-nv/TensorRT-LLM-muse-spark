# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-on disaggregated generation-init admission headroom of KVCacheV2Scheduler.

On a generation-only worker whose pool has no cache tier below GPU, an incoming request is admitted
(``prepare_disagg_gen_init``) only if its prompt pages fit with a growth reserve left for every request already
holding KV; otherwise it stays in DISAGG_GENERATION_INIT this pass. With room, every decision equals the gate-off
one; a tier below GPU, a reserve of 0 or an empty rank turns it off. No GPU required.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only

GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value
GEN_INIT = LlmRequestState.DISAGG_GENERATION_INIT.value
ENV = "TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS"
TPB = 32
FULL, SWA = 1_048_576, 4096


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    for name in ("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def make_manager(free, tier=False, groups=None):
    """``free`` (read at call time): window -> free pages. Records prepare_disagg_gen_init calls."""
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = TPB
    mgr.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = False
    mgr.enable_block_reuse = False
    mgr.num_extra_kv_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.can_evict = True
    mgr._has_cp_helix = False
    mgr.is_vswa = False
    mgr.reuse_match_backoff = 0
    mgr.has_cache_tier_below_gpu = tier
    mgr.has_pending_preemption.return_value = False
    mgr.get_kv_cache_stats.side_effect = lambda: SimpleNamespace(num_free_blocks_per_window_size=dict(free))
    mgr._storage_pool_groups_by_window.side_effect = lambda: {w: {i} for i, w in enumerate(groups or free)}
    holding = set()
    mgr.kv_cache_map = holding
    mgr.prepared = []

    def prepare(req):
        mgr.prepared.append(req.py_request_id)
        holding.add(req.py_request_id)
        return True

    mgr.prepare_disagg_gen_init.side_effect = prepare
    mgr.try_allocate_generation.side_effect = lambda req: True
    mgr.is_request_active.side_effect = lambda rid: rid in holding
    mgr.has_active_cache.side_effect = lambda req: req.py_request_id in holding
    return mgr, holding


def make_scheduler(mgr):
    with patch("tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2", new=type(mgr)):
        return sv2.KVCacheV2Scheduler(
            max_batch_size=1000,
            max_num_tokens=8192,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
            enable_recompute_pause=False,
        )


def _request(rid, state, prompt_len, max_new, generated=0):
    req = Mock()
    req.request_id = rid
    req.py_request_id = rid
    req.state_value = state
    req.prompt_len = prompt_len
    req.py_max_new_tokens = max_new
    req.get_num_tokens.side_effect = lambda beam: prompt_len + generated
    req.py_draft_tokens = [0] * 7
    req.lora_task_id = None
    req.is_generation_in_progress_state = state == GEN_IN_PROGRESS
    req.is_generation_to_complete_state = False
    req.is_context_init_state = False
    req.is_first_context_chunk = False
    req.is_generation_only_request = True
    req.py_decoding_iter = 1 if state == GEN_IN_PROGRESS else 0
    req.get_beam_width_by_iter.return_value = 1
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_multimodal_data = None
    return req


def decoding(rid, prompt_len=150_000, max_new=1000, generated=200):
    return _request(rid, GEN_IN_PROGRESS, prompt_len, max_new, generated)


def incoming(rid, prompt_len=150_000, max_new=1000):
    return _request(rid, GEN_INIT, prompt_len, max_new)


def run(free, requests, tier=False, holding_ids=()):
    mgr, holding = make_manager(free, tier=tier)
    holding.update(holding_ids)
    sched = make_scheduler(mgr)
    out = sched.schedule_request(requests, set())
    return mgr, sched, out


def ids(requests):
    return [r.py_request_id for r in requests]


# ---------------------------------------------------------------- the reserve arithmetic


def test_growth_is_the_remaining_max_new_tokens_capped_plus_the_draft():
    gate = sv2._GenInitHeadroom({FULL: 10_000}, {}, TPB, 2048)
    assert gate.growth_tokens(decoding(1, max_new=1000, generated=200), 7) == 800 + 7
    assert gate.growth_tokens(decoding(2, max_new=60_000, generated=10), 7) == 2048 + 7
    unknown = decoding(3)
    unknown.py_max_new_tokens = None
    assert gate.growth_tokens(unknown, 7) == 2048 + 7


def test_full_window_pages_scale_with_tokens_and_sliding_windows_reserve_two_pages():
    gate = sv2._GenInitHeadroom({FULL: 100_000, SWA: 100_000}, {}, TPB, 2048)
    gate.hold(decoding(1, max_new=1000, generated=200), 7)  # 807 tokens -> 26 + 1 pages
    assert gate.reserve == {FULL: 27, SWA: 2}
    assert gate._prompt_pages(SWA, 150_007) == (SWA + TPB) // TPB + 1  # a sliding window holds its window only
    assert gate._prompt_pages(FULL, 150_007) == -(-150_007 // TPB) + 1


def test_an_empty_rank_always_admits():
    gate = sv2._GenInitHeadroom({FULL: 10}, {}, TPB, 2048)
    assert gate.refusal(incoming(9), 150_007, 7) is None


def test_admission_that_would_eat_the_reserve_is_refused_and_commit_accounts_it():
    need = -(-150_007 // TPB) + 1 + (-(-(1000 + 7) // TPB) + 1)
    gate = sv2._GenInitHeadroom({FULL: need + 27}, {}, TPB, 2048)
    gate.hold(decoding(1, max_new=1000, generated=200), 7)  # reserve 27
    assert gate.refusal(incoming(9), 150_007, 7) is None  # exactly fits
    gate.commit(incoming(9), 150_007, 7)
    assert gate.free[FULL] == 27 + need - (-(-150_007 // TPB) + 1)
    assert "free pages" in gate.refusal(incoming(10), 150_007, 7)  # the next one would not leave the reserve


# ---------------------------------------------------------------- the scheduler


def test_on_by_default_with_the_documented_reserve():
    mgr, _ = make_manager({FULL: 10})
    assert make_scheduler(mgr)._gen_growth_reserve_tokens == sv2.GEN_GROWTH_RESERVE_TOKENS == 2048


def test_with_room_the_decisions_equal_the_gate_off_ones(clean_env):
    requests = [decoding(1), decoding(2), incoming(9)]
    on = run({FULL: 10_000_000, SWA: 10_000_000}, requests, holding_ids={1, 2})
    clean_env.setenv(ENV, "0")
    off = run({FULL: 10_000_000, SWA: 10_000_000}, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert on[0].prepared == off[0].prepared == [9]
    assert ids(on[2].generation_requests) == ids(off[2].generation_requests) == [1, 2]
    assert ids(on[2].fitting_disagg_gen_init_requests) == ids(off[2].fitting_disagg_gen_init_requests) == [9]


def test_a_full_pool_holds_the_incoming_request_and_keeps_decoding(clean_env):
    tight = {FULL: 4700, SWA: 10_000}  # the prompt (4,689 pages) fits, its growth and the reserve do not
    mgr, sched, out = run(tight, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert mgr.prepared == [] and ids(out.fitting_disagg_gen_init_requests) == []
    assert ids(out.generation_requests) == [1, 2]
    assert sched._gen_init_holds == 1
    clean_env.setenv(ENV, "0")  # without the gate the same pass admits it: the 997387 pattern
    mgr_off, _, out_off = run(tight, [decoding(1), decoding(2), incoming(9)], holding_ids={1, 2})
    assert mgr_off.prepared == [9]


def test_only_as_many_admissions_as_the_reserve_allows_in_one_pass():
    one = -(-150_007 // TPB) + 1 + (-(-(1000 + 7) // TPB) + 1)
    reserve = 2 * (-(-(800 + 7) // TPB) + 1)
    free = {FULL: reserve + one + one // 2}  # room for one incoming request, not two
    mgr, _, out = run(free, [decoding(1), decoding(2), incoming(9), incoming(10)], holding_ids={1, 2})
    assert mgr.prepared == [9] and ids(out.fitting_disagg_gen_init_requests) == [9]


def test_a_cache_tier_below_gpu_turns_the_gate_off():
    mgr, sched, out = run({FULL: 4700}, [decoding(1), decoding(2), incoming(9)], tier=True, holding_ids={1, 2})
    assert mgr.prepared == [9] and sched._gen_init_holds == 0


def test_an_empty_rank_admits_even_when_tight():
    mgr, _, out = run({FULL: 4700}, [incoming(9)])
    assert mgr.prepared == [9]


def test_a_manager_without_window_stats_admits_as_before():
    mgr, holding = make_manager({FULL: 4700})
    holding.update({1, 2})
    mgr.get_kv_cache_stats.side_effect = AttributeError("no stats")
    sched = make_scheduler(mgr)
    sched.schedule_request([decoding(1), decoding(2), incoming(9)], set())
    assert mgr.prepared == [9]


@pytest.mark.parametrize("value", ["-1", "x"])
def test_an_invalid_reserve_is_rejected(clean_env, value):
    clean_env.setenv(ENV, value)
    with pytest.raises(ValueError, match=ENV):
        make_scheduler(make_manager({FULL: 10})[0])
