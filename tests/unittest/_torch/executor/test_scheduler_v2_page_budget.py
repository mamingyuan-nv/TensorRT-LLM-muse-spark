# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for page-budgeted context admission (F1) and the aged-first wall-clock floor (F4).

On a KV pool with no tier below GPU, a first context chunk is admitted only if every started context can still
finish after it claims its prompt (TRTLLM_SCHED_CTX_PAGE_BUDGET, on unless 0). Gates G1 (deadlock soak) and G2
(identity while the budget does not bind) of cap/PREREG.md "Queue aging F1 + F4". No GPU required.
"""

import types

import pytest
from test_scheduler_v2_started_ctx_bound import (
    GEN_IN_PROGRESS,
    PagePool,
    make_ctx_request,
    make_scheduler,
    num_started,
    _started,
)

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

pytestmark = pytest.mark.cpu_only

_ENVS = (
    "TRTLLM_SCHED_CTX_PAGE_BUDGET",
    "TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE",
    "TRTLLM_SCHED_MAX_STARTED_CTX",
    "TRTLLM_SCHED_STARTED_CTX_SHARE",
    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST",
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_CTX_AGED_FIRST",
    "TRTLLM_SCHED_CTX_AGED_FIRST_PASSES",
    "TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S",
    "TRTLLM_SCHED_CTX_AGED_OVER_BOUND",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES",
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL",
    "TRTLLM_SCHED_ADMISSION_DIAG",
    "TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP",
    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN",
    "TLLM_V2_CTX_COST_KV_OFFSET",
    "TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD",
    "TLLM_V2_CTX_COST_DYNAMIC",
)


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def gpu_only_pool(device_pages: int, calls=None) -> PagePool:
    """PagePool with no cache tier below GPU; available tokens = free pages (one page per token)."""
    pool = PagePool(device_pages)
    pool.mgr.has_cache_tier_below_gpu = False

    def available(token_num_upper_bound, **_):
        if calls is not None:
            calls.append(1)
        return min(pool.free, token_num_upper_bound)

    pool.mgr.get_num_available_tokens.side_effect = available
    return pool


def simulate(*, gpu_only, device_pages, max_num_tokens, prompt_lens, gen_len, concurrency, passes,
             stall_iters=200, calls=None):
    """Closed loop as test_scheduler_v2_started_ctx_bound.simulate, on a GPU-only pool when asked.

    Also checks the F1 invariant every pass: started contexts never need more pages than are free.
    """
    pool = gpu_only_pool(device_pages, calls) if gpu_only else PagePool(device_pages)
    sched = make_scheduler(pool.mgr, max_num_tokens)
    sched._DEADLOCK_STALL_ITERS = stall_iters
    next_id = [0]

    def arrive():
        rid = next_id[0]
        next_id[0] += 1
        return make_ctx_request(rid, prompt_lens[rid % len(prompt_lens)])

    active = [arrive() for _ in range(concurrency)]
    gen_left = {}
    trace, completed, deadlock, worst_overcommit = [], 0, False, 0
    for _ in range(passes):
        try:
            out = sched.schedule_request(list(active), set())
        except RuntimeError as error:
            assert "V2 scheduler deadlock" in str(error)
            deadlock = True
            break
        trace.append(
            (
                [r.py_request_id for r in out.context_requests],
                [r.context_chunk_size for r in out.context_requests],
                [r.py_request_id for r in out.generation_requests],
            )
        )
        for r in out.context_requests:
            chunk = r.context_chunk_size
            r.context_current_position += chunk
            r.context_remaining_length -= chunk
            r.is_first_context_chunk = False
            if r.context_remaining_length == 0:
                r.state_value = GEN_IN_PROGRESS
                r.is_context_init_state = False
                r.is_generation_in_progress_state = True
                gen_left[r.py_request_id] = gen_len
        for r in out.generation_requests:
            gen_left[r.py_request_id] -= 1
            if gen_left[r.py_request_id] == 0:
                pool.mgr.free_resources(r)
                active.remove(r)
                active.append(arrive())
                completed += 1
        need = sum(r.context_remaining_length for r in active if not r.is_first_context_chunk
                   and r.state_value != GEN_IN_PROGRESS)
        worst_overcommit = max(worst_overcommit, need - pool.free)
    return dict(trace=trace, completed=completed, deadlock=deadlock, worst_overcommit=worst_overcommit,
                max_started=num_started(active))


def _bound(env, n="6", share="0.25", spf=True, aged=True):
    env.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", n)
    if share:
        env.setenv("TRTLLM_SCHED_STARTED_CTX_SHARE", share)
    if spf:
        env.setenv("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", "1")
    if aged:
        env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST", "1")
        env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "10")


# Deep cold bursts: each prompt 25-45 % of a GPU-only pool, six may start at once.
_SOAK = dict(device_pages=4_000, max_num_tokens=256, prompt_lens=(1_800, 1_500, 1_200, 1_000, 150),
             gen_len=50, concurrency=10, passes=3_000)


class TestConfiguration:
    def test_on_by_default_for_a_gpu_only_pool(self, env):
        sched = make_scheduler(gpu_only_pool(100).mgr, 64)
        assert sched._ctx_page_budget_on is True
        assert sched._ctx_page_reserve == 64 + 64

    def test_zero_turns_it_off(self, env):
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
        assert make_scheduler(gpu_only_pool(100).mgr, 64)._ctx_page_budget_on is False

    def test_inert_with_a_tier_below_gpu(self, env):
        calls = []
        pool = PagePool(100)  # has_cache_tier_below_gpu = True
        pool.mgr.get_num_available_tokens.side_effect = lambda **_: calls.append(1) or 100
        sched = make_scheduler(pool.mgr, 64)
        assert sched._ctx_page_budget_on is False
        sched.schedule_request([make_ctx_request(1, 10)], set())
        assert calls == []

    def test_reserve_override(self, env):
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE", "7")
        assert make_scheduler(gpu_only_pool(100).mgr, 64)._ctx_page_reserve == 7


# ---------------------------------------------------------------------------
# G1: deadlock soak on a GPU-only pool with deep cold bursts
# ---------------------------------------------------------------------------


class TestDeadlockSoak:
    def test_without_the_budget_the_soak_deadlocks(self, env):
        """Proves the soak bites: the started bound alone over-subscribes the pool."""
        _bound(env)
        env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
        result = simulate(gpu_only=True, **_SOAK)
        assert result["deadlock"]

    @pytest.mark.parametrize("backoff", [None, "8"])
    @pytest.mark.parametrize("aged", [False, True])
    def test_with_the_budget_no_deadlock(self, env, backoff, aged):
        _bound(env, aged=aged)
        if backoff:
            env.setenv("TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES", backoff)
        result = simulate(gpu_only=True, **_SOAK)
        assert not result["deadlock"]
        assert result["completed"] >= 20
        # The started contexts never need more pages than the pool has free.
        assert result["worst_overcommit"] <= 0


# ---------------------------------------------------------------------------
# G2: identity while the budget does not bind
# ---------------------------------------------------------------------------

_WORKLOADS = [
    dict(device_pages=10_000_000, max_num_tokens=256, prompt_lens=(3_000, 2_500, 4_000, 150), gen_len=400,
         concurrency=8, passes=1_500),
    dict(device_pages=10_000_000, max_num_tokens=1_024, prompt_lens=(1_200, 900, 1_500, 1_000), gen_len=100,
         concurrency=24, passes=1_500),
]


@pytest.mark.parametrize("workload", _WORKLOADS)
@pytest.mark.parametrize("knobs", ["bound", "bound_share_spf", "bound_share_spf_aged", "none"])
def test_unconstrained_decisions_identical(env, workload, knobs):
    if knobs != "none":
        _bound(env, n="2", share="0.25" if "share" in knobs else None, spf="spf" in knobs, aged="aged" in knobs)
    on = simulate(gpu_only=True, **workload)
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")
    off = simulate(gpu_only=True, **workload)
    assert on["trace"] == off["trace"]
    assert not on["deadlock"]


# ---------------------------------------------------------------------------
# Admission rules
# ---------------------------------------------------------------------------


def test_lone_request_larger_than_the_pool_is_not_held(env):
    pool = gpu_only_pool(1_000)
    sched = make_scheduler(pool.mgr, 256)
    big = make_ctx_request(1, 5_000)
    out = sched.schedule_request([big], set())
    assert [r.py_request_id for r in out.context_requests] == [1]


def test_first_chunk_held_while_started_contexts_need_the_pages(env):
    env.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", "6")
    pool = gpu_only_pool(3_000)
    sched = make_scheduler(pool.mgr, 256)
    started = _started(0, 2_000, prompt_len=2_200)
    pool.mgr.prepare_context(started)  # it holds its claim
    new = make_ctx_request(1, 1_000)
    out = sched.schedule_request([started, new], set())
    ids = [r.py_request_id for r in out.context_requests]
    assert 0 in ids and 1 not in ids
    assert sched._page_budget_stats["held"] >= 1


def test_aged_head_reserves_its_pages(env):
    """A small turn behind an aged first chunk that does not fit is held too, so the head is next."""
    _bound(env, n="6", share=None, spf=False, aged=True)
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "1")
    pool = gpu_only_pool(3_000)
    sched = make_scheduler(pool.mgr, 256)
    started = _started(0, 1_600, prompt_len=1_700)
    head = make_ctx_request(1, 1_200)
    small = make_ctx_request(2, 100)
    sched.schedule_request([started, head, small], set())  # pass 1: clocks start
    out = sched.schedule_request([started, head, small], set())  # pass 2: head aged, does not fit
    ids = [r.py_request_id for r in out.context_requests]
    assert 1 not in ids and 2 not in ids and 0 in ids
    assert sched._page_budget_stats["head_reserved"] >= 1


# ---------------------------------------------------------------------------
# F4: wall-clock floor of the aged-first threshold
# ---------------------------------------------------------------------------


def test_aged_needs_the_wall_clock_floor_too(env):
    _bound(env, n="1", share="0.25", spf=False, aged=True)
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "2")
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S", "5")
    now = [1000.0]
    env.setattr(sv2, "time", types.SimpleNamespace(monotonic=lambda: now[0], perf_counter=lambda: now[0]))
    sched = make_scheduler(PagePool(10_000_000).mgr, 1_000)
    assert sched._aged_min_s == 5.0
    giant = _started(0, 50_000, prompt_len=60_000)
    long_req = make_ctx_request(1, 3_000)
    turns = [make_ctx_request(100 + i, 300) for i in range(4)]
    for _ in range(6):  # many passes, little time: not aged
        sched.schedule_request([giant, long_req, *turns], set())
        now[0] += 0.1
    assert sched._aged_this_pass == set()
    now[0] += 5.0
    sched.schedule_request([giant, long_req, *turns], set())
    assert 1 in sched._aged_this_pass


def test_invalid_min_s_rejected(env):
    _bound(env, n="1", aged=True)
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S", "x")
    with pytest.raises(ValueError, match="TRTLLM_SCHED_CTX_AGED_FIRST_MIN_S"):
        make_scheduler(PagePool(100).mgr, 64)
