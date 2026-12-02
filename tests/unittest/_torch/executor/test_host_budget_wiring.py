# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host budget's mainline wiring (TRTLLM_GEN_HOST_BUDGET=1, default off), on CPU with mocks: the V2 scheduler's
admit deferral (past the pre-launch allowance an admit waits a pass, reports no deficit, commits nothing to the headroom
gate) and its pressure flush (a headroom refusal reports the shortfall and closes deferred caches until it fits), the
page holders OR'ed, KVCacheManagerV2's budgeted flush (oldest first, at least one, the rest kept; a close that covers
a refused admission goes past the allowance) and pressure flush, the deferred-close pages, and PyExecutor's set-up
(off by default; on only with KVCacheManagerV2, the V2 scheduler and the overlap loop)."""

import importlib.util
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SHB_NAME = "tensorrt_llm._torch.pyexecutor.step_host_budget"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _step_host_budget():
    """The real StepHostBudget module: the installed package's (a container, the tests tree mounted apart from it), or
    by path from this tree (the CPU harness stands in for modules outside its list: a stand-in has no __file__)."""
    import importlib

    try:
        mod = importlib.import_module(SHB_NAME)
        if getattr(mod, "__file__", None) and os.path.exists(mod.__file__):
            return mod
    except Exception:  # the module missing or not importable here: the tree's file
        pass
    return _load("_step_host_budget_wiring",
                 os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "tensorrt_llm", "_torch", "pyexecutor",
                                               "step_host_budget.py")))


# StepHostBudget, and the headroom gate's mock manager / scheduler / requests (the tests directory is not a package)
shb = _step_host_budget()
StepHostBudget = shb.StepHostBudget
gh = _load("_gen_headroom_harness", os.path.join(HERE, "test_scheduler_v2_gen_headroom.py"))
#: KVCacheManagerV2's own methods (a stand-in class under the CPU harness: those tests run in the container)
real_manager = pytest.mark.skipif(not hasattr(KVCacheManagerV2, "flush_deferred_closes_for"),
                                  reason="KVCacheManagerV2 is a stand-in here (CPU harness)")

pytestmark = pytest.mark.cpu_only

clean_env = gh.clean_env  # the headroom gate on with the DEP recipes' reserve


def budget(pre_ms=0.0, post_ms=0.0):
    return StepHostBudget(pre_ms, post_ms)


def schedule(free, requests, holding_ids=(), host_budget=None, deferred=None):
    mgr, holding = gh.make_manager(free)
    holding.update(holding_ids)
    if deferred is not None:
        mgr._deferred_closes = deferred[0]
        mgr.flush_deferred_closes_for.side_effect = deferred[1]
    else:
        mgr._deferred_closes = ()
    sched = gh.make_scheduler(mgr)
    if host_budget is not None:
        sched.set_host_budget(host_budget)
    out = sched.schedule_request(requests, set())
    return mgr, sched, out


# ---------------------------------------------------------------- the admit deferral


def test_without_a_budget_every_fitting_admit_goes():
    mgr, sched, _ = schedule(10_000_000, [gh.incoming(9), gh.incoming(10)])
    assert mgr.prepared == [9, 10] and sched._admit_budget_deferred == 0


def test_past_the_pre_launch_allowance_the_second_admit_waits_a_pass_without_a_deficit():
    b = budget(pre_ms=1e-6)  # 1 ns: only the pass's first admit fits
    b.reset(0)
    mgr, sched, out = schedule(10_000_000, [gh.incoming(9), gh.incoming(10)], host_budget=b)
    assert mgr.prepared == [9] and gh.ids(out.fitting_disagg_gen_init_requests) == [9]
    assert sched._admit_budget_deferred == 1 and b.counts["admit_deferred_budget"] == 1
    assert b.deficit == {} and "deficits" not in b.counts  # a budget-deferred admit reports no shortfall
    assert b.counts["admit_charges"] == 1 and b.pending()  # the page holder sees the waiting admit
    # the next pass (the budget reset at the iteration's start) takes it
    b.reset(1)
    sched.schedule_request([gh.incoming(10)], set())
    assert mgr.prepared == [9, 10] and sched._admit_budget_deferred == 1


def test_an_unlimited_allowance_admits_like_no_budget():
    b = budget(pre_ms=0.0)
    b.reset(0)
    mgr, sched, _ = schedule(10_000_000, [gh.incoming(9), gh.incoming(10)], host_budget=b)
    assert mgr.prepared == [9, 10] and sched._admit_budget_deferred == 0 and b.counts["admit_charges"] == 2


def test_the_admit_is_charged_with_its_prompt_pages():
    b = budget(pre_ms=0.0)
    b.reset(0)
    schedule(10_000_000, [gh.incoming(9, prompt_len=150_000)], host_budget=b)
    # one pool group shared by the sliding and the full-attention life cycle (make_manager's layout)
    assert b.counts["admit_blocks"] == -(-(150_000 + 7) // gh.TPB) + 1 + gh.SWA_PROMPT


# ---------------------------------------------------------------- the pressure flush


def tight():
    return gh.FULL_PROMPT + gh.SWA_PROMPT + 10  # the prompt fits, its growth and the reserve do not


def test_a_refusal_reports_its_shortfall_and_holds_as_before_with_nothing_deferred():
    b = budget()
    b.reset(0)
    mgr, sched, out = schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2},
                               host_budget=b)
    assert mgr.prepared == [] and sched._gen_init_holds == 1
    assert b.counts["deficits"] == 1 and b.deficit[0] > 0
    mgr.flush_deferred_closes_for.assert_not_called()


def test_a_refusal_closes_deferred_caches_until_it_fits_and_then_admits():
    b = budget()
    b.reset(0)
    calls = []

    def flush(missing, bud):
        calls.append(dict(missing))
        assert bud is b
        return {0: missing[0] + 5, "closes": 2}

    mgr, sched, out = schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2},
                               host_budget=b, deferred=(((3, Mock()), (4, Mock())), flush))
    assert len(calls) == 1 and calls[0][0] > 0
    assert mgr.prepared == [9] and sched._gen_init_holds == 0
    assert sched._pressure_flushes == 1 and sched._pressure_flush_closes == 2


def test_a_pressure_flush_that_does_not_free_enough_still_holds():
    b = budget()
    b.reset(0)
    mgr, sched, _ = schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2},
                             host_budget=b, deferred=(((3, Mock()),), lambda missing, bud: {0: 1, "closes": 1}))
    assert mgr.prepared == [] and sched._gen_init_holds == 1 and sched._pressure_flushes == 1


def test_without_a_budget_a_refusal_never_flushes():
    mgr, sched, _ = schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2},
                             deferred=(((3, Mock()),), lambda missing, bud: {0: 10 ** 6, "closes": 1}))
    mgr.flush_deferred_closes_for.assert_not_called()
    assert mgr.prepared == []


# ---------------------------------------------------------------- the external pool's deficit report


def pool_reports(monkeypatch):
    """An external KV pool's hooks (kv_hooks.on_kv_deficit, which the headroom gate's on_deficit calls): its reports."""
    reports = []
    hooks = SimpleNamespace(on_kv_deficit=lambda pg, pages, req: reports.append((pg, pages, req.py_request_id)))
    monkeypatch.setattr(gh.sv2, "_kv_hooks", lambda: hooks)
    return reports


def test_a_refusal_is_reported_to_the_pool_once_with_or_without_the_budget(monkeypatch):
    reports = pool_reports(monkeypatch)
    schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2})
    assert len(reports) == 1 and reports[0][0] == 0 and reports[0][2] == 9 and reports[0][1] > 0
    unbudgeted = reports[0]
    reports.clear()
    b = budget()
    b.reset(0)
    schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2}, host_budget=b)
    assert reports == [unbudgeted]  # nothing deferred to flush: the same single report


def test_after_a_pressure_flush_the_pool_hears_once_what_is_still_missing(monkeypatch):
    reports = pool_reports(monkeypatch)
    schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2})
    missing = reports[0][1]
    reports.clear()
    b = budget()
    b.reset(0)
    mgr, sched, _ = schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2},
                             host_budget=b, deferred=(((3, Mock()),), lambda m, bud: {0: 3, "closes": 1}))
    assert sched._pressure_flushes == 1 and mgr.prepared == []
    assert reports == [(0, missing - 3, 9)]  # one report, less what the deferred close gave back


def test_a_pressure_flush_that_covers_the_refusal_reports_nothing_to_the_pool(monkeypatch):
    reports = pool_reports(monkeypatch)
    b = budget()
    b.reset(0)
    mgr, _, _ = schedule(tight(), [gh.decoding(1), gh.decoding(2), gh.incoming(9)], holding_ids={1, 2},
                         host_budget=b, deferred=(((3, Mock()),), lambda m, bud: {0: m[0], "closes": 1}))
    assert mgr.prepared == [9] and reports == []


# ---------------------------------------------------------------- the page holders


def test_added_page_holders_are_ored_with_the_set_one():
    mgr, _ = gh.make_manager(10)
    sched = gh.make_scheduler(mgr)
    assert sched._pages_held() is False
    sched.set_page_holder(lambda: False)
    sched.add_page_holder(lambda: False)
    assert not sched._pages_held()
    held = [False]
    sched.add_page_holder(lambda: held[0])
    held[0] = True
    assert sched._pages_held()
    sched.set_page_holder(lambda: False)  # setting the relay's holder again keeps the added ones
    assert sched._pages_held()


# ---------------------------------------------------------------- KVCacheManagerV2


def manager(events, available):
    """A deferred-close-ready manager (test_kv_cache_v2_deferred_close's construction) whose GPU level has one pool
    group with `available[0]` pages; each close adds `available[1]` pages."""
    mgr = object.__new__(KVCacheManagerV2)
    mgr._defer_close_enabled = True
    mgr._pending_preemption = {}
    mgr.kv_connector_manager = None
    mgr.conversation_manager = None
    mgr._allocated_draft_lens = {}
    mgr._request_stats_enabled_ids = set()
    mgr._fresh_pages_filled = {}
    mgr._disagg_receive_ready = {}
    mgr.kv_cache_map = {}
    mgr._early_freed_index_requests = set()
    mgr.num_pools = 1
    mgr.is_draft = False
    mgr._stream = types.SimpleNamespace(cuda_stream=0)
    mgr.impl = Mock()
    mgr.impl.clear_stats_excluded.side_effect = lambda rid: events.append(("clear_stats", rid))
    mgr.impl.get_storage_statistics.side_effect = lambda level: [SimpleNamespace(available=available[0])]
    mgr.index_mapper = Mock()
    return mgr


def cache(mgr, events, rid, blocks, available):
    kv = Mock()
    kv.beam_width = 1
    kv.num_blocks = blocks

    def close():
        events.append(("close", rid))
        available[0] += available[1]

    kv.close.side_effect = close
    mgr.kv_cache_map[rid] = kv
    return kv


def finish_all(mgr, rids):
    mgr.arm_deferred_close(True)
    for rid in rids:
        with mgr.deferring_closes():
            mgr.free_resources(types.SimpleNamespace(py_request_id=rid, is_dummy=False))


@real_manager
def test_deferred_closes_note_their_pages_and_an_unbudgeted_flush_returns_them():
    events, avail = [], [100, 10]
    mgr = manager(events, avail)
    b = budget()
    mgr._host_budget = b
    for rid in (5, 6):
        cache(mgr, events, rid, 40, avail)
    finish_all(mgr, (5, 6))
    assert b.returning_soon() == {-1: 80} and b.pending()
    assert mgr.flush_deferred_closes() == 2
    assert b.returning_soon() == {} and [e for e in events if e[0] == "close"] == [("close", 5), ("close", 6)]


@real_manager
def test_the_budgeted_flush_closes_the_oldest_first_and_keeps_the_rest():
    events, avail = [], [100, 10]
    mgr = manager(events, avail)
    b = budget(post_ms=1e-6)  # only the step's first close fits
    mgr._host_budget = b
    for rid in (5, 2, 9):
        cache(mgr, events, rid, 40, avail)
    finish_all(mgr, (5, 2, 9))
    b.reset(0)
    assert mgr.flush_deferred_closes(budget=b) == 1
    assert [e for e in events if e[0] == "close"] == [("close", 5)]
    assert [rid for rid, _ in mgr._deferred_closes] == [2, 9]
    assert b.counts["close_deferred"] == 2 and b.returning_soon() == {-1: 80}
    b.reset(1)
    assert mgr.flush_deferred_closes(budget=b) == 1 and [rid for rid, _ in mgr._deferred_closes] == [9]


@real_manager
def test_a_close_that_covers_a_refused_admission_goes_past_the_allowance():
    events, avail = [], [100, 10]
    mgr = manager(events, avail)
    b = budget(post_ms=1e-6)
    mgr._host_budget = b
    for rid in (5, 2, 9):
        cache(mgr, events, rid, 40, avail)
    finish_all(mgr, (5, 2, 9))
    b.reset(0)
    b.note_deficit(0, 50, free=100)  # this step's gen-init refusal, 50 pages short
    # 5 goes first and takes 40 of the 50; 2 covers the last 10 past the allowance; 9 waits (nothing short any more,
    # and 120 free + 80 given back exceed the recent need of 150)
    assert mgr.flush_deferred_closes(budget=b) == 2
    assert b.counts["admission_override"] == 1 and [rid for rid, _ in mgr._deferred_closes] == [9]


@real_manager
def test_the_unbounded_flush_without_a_budget_is_unchanged():
    events, avail = [], [100, 10]
    mgr = manager(events, avail)
    for rid in (5, 2):
        cache(mgr, events, rid, 40, avail)
    finish_all(mgr, (5, 2))
    assert mgr.flush_deferred_closes() == 2 and mgr._deferred_closes == ()


@real_manager
def test_the_pressure_flush_closes_until_the_group_gained_the_missing_pages():
    events, avail = [], [100, 10]
    mgr = manager(events, avail)
    b = budget()
    mgr._host_budget = b
    for rid in (5, 2, 9, 4):
        cache(mgr, events, rid, 40, avail)
    finish_all(mgr, (5, 2, 9, 4))
    b.reset(0)
    b.note_deficit(0, 15, free=100)
    gained = mgr.flush_deferred_closes_for({0: 15}, b)
    assert gained == {0: 20, "closes": 2}  # two closes of 10 pages each reach 15
    assert [rid for rid, _ in mgr._deferred_closes] == [9, 4]
    assert b.counts["close_charges"] == 2 and b.deficit[0] <= 0


@real_manager
def test_the_pressure_flush_with_nothing_deferred_closes_nothing():
    events, avail = [], [100, 10]
    mgr = manager(events, avail)
    assert mgr.flush_deferred_closes_for({0: 15}, budget()) == {"closes": 0}


# ---------------------------------------------------------------- PyExecutor's set-up


def executor_stub(overlap=True, pp=1, v2=True):
    ex = object.__new__(PyExecutor)
    ex._is_kv_manager_v2 = v2
    ex.disable_overlap_scheduler = not overlap
    ex.dist = SimpleNamespace(pp_size=pp, rank=0)
    ex.scheduler = Mock()
    ex.kv_cache_manager = SimpleNamespace(_defer_close_enabled=True)
    ex.iter_counter = 0
    ex._latest_prev_device_step_time_ms = None
    return ex


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TRTLLM_GEN_HOST_BUDGET", raising=False)
    ex = executor_stub()
    ex._maybe_init_host_budget()
    assert ex._host_budget is None
    ex.scheduler.set_host_budget.assert_not_called()


def test_on_it_is_shared_by_the_scheduler_the_manager_and_the_page_holder(monkeypatch):
    monkeypatch.setitem(sys.modules, SHB_NAME, shb)
    monkeypatch.setenv("TRTLLM_GEN_HOST_BUDGET", "1")
    monkeypatch.setenv("TRTLLM_GEN_HOST_BUDGET_PRE_MS", "4")
    monkeypatch.setenv("TRTLLM_GEN_HOST_BUDGET_POST_MS", "12")
    ex = executor_stub()
    ex._maybe_init_host_budget()
    b = ex._host_budget
    assert isinstance(b, StepHostBudget) and b.allowance_s == {"pre": 0.004, "post": 0.012}
    ex.scheduler.set_host_budget.assert_called_once_with(b)
    ex.scheduler.add_page_holder.assert_called_once_with(b.pending)
    assert ex.kv_cache_manager._host_budget is b


@pytest.mark.parametrize("kw", [dict(overlap=False), dict(pp=2), dict(v2=False)])
def test_on_only_with_the_overlap_loop_and_the_v2_manager(monkeypatch, kw):
    monkeypatch.setitem(sys.modules, SHB_NAME, shb)
    monkeypatch.setenv("TRTLLM_GEN_HOST_BUDGET", "1")
    ex = executor_stub(**kw)
    ex._maybe_init_host_budget()
    assert ex._host_budget is None


def test_each_iteration_resets_it_and_logs_its_stats_every_n(monkeypatch):
    monkeypatch.setitem(sys.modules, SHB_NAME, shb)
    monkeypatch.setenv("TRTLLM_GEN_HOST_BUDGET", "1")
    monkeypatch.setenv("TRTLLM_GEN_HOST_BUDGET_LOG_EVERY", "2")
    ex = executor_stub()
    ex.scheduler.host_budget_stats.return_value = {"admit_budget_deferred": 0}
    ex._maybe_init_host_budget()
    logged = []
    monkeypatch.setattr(py_executor_module.logger, "info", lambda msg: logged.append(msg))
    for it in (1, 2, 3):
        ex.iter_counter = it
        ex._host_budget_step()
    assert ex._host_budget.step == 3
    assert len(logged) == 1 and "iter 2" in logged[0] and '"admit_budget_deferred":0' in logged[0]
