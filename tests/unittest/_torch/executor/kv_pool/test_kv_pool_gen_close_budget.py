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
"""The close budget (gen_side.RELEASE_BUDGET_ENV, integrator 11-22), on CPU. A released held request's
KVCacheManagerV2 close costs the generation rank's executor thread ~0.8 us a block, at the iteration's end: under
DEP16 lockstep one rank's burst of them (many pulls landing together) stalls all 16 ranks. Here: the real GenPool in
pull mode over the in-process directory, every pull held by the movers and then landed at once. Off, the burst goes
in one step, as before; with a budget it is spread over steps, oldest first, at least one a step, nothing lost and
every request freed once. The executor's timing (`note_close_work`) drives the prediction (the median close time a
block) and the stats line's most / mean / histogram; closes TRTLLM_KV_DEFER_CLOSE moved past the launch are not
measured; partial releases share the budget (a range it does not cover is cut); py_executor's `_gen_relay_release`
times the terminations and says whether their closes were deferred."""

__extra_import_path__ = ["."]

import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("xxhash")
from gen_fakes import GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

BLOCKS = 4  # each request's prompt full blocks (one segment of the test layout: one pull)
COST = 1.1e-4  # what the executor's close of a released request takes here a block (s)
REQ_MS = BLOCKS * COST * 1e3  # one request's close (0.44 ms)


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def budget_for(requests: float) -> float:
    """A budget (s) that covers `requests` closes of BLOCKS blocks at COST a block."""
    return requests * BLOCKS * COST


def held_burst(world, n: int, **kw):
    """`n` pull requests of BLOCKS blocks, each held at its end for its pull (the movers hold every pull) and past its
    post-hold releases; then every pull lands at once. Returns the world, the requests and the rids in the order their
    holds ended -- the order `release_ready` hands them back -- once all n are ready."""
    kw.setdefault("close_s_per_block", COST)
    w = world(writeback="pull", pages_per_step=4, lead_s=0.0, partial_release=True, window_release=True,
              release_window=True, win_slots=4 * n, win_pages=2, slots=8 * n, **kw)
    for mover in w.movers.values():
        mover.hold = True
    reqs = [w.request(100 + i, blocks=BLOCKS, max_new=1) for i in range(n)]
    for req in reqs:
        w.receive(req)
    w.step(1)
    for req in reqs:
        assert not w.terminate(req)  # held for its pull
    urids = {str(r.py_request_id) for r in reqs}
    w.until(lambda: {t["rid"] for m in w.movers.values() for t in m.pulls} >= urids)  # every pull ordered, held
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    assert len(w.pool._held) == n and not w.pool._ready
    for mover in w.movers.values():
        mover.hold = False
        mover.release()  # every pull lands now
    w.until(lambda: len(w.pool._ready) == n)
    order = [st.rid for st in w.pool._ready]
    return w, reqs, order


def drain(w, steps: int = 40):
    """The rids freed at each step until no request is held (empty steps left out)."""
    per_step = []
    for _ in range(steps):
        freed = w.step(1)
        if freed:
            per_step.append(freed)
        if not w.pool._held:
            return per_step
    raise AssertionError(f"still held after {steps} steps: {sorted(w.pool._held)}")


def test_with_the_budget_off_a_burst_of_landed_pulls_goes_in_one_step(world):
    w, reqs, order = held_burst(world, 10)
    assert drain(w) == [order]  # as before: every request whose hold ended goes in its step
    c, line = w.pool.counts, w.pool.stats()["release_close"]
    assert c["released"] == 10 and "release_budget_deferred" not in c
    assert line["budget_ms"] == 0 and line["steps"] == 1 and line["deferred"] == 0 and line["ready_now"] == 0
    assert line["ms_max"] == pytest.approx(10 * REQ_MS) and line["ms_hist"] == [[4, 1]]  # the measured step: 4.4 ms
    assert sorted(w.freed_rids) == sorted(r.py_request_id for r in reqs) and not w.kvms[0].early


def test_a_burst_of_landed_pulls_is_spread_over_steps_within_the_close_budget(world):
    w, reqs, order = held_burst(world, 10, release_budget_s=budget_for(3.5))
    per_step = drain(w)
    assert [len(s) for s in per_step] == [3, 3, 3, 1]  # at most the budget's predicted closes a step
    assert [rid for s in per_step for rid in s] == order  # oldest first, each once
    assert sorted(w.freed_rids) == sorted(r.py_request_id for r in reqs) and not w.kvms[0].early  # nothing lost
    c = w.pool.counts
    assert c["release_budget_steps"] == 3 and c["release_budget_deferred"] == 7 + 4 + 1
    assert c["release_budget_deferred_requests"] == 7 and "release_close_over_budget" not in c
    line = w.pool.stats()["release_close"]
    assert line["steps"] == 4 and line["deferred"] == 12 and line["deferred_requests"] == 7 and line["ready_now"] == 0
    assert line["ms_max"] == pytest.approx(3 * REQ_MS) and line["ms_mean"] == pytest.approx(2.5 * REQ_MS)
    assert line["budget_ms"] == pytest.approx(3.5 * REQ_MS) and line["us_per_block"] == pytest.approx(COST * 1e6)
    assert line["blocks_closed"] == 10 * BLOCKS and line["blocks_closed_step_max"] == 3 * BLOCKS
    assert line["deferred_step_max"] == 7
    # every step's release work, steps without any included: 3 steps of 3 closes (1.32 ms: the 1.3-1.4 ms bin), 1 of
    # one (0.44 ms), the others none or under 0.1 ms (the post-hold releases, timed); the last step's work is counted
    # at the next tick
    w.step(1)
    line = w.pool.stats()["release_close"]
    hist = dict((k, n) for k, n in line["step_ms_hist"])
    assert hist.pop(14) == 3 and hist.pop(5) == 1 and set(hist) <= {0, 1} and hist[0] > 0
    assert line["step_ms_max"] == pytest.approx(3 * REQ_MS) and line["step_ms_p50"] <= 0.1
    assert line["step_ms_p99"] == pytest.approx(1.4)  # p99 over every step: the 3-close steps' bin edge


def test_while_deferred_a_landed_request_still_counts_as_held_and_goes_at_a_later_step(world):
    w, reqs, order = held_burst(world, 4, release_budget_s=budget_for(1.5))
    assert w.step(1) == order[:1]
    assert len(w.pool._held) == 3 and w.pool.holds_pages()  # its pages come back by themselves: the next steps
    assert w.pool.stats()["held"]["requests"] == 3 and w.pool.stats()["release_close"]["ready_now"] == 3
    assert drain(w) == [[rid] for rid in order[1:]]


def test_a_request_above_the_budget_still_closes_in_its_step(world):
    w, reqs, order = held_burst(world, 3, release_budget_s=budget_for(0.5))
    assert drain(w) == [[rid] for rid in order]  # at least one a step: never stuck
    c = w.pool.counts
    assert c["release_close_over_budget"] == 3 and c["release_budget_deferred"] == 2 + 1


def test_the_measured_close_time_a_block_drives_the_prediction(world):
    """The executor measures 4x what the pool predicts a block: after one measured step the prediction is the
    measurement's median, so the same budget hands back a quarter as many requests a step."""
    w, reqs, order = held_burst(world, 10, release_budget_s=budget_for(8.5), close_s_per_block=4 * COST,
                                close_prediction=COST)
    assert [len(s) for s in drain(w)] == [8, 2]  # 8 at the first prediction, then 8.5 / 4 -> 2
    line = w.pool.stats()["release_close"]
    assert line["us_per_block"] == pytest.approx(4 * COST * 1e6) and line["ms_max"] == pytest.approx(8 * 4 * REQ_MS)
    assert w.pool.counts["release_close_over_budget"] == 1  # the first step's 8 closes took 4x their prediction


def test_a_rank_s_cheaper_early_closes_do_not_loosen_the_budget(world):
    """The integrator's plateau (2150059: ~0.65 us a block at a run's start, ~0.85 after 20-30 min) is the floor: a
    rank measuring 0.65 keeps predicting CLOSE_S_PER_BLOCK, so the same budget hands back as many as at the plateau."""
    assert gs.CLOSE_S_PER_BLOCK == pytest.approx(0.85e-6)
    per_req = BLOCKS * gs.CLOSE_S_PER_BLOCK
    w, reqs, order = held_burst(world, 10, release_budget_s=3.5 * per_req, close_s_per_block=0.65e-6,
                                close_prediction=gs.CLOSE_S_PER_BLOCK)
    assert [len(s) for s in drain(w)] == [3, 3, 3, 1]  # at 0.65 a block it would be 4 a step after the first
    assert w.pool.stats()["release_close"]["us_per_block"] == pytest.approx(0.85)


def test_post_hold_releases_share_the_step_s_budget(world):
    """pull: six requests held at once give back their window pages and IndexMapper slots RELEASE_AFTER_TICKS later;
    with a budget of 2.5 such releases (each timed) a step takes three, the next the rest -- off, all six at once."""
    def held_six(**kw):
        w = world(writeback="pull", pages_per_step=4, lead_s=0.0, partial_release=True, window_release=True,
                  release_window=True, win_slots=32, win_pages=2, slots=64, **kw)
        for mover in w.movers.values():
            mover.hold = True
        reqs = [w.request(200 + i, blocks=BLOCKS, max_new=1) for i in range(6)]
        for req in reqs:
            w.receive(req)
        w.step(1)
        for req in reqs:
            assert not w.terminate(req)
        clock = [0.0]

        def perf():  # a release's two reads are one unit apart: each release takes one unit
            clock[0] += 1.0
            return clock[0]

        w.pool._perf = perf
        return w

    def slots_per_step(w):
        out, before = [], 0
        for _ in range(gs.RELEASE_AFTER_TICKS + 3):
            w.step(1)
            now = w.pool.counts.get("held_index_slots_released", 0)
            out.append(now - before)
            before = now
        return [n for n in out if n]

    assert slots_per_step(held_six(release_budget_s=2.5)) == [3, 3]
    off = held_six()
    assert slots_per_step(off) == [6] and "release_budget_post_hold_deferred" not in off.pool.counts


def test_closes_deferred_past_the_launch_are_counted_and_not_measured(world):
    w, reqs, order = held_burst(world, 2)
    pool = w.pool
    out = pool.release_ready()
    assert [r.py_request_id for r in out] == order
    pool.note_close_work(1.0, deferred=True)  # TRTLLM_KV_DEFER_CLOSE: the time is not the closes'
    line = pool.stats()["release_close"]
    assert pool.counts["release_close_deferred_steps"] == 1 and line["steps"] == 0 and line["ms_max"] == 0
    assert line["us_per_block"] == pytest.approx(COST * 1e6)  # the prediction is unchanged
    pool.note_close_work(1.0)  # nothing handed back since: nothing to measure
    assert pool.stats()["release_close"]["steps"] == 0
    for req in out:
        w.terminate(req)


def bare_pool(budget_s: float, per_block: float, **state):
    """A GenPool's state for `_partial_releases` alone (no directory, no copy path)."""
    pool = object.__new__(gs.GenPool)
    pool.__dict__.update(_lock=threading.Lock(), _count_lock=threading.Lock(), counts={}, _closed=False, _ticks=10,
                         _released_rids=set(), _partial_ok=True, fa_group=0, gen=("g", 0), _in_flight=None,
                         release_budget_s=budget_s, _close_s_per_block=per_block, _step_spent_s=0.0,
                         _partial_s=0.0, _partial_pages=0, _partial_ms_max=0.0, _partial_pages_step_max=0, **state)
    return pool


class TimedCache:
    """A held request's cache whose release_block_pages takes one unit of the test's clock a block."""

    def __init__(self, clock):
        self.clock, self.calls = clock, []

    def release_block_pages(self, group, begin, end):
        self.calls.append((begin, end))
        self.clock[0] += end - begin
        return end - begin


def held_for_partial(blocks: int, need=(), clock=None):
    clock = [0.0] if clock is None else clock
    st = SimpleNamespace(rid=7, state="held", queued_release=False, release_failed=False, inflight=0, ended_tick=0,
                         released=None, blocks=blocks, cache=TimedCache(clock), partial=False, held_now=blocks,
                         release_queued=True, blocks_state=np.full(blocks, gs.DONE, dtype=np.int8))
    st.blocks_state[list(need)] = gs.NEED
    return st, clock


def partial_steps(pool, st, steps: int):
    """The release_block_pages calls of each of `steps` steps (release_ready's new step: nothing spent yet)."""
    out = []
    for _ in range(steps):
        pool._step_spent_s = 0.0
        before = len(st.cache.calls)
        pool._partial_releases()
        out.append(st.cache.calls[before:])
    return out


def test_partial_releases_share_the_step_s_budget():
    """A held request's partial releases stop once the step's budget is used (at least one call a step), the rest
    goes at the next steps; each call's time is the step's."""
    st, clock = held_for_partial(12, need=(3, 7))  # three ranges the pool no longer needs: [0, 3), [4, 7), [8, 12)
    pool = bare_pool(4.5, 1.0, _held={7: st}, _held_blocks=12, _release_q=deque([st]), _perf=lambda: clock[0])
    assert partial_steps(pool, st, 4) == [[(0, 3)], [(4, 7)], [(8, 12)], []]  # the next range would pass the budget
    assert pool.counts["release_budget_partial_deferred"] == 2 and pool.counts["partial_release_pages"] == 10
    assert st.held_now == 2 and pool._held_blocks == 2
    assert pool._partial_ms_max == pytest.approx(4e3) and pool._partial_s == pytest.approx(10.0)  # (units here)
    off = bare_pool(0.0, 1.0, _held={7: st}, _held_blocks=12, _release_q=deque([st]), _perf=lambda: clock[0])
    st.released, st.held_now, st.release_queued = None, 12, True
    assert partial_steps(off, st, 1) == [[(0, 3), (4, 7), (8, 12)]]  # off: every range in its step, as before


@pytest.mark.parametrize("budget, steps", [
    (100.0, [[(0, 100)], [(100, 200)], [(200, 300)]]),  # cut to what the budget covers
    (30.0, [[(0, 64)], [(64, 128)], [(128, 192)], [(192, 256)], [(256, 300)]]),  # never below PARTIAL_MIN_BLOCKS
])
def test_a_range_the_budget_does_not_cover_is_cut_and_the_rest_goes_at_the_next_steps(budget, steps):
    assert gs.PARTIAL_MIN_BLOCKS == 64
    st, clock = held_for_partial(300)  # one landed range of 300 blocks
    pool = bare_pool(budget, 1.0, _held={7: st}, _held_blocks=300, _release_q=deque([st]), _perf=lambda: clock[0])
    assert partial_steps(pool, st, len(steps) + 1) == steps + [[]]
    assert st.released.all() and st.held_now == 0 and pool._held_blocks == 0
    assert pool.counts["release_budget_partial_cut"] == len(steps) - 1


def test_close_blocks_are_a_held_cache_s_blocks_else_the_prompt_s():
    cache = SimpleNamespace(num_blocks=37)
    assert gs.GenPool._close_blocks(SimpleNamespace(state="held", cache=cache, blocks=30)) == 37
    assert gs.GenPool._close_blocks(SimpleNamespace(state="held", cache=object(), blocks=30)) == 30
    assert gs.GenPool._close_blocks(SimpleNamespace(state="lost", cache=cache, blocks=30)) == 30  # never touched


@pytest.mark.parametrize("value, seconds", [(None, 0.0), ("0", 0.0), ("5", 0.005), ("2.5", 0.0025)])
def test_the_budget_is_off_unless_set(monkeypatch, value, seconds):
    if value is None:
        monkeypatch.delenv(gs.RELEASE_BUDGET_ENV, raising=False)
    else:
        monkeypatch.setenv(gs.RELEASE_BUDGET_ENV, value)
    assert gs.release_budget_s() == pytest.approx(seconds)


def test_a_negative_budget_is_refused(monkeypatch):
    monkeypatch.setenv(gs.RELEASE_BUDGET_ENV, "-1")
    with pytest.raises(ValueError, match=gs.RELEASE_BUDGET_ENV):
        gs.release_budget_s()


@pytest.mark.parametrize("armed", [False, True])
def test_gen_relay_release_times_the_terminations_and_says_whether_closes_were_deferred(armed):
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    requests = [SimpleNamespace(py_request_id=i) for i in (1, 2)]
    heard = []
    pool = SimpleNamespace(release_ready=lambda: list(requests),
                           note_close_work=lambda seconds, deferred=False: heard.append((seconds, deferred)))
    terminated = []
    executor = SimpleNamespace(_gen_relay=None, _kv_pool_gen=pool, _terminate_request=terminated.append,
                               _kv_defer_close_armed=armed)
    py_executor.PyExecutor._gen_relay_release(executor)
    assert terminated == requests and len(heard) == 1 and heard[0][0] >= 0 and heard[0][1] is armed
    pool.release_ready = lambda: []
    py_executor.PyExecutor._gen_relay_release(executor)
    assert len(heard) == 1  # a step that handed nothing back times nothing
