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
"""StepHostBudget (pyexecutor/step_host_budget.py), on CPU: plain Python, the installed module when it is the
real one (a container: tests/ mounted apart from the package), else loaded by path from this tree (the CPU harness's
module of that name is a stand-in), a fake clock. The floor and the measured median, the first of a kind always
going, the two allowances, the shortfall a refusal leaves consumed by the first releaser that covers it, the recent
need with its half-life, deferred admits counted apart from admission_deferred_*, admission_deferred_steps / _first,
the deferred-close pages, pending, and every step's ms on the stats."""

import importlib
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "..", "..", "..", "tensorrt_llm", "_torch", "pyexecutor", "step_host_budget.py")


def module():
    """The installed module if it is the real file (in the container this tree's relative path does not
    exist), else the tree's, by path."""
    try:
        m = importlib.import_module("tensorrt_llm._torch.pyexecutor.step_host_budget")
        if str(getattr(m, "__file__", "") or "").endswith("step_host_budget.py") and hasattr(m, "StepHostBudget"):
            return m
    except Exception:  # noqa: BLE001 - no package here (or a harness without it): the tree's file
        pass
    spec = importlib.util.spec_from_file_location("_step_host_budget", os.path.normpath(PATH))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def make():
    m = module()
    clock = [100.0]

    def build(pre_ms=5.0, post_ms=15.0, **kw):
        b = m.StepHostBudget(pre_ms, post_ms, clock=lambda: clock[0], **kw)
        b.clock = clock
        return b

    return build


def test_costs_are_the_floor_until_a_measured_median_above_it(make):
    b = make()
    assert b.cost_s("close", 1000) == pytest.approx(1000 * 0.85e-6)
    assert b.cost_s("admit", 1000) == pytest.approx(1000 * 0.51e-6)
    b.reset(0)
    for _ in range(3):
        b.charge("close", 1000 * 0.65e-6, 1000)  # cheaper than the floor: never loosens it
    assert b.cost_s("close", 1000) == pytest.approx(1000 * 0.85e-6)
    for _ in range(5):
        b.charge("close", 1000 * 2e-6, 1000)  # dearer: the median follows
    assert b.cost_s("close", 1000) == pytest.approx(1000 * 2e-6)
    b.charge("close", None, 1000, measured=False)  # predicted, not measured: no sample
    assert b.cost_s("close", 1000) == pytest.approx(1000 * 2e-6)


def test_the_first_of_a_kind_goes_and_then_only_what_fits_its_allowance(make):
    b = make(pre_ms=1.0, post_ms=2.0)
    b.reset(0)
    big = 5000  # 4.25 ms of close at the floor: above the 2 ms post-launch allowance
    assert b.allow("close", big)  # the first of its kind: always
    b.charge("close", None, big)
    assert not b.allow("close", 10)
    assert b.allow("partial", 100)  # its own first; the post-launch allowance is shared though
    b.charge("partial", None, 100)
    assert not b.allow("partial", 100)
    assert b.allow("admit", 1000) and b.allow("admit", 1000)  # the pre-launch one: nothing charged yet
    b.charge("admit", None, 1000)  # 0.51 ms
    assert b.allow("admit", 900) and not b.allow("admit", 1000)  # 0.46 fits what is left of 1 ms, 0.51 does not
    b.reset(1)
    assert b.allow("close", 10) and b.allow("admit", 10)  # a new step
    unlimited = make(pre_ms=0.0, post_ms=0.0)
    unlimited.reset(0)
    unlimited.charge("close", 1.0, 10)
    assert unlimited.allow("close", 10**6)  # 0 ms: no limit


def test_a_refusal_s_shortfall_lets_releases_past_the_budget_once_and_the_first_releaser_uses_it_up(make):
    b = make(post_ms=1.0)
    b.reset(0)
    b.charge("close", 0.002, 100)  # the budget is spent
    b.note_deficit(0, 50, free=10)
    assert not b.allow("close", 100, gives={1: 40})  # gives another pool group: no
    assert b.allow("close", 100, gives={0: 30})  # covers group 0: past the budget ...
    b.charge("close", 0.001, 100, gives={0: 30})  # ... and its charge takes those pages off the shortfall
    assert b.deficit == {0: 20}
    assert b.take_deficit({-1: 25})  # another releaser (-1: any group), checking and taking at once
    assert not b.allow("close", 100, gives={0: 10})  # used up: 20 - 25 < 0
    assert b.stats()["admission_override"] == 1


def test_the_recent_need_halves_and_counts_what_was_given(make):
    b = make(post_ms=1.0)
    b.reset(0)
    b.note_deficit(0, 30, free=10)  # need 40
    assert b.short_of_need({0: 10}) == {0: 30}
    b.charge("close", 0.002, 100, gives={0: 25})
    assert b.short_of_need({0: 10}) == {0: 5}  # given back this step counts
    b.reset(1)
    b.clock[0] += 10.0  # one half-life: 20
    assert b.short_of_need({0: 12}) == {0: 8}
    b.charge("close", 0.002, 100)
    assert b.allow("close", 100, gives={0: 5}, free_now={0: 12})  # the need margin
    assert b.stats()["need_override"] == 1
    assert not b.allow("close", 100, gives={0: 5}, free_now={0: 30})  # free enough: no override


def test_a_budget_deferred_admit_is_counted_apart_and_reports_no_deficit(make):
    b = make(pre_ms=1.0)
    b.reset(0)
    b.charge("admit", None, 3000)
    assert not b.allow("admit", 3000)
    b.note_deferred("admit")
    s = b.stats()
    assert s["admit_deferred_budget"] == 1 and s["admission_deferred_steps"] == 0 and b.deficit == {}
    assert b.pending()
    b.reset(1)
    assert not b.pending()  # (its caller notes it again while it stays deferred)


def test_a_refusal_left_waiting_while_deferred_releases_would_cover_it_is_counted(make):
    b = make(post_ms=1.0)
    b.reset(0)
    b.charge("close", 0.002, 100)
    b.note_deferred("close", gives={0: 40})  # a release the budget left for later
    b.reset(1)
    b.note_deficit(0, 30, free=0)  # refused while those pages were deferred: the step a reactive override can't save
    assert b.stats()["admission_deferred_first"] == 1
    b.charge("close", 0.002, 100)
    b.note_deferred("close", gives={0: 40})  # not released this step either (no override asked)
    b.reset(2)
    assert b.stats()["admission_deferred_steps"] == 1 and b.last_step_deficit == {0: 30}
    b.note_deficit(0, 30, free=0)
    b.charge("close", 0.002, 100)  # the step's first close: spent
    assert b.allow("close", 100, gives={0: 40})  # with the override the next one goes ...
    b.charge("close", 0.002, 100, gives={0: 40})
    assert b.deficit == {0: -10}
    b.reset(3)
    assert b.stats()["admission_deferred_steps"] == 1 and b.last_step_deficit == {}  # ... the step is not counted


def test_deferred_close_pages_are_returning_soon_and_pending(make):
    b = make()
    b.reset(0)
    b.note_pending_close({0: 30, 1: 4})
    assert b.returning_soon() == {0: 30, 1: 4} and b.pending()
    b.note_closed({0: 30, 1: 4})
    assert b.returning_soon() == {} and not b.pending()


def test_every_step_s_ms_are_on_the_stats_line(make):
    b = make(pre_ms=5.0, post_ms=15.0)
    for step in range(10):
        b.reset(step, prev_device_step_ms=30.0)
        if step == 3:
            b.charge("close", 0.012, 1000)
            b.charge("admit", 0.002, 1000)
        if step == 6:
            b.charge("close", 0.040, 1000)  # past the device step: hidden no more
    b.reset(10, prev_device_step_ms=30.0)
    s = b.stats()
    close = s["kinds"]["close"]
    assert close["ms_max"] == pytest.approx(40.0) and close["ms_p50"] == 0.0
    assert dict((i, n) for i, n in close["ms_hist"]) == {0: 8, 121: 1, 256: 1}
    assert s["pre"]["ms_max"] == pytest.approx(2.0) and s["post"]["ms_max"] == pytest.approx(40.0)
    assert s["post_over_device_steps"] == 1 and s["post_vs_device_max"] == pytest.approx(40.0 / 30.0, rel=1e-3)
    assert s["allowance_ms"] == {"pre": 5.0, "post": 15.0}


def test_unknown_kinds_are_refused():
    m = module()
    with pytest.raises(ValueError, match="unknown kinds"):
        m.StepHostBudget(1.0, 1.0, floors_us_per_block={"nope": 1.0})
