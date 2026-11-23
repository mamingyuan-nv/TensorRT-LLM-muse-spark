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
"""Plan B on CPU (56_PLAN_B_EARLY_ARENA.md): the mover makes its arena before its engines load -- the rule over
MemAvailable less its floor, the engines' measured growth until attach and a margin -- guards their load with a
watchdog that gives segments back under the floor, and once they all attached cuts the arena back to the rule's plan
as if it were not there, before anything is exported (CuMemArena.release_top). FakeCuMemDriver for the arena,
host_lend_plan's real rule over made-up snapshots."""

__extra_import_path__ = ["."]

import json
import threading
import time
import types

import pytest
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

xxhash = pytest.importorskip("xxhash")
from test_kv_pool_mover import engines_attaching, muse_layout, short_socket_path  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402

SEG = 256 << 20  # four segments a GiB: the rule plans in whole GiB
GIB = 1 << 30
#: the rule at test scale: growth and floor 1 GiB each, no socket margin, nothing below a minimum
PLAN = {"growth_gib": 1, "floor_gib": 1, "min_gib": 0, "margin_gib": 0, "cap_gib": 100}
EARLY = {"engines_gib": 0.5, "margin_gib": 0.25}


def snapshot(available, free0, free1):
    rule = km.host_lend_rule()
    return rule.NodeSnapshot(available, [rule.SocketSnapshot("node0", free0, 0.0, 0.0, 0.0, 0.0),
                                         rule.SocketSnapshot("node1", free1, 0.0, 0.0, 0.0, 0.0)])


def cumem(numa_bytes, drv):
    return ka.CuMemArena.create("m0", numa_bytes, devices_by_numa={0: [0, 1], 1: [2, 3]}, segment_bytes=SEG,
                                driver=drv)


def test_release_top_gives_a_nodes_highest_segments_back_and_keeps_the_rest():
    drv = FakeCuMemDriver()
    arena = cumem({0: 4 * SEG, 1: 2 * SEG}, drv)
    try:
        before = ka.cumem_calls()
        kept = [arena.address(km.Grains("m0", 0, s, 0, 1)) for s in range(2)]
        assert arena.release_top(0, 2) == 2 * SEG
        after = ka.cumem_calls()
        assert (after["unmap"] - before["unmap"], after["release"] - before["release"]) == (2, 2)
        assert arena.segments(0) == 2 and arena.nbytes() == 4 * SEG and drv.live()["maps"] == 4
        assert [arena.address(km.Grains("m0", 0, s, 0, 1)) for s in range(2)] == kept  # the low ones stay put
        assert len(arena.export()["numa"]["0"]) == 2 and len(arena.export()["numa"]["1"]) == 2
        with pytest.raises(ka.ArenaError):
            arena.address(km.Grains("m0", 0, 2, 0, 1))  # given back
        assert arena.release_top(1, 9) == 2 * SEG and arena.numa_nodes == (0, )  # a node given back whole leaves
        assert "1" not in arena.export()["numa"]
    finally:
        arena.close()
    assert drv.live() == {"handles": 0, "maps": 0, "vas": 0, "device_buffers": 0}
    owner = cumem({0: SEG}, FakeCuMemDriver())
    imported = ka.import_export(owner.export(), handle="fabric", device=0, driver=FakeCuMemDriver())
    try:
        with pytest.raises(ka.ArenaError, match="only the process"):
            imported.release_top(0, 1)  # an importer never gives the owner's memory back
    finally:
        imported.close()
        owner.close()


def test_the_early_plan_takes_the_engines_growth_and_margin_but_not_the_growth_reserve():
    """Before the engines load: MemAvailable 4 GiB less the floor (1) and the engines' growth until attach plus the
    margin (0.75) -- 2.25, 2 in whole GiB -- where the rule with its growth reserve would plan 1."""
    rule = km.host_lend_rule()
    numa, report = km.plan_early(PLAN, EARLY, SEG, snapshot=snapshot(4.0, 2.0, 2.0), rule=rule)
    assert numa == {0: GIB, 1: GIB} and report["engines_gib"] == 0.75 and report["lend_gib"] == 2
    full, _ = km.plan_numa_bytes(dict(PLAN, engines_gib=0.75), SEG, snapshot=snapshot(4.0, 2.0, 2.0), rule=rule)
    assert sum(full.values()) == GIB  # (4 - 0.75 - 1 - 1 = 1.25: 1 GiB)


def test_at_attach_the_early_arena_is_cut_back_to_the_rules_plan_as_if_it_were_not_there():
    """Engines up, the 2 GiB early arena pinned: MemAvailable now 1.5 GiB. As if the arena were not there (3.5 GiB,
    each socket's free memory with its 1 GiB back) the rule plans 1 GiB, half a GiB a node: two of each node's four
    segments go back, before anything is exported; the rows say what was early, what went back and the plan."""
    drv = FakeCuMemDriver()
    arena = cumem({0: GIB, 1: GIB}, drv)
    early_report = {"early_bytes": {0: GIB, 1: GIB}, "early_made": {n: dict(m) for n, m in arena.made.items()}}
    try:
        report = km.release_to_plan(arena, {"numa_plan": PLAN, "segment_bytes": SEG}, "m0", early_report,
                                    snapshot=snapshot(1.5, 0.75, 0.75), rule=km.host_lend_rule())
        assert report["mem_available_gib"] == 3.5 and report["lend_gib"] == 1
        assert report["released_at_attach_bytes"] == {0: 2 * SEG, 1: 2 * SEG}
        assert arena.nbytes() == GIB and drv.live()["maps"] == 4 and len(arena.export()["numa"]["0"]) == 2
        for n in (0, 1):
            m = arena.made[n]
            assert (m["planned_bytes"], m["created_bytes"], m["created_share"], m["shrunk"]) == (2 * SEG, 2 * SEG,
                                                                                             1.0, False)
            assert (m["early_bytes"], m["released_at_attach_bytes"], m["released_by_watchdog_bytes"]) == (GIB,
                                                                                                    2 * SEG, 0)
        assert json.dumps(arena.made) and json.dumps(report, default=str)
        # an early arena short of the plan keeps what it has: shrunk, said
        short = km.release_to_plan(arena, {"numa_plan": dict(PLAN, growth_gib=0, floor_gib=0), "segment_bytes": SEG},
                                   "m0", early_report, snapshot=snapshot(1.5, 0.75, 0.75), rule=km.host_lend_rule())
        assert short["released_at_attach_bytes"] == {} and arena.made[0]["shrunk"] and arena.nbytes() == GIB
    finally:
        arena.close()


def test_the_watchdog_gives_segments_back_under_the_floor_and_all_of_them_past_half():
    drv = FakeCuMemDriver()
    arena = cumem({0: GIB, 1: GIB}, drv)
    state = {"available": 1.2, "free": {0: 0.2, 1: 0.6}}

    def memory():
        return state["available"] + sum(dog.released.values()) / GIB, dict(state["free"])

    dog = km.EarlyWatchdog(arena, "m0", 1.0, low_gib=0.5, high_gib=0.75, memory=memory)
    try:
        state["available"] = 2.0
        assert dog.check() == 0  # above the floor + low: nothing
        state["available"] = 1.2  # under 1.5: back to 1.75, a quarter GiB a segment, node 0's first (least free)
        assert dog.check() == 3 * SEG and dog.released == {0: 3 * SEG} and not dog.gave_up
        assert arena.segments(0) == 1 and arena.segments(1) == 4 and len(dog.events) == 3
        state["available"] = 0.0  # the engines took far more: past half of the early arena, all of it goes
        dog.check()
        assert dog.gave_up and arena.nbytes() == 0 and sum(dog.released.values()) == 2 * GIB
        assert dog.check() == 0 and dog.report()["gave_up"]
    finally:
        arena.close()


def test_serve_with_plan_b_makes_the_arena_before_its_engines_and_cuts_it_back_once_they_attached(monkeypatch,
                                                                                                capsys):
    drv = FakeCuMemDriver()
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv)
    real = km.host_lend_rule()
    phase = {"now": snapshot(4.0, 2.0, 2.0)}  # before the engines: 4 GiB available
    monkeypatch.setattr(km, "host_lend_rule", lambda: types.SimpleNamespace(
        PlanSettings=real.PlanSettings, plan_host_lend=real.plan_host_lend, read_snapshot=lambda: phase["now"],
        NodeSnapshot=real.NodeSnapshot, SocketSnapshot=real.SocketSnapshot))
    monkeypatch.setattr(km, "_available_and_free", lambda: (100.0, {0: 50.0, 1: 50.0}))  # a calm watchdog
    sleep = time.sleep

    def serving_sleep(seconds):  # the serving loop's first minute ends the test's mover
        if seconds == 60.0:
            raise KeyboardInterrupt
        sleep(seconds)

    monkeypatch.setattr(km.time, "sleep", serving_sleep)
    layout = muse_layout()
    path = short_socket_path("early")
    cfg = {"machine": "m0", "arena": "cumem", "segment_bytes": SEG, "numa_plan": PLAN, "early": EARLY,
           "devices_by_numa": {"0": [0, 1], "1": [2, 3]}, "layout": km.layout_doc(layout), "socket": path,
           "engines": 1, "attach_timeout_s": 30, "threads": 1}
    rc = []
    mover = threading.Thread(target=lambda: rc.append(km.serve(cfg, directory=False)), daemon=True)
    mover.start()
    deadline = time.monotonic() + 30
    while drv.live()["maps"] < 8 and time.monotonic() < deadline:  # the early arena, 4 + 4 segments, no engine yet
        sleep(0.01)
    assert drv.live()["maps"] == 8
    phase["now"] = snapshot(1.5, 0.75, 0.75)  # the engines loaded, the arena pinned
    links, errors, threads = engines_attaching(path, layout, (0, ))
    threads[0].join(30)
    mover.join(30)
    assert not errors and rc == [0], (errors, rc)
    export = links[0].export
    assert [len(export["numa"][n]) for n in ("0", "1")] == [2, 2]  # the engine got the arena already cut back
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    keys = [next(k for k in ("listening", "early_ready", "selftest", "serving") if k in line) for line in lines
            if any(k in line for k in ("listening", "early_ready", "selftest", "serving"))]
    assert keys == ["listening", "early_ready", "selftest", "serving"]
    start = next(line for line in lines if "selftest" in line)
    assert start["plan"]["released_at_attach_bytes"] == {"0": 2 * SEG, "1": 2 * SEG}
    assert start["plan"]["early"]["early_bytes"] == {"0": GIB, "1": GIB}
    assert start["numa"]["0"]["created_share"] == 1.0 and start["numa"]["0"]["early_bytes"] == GIB
    links[0].close()
