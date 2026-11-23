# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the overlap loop's host phase timer (host_phase_timer.py): phases, critical window, GPU gap probe,
collective timing, environment parsing. No GPU."""

import importlib.util
import os
import sys

import pytest

# The module imports only the standard library (torch and the logger lazily), so it is loaded from its file: the test
# then runs without the package's native bindings.
_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "tensorrt_llm", "_torch", "pyexecutor",
                     "host_phase_timer.py")
_spec = importlib.util.spec_from_file_location("_host_phase_timer_under_test", os.path.abspath(_PATH))
hpt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = hpt  # dataclasses resolve the module by name
_spec.loader.exec_module(hpt)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1e3


def _timer(window=4, slow_ms=30.0, probe=None):
    clock = FakeClock()
    lines = []
    timer = hpt.HostPhaseTimer(window, slow_ms=slow_ms, rank=3, clock=clock, log=lines.append, gap_probe=probe)
    return timer, clock, lines


def _iteration(timer, clock, it, head_ms=1.0, schedule_ms=2.0, forward_ms=4.0, wait_ms=20.0, tail_ms=3.0,
               ids=(1, 2, 3), with_wait=True):
    timer.begin(it)
    clock.advance(head_ms)
    timer.mark("head")
    clock.advance(schedule_ms)
    timer.mark("schedule")
    timer.mark("can_queue")
    timer.mark("resources")
    timer.mark("pre_forward")
    timer.note_batch(ids)
    clock.advance(forward_ms)
    timer.mark("forward")
    timer.note_launch()
    if with_wait:
        timer.mark("update")
        clock.advance(wait_ms)
        timer.mark("wait")
        timer.note_wait_done()
    clock.advance(1.0)
    timer.mark("update")
    timer.mark("mid")
    timer.mark("sample")
    timer.mark("process_prev")
    clock.advance(tail_ms)
    timer.mark("tail")
    timer.end()


def test_phases_and_critical_window():
    timer, clock, lines = _timer(window=100)
    _iteration(timer, clock, 0)
    _iteration(timer, clock, 1)
    rec0, rec1 = timer._records[0], timer._records[1]
    idx = hpt.PHASES.index
    assert rec0.phases[idx("head")] == pytest.approx(1e-3)
    assert rec0.phases[idx("schedule")] == pytest.approx(2e-3)
    assert rec0.phases[idx("forward")] == pytest.approx(4e-3)
    assert rec0.phases[idx("wait")] == pytest.approx(20e-3)
    assert rec0.crit is None  # no wait before the first launch
    # crit of iteration 1 = after the wait of 0: update 1 + tail 3, then head 1 + schedule 2 + forward 4 = 11 ms.
    assert rec1.crit == pytest.approx(11e-3)
    assert not lines  # below the slow threshold, window not full


def test_slow_line_and_batch_change():
    timer, clock, lines = _timer(window=100, slow_ms=10.0)
    _iteration(timer, clock, 0, ids=(1, 2, 3))
    _iteration(timer, clock, 1, schedule_ms=40.0, ids=(1, 2, 4, 5))
    assert len(lines) == 1
    line = lines[0]
    assert "host-phase slow it=1 rank=3" in line
    assert "schedule 40.0" in line
    assert "joined 2 left 1" in line and "batch 4" in line


def test_slow_lines_rate_limited_per_window():
    timer, clock, lines = _timer(window=1000, slow_ms=1.0)
    timer.slow_max = 2
    for it in range(6):
        _iteration(timer, clock, it)
    assert sum("slow" in s for s in lines) == 2


def test_summary_counts_dropped_detail_lines():
    timer, clock, lines = _timer(window=4, slow_ms=1.0)
    timer.slow_max = 1
    for it in range(8):
        _iteration(timer, clock, it)
    summaries = [s for s in lines if s.startswith("host-phase rank=3")]
    assert len(summaries) == 2
    # each critical window is 11 ms (the first iteration has none): one detail line a window, the rest held back
    assert "detail lines 1 logged, 2 dropped (dropped crit max 11.0 ms)" in summaries[0]
    assert "detail lines 1 logged, 3 dropped (dropped crit max 11.0 ms)" in summaries[1]
    assert summaries[0].index("detail lines") < summaries[0].index("phase mean/p90/max ms:")
    quiet, qclock, quiet_lines = _timer(window=4)
    for it in range(4):
        _iteration(quiet, qclock, it)
    assert "detail lines 0 logged, 0 dropped;" in quiet_lines[-1]


def test_summary_every_window():
    timer, clock, lines = _timer(window=4)
    for it in range(8):
        _iteration(timer, clock, it, ids=(1, 2) if it % 2 else (1, 3))
    summaries = [s for s in lines if s.startswith("host-phase rank=3")]
    assert len(summaries) == 2
    s = summaries[1]
    assert "it=4..7 n=4" in s and "crit ms p50 11.0" in s
    assert "batch-change iters 4" in s
    assert "phase mean/p90/max ms:" in s and "wait 20.00/20.00/20.0" in s
    assert len(timer._records) <= 16


class FakeEvent:
    """A timing event whose completion time the test sets; elapsed_time in ms like torch."""

    log = []

    def __init__(self):
        self.t = None
        self.done = False

    def record(self):
        FakeEvent.log.append(self)
        self.done = False

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return (other.t - self.t) * 1e3


def test_gpu_gap_probe_pairs_and_lazy_read():
    FakeEvent.log = []
    probe = hpt.GpuGapProbe(FakeEvent)
    probe.record_start(0)  # no previous end: no pair
    probe.record_end()
    probe.record_start(1)
    end0, start1 = FakeEvent.log[1], FakeEvent.log[2]
    assert probe.poll() == []  # not completed yet
    end0.t, end0.done = 1.000, True
    start1.t, start1.done = 1.0025, True
    out = probe.poll()
    assert len(out) == 1 and out[0][0] == 1 and out[0][1] == pytest.approx(2.5e-3)
    # events are reused
    probe.record_end()
    assert FakeEvent.log[-1] in (end0, start1)


def test_gpu_gap_probe_skips_capture_and_bounds_pending():
    FakeEvent.log = []
    probe = hpt.GpuGapProbe(FakeEvent, depth=2, capturing=lambda: True)
    probe.record_end()
    probe.record_start(0)
    assert FakeEvent.log == []
    probe = hpt.GpuGapProbe(FakeEvent, depth=2)
    for it in range(10):
        probe.record_end()
        probe.record_start(it)
    assert len(probe._pending) == 2


def test_timer_attaches_gaps_and_counts_late():
    FakeEvent.log = []
    probe = hpt.GpuGapProbe(FakeEvent)
    timer, clock, lines = _timer(window=3, probe=probe)
    gpu_t = 0.0
    for it in range(3):
        timer.begin(it)
        probe.record_start(it)  # GPU reaches it 4 ms after the previous step ended only at it == 2
        start = FakeEvent.log[-1]
        start.t, start.done = gpu_t + (0.004 if it == 2 else 0.0), True
        timer.mark("forward")
        timer.note_launch()
        gpu_t = start.t + 0.050
        probe.record_end()
        end = FakeEvent.log[-1]
        end.t, end.done = gpu_t, True
        timer.mark("tail")
        timer.end()
    assert timer._records[1].gap == pytest.approx(0.0)
    assert timer._records[2].gap == pytest.approx(4e-3)
    assert "late 1/2" in lines[-1]


class FakeDist:
    def __init__(self, clock):
        self.clock = clock
        self.calls = 0

    def tp_allgather(self, obj):
        self.calls += 1
        self.clock.advance(5.0)
        return [obj, obj]


def test_collective_timer_charges_next_phase_and_uninstalls():
    timer, clock, lines = _timer(window=100)
    dist = FakeDist(clock)
    ct = hpt.CollectiveTimer(dist, timer, clock=clock)
    assert ct.install() == ["tp_allgather"]
    timer.begin(0)
    timer.mark("head")
    assert dist.tp_allgather(7) == [7, 7]  # inside the schedule phase
    timer.mark("schedule")
    rec = timer._cur
    i = hpt.PHASES.index("schedule")
    assert rec.coll_calls[i] == 1 and rec.coll_time[i] == pytest.approx(5e-3)
    assert rec.phases[i] == pytest.approx(5e-3)
    ct.uninstall()
    assert "tp_allgather" not in vars(dist)
    dist.tp_allgather(1)
    assert rec.coll_calls[i] == 1


def test_from_env(monkeypatch):
    assert hpt.from_env(0, environ={}) is None
    assert hpt.from_env(0, environ={hpt.ENV_WINDOW: "0"}) is None
    timer = hpt.from_env(5, environ={hpt.ENV_WINDOW: "200", hpt.ENV_SLOW_MS: "45", hpt.ENV_GPU_GAP: "0"})
    assert timer.window == 200 and timer.slow_s == pytest.approx(0.045) and timer.rank == 5
    assert timer.gap_probe is None
    clock = FakeClock()
    dist = FakeDist(clock)
    hpt.from_env(0, dist=dist, environ={hpt.ENV_WINDOW: "10", hpt.ENV_GPU_GAP: "0", hpt.ENV_COLLECTIVES: "1"})
    assert "tp_allgather" in vars(dist)
    with pytest.raises(ValueError):
        hpt.from_env(0, environ={hpt.ENV_WINDOW: "x"})


def test_sub_timers_are_summed_per_window_and_only_inside_an_iteration():
    """``sub(name)``: the executor's hooks inside the phases (the KV connector's, the unified pool's), each one's mean
    and max ms per step and calls per step on the summary line, before the phase part (the readouts parse that one to
    the end of the line); a hook timed outside an iteration (warm-up, between end and begin) counts nowhere."""
    timer, clock, lines = _timer(window=2)
    timer.note_sub("outside", 0.5)
    for it in range(2):
        timer.begin(it)
        with timer.sub("start_batch"):
            clock.advance(3.0 if it == 0 else 1.0)
        with timer.sub("layer_hooks"):
            clock.advance(0.5)
        with timer.sub("layer_hooks"):
            clock.advance(0.5)
        timer.mark("head")
        timer.end()
    summary, = [s for s in lines if s.startswith("host-phase rank=3")]
    subs = summary[summary.index("subs ms/step"):summary.index("phase mean/p90/max ms:")]
    assert "layer_hooks 1.00/0.5 (2.0)" in subs and "start_batch 2.00/3.0 (1.0)" in subs
    assert "outside" not in summary
    assert timer._subs == {}  # the next window starts empty


def test_thread_cpu_is_reported_by_kind_of_thread_from_the_second_window(monkeypatch):
    timer, clock, lines = _timer(window=1)
    snaps = iter([
        {1: ("kvpool-ctx-save-0", 1.0), 2: ("MainThread", 5.0), 4: ("mooncake-store-loader-1", 2.0)},
        {1: ("kvpool-ctx-save-0", 1.5), 2: ("MainThread", 5.2), 3: ("mooncake-store-loader-0", 0.3),
         4: ("mooncake-store-loader-1", 2.1)},
    ])
    monkeypatch.setattr(hpt, "_thread_cpu", lambda: next(snaps))
    for it in range(2):
        timer.begin(it)
        clock.advance(1000.0)
        timer.mark("head")
        timer.end()
    first, second = [s for s in lines if s.startswith("host-phase rank=3")]
    assert "threads cpu" not in first  # no window to difference against yet
    cpu = second[second.index("threads cpu ms/s: "):second.index("; phase mean/p90/max ms:")]
    assert cpu == "threads cpu ms/s: kvpool-ctx-save 500, mooncake-store-loader 400, MainThread 200"


def test_thread_groups_and_the_real_proc_read():
    assert hpt._thread_group("kvpool-ctx-save-3") == "kvpool-ctx-save"
    assert hpt._thread_group("mooncake-store-loader-12") == "mooncake-store-loader"
    assert hpt._thread_group("MainThread") == "MainThread" and hpt._thread_group("1234") == "1234"
    import threading

    snap = hpt._thread_cpu()
    if os.path.isdir("/proc/self/task"):
        name, cpu = snap[threading.get_native_id()]
        assert name == threading.current_thread().name and cpu >= 0.0
