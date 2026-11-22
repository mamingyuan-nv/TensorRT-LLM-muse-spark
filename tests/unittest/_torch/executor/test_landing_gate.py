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
"""The landing gate's ordering rules (connectors/landing_gate.py), on a CPU model of CUDA streams.

What matters: a pass's compute never reads a prefix page before that page's own load landed -- when the next pass's
load lands first, when a load times out and its loader comes back late, when the host runs passes ahead of the GPU,
when one pass holds two loads, and when a release would wait on an event not recorded yet. Every case runs twice: with
the gate as written the compute reads the loaded bytes; with the one guard that case is about taken out it reads stale
bytes -- so each test can see the bug it guards against.

The model keeps CUDA's semantics where the gate depends on them: a stream runs its work in order; an event completes
when its stream reaches it; a stream wait on an event that was never recorded waits for nothing; a wait on the counter
holds the stream until the counter reaches the value. The GPU test (kv_cache_manager_v2_tests) repeats the cases on
real streams with byte compares.
"""

import itertools
import queue
import threading
import time

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG

TIMEOUT = 10.0
#: How long a case lets the compute run while a copy is still held: a gate as written keeps the read waiting, a
#: broken one lets it read the stale bytes within this window.
SETTLE_S = 0.5
_HANDLES = itertools.count(1)


class Device:
    def __init__(self):
        self.cond = threading.Condition()
        self.words = {}
        self.pages = {}

    def write(self, address, value):
        with self.cond:
            self.words[address] = value
            self.cond.notify_all()

    def wait_geq(self, address, value):
        with self.cond:
            self.cond.wait_for(lambda: self.words.get(address, 0) >= value, TIMEOUT)


class Stream:
    """Runs its work in order on its own thread."""

    _handles = {}

    def __init__(self, name):
        self.name = name
        self.cuda_stream = next(_HANDLES)
        Stream._handles[self.cuda_stream] = self
        self._work = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"model-stream-{name}")
        self._thread.start()

    def _run(self):
        while True:
            item = self._work.get()
            if item is None:
                return
            item()

    def enqueue(self, fn):
        self._work.put(fn)

    def wait_event(self, event):
        snapshot = event.snapshot()
        if snapshot is not None:  # a wait on an event never recorded waits for nothing
            self.enqueue(lambda: snapshot.wait(TIMEOUT))

    def drain(self):
        done = threading.Event()
        self.enqueue(done.set)
        assert done.wait(TIMEOUT), f"stream {self.name} did not drain"

    def close(self):
        self._work.put(None)
        self._thread.join(TIMEOUT)


class Event:
    def __init__(self):
        self._latest = None

    def record(self, stream):
        reached = threading.Event()
        self._latest = reached
        stream.enqueue(reached.set)

    def snapshot(self):
        return self._latest


class Ops:
    def __init__(self, device):
        self.device = device

    def wait_geq(self, stream, address, value):
        Stream._handles[stream].enqueue(lambda: self.device.wait_geq(address, value))

    def write(self, stream, address, value):
        Stream._handles[stream].enqueue(lambda: self.device.write(address, value))

    def wait_event(self, stream, event):
        stream.wait_event(event)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Bench:
    """One rank: the gate, the execution stream, a loader stream per load, and the pages."""

    def __init__(self, gate_cls=LG.LandingGate, **gate_kwargs):
        self.device = Device()
        self.release = Stream("release")
        self.exec = Stream("exec")
        self.loaders = []
        self.clock = Clock()
        self.gate = gate_cls(
            counter_address=0x1000,
            release_stream=self.release,
            event_factory=Event,
            ops=Ops(self.device),
            clock=self.clock,
            **gate_kwargs,
        )
        self.reads = {}

    def loader(self):
        stream = Stream(f"loader{len(self.loaders)}")
        self.loaders.append(stream)
        return stream

    def h2d(self, stream, page, data, hold=None):
        """Enqueue a host-to-device copy of `data` into `page` on `stream`, held until `hold` is set."""
        def copy():
            if hold is not None:
                assert hold.wait(TIMEOUT)
            self.device.pages[page] = data
        stream.enqueue(copy)

    def land(self, ticket, stream):
        """What the loader does after its copies: record the completion event on its stream and report it."""
        event = self.gate.event()
        event.record(stream)
        self.gate.landed(ticket, event)

    def compute(self, number, page, label, hold=None):
        """The pass's forward on the execution stream: wait for its release when it has loads, then read `page`."""
        if self.gate.has_loads(number):
            self.gate.wait_on(self.exec.cuda_stream, number)

        def read():
            if hold is not None:
                assert hold.wait(TIMEOUT)
            self.reads[label] = self.device.pages.get(page)
        self.exec.enqueue(read)

    def settle(self, expected):
        """Give the compute SETTLE_S to read while copies are still held (see SETTLE_S)."""
        deadline = time.monotonic() + SETTLE_S
        while len(self.reads) < expected and time.monotonic() < deadline:
            time.sleep(0.01)

    def finish(self):
        self.exec.drain()
        for stream in [self.release, self.exec, *self.loaders]:
            stream.close()


# ---- the guards, each taken out by a stand-in gate ----


class OutOfOrderGate(LG.LandingGate):
    """Releases any pass whose loads are in, not only the next one in order."""

    def _release_ready(self):
        for number in sorted(self._passes):
            entry = self._passes[number]
            if entry.closed and not entry.pending:
                for ticket in entry.tickets:
                    if ticket.event is not None:
                        self._ops.wait_event(self._release, ticket.event.raw)
                self._ops.write(self._release.cuda_stream, self._address, number)
                del self._passes[number]


class HostWriteGate(LG.LandingGate):
    """Releases a pass without loads by writing the counter itself (not on the release stream)."""

    def close_pass(self, number):
        with self._lock:
            entry = self._passes[number]
            entry.closed = True
            if not entry.tickets:
                self._host_device.write(self._address, number)  # a host store to the (mapped) word
                del self._passes[number]
                self._next_release = max(self._next_release, number + 1)
                return
            self._release_ready()


class FirstEventGate(LG.LandingGate):
    """Releases a pass once one of its loads landed."""

    def landed(self, ticket, event):
        with self._lock:
            ticket.event = event
            ticket.done = True
            entry = self._passes.get(ticket.pass_no)
            if entry is None:  # already released by the first one
                return
            entry.pending = 0
            for other in entry.tickets:
                other.done = True
            self._release_ready()


class NoClaimGate(LG.LandingGate):
    """Lets a loader the watchdog already released go on and copy."""

    def claim(self, ticket):
        ticket.owner = LG.LOADER
        return True


def run_both(case):
    """The case with the gate as written must read the loaded bytes; with its guard taken out, stale ones."""
    good = case(LG.LandingGate)
    assert good["ok"], good
    broken = case(case.broken_gate)
    assert not broken["ok"], f"taking out the guard did not show: {broken}"


# ---- the cases ----


def next_pass_lands_first(gate_cls):
    bench = Bench(gate_cls)
    late_a = threading.Event()
    n1 = bench.gate.begin_pass()
    t1 = bench.gate.add_load(n1, 101)
    bench.gate.close_pass(n1)
    n2 = bench.gate.begin_pass()
    t2 = bench.gate.add_load(n2, 102)
    bench.gate.close_pass(n2)
    bench.compute(n1, "A", "pass1")
    bench.compute(n2, "B", "pass2")
    la, lb = bench.loader(), bench.loader()
    assert bench.gate.claim(t2)
    bench.h2d(lb, "B", "loaded-B")
    bench.land(t2, lb)  # pass 2's load lands first
    assert bench.gate.claim(t1)
    bench.h2d(la, "A", "loaded-A", hold=late_a)
    bench.land(t1, la)
    bench.settle(1)
    late_a.set()
    bench.finish()
    return {"ok": bench.reads == {"pass1": "loaded-A", "pass2": "loaded-B"}, "reads": bench.reads}


next_pass_lands_first.broken_gate = OutOfOrderGate


def timed_out_load_and_its_late_loader(gate_cls):
    bench = Bench(gate_cls, watchdog_s=1.0)
    hold_compute = threading.Event()
    n1 = bench.gate.begin_pass()
    stuck = bench.gate.add_load(n1, 201)  # its loader is stuck before its copy
    bench.gate.close_pass(n1)
    bench.clock.now = 5.0
    assert bench.gate.scan() == [201] and bench.gate.failed(201)
    # Pass 1 is released failed (its output is discarded); its page is reused by pass 2's load.
    n2 = bench.gate.begin_pass()
    t2 = bench.gate.add_load(n2, 202)
    bench.gate.close_pass(n2)
    bench.compute(n2, "P", "pass2", hold=hold_compute)
    lb = bench.loader()
    assert bench.gate.claim(t2)
    bench.h2d(lb, "P", "loaded-pass2")
    bench.land(t2, lb)
    lb.drain()
    # The stuck loader comes back: it may copy only if it still owns its load.
    la = bench.loader()
    if bench.gate.claim(stuck):
        bench.h2d(la, "P", "stale-pass1")
    la.drain()
    hold_compute.set()
    bench.finish()
    return {"ok": bench.reads == {"pass2": "loaded-pass2"}, "reads": bench.reads, "lost": bench.gate.stats["lost_claims"]}


timed_out_load_and_its_late_loader.broken_gate = NoClaimGate


def host_runs_ahead(gate_cls):
    bench = Bench(gate_cls)
    bench.gate._host_device = bench.device
    late = threading.Event()
    n1 = bench.gate.begin_pass()
    t1 = bench.gate.add_load(n1, 301)
    bench.gate.close_pass(n1)
    bench.compute(n1, "A", "pass1")
    n2 = bench.gate.begin_pass()  # the host is a pass ahead: pass 2 has no load and closes at once
    bench.gate.close_pass(n2)
    bench.compute(n2, "A", "pass2-reads-A-too")
    la = bench.loader()
    assert bench.gate.claim(t1)
    bench.h2d(la, "A", "loaded-A", hold=late)
    bench.land(t1, la)
    bench.settle(1)
    late.set()
    bench.finish()
    return {"ok": bench.reads.get("pass1") == "loaded-A", "reads": bench.reads}


host_runs_ahead.broken_gate = HostWriteGate


def two_loads_in_one_pass(gate_cls):
    bench = Bench(gate_cls)
    late_b = threading.Event()
    n1 = bench.gate.begin_pass()
    ta = bench.gate.add_load(n1, 401)
    tb = bench.gate.add_load(n1, 402)
    bench.gate.close_pass(n1)
    bench.compute(n1, "A", "pass1-A")
    bench.compute(n1, "B", "pass1-B")
    la, lb = bench.loader(), bench.loader()
    assert bench.gate.claim(ta) and bench.gate.claim(tb)
    bench.h2d(la, "A", "loaded-A")
    bench.land(ta, la)
    bench.h2d(lb, "B", "loaded-B", hold=late_b)
    bench.land(tb, lb)
    bench.settle(2)
    late_b.set()
    bench.finish()
    return {"ok": bench.reads == {"pass1-A": "loaded-A", "pass1-B": "loaded-B"}, "reads": bench.reads}


two_loads_in_one_pass.broken_gate = FirstEventGate


class EarlyReleaseGate(LG.LandingGate):
    """Takes a load's report before its completion event is recorded (the gate as written refuses it)."""

    def landed(self, ticket, event):
        with self._lock:
            ticket.event = event
            ticket.done = True
            self._passes[ticket.pass_no].pending -= 1
            self._release_ready()


def release_waits_on_recorded_events_only(gate_cls):
    bench = Bench(gate_cls)
    late = threading.Event()
    n1 = bench.gate.begin_pass()
    t1 = bench.gate.add_load(n1, 501)
    bench.gate.close_pass(n1)
    bench.compute(n1, "A", "pass1")
    la = bench.loader()
    assert bench.gate.claim(t1)
    bench.h2d(la, "A", "loaded-A", hold=late)
    event = bench.gate.event()
    if gate_cls is EarlyReleaseGate:
        bench.gate.landed(t1, event)  # reported before the record: the release waits on an unrecorded event
        event.record(la)
    else:
        event.record(la)
        bench.gate.landed(t1, event)
    bench.settle(1)
    late.set()
    bench.finish()
    return {"ok": bench.reads == {"pass1": "loaded-A"}, "reads": bench.reads}


release_waits_on_recorded_events_only.broken_gate = EarlyReleaseGate


def test_the_next_pass_landing_first_cannot_release_the_earlier_pass():
    run_both(next_pass_lands_first)


def test_a_timed_out_load_is_released_failed_and_its_late_loader_writes_nothing():
    run_both(timed_out_load_and_its_late_loader)


def test_the_host_running_ahead_cannot_release_a_pass_early():
    run_both(host_runs_ahead)


def test_a_pass_with_two_loads_waits_for_both():
    run_both(two_loads_in_one_pass)


def test_a_release_waits_only_on_recorded_events():
    run_both(release_waits_on_recorded_events_only)


def test_the_gate_refuses_a_load_reported_before_its_event_is_recorded():
    bench = Bench()
    n1 = bench.gate.begin_pass()
    t1 = bench.gate.add_load(n1, 801)
    bench.gate.close_pass(n1)
    assert bench.gate.claim(t1)
    try:
        bench.gate.landed(t1, bench.gate.event())
    except RuntimeError as exc:
        assert "not recorded yet" in str(exc)
    else:
        raise AssertionError("an unrecorded completion event was accepted")
    bench.gate.loader_failed(t1)
    bench.finish()


def test_a_failed_load_releases_its_pass_and_marks_its_request():
    bench = Bench()
    n1 = bench.gate.begin_pass()
    t1 = bench.gate.add_load(n1, 601)
    bench.gate.close_pass(n1)
    bench.compute(n1, "A", "pass1")
    bench.gate.loader_failed(t1)
    bench.finish()
    assert bench.gate.failed(601) and bench.reads == {"pass1": None}
    bench.gate.forget(601)
    assert not bench.gate.failed(601)


def test_a_pass_holds_at_most_its_cap_and_events_come_back_to_the_pool():
    bench = Bench(cap_per_pass=2)
    n1 = bench.gate.begin_pass()
    tickets = [bench.gate.add_load(n1, 700 + i) for i in range(3)]
    assert tickets[2] is None
    bench.gate.close_pass(n1)
    la = bench.loader()
    events = []
    for ticket in tickets[:2]:
        assert bench.gate.claim(ticket)
        event = bench.gate.event()
        events.append(event)
        event.record(la)
        bench.gate.landed(ticket, event)
    bench.finish()
    # both released (their waits enqueued): the next loads get the same event objects back
    assert {id(bench.gate.event()), id(bench.gate.event())} == {id(e) for e in events}
