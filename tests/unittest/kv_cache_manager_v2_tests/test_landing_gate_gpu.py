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
"""The landing gate on one GPU: a pass's compute reads its prefix pages only after their own load landed.

Real streams and events: each load's host-to-device copy is held late by a HostGate (a device-side spin on a
host-mapped flag the test releases), the pass's compute reads its page into an output on the execution stream after
the gate's wait (cuStreamWaitValue32 GEQ on the counter), and the output is compared byte for byte with what the
load brought. Both paths of the forward: eager (the wait enqueued right before the read) and captured (the read is a
CUDA graph captured beforehand, replayed after the wait enqueued in the eager prologue). Every case runs with the gate
as written, where the bytes match, and with the guard the case is about taken out, where the compute reads the page
before its load and the bytes differ -- so the test can see the bug.

The cases: the next pass's load lands first; a load times out and its loader comes back; the host runs a pass ahead;
a pass holds two loads; a release is enqueued before its completion event is recorded. And where the forward waits
(the KV connector manager's own hooks): a load whose sliding-window pages land last, after its full-attention
blocks -- layer 0, a sliding-window layer, still reads its window pages, and moving the wait to the first
full-attention layer (layer 1) makes it read them before they land.
"""

import os
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG  # noqa: E402
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PAGE = 1 << 20
#: How long a case lets the compute run while copies are still held (a gate as written keeps it waiting).
SETTLE_S = 0.5
#: HostGate's bail-out budget (~1 ms per iteration): far longer than any hold here, short enough that a mistake ends
#: in a failed compare rather than a hung job.
MAX_ITERS = 20_000


# ---- the guards, each taken out ----


class OutOfOrderGate(LG.LandingGate):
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
    def close_pass(self, number):
        with self._lock:
            entry = self._passes[number]
            entry.closed = True
            if not entry.tickets:
                self._counter.fill_(number)  # unordered with the release stream
                del self._passes[number]
                self._next_release = max(self._next_release, number + 1)
                return
            self._release_ready()


class FirstEventGate(LG.LandingGate):
    def landed(self, ticket, event):
        with self._lock:
            ticket.event = event
            ticket.done = True
            entry = self._passes.get(ticket.pass_no)
            if entry is None:
                return
            entry.pending = 0
            for other in entry.tickets:
                other.done = True
            self._release_ready()


class NoClaimGate(LG.LandingGate):
    def claim(self, ticket):
        ticket.owner = LG.LOADER
        return True


class EarlyReleaseGate(LG.LandingGate):
    def landed(self, ticket, event):
        with self._lock:
            ticket.event = event
            ticket.done = True
            self._passes[ticket.pass_no].pending -= 1
            self._release_ready()


# ---- the bench ----


class Bench:
    live: list = []

    def __init__(self, gate_cls, captured, pages, graphs=(), **gate_kwargs):
        from cuda_test_utils import init_cuda_once
        from kernels import HostGate

        init_cuda_once()
        Bench.live.append(self)
        # Everything that synchronizes the device (pinned allocations, the spin kernel's module load) happens here,
        # before any pass's wait is enqueued: with a wait pending, such a call waits for the very pass whose release
        # it would precede -- a deadlock (the loader's rule in production: no synchronizing call while a claim is held).
        self._holds = [HostGate() for _ in range(3)]
        warm = torch.cuda.Stream()
        self._holds[0].block_stream(warm.cuda_stream, 1)
        warm.synchronize()
        self._streams = [torch.cuda.Stream() for _ in range(4)]
        self.captured = captured
        self.now = 0.0
        self.pages = torch.zeros(pages, PAGE, dtype=torch.uint8, device="cuda")
        self.outs = {}
        self.graphs = {}
        self.hosts = []
        self.exec = torch.cuda.Stream()
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.gate = gate_cls(
            counter_address=counter.data_ptr(),
            release_stream=torch.cuda.Stream(),
            event_factory=lambda: torch.cuda.Event(),
            clock=lambda: self.now,
            **gate_kwargs,
        )
        self.gate._counter = counter
        for page, label in graphs:  # captured before any stream is held, at fixed addresses
            out = torch.zeros(PAGE, dtype=torch.uint8, device="cuda")
            self.outs[label] = out
            if captured:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out.copy_(self.pages[page])
                self.graphs[label] = graph
        torch.cuda.synchronize()

    def data(self, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.randint(0, 256, (PAGE,), dtype=torch.uint8, generator=generator).pin_memory()

    def hold(self, stream):
        """Hold `stream` until the returned gate is released (gates made up front: see __init__)."""
        gate = self._holds.pop()
        self.hosts.append(gate)
        gate.block_stream(stream.cuda_stream, MAX_ITERS)
        return gate

    def copy(self, page, data, hold=True):
        """A loader stream copying `data` into `page`, held (when `hold`) until the returned gate is released."""
        stream = self._streams.pop()
        gate = self.hold(stream) if hold else None
        with torch.cuda.stream(stream):
            self.pages[page].copy_(data, non_blocking=True)
        return stream, gate

    def land(self, ticket, stream):
        event = self.gate.event()
        event.record(stream)
        self.gate.landed(ticket, event)

    def compute(self, number, page, label):
        """The pass's read of `page` on the execution stream, after the gate's wait when the pass has loads."""
        if self.gate.has_loads(number):
            self.gate.wait_on(self.exec.cuda_stream, number)
        with torch.cuda.stream(self.exec):
            if self.captured:
                self.graphs[label].replay()
            else:
                self.outs[label].copy_(self.pages[page])
        done = torch.cuda.Event()
        done.record(self.exec)
        return done

    def settle(self, done):
        deadline = time.monotonic() + SETTLE_S
        while not done.query() and time.monotonic() < deadline:
            time.sleep(0.005)

    def finish(self):
        for gate in self.hosts:
            gate.release()
        torch.cuda.synchronize()
        for gate in self.hosts + self._holds:
            gate.close()

    def equal(self, label, data):
        return torch.equal(self.outs[label].cpu(), data)


# ---- the cases (each returns whether every read got its load's bytes) ----


def next_pass_lands_first(gate_cls, captured):
    b = Bench(gate_cls, captured, 2, graphs=[(0, "p1"), (1, "p2")])
    a, bb = b.data(1), b.data(2)
    n1 = b.gate.begin_pass(); t1 = b.gate.add_load(n1, 1); b.gate.close_pass(n1)
    n2 = b.gate.begin_pass(); t2 = b.gate.add_load(n2, 2); b.gate.close_pass(n2)
    d1 = b.compute(n1, 0, "p1")
    b.compute(n2, 1, "p2")
    assert b.gate.claim(t2)
    s2, _ = b.copy(1, bb, hold=False)
    b.land(t2, s2)  # pass 2's load lands first
    assert b.gate.claim(t1)
    s1, g1 = b.copy(0, a)
    b.land(t1, s1)
    b.settle(d1)
    g1.release()
    b.finish()
    return b.equal("p1", a) and b.equal("p2", bb)


def timed_out_load_and_its_late_loader(gate_cls, captured):
    b = Bench(gate_cls, captured, 1, graphs=[(0, "p2")], watchdog_s=1.0)
    stale, fresh = b.data(3), b.data(4)
    n1 = b.gate.begin_pass(); stuck = b.gate.add_load(n1, 31); b.gate.close_pass(n1)
    b.now = 5.0
    assert b.gate.scan() == [31] and b.gate.failed(31)
    n2 = b.gate.begin_pass(); t2 = b.gate.add_load(n2, 32); b.gate.close_pass(n2)
    hold_exec = b.hold(b.exec)  # pass 2's compute runs only after the stale loader had its chance
    b.compute(n2, 0, "p2")
    assert b.gate.claim(t2)
    s2, _ = b.copy(0, fresh, hold=False)
    b.land(t2, s2)
    s2.synchronize()
    if b.gate.claim(stuck):  # the stuck loader comes back
        s1, _ = b.copy(0, stale, hold=False)
        s1.synchronize()
    hold_exec.release()
    b.finish()
    return b.equal("p2", fresh)


def host_runs_ahead(gate_cls, captured):
    b = Bench(gate_cls, captured, 1, graphs=[(0, "p1")])
    a = b.data(5)
    n1 = b.gate.begin_pass(); t1 = b.gate.add_load(n1, 51); b.gate.close_pass(n1)
    d1 = b.compute(n1, 0, "p1")
    n2 = b.gate.begin_pass(); b.gate.close_pass(n2)  # a pass ahead, without loads
    assert b.gate.claim(t1)
    s1, g1 = b.copy(0, a)
    b.land(t1, s1)
    b.settle(d1)
    g1.release()
    b.finish()
    return b.equal("p1", a)


def two_loads_in_one_pass(gate_cls, captured):
    b = Bench(gate_cls, captured, 2, graphs=[(0, "pa"), (1, "pb")])
    a, bb = b.data(6), b.data(7)
    n1 = b.gate.begin_pass()
    ta = b.gate.add_load(n1, 61); tb = b.gate.add_load(n1, 62)
    b.gate.close_pass(n1)
    b.compute(n1, 0, "pa")
    d = b.compute(n1, 1, "pb")
    assert b.gate.claim(ta) and b.gate.claim(tb)
    sa, _ = b.copy(0, a, hold=False)
    b.land(ta, sa)
    sb, gb = b.copy(1, bb)
    b.land(tb, sb)
    b.settle(d)
    gb.release()
    b.finish()
    return b.equal("pa", a) and b.equal("pb", bb)


def release_waits_on_recorded_events_only(gate_cls, captured):
    b = Bench(gate_cls, captured, 1, graphs=[(0, "p1")])
    a = b.data(8)
    n1 = b.gate.begin_pass(); t1 = b.gate.add_load(n1, 81); b.gate.close_pass(n1)
    d1 = b.compute(n1, 0, "p1")
    assert b.gate.claim(t1)
    s1, g1 = b.copy(0, a)
    event = b.gate.event()
    if gate_cls is EarlyReleaseGate:
        b.gate.landed(t1, event)  # the release waits on an event not recorded yet
        event.record(s1)
    else:
        event.record(s1)
        b.gate.landed(t1, event)
    b.settle(d1)
    g1.release()
    b.finish()
    return b.equal("p1", a)


# ---- where the forward waits (the connector manager's hooks, as written and with the wait moved) ----

#: Muse Spark: layer 0 is sliding-window (it reads the loaded window pages), layer 1 the first full-attention layer.
FIRST_FULL_ATTENTION = 1


class Hooks:
    """The KV connector manager's in-pass wait, its own code: the decoder layers' pre-hook and the graph-replay
    announcement, over the pass `number` the batch start opened."""

    layer_pre_hook = KvCacheConnectorManager.layer_pre_hook
    before_graph_replay = KvCacheConnectorManager.before_graph_replay
    _wait_for_landing = KvCacheConnectorManager._wait_for_landing

    def __init__(self, gate, number):
        self.worker = SimpleNamespace(wait_for_layer_load=lambda layer_idx, stream: None)
        self._landing_gate = gate
        self._landing_open = number
        self._landing_waited = False
        self._landing_waits = {}
        self._landing_stats = defaultdict(int)

    def at_segment(self, layer):
        """Between the captured segments of a breakable graph (eager breaks): nothing to do as written."""


class WaitAtFirstFullAttention(Hooks):
    """The guard taken out: the wait moved to the first full-attention layer."""

    def layer_pre_hook(self, module, *args):
        if module.layer_idx == FIRST_FULL_ATTENTION:
            self._wait_for_landing("eager")

    def before_graph_replay(self):
        pass

    def at_segment(self, layer):
        if layer == FIRST_FULL_ATTENTION:
            self._wait_for_landing("captured")


def window_pages_land_last(hooks_cls, captured):
    """One load writes a full-attention block (read by layer 1) and then, held, a window page (read by layer 0)."""
    b = Bench(LG.LandingGate, captured, 2, graphs=[(0, "window"), (1, "full")])
    window, full = b.data(9), b.data(10)
    n1 = b.gate.begin_pass(); t1 = b.gate.add_load(n1, 91); b.gate.close_pass(n1)
    hooks = hooks_cls(b.gate, n1)
    layers = [(0, "window"), (1, "full")]  # layer index == the page it reads
    with torch.cuda.stream(b.exec):
        if captured:
            hooks.before_graph_replay()
            for layer, (_, label) in enumerate(layers):
                hooks.at_segment(layer)
                b.graphs[label].replay()
        else:
            for layer, (page, label) in enumerate(layers):
                hooks.layer_pre_hook(SimpleNamespace(layer_idx=layer))
                b.outs[label].copy_(b.pages[page])
    done = torch.cuda.Event()
    done.record(b.exec)
    assert b.gate.claim(t1)
    stream = b._streams.pop()
    with torch.cuda.stream(stream):
        b.pages[1].copy_(full, non_blocking=True)  # the full-attention block lands first
    held = b.hold(stream)
    with torch.cuda.stream(stream):
        b.pages[0].copy_(window, non_blocking=True)  # the window page last
    b.land(t1, stream)
    b.settle(done)
    held.release()
    b.finish()
    return b.equal("window", window) and b.equal("full", full)


CASES = [
    (next_pass_lands_first, OutOfOrderGate),
    (timed_out_load_and_its_late_loader, NoClaimGate),
    (host_runs_ahead, HostWriteGate),
    (two_loads_in_one_pass, FirstEventGate),
    (release_waits_on_recorded_events_only, EarlyReleaseGate),
]


def run(case, gate_cls, captured):
    """Run a case; whatever happens, release every hold it placed (a held stream would hang what follows)."""
    Bench.live = []
    try:
        return case(gate_cls, captured)
    finally:
        for bench in Bench.live:
            for gate in bench.hosts + bench._holds:
                if gate._host_ptr:  # not closed by the case's finish() yet
                    gate.release()
        torch.cuda.synchronize()


@pytest.mark.timeout(300)
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
def test_window_pages_landing_last_are_read_after_the_wait(captured):
    assert run(window_pages_land_last, Hooks, captured), (
        "with the wait at the first decoder layer layer 0 read stale bytes"
    )
    assert not run(window_pages_land_last, WaitAtFirstFullAttention, captured), (
        "with the wait moved to the first full-attention layer layer 0 still read its window pages"
    )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
@pytest.mark.parametrize("case, broken", CASES, ids=[c.__name__ for c, _ in CASES])
def test_the_compute_reads_its_load_and_the_test_sees_the_missing_guard(case, broken, captured):
    assert run(case, LG.LandingGate, captured), "with the gate as written the pass read bytes that were not its load's"
    assert not run(case, broken, captured), f"with {broken.__name__} the pass still read its load's bytes"
