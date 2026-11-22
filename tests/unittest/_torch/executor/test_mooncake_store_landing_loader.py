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
"""The Mooncake store loader with the landing gate (a load its pass computes over while it is in flight).

What matters: the loader claims its ticket right before its first write to a device page and reports the load landed
once its copies are done, so the pass is released only after its bytes are in; a load the watchdog released before
its first copy writes nothing and is reported failed exactly once; a load that fails reports its ticket failed (its
pass goes on without it, its request restarts); the loader's report carries its CPU time per load.

On the CPU, through the worker's real loader thread and staging path, with the streams and the device modelled as in
test_mooncake_store_load_wait_pages.py and the gate's three stream operations mapped onto that model.
"""

import threading
import time

import pytest
from test_mooncake_store_load_wait_pages import (
    NUM_SLOTS,
    PAGE,
    FakeStream,
    make_harness,
    page_address,
    queue_load,
    wait_landed,
)

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

TIMEOUT = 10.0


class Words:
    """The gate's counter G on the modelled device."""

    def __init__(self):
        self.cond = threading.Condition()
        self.value = 0

    def write(self, value):
        with self.cond:
            self.value = value
            self.cond.notify_all()

    def wait_geq(self, value):
        with self.cond:
            self.cond.wait_for(lambda: self.value >= value, TIMEOUT)


class RawEvent:
    """A completion event on the model: recorded on a stream (None = the loader's, handle 0)."""

    def __init__(self, streams):
        self._streams = streams
        self.reached = None

    def record(self, stream):
        target = self._streams[0] if stream is None else stream
        self.reached = target.record()


class HarnessOps:
    def __init__(self, streams, words):
        self.streams = streams
        self.words = words

    def wait_geq(self, stream, address, value):
        self.streams[stream].enqueue(lambda: self.words.wait_geq(value))

    def write(self, stream, address, value):
        self.streams[stream].enqueue(lambda: self.words.write(value))

    def wait_event(self, stream, event):
        if event.reached is not None:  # never recorded: waits for nothing
            stream.wait(event.reached)


def gated(h, watchdog_s=60.0):
    """A landing gate over the harness's streams, handed to its worker."""
    words = Words()
    release = FakeStream("release")
    release.cuda_stream = 99
    h.streams[99] = release
    h.executor.cuda_stream = 98
    h.streams[98] = h.executor
    gate = LG.LandingGate(
        counter_address=0x10,
        release_stream=release,
        event_factory=lambda: RawEvent(h.streams),
        ops=HarnessOps(h.streams, words),
        watchdog_s=watchdog_s,
    )
    h.worker.set_landing_gate(gate)
    return gate, words, release


def read_after_release(h, gate, number, page):
    """The pass's read of `page` on the execution stream once it is released; returns what it read (a holder)."""
    seen = {}
    gate.wait_on(98, number)
    h.executor.enqueue(lambda: seen.__setitem__("bytes", h.device.bytes[page_address(page)]))
    return seen


def test_a_landing_load_releases_its_pass_only_after_its_copy(tmp_path, monkeypatch):
    with make_harness(tmp_path, monkeypatch, wait_pages=False) as h:
        gate, words, release = gated(h)
        try:
            number = gate.begin_pass()
            ticket = gate.add_load(number, 11)
            gate.close_pass(number)
            # As in a pass: its loads are queued (the batch start) before its forward and that forward's wait.
            queue_load(h, landing=ticket)
            seen = read_after_release(h, gate, number, PAGE)
            wait_landed(h.worker, 11)
            h.executor.drain()
            assert seen["bytes"] == b"loaded" and words.value == number
            assert gate.stats["landed"] == 1 and not gate.failed(11)
        finally:
            release.close()


def test_a_load_the_watchdog_released_copies_nothing_and_is_reported_failed_once(tmp_path, monkeypatch):
    with make_harness(tmp_path, monkeypatch, wait_pages=False) as h:
        gate, words, release = gated(h, watchdog_s=0.2)
        stuck = threading.Event()
        get = h.store.batch_get_into_multi_buffers

        def slow_get(keys, addresses, sizes):
            assert stuck.wait(TIMEOUT)  # the store read hangs past the watchdog
            return get(keys, addresses, sizes)

        h.store.batch_get_into_multi_buffers = slow_get
        try:
            number = gate.begin_pass()
            ticket = gate.add_load(number, 12)
            gate.close_pass(number)
            queue_load(h, reservation_id=12, landing=ticket)
            deadline = time.monotonic() + TIMEOUT
            while not gate.failed(12) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert gate.failed(12) and words.value == number  # released failed, without its bytes
            stuck.set()
            deadline = time.monotonic() + TIMEOUT
            while gate.stats["lost_claims"] == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            h.streams[0].drain()
            assert gate.stats["lost_claims"] == 1
            assert h.device.bytes[page_address(PAGE)] == b"old"  # the late loader wrote nothing
            failed = h.worker.get_failed_prefix_loads() + h.worker.get_failed_prefix_loads()
            assert failed == [12]
        finally:
            stuck.set()
            release.close()


@pytest.mark.parametrize("restart", ["1", None], ids=["restart_failed_loads", "without_restarting_failed_loads"])
def test_a_failed_load_fails_its_ticket_and_its_pass_goes_on(tmp_path, monkeypatch, restart):
    if restart is None:
        monkeypatch.delenv(worker_module.RESTART_FAILED_LOADS_ENV, raising=False)
    else:
        monkeypatch.setenv(worker_module.RESTART_FAILED_LOADS_ENV, restart)
    with make_harness(tmp_path, monkeypatch, wait_pages=False) as h:
        gate, words, release = gated(h)
        h.store.batch_get_into_multi_buffers = lambda keys, addresses, sizes: [-1 for _ in keys]
        try:
            number = gate.begin_pass()
            ticket = gate.add_load(number, 13)
            gate.close_pass(number)
            queue_load(h, reservation_id=13, landing=ticket)
            deadline = time.monotonic() + TIMEOUT
            while not gate.failed(13) and time.monotonic() < deadline:
                time.sleep(0.01)
            release.drain()
            assert gate.failed(13) and words.value == number
            assert gate.stats["loader_failed"] == 1
            deadline = time.monotonic() + TIMEOUT
            failed = []
            while not failed and time.monotonic() < deadline:
                failed = h.worker.get_failed_prefix_loads()
                time.sleep(0.01)
            assert failed == [13]
            h.worker._raise_load_error()  # never fatal for an in-pass load: its request restarts
        finally:
            release.close()


def test_the_loader_report_has_its_cpu_time_and_the_landings(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module, "LOAD_STATS_INTERVAL", 0.0)
    lines = []
    with make_harness(tmp_path, monkeypatch, wait_pages=False) as h:
        monkeypatch.setattr(worker_module.logger, "info", lambda message, *a, **k: lines.append(message))
        gate, words, release = gated(h)
        try:
            number = gate.begin_pass()
            ticket = gate.add_load(number, 14)
            gate.close_pass(number)
            queue_load(h, reservation_id=14, landing=ticket)
            wait_landed(h.worker, 14)
            deadline = time.monotonic() + TIMEOUT
            while not any(" loader 0: " in line for line in lines) and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            release.close()
    report = [line for line in lines if " loader 0: " in line][-1]
    assert "loader CPU per load mean" in report and "landing gate: 1 landed in flight, 0 lost" in report, report
    assert NUM_SLOTS  # the harness's pool, imported for its geometry


def test_the_memory_diagnostics_count_the_loads_whose_window_saw_an_allocator_event(tmp_path, monkeypatch):
    """TRTLLM_MOONCAKE_STORE_MEM_DIAG: an in-pass load's window runs from its claim to its landing, a parked load's
    from its first copy to its verification; a load whose window saw any of the four counters move is counted."""
    monkeypatch.setenv(worker_module.MEM_DIAG_ENV, "1")
    # In-pass load: claim (0), landing (1 device free in between); parked load: (5) and (5), nothing in between.
    values = iter([(0, 0, 0, 0), (1, 0, 0, 0), (5, 0, 0, 0), (5, 0, 0, 0)])
    monkeypatch.setattr(worker_module, "_memory_counters", lambda device_index: next(values))
    with make_harness(tmp_path, monkeypatch, wait_pages=False) as h:
        gate, words, release = gated(h)
        try:
            number = gate.begin_pass()
            ticket = gate.add_load(number, 11)
            gate.close_pass(number)
            queue_load(h, landing=ticket)
            wait_landed(h.worker, 11)
            queue_load(h, reservation_id=12, page=PAGE + 1)
            wait_landed(h.worker, 12)
            release.drain()
            loads = h.worker._mem_diag._loads
            assert loads["in-pass"] == [1, 1, [1, 0, 0, 0]]
            assert loads["parked"] == [1, 0, [0, 0, 0, 0]]
        finally:
            release.close()


def test_the_memory_line_every_interval(monkeypatch):
    """The per-rank line ctx_req_cost.py --fill reads: the four counters' deltas over the interval, and the loads whose
    own window saw any of them, by kind."""
    samples = iter([(0, 0, 0, 0), (2, 1, 0, 0)])
    monkeypatch.setattr(worker_module, "_memory_counters", lambda device_index: next(samples))
    diag = worker_module._MemDiag(interval_s=30.0)
    assert diag.report(0, 100.0) is None  # the first sample
    diag.window("in-pass", (0, 0, 0, 0), (1, 0, 0, 0))
    diag.window("parked", (3, 0, 0, 0), (3, 0, 0, 0))
    assert diag.report(0, 110.0) is None  # inside the interval: not even sampled
    assert diag.report(0, 131.0) == (
        "memory over 31 s: device frees +2, all-stream syncs +1, alloc retries +0, OOMs +0; inside loads: in-pass 1 of "
        "1 saw any (frees +1, syncs +0, retries +0, OOMs +0), parked 0 of 1 saw any (frees +0, syncs +0, retries +0, "
        "OOMs +0)"
    )
