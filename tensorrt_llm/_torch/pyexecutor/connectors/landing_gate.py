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
"""The landing gate: a pass may compute over prefix pages whose load is still in flight (M2 step 2).

A request whose prefix loads from the pool today parks for the pass that binds it: its load cannot land before that
pass's forward is enqueued. With the gate the request computes in its bind pass, and the forward waits on the GPU, not
on the host, for its load: the execution stream waits until a per-rank counter G reaches the pass's number before the
first layer that reads the prefix (gen_dep16_opt/04_impl/CTX_RUNTIME.md section 9.5).

Rules, each one a hazard a test makes visible when it is taken out:
  * G is a device word that only ever grows, and only the release stream writes it -- never the host (the host runs a
    pass ahead of the GPU; a host store could release a pass whose load is still in flight).
  * Releases go onto the release stream in pass order, one per pass, through a host-side sequencer: pass N's release
    (wait on each of its loads' completion events, then write G = N) is enqueued only once every one of those events
    has been recorded -- a stream wait on an event not yet recorded waits for nothing -- and only after pass N-1's
    release. A pass without loads still releases, in order, so G keeps pace. The stream being FIFO, a later pass whose
    load lands first cannot release an earlier one.
  * Each load is released by exactly one of its loader or the watchdog: a compare-and-swap on the load's ticket before
    its first host-to-device copy. A watchdog that wins (the copy was never enqueued) releases the load failed and its
    request restarts -- its output and KV are never used; a loader that lost enqueues nothing.
  * A completion event goes back to the pool only once the release that waits on it has been enqueued (a later
    record does not affect an enqueued wait), and is not recorded again before that.

Thread-safe: the executor thread opens and closes passes and enqueues the waits, loader threads claim and land loads,
the watchdog thread times them out. The CUDA calls go through `StreamOps`, which the CPU tests stand in for.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

NONE, LOADER, WATCHDOG = 0, 1, 2
_OWNERS = ("none", "loader", "watchdog")

#: Set to 1 for in-pass prefix loads (default off): under attention DP with bind-time prefetch
#: (TRTLLM_SCHED_BIND_PREFETCH) and page waits (TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES), a request bound to a rank that
#: would otherwise idle computes its first chunk in its bind pass, over its prefix load still in flight; the pass's
#: forward waits on the GPU before its first decoder layer (PyExecutor._init_in_pass_loads).
IN_PASS_LOADS_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_LOADS"
#: At most this many in-pass loads per pass on a rank (default 2).
IN_PASS_MAX_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_MAX"
#: A load whose copy has not started this many seconds after its pass opened is released failed (default 2.0).
IN_PASS_WATCHDOG_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_WATCHDOG_S"


def _driver():
    try:
        from cuda.bindings import driver
    except ImportError:  # older cuda-python
        from cuda import cuda as driver
    return driver


def _check(drv, result) -> None:
    err = result[0] if isinstance(result, tuple) else result
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"landing gate: CUDA driver call failed with {err}")


class StreamOps:
    """The gate's three stream operations (cuStreamWaitValue32 GEQ, cuStreamWriteValue32, a stream wait on an event)."""

    def wait_geq(self, stream: int, address: int, value: int) -> None:
        drv = _driver()
        _check(
            drv,
            drv.cuStreamWaitValue32(
                drv.CUstream(int(stream)),
                drv.CUdeviceptr(int(address)),
                int(value),
                drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
            ),
        )

    def write(self, stream: int, address: int, value: int) -> None:
        drv = _driver()
        _check(
            drv,
            drv.cuStreamWriteValue32(
                drv.CUstream(int(stream)),
                drv.CUdeviceptr(int(address)),
                int(value),
                drv.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT,
            ),
        )

    def wait_event(self, stream, event) -> None:
        stream.wait_event(event)


class GateEvent:
    """A load's completion event, as the gate hands it out: it knows whether it has been recorded, so a release is
    never enqueued on an event not recorded yet (a stream wait on one waits for nothing)."""

    __slots__ = ("raw", "recorded")

    def __init__(self, raw):
        self.raw = raw
        self.recorded = False

    def record(self, stream) -> None:
        self.raw.record(stream)
        self.recorded = True


@dataclass
class LoadTicket:
    """One in-flight load of one pass."""

    pass_no: int
    reservation_id: int
    issued_at: float
    owner: int = NONE
    event: Optional[GateEvent] = None
    done: bool = False


@dataclass
class _Pass:
    number: int
    tickets: List[LoadTicket] = field(default_factory=list)
    pending: int = 0
    closed: bool = False


class LandingGate:
    """Per-rank release of passes that compute over in-flight loads. See the module docstring for the rules."""

    def __init__(
        self,
        *,
        counter_address: int,
        release_stream,
        event_factory: Callable[[], object],
        ops: Optional[StreamOps] = None,
        cap_per_pass: int = 2,
        watchdog_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        """`counter_address`: device address of the int32 G (zero at start); `release_stream`: the stream every
        release goes onto (a torch.cuda.Stream or a stand-in with `cuda_stream` and `wait_event`)."""
        self._lock = threading.Lock()
        self._address = int(counter_address)
        self._release = release_stream
        self._ops = ops or StreamOps()
        self._new_event = event_factory
        self._pool: List[object] = []
        self._cap = max(1, int(cap_per_pass))
        self._watchdog_s = float(watchdog_s)
        self._clock = clock
        self._next_pass = 1
        self._next_release = 1
        self._passes: Dict[int, _Pass] = {}
        self._failed: set = set()
        self.stats = {"passes": 0, "loads": 0, "landed": 0, "loader_failed": 0, "watchdog": 0, "lost_claims": 0}

    @property
    def counter_address(self) -> int:
        return self._address

    # ---- the executor thread ----

    def begin_pass(self) -> int:
        """Open the next pass (one per forward); returns its number N."""
        with self._lock:
            number = self._next_pass
            self._next_pass += 1
            self._passes[number] = _Pass(number)
            self.stats["passes"] += 1
            return number

    def add_load(self, number: int, reservation_id: int) -> Optional[LoadTicket]:
        """Register an in-flight load pass `number` computes over; None when the pass already holds `cap_per_pass`."""
        with self._lock:
            entry = self._passes[number]
            if entry.closed or len(entry.tickets) >= self._cap:
                return None
            ticket = LoadTicket(number, reservation_id, self._clock())
            entry.tickets.append(ticket)
            entry.pending += 1
            self.stats["loads"] += 1
            return ticket

    def close_pass(self, number: int) -> None:
        """No more loads for pass `number`; its release goes out (in order) once they all land or fail."""
        with self._lock:
            self._passes[number].closed = True
            self._release_ready()

    def has_loads(self, number: int) -> bool:
        with self._lock:
            entry = self._passes.get(number)
            return bool(entry and entry.tickets)

    def wait_on(self, stream: int, number: int) -> None:
        """Make the work enqueued on `stream` after this call wait until pass `number` is released (no CPU block)."""
        self._ops.wait_geq(stream, self._address, number)

    def outcome(self, ticket: LoadTicket) -> Optional[bool]:
        """None while the load is in flight; True once it landed (its completion event is recorded, so its pass's
        release follows its bytes), False once it was released without them (watchdog or loader failure)."""
        with self._lock:
            if not ticket.done:
                return None
            return ticket.event is not None

    def failed(self, reservation_id: int) -> bool:
        """Whether a load was released without its bytes (watchdog or loader failure): its request must restart."""
        with self._lock:
            return reservation_id in self._failed

    def forget(self, reservation_id: int) -> None:
        with self._lock:
            self._failed.discard(reservation_id)

    # ---- loader threads ----

    def event(self) -> GateEvent:
        """A completion event for a load, to be recorded on its stream after its copies and their verification (from
        the pool when one is free)."""
        with self._lock:
            event = self._pool.pop() if self._pool else GateEvent(self._new_event())
            event.recorded = False
            return event

    def claim(self, ticket: LoadTicket) -> bool:
        """Before the load's first host-to-device copy: True if the loader owns the release now, False if the watchdog
        took it (the loader then enqueues nothing)."""
        with self._lock:
            if ticket.owner == NONE:
                ticket.owner = LOADER
                return True
            self.stats["lost_claims"] += 1
            return False

    def landed(self, ticket: LoadTicket, event) -> None:
        """The load's completion `event` is recorded on its stream (after the copies and their verification)."""
        with self._lock:
            if ticket.owner != LOADER or ticket.done:
                raise RuntimeError(f"landing gate: reservation {ticket.reservation_id} landed without its claim")
            if not getattr(event, "recorded", False):
                raise RuntimeError(
                    f"landing gate: reservation {ticket.reservation_id} landed with an event not recorded yet "
                    "(its release would wait for nothing)"
                )
            ticket.event = event
            ticket.done = True
            self._passes[ticket.pass_no].pending -= 1
            self.stats["landed"] += 1
            self._release_ready()

    def loader_failed(self, ticket: LoadTicket) -> None:
        """The load failed (before or after its claim): its pass is released without it and its request restarts.
        The caller has synchronized whatever copies it enqueued for the load."""
        with self._lock:
            if ticket.done:
                return
            ticket.done = True
            if ticket.owner == NONE:
                ticket.owner = LOADER
            self._failed.add(ticket.reservation_id)
            self._passes[ticket.pass_no].pending -= 1
            self.stats["loader_failed"] += 1
            self._release_ready()

    # ---- the watchdog ----

    def landed_after(self, ticket: LoadTicket, stream) -> None:
        """What a loader does once its copies (and their verification) are enqueued on `stream`: record a completion
        event there and report it."""
        event = self.event()
        event.record(stream)
        self.landed(ticket, event)

    def scan(self) -> List[int]:
        """Time out the loads past `watchdog_s` whose copy was never enqueued; returns the reservations it released
        (failed: their requests restart)."""
        released: List[int] = []
        with self._lock:
            now = self._clock()
            for entry in self._passes.values():
                for ticket in entry.tickets:
                    if ticket.done or ticket.owner != NONE or now - ticket.issued_at < self._watchdog_s:
                        continue
                    ticket.owner = WATCHDOG
                    ticket.done = True
                    self._failed.add(ticket.reservation_id)
                    entry.pending -= 1
                    self.stats["watchdog"] += 1
                    released.append(ticket.reservation_id)
            if released:
                self._release_ready()
        return released

    # ---- the hang dump (hang_dump.py) ----

    def snapshot(self) -> str:
        """The passes and their tickets (host state; the gate lock for at most 1 s, no CUDA call)."""
        if not self._lock.acquire(timeout=1.0):
            return "landing gate: its lock has been held for over 1 s"
        try:
            now = self._clock()
            lines = [f"landing gate: next pass {self._next_pass}, next release {self._next_release}, {self.stats}"]
            for number, entry in sorted(self._passes.items()):
                lines.append(f"  pass {number}: closed {entry.closed}, {entry.pending} pending")
                for ticket in entry.tickets:
                    recorded = ticket.event is not None and ticket.event.recorded
                    lines.append(
                        f"    reservation {ticket.reservation_id}: owner {_OWNERS[ticket.owner]}, done {ticket.done}, "
                        f"issued {now - ticket.issued_at:.1f} s ago, completion event "
                        f"{'recorded' if recorded else 'none'}"
                    )
            return "\n".join(lines)
        finally:
            self._lock.release()

    def query_device(self) -> str:
        """G, the release stream and the tickets' completion events, queried (CUDA calls, outside the lock)."""
        if not self._lock.acquire(timeout=1.0):
            return "landing gate: its lock has been held for over 1 s"
        try:
            events = [(t.reservation_id, t.event) for entry in self._passes.values() for t in entry.tickets
                      if t.event is not None]
        finally:
            self._lock.release()
        lines = [f"landing gate release stream {int(self._release.cuda_stream):#x} idle {self._release.query()}"]
        counter = getattr(self, "_counter", None)
        if counter is not None:
            lines.append(f"landing gate counter G = {int(counter.cpu().item())}")
        lines += [f"reservation {rid}: completion event done {event.raw.query()}" for rid, event in events]
        return "\n".join(lines)

    # ---- the sequencer (under the lock) ----

    def _release_ready(self) -> None:
        while True:
            entry = self._passes.get(self._next_release)
            if entry is None or not entry.closed or entry.pending:
                return
            for ticket in entry.tickets:
                if ticket.event is not None:
                    self._ops.wait_event(self._release, ticket.event.raw)
            self._ops.write(self._release.cuda_stream, self._address, entry.number)
            # The waits are enqueued: their events may be recorded again from here on.
            self._pool.extend(ticket.event for ticket in entry.tickets if ticket.event is not None)
            del self._passes[entry.number]
            self._next_release += 1


def make_device_gate(device: int, **kwargs) -> LandingGate:
    """A gate on `device`: G is an int32 device tensor (kept alive by the gate), the release stream a new stream."""
    import torch

    counter = torch.zeros(1, dtype=torch.int32, device=device)
    gate = LandingGate(
        counter_address=counter.data_ptr(),
        release_stream=torch.cuda.Stream(device=device),
        event_factory=lambda: torch.cuda.Event(),
        **kwargs,
    )
    gate._counter = counter
    return gate
