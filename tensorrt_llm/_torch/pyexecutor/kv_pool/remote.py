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
"""The copy-engine data plane of an engine process (spec 2.5, M1 item 3): every machine's arena mapped here, batched
copies with an event per batch, and the source token buckets.

- `RemoteArenas`: the arenas of the other machines, imported by FABRIC handle (the exports the directory hands out)
  on a background thread as they arrive, next to this machine's own (imported from the mover by POSIX FD,
  `set_local`). `address(grains)` resolves a grain run of any machine. A machine whose arena is not imported yet
  raises `NotReady`: "not yet" is never "absent" (I5) -- the caller waits, bounded and counted.
- `BatchCopier`: the copy engine on one stream through l1_peer's `CopyEngine` (fabric.py:534: one
  cudaMemcpyBatchAsync per batch, every source read when the stream reaches its copy; an engine that declares
  `takes_arrays` gets each batch's int64 arrays as they are, no Python object per copy), in batches of at least
  `MIN_BATCH_PAGES` pages, an event recorded after each batch. A `Ticket` is done once every copy of its `submit`
  ran. I3 lives here: nothing about the bytes may be said or reused before the copies that read or write them ran --
  `wait(ticket)` / `then=` gate the messages (`load_done`, `copied`, the mover's tasks), `guard(range)` waits for
  every queued copy reading or writing a range before the CPU touches it, `RegionPool` frees a reusable host region
  only through `guard`, and an error part way through a submit drains the stream before it raises (phase 1's staging
  reuse, 2113356, and 024ff7715a).
- `SourceLimits`: one token bucket per forwarding card (`CARD_BPS`, 25 GB/s) and one per machine (`MACHINE_BPS`,
  60 GB/s) of the host memory on another machine a copy reads or writes, each times `share`, this process's part of
  that card's / machine's budget; copies of this machine's own arena are not limited (I9: a load is paced by its
  sources only, never per step). A submit's bytes reserve their buckets batch by batch (`reserve`: it may sleep), and
  at most `max_inflight` batches are queued on the stream, so the pacing holds on the wire, not just at issue. A
  caller that must never sleep -- the generation pre-copy's step batch, writing into other machines' arenas through
  the same cards the loads read -- books with `take` / `room` instead and defers what does not fit.
- `page_copies` / `plan_copies`: the copies of a page between its device regions and its grain runs (a region may
  straddle two runs when the free list is fragmented).
CUDA (the runtime's events, l1_peer's CopyEngine) is imported lazily, when no stand-in is given.
"""

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .arena import ArenaError, HostArena, clip_pieces, import_export, pair_pieces
from .protocol import GRAIN_BYTES, Grains

__all__ = [
    "BatchCopier",
    "CARD_BPS",
    "CudaEvents",
    "MACHINE_BPS",
    "MIN_BATCH_PAGES",
    "NotReady",
    "RegionPool",
    "RemoteArenas",
    "SourceLimits",
    "Ticket",
    "TokenBucket",
    "page_copies",
    "plan_copies",
]

CARD_BPS = 25e9
MACHINE_BPS = 60e9
MIN_BATCH_PAGES = 32
Source = Optional[Tuple[str, int]]  # (machine, forwarding card) of host memory on another machine; None: this one


class NotReady(ArenaError):
    """A machine's arena is not imported (yet): wait for it, never answer "not there" (I5)."""


# ---------------------------------------------------------------------------------------------------------------
# every machine's arena


def _identity(export: dict) -> str:
    """What makes two exports of a machine the same arena (the FDs are per process and do not count)."""
    numa = {k: [r.get("fabric") if isinstance(r, dict) else r for r in rows]
            for k, rows in export.get("numa", {}).items()}
    return json.dumps([export.get("kind"), export.get("pid"), export.get("segment_bytes"), numa], sort_keys=True)


class RemoteArenas:
    """The arenas of every machine of the pool as this process maps them. Built and fed on any thread; the
    background thread imports; loader / pre-copy threads only resolve addresses."""

    def __init__(self, machine: str, *, device: Optional[int], importer: Optional[Callable[[dict], HostArena]] = None,
                 start: bool = True, retries: int = 3, backoff_s: float = 0.2, sleep: Callable = time.sleep):
        self.machine = str(machine)
        self.device = device
        self._importer = importer if importer is not None else self._import_fabric
        self._retries, self._backoff_s, self._sleep = max(1, int(retries)), float(backoff_s), sleep
        self._cv = threading.Condition()
        self._arenas: Dict[str, HostArena] = {}
        self._offered: Dict[str, dict] = {}
        self._queue: Deque[str] = deque()
        self.failed: Dict[str, str] = {}
        self.import_s: Dict[str, float] = {}
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="kvpool-remote-import", daemon=True)
        if start:
            self._thread.start()

    def _import_fabric(self, export: dict) -> HostArena:
        return import_export(export, handle="fabric", device=self.device)

    def set_local(self, arena: HostArena) -> None:
        """This machine's arena (the mover's, imported by POSIX FD)."""
        if arena.machine != self.machine:
            raise ArenaError(f"the local arena is {arena.machine}'s, this process is on {self.machine}")
        with self._cv:
            self._arenas[self.machine] = arena
            self._cv.notify_all()

    def offer(self, exports: Mapping[str, dict]) -> int:
        """Queue every machine's export not seen yet (this machine's own is skipped: `set_local`); returns how many
        were queued. An arena no copy engine of another machine can reach (anon, mooncake) is recorded in `failed`;
        so is a second, different export of a machine (its mover restarted: the run is void)."""
        queued = 0
        with self._cv:
            for machine, export in exports.items():
                machine = str(machine)
                if machine == self.machine:
                    continue
                seen = self._offered.get(machine)
                if seen is not None:
                    if _identity(seen) != _identity(export):
                        self.failed[machine] = (f"a second export (pid {export.get('pid')} after {seen.get('pid')}):"
                                                " its mover restarted")
                    continue
                self._offered[machine] = export
                if export.get("kind") != "cumem":
                    self.failed[machine] = (f"its arena is {export.get('kind')!r}: no copy engine of another machine "
                                            "reaches it (the network path is not in M1)")
                    continue
                self._queue.append(machine)
                queued += 1
            self._cv.notify_all()
        return queued

    def import_pending(self) -> int:
        """Import every queued export on the calling thread (what the background thread runs); returns how many."""
        done = 0
        while True:
            with self._cv:
                if self._closed or not self._queue:
                    return done
                machine = self._queue.popleft()
                export = self._offered[machine]
            started, arena, error = time.perf_counter(), None, ""
            for attempt in range(self._retries):
                try:
                    arena = self._importer(export)
                    break
                except Exception as exc:  # noqa: BLE001 - counted and retried, then recorded: never "absent"
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 < self._retries:
                        self._sleep(self._backoff_s * (1 << attempt))
            with self._cv:
                if arena is not None and self._closed:
                    arena.close()
                elif arena is not None:
                    self._arenas[machine] = arena
                    self.import_s[machine] = time.perf_counter() - started
                else:
                    self.failed[machine] = error
                self._cv.notify_all()
            done += 1

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._closed and not self._queue:
                    self._cv.wait()
                if self._closed:
                    return
            self.import_pending()

    def wait(self, machines: Sequence[str], timeout: float) -> bool:
        """True once every machine's arena is mapped; False at `timeout` or as soon as one failed."""
        deadline = time.monotonic() + float(timeout)
        with self._cv:
            while True:
                if any(m in self.failed for m in machines):
                    return False
                if all(m in self._arenas for m in machines):
                    return True
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(left)

    def arena(self, machine: str) -> HostArena:
        with self._cv:
            arena = self._arenas.get(machine)
            if arena is not None:
                return arena
            if machine in self.failed:
                raise ArenaError(f"the arena of {machine} cannot be used here: {self.failed[machine]}")
        raise NotReady(f"the arena of {machine} is not imported yet")

    def address(self, grains: Grains) -> int:
        return self.arena(grains.machine).address(grains)

    def spans(self, runs: Sequence[Grains]) -> List[Tuple[int, int]]:
        """(address, bytes) of each run, in order (a page may take several runs, on any machine)."""
        return [(self.address(g), g.count * GRAIN_BYTES) for g in runs]

    def source(self, grains: Grains) -> Source:
        """The token-bucket key of copies from / to the run: None on this machine, else (machine, forwarding card)."""
        if grains.machine == self.machine:
            return None
        return grains.machine, self.arena(grains.machine).forward_device(grains.numa, grains.segment)

    def describe(self) -> dict:
        with self._cv:
            return {"machine": self.machine, "mapped": sorted(self._arenas), "queued": list(self._queue),
                    "failed": dict(self.failed), "import_s": {m: round(s, 4) for m, s in self.import_s.items()}}

    def close(self) -> None:
        """Stop importing and unmap the other machines' arenas (no copy may be in flight; the local one stays)."""
        with self._cv:
            self._closed = True
            arenas = [a for m, a in self._arenas.items() if m != self.machine]
            self._arenas = {m: a for m, a in self._arenas.items() if m == self.machine}
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        for a in arenas:
            a.close()


# ---------------------------------------------------------------------------------------------------------------
# token buckets


class TokenBucket:
    """A long-run byte rate with a burst allowance (GCRA, as gen_relay.Pacer): `reserve(n, now)` books n bytes and
    returns the seconds to wait before they may go. A rate <= 0 never waits."""

    def __init__(self, rate_bps: float, burst_bytes: float):
        self.rate = float(rate_bps)
        self._ahead_s = float(burst_bytes) / self.rate if self.rate > 0 else 0.0
        self._tat = float("-inf")
        self._lock = threading.Lock()

    def reserve(self, nbytes: int, now: float) -> float:
        if self.rate <= 0 or nbytes <= 0:
            return 0.0
        with self._lock:
            tat = max(self._tat, now)
            wait = max(0.0, tat - self._ahead_s - now)
            self._tat = tat + float(nbytes) / self.rate
        return wait

    def room(self, now: float) -> float:
        """The bytes that may go at `now` without any wait: what is left of the burst allowance (inf: no limit)."""
        if self.rate <= 0:
            return float("inf")
        with self._lock:
            return max(0.0, (now + self._ahead_s - max(self._tat, now)) * self.rate)


class SourceLimits:
    """The buckets of the sources this process copies from or to on other machines (see the module doc)."""

    def __init__(self, local_machine: str, *, card_bps: float = CARD_BPS, machine_bps: float = MACHINE_BPS,
                 share: float = 1.0, burst_s: float = 0.002, clock: Callable[[], float] = time.monotonic):
        if not 0.0 < float(share) <= 1.0:
            raise ValueError(f"share {share}: this process's part of a source's budget, in (0, 1]")
        self.local_machine = str(local_machine)
        self.card_bps, self.machine_bps = float(card_bps) * share, float(machine_bps) * share
        self._burst_s = float(burst_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._cards: Dict[Tuple[str, int], TokenBucket] = {}
        self._machines: Dict[str, TokenBucket] = {}
        self.stats = {"limited_bytes": 0, "local_bytes": 0, "waits": 0, "wait_s": 0.0, "deferred": 0,
                      "deferred_bytes": 0}

    def _buckets(self, machine: str, card: int) -> Tuple[TokenBucket, TokenBucket]:
        """(card's, machine's) buckets, made on first use; under self._lock."""
        c = self._cards.get((machine, card))
        if c is None:
            c = self._cards[(machine, card)] = TokenBucket(self.card_bps, self.card_bps * self._burst_s)
        m = self._machines.get(machine)
        if m is None:
            m = self._machines[machine] = TokenBucket(self.machine_bps, self.machine_bps * self._burst_s)
        return c, m

    def take(self, source: Source, nbytes: int) -> bool:
        """Book `nbytes` to / from `source` only if its card's and its machine's buckets both have room for them now
        (never a wait); else book nothing and count them deferred. This machine's own arena: always."""
        if source is None or source[0] == self.local_machine:
            with self._lock:
                self.stats["local_bytes"] += int(nbytes)
            return True
        machine, card = str(source[0]), int(source[1])
        with self._lock:
            c, m = self._buckets(machine, card)
            now = self._clock()
            if min(c.room(now), m.room(now)) < nbytes:
                self.stats["deferred"] += 1
                self.stats["deferred_bytes"] += int(nbytes)
                return False
            c.reserve(nbytes, now)  # within the room: no wait
            m.reserve(nbytes, now)
            self.stats["limited_bytes"] += int(nbytes)
        return True

    def room(self, source: Source) -> float:
        """The bytes `take` admits for `source` now (inf on this machine)."""
        if source is None or source[0] == self.local_machine:
            return float("inf")
        machine, card = str(source[0]), int(source[1])
        with self._lock:
            c, m = self._buckets(machine, card)
            now = self._clock()
            return min(c.room(now), m.room(now))

    def reserve(self, source: Source, nbytes: int) -> float:
        """Book `nbytes` from / to `source`; the seconds to wait before issuing them."""
        if source is None or source[0] == self.local_machine:
            with self._lock:
                self.stats["local_bytes"] += int(nbytes)
            return 0.0
        machine, card = str(source[0]), int(source[1])
        with self._lock:
            c, m = self._buckets(machine, card)
        now = self._clock()
        wait = max(c.reserve(nbytes, now), m.reserve(nbytes, now))
        with self._lock:
            self.stats["limited_bytes"] += int(nbytes)
            if wait > 0:
                self.stats["waits"] += 1
                self.stats["wait_s"] += wait
        return wait


# ---------------------------------------------------------------------------------------------------------------
# batched copies


class CudaEvents:
    """Events on raw stream handles through the CUDA runtime (staging.mark_stream / wait_mark's calls). Blocking-sync
    events by default: a wait sleeps instead of spinning a core."""

    def __init__(self, blocking: bool = True):
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart
        self._rt = cudart
        self._flags = int(cudart.cudaEventDisableTiming) | (int(cudart.cudaEventBlockingSync) if blocking else 0)

    def _ck(self, ret, what: str):
        err = ret[0] if isinstance(ret, tuple) else ret
        if err != self._rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"{what} failed: {err}")
        return ret[1] if isinstance(ret, tuple) and len(ret) > 1 else None

    def record(self, stream: int):
        event = self._ck(self._rt.cudaEventCreateWithFlags(self._flags), "cudaEventCreateWithFlags")
        self._ck(self._rt.cudaEventRecord(event, int(stream)), "cudaEventRecord")
        return event

    def wait(self, event) -> None:
        self._ck(self._rt.cudaEventSynchronize(event), "cudaEventSynchronize")

    def query(self, event) -> bool:
        ret = self._rt.cudaEventQuery(event)
        err = ret[0] if isinstance(ret, tuple) else ret
        if err == self._rt.cudaError_t.cudaErrorNotReady:
            return False
        self._ck(ret, "cudaEventQuery")
        return True

    def release(self, event) -> None:
        self._rt.cudaEventDestroy(event)


@dataclass(eq=False)
class Ticket:
    """What one `BatchCopier.submit` issued. Done once its last batch's event completed (and so every copy of it, the
    stream being in order). `error`: the submit failed part way (the stream was drained before it raised)."""

    id: int
    pages: int
    nbytes: int
    source: Source
    batches: int = 0
    rate_wait_s: float = 0.0
    done: bool = False
    error: str = ""
    sealed: bool = False
    _open: int = 0
    _last: Optional["_Batch"] = None
    _callbacks: List[Callable[["Ticket"], None]] = field(default_factory=list)


@dataclass(eq=False)
class _Batch:
    mark: object
    ticket: Ticket
    lo: np.ndarray  # byte ranges the batch reads or writes: [lo, hi)
    hi: np.ndarray
    complete: bool = False


class BatchCopier:
    """Copies on one stream in batches of `batch_pages` pages, an event after each (see the module doc).

    `engine`: has `copy(dsts, srcs, sizes, stream)` (l1_peer CopyEngine, the default: lists of ints; an engine with
    `takes_arrays = True` gets the batch's int64 numpy arrays as they are); `events`: has
    `record(stream) -> event`, `wait(event)`, `query(event) -> bool`, `release(event)` (CudaEvents, the default).
    Waits, queries and releases happen under one lock (no event is released while another thread waits on it);
    submits under another, re-entrant: a `then` callback may run on a submitting thread (the in-flight bound made it
    wait for an older batch) and may itself submit, e.g. a load's read-back. A ticket is `done` once none of its
    copies is queued; a failed one is done too, with `error` set and its `then` callbacks dropped."""

    def __init__(self, stream: int, *, engine=None, events=None, limits: Optional[SourceLimits] = None,
                 batch_pages: int = 64, max_inflight: int = 4, sleep: Callable[[float], None] = time.sleep):
        if int(batch_pages) < MIN_BATCH_PAGES:
            raise ValueError(f"batch_pages {batch_pages}: at least {MIN_BATCH_PAGES} pages per batch")
        if int(max_inflight) < 1:
            raise ValueError(f"max_inflight {max_inflight}: at least 1")
        if engine is None:
            from ..connectors.l1_peer.fabric import CopyEngine

            engine = CopyEngine(batched=True)
        self.stream = int(stream)
        self._engine = engine
        self._events = events if events is not None else CudaEvents()
        self.limits = limits
        self.batch_pages = int(batch_pages)
        self.max_inflight = int(max_inflight)
        self._sleep = sleep
        self._lock = threading.Lock()  # _open and the tickets' fields
        self._event_lock = threading.Lock()  # every events.wait / query / release
        self._submit_lock = threading.RLock()
        self._open: Deque[_Batch] = deque()
        self._ids = 0
        self.stats = {"submits": 0, "batches": 0, "copies": 0, "bytes": 0, "inflight_waits": 0, "guard_waits": 0,
                      "rate_wait_s": 0.0, "errors": 0, "paths": {}}

    # ---- issue ----

    def submit(self, dsts: Sequence[int], srcs: Sequence[int], sizes: Sequence[int], *,
               page_ends: Optional[Sequence[int]] = None, source: Source = None,
               then: Optional[Callable[[Ticket], None]] = None) -> Ticket:
        """Queue the copies (dst, src, size) on the stream. `page_ends`: the copy index each page ends at (CSR; None:
        one copy per page); batches are cut at page ends every `batch_pages` pages. `source`: the token-bucket key
        of the host memory on another machine the copies read or write. `then(ticket)` runs once every copy ran,
        on whichever thread observes it (`wait`, `done`, `guard`, `drain`, a later submit). Raises after draining
        the stream if issuing fails part way; the ticket then carries `error`."""
        d = np.asarray(dsts, dtype=np.int64).ravel()
        s = np.asarray(srcs, dtype=np.int64).ravel()
        z = np.asarray(sizes, dtype=np.int64).ravel()
        n = int(z.size)
        if d.size != n or s.size != n:
            raise ValueError(f"{d.size} destinations, {s.size} sources, {n} sizes")
        ends = np.arange(1, n + 1, dtype=np.int64) if page_ends is None else np.asarray(page_ends, np.int64).ravel()
        if n and (ends.size == 0 or ends[-1] != n or np.any(np.diff(ends) <= 0) or ends[0] <= 0):
            raise ValueError("page_ends must rise strictly to the number of copies")
        with self._lock:
            self._ids += 1
            ticket = Ticket(self._ids, int(ends.size) if n else 0, int(z.sum()), source)
        if then is not None:
            ticket._callbacks.append(then)  # before any batch exists: no completion can miss it
        cuts = [int(c) for c in ends[self.batch_pages - 1::self.batch_pages]] if n else []
        if n and (not cuts or cuts[-1] != n):
            cuts.append(n)
        with self._submit_lock:
            start = 0
            try:
                for stop in cuts:
                    self._issue(ticket, d[start:stop], s[start:stop], z[start:stop])
                    start = stop
            except BaseException as exc:
                ticket.error = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    ticket._callbacks = []  # they mean "every copy ran": not so for this one
                self.stats["errors"] += 1
                self._drain_after_error()
                raise
            finally:
                self._seal(ticket)
            self.stats["submits"] += 1
        return ticket

    def _issue(self, ticket: Ticket, d: np.ndarray, s: np.ndarray, z: np.ndarray) -> None:
        nbytes = int(z.sum())
        if self.limits is not None:
            wait = self.limits.reserve(ticket.source, nbytes)
            if wait > 0:
                self._sleep(wait)
                ticket.rate_wait_s += wait
                self.stats["rate_wait_s"] += wait
        while True:
            with self._lock:
                oldest = self._open[0] if len(self._open) >= self.max_inflight else None
            if oldest is None:
                break
            self.stats["inflight_waits"] += 1
            self._wait_batch(oldest)
        if getattr(self._engine, "takes_arrays", False):
            path = self._engine.copy(d, s, z, self.stream)  # no Python object per copy (gen_side.DriverBatchCopy)
        else:
            path = self._engine.copy(d.tolist(), s.tolist(), z.tolist(), self.stream)
        mark = self._events.record(self.stream)
        batch = _Batch(mark, ticket, np.concatenate([s, d]), np.concatenate([s + z, d + z]))
        with self._lock:
            self._open.append(batch)
            ticket.batches += 1
            ticket._open += 1
            ticket._last = batch
        self.stats["batches"] += 1
        self.stats["copies"] += int(z.size)
        self.stats["bytes"] += nbytes
        self.stats["paths"][path] = self.stats["paths"].get(path, 0) + 1

    def _seal(self, ticket: Ticket) -> None:
        with self._lock:
            ticket.sealed = True
            callbacks = self._finish_if_done(ticket)
        self._run(callbacks)

    # ---- completion ----

    def _finish_if_done(self, ticket: Ticket) -> List[Tuple[Callable, Ticket]]:
        """Under self._lock: a sealed ticket with no open batch is done; its callbacks, to run outside the lock."""
        if ticket.done or not ticket.sealed or ticket._open:
            return []
        ticket.done = True
        callbacks, ticket._callbacks = ticket._callbacks, []
        return [(cb, ticket) for cb in callbacks]

    def _complete_through(self, batch: _Batch) -> List[Tuple[Callable, Ticket]]:
        """Under self._event_lock, once `batch`'s event completed: it and every batch before it are complete."""
        callbacks = []
        released = []
        with self._lock:
            if batch.complete:
                return []
            while self._open:
                b = self._open.popleft()
                b.complete = True
                b.ticket._open -= 1
                released.append(b.mark)
                callbacks += self._finish_if_done(b.ticket)
                if b is batch:
                    break
        for mark in released:
            self._events.release(mark)
        return callbacks

    def _wait_batch(self, batch: _Batch) -> None:
        callbacks = []
        with self._event_lock:
            if not batch.complete:
                self._events.wait(batch.mark)
                callbacks = self._complete_through(batch)
        self._run(callbacks)

    @staticmethod
    def _run(callbacks) -> None:
        for cb, ticket in callbacks:
            cb(ticket)

    def wait(self, ticket: Ticket) -> None:
        """Block until every copy of the ticket ran (raises if its submit failed: those that ran have run)."""
        while True:
            with self._lock:
                if ticket.done:
                    break
                last = ticket._last
            if last is None or (last.complete and not ticket.sealed):
                time.sleep(0.0005)  # another thread is still issuing this ticket
                continue
            self._wait_batch(last)
        if ticket.error:
            raise RuntimeError(f"copy ticket {ticket.id} failed: {ticket.error}")

    def done(self, ticket: Ticket) -> bool:
        """True once every copy of the ticket ran (never blocks)."""
        with self._lock:
            if ticket.done:
                return True
            last = ticket._last
        if last is None:
            return False
        with self._event_lock:
            callbacks = self._complete_through(last) if not last.complete and self._events.query(last.mark) else []
        self._run(callbacks)
        with self._lock:
            return ticket.done

    def guard(self, address: int, nbytes: int) -> int:
        """Before the CPU writes into, reads, or hands on [address, address + nbytes): wait for every queued copy
        that reads or writes any of it. Returns 1 if it had to wait, else 0. Covers copies issued before the call."""
        lo, hi = int(address), int(address) + int(nbytes)
        with self._lock:
            hit = next((b for b in reversed(self._open) if np.any((b.lo < hi) & (b.hi > lo))), None)
        if hit is None:
            return 0
        self.stats["guard_waits"] += 1
        self._wait_batch(hit)
        return 1

    def drain(self) -> None:
        """Wait for every queued copy."""
        with self._lock:
            last = self._open[-1] if self._open else None
        if last is not None:
            self._wait_batch(last)

    def _drain_after_error(self) -> None:
        """An issue failed part way: whatever reached the stream must have run before anyone reuses a buffer."""
        with self._event_lock:
            try:
                mark = self._events.record(self.stream)
                self._events.wait(mark)
                self._events.release(mark)
            except Exception:  # noqa: BLE001 - the stream itself is broken: synchronize it as a last resort
                sync = getattr(self._engine, "synchronize", None)
                if sync is not None:
                    sync(self.stream)
            with self._lock:
                last = self._open[-1] if self._open else None
            callbacks = self._complete_through(last) if last is not None else []
        self._run(callbacks)

    def pending(self) -> int:
        with self._lock:
            return len(self._open)


class Region(NamedTuple):
    index: int
    address: int
    nbytes: int


class RegionPool:
    """Fixed host regions the data plane reuses (a rank's read-back check area, ...). `take()` hands out a free one;
    `release(region)` first waits, through every copier given, for each queued copy that reads or writes it (I3),
    then frees it. The owner releases a region only once its consumer is done too (the mover's verdict)."""

    def __init__(self, regions: Sequence[Tuple[int, int]], copiers: Sequence[BatchCopier]):
        self._regions = [Region(i, int(a), int(n)) for i, (a, n) in enumerate(regions)]
        self._copiers = list(copiers)
        self._free: Deque[Region] = deque(self._regions)
        self._out: set = set()
        self._cv = threading.Condition()

    def take(self, timeout: Optional[float] = None) -> Optional[Region]:
        with self._cv:
            if not self._cv.wait_for(lambda: self._free, timeout):
                return None
            region = self._free.popleft()
            self._out.add(region.index)
            return region

    def release(self, region: Region) -> None:
        with self._cv:
            if region.index not in self._out:
                raise KeyError(f"region {region.index} is not out")
        for copier in self._copiers:
            copier.guard(region.address, region.nbytes)
        with self._cv:
            self._out.discard(region.index)
            self._free.append(region)
            self._cv.notify()

    def in_use(self) -> int:
        with self._cv:
            return len(self._out)


# ---------------------------------------------------------------------------------------------------------------
# page copies


def page_copies(regions: Sequence[Tuple[int, int]], runs: Sequence[Tuple[int, int]], *, to_host: bool):
    """(dsts, srcs, sizes) moving one page between its device regions ((address, bytes) in region order) and its
    host bytes, the concatenation of its grain runs ((address, bytes), at least the page's bytes). A region that
    straddles two runs takes one copy per run. `to_host`: device -> host (save, pre-copy, read-back)."""
    host = clip_pieces(runs, sum(int(n) for _, n in regions))
    return pair_pieces(host, regions) if to_host else pair_pieces(regions, host)


def plan_copies(pages: Sequence[Tuple[Sequence[Tuple[int, int]], Sequence[Tuple[int, int]]]], *, to_host: bool):
    """`page_copies` of every (regions, runs) page: (dsts, srcs, sizes, page_ends) for `BatchCopier.submit`."""
    dsts: List[int] = []
    srcs: List[int] = []
    sizes: List[int] = []
    ends: List[int] = []
    for regions, runs in pages:
        d, s, z = page_copies(regions, runs, to_host=to_host)
        dsts += d
        srcs += s
        sizes += z
        ends.append(len(sizes))
    return dsts, srcs, sizes, ends
