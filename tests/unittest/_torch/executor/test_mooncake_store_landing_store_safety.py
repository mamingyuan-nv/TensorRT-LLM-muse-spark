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
"""Store safety of in-pass prefix loads: a request whose pass computed over a load that failed never reaches the store.

A pass that computes over an in-flight load lists its requests' saves before the load's outcome is known; each such
save carries the load's ticket (as `start_load_kv` recorded it), and the save thread, once the pass's event completed,
drops the pages of a request whose load failed -- on the copy-on-save path (the ring), a pass handed over in pieces
(COPY_ON_SAVE_SPLIT) and the staged path without copy-on-save -- while the other requests of the same pass are stored
byte for byte; their outstanding saves retire either way. A save queued after the request was settled (it restarted
and recomputes) is its own again and is stored.

The real worker on one GPU (its KV pool a device tensor, the real device-to-host copies) over an in-process store that
keeps what it is handed (test_mooncake_store_copy_on_save_wait.py); the gate is the real one with stand-in completion
events (only outcomes reach the save thread). Each test holds the save thread in an earlier pass's put while the
outcome is decided, as in serving, where a load's scan is judged after its forward was let go.
"""

import threading

import pytest
import torch

from test_mooncake_store_copy_on_save_wait import (  # noqa: F401  (the store fixture and its helpers)
    block_hash,
    device_pages,
    make_worker,
    page_bytes,
    set_ring,
    store,
    stored,
    wait_until,
)
from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageTransfer,
    RequestTransfers,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class RawEvent:
    def record(self, stream=None):
        pass


def gated(worker):
    gate = LG.LandingGate(event_factory=RawEvent, cap_per_pass=2, watchdog_s=1e9, hard_s=2e9, clock=lambda: 0.0)
    worker.set_landing_gate(gate)
    return gate


def in_pass(worker, gate, request_id, reservation_id):
    """An in-pass load of `request_id`, as `start_load_kv` records it: its ticket, by request."""
    number = gate.begin_pass()
    ticket = gate.add_load(number, reservation_id)
    gate.close_pass(number)
    worker._landing_by_request[request_id] = ticket
    return ticket


def land(gate, ticket):
    assert gate.claim(ticket)
    gate.issued_after(ticket, None)
    gate.landed(ticket)


def save(worker, passes):
    """One forward's saves: {request id: slots}, handed over at `wait_for_save`."""
    worker.bind_connector_meta(
        MooncakeStoreMetadata(
            saves=[
                RequestTransfers(rid, [PageTransfer(block_hash(rid, slot), 0, slot) for slot in slots])
                for rid, slots in passes.items()
            ]
        )
    )
    worker.wait_for_save(torch.cuda.current_stream())


def run_case(fake, worker, passes, failed_rid, landed_rid, hold=True, after_issue=False):
    """Queue `passes` with in-pass tickets for `failed_rid` (and `landed_rid`), decide their outcomes -- with `hold`,
    after the pass is queued, while the (single) save thread is held in an earlier pass's put, as in serving, where the
    outcome is decided before the pass's forward completes -- then let every save retire. With `after_issue` the
    failed load was issued first (its forward let go) and its scan fails afterwards."""
    gate = gated(worker)
    tickets = {failed_rid: in_pass(worker, gate, failed_rid, 100 + failed_rid)}
    if landed_rid is not None:
        tickets[landed_rid] = in_pass(worker, gate, landed_rid, 100 + landed_rid)
    if after_issue:
        assert gate.claim(tickets[failed_rid])
        gate.issued_after(tickets[failed_rid], None)

    def decide():
        gate.loader_failed(tickets[failed_rid])  # watchdog, loader or scan: failed without good bytes
        if landed_rid is not None:
            land(gate, tickets[landed_rid])

    if hold:
        fake.gate.clear()
        save(worker, {90: [15]})  # its put blocks the save thread
        save(worker, passes)
        decide()
        fake.gate.set()
    else:
        decide()
        save(worker, passes)
    wait_until(lambda: not worker._outstanding_saves)  # every save retired, the dropped ones too


def check(worker, fake, pages, passes, failed_rid):
    for rid, slots in passes.items():
        got = stored(worker, fake, rid, slots)
        if rid == failed_rid:
            assert got == {slot: None for slot in slots}, "a request whose in-pass load failed reached the store"
        else:
            assert got == {slot: page_bytes(pages, slot) for slot in slots}
    assert worker._landing_dropped[2] >= 1


def test_copy_on_save_drops_the_failed_request_and_stores_the_landed_one(store, monkeypatch):  # noqa: F811
    set_ring(monkeypatch, 12)
    pages = device_pages()
    passes = {1: [0, 1, 2], 2: [3, 4, 5]}
    with make_worker(store, pages) as worker:
        run_case(store, worker, passes, failed_rid=2, landed_rid=1)
        check(worker, store, pages, passes, failed_rid=2)


def test_a_pass_saved_in_pieces_drops_the_failed_request_in_every_piece(store, monkeypatch):  # noqa: F811
    set_ring(monkeypatch, 4)
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    monkeypatch.setenv(W.COPY_ON_SAVE_SPLIT_ENV, "1")
    pages = device_pages()
    passes = {1: [0, 1, 2, 3], 2: [4, 5, 6, 7], 3: [8, 9]}  # 10 pages through a 4-page ring
    with make_worker(store, pages) as worker:
        # Decided before the pass is handed over: its pieces wait for ring room the held save thread would not free.
        run_case(store, worker, passes, failed_rid=2, landed_rid=1, hold=False)
        check(worker, store, pages, passes, failed_rid=2)


def test_a_load_whose_scan_failed_after_the_issue_keeps_its_request_out_of_the_store(store, monkeypatch):  # noqa: F811
    set_ring(monkeypatch, 12)
    pages = device_pages()
    passes = {1: [0, 1, 2], 2: [3, 4, 5]}
    with make_worker(store, pages) as worker:
        run_case(store, worker, passes, failed_rid=2, landed_rid=1, after_issue=True)
        check(worker, store, pages, passes, failed_rid=2)


def test_a_save_waits_for_the_judgment_of_a_load_issued_before_it(store, monkeypatch):  # noqa: F811
    """The forward was let go at the issue; the pass's save reaches the save thread before the loader judged its
    scan: it waits for the judgment (LANDING_SAVE_WAIT_S) instead of dropping the pages."""
    set_ring(monkeypatch, 12)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        gate = gated(worker)
        ticket = in_pass(worker, gate, 2, 102)
        assert gate.claim(ticket)
        gate.issued_after(ticket, None)
        save(worker, {2: [3, 4]})
        threading.Timer(0.3, gate.landed, args=(ticket,)).start()
        wait_until(lambda: None not in stored(worker, store, 2, [3, 4]).values())
        assert stored(worker, store, 2, [3, 4]) == {3: page_bytes(pages, 3), 4: page_bytes(pages, 4)}
        assert worker._landing_dropped == [0, 0, 0]


def test_without_copy_on_save_the_failed_request_is_not_put(store, monkeypatch):  # noqa: F811
    monkeypatch.setenv(W.COPY_ON_SAVE_ENV, "0")
    pages = device_pages()
    passes = {1: [0, 1], 2: [2, 3], 3: [4]}
    with make_worker(store, pages) as worker:
        run_case(store, worker, passes, failed_rid=2, landed_rid=None)
        check(worker, store, pages, passes, failed_rid=2)


def test_a_save_queued_after_the_request_was_settled_is_its_own_again(store, monkeypatch):  # noqa: F811
    set_ring(monkeypatch, 12)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        gate = gated(worker)
        ticket = in_pass(worker, gate, 2, 102)
        gate.loader_failed(ticket)
        worker.forget_landing(2)  # settled: it restarts, and what it saves from now on it recomputed
        save(worker, {2: [3, 4]})
        wait_until(lambda: None not in stored(worker, store, 2, [3, 4]).values())
        assert stored(worker, store, 2, [3, 4]) == {3: page_bytes(pages, 3), 4: page_bytes(pages, 4)}
        assert worker._landing_dropped == [0, 0, 0]


def test_ticketed_loads_go_ahead_of_parked_ones():
    queue = W._LandingFirstQueue()
    queue.put((1, None, None, 0.0, None))
    queue.put((2, None, None, 0.0, None))
    queue.put((3, None, None, 0.0, "ticket"))
    queue.put((4, None, None, 0.0, "ticket"))
    queue.put(None)  # a thread's stop sentinel keeps its place
    assert [queue.get()[0] for _ in range(4)] == [3, 4, 1, 2]
    assert queue.get() is None
