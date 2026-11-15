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
"""The pool evictor (E4) against a fake store: unit atomicity, shared pages, leases, LRU order, the publisher."""

import hashlib
import inspect
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.eviction import (
    GARBAGE_RETRY_S,
    MAGIC,
    OBJECT_HAS_LEASE,
    OBJECT_NOT_FOUND,
    REPLICA_IS_NOT_READY,
    EndpointPublisher,
    PoolEvictor,
    commit_block,
    endpoint_message,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import EndpointRef
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import EVICTOR_ENV

WINDOW, GLOBAL = 0, 1
NS = {WINDOW: "ns/m/w1r0/lg0/t32b3014656", GLOBAL: "ns/m/w1r0/lg1/t32b1048576"}
BPP = {WINDOW: 3, GLOBAL: 1}  # bytes per page, scaled down (window pages are 2.875x a full-attention page)
WINDOW_BLOCKS, TAIL_BLOCKS, SINKS = 4, 2, 1


def chain(seed: str, n: int, prefix=()):
    hashes = list(prefix)
    for i in range(len(hashes), n):
        hashes.append(hashlib.blake2b(f"{seed}/{i}".encode(), digest_size=16).digest())
    return hashes


def unit_blocks(end: int, tail: int = TAIL_BLOCKS):
    """The scheduler's endpoint_unit_blocks for a window of WINDOW_BLOCKS and the given tail."""
    return [*range(min(SINKS, end)), *range(max(SINKS, end - tail - WINDOW_BLOCKS), end)]


def message(hashes, end, *, resume=0, clean=True, gc_end=0, tail=TAIL_BLOCKS):
    blocks = unit_blocks(end, tail)
    frames = endpoint_message(
        end_block=end, resume_block=resume, hashes=hashes, unit_blocks={WINDOW: blocks},
        commit={WINDOW: commit_block(end, blocks, SINKS, max(SINKS, end - WINDOW_BLOCKS))},
        namespaces=NS, bytes_per_page=BPP, window_groups=(WINDOW,), tokens_per_block=32, clean=clean, gc_end=gc_end, rank=0,
    )
    assert frames[0] == MAGIC
    return json.loads(frames[1]), frames[2]


def key(group, h):
    return f"{NS[group]}/{h.hex()}"


def unit_keys(hashes, end, tail=TAIL_BLOCKS):
    keys = {key(GLOBAL, hashes[b]) for b in range(end)}
    keys.update(key(WINDOW, hashes[b]) for b in unit_blocks(end, tail))
    return keys


class FakeStore:
    """Keys with sizes; leased / in-flight keys refuse removal exactly like the Mooncake master."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.objects = {}
        self.leased = set()
        self.writing = set()
        self.calls = []

    def put_unit(self, hashes, end, tail=TAIL_BLOCKS):
        for k in unit_keys(hashes, end, tail):
            self.objects[k] = BPP[WINDOW] if "/lg0/" in k else BPP[GLOBAL]

    def batch_remove(self, keys):
        self.calls.append(list(keys))
        out = []
        for k in keys:
            if k not in self.objects:
                out.append(OBJECT_NOT_FOUND)
            elif k in self.leased:
                out.append(OBJECT_HAS_LEASE)
            elif k in self.writing:
                out.append(REPLICA_IS_NOT_READY)
            else:
                del self.objects[k]
                out.append(0)
        return out

    def fill(self):
        return sum(self.objects.values()), self.capacity


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def evictor_for(store, clock=None, high=0.5, low=0.4):
    return PoolEvictor(store.batch_remove, store.fill, high=high, low=low, clock=clock or Clock())


# ---- the unit and its commit page ----


def test_commit_block_is_read_by_every_resume_point_of_the_unit():
    # window 64 blocks, end 100, sinks 1: without a tail the commit is the last block; with a 16-block tail it is the
    # last block every window [stale_from(p), p), p in [84, 100], reads: 83.
    assert commit_block(100, [0, *range(36, 100)], 1, 36) == 99
    assert commit_block(100, [0, *range(20, 100)], 1, 36) == 83
    # A tail as long as the window leaves no common block: fall back to the last block.
    assert commit_block(200, [0, *range(72, 200)], 1, 136) == 199


def test_a_unit_goes_commit_first_then_whole():
    store = FakeStore(capacity=100)
    hashes = chain("a", 60)
    store.put_unit(hashes, 60)
    evictor = evictor_for(store)
    evictor.receive(*message(hashes, 60))
    freed = evictor.run_pass()
    assert store.objects == {}
    assert freed == 60 * BPP[GLOBAL] + len(unit_blocks(60)) * BPP[WINDOW]
    # First call: the commit page alone; it is the one block all of the unit's resume windows read.
    assert store.calls[0] == [key(WINDOW, hashes[60 - TAIL_BLOCKS - 1])]
    assert evictor.engaged and len(evictor.index) == 0


def test_a_leased_commit_keeps_the_whole_unit_and_the_next_one_goes():
    store = FakeStore(capacity=200)
    a, b = chain("a", 60), chain("b", 50)
    for h, e in ((a, 60), (b, 50)):
        store.put_unit(h, e)
    clock = Clock()
    evictor = evictor_for(store, clock, high=0.5, low=0.45)
    evictor.receive(*message(b, 50))
    clock.now += 1
    evictor.receive(*message(a, 60))
    # b is the least recently saved unit, so it is first in line; a lookup holds its commit page.
    store.leased.add(key(WINDOW, b[50 - TAIL_BLOCKS - 1]))
    evictor.run_pass()
    assert unit_keys(b, 50) <= store.objects.keys(), "a unit in use lost a page"
    assert not (unit_keys(a, 60) & store.objects.keys())
    assert evictor.stats["refused_in_use"] == 1 and len(evictor.index) == 1


def test_a_put_in_flight_on_the_commit_page_also_keeps_the_unit():
    store = FakeStore(capacity=100)
    a = chain("a", 60)
    store.put_unit(a, 60)
    store.writing.add(key(WINDOW, a[60 - TAIL_BLOCKS - 1]))
    evictor = evictor_for(store)
    evictor.receive(*message(a, 60))
    evictor.run_pass()
    assert unit_keys(a, 60) <= store.objects.keys()


def test_a_leased_key_is_never_removed_and_is_retried_after_its_lease():
    store = FakeStore(capacity=100)
    a = chain("a", 60)
    store.put_unit(a, 60)
    held = key(GLOBAL, a[10])  # a lookup of a shorter prefix still holds this block
    store.leased.add(held)
    clock = Clock()
    evictor = evictor_for(store, clock)
    evictor.receive(*message(a, 60))
    evictor.run_pass()
    assert set(store.objects) == {held}
    assert held in evictor.garbage
    store.leased.discard(held)
    clock.now += GARBAGE_RETRY_S + 1
    evictor.run_pass()
    assert store.objects == {} and evictor.stats["garbage_removed"] == 1


def test_a_shared_prefix_and_a_newer_ends_tail_survive_an_older_ends_eviction():
    # Two retained ends on one path (no endpoint GC): the older, shallower one is evicted first; every page the newer
    # end needs -- the shared prefix and its window + tail, which overlap the older unit's pages -- must stay.
    store = FakeStore(capacity=100)
    hashes = chain("s", 64)
    store.put_unit(hashes, 60)
    store.put_unit(hashes, 64)
    evictor = evictor_for(store, high=0.6, low=0.59)
    evictor.receive(*message(hashes, 60))
    evictor.receive(*message(hashes, 64))
    store.leased.add(key(WINDOW, hashes[64 - TAIL_BLOCKS - 1]))  # the newer end is in use, so only the older can go
    evictor.run_pass()
    assert unit_keys(hashes, 64) <= store.objects.keys()
    assert evictor.stats["units_evicted"] == 1
    removed = set().union(*map(set, store.calls)) - set(store.objects)
    assert removed and all("/lg0/" in k for k in removed), "the older end's exclusive pages are window pages only"


def test_an_end_superseded_under_endpoint_gc_leaves_the_index_without_a_removal():
    store = FakeStore(capacity=1000)
    hashes = chain("g", 90)
    evictor = evictor_for(store)
    evictor.receive(*message(hashes, 60))
    evictor.receive(*message(hashes, 90, resume=60, gc_end=60))
    assert len(evictor.index) == 1 and next(iter(evictor.index.units.values())).end == 90
    assert store.calls == []


def test_a_gc_end_naming_an_older_end_drops_exactly_that_end():
    """The evictor protocol: gc_end names the end whose window the save queued; a save without one (gc_end 0) leaves
    the earlier ends indexed, and a later gc_end drops only the end it names."""
    store = FakeStore(capacity=1000)
    hashes = chain("k", 90)
    evictor = evictor_for(store)
    evictor.receive(*message(hashes, 30))
    evictor.receive(*message(hashes, 60, resume=30, gc_end=0))
    assert sorted(u.end for u in evictor.index.units.values()) == [30, 60]
    evictor.receive(*message(hashes, 90, resume=60, gc_end=30))
    assert sorted(u.end for u in evictor.index.units.values()) == [60, 90]
    assert store.calls == []


def test_lru_the_least_recently_saved_conversation_goes_first_whatever_its_depth():
    """ROUND3 4: the order is LRU (the replay: GDSF 1,610 vs LRU 1,126 tok/req lost at c200). A save that extends a
    path re-ages the ends on it, and among one conversation's ends the shallower goes first."""
    clock = Clock()
    store = FakeStore(capacity=10**9)
    deep, shallow = chain("y", 3000), chain("x", 8)
    evictor = evictor_for(store, clock)
    evictor.receive(*message(deep, 3000))          # t = 1000
    clock.now += 10
    evictor.receive(*message(shallow, 8))          # t = 1010
    assert evictor.index.next_victim().end == 3000, "the deep but older conversation goes first"
    evictor.index.keep([u for u in evictor.index.units.values() if u.end == 3000])
    clock.now += 10
    evictor.receive(*message(deep + chain("y2", 3010, deep)[3000:], 3010))   # deep extended: t = 1020
    order = []
    while (unit := evictor.index.next_victim()) is not None:
        order.append(unit.end)
    assert order == [8, 3000, 3010]


def test_an_end_that_did_not_store_every_page_goes_first():
    store = FakeStore(capacity=10**9)
    evictor = evictor_for(store)
    evictor.receive(*message(chain("c", 3000), 3000))
    evictor.receive(*message(chain("u", 3000), 3000, clean=False))
    assert evictor.index.next_victim().clean is False


def test_below_the_high_mark_nothing_is_removed():
    store = FakeStore(capacity=10**6)
    a = chain("a", 60)
    store.put_unit(a, 60)
    evictor = evictor_for(store)
    evictor.receive(*message(a, 60))
    assert evictor.run_pass() == 0 and store.calls == []


def test_there_is_no_force_path():
    source = inspect.getsource(eviction)
    assert "force=True" not in source and "batch_remove(keys, False)" in source


# ---- the rank side ----


class _Namespace(SimpleNamespace):
    pass


def _fake_worker():
    return SimpleNamespace(
        _addressing=SimpleNamespace(tokens_per_block=32),
        _namespaces={g: _Namespace(prefix=NS[g], bytes_per_page=BPP[g]) for g in NS},
        windowed_group_ids=(WINDOW,),
        sink_blocks=lambda g: SINKS,
        stale_blocks=lambda g, history: (0, max(0, history // 32 - WINDOW_BLOCKS)),
        _endpoint_gc=False,
        _rank=3,
    )


def test_off_without_the_knob(monkeypatch):
    monkeypatch.delenv(EVICTOR_ENV, raising=False)
    assert EndpointPublisher.from_env(_fake_worker()) is None


def test_a_published_end_reaches_the_evictor_and_costs_the_save_thread_little(monkeypatch):
    zmq = pytest.importorskip("zmq")
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    port = pull.bind_to_random_port("tcp://127.0.0.1")
    monkeypatch.setenv(EVICTOR_ENV, f"127.0.0.1:{port}")
    publisher = EndpointPublisher.from_env(_fake_worker())
    try:
        end = 6250  # a 200k-token prompt
        hashes = chain("p", end)
        ref = EndpointRef(end, 6000, SimpleNamespace(hashes=hashes), {WINDOW: unit_blocks(end)})
        for _ in range(20):
            publisher(ref, True)
        assert pull.poll(5000)
        frames = pull.recv_multipart()
        header = json.loads(frames[1])
        assert frames[0] == MAGIC and header["end"] == end and header["resume"] == 6000
        assert header["commit"] == {str(WINDOW): end - TAIL_BLOCKS - 1}
        store = FakeStore(capacity=10**9)
        evictor = evictor_for(store)
        evictor.receive(header, frames[2])
        assert len(evictor.index) == 1
        # GIL budget (main's D1 condition): one publish of a 200k-token prompt end, on a save thread.
        print(f"publish of a {end}-block end: max {publisher.max_call_s * 1e3:.2f} ms, "
              f"mean {publisher.busy_s / 20 * 1e3:.2f} ms")
        assert publisher.max_call_s < 0.02
    finally:
        publisher.close()
        pull.close(linger=0)
        context.term()


def test_a_publisher_without_an_evictor_never_blocks(monkeypatch):
    pytest.importorskip("zmq")
    monkeypatch.setenv(EVICTOR_ENV, "127.0.0.1:9")  # nobody listens
    publisher = EndpointPublisher.from_env(_fake_worker())
    try:
        ref = EndpointRef(8, 0, SimpleNamespace(hashes=chain("q", 8)), {WINDOW: unit_blocks(8)})
        start = time.monotonic()
        for _ in range(3 * eviction.PUBLISH_HWM):
            publisher(ref, True)
            if publisher.dropped:
                break
        assert time.monotonic() - start < 10.0
        assert publisher.dropped > 0
    finally:
        publisher.close()


def test_publisher_calls_from_several_save_threads(monkeypatch):
    zmq = pytest.importorskip("zmq")
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    port = pull.bind_to_random_port("tcp://127.0.0.1")
    monkeypatch.setenv(EVICTOR_ENV, f"127.0.0.1:{port}")
    publisher = EndpointPublisher.from_env(_fake_worker())
    try:
        ref = EndpointRef(64, 0, SimpleNamespace(hashes=chain("t", 64)), {WINDOW: unit_blocks(64)})
        threads = [threading.Thread(target=lambda: [publisher(ref, True) for _ in range(50)]) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        got = 0
        while pull.poll(2000):
            pull.recv_multipart()
            got += 1
            if got == 200:
                break
        assert got == 200 and publisher.sent == 200
    finally:
        publisher.close()
        pull.close(linger=0)
        context.term()


def test_the_evictor_process_loop_takes_ends_and_evicts(monkeypatch, tmp_path):
    pytest.importorskip("zmq")
    notes = []
    monkeypatch.setattr(eviction, "_note", notes.append)
    store = FakeStore(capacity=100)
    hashes = chain("loop", 60)
    store.put_unit(hashes, 60)
    evictor = evictor_for(store)
    stop = threading.Event()
    address_file = tmp_path / "evictor.addr"
    loop = threading.Thread(
        target=eviction.serve, args=(evictor, "tcp://127.0.0.1:0"),
        kwargs=dict(interval=0.05, stop=stop, address_file=str(address_file), fill=store.fill),
    )
    loop.start()
    try:
        deadline = time.monotonic() + 10
        while not address_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        port = address_file.read_text().split()[0].rsplit(":", 1)[1]
        monkeypatch.setenv(EVICTOR_ENV, f"127.0.0.1:{port}")
        publisher = EndpointPublisher.from_env(_fake_worker())
        try:
            publisher(EndpointRef(60, 0, SimpleNamespace(hashes=hashes), {WINDOW: unit_blocks(60)}), True)
            while store.objects and time.monotonic() < deadline:
                time.sleep(0.02)
        finally:
            publisher.close()
        assert store.objects == {} and evictor.stats["received"] == 1 and evictor.engaged
        assert any("mooncake-store evictor started" in n for n in notes)
        assert any("mooncake-store evictor engaged" in n for n in notes)
    finally:
        stop.set()
        loop.join(timeout=10)
    assert not loop.is_alive()


# ---- the index accounting line (r17p 11-12; decision-neutral) ----


def test_the_index_line_counts_shared_blocks_and_pages_once():
    store = FakeStore(capacity=10**9)
    ev = evictor_for(store)
    base = chain("idx", 12)
    branch = chain("idx-b", 16, prefix=base[:10])  # shares blocks 0..9 with base
    for hashes, end in ((base, 12), (branch, 16)):
        store.put_unit(hashes, end)
        ev.receive(*message(hashes, end))
    line = ev.index_report(*store.fill())
    fields = dict(item.split("=", 1) for item in line.split(": ", 1)[1].split())
    blocks = {base[b] for b in range(12)} | {branch[b] for b in range(16)}
    pages = {base[b] for b in unit_blocks(12)} | {branch[b] for b in unit_blocks(16)}
    assert int(fields["fa_blocks"]) == len(blocks) == 18
    assert int(fields["fa_keys"]) == len(blocks)  # one full-attention group
    assert int(fields["fa_bytes"]) == len(blocks) * BPP[GLOBAL]
    assert int(fields["window_pages"]) == len(pages)
    assert int(fields["window_bytes"]) == len(pages) * BPP[WINDOW]
    assert int(fields["units"]) == 2 and int(fields["unclean_units"]) == 0
    # every indexed key is stored once: the index's bytes are the store's bytes (no double counting of the shared prefix)
    assert int(fields["fa_bytes"]) + int(fields["window_bytes"]) == int(fields["allocated"]) == sum(store.objects.values())
    # decision-neutral: the line changes nothing the evictor decides on
    before = (dict(ev.index.block_refs), dict(ev.index.page_refs), list(ev.index._heap))
    ev.index_report(*store.fill())
    assert (dict(ev.index.block_refs), dict(ev.index.page_refs), list(ev.index._heap)) == before


# ---- small-unit demotion (r23p 11-13; --demote-small-tokens, off by default) ----


def small_evictor(store, clock, tokens=16384, s=300.0):
    return PoolEvictor(store.batch_remove, store.fill, high=0.5, low=0.4, clock=clock, demote_small_tokens=tokens,
                       demote_small_s=s)


def test_small_unit_demotion_is_off_by_default_and_lru_is_unchanged():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = evictor_for(store, clock)
    ev.receive(*message(chain("big", 3000), 3000))   # t = 1000, 96 k tokens
    clock.now += 100
    ev.receive(*message(chain("small", 100), 100))   # t = 1100, 3.2 k tokens
    assert ev.index.small_added == 0 and not ev.small_engaged
    assert ev.index.next_victim().end == 3000, "plain LRU: the older end goes first"
    assert "small-unit demotion" not in ev.report(*store.fill())


def test_a_small_end_is_ordered_demote_s_older_than_its_save():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = small_evictor(store, clock)
    ev.receive(*message(chain("big", 3000), 3000))   # t = 1000: priority 1000
    clock.now += 100
    ev.receive(*message(chain("small", 100), 100))   # t = 1100: priority 1100 - 300 = 800
    assert ev.index.small_added == 1
    assert ev.index.next_victim().end == 100, "the small end leaves before an older deep one"


def test_demotion_is_a_time_shift_not_an_absolute_rank():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = small_evictor(store, clock)
    ev.receive(*message(chain("old-big", 3000), 3000))   # t = 1000: priority 1000
    clock.now += 400
    ev.receive(*message(chain("small", 100), 100))       # t = 1400: priority 1100 > 1000
    assert ev.index.next_victim().end == 3000, "a deep end older than the demotion still goes first"


def test_the_threshold_is_on_the_end_depth_in_tokens():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = small_evictor(store, clock, tokens=16384)
    below, at = chain("below", 511), chain("at", 512)    # 16,352 and 16,384 tokens at 32 tokens per block
    ev.receive(*message(below, 511))
    ev.receive(*message(at, 512))
    small = {u.end: ev.index.is_small(u) for u in ev.index.units.values()}
    assert small == {511: True, 512: False} and ev.index.small_added == 1


def test_a_resaved_or_reaged_small_end_stays_demoted():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = small_evictor(store, clock)
    small = chain("s", 100)
    ev.receive(*message(small, 100))                 # t = 1000
    clock.now += 50
    ev.receive(*message(chain("big", 3000), 3000))   # t = 1050: priority 1050
    clock.now += 50
    ev.receive(*message(small, 100))                 # the same end saved again at t = 1100: priority 800
    assert ev.index.small_added == 1, "a re-save is not a new small end"
    assert ev.index.next_victim().end == 100


def test_an_unclean_end_still_goes_first():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = small_evictor(store, clock)
    ev.receive(*message(chain("small", 100), 100))
    ev.receive(*message(chain("u", 3000), 3000, clean=False))
    assert ev.index.next_victim().clean is False


def test_small_demotion_evicts_the_small_unit_whole_and_engages_once(monkeypatch):
    notes = []
    monkeypatch.setattr(eviction, "_note", notes.append)
    clock = Clock()
    big, small = chain("big", 40), chain("small", 20)
    store = FakeStore(capacity=0)
    for hashes, end in ((big, 40), (small, 20)):
        store.put_unit(hashes, end)
    store.capacity = int(sum(store.objects.values()) / 0.55)  # fill 0.55 > high 0.5
    ev = small_evictor(store, clock, tokens=1024)   # 20 blocks = 640 tokens: small; 40 blocks = 1,280: not
    ev.receive(*message(big, 40))
    clock.now += 10
    ev.receive(*message(small, 20))
    ev.run_pass()
    assert not (unit_keys(small, 20) & store.objects.keys()), "the small unit went, all of it"
    assert unit_keys(big, 40) <= store.objects.keys(), "the older deep unit stayed"
    assert sum("small-unit demotion engaged" in n for n in notes) == 1
    line = ev.report(*store.fill())
    assert "small-unit demotion < 1024 tok by 300 s: 1 small ends indexed, 0 retained" in line
    assert ev.index.small_retained == sum(1 for u in ev.index.units.values() if ev.index.is_small(u)) == 0


def test_the_retained_small_counter_follows_gc_forgets_and_evictions():
    clock = Clock()
    store = FakeStore(capacity=10**9)
    ev = small_evictor(store, clock, tokens=1024)
    a = chain("conv", 30)
    ev.receive(*message(a, 10))                                  # 320 tokens: small
    ev.receive(*message(a, 20, resume=10, gc_end=10))            # 640 tokens: small; the endpoint GC forgets the first
    assert ev.index.small_added == 2 and ev.index.small_retained == 1
    ev.receive(*message(a, 30, resume=20, gc_end=20))            # 960 tokens: small; forgets the second
    assert ev.index.small_retained == 1 == sum(1 for u in ev.index.units.values() if ev.index.is_small(u))
    ev.index.evicted(ev.index.next_victim())
    assert ev.index.small_retained == 0


def test_negative_demotion_settings_are_refused():
    store = FakeStore(capacity=10)
    with pytest.raises(ValueError):
        PoolEvictor(store.batch_remove, store.fill, demote_small_tokens=-1)
    with pytest.raises(ValueError):
        PoolEvictor(store.batch_remove, store.fill, demote_small_tokens=16384, demote_small_s=-5)


def test_the_cli_carries_the_demotion_knobs(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def fake_serve(evictor, bind, **kwargs):
        seen["tokens"], seen["s"] = evictor.index.demote_small_tokens, evictor.index.demote_small_s
        raise Stop

    class FakeStoreClient:
        def batch_remove(self, keys, force):
            return [0] * len(keys)

        def close(self):
            pass

    import tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config as config_mod
    import tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker as worker_mod
    monkeypatch.setattr(eviction, "serve", fake_serve)
    monkeypatch.setattr(worker_mod, "_open_store", lambda cfg: (FakeStoreClient(), None))
    monkeypatch.setattr(config_mod.MooncakeStoreConnectorConfig, "from_file",
                        staticmethod(lambda path: SimpleNamespace(global_segment_size=1, local_buffer_size=1)))
    monkeypatch.setattr("dataclasses.replace", lambda obj, **kw: obj)
    with pytest.raises(Stop):
        eviction.main(["--metrics", "http://x/metrics", "--config", "c.json", "--demote-small-tokens", "16384",
                       "--demote-small-s", "250"])
    assert seen == {"tokens": 16384, "s": 250.0}
    with pytest.raises(Stop):
        eviction.main(["--metrics", "http://x/metrics", "--config", "c.json"])
    assert seen == {"tokens": 0, "s": 0.0}, "off by default"
