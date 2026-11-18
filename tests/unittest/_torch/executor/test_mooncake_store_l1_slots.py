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
"""Unit tests of the L1-exclusive slot engine (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=2, l1_slots.py).

What matters: a stored run is placed by position (the root by KVCM's key of the request's first block, a later run
by its parent's slot and the request holding that block) with the request's page table and key hashes; a placed
block's reference is gathered once its producing writes are done; a removed block only this rank holds is copied
at the drain point that reports its removal, fenced on every stream that could write its page, under its store key,
with the byte guard over the batch; store copies are not rescued (promoted ones only if the ring has room); what
cannot be placed or copied is counted, never published wrongly.

CPU only, with the fakes of test_mooncake_store_l1_exclusive (store, device memory, sink) and a host-memory stand-in
for the engine's GPU work.
"""

import ctypes
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_mooncake_store_l1_exclusive as base
from test_mooncake_store_l1_exclusive import (  # noqa: F401 (fixtures)
    PAGE,
    TPB,
    DeviceMemory,
    FakeEvent,
    FakeSink,
    chain,
    fake_root_wire,
    make_worker,
    prompt,
    removed,
    set_sizes,
    stored,
    wait_for,
    wires,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
    eviction,
    l1_exclusive,
    l1_slots,
)

pytestmark = pytest.mark.cpu_only

# The first engine's fixtures (the store, its config), shared.
fake_store = base.fake_store
store_config = base.store_config


class FakeSlotOps:
    """The slot engine's GPU work on host memory: gathers read the samples, copies memmove the pages."""

    def __init__(self, presaver):
        self.regions = presaver._regions
        self.columns = presaver._columns
        self.block_bytes = presaver.block_bytes
        self.buffers = []
        self.copies = []
        self.gathers = []

    def mark(self, streams):
        return FakeEvent("mark")

    def host_buffer(self, nbytes):
        buffer = (ctypes.c_uint8 * nbytes)()
        self.buffers.append(buffer)
        return ctypes.addressof(buffer), buffer

    def _write_samples(self, slots, address):
        position = address
        for row in slots:
            for g, slot in enumerate(row):
                for (region_base, stride, _), cols in zip(self.regions[g], self.columns[g]):
                    for col in cols:
                        ctypes.memmove(position, region_base + stride * int(slot) + col, 1)
                        position += 1

    def gather(self, slots, out_address, *, after):
        self._write_samples(slots, out_address)
        self.gathers.append(len(slots))
        return FakeEvent("gather")

    def copy(self, slots, ring_address, post_address, *, after, fence):
        position = ring_address
        for row in slots:
            for g, slot in enumerate(row):
                for region_base, stride, size in self.regions[g]:
                    ctypes.memmove(position, region_base + stride * int(slot), size)
                    position += size
        self._write_samples(slots, post_address)
        self.copies.append(
            SimpleNamespace(slots=[int(r[0]) for r in slots], fence=list(fence), after=after)
        )
        return FakeEvent("copy")

    def drain(self):
        pass


@pytest.fixture
def slots_env(monkeypatch):
    monkeypatch.setenv(l1_exclusive.L1_EXCLUSIVE_ENV, l1_slots.SLOTS_ENGINE)
    monkeypatch.setenv(base.worker_module.COPY_ON_SAVE_ENV, "1")
    monkeypatch.delenv(l1_exclusive.RESCUE_WAIT_MS_ENV, raising=False)
    # Computed blocks exclusive too: the rescue mechanics on the blocks a request computes (write-through mode below).
    monkeypatch.setenv(l1_slots.WRITE_THROUGH_ENV, "0")
    # The store self-test (default on) writes its own objects into the fake store; these tests count stored objects.
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_SELFTEST", "0")
    set_sizes(monkeypatch, ring_pages=64, window_pages=16, iter_pages=32)


def engage(worker, sink=None):
    presaver = worker.l1_presaver
    assert isinstance(presaver, l1_slots.L1SlotPresaver) and worker.l1_presave == presaver.presave
    ops = presaver._ops = FakeSlotOps(presaver)
    presaver._root_wire = fake_root_wire
    kvm = SimpleNamespace(impl=object(), l1_exclusive_event_sink=sink or FakeSink())
    worker.l1_presave(kvm, "current", "execution")
    assert presaver.engaged
    return presaver, kvm, ops


def iterate(worker, kvm, times=1):
    for _ in range(times):
        worker.l1_presave(kvm, "current", "execution")


def commit(presaver, kvm, worker, sink, tokens, slots, request_id=7, first=0, **marks):
    """A request holds [0, len(slots)) with its page table, commits blocks [first, ...) and gets their references."""
    presaver.hold(
        request_id,
        chain(tokens),
        len(slots),
        pages={0: list(slots)},
        first_tokens=tokens[:TPB],
        **marks,
    )
    sink.push(stored(tokens, first=first))
    iterate(worker, kvm, 3)  # placed, gathered, harvested


def test_a_root_run_is_placed_by_its_first_key_and_rescued_when_evicted(fake_store, slots_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 4)
        commit(presaver, kvm, worker, sink, tokens, [3, 5, 7, 9])
        assert presaver.counts["stored"] == 4 and presaver.counts["stored_unplaced"] == 0
        assert presaver.counts["refs"] == 4 and ops.gathers == [4]
        expected = {s: device.page(s) for s in (3, 5, 7, 9)}
        presaver.release(7)
        # Evicted by this iteration's allocations: copied at the after-schedule drain, before any writer.
        sink.push(removed(tokens, [3, 2, 1, 0]))
        worker.start_load_kv("load stream")
        (copy,) = ops.copies
        assert copy.slots == [9, 7, 5, 3] and copy.fence == ["current", "execution", "load stream"]
        for slot in (3, 5, 7, 9):
            device.scribble(slot)
        wait_for(lambda: len(fake_store.objects) == 4)
        namespace = worker._namespaces[0]
        for block, slot in enumerate([3, 5, 7, 9]):
            assert fake_store.objects[namespace.key(chain(tokens)[block])] == expected[slot]
        assert presaver.counts["rescued"] == 4 and presaver.counts["lost"] == 0
        wait_for(lambda: presaver.counts["guard_checked"] == 4)
        assert presaver.counts["guard_dropped"] == 0
        assert not presaver.slot_live.any() and not presaver._w2s


def test_a_later_run_is_placed_by_its_parents_slot_and_the_holding_request(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 5)
        presaver.hold(7, chain(tokens), 2, pages={0: [1, 2]}, first_tokens=tokens[:TPB])
        sink.push(stored(tokens, 0, 2))
        iterate(worker, kvm)
        # The next chunk: the page table grows, the run hangs off block 1.
        presaver.hold(7, chain(tokens), 5, pages={0: [1, 2, 3, 4, 6]})
        sink.push(stored(tokens, 2, 5))
        iterate(worker, kvm)
        assert presaver.counts["stored"] == 5 and presaver.counts["stored_unplaced"] == 0
        slots = [presaver._w2s[w] for w in wires(tokens)]
        assert slots == [1, 2, 3, 4, 6]
        assert [bytes(presaver.slot_key[s]) for s in slots] == list(chain(tokens))
        assert presaver.slot_depth[slots].tolist() == [0, 1, 2, 3, 4]


def test_store_copies_are_not_rescued_and_promoted_ones_only_with_room(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 4)
        # Blocks 0-1 were in the store at lookup; a load promoted blocks 2-3.
        commit(presaver, kvm, worker, sink, tokens, [3, 5, 7, 9], stored=(0, 4), promoted=(2, 4))
        assert presaver.slot_state[[3, 5]].tolist() == [l1_slots.IN_STORE] * 2
        assert presaver.slot_state[[7, 9]].tolist() == [l1_slots.PROMOTED] * 2
        assert ops.gathers == [2]  # no reference for blocks the store holds
        ring = worker._snapshot_ring
        busy = ring.take(ring.largest())  # no room: the promoted blocks are not waited for
        sink.push(removed(tokens, [3, 2, 1, 0]))
        worker.start_load_kv("load stream")
        assert ops.copies == []
        counts = presaver.counts
        assert (
            counts["removed_in_store"] == 2
            and counts["removed_promoted"] == 2
            and counts["lost"] == 0
        )
        ring.give_back(busy)


def test_a_block_only_this_rank_holds_waits_for_ring_room_within_the_budget(
    fake_store, slots_env, monkeypatch
):
    monkeypatch.setenv(l1_exclusive.RESCUE_WAIT_MS_ENV, "0")
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 3)
        commit(presaver, kvm, worker, sink, tokens, [3, 5, 7])
        ring = worker._snapshot_ring
        per_block = presaver.block_bytes + presaver.ref_len
        busy = ring.take(ring.largest() - per_block)  # room for one block
        sink.push(removed(tokens, [2, 1, 0]))
        worker.start_load_kv("load stream")
        assert [len(c.slots) for c in ops.copies] == [1]
        assert presaver.counts["rescued"] == 1 and presaver.counts["lost_rescue_short"] == 2
        ring.give_back(busy)


def test_unplaced_runs_and_unresolved_blocks_are_counted_never_copied(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens, orphan = prompt(1000, 2), prompt(2000, 3)
        # No hold: nothing to place it with yet. A run off an unknown parent: neither. Both wait for a hold ...
        sink.push(stored(tokens), stored(orphan, first=1))
        iterate(worker, kvm)
        assert presaver.counts["stored_waiting"] == 4 and not presaver._w2s
        # ... at most WAIT_ITERS iterations, then they are counted as never placed.
        for _ in range(l1_slots.WAIT_ITERS + 9):  # the age is looked at every 8th iteration
            iterate(worker, kvm)
            sink.push(SimpleNamespace(block_hashes=[]))  # a drain point with something in it
        iterate(worker, kvm)
        assert presaver.counts["stored_unplaced"] == 4 and not presaver._waiting
        # Placed but evicted before its reference was gathered: lost, counted.
        other = prompt(3000, 2)
        presaver.hold(9, chain(other), 2, pages={0: [4, 6]}, first_tokens=other[:TPB])
        sink.push(stored(other))
        worker.start_load_kv(
            "load stream"
        )  # placed at the after-schedule drain: its writes may be pending
        sink.push(removed(other, [1, 0]), removed(tokens, [1, 0]))
        iterate(worker, kvm)
        counts = presaver.counts
        assert (
            counts["lost_unresolved"] == 2 and counts["removed_unknown"] == 2 and ops.copies == []
        )


def test_a_loads_run_committed_before_its_requests_hold_is_placed_when_the_hold_comes(
    fake_store, slots_env
):
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        loaded, mine = prompt(1000, 3), prompt(1000, 3) + prompt(9000, 1)
        # The load lands and is committed; the request's first pass (its hold) comes in the next iteration.
        sink.push(stored(loaded))
        iterate(worker, kvm)
        assert presaver.counts["stored_waiting"] == 3 and not presaver._w2s
        presaver.hold(
            4, chain(mine), 4, pages={0: [7, 8, 9, 10]}, first_tokens=mine[:TPB], promoted=(0, 3)
        )
        worker.start_load_kv("load stream")  # the after-schedule drain retries it
        assert [presaver._w2s.get(w) for w in wires(loaded)] == [7, 8, 9]
        assert presaver.counts["stored_placed_late"] == 3 and not presaver._waiting
        assert presaver.slot_state[[7, 8, 9]].tolist() == [l1_slots.PROMOTED] * 3


def test_a_waiting_run_whose_blocks_were_removed_is_dropped(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 2)
        sink.push(stored(tokens))
        iterate(worker, kvm)
        sink.push(removed(tokens, [1, 0]))
        presaver.hold(4, chain(tokens), 2, pages={0: [7, 8]}, first_tokens=tokens[:TPB])
        iterate(worker, kvm)
        assert not presaver._w2s and presaver.counts["stored_unplaced"] == 2


def test_the_guard_drops_a_block_whose_page_changed_after_its_reference(fake_store, slots_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 3)
        commit(presaver, kvm, worker, sink, tokens, [3, 5, 7])
        device.scribble(5)  # a stale mapping or an unordered writer
        sink.push(removed(tokens, [2, 1, 0]))
        worker.start_load_kv("load stream")
        wait_for(lambda: presaver.counts["guard_checked"] == 3)
        namespace, hashes = worker._namespaces[0], chain(tokens)
        wait_for(lambda: len(fake_store.objects) == 2)
        assert set(fake_store.objects) == {namespace.key(hashes[0]), namespace.key(hashes[2])}
        assert presaver.counts["guard_dropped"] == 1


def test_a_slot_reused_in_the_same_drain_is_rescued_before_the_new_run_takes_it(
    fake_store, slots_env
):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        old, new = prompt(1000, 2), prompt(2000, 2)
        commit(presaver, kvm, worker, sink, old, [3, 5])
        presaver.release(7)
        presaver.hold(8, chain(new), 2, pages={0: [3, 5]}, first_tokens=new[:TPB])
        sink.push(removed(old, [1, 0]), stored(new))
        iterate(worker, kvm)
        assert presaver.counts["rescued"] == 2 and len(ops.copies) == 1
        assert [presaver._w2s[w] for w in wires(new)] == [3, 5]
        assert presaver.slot_state[[3, 5]].tolist() == [l1_slots.UNIQUE] * 2


def test_engine_selection_and_the_sink_switch(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        assert isinstance(worker.l1_presaver, l1_slots.L1SlotPresaver)
    # The checkout's KV cache manager (not an installed one): it attaches the private sink for either engine.
    source = (
        Path(__file__).resolve().parents[4]
        / "tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py"
    ).read_text()
    assert '"TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE", "0") in ("1", "2")' in source


class WideDevice(DeviceMemory):
    """DeviceMemory with many more slots (one group)."""

    def __init__(self, slots):
        self.groups = 1
        self.slots = slots
        self.buffer = (ctypes.c_uint8 * (PAGE * slots))()
        self.base = ctypes.addressof(self.buffer)

    def layout(self):
        group = KvCacheLayerGroupLayout(
            layer_group_id=0,
            layer_ids=(0,),
            window_size=None,
            regions=(
                KvCacheRegion(
                    base=self.base,
                    size=PAGE,
                    stride=PAGE,
                    num_slots=self.slots,
                    buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
                ),
            ),
        )
        return KvCacheLayout(tokens_per_block=TPB, groups=(group,))


def test_host_cost_of_a_burst_is_a_few_dict_operations_per_block(fake_store, slots_env, capsys):
    """Not a hard limit (shared machines): prints the per-block host cost of placing and evicting a large run."""
    big = 8192
    with make_worker(fake_store, WideDevice(big)) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, big)
        presaver.hold(7, chain(tokens), big, pages={0: list(range(big))}, first_tokens=tokens[:TPB])
        sink.push(stored(tokens))
        began = time.perf_counter()
        presaver._drain(presaver.iteration)
        placed = time.perf_counter() - began
        sink.push(removed(tokens, list(range(big - 1, -1, -1))))
        began = time.perf_counter()
        presaver._drain(presaver.iteration)  # no reference yet: the table work only
        evicted = time.perf_counter() - began
        with capsys.disabled():
            print(
                f"\nslot engine host cost per block: placing {1e6 * placed / big:.2f} us, evicting "
                f"{1e6 * evicted / big:.2f} us ({big} blocks)"
            )
        assert presaver.counts["stored_unplaced"] == 0 and presaver.counts["lost_unresolved"] == big


# ---- demotion feedback (eviction.py and the slot engine) ----


def test_evictor_removes_the_longest_lived_demoted_copy_first_and_tells_its_holder():
    a = chain(prompt(1000, 4))
    b = chain(prompt(5000, 4))
    evictor, removed_keys = base.make_evictor((950, 1000))
    base.receive(evictor, base.unit_frames(a, 4, [3]))
    base.receive(evictor, base.unit_frames(b, 4, [3]))
    evictor.demote(
        {"uid": a[3].hex(), "blocks": 4, "rank": 0, "reply": "tcp://a:1", "residual_s": 10}
    )
    evictor.demote(
        {"uid": b[3].hex(), "blocks": 4, "rank": 1, "reply": "tcp://b:1", "residual_s": 100}
    )
    evictor.run_pass()  # needs 150 B: b's other copy lives longest, its blocks go
    assert removed_keys[:4] == [f"ns/lg0/{h.hex()}" for h in reversed(b)]
    feedback = evictor.take_feedback()
    assert set(feedback) == {"tcp://b:1"}
    assert [feedback["tcp://b:1"][i : i + 16] for i in range(0, 64, 16)] == list(reversed(b))
    assert evictor.take_feedback() == {} and evictor.stats["feedback_blocks"] == 4


def test_evictor_keeps_blocks_their_holder_evicted_without_writing_back():
    a = chain(prompt(1000, 4))
    evictor, removed_keys = base.make_evictor((950, 1000))
    base.receive(evictor, base.unit_frames(a, 4, [3]))
    evictor.demote({"uid": a[3].hex(), "blocks": 4, "rank": 0, "reply": "tcp://a:1"})
    frames = eviction.undemote_message(rank=0, hashes=a[3] + a[2])
    evictor.undemote(json.loads(frames[1]), frames[2])
    evictor.run_pass()
    assert f"ns/lg0/{a[3].hex()}" not in removed_keys and f"ns/lg0/{a[2].hex()}" not in removed_keys
    assert f"ns/lg0/{a[1].hex()}" in removed_keys
    assert evictor.stats["kept_skipped"] == 2 and evictor.stats["undemoted"] == 2


def test_publisher_demotes_with_a_reply_and_undemotes_in_one_message():
    publisher = base.make_publisher()
    publisher.undemoted = 0
    publisher.demote(b"\x01" * 16, 5, reply="tcp://h:9", residual_s=12.5)
    publisher.undemote(b"\x02" * 32)
    demote, undemote = publisher._socket.sent
    assert json.loads(demote[1]) == {
        "uid": "01" * 16,
        "blocks": 5,
        "rank": 3,
        "reply": "tcp://h:9",
        "class": "ctx_l1",
        "residual_s": 12.5,
    }
    assert undemote[0] == eviction.UNDEMOTE_MAGIC and undemote[2] == b"\x02" * 32
    assert publisher.demoted == 1 and publisher.undemoted == 2


class FakePublisher:
    def __init__(self):
        self.demotes = []
        self.undemotes = []

    def demote(self, end_hash, blocks, reply=None, residual_s=None):
        self.demotes.append((end_hash, blocks, reply, residual_s))

    def undemote(self, hashes):
        self.undemotes.append(hashes)

    def close(self):
        pass


def test_feedback_makes_promoted_blocks_unique_and_unwritten_ones_are_undemoted(
    fake_store, slots_env
):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        publisher = worker.endpoint_publisher = FakePublisher()
        presaver._feedback = SimpleNamespace(
            address="tcp://me:1", take=lambda: b"", close=lambda: None
        )
        tokens = prompt(1000, 4)
        hashes = chain(tokens)
        commit(presaver, kvm, worker, sink, tokens, [3, 5, 7, 9], stored=(0, 4), promoted=(0, 4))
        assert presaver.slot_state[[3, 5, 7, 9]].tolist() == [l1_slots.PROMOTED] * 4
        # The evictor removed the store copies of blocks 0 and 1: they are only here now.
        blob = hashes[0] + hashes[1]
        presaver._feedback.take = lambda: blob
        iterate(worker, kvm)
        presaver._feedback.take = lambda: b""
        assert (
            presaver.slot_state[[3, 5, 7, 9]].tolist()
            == [l1_slots.UNIQUE] * 2 + [l1_slots.PROMOTED] * 2
        )
        assert presaver.counts["feedback_unique"] == 2
        ring = worker._snapshot_ring
        per_block = presaver.block_bytes + presaver.ref_len
        busy = ring.take(ring.largest() - 2 * per_block)  # room for the two unique ones only
        sink.push(removed(tokens, [3, 2, 1, 0]))
        worker.start_load_kv("load stream")
        assert sorted(c for copy in ops.copies for c in copy.slots) == [3, 5]
        # The two promoted blocks left without a copy: one UNDEMOTE keeps their store copies.
        assert publisher.undemotes == [hashes[3] + hashes[2]]
        ring.give_back(busy)
        wait_for(lambda: len(fake_store.objects) == 2)


def test_a_landed_promotion_is_demoted_with_this_ranks_feedback_address(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        presaver, kvm, ops = engage(worker, FakeSink())
        publisher = worker.endpoint_publisher = FakePublisher()
        presaver._feedback = SimpleNamespace(
            address="tcp://me:1", take=lambda: b"", close=lambda: None
        )
        tokens = prompt(1000, 2)
        hashes = chain(tokens)
        assert presaver.note_promotion(5, hashes[1], 2)
        pages = [base.PageTransfer(h, 0, slot) for h, slot in zip(hashes, (3, 4))]
        presaver.on_load_landed(base.RequestTransfers(5, pages), True)
        ((end_hash, blocks, reply, residual),) = publisher.demotes
        assert (end_hash, blocks, reply) == (hashes[1], 2) + ("tcp://me:1",) and residual > 0


# ---- write-through mode (the default) and request lifetimes ----


def test_write_through_mode_keeps_computed_blocks_in_the_store_and_writes_back_only_dropped_copies(
    fake_store, slots_env, monkeypatch
):
    monkeypatch.setenv(l1_slots.WRITE_THROUGH_ENV, "1")
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        assert presaver.write_through
        presaver._feedback = SimpleNamespace(
            address="tcp://me:1", take=lambda: b"", close=lambda: None
        )
        computed, loaded = prompt(1000, 2), prompt(5000, 3)
        commit(presaver, kvm, worker, sink, computed, [1, 2], request_id=1)
        commit(
            presaver,
            kvm,
            worker,
            sink,
            loaded,
            [3, 4, 5],
            request_id=2,
            stored=(0, 3),
            promoted=(0, 3),
        )
        assert presaver.slot_state[[1, 2]].tolist() == [l1_slots.IN_STORE] * 2
        assert presaver.slot_state[[3, 4, 5]].tolist() == [l1_slots.PROMOTED] * 3
        # The evictor removed the store copy of the loaded run's middle block only.
        middle = chain(loaded)[1]
        presaver._feedback.take = lambda: middle
        iterate(worker, kvm)
        presaver._feedback.take = lambda: b""
        sink.push(removed(computed, [1, 0]), removed(loaded, [2, 1, 0]))
        worker.start_load_kv("load stream")
        assert [copy.slots for copy in ops.copies] == [[4]]
        counts = presaver.counts
        assert (
            counts["rescued"] == 1
            and counts["removed_in_store"] == 2
            and counts["removed_promoted"] == 2
        )


def test_a_requests_last_run_is_placed_after_the_request_ended(fake_store, slots_env):
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm, ops = engage(worker, sink)
        tokens = prompt(1000, 3)
        presaver.hold(7, chain(tokens), 3, pages={0: [1, 2, 3]}, first_tokens=tokens[:TPB])
        # The last chunk is committed and the request released before the next drain point stores it.
        sink.push(stored(tokens))
        presaver.release(7)
        iterate(worker, kvm)
        assert [presaver._w2s.get(w) for w in wires(tokens)] == [1, 2, 3]
        assert presaver.counts["stored_waiting"] == 0
        # Forgotten WAIT_ITERS iterations later, with its entries of the key-hash index.
        for _ in range(l1_slots.WAIT_ITERS + 2):
            iterate(worker, kvm)
        assert 7 not in presaver._reqs and not presaver._holder
