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
"""The copy-on-save save path when the ring is short (TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_WAIT), and how the save
thread waits for a pass's copy (TRTLLM_MOONCAKE_STORE_BLOCKING_SAVE_WAIT).

What matters: with the switch a pass that does not fit the ring's free space waits in `wait_for_save` until the save
thread gives room back, then goes out whole (no page dropped, the stored bytes are the pass's); without it the pass
drops its tail at once, as before; a pass larger than the whole ring, or a wait that sees no room within the timeout,
still drops what does not fit; the ring's wait returns only once its oldest ranges are back. With the blocking-wait
switch the event the save thread waits on is a blocking-sync one, and the thread sleeps rather than spins while the
copy waits behind the GPU's queued work. The save thread's stats split an item's time into waiting for its copy (the
GPU), backlog behind earlier items, and the put. With TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_SPLIT a pass larger than the
whole ring goes out in pieces and lands whole (a 16 GiB pass through a 4 GiB ring), its end recorded once.

The ring tests run on the CPU. The worker tests need a GPU: the KV pool is a device tensor, the copies are the real
device-to-host copies on the worker's copy stream, and the store is an in-process fake that keeps the bytes it is
handed and whose puts block while a gate is closed (a save thread held mid-put).
"""

import contextlib
import ctypes
import hashlib
import json
import re
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    EndpointRef,
    MooncakeStoreMetadata,
    PageRemoval,
    PageTransfer,
    RequestTransfers,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TPB = 32
PAGE = 4096
SLOTS = 16


# ---- the ring --------------------------------------------------------------------------------------------------------


class _Registrar:
    def register_buffer(self, address, size):
        return 0

    def unregister_buffer(self, address):
        return 0


def test_ring_wait_returns_once_the_oldest_range_is_back():
    ring = staging.HostSnapshotRing(capacity=1000, store=_Registrar())
    first = ring.take(600)
    assert ring.largest() == 400
    assert not ring.wait_for_room(500, 0.05)
    threading.Timer(0.1, ring.give_back, args=(first,)).start()
    began = time.monotonic()
    assert ring.wait_for_room(500, 5.0)
    assert time.monotonic() - began >= 0.08
    assert ring.take(500) is not None


def test_ring_wait_needs_the_oldest_range_back_not_any_range():
    ring = staging.HostSnapshotRing(capacity=1000, store=_Registrar())
    first, second = ring.take(300), ring.take(300)
    ring.give_back(second)  # not the oldest: frees nothing yet
    assert ring.largest() == 400
    assert not ring.wait_for_room(700, 0.05)
    ring.give_back(first)
    assert ring.wait_for_room(1000, 0.0)


def test_ring_wait_refuses_more_than_the_capacity_at_once():
    ring = staging.HostSnapshotRing(capacity=1000, store=_Registrar())
    began = time.monotonic()
    assert not ring.wait_for_room(1001, 5.0)
    assert time.monotonic() - began < 1.0


# ---- the worker ------------------------------------------------------------------------------------------------------


class GatedStore:
    """Keeps every value it is handed (copied out of the caller's buffers at put time); puts block while `gate` is
    clear."""

    def __init__(self):
        self.objects = {}
        self.gate = threading.Event()
        self.gate.set()
        self._lock = threading.Lock()

    def register_buffer(self, address, size):
        return 0

    def unregister_buffer(self, address):
        return 0

    def batch_is_exist(self, keys):
        with self._lock:
            return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        self.gate.wait()
        with self._lock:
            for key, buffers, lengths in zip(keys, addresses, sizes):
                self.objects[key] = b"".join(ctypes.string_at(int(a), int(n)) for a, n in zip(buffers, lengths))
        return [sum(lengths) for lengths in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        return [-1] * len(keys)

    def remove(self, key):
        with self._lock:
            self.objects.pop(key, None)
        return 0

    def close(self):
        pass


def make_llm_args():
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=True,
        kv_connector_config=SimpleNamespace(connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)),
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "test-model",
                "role": "producer",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    for name in (W.COPY_ON_SAVE_WAIT_ENV, W.COPY_ON_SAVE_SPLIT_ENV, W.COPY_ON_SAVE_GIB_ENV, W.BLOCKING_SAVE_WAIT_ENV,
                 "TRTLLM_MOONCAKE_STORE_EVICTOR", "TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE", W.SAVE_THREADS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(W.COPY_ON_SAVE_ENV, "1")
    # No store self-test objects, and no scan / checksum: the stored objects are exactly the pages' bytes.
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_SELFTEST", "0")
    monkeypatch.setenv(W.NONFINITE_SCAN_ENV, "0")
    monkeypatch.setenv(W.CHECKSUM_ENV, "0")
    fake = GatedStore()
    monkeypatch.setattr(W, "_open_store", lambda _config: (fake, "10.0.0.1"))
    monkeypatch.setattr(W, "validate_node_budget", lambda _config, **_kwargs: None)
    yield fake
    fake.gate.set()
    W._LOCAL_WORKER = None
    W._LOCAL_WORKER_READY.clear()


def set_ring(monkeypatch, pages):
    monkeypatch.setenv(W.COPY_ON_SAVE_GIB_ENV, repr(pages * PAGE / float(1 << 30)))


def device_pages():
    torch.manual_seed(0)
    return torch.randint(0, 256, (SLOTS, PAGE), dtype=torch.uint8, device="cuda")


def layout_of(pages):
    region = KvCacheRegion(
        base=pages.data_ptr(),
        size=PAGE,
        stride=PAGE,
        num_slots=SLOTS,
        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
    )
    group = KvCacheLayerGroupLayout(layer_group_id=0, layer_ids=(0,), window_size=None, regions=(region,))
    return KvCacheLayout(tokens_per_block=TPB, groups=(group,))


@contextlib.contextmanager
def make_worker(fake, pages):
    worker = W.MooncakeStoreConnectorWorker(make_llm_args())
    worker.register_kv_cache_layout(layout_of(pages))
    try:
        yield worker
    finally:
        fake.gate.set()
        worker.shutdown()


def block_hash(request_id, slot):
    return hashlib.sha256(f"{request_id}/{slot}".encode()).digest()[:16]


def save_pass(worker, request_id, slots):
    """One forward's saves: `slots` of request `request_id`, handed over at `wait_for_save`; its host seconds."""
    pages = [PageTransfer(block_hash(request_id, slot), 0, slot) for slot in slots]
    worker.bind_connector_meta(MooncakeStoreMetadata(saves=[RequestTransfers(request_id, pages)]))
    began = time.monotonic()
    worker.wait_for_save(torch.cuda.current_stream())
    return time.monotonic() - began


def stored(worker, fake, request_id, slots):
    namespace = worker._namespaces[0]
    return {slot: fake.objects.get(namespace.key(block_hash(request_id, slot))) for slot in slots}


def wait_until(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the save thread")
        time.sleep(0.01)


def page_bytes(pages, slot):
    return pages[slot].cpu().numpy().tobytes()


@cuda
def test_a_pass_that_does_not_fit_waits_for_the_save_thread_and_goes_out_whole(store, monkeypatch):
    set_ring(monkeypatch, 3)
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    pages = device_pages()
    with make_worker(store, pages) as worker:
        store.gate.clear()
        assert save_pass(worker, 1, [0, 1]) < 1.0  # fits; the save thread holds it in its put
        threading.Timer(0.3, store.gate.set).start()
        assert save_pass(worker, 2, [2, 3]) >= 0.25  # one page free: waits until pass 1 has landed
        stats = worker._snapshot_stats
        assert (stats.passes, stats.pages, stats.dropped_pages, stats.waited_passes) == (2, 4, 0, 1)
        assert stats.wait_s >= 0.25 and worker._wait_failures == 0
        wait_until(lambda: None not in stored(worker, store, 2, [2, 3]).values())
        assert stored(worker, store, 1, [0, 1]) == {s: page_bytes(pages, s) for s in (0, 1)}
        assert stored(worker, store, 2, [2, 3]) == {s: page_bytes(pages, s) for s in (2, 3)}


@cuda
def test_a_copy_on_save_pass_counts_its_pages_as_device_to_host_save_bytes(store, monkeypatch):
    """The iteration line's d2h fields (profiling._d2h_fields) read kv_pool.d2h_bytes in every arm: the off arm's
    copy-on-save counts the pass's page bytes as "save" when it queues their copy into the ring, as the pool's
    copy-on-save does into its arena."""
    from tensorrt_llm._torch.pyexecutor import kv_pool

    set_ring(monkeypatch, 4)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        before = kv_pool.d2h_bytes()
        save_pass(worker, 1, [0, 1, 2])
        after = kv_pool.d2h_bytes()
        assert after["save"] - before["save"] == 3 * PAGE
        assert after["readback"] == before["readback"] and after["precopy"] == before["precopy"]


@cuda
def test_a_pass_that_fits_does_not_wait(store, monkeypatch):
    set_ring(monkeypatch, 4)
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    pages = device_pages()
    with make_worker(store, pages) as worker:
        store.gate.clear()
        assert save_pass(worker, 1, [0, 1]) < 1.0
        assert save_pass(worker, 2, [2, 3]) < 1.0
        stats = worker._snapshot_stats
        assert (stats.pages, stats.dropped_pages, stats.waited_passes) == (4, 0, 0)
        store.gate.set()
        wait_until(lambda: None not in stored(worker, store, 2, [2, 3]).values())


@cuda
def test_without_the_switch_a_pass_that_does_not_fit_drops_its_tail_at_once(store, monkeypatch):
    set_ring(monkeypatch, 3)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        store.gate.clear()
        save_pass(worker, 1, [0, 1])
        assert save_pass(worker, 2, [2, 3]) < 0.2
        stats = worker._snapshot_stats
        assert (stats.pages, stats.dropped_pages, stats.waited_passes) == (3, 1, 0)
        store.gate.set()
        wait_until(lambda: stored(worker, store, 2, [2])[2] is not None)
        assert stored(worker, store, 2, [2, 3]) == {2: page_bytes(pages, 2), 3: None}


@cuda
def test_a_wait_that_sees_no_room_in_time_drops_what_does_not_fit(store, monkeypatch):
    set_ring(monkeypatch, 3)
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    monkeypatch.setattr(W, "COPY_ON_SAVE_WAIT_TIMEOUT_S", 0.2)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        store.gate.clear()  # the save thread never lands pass 1 within the timeout
        save_pass(worker, 1, [0, 1])
        assert 0.15 <= save_pass(worker, 2, [2, 3]) < 5.0
        stats = worker._snapshot_stats
        assert (stats.pages, stats.dropped_pages) == (3, 1) and worker._wait_failures == 1


@cuda
def test_a_pass_larger_than_the_ring_drops_without_waiting(store, monkeypatch):
    set_ring(monkeypatch, 3)
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    pages = device_pages()
    with make_worker(store, pages) as worker:
        assert save_pass(worker, 1, [0, 1, 2, 3]) < 1.0
        stats = worker._snapshot_stats
        assert (stats.pages, stats.dropped_pages, stats.waited_passes) == (3, 1, 0) and worker._wait_failures == 1
        wait_until(lambda: None not in stored(worker, store, 1, [0, 1, 2]).values())
        assert stored(worker, store, 1, [3])[3] is None


@cuda
@pytest.mark.parametrize("blocking", [False, True])
def test_the_save_thread_waits_on_a_blocking_event_only_with_the_switch(store, monkeypatch, blocking):
    set_ring(monkeypatch, 4)
    if blocking:
        monkeypatch.setenv(W.BLOCKING_SAVE_WAIT_ENV, "1")
    created = []
    real = torch.cuda.Event

    class Recording(real):
        def __new__(cls, *args, **kwargs):
            created.append((kwargs.get("enable_timing", False), kwargs.get("blocking", False)))
            return super().__new__(cls, *args, **kwargs)

    pages = device_pages()
    with make_worker(store, pages) as worker:
        monkeypatch.setattr(torch.cuda, "Event", Recording)
        save_pass(worker, 1, [0, 1])
        monkeypatch.setattr(torch.cuda, "Event", real)
        # The copy's timing events, and the one event the save thread waits on.
        assert sorted(created) == [(False, blocking), (True, False), (True, False)]
        wait_until(lambda: None not in stored(worker, store, 1, [0, 1]).values())
        assert stored(worker, store, 1, [0, 1]) == {s: page_bytes(pages, s) for s in (0, 1)}


@cuda
@pytest.mark.parametrize("blocking", [False, True])
def test_with_the_switch_the_save_thread_sleeps_while_the_copy_waits_for_the_gpu(store, monkeypatch, blocking):
    set_ring(monkeypatch, 4)
    if blocking:
        monkeypatch.setenv(W.BLOCKING_SAVE_WAIT_ENV, "1")
    pages = device_pages()
    with make_worker(store, pages) as worker:
        torch.cuda.synchronize()
        torch.cuda._sleep(int(2e9))  # ~1 s of queued GPU work ahead of the pass, as a step the host ran ahead of
        save_pass(worker, 1, [0, 1])
        began, cpu = time.monotonic(), time.process_time()
        wait_until(lambda: None not in stored(worker, store, 1, [0, 1]).values())
        wall, cpu = time.monotonic() - began, time.process_time() - cpu
        print(f"blocking={blocking}: the save landed after {wall:.2f} s, process CPU {cpu:.2f} s")
        assert wall >= 0.3  # the copy did wait for the queued work
        if blocking:
            assert cpu < 0.3 * wall


SPLIT = re.compile(r"per copy-on-save item \((\d+)\): copy done after ([\d.]+)s .*backlog ([\d.]+)s .*put ([\d.]+)s")


def save_reports(monkeypatch):
    """Every save item reports at once; the save thread's report lines, in order."""
    lines = []
    monkeypatch.setattr(W, "LOAD_STATS_INTERVAL", 0.0)
    real = W.logger.info

    def info(msg, *args, **kwargs):
        if " saves: " in str(msg):
            lines.append(str(msg))
        return real(msg, *args, **kwargs)

    monkeypatch.setattr(W.logger, "info", info)
    return lines


@cuda
def test_an_item_held_behind_another_put_is_backlog_not_waiting_for_the_gpu(store, monkeypatch):
    set_ring(monkeypatch, 4)
    lines = save_reports(monkeypatch)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        store.gate.clear()
        save_pass(worker, 1, [0, 1])  # the save thread holds it in its put
        save_pass(worker, 2, [2, 3])  # its copy is done at once; it waits behind pass 1
        time.sleep(0.5)
        store.gate.set()
        wait_until(lambda: None not in stored(worker, store, 2, [2, 3]).values())
        wait_until(lambda: len(lines) >= 2)
    first, second = SPLIT.search(lines[0]), SPLIT.search(lines[1])
    assert first and second and first[1] == second[1] == "1"
    assert float(first[4]) >= 0.4  # pass 1: its put was held
    assert float(second[2]) < 0.2 and float(second[3]) >= 0.4  # pass 2: copy done at once, then backlog


@cuda
def test_an_item_whose_copy_waits_for_queued_gpu_work_is_waiting_for_the_gpu(store, monkeypatch):
    set_ring(monkeypatch, 4)
    lines = save_reports(monkeypatch)
    pages = device_pages()
    with make_worker(store, pages) as worker:
        torch.cuda.synchronize()
        torch.cuda._sleep(int(2e9))  # ~1 s of queued GPU work ahead of the pass
        save_pass(worker, 1, [0, 1])
        wait_until(lambda: None not in stored(worker, store, 1, [0, 1]).values())
        wait_until(lambda: len(lines) >= 1)
    first = SPLIT.search(lines[0])
    assert first and float(first[2]) >= 0.3 and float(first[3]) < 0.05


# ---- passes larger than the ring (COPY_ON_SAVE_SPLIT) ----------------------------------------------------------------


def info_lines(monkeypatch, marker):
    """The worker's INFO lines that contain `marker`, in order."""
    lines = []
    real = W.logger.info

    def info(msg, *args, **kwargs):
        if marker in str(msg):
            lines.append(str(msg))
        return real(msg, *args, **kwargs)

    monkeypatch.setattr(W.logger, "info", info)
    return lines


class Publisher:
    """The pool evictor's endpoint publisher, recording what it is handed."""

    def __init__(self):
        self.sent = []

    def __call__(self, endpoint, clean):
        self.sent.append((endpoint, clean))

    def close(self):
        pass


def end_entry(request_id, slots, end_block):
    pages = [PageTransfer(block_hash(request_id, slot), 0, slot) for slot in slots]
    return RequestTransfers(
        request_id, pages, end_block=end_block, end_hash=block_hash(request_id, "end"),
        endpoint=EndpointRef(end_block=end_block, resume_block=0, chain=None, unit_blocks={}),
    )


def test_slicing_keeps_a_request_end_with_its_last_page():
    a, b, c = end_entry(1, [0, 1, 2], 3), RequestTransfers(2, [], end_block=0), end_entry(3, [3, 4, 5, 6], 4)
    first = W.MooncakeStoreConnectorWorker._slice_entries([a, b, c], 0, 2)
    assert [(p.request_id, len(p.pages), p.end_block, p.endpoint) for p in first] == [(1, 2, None, None)]
    second = W.MooncakeStoreConnectorWorker._slice_entries([a, b, c], 2, 5)
    assert [(p.request_id, len(p.pages), p.end_block) for p in second] == [(1, 1, 3), (3, 2, None)]
    assert second[0].endpoint is a.endpoint and second[0].pages == a.pages[2:]
    last = W.MooncakeStoreConnectorWorker._slice_entries([a, b, c], 5, 7)
    assert [(p.request_id, len(p.pages), p.end_block) for p in last] == [(2, 0, 0), (3, 2, 4)]
    assert last[1].endpoint is c.endpoint and last[1].pages == c.pages[2:]


@cuda
def test_a_pass_larger_than_the_ring_goes_out_in_pieces_and_its_end_is_recorded_once(store, monkeypatch):
    set_ring(monkeypatch, 4)  # a piece is at most a quarter of the ring: one page
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    monkeypatch.setenv(W.COPY_ON_SAVE_SPLIT_ENV, "1")
    ledger = info_lines(monkeypatch, "ledger save:")
    pages = device_pages()
    with make_worker(store, pages) as worker:
        published = Publisher()
        worker.endpoint_publisher = published
        entry = end_entry(1, list(range(SLOTS)), SLOTS)
        worker.bind_connector_meta(MooncakeStoreMetadata(saves=[entry]))
        store.gate.clear()
        threading.Timer(0.3, store.gate.set).start()
        began = time.monotonic()
        worker.wait_for_save(torch.cuda.current_stream())
        assert time.monotonic() - began >= 0.25  # the later pieces waited for the earlier ones' room
        stats = worker._snapshot_stats
        assert (stats.passes, stats.pages, stats.dropped_pages) == (1, SLOTS, 0)
        assert (stats.split_passes, stats.split_pieces) == (1, SLOTS) and worker._wait_failures == 0
        wait_until(lambda: None not in stored(worker, store, 1, range(SLOTS)).values())
        assert stored(worker, store, 1, range(SLOTS)) == {s: page_bytes(pages, s) for s in range(SLOTS)}
        wait_until(lambda: len(ledger) >= 1)
        assert worker.get_finished([1], []) == ([1], [])
    assert len(ledger) == 1 and f"pages={SLOTS}/{SLOTS} " in ledger[0] and " dropped=0 " in ledger[0]
    assert " put_missing=0 " in ledger[0]
    assert published.sent == [(entry.endpoint, True)]


@cuda
def test_the_removals_a_pass_holds_wait_for_its_last_piece(store, monkeypatch):
    set_ring(monkeypatch, 4)
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    monkeypatch.setenv(W.COPY_ON_SAVE_SPLIT_ENV, "1")
    pages = device_pages()
    with make_worker(store, pages) as worker:
        queued = []
        monkeypatch.setattr(
            worker, "_queue_window_removals",
            lambda removals: queued.append((list(removals), dict(stored(worker, store, 1, range(8))))),
        )
        removal = PageRemoval(block_hash(1, "old"), 0, request_id=1)
        store.gate.clear()
        threading.Timer(0.2, store.gate.set).start()
        worker._snapshot_and_queue([end_entry(1, list(range(8)), 8)], torch.cuda.current_stream(), [removal])
        wait_until(lambda: len(queued) == 1)
        time.sleep(0.1)
    removals, at_that_time = queued[0]
    assert removals == [removal] and len(queued) == 1
    assert None not in at_that_time.values()  # every piece had landed


class MarkerStore(GatedStore):
    """Keeps each object's length and its first and last 8 bytes only (a 16 GiB pass stays cheap to check)."""

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        with self._lock:
            for key, buffers, lengths in zip(keys, addresses, sizes):
                n = sum(int(x) for x in lengths)
                head = ctypes.string_at(int(buffers[0]), 8)
                tail = ctypes.string_at(int(buffers[-1]) + int(lengths[-1]) - 8, 8)
                self.objects[key] = (n, head, tail)
        return [sum(lengths) for lengths in sizes]


@cuda
def test_a_16_gib_pass_lands_fully_with_a_4_gib_ring(store, monkeypatch):
    page, slots = 64 << 20, 256  # 256 pages of 64 MiB: one 16 GiB pass
    free, _ = torch.cuda.mem_get_info()
    if free < (slots * page) + (4 << 30):
        pytest.skip("needs ~20 GiB of free device memory")
    big = MarkerStore()
    monkeypatch.setattr(W, "_open_store", lambda _config: (big, "10.0.0.1"))
    monkeypatch.setenv(W.COPY_ON_SAVE_GIB_ENV, "4")
    monkeypatch.setenv(W.COPY_ON_SAVE_WAIT_ENV, "1")
    monkeypatch.setenv(W.COPY_ON_SAVE_SPLIT_ENV, "1")
    pages = torch.empty((slots, page), dtype=torch.uint8, device="cuda")
    words = pages.view(torch.int64)
    words[:, 0] = torch.arange(slots, device="cuda")
    words[:, -1] = -torch.arange(slots, device="cuda") - 1
    region = KvCacheRegion(base=pages.data_ptr(), size=page, stride=page, num_slots=slots,
                           buffers=(KvCacheBufferRef(layer_id=0, role="key"),))
    layout = KvCacheLayout(tokens_per_block=TPB, groups=(
        KvCacheLayerGroupLayout(layer_group_id=0, layer_ids=(0,), window_size=None, regions=(region,)),))
    worker = W.MooncakeStoreConnectorWorker(make_llm_args())
    worker.register_kv_cache_layout(layout)
    try:
        transfers = [PageTransfer(block_hash(1, s), 0, s) for s in range(slots)]
        worker.bind_connector_meta(MooncakeStoreMetadata(saves=[RequestTransfers(1, transfers, end_block=slots)]))
        worker.wait_for_save(torch.cuda.current_stream())
        stats = worker._snapshot_stats
        assert (stats.pages, stats.dropped_pages, stats.split_pieces) == (slots, 0, 16) and worker._wait_failures == 0
        namespace = worker._namespaces[0]
        keys = [namespace.key(block_hash(1, s)) for s in range(slots)]
        wait_until(lambda: all(key in big.objects for key in keys), timeout=120.0)
        for s, key in enumerate(keys):
            n, head, tail = big.objects[key]
            assert n == page
            assert int.from_bytes(head, "little", signed=True) == s
            assert int.from_bytes(tail, "little", signed=True) == -s - 1
    finally:
        worker.shutdown()
