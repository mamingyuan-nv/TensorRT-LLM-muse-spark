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
"""What an asynchronous store load waits for before it writes its pages (TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES).

What matters: a page whose previous user -- a step still running -- has not finished must not be written by the load
until that user is done, with the switch exactly as without it; with the switch the load no longer waits for unrelated
work queued on the executor's stream; a load whose pages the executor's source cannot vouch for (no source ever
offered, an unknown request, a page missing from the snapshot, a failing source) falls back to the stream event,
counted by reason in the loader's report; and an offer of no source at all refuses the switch at start.

These run on the CPU through the worker's real loader thread and staging path: CUDA streams and events are modelled
by `FakeStream` (one thread per stream running its queued work in order; a queued wait holds every later item) and
the device by a dict of page bytes, with the staging copies (`_memcpy_async`) and stream syncs routed to the model.
The page-storage snapshot stands in for KVCacheManagerV2's: its `wait_ready` queues the wait for the page's previous
user on the given stream (the GPU test in kv_cache_manager_v2_tests checks the real one does).
"""

import contextlib
import json
import queue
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
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    PageTransfer,
    PrefixLoadTransfers,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.store_health import SELFTEST_ENV

TPB = 32
PAGE_BYTES = 64
NUM_SLOTS = 8
REQUEST = 7
PAGE = 5  # the page the load writes (slot 5 of layer group 0)
STEP_S = 0.4  # how long the "step still running" holds its page


# ---- a model of CUDA streams and of the device ----------------------------------------------------------------------


class FakeStream:
    """Runs queued work in order on its own thread; a queued wait holds everything queued after it."""

    def __init__(self, name):
        self.name = name
        self._work = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=f"fake-stream-{name}", daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._work.get()
            if item is None:
                return
            item()

    def enqueue(self, fn):
        self._work.put(fn)

    def wait(self, done: threading.Event):
        self.enqueue(lambda: done.wait(timeout=30))

    def record(self) -> threading.Event:
        done = threading.Event()
        self.enqueue(done.set)
        return done

    def drain(self):
        self.record().wait(timeout=30)

    def close(self):
        self._work.put(None)
        self._thread.join(timeout=5)


class FakeCudaEvent:
    """torch.cuda.Event over FakeStream: record() marks the point reached on the stream it is recorded on."""

    def __init__(self, *_args, **_kwargs):
        self._done = None

    def record(self, stream):
        self._done = stream.record()

    def query(self):
        return self._done is None or self._done.is_set()

    def synchronize(self):
        if self._done is not None:
            self._done.wait(timeout=30)


class FakeSnapshot:
    """A page-storage snapshot: the request's pages and, per page, the event its previous user completes."""

    def __init__(self, base_page_indices, previous_user_done, streams):
        self.base_page_indices = list(base_page_indices)
        self._done = previous_user_done
        self._streams = streams

    def wait_ready(self, cuda_stream):
        self._streams[int(cuda_stream)].wait(self._done)


class Device:
    """Page bytes by device address, and what a reader saw."""

    def __init__(self, page_addresses):
        self.bytes = {address: b"old" for address in page_addresses}

    def write(self, address):
        if address in self.bytes:
            self.bytes[address] = b"loaded"


# ---- the worker ------------------------------------------------------------------------------------------------------


class FakeStore:
    def __init__(self):
        self.objects = set()

    def register_buffer(self, address, size):
        return 0

    def unregister_buffer(self, address):
        return 0

    def batch_is_exist(self, keys):
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        self.objects.update(keys)
        return [sum(size) for size in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        return [sum(size) if key in self.objects else -1 for key, size in zip(keys, sizes)]

    def close(self):
        pass


def make_layout():
    base = 0x1000
    region = KvCacheRegion(
        base=base,
        size=PAGE_BYTES,
        stride=PAGE_BYTES,
        num_slots=NUM_SLOTS,
        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
    )
    group = KvCacheLayerGroupLayout(layer_group_id=0, layer_ids=(0,), window_size=None, regions=(region,))
    return KvCacheLayout(tokens_per_block=TPB, groups=(group,))


def page_address(slot):
    return 0x1000 + slot * PAGE_BYTES


@contextlib.contextmanager
def make_harness(tmp_path, monkeypatch, *, wait_pages: bool):
    """A staged worker with one loader thread, the stream model wired in, and the executor's stream.

    Entered inside the test (not a fixture): pytest-threadleak checks the call phase, so every thread the harness
    starts -- the streams' and the worker's -- has to be gone before the test returns.
    """
    config = tmp_path / "mooncake.json"
    config.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "test-model",
                "stage_through_host": True,
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config))
    monkeypatch.setenv(SELFTEST_ENV, "0")
    monkeypatch.setenv(worker_module.LOAD_THREADS_ENV, "1")
    monkeypatch.delenv(worker_module.LOAD_SPLIT_ENV, raising=False)
    store = FakeStore()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _config, **_kwargs: None)

    # The model replaces the device even on a host that has one: the staging slots stay unpinned and the loader opens
    # no stream of its own (handle 0); `queue_load` claims a device only while it queues.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # One stream per handle: the loader's (handle 0) and the executor's, where the step that still uses the page runs.
    streams = {0: FakeStream("loader")}
    executor = FakeStream("executor")
    device = Device([page_address(slot) for slot in range(NUM_SLOTS)])
    monkeypatch.setattr(
        staging_module,
        "_memcpy_async",
        lambda dst, src, size, kind, stream: streams[int(stream)].enqueue(lambda: device.write(int(dst))),
    )
    monkeypatch.setattr(worker_module, "_sync_stream", lambda handle: streams[int(handle)].drain())
    monkeypatch.setattr(torch.cuda, "Event", FakeCudaEvent)

    if wait_pages:
        monkeypatch.setenv(worker_module.LOAD_WAIT_PAGES_ENV, "1")
    else:
        monkeypatch.delenv(worker_module.LOAD_WAIT_PAGES_ENV, raising=False)
    llm_args = SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )
    worker = None
    try:
        worker = worker_module.MooncakeStoreConnectorWorker(llm_args)
        worker.register_kv_cache_layout(make_layout())
        yield SimpleNamespace(
            worker=worker, store=store, streams=streams, executor=executor, device=device
        )
    finally:
        if worker is not None:
            worker.shutdown()
        worker_module._LOCAL_WORKER = None
        worker_module._LOCAL_WORKER_READY.clear()
        for stream in [executor, *streams.values()]:
            stream.close()


def queue_load(h, reservation_id=11, request_id=REQUEST, page=PAGE, landing=None):
    """Queue one asynchronous load of one page the way `start_load_kv` does, on a host that claims a device
    (`landing`: the load's landing-gate ticket, test_mooncake_store_landing_loader.py)."""
    block_hash = bytes([page]) * 16
    h.store.objects.add(h.worker._namespaces[0].key(block_hash))
    prefix_load = PrefixLoadTransfers(
        reservation_id=reservation_id,
        is_async=True,
        transfers=RequestTransfers(request_id, [PageTransfer(block_hash, 0, page)]),
        landing=landing,
    )
    original = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        h.worker._queue_async_load(prefix_load, h.executor)
    finally:
        torch.cuda.is_available = original


def wait_landed(worker, reservation_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    landed = []
    while time.monotonic() < deadline:
        landed += worker.get_finished_prefix_loads()
        if reservation_id in landed:
            return time.monotonic()
        time.sleep(0.005)
    raise AssertionError(f"reservation {reservation_id} never landed")


def start_step_reading_the_page(h, page=PAGE):
    """The previous user of `page`: a step queued on the executor's stream, still running, that reads the page at its
    end. Returns (what it read, the event its completion sets -- the page's ready event)."""
    seen = {}
    done = threading.Event()

    def step():
        time.sleep(STEP_S)
        seen["bytes"] = h.device.bytes[page_address(page)]
        done.set()

    h.executor.enqueue(step)
    return seen, done


def run_previous_user_scenario(h):
    """A step still reading the page when its load is queued; the source vouches for the page."""
    seen, done = start_step_reading_the_page(h)
    h.worker.set_page_ready_source(
        lambda request_id, groups: {g: FakeSnapshot(range(NUM_SLOTS), done, h.streams) for g in groups}
        if request_id == REQUEST
        else None
    )
    queue_load(h)
    wait_landed(h.worker, 11)
    done.wait(timeout=10)
    return seen["bytes"]


# ---- the tests -------------------------------------------------------------------------------------------------------


def test_a_load_waits_for_the_step_still_reading_its_page(tmp_path, monkeypatch):
    with make_harness(tmp_path, monkeypatch, wait_pages=True) as h:
        assert run_previous_user_scenario(h) == b"old"
        assert h.device.bytes[page_address(PAGE)] == b"loaded"


def test_without_the_page_wait_the_running_step_reads_the_loaded_bytes(tmp_path, monkeypatch):
    """The test above has teeth: take the page wait out and the step sees the load's bytes mid-read."""
    monkeypatch.setattr(worker_module._PageWaits, "queue_on", lambda self, cuda_stream: None)
    with make_harness(tmp_path, monkeypatch, wait_pages=True) as h:
        assert run_previous_user_scenario(h) == b"loaded"


def test_without_the_switch_the_load_waits_for_the_stream_as_before(tmp_path, monkeypatch):
    with make_harness(tmp_path, monkeypatch, wait_pages=False) as h:
        seen, done = start_step_reading_the_page(h)
        queue_load(h)
        wait_landed(h.worker, 11)
        done.wait(timeout=10)
        assert seen["bytes"] == b"old"


@pytest.mark.parametrize("wait_pages", [True, False], ids=["switch_on", "switch_off"])
def test_unrelated_work_on_the_executor_stream_holds_the_load_only_without_the_switch(
    tmp_path, monkeypatch, wait_pages
):
    """The page's previous user finished long ago; the executor's stream is busy with an unrelated step."""
    with make_harness(tmp_path, monkeypatch, wait_pages=wait_pages) as h:
        already_done = threading.Event()
        already_done.set()
        h.worker.set_page_ready_source(
            lambda request_id, groups: {g: FakeSnapshot(range(NUM_SLOTS), already_done, h.streams) for g in groups}
        )
        h.executor.enqueue(lambda: time.sleep(STEP_S))
        started = time.monotonic()
        queue_load(h)
        took = wait_landed(h.worker, 11) - started
        h.executor.drain()
        if wait_pages:
            assert took < STEP_S / 2, took
        else:
            assert took >= STEP_S * 0.9, took


NEVER_OFFERED = object()


@pytest.mark.parametrize(
    "source, reason",
    [
        (NEVER_OFFERED, "no_source"),
        (lambda request_id, groups: None, "unknown_request"),
        (lambda request_id, groups: {g: FakeSnapshot([0, 1, 2], None, {}) for g in groups}, "page_not_in_snapshot"),
        (lambda request_id, groups: {}, "page_not_in_snapshot"),
        (lambda request_id, groups: 1 / 0, "source_error"),
    ],
    ids=["no_source", "unknown_request", "page_missing", "group_missing", "source_raises"],
)
def test_a_load_the_source_cannot_vouch_for_waits_for_the_stream(tmp_path, monkeypatch, source, reason):
    with make_harness(tmp_path, monkeypatch, wait_pages=True) as h:
        seen, done = start_step_reading_the_page(h)
        if source is not NEVER_OFFERED:
            h.worker.set_page_ready_source(source)
        queue_load(h)
        wait_landed(h.worker, 11)
        done.wait(timeout=10)
        # Still safe: the fallback is the stream event, recorded behind the running step.
        assert seen["bytes"] == b"old"
        assert h.worker._page_wait_fallback_report() == f"; waited for the executor stream instead: {reason} 1"
        assert h.worker._page_wait_fallback_report() == ""


def test_an_offer_of_no_source_refuses_the_switch_at_start(tmp_path, monkeypatch):
    """The executor has no page-storage snapshots to offer (another KV cache manager, SWA scratch reuse): one WARNING
    line at start and the switch off -- every load waits for the stream event as before, none counted as a fallback."""
    warnings = []
    with make_harness(tmp_path, monkeypatch, wait_pages=True) as h:
        monkeypatch.setattr(worker_module.logger, "warning", lambda message, *a, **k: warnings.append(message))
        seen, done = start_step_reading_the_page(h)
        h.worker.set_page_ready_source(None)
        assert h.worker._load_wait_pages is False
        assert [w for w in warnings if f"{worker_module.LOAD_WAIT_PAGES_ENV}=1 refused" in w and "no page-storage" in w]
        queue_load(h)
        wait_landed(h.worker, 11)
        done.wait(timeout=10)
        assert seen["bytes"] == b"old"
        assert h.worker._page_wait_fallback_report() == ""


def test_the_loader_report_counts_page_waits(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module, "LOAD_STATS_INTERVAL", 0.0)
    lines = []
    with make_harness(tmp_path, monkeypatch, wait_pages=True) as h:
        monkeypatch.setattr(worker_module.logger, "info", lambda message, *a, **k: lines.append(message))
        already_done = threading.Event()
        already_done.set()
        h.worker.set_page_ready_source(
            lambda request_id, groups: {g: FakeSnapshot(range(NUM_SLOTS), already_done, h.streams) for g in groups}
        )
        queue_load(h)
        wait_landed(h.worker, 11)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(" loader 0: " in line for line in lines):
            time.sleep(0.01)
    report = [line for line in lines if " loader 0: " in line]
    assert report and "1 waited for their pages only" in report[-1], lines
