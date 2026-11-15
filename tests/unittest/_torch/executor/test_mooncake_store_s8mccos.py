# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mccos: copy-on-save (TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE).

With copy-on-save a pass's pages are copied to a pinned ring in `wait_for_save`, before the pass commits, and the save
thread puts those host bytes. Whatever reassigns a page later is ordered after the copy, so the stored bytes are the
pass's. Each test below holds the save thread until the page has been overwritten the way a later pass would, then
checks what the pool got. Where it makes the point, the same scenario runs with copy-on-save off as the control, and
the pool gets the overwritten bytes there: the hazard is real and the copy is what closes it.

Paths covered on a real KVCacheManagerV2: commit rebase, sliding-window release, preemption (scheduler_v2
`_try_preempt_for_pages` -> `preempt_request`), and a context allocation freed (`revert_allocate_context` ->
`free_resources`). A suspended request (`_suspend_request`) keeps its pages when no tier is below GPU, which a KV
connector guarantees, so it hands none over. Ordering: a later stream ordered after the executor's
(`PyExecutor._kv_connector_wait_for_save`), and the asynchronous loader's stream.
"""

import gc
import os
import random
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from test_mooncake_store_adp import TOKENS_PER_BLOCK as ADP_TPB  # noqa: F401 - fixtures are used by name
from test_mooncake_store_adp import (
    WINDOW,
    byte_store,
    device_layout,
    make_llm_args,
    make_worker,
    slot_bytes,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import build_kv_cache_layout_v2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageTransfer,
    PrefixLoadTransfers,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.staging import HostSnapshotRing
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
    _DeviceBytes,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="copies device pages")


# ---- the ring ----


class _Registry:
    def register_buffer(self, address, size):
        return 0

    def unregister_buffer(self, address):
        return 0


def test_ring_hands_out_contiguous_ranges_and_wraps():
    ring = HostSnapshotRing(capacity=100, store=_Registry())
    a, b = ring.take(40), ring.take(40)
    assert (a, b) == (0, 40)
    assert ring.take(30) is None and ring.largest() == 20
    ring.give_back(a)
    assert ring.largest() == 40  # [0, 40) is free again; the 20 at the end stays smaller
    c = ring.take(30)
    assert c == 0
    ring.give_back(b)
    ring.give_back(c)
    assert ring.largest() == 100 and ring.take(100) == 0


def test_ring_space_returns_once_older_ranges_are_back():
    ring = HostSnapshotRing(capacity=90, store=_Registry())
    a, b, c = ring.take(30), ring.take(30), ring.take(30)
    ring.give_back(b)  # out of order: the oldest range still pins the head's way round
    assert ring.take(1) is None
    ring.give_back(a)
    assert ring.largest() == 60
    ring.give_back(c)
    assert ring.largest() == 90


def test_ring_random_ranges_never_overlap():
    rng = random.Random(0)
    ring = HostSnapshotRing(capacity=1000, store=_Registry())
    out = {}
    for _ in range(20000):
        if out and rng.random() < 0.45:
            offset = rng.choice(list(out))
            ring.give_back(offset)
            del out[offset]
            continue
        size = rng.randrange(1, 300)
        largest = ring.largest()
        offset = ring.take(size)
        if offset is None:
            assert size > largest
            continue
        assert size <= largest and 0 <= offset and offset + size <= 1000
        for other, length in out.items():
            assert offset + size <= other or other + length <= offset
        out[offset] = size
    with pytest.raises(KeyError):
        ring.give_back(12345)


# ---- the worker: bytes, drops, ordering, DIGEST2 (device pools) ----

PAGE, SLOTS = 4096, 12
POOL_SIZES = [PAGE * SLOTS, 2 * PAGE * SLOTS] * 2
PAGE_TOTAL = PAGE + 2 * PAGE  # both regions of one page of one group


def _pools(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen) for n in POOL_SIZES]


def _hold(worker, name):
    """Hold the save thread at `name` until the returned event is set."""
    gate = threading.Event()
    original = getattr(worker, name)

    def held(*args, **kwargs):
        assert gate.wait(60), "the test never released the save thread"
        return original(*args, **kwargs)

    setattr(worker, name, held)
    return gate


def _landed(worker, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with worker._save_lock:
            if not worker._outstanding_saves:
                return
        time.sleep(0.01)
    raise AssertionError("the saves never landed")


def _cos(monkeypatch, on, ring_pages=None):
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1" if on else "0")
    if ring_pages is not None:
        monkeypatch.setenv(worker_module.COPY_ON_SAVE_GIB_ENV, repr(ring_pages * PAGE_TOTAL / (1 << 30)))


def _save_pass(worker, transfers, stream):
    worker.bind_connector_meta(MooncakeStoreMetadata(saves=list(transfers)))
    worker.wait_for_save(stream)


@needs_cuda
@pytest.mark.parametrize("on", [True, False])
def test_the_pool_gets_the_pass_s_bytes_although_the_page_is_reused_after(store_config, byte_store, monkeypatch, on):
    torch.cuda.set_device(0)
    _cos(monkeypatch, on)
    pools = _pools(1)
    layout = device_layout(pools, page_bytes=PAGE, num_slots=SLOTS, window=WINDOW)
    hashes = list(BlockHashChain(ADP_TPB).extend(list(range(6 * ADP_TPB))))
    used = [1, 4, 7]
    want = {(g, s): slot_bytes(pools, layout, g, s) for s in used for g in (0, 1)}
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        gate = _hold(worker, "_put_snapshot" if on else "_put")
        transfers = RequestTransfers(10, [PageTransfer(hashes[b], g, s) for b, s in enumerate(used) for g in (0, 1)])
        keys = worker._resolve([transfers])[0]
        stream = torch.cuda.current_stream()
        _save_pass(worker, [transfers], stream)
        # A later pass writes the pages, on a stream ordered after the executor's (as the execution stream is).
        later = torch.cuda.Stream()
        later.wait_stream(stream)
        with torch.cuda.stream(later):
            for pool in pools:
                pool.fill_(0xAB)
        later.synchronize()
        gate.set()
        _landed(worker)
    for key, page in zip(keys, transfers.pages):
        stored = torch.frombuffer(bytearray(byte_store.data[key]), dtype=torch.uint8)
        if on:
            assert torch.equal(stored, want[(page.layer_group_id, page.page_index)]), key
        else:
            assert bool((stored == 0xAB).all()), "control: without the copy the pool gets the later pass's bytes"


@needs_cuda
def test_pages_that_do_not_fit_the_ring_are_dropped_and_counted(store_config, byte_store, monkeypatch):
    torch.cuda.set_device(0)
    _cos(monkeypatch, True, ring_pages=5)
    pools = _pools(2)
    layout = device_layout(pools, page_bytes=PAGE, num_slots=SLOTS, window=WINDOW)
    hashes = list(BlockHashChain(ADP_TPB).extend(list(range(12 * ADP_TPB))))
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        gate = _hold(worker, "_put_snapshot")
        stream = torch.cuda.current_stream()
        first = RequestTransfers(1, [PageTransfer(hashes[b], 0, b) for b in range(6)])
        _save_pass(worker, [first], stream)  # 6 pages, room for 5: the last is dropped
        assert worker._snapshot_stats.dropped_pages == 1 and worker._snapshot_stats.pages == 5
        second = RequestTransfers(2, [PageTransfer(hashes[6], 0, 6)])
        _save_pass(worker, [second], stream)  # the ring is full until the first pass lands
        assert worker._snapshot_stats.dropped_pages == 2
        gate.set()
        _landed(worker)
        assert worker._snapshot_ring.largest() == worker._snapshot_ring.capacity
        third = RequestTransfers(3, [PageTransfer(hashes[7], 0, 7)])
        _save_pass(worker, [third], stream)
        _landed(worker)
        keys = {page.block_hash: key for page, key in zip(first.pages, worker._resolve([first])[0])}
        stored = set(byte_store.data)
        assert {keys[hashes[b]] for b in range(5)} <= stored and keys[hashes[5]] not in stored
        assert worker._resolve([second])[0][0] not in stored and worker._resolve([third])[0][0] in stored
        # Every request retires: a dropped page is a missing cache entry, not a save left outstanding.
        assert sorted(worker.get_finished([1, 2, 3], [])[0]) == [1, 2, 3]


@needs_cuda
@pytest.mark.parametrize("on", [True, False])
def test_the_executor_orders_its_execution_stream_after_the_copy(store_config, byte_store, monkeypatch, on):
    """PyExecutor._kv_connector_wait_for_save, as the executor runs it, then a write on its execution stream."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    torch.cuda.set_device(0)
    _cos(monkeypatch, on)
    pools = _pools(3)
    layout = device_layout(pools, page_bytes=PAGE, num_slots=SLOTS, window=WINDOW)
    hashes = list(BlockHashChain(ADP_TPB).extend(list(range(4 * ADP_TPB))))
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        gate = _hold(worker, "_put_snapshot" if on else "_put")
        transfers = RequestTransfers(5, [PageTransfer(hashes[0], 0, 3), PageTransfer(hashes[1], 1, 3)])
        want = [slot_bytes(pools, layout, 0, 3), slot_bytes(pools, layout, 1, 3)]
        keys = worker._resolve([transfers])[0]
        worker.bind_connector_meta(MooncakeStoreMetadata(saves=[transfers]))
        executor = SimpleNamespace(
            _kv_connector_moves_kv=True,
            # the executor confirms the pass's save listing right after wait_for_save (ROOT_CAUSE_NEU F1, 6467e8b);
            # the stand-in manager had predated it (the test failed on the missing attribute, not on the ordering)
            kv_connector_manager=SimpleNamespace(worker=worker, confirm_forwarded_saves=lambda: None),
            execution_stream=torch.cuda.Stream(),
        )
        PyExecutor._kv_connector_wait_for_save(executor)
        with torch.cuda.stream(executor.execution_stream):
            for pool in pools:
                pool.fill_(0x5A)
        executor.execution_stream.synchronize()
        gate.set()
        _landed(worker)
    got = [torch.frombuffer(bytearray(byte_store.data[k]), dtype=torch.uint8) for k in keys]
    if on:
        assert all(torch.equal(a, b) for a, b in zip(got, want))
    else:
        assert all(bool((a == 0x5A).all()) for a in got)


@needs_cuda
@pytest.mark.parametrize("on", [True, False])
def test_an_async_load_into_a_saved_page_lands_after_the_copy(store_config, byte_store, monkeypatch, on):
    """The loader thread waits for an event on the executor's stream, recorded after the copy."""
    torch.cuda.set_device(0)
    _cos(monkeypatch, on)
    pools = _pools(4)
    layout = device_layout(pools, page_bytes=PAGE, num_slots=SLOTS, window=WINDOW)
    hashes = list(BlockHashChain(ADP_TPB).extend(list(range(8 * ADP_TPB))))
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        gate = _hold(worker, "_put_snapshot" if on else "_put")
        saved = RequestTransfers(7, [PageTransfer(hashes[0], 0, 2)])
        want = slot_bytes(pools, layout, 0, 2)
        save_key = worker._resolve([saved])[0][0]
        # Another request's stored page, which a later pass loads into the same slot.
        load_key = worker._resolve([RequestTransfers(8, [PageTransfer(hashes[5], 0, 2)])])[0][0]
        byte_store.data[load_key] = bytes([0x77]) * PAGE_TOTAL
        stream = torch.cuda.current_stream()
        _save_pass(worker, [saved], stream)
        load = PrefixLoadTransfers(1, True, RequestTransfers(8, [PageTransfer(hashes[5], 0, 2)]))
        worker._queue_async_load(load, stream)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and 1 not in worker._finished_prefix_loads:
            time.sleep(0.01)
        torch.cuda.synchronize()
        assert torch.equal(slot_bytes(pools, layout, 0, 2), torch.full((PAGE_TOTAL,), 0x77, dtype=torch.uint8))
        gate.set()
        _landed(worker)
    stored = torch.frombuffer(bytearray(byte_store.data[save_key]), dtype=torch.uint8)
    if on:
        assert torch.equal(stored, want)
    else:
        assert bool((stored == 0x77).all()), "control: without the copy the save stages the loaded bytes"


@needs_cuda
def test_digest2_lines_under_copy_on_save(store_config, byte_store, monkeypatch, tmp_path):
    """S0 and SD are the device page right before and right after the copy, SS the ring bytes: equal on every put,
    whatever the page holds by the time the save thread runs; and no alias lines."""
    torch.cuda.set_device(0)
    _cos(monkeypatch, True)
    monkeypatch.setenv(worker_module.DIGEST2_DIR_ENV, str(tmp_path / "dg2"))
    monkeypatch.setenv(worker_module.DIGEST2_SAMPLE_ENV, "1")
    pools = _pools(5)
    layout = device_layout(pools, page_bytes=PAGE, num_slots=SLOTS, window=WINDOW)
    hashes = list(BlockHashChain(ADP_TPB).extend(list(range(6 * ADP_TPB))))
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        gate = _hold(worker, "_put_snapshot")
        stream = torch.cuda.current_stream()
        a = RequestTransfers(1, [PageTransfer(hashes[b], g, b) for b in range(3) for g in (0, 1)])
        _save_pass(worker, [a], stream)
        # The next pass: another request saves different blocks on the same pages (the page was reassigned).
        later = torch.cuda.Stream()
        later.wait_stream(stream)
        with torch.cuda.stream(later):
            for pool in pools:
                pool.add_(1)
        later.synchronize()
        b = RequestTransfers(2, [PageTransfer(hashes[3 + b], g, b) for b in range(3) for g in (0, 1)])
        _save_pass(worker, [b], stream)
        gate.set()
        _landed(worker)
    lines = [line.split() for name in os.listdir(tmp_path / "dg2") for line in open(tmp_path / "dg2" / name)]
    assert not [p for p in lines if p[0] == "A"], "a page reassigned after its copy is not an alias"
    puts = {}
    for p in lines:
        if p[0] in ("S0", "SS", "SD", "SR"):
            puts.setdefault((p[1], p[5]), {})[p[0]] = p[2]
    assert len(puts) == 12
    for key, ops in puts.items():
        assert ops["S0"] == ops["SS"] == ops["SD"], (key, ops)
        assert int(ops["SR"]) >= 0
    first = {k[0]: v["SS"] for k, v in puts.items() if k[1] == "1"}
    second = {k[0]: v["SS"] for k, v in puts.items() if k[1] == "2"}
    assert len(first) == len(second) == 6 and not set(first.values()) & set(second.values())


# ---- the scheduler: same-pass hand-over with the pages the pass runs on ----


def test_scheduler_hands_saves_over_in_their_pass_with_current_pages(store_config, monkeypatch):
    from test_mooncake_store_adp import GcWindowWorker, data, make_request

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput

    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1")
    scheduler = scheduler_module.MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    assert scheduler._copy_on_save
    tokens = list(range(6 * ADP_TPB))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    pass_data = data(1, tokens, [10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25])
    # The allocation deltas say one thing, the pages the pass runs on another (a rebase at an earlier commit).
    pass_data.current_block_ids_by_layer_group = [[30, 31, 32, 33, 14, 15], [20, 21, 22, 23, 44, 45]]
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[pass_data]))
    assert meta.saves
    pages = {(p.layer_group_id, p.page_index) for t in meta.saves for p in t.pages}
    assert {(0, 30), (0, 31), (0, 32), (0, 33)} <= pages and not {(0, 10), (0, 11)} & pages


# ---- real KVCacheManagerV2: the four paths that hand a saved page to another request ----


def _real_worker(byte_store, monkeypatch, mgr, on):
    _cos(monkeypatch, on)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: 1)
    llm_args = make_llm_args()
    llm_args.kv_cache_config.tokens_per_block = mgr.tokens_per_block
    worker = MooncakeStoreConnectorWorker(llm_args)
    byte_store.workers.append(worker)
    worker.register_kv_cache_layout(build_kv_cache_layout_v2(mgr))
    return worker


def _page_bytes(worker, group, page):
    addresses, sizes = worker._addressing.buffers(group, page)
    parts = [torch.as_tensor(_DeviceBytes(int(a), int(z)), device="cuda") for a, z in zip(addresses, sizes)]
    return torch.cat(parts).cpu()


def _fill(worker, slots, value, stream):
    with torch.cuda.stream(stream):
        for group, page in slots:
            addresses, sizes = worker._addressing.buffers(group, page)
            for a, z in zip(addresses, sizes):
                torch.as_tensor(_DeviceBytes(int(a), int(z)), device="cuda").fill_(value)


def _slots(mgr, request):
    return {
        (group, page)
        for group, pages in enumerate(mgr.get_page_indices_by_layer_group(request))
        for page in pages
        if page != BAD_PAGE_INDEX
    }


def _try_schedule(mgr, request):
    """One scheduling pass that may be refused (the pool is full), unlike the asserting helper."""
    if not mgr.prepare_context(request):
        return False
    return mgr.resize_context(request, request.context_remaining_length)


def _scenario(path):
    """(manager, saving request, the step that gives up its pages, a request factory)."""
    from test_kv_connector_v2_prefix_real_manager import (
        VSWA_MAX_SEQ_LEN,
        VSWA_WINDOW,
        FakeConnectorManager,
        make_manager,
        run,
        schedule,
    )
    from test_mooncake_store_rebase import PROMPT_LEN, _request

    connector = FakeConnectorManager(num_matched=0)
    tpb = 32
    if path == "swa":
        # One sliding group: the saver's prompt is saved, and its commit moves the window past the first blocks, whose
        # pages it releases (they read back as -1). Without block reuse they go straight back to the free pages, which
        # the next allocations take; with it they would sit in the tree's reusable cache until the pool (at least 448
        # blocks) ran dry -- the same release, only later.
        mgr = make_manager(
            connector,
            max_batch_size=128,
            max_seq_len=VSWA_MAX_SEQ_LEN,
            kv_cache_config=KvCacheConfig(
                max_tokens=8 * tpb, enable_block_reuse=False, max_attention_window=[VSWA_WINDOW]
            ),
        )
        saver = _request(1, prompt_len=5 * tpb)
    elif path in ("preempt", "suspend"):
        mgr = make_manager(
            connector, max_batch_size=64, kv_cache_config=KvCacheConfig(max_tokens=8 * tpb, enable_block_reuse=True)
        )
        saver = _request(1, prompt_len=6 * tpb)
    else:
        mgr = make_manager(connector, max_batch_size=64)
        saver = _request(1, prompt_len=PROMPT_LEN)
    twin = None
    if path == "rebase":
        # Same tokens, scheduled first: its commit puts the blocks in the tree; the saver's commit rebases onto them.
        twin, saver = saver, _request(2, prompt_len=PROMPT_LEN)
        assert schedule(mgr, twin)
    assert schedule(mgr, saver)
    batch = run(mgr, *([twin] if twin is not None else []), saver)

    def give_up():
        if path in ("rebase", "swa", "preempt", "suspend"):
            for request in batch.context_requests:
                request.move_to_next_context_chunk()
            mgr.update_context_resources(batch)
        if path == "preempt":
            # scheduler_v2 `_try_preempt_for_pages`; the fake connector has no saves to wait for.
            connector.request_finished = lambda *_args, **_kwargs: False
            assert mgr.preempt_request(saver)
        elif path == "suspend":
            mgr.suspend_request(saver)  # scheduler_v2 `_suspend_request`
        elif path == "revert":
            mgr.free_resources(saver)  # what revert_allocate_context does when it drops the allocation

    def other(k):
        blocks = {"swa": 1, "preempt": 1, "suspend": 1}.get(path, 4)
        return _request(k, first_token=10_000 * k, prompt_len=blocks * tpb)

    return mgr, saver, give_up, run, other


def _take_pages(mgr, worker, saved, stream, run, other):
    """Requests with other prompts take pages, each writing its own on a later stream, until one is handed a page the
    saver's pass was saving or the pool refuses; returns the saved pages handed out."""
    taken = set()
    for k in range(3, 200):
        request = other(k)
        if not _try_schedule(mgr, request):
            break
        run(mgr, request)
        mine = _slots(mgr, request)
        later = torch.cuda.Stream()
        later.wait_stream(stream)
        _fill(worker, mine, 0xEE, later)  # its forward, ordered after the executor's stream
        later.synchronize()
        taken |= mine & set(saved)
        if taken:
            break
    return taken


@needs_cuda
@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("path", ["rebase", "swa", "preempt", "revert"])
def test_real_manager_paths_reuse_a_saved_page_and_the_pool_keeps_the_pass_s_bytes(
    store_config, byte_store, monkeypatch, path, on
):
    torch.cuda.init()
    gc.collect()
    mgr, saver, give_up, run, other = _scenario(path)
    worker = _real_worker(byte_store, monkeypatch, mgr, on)
    try:
        stream = torch.cuda.current_stream()
        saved = sorted(_slots(mgr, saver))
        _fill(worker, saved, 0x11, stream)
        torch.cuda.synchronize()
        want = {slot: _page_bytes(worker, *slot) for slot in saved}
        hashes = list(BlockHashChain(mgr.tokens_per_block).extend(list(range(len(saved) * mgr.tokens_per_block))))
        transfers = RequestTransfers(
            saver.request_id, [PageTransfer(hashes[i], group, page) for i, (group, page) in enumerate(saved)]
        )
        keys = worker._resolve([transfers])[0]
        gate = _hold(worker, "_put_snapshot" if on else "_put")
        _save_pass(worker, [transfers], stream)
        give_up()
        taken = _take_pages(mgr, worker, saved, stream, run, other)
        assert taken, f"{path}: no other request was given a page the saver was saving"
        gate.set()
        _landed(worker)
        for key, slot in zip(keys, saved):
            stored = torch.frombuffer(bytearray(byte_store.data[key]), dtype=torch.uint8)
            if on:
                assert torch.equal(stored, want[slot]), (path, slot)
        if not on:
            reused = [key for key, slot in zip(keys, saved) if slot in taken]
            assert any(
                bool((torch.frombuffer(bytearray(byte_store.data[k]), dtype=torch.uint8) == 0xEE).all())
                for k in reused
            ), f"control ({path}): without the copy the pool is expected to get the new owner's bytes"
    finally:
        worker.shutdown()
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


@needs_cuda
def test_a_suspended_request_keeps_its_pages_when_no_tier_is_below_gpu(store_config, byte_store, monkeypatch):
    """scheduler_v2 `_suspend_request` (eviction for a generation request) hands no page over in this configuration --
    a KV connector rules out tiers below GPU -- so it is not one of the paths above; the pool refuses instead."""
    torch.cuda.init()
    gc.collect()
    mgr, saver, give_up, run, other = _scenario("suspend")
    worker = _real_worker(byte_store, monkeypatch, mgr, True)
    try:
        saved = sorted(_slots(mgr, saver))
        give_up()
        taken = _take_pages(mgr, worker, saved, torch.cuda.current_stream(), run, other)
        assert taken == set()
    finally:
        worker.shutdown()
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


def test_under_copy_on_save_no_page_waits_for_a_put(store_config, monkeypatch):
    """Finishing (and preempting, through the same answer) never pins pages for saves: they were copied in their pass."""
    from test_mooncake_store_adp import GcWindowWorker, data, make_request

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput

    for on in (True, False):
        monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1" if on else "0")
        scheduler = scheduler_module.MooncakeStoreConnectorScheduler(make_llm_args())
        scheduler._worker = GcWindowWorker()
        tokens = list(range(6 * ADP_TPB))
        request = make_request(1, tokens)
        scheduler.get_num_new_matched_tokens(request, 0)
        pass_data = data(1, tokens, [10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25])
        pass_data.current_block_ids_by_layer_group = [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]]
        meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[pass_data]))
        assert meta.saves, "the pass handed saves over"
        # Off: pinned until the puts land (get_finished); on: released at once.
        assert scheduler.request_finished(request, []) is (not on)


@needs_cuda
def test_a_stuck_put_holds_only_its_ring_range_and_never_the_pass(store_config, byte_store, monkeypatch):
    """A put that does not return (a stuck master or lease) holds its ring range and nothing else: every later
    wait_for_save returns at once, saving what still fits and dropping the rest; once the put returns, all lands."""
    torch.cuda.set_device(0)
    _cos(monkeypatch, True, ring_pages=3)
    pools = _pools(6)
    layout = device_layout(pools, page_bytes=PAGE, num_slots=SLOTS, window=WINDOW)
    hashes = list(BlockHashChain(ADP_TPB).extend(list(range(12 * ADP_TPB))))
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        gate = _hold(worker, "_put_snapshot")
        stream = torch.cuda.current_stream()
        for p in range(5):
            began = time.monotonic()
            _save_pass(
                worker, [RequestTransfers(p + 1, [PageTransfer(hashes[2 * p + g], g, p) for g in (0, 1)])], stream
            )
            assert time.monotonic() - began < 5.0, "wait_for_save waited on the stuck put"
        # Pass 1 took two of the three ring pages (its put is stuck), pass 2 got the last one, passes 3-5 got none.
        assert worker._snapshot_stats.pages == 3 and worker._snapshot_stats.dropped_pages == 7
        assert worker._snapshot_ring.largest() == 0
        gate.set()
        _landed(worker)
        assert worker._snapshot_ring.largest() == worker._snapshot_ring.capacity
        assert sorted(worker.get_finished([1, 2, 3, 4, 5], [])[0]) == [1, 2, 3, 4, 5]
    assert len(byte_store.data) == 3


@needs_cuda
@pytest.mark.parametrize("on", [True, False])
def test_real_manager_preemption_releases_a_saving_request_at_once_under_copy_on_save(store_config, monkeypatch, on):
    """da4c703 engaged on a real KVCacheManagerV2: the saver's pass handed saves over (their puts have not landed).
    Preempting it -- KVCacheManagerV2.preempt_request asks the connector's request_finished -- releases its pages at once
    under copy-on-save, and they go to the next requests; without it the preemption is deferred and the pages kept."""
    from test_kv_connector_v2_prefix_real_manager import FakeConnectorManager, make_manager, run, schedule
    from test_mooncake_store_rebase import PROMPT_LEN, _NoWindowWorker, _request

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
        KvCacheConnectorSchedulerOutputRequest,
        SchedulerOutput,
    )

    torch.cuda.init()
    gc.collect()
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1" if on else "0")
    llm_args = make_llm_args()
    llm_args.kv_cache_config.tokens_per_block = 32
    scheduler = scheduler_module.MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = _NoWindowWorker()
    connector = FakeConnectorManager(num_matched=0)
    connector.request_finished = lambda request, block_ids, *_rest: scheduler.request_finished(request, block_ids)
    mgr = make_manager(
        connector, max_batch_size=64, kv_cache_config=KvCacheConfig(max_tokens=8 * 32, enable_block_reuse=True)
    )
    try:
        saver = _request(1, prompt_len=PROMPT_LEN)
        assert schedule(mgr, saver)
        scheduler.get_num_new_matched_tokens(saver, 0)
        batch = run(mgr, saver)
        request_data = KvCacheConnectorSchedulerOutputRequest().update_and_build_data(saver, mgr)
        meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[request_data]))
        assert meta.saves and any(t.pages for t in meta.saves), "the pass handed saves over"
        saved = set(_slots(mgr, saver))
        saver.move_to_next_context_chunk()
        mgr.update_context_resources(batch)
        assert mgr.preempt_request(saver) is on
        taken = set()
        for k in range(3, 200):
            other = _request(k, first_token=10_000 * k, prompt_len=32)
            if not _try_schedule(mgr, other):
                break
            run(mgr, other)
            taken |= set(_slots(mgr, other)) & saved
            if taken:
                break
        assert bool(taken) is on, "copy-on-save hands the preempted pages on; without it they wait for the puts"
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()
