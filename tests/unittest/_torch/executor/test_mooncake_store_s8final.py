# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8final: the copy-on-save save path fixes of CODE_REVIEW 1109 (V/audit1109/CODE_REVIEW.md).

H1. Re-save of long prompts (TRTLLM_MOONCAKE_STORE_RESAVE_MIN_TOKENS) is refused under copy-on-save: there every listed
    page is first copied into the ring, so a long prompt's second listing of its whole chain crowds out new pages (run
    1006687: 13.4 % of ring pages dropped, 82 % of the copied pages already stored). 0 is off end to end.
H2. A superseded window is removed by the endpoint GC only when the pass carrying its request's new end stored every
    page it listed: a request whose pages the ring cut, or a pass whose put failed, keeps the end it resumed from.

The worker tests drive `_snapshot_and_queue` / the save thread with a host-only ring stand-in, so they run without a
GPU; the CUDA test repeats the ring cut on device pools with the real ring.
"""

import time
from types import SimpleNamespace

import pytest
import torch
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
    GcWindowWorker,
    byte_store,
    data,
    device_layout,
    make_llm_args,
    make_request,
    make_worker,
    store_config,
)
from test_mooncake_store_s8mcs import _gc_worker, _wait, _window_keys

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import RequestData, SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageRemoval,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import MooncakeStoreConnectorScheduler

BLOCKS = 10
TOKENS = list(range(BLOCKS * TOKENS_PER_BLOCK))
CHAIN = list(BlockHashChain(TOKENS_PER_BLOCK).extend(TOKENS))
RESUME = 5


def _logs(monkeypatch, module, level):
    seen = []
    monkeypatch.setattr(module.logger, level, lambda msg, *a, **k: seen.append(str(msg)))
    return seen


# ---- H1: re-save under copy-on-save ----


def _resave_scheduler(monkeypatch, *, cos, resave, gc=False):
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1" if cos else "0")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1" if gc else "0")
    monkeypatch.delenv(scheduler_module.WINDOW_REWIND_TAIL_ENV, raising=False)
    if resave is None:
        monkeypatch.delenv(worker_module.RESAVE_MIN_TOKENS_ENV, raising=False)
    else:
        monkeypatch.setenv(worker_module.RESAVE_MIN_TOKENS_ENV, str(resave))
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    return scheduler


def _last_chunk_full_blocks(scheduler):
    """One prompt of BLOCKS blocks computed in two chunks, [0, RESUME) then [RESUME, BLOCKS): the full-attention
    blocks the LAST chunk's pass hands over (a re-save lists the whole chain again there)."""
    request = make_request(1, TOKENS, position=0, last_chunk=False)
    scheduler.get_num_new_matched_tokens(request, 0)
    request.context_chunk_size = RESUME * TOKENS_PER_BLOCK
    first = list(range(RESUME))
    scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(1, TOKENS, first, first)]))
    request.context_current_position = RESUME * TOKENS_PER_BLOCK
    request.context_chunk_size = (BLOCKS - RESUME) * TOKENS_PER_BLOCK
    request.is_last_context_chunk = True
    rest = list(range(RESUME, BLOCKS))
    delta = RequestData(request_id=1, new_tokens=[], new_block_ids=[], computed_position=RESUME * TOKENS_PER_BLOCK,
                        num_scheduled_tokens=(BLOCKS - RESUME) * TOKENS_PER_BLOCK,
                        new_block_ids_by_layer_group=[rest, rest])
    meta = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[delta]))
    return sorted(CHAIN.index(p.block_hash) for t in meta.saves for p in t.pages if p.layer_group_id == 0)


def _resumed_pass(scheduler, request_id):
    """A prompt resumed at block RESUME and computed in one pass (its window removals: the end it resumed from)."""
    request = make_request(request_id, TOKENS, position=RESUME * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, RESUME * TOKENS_PER_BLOCK)
    pages = list(range(BLOCKS))
    return scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(request_id, TOKENS, pages, pages)]))


def test_resave_is_refused_under_copy_on_save(store_config, monkeypatch):
    warnings = _logs(monkeypatch, scheduler_module, "warning")
    infos = _logs(monkeypatch, scheduler_module, "info")
    scheduler = _resave_scheduler(monkeypatch, cos=True, resave=2 * TOKENS_PER_BLOCK)
    assert scheduler._resave_min_tokens == 0
    assert any(f"{worker_module.RESAVE_MIN_TOKENS_ENV}={2 * TOKENS_PER_BLOCK} ignored under copy-on-save" in m
               for m in warnings)
    assert any("re-save of long prompts: off" in m and "copy-on-save on" in m for m in infos)
    assert _last_chunk_full_blocks(scheduler) == list(range(RESUME, BLOCKS))  # only the blocks this pass computed


def test_resave_still_works_without_copy_on_save(store_config, monkeypatch):
    """The control: the same knob without copy-on-save re-lists the whole chain at the last chunk (PR #21270)."""
    infos = _logs(monkeypatch, scheduler_module, "info")
    scheduler = _resave_scheduler(monkeypatch, cos=False, resave=2 * TOKENS_PER_BLOCK)
    assert scheduler._resave_min_tokens == 2 * TOKENS_PER_BLOCK
    assert any(f"re-save of long prompts: on at >= {2 * TOKENS_PER_BLOCK}" in m for m in infos)
    assert _last_chunk_full_blocks(scheduler) == list(range(BLOCKS))


@pytest.mark.parametrize("resave", ["0", None])
def test_resave_zero_or_unset_is_off_end_to_end(store_config, monkeypatch, resave):
    """--resave-min-tokens 0 (the s8final overlay) renders TRTLLM_MOONCAKE_STORE_RESAVE_MIN_TOKENS=0: no warning, the
    off line, and the same saves as the knob unset, with and without copy-on-save."""
    for cos in (True, False):
        warnings = _logs(monkeypatch, scheduler_module, "warning")
        infos = _logs(monkeypatch, scheduler_module, "info")
        scheduler = _resave_scheduler(monkeypatch, cos=cos, resave=resave)
        assert scheduler._resave_min_tokens == 0
        assert not any("ignored under copy-on-save" in m for m in warnings)
        assert any("re-save of long prompts: off" in m for m in infos)
        assert _last_chunk_full_blocks(scheduler) == list(range(RESUME, BLOCKS))


# ---- H2: removals carry their request; the worker removes only after the new end is stored ----


def test_superseded_window_removals_carry_their_request(store_config, monkeypatch):
    scheduler = _resave_scheduler(monkeypatch, cos=True, resave="0", gc=True)
    meta = _resumed_pass(scheduler, 7)
    # Old window [3, 5) (window 2 blocks at the resume point 5), new window [8, 10).
    assert [CHAIN.index(r.block_hash) for r in meta.window_removals] == [3, 4]
    assert {r.request_id for r in meta.window_removals} == {7}


class _HostRing:
    """Stand-in for HostSnapshotRing (no pinned memory): hands out offsets in a capacity of `capacity` bytes."""

    def __init__(self, capacity):
        self.capacity = capacity
        self._used = {}

    def largest(self):
        return self.capacity - sum(self._used.values())

    def take(self, size):
        if size > self.largest():
            return None
        offset = sum(self._used.values())
        self._used[offset] = size
        return offset

    def give_back(self, offset):
        del self._used[offset]

    def address(self, offset):
        return 0x10000 + offset

    def take_peak(self):
        return 0


def _cos_gc_worker(byte_store, monkeypatch, ring_pages, put=None):
    """A lease-aware GC worker (fake layout) switched to copy-on-save with a host ring of `ring_pages` pages; the
    device copy is skipped and `_put_snapshot` is replaced by `put(snapshot) -> (written, present, bytes)` (default:
    every page written)."""
    cm = _gc_worker(byte_store, monkeypatch, lease_aware=True, delay="0.1")
    worker = cm.__enter__()
    page_bytes = sum(worker._resolve([RequestTransfers(0, [PageTransfer(CHAIN[0], 1, 0)])])[2][0])
    worker._copy_on_save = True
    worker._snapshot_ring = _HostRing(ring_pages * page_bytes)
    monkeypatch.setattr(worker_module, "_memcpy_batch", lambda *a, **k: True)
    puts = []

    def fake_put(snapshot):
        puts.append(list(snapshot.keys))
        return put(snapshot) if put is not None else (len(snapshot.keys), 0, 0)

    monkeypatch.setattr(worker, "_put_snapshot", fake_put)
    return cm, worker, puts


def _pass(worker, saves, removals):
    """What wait_for_save does under copy-on-save + lease-aware GC for a pass that saves (minus the CUDA stream)."""
    worker._snapshot_and_queue(saves, torch.cuda.current_stream() if torch.cuda.is_available() else
                               SimpleNamespace(wait_event=lambda e: None, cuda_stream=0), list(removals))


def test_a_request_cut_by_the_ring_keeps_its_old_window(store_config, byte_store, monkeypatch):
    warnings = _logs(monkeypatch, worker_module, "warning")
    cm, worker, puts = _cos_gc_worker(byte_store, monkeypatch, ring_pages=3)
    try:
        hashes, keys = _window_keys(worker, 2)
        for key in keys:
            byte_store.data[key] = b"w" * 64
        # Request 1 fits (2 pages), request 2's new end (2 pages) is cut after its first page.
        first = RequestTransfers(1, [PageTransfer(CHAIN[8], 1, 8), PageTransfer(CHAIN[9], 1, 9)])
        second = RequestTransfers(2, [PageTransfer(CHAIN[6], 1, 6), PageTransfer(CHAIN[7], 1, 7)])
        removals = [PageRemoval(hashes[0], 1, 1), PageRemoval(hashes[1], 1, 2)]
        _pass(worker, [first, second], removals)
        assert worker._snapshot_stats.dropped_pages == 1
        assert _wait(lambda: keys[0] in byte_store.removed)  # request 1's old window goes
        time.sleep(0.4)  # well past the GC delay
        assert keys[1] not in byte_store.removed and keys[1] in byte_store.data  # request 2 keeps its old end
        assert worker._gc_stats["withheld"] == 1 and worker._gc_stats["queued"] == 1
        assert sum("endpoint GC: kept 1 superseded window page(s)" in m and "did not fit the ring" in m
                   for m in warnings) == 1
        assert len(puts) == 1 and len(puts[0]) == 3
    finally:
        cm.__exit__(None, None, None)


def test_a_pass_dropped_whole_keeps_every_old_window(store_config, byte_store, monkeypatch):
    cm, worker, puts = _cos_gc_worker(byte_store, monkeypatch, ring_pages=0)
    try:
        hashes, keys = _window_keys(worker, 1)
        byte_store.data[keys[0]] = b"w" * 64
        _pass(worker, [RequestTransfers(3, [PageTransfer(CHAIN[8], 1, 8)])], [PageRemoval(hashes[0], 1, 3)])
        time.sleep(0.4)
        assert not byte_store.removed and worker._gc_stats["withheld"] == 1 and worker._gc_stats["queued"] == 0
        assert puts == []  # nothing fit: no snapshot, nothing put
        assert sorted(worker.get_finished([3], [])[0]) == [3]  # the request still retires
    finally:
        cm.__exit__(None, None, None)


@pytest.mark.parametrize("stored", [True, False])
def test_removals_wait_for_a_complete_put(store_config, byte_store, monkeypatch, stored):
    """A pass that fit the ring but whose put did not store every page keeps its old windows; a complete put (written
    or already present) releases them."""
    cm, worker, puts = _cos_gc_worker(
        byte_store, monkeypatch, ring_pages=8,
        put=lambda snapshot: (len(snapshot.keys) - 1, 1, 0) if stored else (len(snapshot.keys) - 1, 0, 0))
    try:
        hashes, keys = _window_keys(worker, 1)
        byte_store.data[keys[0]] = b"w" * 64
        pages = [PageTransfer(CHAIN[8], 1, 8), PageTransfer(CHAIN[9], 1, 9)]
        _pass(worker, [RequestTransfers(4, pages)], [PageRemoval(hashes[0], 1, 4)])
        if stored:
            assert _wait(lambda: keys[0] in byte_store.removed)
            assert worker._gc_stats["withheld"] == 0
        else:
            time.sleep(0.4)
            assert not byte_store.removed and worker._gc_stats["withheld"] == 1
    finally:
        cm.__exit__(None, None, None)


def test_the_gc_report_and_the_ready_line_name_the_rule(store_config, byte_store, monkeypatch):
    warnings = _logs(monkeypatch, worker_module, "warning")
    cm = _gc_worker(byte_store, monkeypatch, lease_aware=True, delay="0.1")
    worker = cm.__enter__()
    try:
        assert any("endpoint GC on (lease-aware; a superseded window is removed only after" in m for m in warnings)
        assert worker._gc_stats["withheld"] == 0
    finally:
        cm.__exit__(None, None, None)


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="copies device pages")


@needs_cuda
def test_real_ring_cut_keeps_the_cut_requests_old_window(store_config, byte_store, monkeypatch):
    """The same cut on device pools through the real ring and put: request 1 lands whole and its old window goes;
    request 2 is cut and its old window stays."""
    torch.cuda.set_device(0)
    page, slots = 4096, 12
    gen = torch.Generator(device="cuda").manual_seed(7)
    pools = [torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen)
             for n in [page * slots, 2 * page * slots] * 2]
    layout = device_layout(pools, page_bytes=page, num_slots=slots, window=WINDOW)
    page_total = page + 2 * page
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1")
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_GIB_ENV, repr(3 * page_total / (1 << 30)))
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_DELAY_ENV, "0.1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_LEASE_AWARE_ENV, "1")
    with make_worker(byte_store, monkeypatch, rank=0, world=1, layout=layout) as worker:
        old = [worker._namespaces[1].key(bytes([0x50 + i]) * 16) for i in range(2)]
        for key in old:
            byte_store.data[key] = b"o" * 64
        first = RequestTransfers(1, [PageTransfer(CHAIN[8], 1, 8), PageTransfer(CHAIN[9], 1, 9)])
        second = RequestTransfers(2, [PageTransfer(CHAIN[6], 1, 6), PageTransfer(CHAIN[7], 1, 7)])
        worker.bind_connector_meta(MooncakeStoreMetadata(
            saves=[first, second],
            window_removals=[PageRemoval(bytes([0x50]) * 16, 1, 1), PageRemoval(bytes([0x51]) * 16, 1, 2)]))
        worker.wait_for_save(torch.cuda.current_stream())
        assert worker._snapshot_stats.dropped_pages == 1
        assert _wait(lambda: old[0] in byte_store.removed)
        time.sleep(0.4)
        assert old[1] in byte_store.data and worker._gc_stats["withheld"] == 1
