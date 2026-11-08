# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mcfix: TRTLLM_MOONCAKE_STORE_SAVE_REFRESH_AT_EMIT (saves addressed after their pass's commit).

Off (default), a pass's saves are addressed from the allocation deltas and handed over before the pass commits, so a
block the commit rebases is saved from the page the request just released (test_mooncake_store_rebase.py shows the
manager doing it). On, the blocks a pass completes are saved from the next metadata with the page indices the request
holds after the commit, and the worker holds the request from the deferring pass until those saves land.
"""

import time
from types import SimpleNamespace

import pytest
import torch
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    GcWindowWorker,
    byte_store,
    data,
    device_layout,
    fake_layout,
    make_llm_args,
    make_request,
    make_worker,
    slot_bytes,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)

BLOCKS = 6
TOKENS = list(range(BLOCKS * TOKENS_PER_BLOCK))
FULL = list(range(10, 10 + BLOCKS))  # group 0 pages as allocated
WINDOW_PAGES = list(range(20, 20 + BLOCKS))  # group 1 pages as allocated
# What the commit leaves the request holding: full blocks 0-3 and window blocks 4-5 rebased onto the tree's pages.
FULL_AFTER = [30, 31, 32, 33, 14, 15]
WINDOW_AFTER = [20, 21, 22, 23, 44, 45]
RELEASED = {(0, p) for p in (10, 11, 12, 13)} | {(1, p) for p in (24, 25)}


def _scheduler(monkeypatch, on):
    monkeypatch.setenv(scheduler_module.SAVE_REFRESH_AT_EMIT_ENV, "1" if on else "0")
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    return scheduler


def _with_current(request_data, full, window):
    request_data.current_block_ids_by_layer_group = [list(full), list(window)]
    return request_data


def test_off_saves_pages_the_commit_released(store_config, monkeypatch):
    """The bug, at the connector: the save names pages the request no longer holds once its pass commits."""
    scheduler = _scheduler(monkeypatch, on=False)
    request = make_request(1, TOKENS)
    scheduler.get_num_new_matched_tokens(request, 0)
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[_with_current(data(1, TOKENS, FULL, WINDOW_PAGES), FULL, WINDOW_PAGES)])
    )
    saved = {(p.layer_group_id, p.page_index) for t in meta.saves for p in t.pages}
    assert meta.save_holds == []
    assert saved & RELEASED, "the off path is expected to address the released pages"


def test_on_saves_the_pages_held_after_the_commit(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, on=True)
    request = make_request(1, TOKENS)  # one chunk: the whole prompt, the window saved with it
    scheduler.get_num_new_matched_tokens(request, 0)
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[_with_current(data(1, TOKENS, FULL, WINDOW_PAGES), FULL, WINDOW_PAGES)])
    )
    # Nothing addressed yet: one hold for the pass.
    assert meta.saves == [] and meta.save_holds == [1]
    # Still in flight: its pages come with its next RequestData, so no refresh read is asked for (s8host).
    assert scheduler.requests_to_refresh() == []
    # The prompt is done; the request finishes while its saves are deferred, and stays pinned.
    assert scheduler.request_finished(request, []) is True
    assert [r.request_id for r in scheduler.requests_to_refresh()] == [1]
    meta = scheduler.build_connector_meta(
        SchedulerOutput(refreshed_block_ids_by_layer_group={1: [FULL_AFTER, WINDOW_AFTER]})
    )
    assert len(meta.saves) == 1 and meta.saves[0].release_hold and meta.save_holds == []
    saved = {(p.layer_group_id, p.page_index) for p in meta.saves[0].pages}
    assert not (saved & RELEASED)
    chain = list(BlockHashChain(TOKENS_PER_BLOCK).extend(TOKENS))
    by_block = {(p.layer_group_id, p.block_hash): p.page_index for p in meta.saves[0].pages}
    for block in range(BLOCKS):
        assert by_block[(0, chain[block])] == FULL_AFTER[block]
    for block in (4, 5):  # the window at the prompt end
        assert by_block[(1, chain[block])] == WINDOW_AFTER[block]
    assert scheduler.requests_to_refresh() == []
    # Nothing is emitted twice.
    meta = scheduler.build_connector_meta(SchedulerOutput())
    assert meta.saves == []


def test_on_chunks_are_saved_one_pass_late_from_current_indices(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, on=True)
    half = 3 * TOKENS_PER_BLOCK
    first = make_request(1, TOKENS, position=0, last_chunk=False)
    first.context_chunk_size = half
    scheduler.get_num_new_matched_tokens(first, 0)
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[_with_current(data(1, TOKENS, FULL, WINDOW_PAGES), FULL, WINDOW_PAGES)])
    )
    assert meta.saves == [] and meta.save_holds == [1]
    # Second chunk: the first chunk's blocks committed meanwhile (block 1 rebased), current indices say so.
    state = scheduler._requests[1]
    state.request = make_request(1, TOKENS, position=half, last_chunk=True)
    full_now = [10, 41, 12, 13, 14, 15]
    second = data(1, [], [], [])
    second.current_block_ids_by_layer_group = [full_now, WINDOW_PAGES]
    meta = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[second]))
    assert meta.save_holds == [1]  # the last chunk's blocks, deferred again
    assert len(meta.saves) == 1 and meta.saves[0].release_hold
    chain = list(BlockHashChain(TOKENS_PER_BLOCK).extend(TOKENS))
    emitted = {p.block_hash: p.page_index for p in meta.saves[0].pages if p.layer_group_id == 0}
    assert emitted == {chain[0]: 10, chain[1]: 41, chain[2]: 12}


def test_on_a_reset_ends_its_holds(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, on=True)
    request = make_request(1, TOKENS)
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[_with_current(data(1, TOKENS, FULL, WINDOW_PAGES), FULL, WINDOW_PAGES)])
    )
    scheduler.request_reset(request)
    meta = scheduler.build_connector_meta(SchedulerOutput())
    assert [(t.request_id, t.pages, t.release_hold) for t in meta.saves] == [(1, [], True)]
    assert scheduler.requests_to_refresh() == []


def test_off_asks_for_no_refresh_and_takes_no_holds(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, on=False)
    request = make_request(1, TOKENS)
    scheduler.get_num_new_matched_tokens(request, 0)
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[_with_current(data(1, TOKENS, FULL, WINDOW_PAGES), FULL, WINDOW_PAGES)])
    )
    assert scheduler.requests_to_refresh() == []
    assert meta.save_holds == [] and not any(t.release_hold for t in meta.saves)


# ---- worker: holds keep a finished request pinned until its deferred saves land ----


def test_worker_hold_pins_a_finished_request_until_the_deferred_save_lands(store_config, byte_store, monkeypatch):
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout()) as worker:
        worker.bind_connector_meta(MooncakeStoreMetadata(save_holds=[7]))
        # The request's last chunk ran; the runtime asks before any later pass.
        assert worker.get_finished([7], []) == ([], [])
        # Its deferred saves: here a release-only item (no pages), as a reset would emit.
        worker.bind_connector_meta(MooncakeStoreMetadata(saves=[RequestTransfers(7, [], release_hold=True)]))
        deadline = time.monotonic() + 5
        finished = []
        while not finished and time.monotonic() < deadline:
            finished = worker.get_finished([], [])[0]
            time.sleep(0.01)
        assert finished == [7]
        assert not worker._outstanding_saves


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")
def test_worker_saves_deferred_pages_with_the_deferring_pass_event(store_config, byte_store, monkeypatch):
    torch.cuda.set_device(0)
    page, slots = 4096, 8
    gen = torch.Generator(device="cuda").manual_seed(81)
    pools = [
        torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen)
        for n in [page * slots, 2 * page * slots]
    ]
    layout = device_layout(pools, page_bytes=page, num_slots=slots)
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(3 * TOKENS_PER_BLOCK))))
    with make_worker(byte_store, monkeypatch, rank=0, layout=layout) as worker:
        stream = torch.cuda.current_stream()
        # Pass N defers request 9's saves: hold at bind, event at wait_for_save.
        worker.bind_connector_meta(MooncakeStoreMetadata(save_holds=[9]))
        worker.wait_for_save(stream)
        assert worker.get_finished([9], []) == ([], [])
        # Pass N+1's metadata: the deferred pages, addressed after the commit (slots 5 and 6 here).
        deferred = RequestTransfers(9, [PageTransfer(hashes[0], 0, 5), PageTransfer(hashes[1], 0, 6)], release_hold=True)
        worker.bind_connector_meta(MooncakeStoreMetadata(saves=[deferred]))
        deadline = time.monotonic() + 10
        finished = []
        while not finished and time.monotonic() < deadline:
            finished = worker.get_finished([], [])[0]
            time.sleep(0.01)
        assert finished == [9]
        for block, slot in ((0, 5), (1, 6)):
            key = worker._namespaces[0].key(hashes[block])
            assert byte_store.data[key] == bytes(slot_bytes(pools, layout, 0, slot).numpy().tobytes())
