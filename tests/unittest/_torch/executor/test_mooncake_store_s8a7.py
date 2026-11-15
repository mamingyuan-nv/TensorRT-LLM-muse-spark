# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A7: each prompt end stores its sliding window's rewind tail (TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL; default off,
copy-on-save only; V/s8mcs/A7_REWIND_TAIL_DESIGN.md). The tail's blocks are handed over in the pass that computes them
(the device window releases them chunk by chunk), the endpoint unit (sinks + window + tail) is one function, the
endpoint GC removes an old end's whole unit minus the new one, and an endpoint descriptor reaches the pool evictor only
once all of its request's saves are done, clean."""

import threading
from types import SimpleNamespace

import pytest
from test_mooncake_store_real_pool import mooncake_pool  # noqa: F401 - fixture used by name
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    GcWindowWorker,
    data,
    make_llm_args,
    make_request,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import RequestData, SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    EndpointRef,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import MooncakeStoreConnectorScheduler

#: GcWindowWorker: window 2 blocks, no sinks. Tail T = 2 blocks (8 tokens). A 10-block prompt ends at E = 10: window
#: [8, 10), tail [6, 8) (the windows of resume points 8..10), unit [6, 10).
REWIND_TOKENS = 2 * TOKENS_PER_BLOCK
BLOCKS = 10
TOKENS = list(range(BLOCKS * TOKENS_PER_BLOCK))
CHAIN = list(BlockHashChain(TOKENS_PER_BLOCK).extend(TOKENS))


def _scheduler(monkeypatch, *, tail=True, cos=True, evictor=False, gc=False):
    monkeypatch.setenv(scheduler_module.WINDOW_REWIND_TAIL_ENV, "1" if tail else "0")
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1" if cos else "0")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1" if gc else "0")
    if evictor:
        monkeypatch.setenv(scheduler_module.EVICTOR_ENV, "tcp://127.0.0.1:1")
    else:
        monkeypatch.delenv(scheduler_module.EVICTOR_ENV, raising=False)
    llm_args = make_llm_args()
    llm_args.kv_cache_config.block_reuse_config = SimpleNamespace(swa_endpoint_rewind_tokens=REWIND_TOKENS)
    scheduler = MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = GcWindowWorker()
    return scheduler


def _chunked_saves(scheduler, chunk_blocks=2):
    """The prompt computed in chunks of `chunk_blocks`; per pass, the window group's saved block ordinals."""
    request = make_request(1, TOKENS, position=0, last_chunk=False)
    scheduler.get_num_new_matched_tokens(request, 0)
    per_pass, metas = [], []
    for start in range(0, BLOCKS, chunk_blocks):
        stop = min(BLOCKS, start + chunk_blocks)
        request.context_current_position = start * TOKENS_PER_BLOCK
        request.context_chunk_size = (stop - start) * TOKENS_PER_BLOCK
        request.is_last_context_chunk = stop == BLOCKS
        pages = list(range(start, stop))
        if start == 0:
            out = SchedulerOutput(new_requests=[data(1, TOKENS, pages, pages)])
        else:
            delta = RequestData(
                request_id=1,
                new_tokens=[],
                new_block_ids=[],
                computed_position=start * TOKENS_PER_BLOCK,
                num_scheduled_tokens=(stop - start) * TOKENS_PER_BLOCK,
                new_block_ids_by_layer_group=[pages, pages],
            )
            out = SchedulerOutput(cached_requests=[delta])
        meta = scheduler.build_connector_meta(out)
        metas.append(meta)
        saved = [CHAIN.index(p.block_hash) for t in meta.saves for p in t.pages if p.layer_group_id == 1]
        per_pass.append(saved)
    return per_pass, metas


def test_the_tail_goes_out_in_the_pass_that_computes_it(store_config, monkeypatch):
    infos = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: infos.append(msg))
    per_pass, _ = _chunked_saves(_scheduler(monkeypatch))
    # Chunks [0,2) [2,4) [4,6) [6,8) [8,10): the tail [6, 8) in the pass computing it, the window [8, 10) in the last.
    assert per_pass == [[], [], [], [6, 7], [8, 9]]
    assert sum("window rewind tail saved" in m for m in infos) == 1
    assert any("window rewind tail on" in m for m in infos)


def test_off_by_default_only_the_window_is_stored(store_config, monkeypatch):
    per_pass, _ = _chunked_saves(_scheduler(monkeypatch, tail=False))
    assert per_pass == [[], [], [], [], [8, 9]]


def test_a_single_last_pass_stores_window_and_tail_once(store_config, monkeypatch):
    per_pass, _ = _chunked_saves(_scheduler(monkeypatch), chunk_blocks=BLOCKS)
    assert sorted(per_pass[0]) == [6, 7, 8, 9] and len(per_pass[0]) == 4


def test_without_copy_on_save_the_knob_is_refused(store_config, monkeypatch):
    warnings = []
    monkeypatch.setattr(scheduler_module.logger, "warning", lambda msg, *a, **k: warnings.append(msg))
    scheduler = _scheduler(monkeypatch, cos=False)
    assert scheduler._tail_blocks == 0
    assert any(f"{scheduler_module.WINDOW_REWIND_TAIL_ENV}=1 ignored" in m for m in warnings)
    per_pass, _ = _chunked_saves(scheduler)
    assert per_pass == [[], [], [], [], [8, 9]]


def test_the_endpoint_unit_is_sinks_window_and_tail(store_config, monkeypatch):
    assert _scheduler(monkeypatch).endpoint_unit_blocks(BLOCKS) == {1: [6, 7, 8, 9]}
    assert _scheduler(monkeypatch, tail=False).endpoint_unit_blocks(BLOCKS) == {1: [8, 9]}


@pytest.mark.parametrize("tail", [False, True])
def test_gc_removes_the_old_unit_minus_the_new(store_config, monkeypatch, tail):
    """Resumed at block 5, ending at 10. Old unit: [3, 5) (window) or [1, 5) (window + tail); the new unit starts at 8
    or 6, so all of the old unit goes."""
    scheduler = _scheduler(monkeypatch, tail=tail, gc=True)
    request = make_request(1, TOKENS, position=5 * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK)
    pages = list(range(BLOCKS))
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(1, TOKENS, pages, pages)]))
    removed = [CHAIN.index(r.block_hash) for r in meta.window_removals]
    assert removed == ([1, 2, 3, 4] if tail else [3, 4])


def test_gc_never_removes_the_new_units_tail(store_config, monkeypatch):
    """Resumed at 9, ending at 10: the old unit [5, 9) overlaps the new unit [6, 10); only block 5 goes."""
    scheduler = _scheduler(monkeypatch, gc=True)
    request = make_request(1, TOKENS, position=9 * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, 9 * TOKENS_PER_BLOCK)
    pages = list(range(BLOCKS))
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(1, TOKENS, pages, pages)]))
    assert [CHAIN.index(r.block_hash) for r in meta.window_removals] == [5]


def test_the_endpoint_descriptor_rides_the_window_save_only_with_an_evictor(store_config, monkeypatch):
    _, metas = _chunked_saves(_scheduler(monkeypatch, evictor=True))
    endpoints = [t.endpoint for m in metas for t in m.saves if t.endpoint is not None]
    assert len(endpoints) == 1
    (endpoint,) = endpoints
    assert isinstance(endpoint, EndpointRef)
    assert endpoint.end_block == BLOCKS and endpoint.unit_blocks == {1: [6, 7, 8, 9]}
    assert list(endpoint.chain.hashes[:BLOCKS]) == CHAIN
    _, metas = _chunked_saves(_scheduler(monkeypatch, evictor=False))
    assert all(t.endpoint is None for m in metas for t in m.saves)


# ---- worker: the request-level publish point ----


def _bookkeeping_worker():
    worker = object.__new__(worker_module.MooncakeStoreConnectorWorker)
    worker._save_lock = threading.Lock()
    worker._outstanding_saves = {}
    worker._endpoints_waiting = {}
    worker._endpoint_unclean = set()
    worker._closed_requests = set()
    published = []
    worker.endpoint_publisher = lambda endpoint, clean: published.append((endpoint, clean))
    return worker, published


def _item(request_id, pages, endpoint=None):
    return RequestTransfers(request_id, [PageTransfer(b"h%d" % i, 1, i) for i in range(pages)], endpoint=endpoint)


@pytest.mark.parametrize("clean", [True, False])
def test_an_endpoint_is_published_once_its_requests_last_save_is_done(monkeypatch, clean):
    """Two save items of request 1 (an earlier chunk, then the window with the descriptor) on two threads: the
    descriptor is published only when both are done, and flagged unclean if either did not store every page."""
    worker, published = _bookkeeping_worker()
    worker._outstanding_saves[1] = 2
    endpoint = EndpointRef(10, 0, None, {1: [6, 7, 8, 9]})
    # The window item lands first, the earlier chunk's item later (another save thread).
    worker._retire_save_item([_item(1, 4, endpoint)], landed=True, written=4, present=0)
    assert published == []
    worker._retire_save_item([_item(1, 3)], landed=True, written=2 if not clean else 1, present=0 if not clean else 2)
    assert published == [(endpoint, clean)]
    assert worker._endpoints_waiting == {} and worker._endpoint_unclean == set()


def test_a_failed_item_marks_its_request_unclean(monkeypatch):
    worker, published = _bookkeeping_worker()
    worker._outstanding_saves[1] = 2
    endpoint = EndpointRef(10, 0, None, {})
    worker._retire_save_item([_item(1, 3)], landed=False, written=0, present=0)
    worker._retire_save_item([_item(1, 2, endpoint)], landed=True, written=2, present=0)
    assert published == [(endpoint, False)]


def test_no_publisher_no_publish_and_no_leak(monkeypatch):
    worker, _ = _bookkeeping_worker()
    worker.endpoint_publisher = None
    worker._outstanding_saves[1] = 1
    worker._retire_save_item([_item(1, 2, EndpointRef(10, 0, None, {}))], landed=True, written=2, present=0)
    assert worker._endpoints_waiting == {} and worker._endpoint_unclean == set()


# ---- real pool: a shrink turn resumes from the stored tail, byte-identical ----


def _window_layout(buffer, window_tokens):
    """The real-pool test's two layer groups, the second a sliding window of `window_tokens`."""
    from test_mooncake_store_real_pool import NUM_SLOTS, REGION_BYTES, REGION_ROLES
    from test_mooncake_store_real_pool import TOKENS_PER_BLOCK as REAL_TPB
    from test_mooncake_store_real_pool import _region_offset

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
        KvCacheBufferRef,
        KvCacheLayerGroupLayout,
        KvCacheLayout,
        KvCacheRegion,
    )

    groups = []
    for group_id in range(2):
        regions = tuple(
            KvCacheRegion(
                base=buffer.data_ptr() + _region_offset(group_id, region_id),
                size=REGION_BYTES,
                stride=REGION_BYTES,
                num_slots=NUM_SLOTS,
                buffers=(KvCacheBufferRef(layer_id=group_id, role=role),),
            )
            for region_id, role in enumerate(REGION_ROLES)
        )
        groups.append(
            KvCacheLayerGroupLayout(
                layer_group_id=group_id,
                layer_ids=(group_id,),
                window_size=window_tokens if group_id == 1 else None,
                regions=regions,
            )
        )
    return KvCacheLayout(tokens_per_block=REAL_TPB, groups=tuple(groups))


@pytest.mark.parametrize("tail", [False, True])
def test_real_pool_a_shrink_turn_resumes_from_the_stored_tail(mooncake_pool, tail):
    """Live master. Turn 1 (10 blocks) stores its full-attention blocks and its window [8, 10), plus (A7) the tail [6, 8)
    -- the unit `endpoint_unit_blocks` gives for a 2-block window and a 2-block tail. Turn 2 shares only the first 8
    blocks (it stepped back 2 blocks): its full-attention hit ends at 8, and the window it needs there is [6, 8).
    With the tail the lookup resumes at 8 and a tail page loads back byte-identical; without it, no window."""
    import time

    import torch
    from test_mooncake_store_real_pool import NUM_SLOTS, SAVE_TIMEOUT_SECONDS, WORKER_SEGMENT_SIZE
    from test_mooncake_store_real_pool import TOKENS_PER_BLOCK as REAL_TPB
    from test_mooncake_store_real_pool import _device_buffer, _llm_args, _page_slice

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.master import provision_pool
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import MooncakeStoreMetadata
    from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig

    turn1 = list(range(10 * REAL_TPB))
    turn2 = turn1[: 8 * REAL_TPB] + [900_000 + i for i in range(4 * REAL_TPB)]
    chain1 = list(BlockHashChain(REAL_TPB).extend(turn1))
    chain2 = list(BlockHashChain(REAL_TPB).extend(turn2))
    assert chain1[:8] == chain2[:8] and chain1[8] != chain2[8]
    window_blocks = [6, 7, 8, 9] if tail else [8, 9]
    store_config = MooncakeStoreConfig(
        pool=mooncake_pool.pool,
        model_key=f"a7-real-pool-{int(tail)}",
        segment_size=WORKER_SEGMENT_SIZE,
        run_dir=mooncake_pool.run_dir,
    )
    buffer = _device_buffer(filled=True)
    with provision_pool(store_config, run_dir=mooncake_pool.run_dir):
        worker = worker_module.MooncakeStoreConnectorWorker(_llm_args(store_config))
        try:
            worker.register_kv_cache_layout(_window_layout(buffer, 2 * REAL_TPB))
            pages = [PageTransfer(chain1[b], 0, b % NUM_SLOTS) for b in range(10)]
            pages += [PageTransfer(chain1[b], 1, b % NUM_SLOTS) for b in window_blocks]
            worker.bind_connector_meta(MooncakeStoreMetadata(saves=[RequestTransfers(1, pages)]))
            worker.wait_for_save(torch.cuda.current_stream())
            deadline = time.monotonic() + SAVE_TIMEOUT_SECONDS
            while 1 not in worker.get_finished([1], [])[0]:
                assert time.monotonic() < deadline, "the save did not land"
                time.sleep(0.05)
            expected = [_page_slice(buffer, 1, region, 6 % NUM_SLOTS).clone() for region in range(2)]

            last = (len(turn2) - 1) // REAL_TPB
            hit = worker.find_prefix_hit(chain2[0:last], 0, rewind_tokens=2 * REAL_TPB)
            if not tail:
                assert hit.blocks == 0, "without the tail no window is stored for the shrink turn's end"
                return
            assert hit.blocks == 8 and dict(hit.window_present_from) == {1: 6}

            # The tail page (block 6) comes back byte-identical, into another slot of the zeroed buffer.
            target = 7
            buffer.zero_()
            torch.cuda.current_stream().synchronize()
            worker.bind_connector_meta(
                MooncakeStoreMetadata(loads=[RequestTransfers(2, [PageTransfer(chain1[6], 1, target)])])
            )
            worker.start_load_kv(torch.cuda.current_stream())
            torch.cuda.current_stream().synchronize()
            for region in range(2):
                assert torch.equal(_page_slice(buffer, 1, region, target), expected[region])
        finally:
            worker.shutdown()
            worker_module._LOCAL_WORKER = None
            worker_module._LOCAL_WORKER_READY.clear()


def test_the_tail_length_is_a_knob_capped_by_the_lookup_rewind(store_config, monkeypatch):
    monkeypatch.setenv(scheduler_module.WINDOW_REWIND_TAIL_TOKENS_ENV, str(TOKENS_PER_BLOCK))
    assert _scheduler(monkeypatch).endpoint_unit_blocks(BLOCKS) == {1: [7, 8, 9]}
    monkeypatch.setenv(scheduler_module.WINDOW_REWIND_TAIL_TOKENS_ENV, str(100 * TOKENS_PER_BLOCK))
    assert _scheduler(monkeypatch).endpoint_unit_blocks(BLOCKS) == {1: [6, 7, 8, 9]}, "capped at the rewind (2 blocks)"
