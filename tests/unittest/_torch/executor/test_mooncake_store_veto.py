# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A vetoed forward must not lose a pass's saves (V/oci1109/ROOT_CAUSE_NEU.md F1; diag 1699942: 30.9 % of prompt ends
never saved).

The executor binds a pass's connector metadata (KvCacheConnectorManager.handle_metadata -> the mooncake-store scheduler's
build_connector_meta -> the worker), then removes requests parked on an async load; a rank left empty vetoes every
rank's forward, so no wait_for_save runs and the next pass's metadata replaces the bound one. These tests drive that
path through the real KvCacheConnectorManager and MooncakeStoreConnectorScheduler (stub worker, no GPU): without the
revert the re-run chunk lists nothing, with it the same saves (FA pages, the prompt-end window, the GC removals) are
listed once, in the pass that runs.
"""

import pytest
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    _AdpWorker,
    data,
    make_request,
    store_config,
)
from test_mooncake_store_ledger import BLOCKS, CHAIN, TOKENS, _scheduler

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc_module
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager, SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import PrefixHit

ALL = list(range(BLOCKS))


@pytest.fixture
def manager(store_config, monkeypatch):
    monkeypatch.setattr(kvc_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kvc_module, "mpi_world_size", lambda: 8)
    monkeypatch.setattr(kvc_module, "mpi_allgather", lambda value: [value] * 8)
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    scheduler = _scheduler(monkeypatch, PrefixHit(0, outcome="fa_miss", fa_end=0))
    worker = _AdpWorker()
    m = KvCacheConnectorManager(worker, scheduler, enable_attention_dp=True)
    yield m
    m.shutdown()


def _bound(manager):
    meta = manager.worker.get_connector_meta()
    return [] if meta is None else meta.saves


def _fa(saves):
    return [CHAIN.index(p.block_hash) for t in saves for p in t.pages if p.layer_group_id == 0]


def _pass(manager, request_data):
    manager.set_scheduler_output(SchedulerOutput(**request_data))
    manager.handle_metadata()
    return _bound(manager)


def _two_chunks(manager):
    """Request 1 resumes at block 5 (an earlier end, so its pass queues GC removals) in two chunks of 3 + 2 blocks."""
    request = make_request(1, TOKENS, position=5 * TOKENS_PER_BLOCK, last_chunk=False)
    request.context_chunk_size = 3 * TOKENS_PER_BLOCK
    manager.scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK)
    return request


def _last_chunk(request):
    request.context_current_position = 8 * TOKENS_PER_BLOCK
    request.context_chunk_size = 2 * TOKENS_PER_BLOCK
    request.is_last_context_chunk = True


def test_without_the_revert_a_vetoed_end_pass_is_lost(manager):
    """The bug (diag 1699942): the end pass is built and bound, its forward vetoed, and the re-run lists nothing."""
    request = _two_chunks(manager)
    assert _fa(_pass(manager, {"new_requests": [data(1, TOKENS, ALL, ALL)]})) == [0, 1, 2, 3, 4, 5, 6, 7]
    manager.confirm_forwarded_saves()  # the first chunk ran
    _last_chunk(request)
    end = _pass(manager, {"cached_requests": [data(1, [], [], [])]})
    assert end[0].end_block == BLOCKS and manager.worker.get_connector_meta().window_removals
    # vetoed: no wait_for_save; the same chunk is scheduled again
    rerun = _pass(manager, {"cached_requests": [data(1, [], [], [])]})
    assert rerun == [] and not manager.worker.get_connector_meta().window_removals


def test_the_revert_lists_the_vetoed_saves_again_once(manager):
    request = _two_chunks(manager)
    _pass(manager, {"new_requests": [data(1, TOKENS, ALL, ALL)]})
    manager.confirm_forwarded_saves()
    _last_chunk(request)
    end = _pass(manager, {"cached_requests": [data(1, [], [], [])]})
    expected = [(p.block_hash, p.layer_group_id, p.page_index) for t in end for p in t.pages]
    removals = list(manager.worker.get_connector_meta().window_removals)
    assert end[0].end_block == BLOCKS and removals
    manager.revert_unforwarded_saves()  # the executor's second can_queue check vetoed the forward
    assert manager.worker.get_connector_meta() is None
    rerun = _pass(manager, {"cached_requests": [data(1, [], [], [])]})
    assert [(p.block_hash, p.layer_group_id, p.page_index) for t in rerun for p in t.pages] == expected
    assert rerun[0].end_block == BLOCKS and rerun[0].end_hash == CHAIN[BLOCKS - 1]
    assert manager.worker.get_connector_meta().window_removals == removals
    manager.confirm_forwarded_saves()  # this time it ran
    manager.revert_unforwarded_saves()  # a later veto with nothing unforwarded built: no effect
    after = _pass(manager, {"cached_requests": [data(1, [], [], [])]})
    assert after == [] and not manager.worker.get_connector_meta().window_removals


def test_a_revert_keeps_removals_queued_before_the_vetoed_pass(manager):
    """GC removals pending from an earlier pass (not drained by it) are not lost by a vetoed pass that drained them."""
    s = manager.scheduler
    marker = object()
    s._pending_removals.append(marker)
    request = _two_chunks(manager)
    _pass(manager, {"new_requests": [data(1, TOKENS, ALL, ALL)]})
    assert marker in manager.worker.get_connector_meta().window_removals
    manager.revert_unforwarded_saves()
    assert s._pending_removals == [marker]
    assert _fa(_pass(manager, {"cached_requests": [data(1, [], [], [])]})) == [0, 1, 2, 3, 4, 5, 6, 7]
    del request


def test_engagement_line_and_finished_requests(manager, monkeypatch):
    infos = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    request = _two_chunks(manager)
    _pass(manager, {"new_requests": [data(1, TOKENS, ALL, ALL)]})
    manager.scheduler._requests.pop(1)  # finished (or reset) before the revert: its state is not touched
    manager.revert_unforwarded_saves()
    manager.revert_unforwarded_saves()
    assert sum("reverted the save listing of a vetoed pass" in m and "first use" in m for m in infos) == 1
    del request
