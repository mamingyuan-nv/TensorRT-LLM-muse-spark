# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-bound metadata after a released reservation (the leader's 8138385; V/oci1109/REF_PCAST_GB300.md 2.2, ROUND10 8).

KvCacheConnectorManager.release_unstarted_prefix_loads trims the bound scheduler output (an abandoned, undispatched
reservation and its request) and used to build the Mooncake store's metadata again for it. That build is stateful: every
co-listed request had its new tokens appended to its chain a second time (wrong hashes for its later saves), and its
saves of this pass vanished from the re-bound metadata (the save progress had already advanced). The fix narrows the
metadata it already built.

The real KvCacheConnectorManager (attention DP: every rank its own leader) and the real MooncakeStoreConnectorScheduler
(window stub worker, no GPU, no store); only the store-side reservation calls are stand-ins.
"""

from types import SimpleNamespace

import pytest
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    GcWindowWorker,
    data,
    make_llm_args,
    make_request,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as connector
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import PrefixLoadTransfers, RequestTransfers
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import MooncakeStoreConnectorScheduler
from tensorrt_llm.bindings import LlmRequestState

BLOCKS = 5
TOKENS = {1: list(range(BLOCKS * TOKENS_PER_BLOCK)), 2: list(range(1000, 1000 + BLOCKS * TOKENS_PER_BLOCK))}


class BindingWorker(connector.KvCacheConnectorWorker):
    """Binds metadata; nothing else (the manager's worker role). Attention DP like the served ctx role."""

    supports_attention_dp = True

    def __init__(self):
        super().__init__(llm_args=None)

    def register_kv_caches(self, kv_cache_tensor):
        pass

    def start_load_kv(self, stream):
        pass

    def wait_for_layer_load(self, layer_idx, stream):
        pass

    def save_kv_layer(self, layer_idx, stream):
        pass

    def wait_for_save(self, stream):
        pass

    def get_finished(self, finished_gen_req_ids, started_loading_req_ids):
        return [], []

    def get_finished_prefix_loads(self):
        return []


def _setup(monkeypatch):
    monkeypatch.setattr(connector, "mpi_rank", lambda: 0)
    monkeypatch.setattr(connector, "mpi_broadcast", lambda result, root: result)
    monkeypatch.setattr(connector, "mpi_allgather", lambda result: [result])
    monkeypatch.setattr(connector, "mpi_world_size", lambda: 1)
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.delenv(scheduler_module.WINDOW_REWIND_TAIL_ENV, raising=False)
    monkeypatch.delenv(worker_module.COPY_ON_SAVE_ENV, raising=False)
    monkeypatch.delenv(scheduler_module.EVICTOR_ENV, raising=False)
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    releases = []
    # store-side reservation stand-ins (the release and the prefix-load listing are not what this test is about)
    monkeypatch.setattr(scheduler, "reserve_prefix", lambda req, n, rid: (64, True))
    monkeypatch.setattr(scheduler, "release_prefix_reservation", lambda req, rid, s, e: releases.append((rid, s, e)))
    monkeypatch.setattr(scheduler, "_prefix_load_transfers",
                        lambda load: PrefixLoadTransfers(load.reservation_id, True, RequestTransfers(load.request_id)))
    manager = connector.KvCacheConnectorManager(BindingWorker(), scheduler, enable_attention_dp=True)
    manager.configure_prefix_reservations(True)
    return manager, scheduler, releases


def _bind_a_pass(manager, scheduler):
    """Requests 1 and 2 compute their first (and last) chunk; request 9 holds an accepted, undispatched reservation."""
    for rid in (1, 2):
        scheduler.get_num_new_matched_tokens(make_request(rid, TOKENS[rid], position=0), 0)
    parked = SimpleNamespace(request_id=9, state=LlmRequestState.CONTEXT_INIT, cache_salt=None,
                             get_tokens=lambda beam: list(range(128)))
    reservation = manager.reserve_prefix(parked, 32)
    manager.accept_prefix_load(parked, 32, 96, [[10, 11, 12], [20, -1, 22]])
    manager._scheduler_output = SchedulerOutput(
        new_requests=[data(rid, TOKENS[rid], range(BLOCKS), range(BLOCKS)) for rid in (1, 2)],
        prefix_loads=[manager._prefix_loads[reservation.reservation_id]],
    )
    manager.handle_metadata()
    return parked, reservation


def _state(scheduler):
    return {rid: (len(scheduler._requests[rid].tokens), list(scheduler._requests[rid].chain.hashes),
                  scheduler._requests[rid].saved_upto) for rid in (1, 2)}


def _saves(meta):
    return {s.request_id: [(p.block_hash, p.layer_group_id, p.page_index) for p in s.pages] for s in meta.saves}


def test_releasing_an_undispatched_reservation_keeps_the_co_listed_requests_state_and_saves(store_config, monkeypatch):
    manager, scheduler, releases = _setup(monkeypatch)
    parked, reservation = _bind_a_pass(manager, scheduler)
    first = manager.worker.get_connector_meta()
    before = _state(scheduler)
    saves_before = _saves(first)
    assert set(saves_before) == {1, 2} and all(saves_before.values())
    assert [p.reservation_id for p in first.prefix_loads] == [reservation.reservation_id]

    manager.release_unstarted_prefix_loads(parked)

    rebound = manager.worker.get_connector_meta()
    assert releases == [(reservation.reservation_id, 32, 96)]
    assert rebound.prefix_loads == []
    # the co-listed requests: same tokens and chain (no replay), same saves of this pass (none lost)
    assert _state(scheduler) == before, "a second build replayed the co-listed requests' new tokens"
    assert _saves(rebound) == saves_before, "the re-bound metadata lost the co-listed requests' saves"
    assert scheduler._narrowed == 1


def test_narrowing_keeps_entries_the_output_never_listed_and_drops_the_released_ones(store_config, monkeypatch):
    manager, scheduler, _ = _setup(monkeypatch)
    parked, reservation = _bind_a_pass(manager, scheduler)
    first = manager.worker.get_connector_meta()
    # a save of request 5 (not listed in the output) and a removal of request 2
    first.saves.append(RequestTransfers(5, []))
    first.window_removals.append(scheduler_module.PageRemoval(b"\x01" * 16, 1, 2))
    output = manager._bound_scheduler_output
    output.new_requests = [d for d in output.new_requests if d.request_id != 2]   # request 2 dropped too
    narrowed = scheduler.narrow_connector_meta(output)
    assert {s.request_id for s in narrowed.saves} == {1, 5}
    assert narrowed.window_removals == []
    assert [p.reservation_id for p in narrowed.prefix_loads] == [reservation.reservation_id]
    # a different output object is built normally
    assert scheduler.narrow_connector_meta(SchedulerOutput()).saves == []


def test_the_manager_falls_back_to_build_for_a_scheduler_without_narrowing():
    calls = []
    sched = SimpleNamespace(build_connector_meta=lambda output: calls.append(output) or "meta")
    rebuild = getattr(sched, "narrow_connector_meta", None) or sched.build_connector_meta
    assert rebuild("out") == "meta" and calls == ["out"]
    import inspect

    src = inspect.getsource(connector.KvCacheConnectorManager.release_unstarted_prefix_loads)
    assert 'getattr(self.scheduler, "narrow_connector_meta", None)' in src


def test_every_metadata_field_is_either_narrowed_or_carried_over():
    """A new MooncakeStoreMetadata field must be classified: narrowed by request / reservation, or carried over as is
    (dataclasses.replace). Today every field is per request or per reservation."""
    import dataclasses

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import MooncakeStoreMetadata

    fields = {f.name for f in dataclasses.fields(MooncakeStoreMetadata)}
    assert fields == set(MooncakeStoreConnectorScheduler.NARROWED_FIELDS), (
        f"MooncakeStoreMetadata fields {sorted(fields)} vs narrowed {sorted(MooncakeStoreConnectorScheduler.NARROWED_FIELDS)}: "
        "decide whether narrow_connector_meta must filter the new field")
