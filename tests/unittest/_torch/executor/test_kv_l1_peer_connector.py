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
"""The shared L1 (TRTLLM_KV_L1_PEER) where it meets the rest of the runtime: the KV-cache-aware attention-DP router,
the Mooncake store connector's scheduler and worker, and the connector manager's restart of a failed load.

The service itself is a fake here (test_kv_l1_peer.py covers it); what is checked is that each integration point does
what the protocol needs and that nothing changes with the switch off. No GPU: CUDA is reported absent explicitly
(also on a GPU host), the store is an in-process fake and staging buffers are stubs.
"""

import contextlib
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as connector
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import PrefixLoad, SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.protocol import (
    PeerLoad,
    PeerLoadError,
    Route,
)
from tensorrt_llm._torch.pyexecutor.connectors.l1_peer.settings import L1_PEER_ENV
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PrefixLoadTransfers,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
    PrefixHit,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import KVCacheAwareADPRouter, RankState
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TPB = 4


# ---- router ----


def router_item(request_id, num_tokens):
    params = SimpleNamespace(attention_dp_rank=None, attention_dp_relax=True)
    request = SimpleNamespace(input_token_ids=list(range(num_tokens)), py_scheduling_params=params)
    return SimpleNamespace(id=request_id, request=request, child_req_ids=None)


def make_router(matches, peer_l1):
    dist = MagicMock()
    dist.tp_rank = 0
    dist.mapping.dp_size = len(matches)
    router = KVCacheAwareADPRouter(
        dist=dist, kv_cache_manager=MagicMock(), match_rate_threshold=0.1
    )
    router._all_ranks_prefix_matches = matches
    router.peer_l1_scoring = peer_l1
    return router


def route(router, loads, items, max_active=8):
    states = [
        RankState(rank=r, num_active_requests=1, num_active_tokens=t) for r, t in enumerate(loads)
    ]
    placement, _ = router.route_requests(states, items, max_active)
    return {item.id: rank for rank, placed in placement.items() for item in placed}


def test_router_times_its_probes_and_their_allgather_only_for_the_shared_l1():
    dist = MagicMock()
    dist.mapping.dp_size = 2
    dist.tp_allgather.side_effect = lambda local: [local, [local[0], 0]]
    kv_cache_manager = MagicMock()
    kv_cache_manager.probe_prefix_match_length.return_value = 8
    router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=kv_cache_manager)
    items = [router_item(1, 12), router_item(2, 12)]
    router.gather_prefix_matches(items)  # no timer: nothing recorded, nothing raised
    timed = []
    router.peer_l1_timer = lambda name, seconds, items=1: timed.append((name, items, seconds))
    router.gather_prefix_matches(items)
    assert [(name, n) for name, n, _ in timed] == [("probe", 2), ("allgather", 1)]
    assert all(seconds >= 0 for _, _, seconds in timed)
    assert router._match_len(0, 1) == 8 and router._match_len(1, 1) == 0


def test_router_off_keeps_cache_affinity():
    # Rank 0 holds 80 of 100 tokens and carries a little load: affinity wins without the shared L1.
    router = make_router([{1: 80}, {}], peer_l1=False)
    assert route(router, [50, 0], [router_item(1, 100)]) == {1: 0}
    assert not KVCacheAwareADPRouter(dist=MagicMock(), kv_cache_manager=MagicMock()).peer_l1_scoring


def test_router_with_the_shared_l1_lets_load_decide_and_ties_go_to_the_donor():
    router = make_router([{1: 80}, {}], peer_l1=True)
    # Every rank reaches the 80-token prefix: the idle rank takes it (and copies).
    assert route(router, [50, 0], [router_item(1, 100)]) == {1: 1}
    # Equal load: the donor itself, whatever the per-request shuffle puts first.
    for request_id in range(10, 30):
        router = make_router([{}, {}, {request_id: 80}, {}], peer_l1=True)
        assert route(router, [0, 0, 0, 0], [router_item(request_id, 100)]) == {request_id: 2}


def test_router_with_the_shared_l1_charges_the_target_only_what_it_computes():
    # Two requests that rank 0 holds; with the worker-wide match both cost 20 tokens wherever they go, so the second
    # one sees the first's 20, not its 100, on the rank it went to.
    router = make_router([{1: 80, 2: 80}, {}], peer_l1=True)
    placed = route(router, [0, 0], [router_item(1, 100), router_item(2, 100)])
    assert sorted(placed.values()) == [0, 1]  # spread by load, not stacked on the donor


def test_router_keeps_affinity_for_a_request_no_route_would_serve():
    # The service's reach (here: request 7 is not routable) scores such a request with each rank's own match.
    router = make_router([{7: 80, 8: 80}, {}], peer_l1=True)
    router.peer_l1_reach = lambda item, best, own: own if item.id == 7 else best
    assert route(router, [50, 0], [router_item(7, 100)]) == {7: 0}  # stays with its cache
    router = make_router([{7: 80, 8: 80}, {}], peer_l1=True)
    router.peer_l1_reach = lambda item, best, own: own if item.id == 7 else best
    assert route(router, [50, 0], [router_item(8, 100)]) == {8: 1}  # a routable one goes by load


# ---- scheduler ----


class FakeService:
    """The parts of `L1PeerService` the scheduler calls, recording them."""

    def __init__(self, offer=None, peek=0):
        self._offer = offer
        self._peek = peek
        self.calls = []

    def offer(self, request_id, local_end):
        self.calls.append(("offer", request_id, local_end))
        return self._offer

    def claim(self, request_id):
        self.calls.append(("claim", request_id))
        return True

    def unclaim(self, request_id):
        self.calls.append(("unclaim", request_id))

    def release_route(self, request_id, reason=None):
        self.calls.append(("release", request_id, reason))

    def forget(self, request_id):
        self.calls.append(("forget", request_id))

    def peek(self, request_id):
        return self._peek


class FakeLookupWorker:
    """The store lookups the scheduler asks its process-local worker for."""

    def __init__(self, hit_blocks=0, windowed=()):
        self.hit_blocks = hit_blocks
        self.windowed_group_ids = tuple(windowed)

    def count_prefix_hit(self, block_hashes):
        return min(self.hit_blocks, len(block_hashes))

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        return PrefixHit(0, outcome="window_miss", fa_end=first_block)

    def sink_blocks(self, layer_group_id):
        return 0


@pytest.fixture
def store_config(tmp_path, monkeypatch):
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
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    return path


def make_llm_args(attention_dp=True):
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=attention_dp,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )


def make_request(request_id, tokens, position=0):
    return SimpleNamespace(
        request_id=request_id,
        cache_salt=None,
        lora_task_id=None,
        multimodal_hashes=None,
        multimodal_positions=None,
        multimodal_lengths=None,
        context_current_position=position,
        get_tokens=lambda _beam=0, _tokens=tuple(tokens): list(_tokens),
    )


def make_scheduler(monkeypatch, *, enabled, service=None, hit_blocks=0, windowed=()):
    if enabled:
        monkeypatch.setenv(L1_PEER_ENV, "1")
    else:
        monkeypatch.delenv(L1_PEER_ENV, raising=False)

    def get_service():
        if not enabled:
            raise AssertionError("the shared L1 was consulted with the switch off")
        return service

    monkeypatch.setattr(scheduler_module, "get_l1_peer_service", get_service)
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = FakeLookupWorker(hit_blocks, windowed)
    return scheduler


ROUTE = Route(1, target=1, donor=0, end=20, target_match=0)


def test_switch_off_reserves_from_the_store_without_consulting_a_peer(store_config, monkeypatch):
    scheduler = make_scheduler(monkeypatch, enabled=False, hit_blocks=2)
    request = make_request(1, range(6 * TPB))
    assert scheduler.reserve_prefix(request, 0, 5) == (2 * TPB, True)
    assert scheduler._requests[1].reservations[5].peer is None
    assert scheduler.estimate_prefix_tokens(request, 0) == 2 * TPB


def test_a_peer_route_reaching_as_far_as_the_store_serves_the_reservation(
    store_config, monkeypatch
):
    service = FakeService(offer=(ROUTE, 20))
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service, hit_blocks=2)
    request = make_request(1, range(6 * TPB))
    assert scheduler.reserve_prefix(request, 0, 5) == (20, True)
    assert scheduler._requests[1].reservations[5].peer is ROUTE
    assert service.calls == [("offer", 1, 0), ("claim", 1)]


def test_a_longer_store_hit_wins_and_the_route_is_given_back(store_config, monkeypatch):
    service = FakeService(offer=(ROUTE, 12))
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service, hit_blocks=4)
    request = make_request(1, range(6 * TPB))
    assert scheduler.reserve_prefix(request, 0, 5) == (4 * TPB, True)
    assert scheduler._requests[1].reservations[5].peer is None
    assert ("release", 1, "store_longer") in service.calls


def test_no_route_leaves_the_store_reservation_unchanged(store_config, monkeypatch):
    service = FakeService(offer=None, peek=0)
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service, hit_blocks=2)
    request = make_request(1, range(6 * TPB))
    assert scheduler.reserve_prefix(request, 0, 5) == (2 * TPB, True)
    service._peek = 20
    assert scheduler.estimate_prefix_tokens(request, 0) == 20  # admission sees the peer's reach


def test_a_confirmed_peer_load_lists_this_ranks_pages_and_is_not_written_back(
    store_config, monkeypatch
):
    service = FakeService(offer=(ROUTE, 20))
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service, windowed=(1,))
    request = make_request(1, range(6 * TPB))
    scheduler.reserve_prefix(request, 0, 5)
    # Group 0 full attention, every block paged; group 1 a window that passed blocks 0..2.
    pages = [[10, 11, 12, 13, 14, 15], [BAD_PAGE_INDEX] * 3 + [23, 24, 25]]
    load = PrefixLoad(5, 1, 0, 20, True, pages, list(range(6 * TPB)), None)
    metadata = scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
    (prefix_load,) = metadata.prefix_loads
    assert prefix_load.is_async and prefix_load.transfers.pages == []
    peer = prefix_load.peer
    assert isinstance(peer, PeerLoad) and (peer.donor, peer.start, peer.end, peer.doomed) == (
        0,
        0,
        20,
        "",
    )
    assert peer.pages == {0: [(b, 10 + b) for b in range(5)], 1: [(3, 23), (4, 24)]}
    state = scheduler._requests[1]
    assert state.saved_upto == 5 and state.peer_tokens == 20 and state.peer_donor == 0


def test_a_full_attention_block_without_a_page_dooms_the_peer_load(store_config, monkeypatch):
    service = FakeService(offer=(ROUTE, 20))
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service, windowed=(1,))
    request = make_request(1, range(6 * TPB))
    scheduler.reserve_prefix(request, 0, 5)
    pages = [[10, 11, BAD_PAGE_INDEX, 13, 14], [BAD_PAGE_INDEX] * 3 + [23, 24]]
    load = PrefixLoad(5, 1, 0, 20, True, pages, list(range(6 * TPB)), None)
    (prefix_load,) = scheduler.build_connector_meta(
        SchedulerOutput(prefix_loads=[load])
    ).prefix_loads
    assert "block 2" in prefix_load.peer.doomed and prefix_load.peer.pages == {}


def test_a_peer_reservation_released_before_its_load_is_unclaimed(store_config, monkeypatch):
    service = FakeService(offer=(ROUTE, 20))
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service)
    request = make_request(1, range(6 * TPB))
    scheduler.reserve_prefix(request, 0, 5)
    scheduler.release_prefix_reservation(request, 5, 0, 20)
    assert service.calls[-1] == ("unclaim", 1)
    assert 5 not in scheduler._requests[1].reservations


def test_the_ledger_line_names_the_peer_and_keeps_pool_for_the_store(store_config, monkeypatch):
    service = FakeService(offer=(ROUTE, 20))
    scheduler = make_scheduler(monkeypatch, enabled=True, service=service)
    request = make_request(1, range(6 * TPB))
    scheduler.reserve_prefix(request, 0, 5)
    load = PrefixLoad(5, 1, 0, 20, True, [[10, 11, 12, 13, 14, 15]], list(range(6 * TPB)), None)
    scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
    scheduler._requests[1].resume_tokens = 20
    lines = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    scheduler.request_finished(request, [])
    (line,) = [m for m in lines if "ledger req" in m]
    fields = dict(part.split("=", 1) for part in line.split(": ", 1)[1].split() if "=" in part)
    assert fields["reason"] == "peer" and fields["peer"] == "20" and fields["donor"] == "0"
    assert (
        fields["pool"] == "0"
        and fields["resume"] == "20"
        and fields["computed"] == str(6 * TPB - 20)
    )
    assert ("forget", 1) in service.calls


def test_the_ledger_line_is_unchanged_without_a_peer(store_config, monkeypatch):
    scheduler = make_scheduler(monkeypatch, enabled=False, hit_blocks=2)
    request = make_request(1, range(6 * TPB))
    scheduler.reserve_prefix(request, 0, 5)
    scheduler._requests[1].resume_tokens = 8
    lines = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    scheduler.request_finished(request, [])
    (line,) = [m for m in lines if "ledger req" in m]
    assert " peer=" not in line and " donor=" not in line and "skipped=0 t=" in line


# ---- worker ----


class FakeStore:
    def __init__(self):
        self.workers = []

    def register_buffer(self, address, size):
        return 0

    def batch_is_exist(self, keys):
        return [0] * len(keys)

    def close(self):
        pass


class StubStagingPool:
    def __init__(self, *, slot_bytes, num_slots, store, label):
        self.slot_bytes, self.num_slots = slot_bytes, num_slots


class WorkerService:
    """What the worker calls on the service: submit (done is called at once here), poll, shutdown."""

    def __init__(self, events, fail=None):
        self.events = events
        self.fail = fail
        self.polls = 0
        self.submitted = []

    def poll(self):
        self.polls += 1

    def submit(self, peer_load, ready, done):
        self.submitted.append((peer_load.request_id, ready))
        done(self.fail)

    def begin_shutdown(self):
        self.events.append("begin_shutdown")

    def shutdown(self, loaders_stopped=True):
        self.events.append(("shutdown", loaders_stopped))


def make_layout():
    return KvCacheLayout(
        tokens_per_block=TPB,
        groups=(
            KvCacheLayerGroupLayout(
                layer_group_id=0,
                layer_ids=(0,),
                window_size=None,
                regions=(
                    KvCacheRegion(
                        base=0x1000,
                        size=64,
                        stride=64,
                        num_slots=8,
                        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
                    ),
                ),
            ),
        ),
    )


@pytest.fixture
def worker_env(store_config, monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _config, **_kwargs: None)
    monkeypatch.setattr(worker_module, "HostStagingPool", StubStagingPool)
    # Explicitly no device, on any host: no events, streams or pinned memory.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield store
    for worker in store.workers:  # backstop; each test shuts its workers down itself
        worker.shutdown()
    worker_module._LOCAL_WORKER = None
    worker_module._LOCAL_WORKER_READY.clear()


@contextlib.contextmanager
def make_worker(store, attention_dp=True):
    """A registered worker, shut down before the test body ends (pytest-threadleak checks the call phase)."""
    worker = MooncakeStoreConnectorWorker(make_llm_args(attention_dp))
    store.workers.append(worker)
    try:
        worker.register_kv_cache_layout(make_layout())
        yield worker
    finally:
        worker.shutdown()


def dispatch_peer_load(worker, reservation_id=9, request_id=1):
    peer = PeerLoad(request_id, 0, 0, 8, {0: [(0, 3), (1, 4)]})
    metadata = MooncakeStoreMetadata(
        prefix_loads=[
            PrefixLoadTransfers(reservation_id, True, RequestTransfers(request_id), peer=peer)
        ]
    )
    worker.bind_connector_meta(metadata)
    worker.start_load_kv(None)


def test_worker_reasons_and_attach(worker_env, monkeypatch):
    with make_worker(worker_env) as worker:
        assert worker.l1_peer_unsupported_reason() is None
    with make_worker(worker_env, attention_dp=False) as worker:
        assert "owner-local" in worker.l1_peer_unsupported_reason()
    monkeypatch.setenv(worker_module.SYNC_LOAD_ENV, "1")
    with make_worker(worker_env) as worker:
        assert "synchronously" in worker.l1_peer_unsupported_reason()


def test_worker_hands_a_peer_load_to_the_service_and_reports_it_finished(worker_env):
    with make_worker(worker_env) as worker:
        service = WorkerService([])
        worker.attach_l1_peer(service)
        dispatch_peer_load(worker)
        assert service.submitted == [(1, None)]  # never on the store loader threads
        assert worker.get_finished_prefix_loads() == [9]
        assert worker.get_failed_prefix_loads() == [] and not worker.reoffer_after_failed_load(9)
        assert service.polls >= 1  # start_load_kv
        worker.wait_for_save(None)
        worker.get_finished([], [])
        assert service.polls >= 3


@pytest.mark.parametrize(
    "fail", [PeerLoadError("declined", "pin_cap"), RuntimeError("cudaErrorIllegalAddress")]
)
def test_a_failed_peer_load_is_reported_restartable_and_reofferable(worker_env, fail):
    with make_worker(worker_env) as worker:
        worker.attach_l1_peer(WorkerService([], fail=fail))
        dispatch_peer_load(worker)
        assert worker.get_failed_prefix_loads() == [9]
        assert worker.get_finished_prefix_loads() == []
        assert worker.reoffer_after_failed_load(9) and not worker.reoffer_after_failed_load(9)
        worker._raise_load_error()  # never fatal, whatever RESTART_FAILED_LOADS says


def test_a_peer_load_without_a_service_fails_instead_of_hanging(worker_env):
    with make_worker(worker_env) as worker:
        dispatch_peer_load(worker)
        assert worker.get_failed_prefix_loads() == [9]
        assert worker.reoffer_after_failed_load(9)


def test_worker_shutdown_stops_the_service_around_its_loader_threads(worker_env, monkeypatch):
    events = []
    real_join = threading.Thread.join

    def join(thread, timeout=None):
        events.append(("join", thread.name))
        return real_join(thread, timeout)

    with make_worker(worker_env) as worker:
        service = WorkerService(events)
        worker.attach_l1_peer(service)
        monkeypatch.setattr(threading.Thread, "join", join)
        worker.shutdown()
        monkeypatch.setattr(threading.Thread, "join", real_join)
        loader_joins = [
            i for i, e in enumerate(events) if isinstance(e, tuple) and "-load-" in str(e[1])
        ]
        assert loader_joins, events
        assert (
            events.index("begin_shutdown") < loader_joins[0]
        )  # waiting loads fail before the joins
        assert (
            events.index(("shutdown", True)) > loader_joins[-1]
        )  # unmapping only once no loader runs
        assert worker._l1_peer is None
    assert (
        events.count(("shutdown", True)) == 1
    )  # the second shutdown (the context's) stops nothing again


# ---- connector manager: a failed peer load restarts the request with the connector still offered ----


class ReoffScheduler(connector.KvCacheConnectorScheduler):
    supports_attention_dp = True

    def __init__(self):
        super().__init__(llm_args=None)
        self.reserved = []

    def reserve_prefix(self, req, num_computed_tokens, reservation_id):
        self.reserved.append(reservation_id)
        return 96 - num_computed_tokens, True

    def release_prefix_reservation(self, req, reservation_id, start, end):
        pass

    def build_connector_meta(self, scheduler_output):
        return scheduler_output

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, req, block_ids):
        pass

    def request_finished(self, req, cache_block_ids):
        return False


class ReoffWorker(connector.KvCacheConnectorWorker):
    supports_attention_dp = True

    def __init__(self, reoffer):
        super().__init__(llm_args=None)
        self.failed = []
        self.reoffer = reoffer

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

    def get_failed_prefix_loads(self):
        failed, self.failed = self.failed, []
        return failed


class LegacyFailWorker(ReoffWorker):
    """A worker that reports failed loads but knows nothing of re-offering (every connector but this one)."""

    reoffer_after_failed_load = None


@pytest.fixture
def adp_manager(monkeypatch):
    monkeypatch.setattr(connector, "mpi_rank", lambda: 0)
    monkeypatch.setattr(connector, "mpi_broadcast", lambda result, root: result)
    monkeypatch.setattr(connector, "mpi_allgather", lambda result: [result])
    monkeypatch.setattr(connector, "mpi_world_size", lambda: 1)

    def build(worker):
        if worker.reoffer is not None and not isinstance(worker, LegacyFailWorker):
            worker.reoffer_after_failed_load = lambda rid: worker.reoffer
        manager = connector.KvCacheConnectorManager(
            worker, ReoffScheduler(), enable_attention_dp=True
        )
        manager.configure_prefix_reservations(True)
        return manager

    return build


def fail_one_load(manager):
    req = SimpleNamespace(
        request_id=7,
        state=LlmRequestState.CONTEXT_INIT,
        cache_salt=None,
        get_tokens=lambda beam: list(range(128)),
    )
    reservation = manager.reserve_prefix(req, 32)
    manager.accept_prefix_load(req, 32, 96, [[10, 11, 12]])
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    manager.build_scheduler_output(batch, None)
    manager.take_scheduled_requests_pending_load(batch)
    manager.handle_metadata()
    manager.mark_prefix_loads_dispatched()
    manager.worker.failed.append(reservation.reservation_id)
    manager.get_finished()
    assert manager.apply_local_prefix_load_completions() == 1
    assert manager.take_failed_load_requests() == [req]
    return req


@pytest.mark.parametrize(
    "worker, reoffered",
    [(ReoffWorker(True), True), (ReoffWorker(False), False), (LegacyFailWorker(None), False)],
)
def test_a_failed_load_keeps_the_connector_offer_only_when_the_worker_says_so(
    adp_manager, worker, reoffered
):
    manager = adp_manager(worker)
    req = fail_one_load(manager)
    # What the executor does next (_restart_failed_connector_loads): reset the request, then keep it off the connector.
    manager.reset_request_state(req)
    manager.mark_no_offer(req)
    again = manager.reserve_prefix(req, 0)
    assert (again is not None) == reoffered
    manager.request_finished(req, [])
    assert req.request_id not in manager._no_offer_request_ids
    assert req.request_id not in manager._reoffer_request_ids
