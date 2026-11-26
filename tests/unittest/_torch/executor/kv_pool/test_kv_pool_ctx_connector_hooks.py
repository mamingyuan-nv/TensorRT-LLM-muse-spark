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
"""The unified KV pool's connector hooks on the context path (TRTLLM_KV_POOL; kv_pool/ctx_side.py), on CPU:

- the Mooncake store connector's leader (scheduler.py), against the real in-process directory: the V2 scheduler's
  gate queues each request's directory lookup and defers it while unanswered; the reservation takes the directory's
  answer (it resumes only at whole end units; on a store that holds whole end units that is the worker's own
  `_find_prefix_hit`, checked over random ones); the confirmed load is bound with its new end's window; saves skip
  what the pool owns; the superseded window is the directory's to retire; `request_reset` gives back what the
  request held, with its path;
- the worker (worker.py): no Mooncake client, the pool's loader threads, no probe, no staged load, no put;
- the V2 scheduler's gate (scheduler_v2.py) leaves deferred first chunks out of the pass;
- the production wiring (ctx_side.start_ctx_pool) with the mover link, directory client and copy engine stood in
  for. The coordinator's and transfer.py's hooks: test_kv_pool_ctx_disagg_hooks.py.
Every hook is inert with the switch off: each section has its off case (the mainline suites are the rest)."""

__extra_import_path__ = ["."]

import ast
import contextlib
import random
import re
import threading
import time
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (CHECK_GRAINS, FA, RING_GRAINS, TPB, WIN, WINDOW_TOKENS, InProcClient, World,  # noqa: E402
                       page_data, request_transfers)
from dataplane_fakes import FakeCudart, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (  # noqa: E402
    KvCacheConnectorManager,
    PrefixLoad,
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import config as config_module  # noqa: E402
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module  # noqa: E402
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain  # noqa: E402
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (  # noqa: E402
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (  # noqa: E402
    MooncakeStoreConnectorWorker,
    PrefixHit,
)
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState  # noqa: E402

BAD = -1


def stale_blocks(sinks, layer_group_id, history_length):
    """AttnLifeCycle.get_stale_range of the window group: the live window is [h + 1 - W, h]."""
    if layer_group_id != WIN:
        return 0, 0
    start = min(-(-history_length // TPB), sinks)
    return start, max(start, (history_length + 1 - WINDOW_TOKENS) // TPB)


class PoolWorker:
    """The leader's view of its process-local worker in pool mode: the layout's life cycle and the pool. Any store
    probe is a failure: pool mode never asks the store."""

    windowed_group_ids = (WIN, )
    _window_fallback = True

    def __init__(self, pool=None, sinks=0):
        self.kv_pool = pool
        self.sinks = sinks
        self.probes = []

    def sink_blocks(self, layer_group_id):
        return self.sinks if layer_group_id == WIN else 0

    def stale_blocks(self, layer_group_id, history_length):
        return stale_blocks(self.sinks, layer_group_id, history_length)

    def store_loads_disabled(self):
        return False

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        self.probes.append("find_prefix_hit")
        return PrefixHit(0, outcome="fa_miss", fa_end=first_block)

    def count_prefix_hit(self, block_hashes):
        self.probes.append("count_prefix_hit")
        return 0

    def count_stored_full_attention(self, block_hashes):
        self.probes.append("count_stored_full_attention")
        return 0

    def window_blocks_stored(self, block_hashes, blocks_by_group):
        self.probes.append("window_blocks_stored")
        return {g: set() for g in blocks_by_group}


@pytest.fixture
def store_config(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text('{"metadata_server": "http://127.0.0.1:8080/metadata", "master_server_address": '
                    '"127.0.0.1:50051", "protocol": "tcp", "device_name": "", "global_segment_size": "1GiB", '
                    '"local_buffer_size": "256MiB", "model_key": "test-model"}')
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    for name in ("TRTLLM_KV_POOL", "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE", "TRTLLM_MOONCAKE_STORE_SAVE_DEDUPE",
                 "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC", "TRTLLM_MOONCAKE_STORE_LOOKUP_CACHE",
                 "TRTLLM_MOONCAKE_STORE_EVICTOR", "TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL"):
        monkeypatch.delenv(name, raising=False)
    return path


def llm_args(rewind_tokens=8, attention_dp=False):
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB,
                                        block_reuse_config=SimpleNamespace(swa_endpoint_rewind_tokens=rewind_tokens)),
        tensor_parallel_size=1, pipeline_parallel_size=1, context_parallel_size=1, sparse_attention_config=None,
        enable_attention_dp=attention_dp, max_num_tokens=8192,
        kv_connector_config=SimpleNamespace(connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)))


def make_request(request_id, tokens, urid=None, **fields):
    request = SimpleNamespace(
        request_id=request_id, py_request_id=request_id, cache_salt=None, lora_task_id=None, multimodal_hashes=None,
        multimodal_positions=None, multimodal_lengths=None, get_tokens=lambda _beam=0, t=tuple(tokens): list(t),
        py_disaggregated_params=SimpleNamespace(disagg_request_id=urid), is_context_init_state=True,
        py_max_new_tokens=48, is_last_context_chunk=False, context_current_position=0, context_chunk_size=None,
        state=LlmRequestState.CONTEXT_INIT, is_finished_due_to_cancellation=False, py_kv_transfer_timed_out=False)
    request.__dict__.update(fields)
    return request


def hashes_of(tokens):
    return list(BlockHashChain(TPB).extend(tokens))


def pool_world(monkeypatch, mode="unique", **kw):
    monkeypatch.setenv("TRTLLM_KV_POOL", mode)
    return World(mode=mode, **kw)


def store(w, hashes, end, seed=1):
    """An earlier turn of the chain through the pool, landed: the end unit at `end` with real bytes."""
    return w.store(hashes, end, seed=seed)


# ---------------------------------------------------------------------------------------------------------------
# the connector's leader (scheduler.py)


def test_a_request_goes_gate_reservation_bind_load_saves_without_a_store_probe(store_config, monkeypatch):
    w = pool_world(monkeypatch)
    try:
        worker = PoolWorker(w.pool)
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = worker
        tokens = list(range(13 * TPB + 2))  # 13 whole blocks, a forward left for the last token
        hashes = hashes_of(tokens)
        data = store(w, hashes, 10)  # FA [0, 10) and the window of the end at block 10 (blocks 6-9)
        request = make_request(1, tokens, urid=501)
        assert scheduler.pool_pending_answers([request]) == [request]  # asked now, not in yet: one round later
        w.pump()
        assert scheduler.pool_pending_answers([request]) == []
        assert scheduler.estimate_prefix_tokens(request, 0) == 10 * TPB
        assert scheduler.reserve_prefix(request, 0, 7) == (10 * TPB, True)
        windows = [BAD] * 6 + [30 + b for b in range(6, 14)]
        full = list(range(14))
        output = SchedulerOutput(prefix_loads=[PrefixLoad(7, 1, 0, 10 * TPB, True, [windows, full], tokens, None)])
        metadata = scheduler.build_connector_meta(output)
        pages = metadata.prefix_loads[0].transfers.pages
        assert sorted((p.layer_group_id, p.page_index) for p in pages) == sorted(
            [(FA, b) for b in range(10)] + [(WIN, 30 + b) for b in range(6, 10)])
        w.pump()  # the bind the executor thread queued
        bind, = [f for f in w.sent("bind") if f["rid"] == "501"]
        assert (bind["hit"], bind["from"], bind["win_pages"], bind["blocks"]) == (10, 0, 4, 13)  # new end: 9-12
        assert bind["max_new"] == 48  # the request's py_max_new_tokens
        result = w.pool.load(1, [(p.layer_group_id, p.block_hash, p.page_index) for p in pages], w.load_copier)
        assert result.ok and w.pool.verdict(1).ok
        for p in pages:
            block = hashes.index(bytes(p.block_hash))
            assert w.device.read(p.layer_group_id, p.page_index) == data[(p.layer_group_id, block)]
        # the last chunk: FA blocks 10-12 are new (the owned ones are not listed again), the window at the end 13
        request.context_current_position, request.context_chunk_size = 10 * TPB, 3 * TPB + 2
        request.is_last_context_chunk = True
        current = [[BAD] * 9 + [30 + b for b in range(9, 14)], full]
        metadata = scheduler.build_connector_meta(SchedulerOutput(new_requests=[RequestData(
            request_id=1, new_tokens=tokens, new_block_ids=[], computed_position=10 * TPB,
            num_scheduled_tokens=3 * TPB + 2, current_block_ids_by_layer_group=current)]))
        saved = {(p.layer_group_id, hashes.index(bytes(p.block_hash))) for p in metadata.saves[0].pages}
        assert saved == {(FA, 10), (FA, 11), (FA, 12), (WIN, 9), (WIN, 10), (WIN, 11), (WIN, 12)}
        assert not metadata.window_removals  # the superseded end is the directory's to retire (I13)
        for p in metadata.saves[0].pages:
            w.device.write(p.layer_group_id, p.page_index, page_data(p.layer_group_id, 77 + p.page_index))
        w.pool.snapshot(metadata.saves)
        w.pool.complete_saves()
        sigs = [(h["meta"], len(h["pages"])) for h, f, _p in w.mover.ops("sig") if h["rid"] == "501" and f["ok"]]
        assert sigs == [({"first": 10}, 3)]
        write = w.pool._state(1).write
        win, = [(h["meta"], len(h["pages"])) for h, f, _p in w.mover.ops("win_landed") if h["rid"] == "501"]
        assert win == ({"task": write.task}, 4) and write.first == 13  # the new end's snapshot, whole
        assert not scheduler.request_finished(request, [])  # nothing pinned for a save
        assert scheduler.bind_to_start_p50_ms() is not None  # its load confirmed, a later pass computed it
        assert w.pool.handoff(1, [("gen0", 1, 501)])
        scheduler.request_reset(request)
        w.pump()
        assert [(f["blocks"], f["loaded"]) for f in w.sent("handoff") if f["rid"] == "501"] == [(13, 10)]
        assert not [f for f in w.sent("lost") if f["rid"] == "501"] and w.reads_held() == 0
        assert worker.probes == [] and w.pool.counts["admit_unanswered"] == 0
    finally:
        w.close()


def test_with_the_rewind_tail_the_leader_binds_a_point_inside_a_deeper_end_s_tail_with_that_end_s_snapshot(
        store_config, monkeypatch):
    """TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL=1 (3 blocks): the leader tells its pool the tail and the window below a
    point; a request that rewrote the last two blocks of an earlier prompt resumes at the point where it leaves that
    prompt's end (the directory: inside that end's tail), its load takes the runtime's window pages at the point, and
    the bind names that end with that end's snapshot -- the load is that end's turn's bytes."""
    tail = 3
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL", "1")
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL_TOKENS", str(tail * TPB))
    monkeypatch.delenv("TRTLLM_KV_POOL_REWIND_TAIL", raising=False)
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args(rewind_tokens=16))
        scheduler._worker = PoolWorker(w.pool)
        old = list(range(12 * TPB))
        a = hashes_of(old)
        unit_blocks = scheduler._pool_window_blocks(12)
        assert scheduler._tail_blocks == tail and unit_blocks == list(range(5, 12))  # window 8-11, tail 5-7
        data = w.store(a, 12, win=unit_blocks)
        tokens = old[:10 * TPB] + [1000 + i for i in range(3 * TPB + 2)]  # blocks 10, 11 rewritten, then more
        b = hashes_of(tokens)
        request = make_request(1, tokens, urid=501)
        assert scheduler.pool_pending_answers([request]) == [request]
        assert (w.pool.rewind_tail, w.pool.rewind_window) == (tail, WINDOW_TOKENS // TPB)
        w.pump()
        lookup, = [f for f in w.sent("lookup") if f["rid"] == "501"]
        assert (lookup["tail"], lookup["window"]) == (tail, WINDOW_TOKENS // TPB)
        assert scheduler.pool_pending_answers([request]) == []
        assert scheduler.estimate_prefix_tokens(request, 0) == 10 * TPB
        assert scheduler.reserve_prefix(request, 0, 7) == (10 * TPB, True)
        windows = [BAD] * 6 + [30 + x for x in range(6, 14)]  # the runtime's window pages at the point: 6-9
        output = SchedulerOutput(prefix_loads=[PrefixLoad(7, 1, 0, 10 * TPB, True, [windows, list(range(14))],
                                                          tokens, None)])
        pages = scheduler.build_connector_meta(output).prefix_loads[0].transfers.pages
        assert sorted((p.layer_group_id, p.page_index) for p in pages) == sorted(
            [(FA, x) for x in range(10)] + [(WIN, 30 + x) for x in range(6, 10)])
        w.pump()
        bind, = [f for f in w.sent("bind") if f["rid"] == "501"]
        assert (bind["hit"], bind["unit"]) == (10, w.unit(a, 12).uid)
        assert w.pool._state(1).snapshot == tuple(unit_blocks)  # the deeper end's snapshot order
        result = w.pool.load(1, [(p.layer_group_id, p.block_hash, p.page_index) for p in pages], w.load_copier)
        assert result.ok and w.pool.verdict(1).ok
        for p in pages:
            assert w.device.read(p.layer_group_id, p.page_index) == data[(p.layer_group_id,
                                                                          b.index(bytes(p.block_hash)))]
        assert w.pool.counts["rollback_resumes"] == 1 and w.pool.stats()["rollback_depth"]["le_2"] == 1
    finally:
        w.close()


def test_with_the_pool_off_the_leader_probes_the_store_and_never_touches_a_pool(store_config):
    worker = PoolWorker(pool=None)
    scheduler = MooncakeStoreConnectorScheduler(llm_args())
    scheduler._worker = worker
    tokens = list(range(13 * TPB + 2))
    request = make_request(1, tokens)
    assert scheduler._kv_pool is None and worker_module.kv_pool_mode() is None
    assert scheduler.pool_pending_answers([request]) == []
    assert scheduler.reserve_prefix(request, 0, 7) == (0, False)
    assert worker.probes == ["find_prefix_hit"]
    scheduler.request_reset(request)  # a pool call would fail: the worker has none


@pytest.fixture
def mooncake_use(monkeypatch):
    """This process's Mooncake store clients and master address reads (kv_pool.MOONCAKE_USE), from 0 for the test."""
    from tensorrt_llm._torch.pyexecutor import kv_pool

    use = {"store_clients": 0, "master_address_reads": 0}
    monkeypatch.setattr(kv_pool, "MOONCAKE_USE", use)
    return use


def file_address_config(tmp_path, monkeypatch) -> str:
    """The connector's config with its master address in a file no master ever writes (the recipes' `file:`)."""
    import json

    never = tmp_path / "never" / "master.addr"
    path = tmp_path / "mooncake_file_address.json"
    path.write_text(json.dumps({"metadata_server": "P2PHANDSHAKE", "master_server_address": f"file:{never}",
                                "protocol": "tcp", "device_name": "", "global_segment_size": "1GiB",
                                "local_buffer_size": "256MiB", "model_key": "test-model"}))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    return f"file:{never}"


@pytest.mark.parametrize("mode", ["unique", "copy"])
def test_pool_only_reads_no_master_address_and_makes_no_mooncake_client(store_config, tmp_path, monkeypatch,
                                                                       mooncake_use, mode):
    """Pool-only (the pool on, its reference arm off): no Mooncake master runs, so the connector's `file:` master
    address is never read -- its config resolves at once, where it waited MASTER_ADDRESS_WAIT_ENV and then raised
    (engine smoke 2137080) -- and neither the leader nor the worker makes a Mooncake store client. The pool start's
    check says so (`check_pool_only`: the smoke readout's line), and raises if either happened."""
    from tensorrt_llm._torch.pyexecutor import kv_pool

    address = file_address_config(tmp_path, monkeypatch)
    monkeypatch.setenv("TRTLLM_KV_POOL", mode)
    monkeypatch.setenv(config_module.MASTER_ADDRESS_WAIT_ENV, "30")
    monkeypatch.setattr(worker_module, "_open_store", lambda _c: pytest.fail("a Mooncake store client, pool-only"))
    started = time.monotonic()
    config = config_module.MooncakeStoreConnectorConfig.resolve(llm_args())
    scheduler = MooncakeStoreConnectorScheduler(llm_args())
    worker = MooncakeStoreConnectorWorker(llm_args(attention_dp=True))
    assert time.monotonic() - started < 10  # never the 30 s wait
    assert config.master_server_address == address and scheduler._config.master_server_address == address
    assert worker._store is None and worker._segment_host is None
    assert mooncake_use == {"store_clients": 0, "master_address_reads": 0}
    assert kv_pool.check_pool_only("ctx", 3) == "rank 3: pool-only: no Mooncake client, master address unread"
    for key, what in (("store_clients", "made 1 Mooncake store client"), ("master_address_reads", "read a master")):
        mooncake_use[key] = 1
        with pytest.raises(RuntimeError, match=what):
            kv_pool.check_pool_only("gen", 0)
        mooncake_use[key] = 0


@pytest.mark.parametrize("reference", [True, False], ids=["reference-arm", "pool-off"])
def test_with_the_reference_arm_or_the_pool_off_a_file_master_address_is_still_waited_for(
        store_config, tmp_path, monkeypatch, mooncake_use, reference):
    """Everywhere else the connector still needs its master: with the reference arm (a store beside the pool), or
    with the pool off, a `file:` address that never appears is waited for and refused as before -- and counted."""
    from tensorrt_llm._torch.pyexecutor import kv_pool

    file_address_config(tmp_path, monkeypatch)
    if reference:
        monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
        monkeypatch.setenv("TRTLLM_KV_POOL_REFERENCE", "1")
    monkeypatch.setenv(config_module.MASTER_ADDRESS_WAIT_ENV, "0.3")
    started = time.monotonic()
    with pytest.raises(ValueError, match="holds no host:port after waiting"):
        config_module.MooncakeStoreConnectorConfig.resolve(llm_args())
    assert time.monotonic() - started >= 0.3 and mooncake_use["master_address_reads"] == 1
    assert kv_pool.check_pool_only("ctx", 0) is None  # not pool-only: nothing to check


@pytest.mark.parametrize("pool_only", [True, False], ids=["pool-only", "pool-off"])
def test_a_pool_only_server_joins_no_provisioned_mooncake_pool(monkeypatch, pool_only):
    """The server side of the same rule: a `kv_connector_config.mooncake_store` the server would provision -- join
    its pool, wait for its master -- is not joined in pool-only mode (no master is needed); with the pool off it is,
    as before."""
    from tensorrt_llm._torch.pyexecutor.connectors import registry
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import master

    monkeypatch.delenv("TRTLLM_KV_POOL_REFERENCE", raising=False)
    if pool_only:
        monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    else:
        monkeypatch.delenv("TRTLLM_KV_POOL", raising=False)
    joined = []

    @contextlib.contextmanager
    def provision_pool(pool):
        joined.append(pool)
        yield "client.json"

    monkeypatch.setattr(master, "provision_pool", provision_pool)
    module = registry.CONNECTOR_REGISTRY["mooncake-store"]["connector_module"]
    config = SimpleNamespace(connector_module=module, mooncake_store=SimpleNamespace(run_dir=None))
    with master.maybe_provision_pool(config):
        pass
    assert len(joined) == (0 if pool_only else 1)


def free_like_kv_cache_manager_v2(manager, request):
    """KVCacheManagerV2.free_resources' connector calls, in its order (a warmup batch's `_release_batch_context`)."""
    manager.release_unstarted_prefix_loads(request)
    assert not manager.has_pending_load(request)
    manager.release_prefix_reservation(request)
    manager.reset_request_state(request)


def test_warmup_requests_freed_before_the_pool_started_release_nothing_and_are_counted(store_config, monkeypatch):
    """The executor warms up and captures CUDA graphs before it registers the connector, i.e. before this rank's
    pool starts; its dummy requests are freed through the connector all the same (G1a 2135753: `_pool()` raised in
    warmup on every context rank). They never held pool resources -- read counts, pins and binds live in the pool --
    so their reset releases nothing, raises nothing, and is counted (`pre_pool_resets`). Admission still raises
    without a pool; once the pool started, a reset without it raises again (misconfiguration is never hidden), and
    after the pool closed a reset releases nothing (`closed_pool_resets`)."""
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    worker = PoolWorker(pool=None)
    worker.capacity_only = False
    scheduler = MooncakeStoreConnectorScheduler(llm_args())
    scheduler._worker = worker
    manager = KvCacheConnectorManager(worker, scheduler=scheduler)
    dummies = [make_request(r, list(range(4 * TPB + 1)), is_dummy=True) for r in range(3)]
    for request in dummies:
        free_like_kv_cache_manager_v2(manager, request)
    assert worker.pre_pool_resets == 3 and not getattr(worker, "closed_pool_resets", 0)
    with pytest.raises(RuntimeError, match="has no pool"):
        scheduler.pool_pending_answers([make_request(7, list(range(4 * TPB + 1)))])
    worker.kv_pool_registered = True  # it started, and is gone without having closed
    with pytest.raises(RuntimeError, match="has no pool"):
        free_like_kv_cache_manager_v2(manager, dummies[0])
    worker.kv_pool_closed = True
    free_like_kv_cache_manager_v2(manager, dummies[1])
    assert worker.closed_pool_resets == 1 and worker.pre_pool_resets == 3


def test_a_directory_that_does_not_answer_defers_the_request_and_never_offers_a_miss(store_config, monkeypatch):
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        store(w, hashes_of(tokens), 10)
        request = make_request(1, tokens)
        w.client.hold.add("lookup")
        for _ in range(4):
            assert scheduler.pool_pending_answers([request]) == [request]
            w.pump()
            time.sleep(0.05)  # past the retry delay
        assert w.pool.answer(1) is None and w.pool.counts["lookup_unknown"] >= 2
        assert scheduler.estimate_prefix_tokens(request, 0) == 0  # an estimate only, nothing decided
        w.client.hold.discard("lookup")
        deadline = time.monotonic() + 5
        while scheduler.pool_pending_answers([request]) and time.monotonic() < deadline:
            time.sleep(0.02)
            w.pump()
        assert scheduler.reserve_prefix(request, 0, 7) == (10 * TPB, True)
        assert w.pool.counts["admit_unanswered"] == 0
    finally:
        w.close()


@pytest.mark.parametrize("fields,reason", [
    ({"is_finished_due_to_cancellation": True}, "cancelled"),
    ({"py_kv_transfer_timed_out": True}, "timeout"),
    ({"state": LlmRequestState.DISAGG_TRANS_ERROR}, "send_failed"),
    ({"state": LlmRequestState.CONTEXT_INIT}, "restart"),
    ({"state": LlmRequestState.GENERATION_COMPLETE}, "freed"),
])
def test_request_reset_gives_back_the_reads_and_pins_naming_its_path(store_config, monkeypatch, fields, reason):
    """The load's read counts go back once its copies ran; the segments the hand-off would move stay pinned to it
    (I14). A reset that runs the request again keeps them; any other gives them back with `lost`, naming its path."""
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        hashes = hashes_of(tokens)
        store(w, hashes, 10)
        request = make_request(1, tokens, **fields)
        scheduler.pool_pending_answers([request])
        w.pump()
        assert scheduler.reserve_prefix(request, 0, 7)[0] == 10 * TPB
        windows = [BAD] * 6 + [30 + b for b in range(6, 14)]
        scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[PrefixLoad(
            7, 1, 0, 10 * TPB, True, [windows, list(range(14))], tokens, None)]))
        w.pump()
        pages = [(FA, hashes[b], b) for b in range(10)] + [(WIN, hashes[b], 30 + b) for b in range(6, 10)]
        assert w.pool.load(1, pages, w.load_copier).ok
        w.pump()
        pinned = [s for s in w.d.segs.values() if s.move_by == "m0/0/1"]
        assert pinned and w.reads_held() == 0  # the moved segments stay pinned to the hand-off (I14)
        scheduler.request_reset(request)
        w.pump()
        assert len(w.sent("load_done")) == 1 and w.reads_held() == 0
        lost = [(f["why"], f["side"], f["drained"]) for f in w.sent("lost")]
        if reason == "restart":
            assert lost == [] and all(s.move_by == "m0/0/1" for s in pinned)
        else:
            assert lost == [(reason, "ctx", True)] and all(s.move_by is None for s in pinned)
    finally:
        w.close()


def test_a_claim_reset_to_run_again_keeps_its_answer_and_its_next_bind_hands_off(store_config, monkeypatch):
    """release_unused_connector_reservations frees a claimed first chunk that did not fit the pass and rewinds it: it
    runs again, so its answer stays (no second lookup, no deferral) while what its bind held goes back."""
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        hashes = hashes_of(tokens)
        store(w, hashes, 10)
        request = make_request(1, tokens, urid=501)
        scheduler.pool_pending_answers([request])
        w.pump()
        windows = [BAD] * 6 + [30 + b for b in range(6, 14)]
        load = PrefixLoad(7, 1, 0, 10 * TPB, True, [windows, list(range(14))], tokens, None)
        assert scheduler.reserve_prefix(request, 0, 7)[0] == 10 * TPB
        scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
        w.pump()
        scheduler.request_reset(request)  # still CONTEXT_INIT: it runs again
        w.pump()
        returned = [f["grant"] for f in w.sent("load_done") if f["rid"] == "501"]
        assert returned and w.reads_held() == 0 and w.pool.answer(1) is not None and not w.sent("lost")
        lookups = [f for f in w.sent("lookup") if f["rid"] == "501"]
        assert scheduler.pool_pending_answers([request]) == [] and len(lookups) == 1
        assert scheduler.reserve_prefix(request, 0, 8)[0] == 10 * TPB
        load = PrefixLoad(8, 1, 0, 10 * TPB, True, [windows, list(range(14))], tokens, None)
        scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
        w.pump()
        pages = [(FA, hashes[b], b) for b in range(10)] + [(WIN, hashes[b], 30 + b) for b in range(6, 10)]
        assert w.pool.load(1, pages, w.load_copier).ok
        assert w.pool.handoff(1, [("gen0", 1, 501)])
        w.pump()
        assert len([f for f in w.sent("bind") if f["rid"] == "501"]) == 2
        assert [f["loaded"] for f in w.sent("handoff") if f["rid"] == "501"] == [10] and not w.sent("lost")
        assert w.d.reqs["501"].handed
    finally:
        w.close()


def test_the_pool_resume_rule_is_the_workers_on_a_store_of_whole_end_units(store_config):
    """The scheduler's `_pool_hit` (the directory resumes only at whole end units) against
    MooncakeStoreConnectorWorker._find_prefix_hit (the store's probes) on a store that holds FA blocks [0, fa) and
    the window snapshots of whole end units, spaced so that no point between two of them has a whole window: the same
    hit, outcome and full-attention end, and the pool's window present from no later than the window needs."""
    rng = random.Random(7)
    schedulers = {}
    for case in range(600):
        sinks, first = rng.choice((0, 1)), rng.choice((0, 0, 2, 3))
        rewind, fallback = rng.choice((0, 4, 8, 16, 40)), rng.random() < 0.7
        fa = rng.randrange(0, 28)
        last_block = fa + rng.randrange(0, 3)
        ends, e = [], rng.randrange(1, 4)
        while e <= fa:
            ends.append(e)
            e += WINDOW_TOKENS // TPB + 1 + rng.randrange(0, 4)
        ends = [e for e in ends if rng.random() < 0.6]

        def live(end, s=sinks):
            return [*range(min(s, end)), *range(max(s, stale_blocks(s, WIN, end * TPB)[1]), end)]

        stored = frozenset(b for e in ends for b in live(e))
        worker = object.__new__(MooncakeStoreConnectorWorker)
        worker._addressing = SimpleNamespace(tokens_per_block=TPB)
        worker._life_cycles = {WIN: None}
        worker._peer_namespaces = {FA: ("ns", ), WIN: ("ns", )}
        worker._window_fallback = fallback
        worker.sink_blocks = lambda g, s=sinks: s if g == WIN else 0
        worker.stale_blocks = lambda g, h, s=sinks: stale_blocks(s, g, h)
        worker._count_leading = lambda hashes, groups, n=max(0, min(fa, last_block) - first): n
        worker._probe_window_blocks = lambda hashes, lo, by_group, st=stored: {
            g: {b for b in blocks if b in st} for g, blocks in by_group.items()}
        hit, outcome, fa_end, _end_window = worker._find_prefix_hit([b"h"] * (last_block - first + 1), first,
                                                                    rewind)
        scheduler = schedulers.get(rewind)
        if scheduler is None:
            scheduler = schedulers[rewind] = MooncakeStoreConnectorScheduler(llm_args(rewind_tokens=rewind))
        pool_worker = PoolWorker(SimpleNamespace(tun=kc.CtxTunables()), sinks=sinks)
        pool_worker._window_fallback = fallback
        scheduler._worker = pool_worker
        resume = max([e for e in ends if e <= last_block], default=0)
        got = scheduler._pool_hit(kc.LookupAnswer(fa, fa, resume, resume), first, last_block)
        assert (got[0], got[2], got[3]) == (hit.blocks, outcome, fa_end), (case, got, hit, outcome, fa_end)
        if got[0]:
            assert got[1][WIN] <= stale_blocks(sinks, WIN, (first + got[0]) * TPB)[1], case


# ---------------------------------------------------------------------------------------------------------------
# the worker (worker.py)


class FakeCudaStream:
    def __init__(self):
        self.cuda_stream = 0

    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass


class FakeCudaEvent:
    def record(self, stream=None):
        pass


def test_the_pool_worker_makes_no_store_client_and_loads_on_its_own_threads(store_config, monkeypatch):
    import torch

    w = pool_world(monkeypatch)
    monkeypatch.setenv(worker_module.LOAD_THREADS_ENV, "1")
    worker = None
    try:
        monkeypatch.setattr(worker_module, "_open_store", lambda _c: pytest.fail("a Mooncake client in pool mode"))
        monkeypatch.setattr(worker_module, "validate_node_budget", lambda *_a, **_k: pytest.fail("a node budget"))
        monkeypatch.setattr(torch.cuda, "Stream", FakeCudaStream)
        monkeypatch.setattr(torch.cuda, "Event", FakeCudaEvent)
        started = []

        def start_ctx_pool(**kw):
            started.append(kw)
            return w.pool

        monkeypatch.setattr(kc, "start_ctx_pool", start_ctx_pool)
        worker = MooncakeStoreConnectorWorker(llm_args(attention_dp=True))
        assert worker._store is None and worker._breaker is None and worker._probe_pool is None
        # the engine's warmup frees its dummy requests before the layout is registered: nothing of the pool's
        leader = MooncakeStoreConnectorScheduler(llm_args())
        leader._worker = worker
        for r in range(2):
            leader.request_reset(make_request(100 + r, list(range(4 * TPB + 1)), is_dummy=True))
        assert worker.pre_pool_resets == 2 and not worker.kv_pool_registered
        from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
            KvCacheBufferRef, KvCacheLayerGroupLayout, KvCacheLayout, KvCacheRegion)

        groups = []
        for gid, window, sizes in ((WIN, WINDOW_TOKENS, (48 << 10, 16 << 10)), (FA, None, (24 << 10, 40 << 10))):
            regions = tuple(KvCacheRegion(base=0x1000 * (gid + 1) + i, size=n, stride=n, num_slots=8,
                                          buffers=(KvCacheBufferRef(layer_id=gid, role="key"), ))
                            for i, n in enumerate(sizes))
            groups.append(KvCacheLayerGroupLayout(layer_group_id=gid, layer_ids=(gid, ), window_size=window,
                                                  regions=regions))
        worker.register_kv_cache_layout(KvCacheLayout(tokens_per_block=TPB, groups=tuple(groups)))
        assert worker.kv_pool is w.pool and len(started) == 1 and worker.windowed_group_ids == (WIN, )
        assert worker.kv_pool_registered and w.pool.counts["pre_pool_resets"] == 2  # on the pool's stats line
        assert started[0]["device_regions"](FA, 2) == [(0x2000 + 2 * (24 << 10), 24 << 10),
                                                        (0x2001 + 2 * (40 << 10), 40 << 10)]
        assert started[0]["max_num_tokens"] == 8192  # (the engine's: FA write-ahead's default covers one pass)
        with pytest.raises(RuntimeError, match="existence probe"):
            worker._probe(["k"])
        with pytest.raises(RuntimeError, match="store load"):
            worker._load_pages([], None, 0)
        with pytest.raises(RuntimeError, match="store put"):
            worker._put([])
        # a parked request's load: the bind is queued by the leader, the loader thread takes its answer
        hashes = hashes_of(list(range(8 * TPB + 1)))
        data = w.store(hashes, 6)
        w.pool.lookup_ahead(1, None, hashes, 7)
        w.pump()
        w.pool.bind(1, 0, 6, {})
        transfers = request_transfers(1, [(hashes[b], FA, b) for b in range(6)])
        worker._queue_async_load(SimpleNamespace(reservation_id=9, transfers=transfers, is_async=True), None)
        deadline = time.monotonic() + 10
        finished = []
        while not finished and time.monotonic() < deadline:
            w.pump()
            finished = worker.get_finished_prefix_loads()
            time.sleep(0.01)
        assert finished == [9] and worker.get_failed_prefix_loads() == []
        assert all(w.device.read(FA, b) == data[(FA, b)] for b in range(6))
    finally:
        if worker is not None:
            worker.shutdown()
        w.close()


def test_with_the_pool_off_the_worker_still_makes_its_store_client(store_config, monkeypatch):
    opened = []
    store = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(worker_module, "_open_store", lambda _c: (opened.append(1), (store, "h"))[1])
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda *_a, **_k: None)
    worker = MooncakeStoreConnectorWorker(llm_args())
    try:
        assert opened == [1] and worker.kv_pool is None and worker._kv_pool_mode is None
    finally:
        worker.shutdown()


# ---------------------------------------------------------------------------------------------------------------
# the V2 scheduler's gate (scheduler_v2.py)


def v2_scheduler(pending_ids, attention_dp=True, allocated=()):
    import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

    s = object.__new__(sv2.KVCacheV2Scheduler)
    s._context_init_state_value = LlmRequestState.CONTEXT_INIT.value
    s._kv_pool_deferred = 0
    asked = []

    def pool_pending_answers(requests):
        asked.append([r.request_id for r in requests])
        return [r for r in requests if r.request_id in pending_ids]

    connector = SimpleNamespace(enable_attention_dp=attention_dp,
                                scheduler=SimpleNamespace(pool_pending_answers=pool_pending_answers))
    s.kv_cache_manager = SimpleNamespace(kv_connector_manager=connector, kv_cache_map={i: 0 for i in allocated})
    return s, asked


def v2_request(request_id, state=LlmRequestState.CONTEXT_INIT, first=True, dummy=False):
    return SimpleNamespace(request_id=request_id, py_request_id=request_id, state_value=state.value,
                           is_first_context_chunk=first, is_dummy=dummy)


def test_the_v2_gate_leaves_unanswered_first_chunks_out_of_the_pass():
    s, asked = v2_scheduler({2, 4})
    reqs = [v2_request(1), v2_request(2), v2_request(3, first=False), v2_request(4), v2_request(5),
            v2_request(6, state=LlmRequestState.GENERATION_IN_PROGRESS), v2_request(7, dummy=True)]
    out = s._without_pending_pool_answers(reqs)
    assert [r.request_id for r in out] == [1, 3, 5, 6, 7] and s._kv_pool_deferred == 2
    assert asked == [[1, 2, 4, 5]]  # first chunks only, without an allocation, no dummies
    s, asked = v2_scheduler({2}, allocated=(2, ))
    assert [r.request_id for r in s._without_pending_pool_answers(reqs[:3])] == [1, 2, 3]  # 2 holds its pages
    s, asked = v2_scheduler({2}, attention_dp=False)
    assert s._without_pending_pool_answers(reqs) is reqs and asked == []  # per-rank only under attention DP


def test_the_v2_gate_is_off_unless_the_pool_is_on():
    import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

    source = open(sv2.__file__).read()
    assert 'self._kv_pool_gate = os.environ.get("TRTLLM_KV_POOL", "off").strip() not in ("", "off")' in source
    assert 'if getattr(self, "_kv_pool_gate", False):\n            active_requests = ' in source


# ---------------------------------------------------------------------------------------------------------------
# the production wiring (ctx_side.start_ctx_pool), with the mover link, the directory client and the copy engine
# stood in for


def test_start_ctx_pool_attaches_says_hello_and_registers_the_pool(monkeypatch, mooncake_use):
    import torch
    from dataplane_fakes import FakeCuMemDriver

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
        KvCacheBufferRef, KvCacheLayerGroupLayout, KvCacheLayout, KvCacheRegion)
    from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km
    from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr

    w = World()
    pool = None
    try:
        monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
        monkeypatch.setenv("TRTLLM_KV_POOL_DIRECTORY", "/run/kvpool/directory.addr")
        monkeypatch.setenv(kc.MOVER_SOCKET_ENV, "/run/kvpool/mover.sock")
        attached = []

        class Link:
            def __init__(self, path, *, fingerprint, rank, role):
                attached.append((path, fingerprint, rank, role))
                self.machine = "m0"
                self.export = w.m0.export()  # what the mover hands an engine at attach (no carve-out in it)

            def import_arena(self, device=None):
                return w.m0

            def post(self, header, payload=b"", on_result=None, timeout=5.0):
                return w.mover.post(header, payload, on_result, timeout)

        connected = []
        real_connect = kc.DirectoryLink.connect.__func__

        def connect(cls, address, *, machine, timeout_s=1.0, connect=None, **hello):
            def client(address, role, machine, on_message, **hello):  # client.connect: one hello, these fields
                connected.append((address, role, machine, dict(hello)))
                return InProcClient(w, "ctx1", role, machine, on_message, **hello)

            return real_connect(cls, address, machine=machine, timeout_s=timeout_s, connect=client, **hello)

        monkeypatch.setattr(km, "MoverLink", Link)
        monkeypatch.setattr(kc.DirectoryLink, "connect", classmethod(connect))
        monkeypatch.setattr(kr, "BatchCopier", lambda stream, **kw: SimpleNamespace(stream=stream, kw=kw))
        # this rank's GPU (device 0, the only one it sees) on node 0, as its machine's export says (remote.check_slot)
        gpus, numa_of = [1], {}
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus[0])
        monkeypatch.setattr(kr, "CuMemDriver", lambda: FakeCuMemDriver(numa_of=numa_of))
        groups = []
        e4m3, bf16 = torch.float8_e4m3fn, torch.bfloat16
        for gid, window, regions in ((WIN, WINDOW_TOKENS, ((48 << 10, e4m3), (16 << 10, bf16))),
                                     (FA, None, ((24 << 10, e4m3), (40 << 10, e4m3)))):
            groups.append(KvCacheLayerGroupLayout(
                layer_group_id=gid, layer_ids=(gid, ), window_size=window,
                regions=tuple(KvCacheRegion(base=0x1000, size=n, stride=n, num_slots=8, dtype=dt,
                                            buffers=(KvCacheBufferRef(layer_id=gid, role="key"), ))
                              for n, dt in regions)))
        layout = KvCacheLayout(tokens_per_block=TPB, groups=tuple(groups), dtype=torch.float8_e4m3fn)
        monkeypatch.delenv(kc.FA_AHEAD_ENV, raising=False)
        pool = kc.start_ctx_pool(kv_layout=layout, device_regions=w.device.regions, rank=3, device_index=None,
                                 load_streams=[SimpleNamespace(cuda_stream=11), SimpleNamespace(cuda_stream=12)],
                                 save_stream=SimpleNamespace(cuda_stream=13), max_num_tokens=8192)
        assert kc.active() is pool and pool.mode == "unique" and pool.machine == "m0" and pool.rank == 3
        assert pool.tun.fa_ahead == 64  # (FA_AHEAD_ENV unset: one pass of 8192 tokens at TPB 4 = 2048 blocks)
        assert attached == [("/run/kvpool/mover.sock", pool.layout.fingerprint(), 3, "ctx")]
        (address, role, machine, hello), = connected
        assert (address, role, machine) == ("/run/kvpool/directory.addr", "ctx", "m0")
        assert hello == {"fingerprint": w.fp, "layout": km.layout_doc(pool.layout), "numa": 0, "rank": 3,
                         "name": "ctx:m0:3"}
        assert pool.layout.fingerprint() == w.fp  # the directory took the hello: the same layout
        assert [c.stream for c in pool.load_copiers] == [11, 12] and pool.save_copier.stream == 13
        # this rank's ring and check area: its slot's carve-out in its machine's export (rank_areas)
        assert pool.ring.free_grains() == RING_GRAINS and sum(r[3] for r in w.check) == CHECK_GRAINS
        assert len(pool._check_rows) == 1
        assert pool.layout.window_groups == (WIN, ) and pool.layout.fa_groups == (FA, )
        pool.close()
        pool.arenas.close()
        pool = None
        # its GPU's driver names another node than its machine's export: the rank refuses to start, before its hello
        numa_of[0] = 1
        with pytest.raises(kr.SlotMismatch, match=r"GPU 0 of the 1 .* NUMA node 0 .* node 1 \(CU_DEVICE_ATTRIBUTE"):
            kc.start_ctx_pool(kv_layout=layout, device_regions=w.device.regions, rank=3, device_index=None,
                              load_streams=[SimpleNamespace(cuda_stream=11)],
                              save_stream=SimpleNamespace(cuda_stream=13))
        assert len(connected) == 1
        numa_of.clear()
        # it sees two GPUs, its machine's export carves one context rank area: refused before it takes an area
        gpus[0] = 2
        with pytest.raises(kr.SlotMismatch, match="GPU 0 of the 2 .* carves 1 context rank areas"):
            kc.start_ctx_pool(kv_layout=layout, device_regions=w.device.regions, rank=3, device_index=None,
                              load_streams=[SimpleNamespace(cuda_stream=11)],
                              save_stream=SimpleNamespace(cuda_stream=13))
        gpus[0] = 1
        # pool-only, and this process made a Mooncake store client: a design leak, the pool does not start
        mooncake_use["store_clients"] = 1
        with pytest.raises(RuntimeError, match="pool-only .* made 1 Mooncake store client"):
            kc.start_ctx_pool(kv_layout=layout, device_regions=w.device.regions, rank=3, device_index=None,
                              load_streams=[SimpleNamespace(cuda_stream=11)],
                              save_stream=SimpleNamespace(cuda_stream=13))
        mooncake_use["store_clients"] = 0
        # its machine's mover said hello without carving the ranks' areas: the rank refuses to start
        carved, w.d.exports["m0"] = w.d.exports["m0"], dict(w.m0.export(), machine_role="ctx")
        try:
            with pytest.raises(ValueError, match="names no rank areas"):
                kc.start_ctx_pool(kv_layout=layout, device_regions=w.device.regions, rank=3, device_index=None,
                                  load_streams=[SimpleNamespace(cuda_stream=11)],
                                  save_stream=SimpleNamespace(cuda_stream=13))
        finally:
            w.d.exports["m0"] = carved
    finally:
        if pool is not None:
            pool.close()
            pool.arenas.close()
        w.close()


def test_requests_held_for_their_verdict_are_pages_on_their_way_back_to_the_deadlock_detector():
    s, _ = v2_scheduler(set())
    s._kv_pool_gate = True
    assert not s._kv_pool_holds_pages()
    held = SimpleNamespace(request_id=1, py_request_id=1, state="done")
    pool = SimpleNamespace(verdict=lambda rid: None)
    gate = kc.SendGate(lambda: pool, finished=lambda r: True, hold=lambda r: r.state, unhold=lambda r, st: None,
                       fail=lambda r, why: None)
    assert gate.admit([held]) == [] and s._kv_pool_holds_pages()
    s._kv_pool_gate = False
    assert not s._kv_pool_holds_pages()  # the pool off: the detector as before
    gate.forget(1)


def test_an_assembled_worker_answers_reoffer_with_the_pool_off():
    """A worker assembled without __init__ (as tests do) with only what the method read before."""
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._load_lock = threading.Lock()
    worker._peer_failed = set()
    assert worker.reoffer_after_failed_load(5) is False
    assert worker.kv_pool is None and worker._kv_pool_mode is None


def test_owned_blocks_a_request_computes_anyway_are_counted_by_why(store_config, monkeypatch):
    """The directory owns 12 blocks; its deepest end unit is at 8, whose blocks 4-7 are still in a generation rank's
    HBM landing too late for the bind to wait, so the reservation resumes at the end at 4: blocks 4-7 recomputed for
    the late landing (on gen: G1b's recomputed_on_gen_blocks), 8-11 for want of an end unit."""
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        request = make_request(1, tokens, urid=601)
        scheduler.pool_pending_answers([request])
        w.pump()
        st = w.pool._state(1)
        st.answer = kc.LookupAnswer(12, 4, 8, 4, 5.0, segs=((0, 4, "host"), (4, 4, "gen")), at=st.answer.at)
        assert scheduler.reserve_prefix(request, 0, 7)[0] == 4 * TPB
        stats = w.pool.stats()
        assert stats["recomputed_owned_by_reason"] == {"landing_late": 4, "no_end_unit": 4}
        assert (stats["recomputed_owned_blocks"], stats["recomputed_on_gen_blocks"]) == (8, 4)
    finally:
        w.close()


def test_t16_a_first_chunk_held_for_passes_counts_its_owned_blocks_computed_anyway_once(store_config, monkeypatch):
    """A first chunk the pass had no room for is freed between its tries (request_reset: its state goes, its lookup
    answer stays) and looked up again on each: what it recomputes of the pool's blocks is counted once for the run,
    not once per try (D 2226008: no_end_unit was 2,140 tokens a request with every held pass counted again)."""
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        request = make_request(1, tokens, urid=611)
        scheduler.pool_pending_answers([request])
        w.pump()
        st = w.pool._state(1)
        st.answer = kc.LookupAnswer(12, 4, 8, 4, 5.0, segs=((0, 4, "host"), (4, 4, "gen")), at=st.answer.at)
        for k in range(3):  # held twice (its claim freed unstarted), admitted the third time
            assert scheduler.reserve_prefix(request, 0, 7 + k)[0] == 4 * TPB
            if k < 2:
                scheduler.request_reset(request)
        stats = w.pool.stats()
        assert stats["recomputed_owned_by_reason"] == {"landing_late": 4, "no_end_unit": 4}
        assert stats["counts"]["tokens_computed_discarded"] == 0  # a claim freed before its first chunk: nothing
    finally:
        w.close()


@pytest.mark.parametrize("offered", [False, True])
def test_t16_a_restarted_requests_thrown_away_prefill_is_in_computed_discarded_and_in_its_total(
        store_config, monkeypatch, offered):
    """A request whose first run computed 8 blocks and was then reset (a bad verdict) logs a `ledger discard` line,
    counts tokens_computed_discarded(_verdict) on the pool's stats line, and its final ledger line -- the run again
    with the connector (offered) or off it (no offer: no state, reason=no_offer) -- carries computed_discarded=, so its
    ctx work is computed + computed_discarded: every context token it computed, the thrown-away ones included."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module

    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        request = make_request(1, tokens, urid=701)
        scheduler.pool_pending_answers([request])
        w.pump()
        scheduler.reserve_prefix(request, 0, 7)
        scheduler._requests[1].resume_tokens = 0  # its first chunk started at 0 (build_connector_meta's mark)
        request.context_current_position = 8 * TPB  # its prefill had got 8 blocks far
        request.py_reset_cause = "verdict"
        lines = []
        monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
        scheduler.request_reset(request)
        (line,) = [m for m in lines if "ledger discard" in m]
        fields = dict(part.split("=", 1) for part in line.split(": ", 1)[1].split() if "=" in part)
        assert (fields["computed_discarded"], fields["cause"], fields["resume"]) == (str(8 * TPB), "verdict", "0")
        counts = w.pool.counts
        assert counts["tokens_computed_discarded"] == 8 * TPB and counts["tokens_computed_discarded_verdict"] == 8 * TPB
        request.py_reset_cause, request.context_current_position = None, 0
        if offered:  # the run again with the connector: a fresh lookup and a state, its first chunk at 0 again
            w.pump()
            scheduler.pool_pending_answers([request])
            w.pump()
            scheduler.reserve_prefix(request, 0, 8)
            scheduler._requests[1].resume_tokens = 0
        request.state, request.context_current_position = LlmRequestState.GENERATION_COMPLETE, len(tokens)
        scheduler.request_finished(request, [])
        (line,) = [m for m in lines if "ledger req" in m]
        fields = dict(part.split("=", 1) for part in line.split(": ", 1)[1].split() if "=" in part)
        assert fields["reason"] != "no_offer" if offered else fields["reason"] == "no_offer"
        assert fields["computed"] == str(len(tokens))  # this run: the whole prompt from 0
        assert (fields["computed_discarded"], fields["discard_causes"]) == (str(8 * TPB), f"verdict:{8 * TPB}")
        assert int(fields["computed"]) + int(fields["computed_discarded"]) == len(tokens) + 8 * TPB
    finally:
        w.close()


def test_t16_a_preempted_request_s_partial_prefill_is_a_discard_not_a_ledger_line(store_config, monkeypatch):
    """KVCMv2's preempt_request (KV pressure) calls request_finished while the request is still mid-prefill
    (CONTEXT_INIT): that is no finish -- its 6 blocks computed are a `ledger discard` (cause paused), not a ledger line
    claiming its whole prompt; the re-prefill's run finishes with computed_discarded= on its line."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module

    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        request = make_request(1, tokens, urid=703)
        scheduler.pool_pending_answers([request])
        w.pump()
        scheduler.reserve_prefix(request, 0, 7)
        scheduler._requests[1].resume_tokens = 0
        request.context_current_position = 6 * TPB  # preempted mid-prefill (state CONTEXT_INIT)
        lines = []
        monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
        scheduler.request_finished(request, [])
        assert not [m for m in lines if "ledger req" in m]
        (line,) = [m for m in lines if "ledger discard" in m]
        assert " computed_discarded=%d cause=paused " % (6 * TPB) in line
        assert w.pool.counts["tokens_computed_discarded_paused"] == 6 * TPB
        scheduler.request_reset(request)  # the executor's teardown after the preemption: nothing more to discard
        assert len([m for m in lines if "ledger discard" in m]) == 1
        request.context_current_position = 0  # the re-prefill from its prompt
        scheduler.pool_pending_answers([request])
        w.pump()
        scheduler.reserve_prefix(request, 0, 8)
        scheduler._requests[1].resume_tokens = 0
        request.state, request.context_current_position = LlmRequestState.GENERATION_COMPLETE, len(tokens)
        scheduler.request_finished(request, [])
        (line,) = [m for m in lines if "ledger req" in m]
        fields = dict(part.split("=", 1) for part in line.split(": ", 1)[1].split() if "=" in part)
        assert (fields["computed"], fields["computed_discarded"]) == (str(len(tokens)), str(6 * TPB))
        assert fields["discard_causes"] == f"paused:{6 * TPB}"
    finally:
        w.close()


def test_t16_an_in_pass_failure_counts_the_chunk_its_failed_pass_computed(store_config, monkeypatch):
    """A pass that computed and was reset before its update and copy-on-save (an in-pass load's failure: the update
    keeps the cursor at the failed chunk's start) discards that chunk too: cursor 4 blocks + its 3-block chunk."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module

    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        request = make_request(1, list(range(13 * TPB + 2)), urid=702)
        scheduler.pool_pending_answers([request])
        w.pump()
        scheduler.reserve_prefix(request, 0, 7)
        scheduler._requests[1].resume_tokens = 0
        request.context_current_position, request.context_chunk_size = 4 * TPB, 3 * TPB
        request.py_reset_cause = "in_pass"
        lines = []
        monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
        scheduler.request_reset(request)
        (line,) = [m for m in lines if "ledger discard" in m]
        assert " computed_discarded=%d cause=in_pass " % (7 * TPB) in line
        assert w.pool.counts["tokens_computed_discarded_in_pass"] == 7 * TPB
    finally:
        w.close()


def test_t17_the_leader_tells_the_pool_the_blocks_a_commit_rebased_after_its_books_named_their_page(
        store_config, monkeypatch):
    """The pool's books name a block's page at its load (the first pass's view of the prefix) or its save; the next
    view -- a later pass's, or the final pages at request_finished -- in which a booked full-attention block sits on
    another page shows a commit's rebase onto the rank's own reuse tree (another byte version): the leader tells the
    pool (note_rebased), each booked block checked once after the commit that could rebase it, the window groups
    never."""
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        request = make_request(1, tokens, urid=801)
        scheduler.pool_pending_answers([request])
        w.pump()
        scheduler.reserve_prefix(request, 0, 7)

        def view(fa, win=None):
            current = [None, None]
            current[FA], current[WIN] = list(fa), list(win if win is not None else range(50, 64))
            return current

        def a_pass(current, position, chunk):
            request.context_current_position, request.context_chunk_size = position, chunk
            scheduler.build_connector_meta(SchedulerOutput(new_requests=[RequestData(
                request_id=1, new_tokens=tokens, new_block_ids=[], computed_position=position,
                num_scheduled_tokens=chunk, current_block_ids_by_layer_group=current)]))

        pages = list(range(14))
        a_pass(view(pages), 4 * TPB, 4 * TPB)  # its first pass: blocks 0-3 are its prefix as loaded
        assert w.pool._state(1).rebased == set()
        moved = list(pages)
        moved[2] = 40  # a commit put block 2 on another page; the window group's pages move as they always do
        a_pass(view(moved, range(70, 84)), 8 * TPB, 4 * TPB)
        assert w.pool._state(1).rebased == {2}
        moved[9] = 41  # the last commit: block 9, which the second pass ([8, 12)) saved, rebased too
        request.state = LlmRequestState.GENERATION_COMPLETE
        scheduler.request_finished_by_layer_group(request, view(moved))  # the final pages
        assert w.pool._state(1).rebased == {2, 9}
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the reference arm (TRTLLM_KV_POOL_REFERENCE): the store written through, every pool load compared with it


def test_the_reference_arm_opens_the_store_at_its_share_and_writes_every_pass_through_it(store_config, monkeypatch):
    import torch

    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    monkeypatch.setenv("TRTLLM_KV_POOL_REFERENCE", "1")
    monkeypatch.setenv("TRTLLM_KV_POOL_REF_SPLIT", "0.5")
    monkeypatch.setenv(worker_module.LOAD_THREADS_ENV, "1")
    opened = []
    store = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(worker_module, "_open_store", lambda config: (opened.append(config), (store, "h"))[1])
    monkeypatch.setattr(worker_module, "record_segment", lambda *a, **k: None)
    worker = MooncakeStoreConnectorWorker(llm_args(attention_dp=True))
    try:
        assert worker._reference_arm and worker._store is store and worker._breaker is None
        full = worker._config.global_segment_size
        assert len(opened) == 1 and opened[0].global_segment_size == full // 2  # half the store, half the arena
        order = []
        worker.kv_pool = SimpleNamespace()

        class StoreSide(Exception):
            pass

        def resolve(saves):
            order.append("store")
            raise StoreSide  # the store's copy-on-save starts here (its ring is not registered in this test)

        monkeypatch.setattr(worker, "_snapshot_to_pool", lambda saves, stream: order.append("pool"))
        monkeypatch.setattr(worker, "_resolve", resolve)
        with pytest.raises(StoreSide):
            worker._snapshot_and_queue([], torch.cuda.current_stream() if torch.cuda.is_available() else None, [])
        assert order == ["pool", "store"]  # the pool's copy-on-save, then the store's
        monkeypatch.setenv("TRTLLM_KV_POOL_REFERENCE", "0")
        assert not worker_module.kv_pool_reference()
    finally:
        worker.kv_pool = None
        worker.shutdown()


def test_the_reference_arm_compares_every_loaded_page_with_the_stores_copy(monkeypatch):
    """Three pages a pool load brought: one the store holds the same, one it holds one byte off, one it does not
    hold (evicted at its share): compared 2, bad 1, missing 1, on the pool's counts."""
    import ctypes

    pages = [bytes([b]) * 64 for b in (1, 2, 3)]
    device = [ctypes.create_string_buffer(p, 64) for p in pages]
    stored = {"k0": pages[0], "k1": pages[1][:-1] + b"\x00"}
    slots = [ctypes.create_string_buffer(64) for _ in range(3)]
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._batch_size = 8
    worker._resolve = lambda transfers: (["k0", "k1", "k2"], [[ctypes.addressof(d)] for d in device], [[64]] * 3, 3)
    worker._async_load_stagings = [SimpleNamespace(num_slots=3, reserve=lambda n: None,
                                                   slot_address=lambda i: ctypes.addressof(slots[i]))]

    def get(keys, addresses, sizes):
        out = []
        for key, (address, ), (n, ) in zip(keys, addresses, sizes):
            if key not in stored:
                out.append(-704)
                continue
            ctypes.memmove(address, stored[key], n)
            out.append(n)
        return out

    worker._store = SimpleNamespace(batch_get_into_multi_buffers=get)
    noted = []
    worker.kv_pool = SimpleNamespace(note_reference=lambda *a: noted.append(a))
    monkeypatch.setattr(worker_module, "_device_bytes",
                        lambda address, size: SimpleNamespace(numpy=lambda: np_bytes(address, size)))
    worker._reference_compare(SimpleNamespace(request_id=1, pages=[]), 0)
    assert noted == [(2, 1, 1, "k1")]


class np_bytes:
    def __init__(self, address, size):
        import ctypes

        self.raw = ctypes.string_at(address, size)

    def tobytes(self):
        return self.raw


# ---------------------------------------------------------------------------------------------------------------
# the G1b readouts: the GPU pools per pool group, the requests holding KV, first chunks waiting for room


class FakeKvManager:
    """KVCacheManagerV2's two statistics calls as note_iteration makes them: pool group 0 full attention, pool group
    1 a window; `pages` {pool group: (unavailable, evictable, free)} as the next call reports them."""

    LEVEL = object()

    def __init__(self, slot_sizes=((1 << 20, 1 << 20), (1 << 19, ))):
        self.slot_sizes = slot_sizes
        self.pages = {0: (0, 0, 64), 1: (0, 0, 32)}
        self.levels = []

    def _stats_life_cycle_metadata(self):  # life cycle (= layer group) -> pool group: FA and a third in pool group 0
        return {FA: (0, None, "attention"), WIN: (1, 128, "attention"), 2: (0, None, "attention")}

    def _get_storage_statistics(self, level):
        self.levels.append(level)
        return [SimpleNamespace(unavailable=u, evictable=e, free=f, slot_sizes=list(self.slot_sizes[pg]))
                for pg, (u, e, f) in sorted(self.pages.items())]


def test_the_gpu_pool_readout_keeps_every_iterations_peak_per_pool_group(monkeypatch):
    """Per pool group (fa: 2 MiB a page, window: 0.5 MiB) the GiB of the last iteration and the peak over every
    iteration since the last line -- a one-iteration spike of a prefill chunk's window pages included -- and the
    requests holding KV; the line resets the window's peaks, never the all-time ones; the manager is only read."""
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        kv = FakeKvManager()
        for unavailable, window, holding in ((100, 40, 3), (512, 300, 9), (200, 60, 4)):  # the middle: a chunk's spike
            kv.pages = {0: (unavailable, 10, 1024 - unavailable - 10), 1: (window, 2, 512 - window - 2)}
            w.pool.note_iteration(kv, kv.LEVEL, holding)
        assert kv.levels == [kv.LEVEL] * 3
        line = w.pool.stats()["kv_pools"]
        fa, win = line["pools"]["fa"], line["pools"]["window"]
        assert (fa["unavailable_gib"], fa["evictable_gib"], fa["free_gib"]) == (0.391, 0.02, 1.59)
        assert (fa["peak_unavailable_gib"], fa["unavailable_max_gib"]) == (1.0, 1.0)
        assert (win["unavailable_gib"], win["peak_unavailable_gib"]) == (0.029, 0.146)
        assert (line["holding_kv"], line["holding_kv_peak"], line["iterations"]) == (4, 9, 3)
        t[0] += kc.REPORT_INTERVAL_S  # the next iteration writes the line and starts a new window
        kv.pages = {0: (50, 0, 974), 1: (8, 0, 504)}
        w.pool.note_iteration(kv, kv.LEVEL, 2)
        after = w.pool.stats()["kv_pools"]
        assert after["pools"]["fa"]["peak_unavailable_gib"] == 0.098 and after["holding_kv_peak"] == 2
        assert after["pools"]["fa"]["peak_unavailable_all_gib"] == 1.0 and after["holding_kv_peak_all"] == 9
        broken = SimpleNamespace(_stats_life_cycle_metadata=kv._stats_life_cycle_metadata,
                                 _get_storage_statistics=lambda level: [])
        w.pool.note_iteration(broken, kv.LEVEL, 1)  # a manager that cannot answer: counted, never raised
        assert w.pool.counts["kv_readout_errors"] == 1 and w.pool.stats()["kv_pools"]["iterations"] == 4
    finally:
        w.close()


#: The G1 readout's pattern of a context rank's stats line (m1_gates readout CTX_STATS).
CTX_STATS = re.compile(r"\[kv-pool ctx\] rank (\d+)(?: \(slot \d+\))?: (\{.*\})\s*$")


def test_the_stats_line_comes_from_every_iteration_and_once_more_at_close_even_without_a_load(monkeypatch):
    """A rank that never loads still writes its stats line: from note_iteration every REPORT_INTERVAL_S (its readout
    failing too) and a last one at close marked final -- each in the readout's pattern, with the hook timers and the
    in-pass save counters."""
    lines = []
    monkeypatch.setattr(kc, "_log", lambda level, text: lines.append(f"[kv-pool ctx] {text}"))
    t = [100.0]
    w = World(clock=lambda: t[0])
    w.save_copier._events = kr.CudaEvents(runtime=FakeCudart(w.save_stream), sleep=lambda s: None)
    try:
        kv = FakeKvManager()
        hashes = hashes_of(list(range(6 * TPB + 2)))
        w.store(hashes, 6)  # a turn that loads nothing: lookup, bind, the passes' saves, the hand-off
        w.pool.note_iteration(kv, kv.LEVEL, 1)
        assert not [line for line in lines if CTX_STATS.match(line)]  # not due yet
        t[0] += kc.REPORT_INTERVAL_S
        w.pool.note_iteration(kv, kv.LEVEL, 1)
        t[0] += kc.REPORT_INTERVAL_S
        w.pool.note_iteration(SimpleNamespace(_stats_life_cycle_metadata=dict,
                                              _get_storage_statistics=lambda level: []), kv.LEVEL, 1)
    finally:
        w.close()
    stats = [ast.literal_eval(m.group(2)) for m in map(CTX_STATS.match, lines) if m]
    assert len(stats) == 3 and [s.get("final", False) for s in stats] == [False, False, True]
    first = stats[0]
    assert first["counts"]["save_pages"] > 0 and first["save_bytes"] > 0 and first["save_pass_ms"]["n"] >= 1
    assert first["hook_ms"]["snapshot"]["n"] >= 1 and first["hook_ms"]["handoff"]["n"] == 1
    assert first["counts"]["slow_hooks"] == 0 and first["counts"]["loads"] == 0
    events = first["events"]["disable_timing"]  # the save copier's CUDA events: reused, never destroyed
    assert events["created"] >= 1 and events["destroyed"] == 0 and events["waits"] >= 1
    assert stats[1]["counts"]["kv_readout_errors"] == 1  # the failed readout still reported its line
    w.close()  # a second close writes no second final line
    assert len([line for line in lines if CTX_STATS.match(line)]) == 3


def test_a_first_chunk_held_for_full_attention_room_counts_its_stall_until_admitted():
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        pool = w.pool
        pool.note_admission([1, 2], [])
        t[0] += 2.0
        pool.note_admission([2], [1, 7])  # 1 waited 2 s; 7 was never held
        t[0] += 3.0
        pool.note_admission([3], [2])  # 2 waited 5 s
        assert pool.release(3, "cancelled") is False  # 3 ends unadmitted: not a stall that ended in admission
        pool.note_admission([], [3])
        line = pool.stats()["kv_pools"]
        assert (line["admission_stall_fa_full"], line["admission_stall_fa_full_s"]) == (2, 7.0)
        assert line["admission_stall_fa_full_p99_s"] == 5.0 and line["admission_stall_fa_full_waiting"] == 0
    finally:
        w.close()


def test_the_executor_and_the_v2_scheduler_feed_the_readouts_only_with_the_pool_on(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import GPU_LEVEL
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    seen = []
    pool = SimpleNamespace(note_iteration=lambda kv, level, holding: seen.append(("iteration", kv, level, holding)),
                           note_admission=lambda held, admitted, reasons=None: seen.append(
                               ("admission", held, admitted, reasons)))
    transfers = SimpleNamespace(requests_in_transfer=lambda: {11: None, 12: None})
    executor = SimpleNamespace(kv_cache_manager="kv", active_requests=[1, 2, 3], async_transfer_manager=transfers)
    monkeypatch.setattr(kc, "_ACTIVE", pool)
    monkeypatch.setenv("TRTLLM_KV_POOL", "off")
    py_executor.PyExecutor._kv_pool_note_iteration(executor)
    assert seen == [] and executor._kv_pool_readout is False  # decided once: off
    executor = SimpleNamespace(kv_cache_manager="kv", active_requests=[1, 2, 3], async_transfer_manager=transfers)
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    py_executor.PyExecutor._kv_pool_note_iteration(executor)
    assert seen == [("iteration", "kv", GPU_LEVEL, 5)]  # 3 active + 2 in transfer
    KVCacheV2Scheduler._kv_pool_note_admission({4: "page_refused", 5: "started_bound", 6: "page_refused"},
                                               [SimpleNamespace(py_request_id=9)])
    assert seen[-1] == ("admission", [4, 6], [9], {4: "page_refused", 5: "started_bound", 6: "page_refused"})
    monkeypatch.setattr(kc, "_ACTIVE", None)
    py_executor.PyExecutor._kv_pool_note_iteration(executor)
    KVCacheV2Scheduler._kv_pool_note_admission({4: "page_refused"}, [])
    assert len(seen) == 2  # no context pool in this process: nothing
    import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2

    assert 'if getattr(self, "_kv_pool_gate", False):\n            self._kv_pool_note_admission(' in open(
        sv2.__file__).read()


def test_the_executor_calls_the_pool_in_the_gap_after_a_launch_only_with_the_pool_on(monkeypatch):
    """PyExecutor._kv_pool_after_launch: the context pool's gap hook (increment 2's tree sample), decided once per
    executor; nothing with the pool off or without a context pool; called right after the overlap loop's deferred
    closes and right after the other loop's _forward_step -- past the launch, never inside a step."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import GPU_LEVEL

    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    seen = []
    monkeypatch.setattr(kc, "_ACTIVE", SimpleNamespace(after_launch=lambda kv, level: seen.append((kv, level))))
    monkeypatch.setenv("TRTLLM_KV_POOL", "off")
    executor = SimpleNamespace(kv_cache_manager="kv")
    py_executor.PyExecutor._kv_pool_after_launch(executor)
    assert seen == [] and executor._kv_pool_gap is False  # decided once: off
    executor = SimpleNamespace(kv_cache_manager="kv")
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    py_executor.PyExecutor._kv_pool_after_launch(executor)
    assert seen == [("kv", GPU_LEVEL)]
    monkeypatch.setattr(kc, "_ACTIVE", None)
    py_executor.PyExecutor._kv_pool_after_launch(executor)
    assert len(seen) == 1  # no context pool in this process: nothing
    src = open(py_executor.__file__).read()
    assert src.count("self._kv_pool_after_launch()") == 2
    assert "self.kv_cache_manager.flush_deferred_closes()\n                self._kv_pool_after_launch()" in src
    assert "batch_outputs = self._forward_step(scheduled_batch)\n                        self._kv_pool_after_launch()" in src


def test_the_reference_arm_saves_a_pass_through_the_store_and_compares_a_load_with_its_copy(monkeypatch, tmp_path):
    """kv_pool_reference_check on CPU (CUDA's streams, events, batch copy and device reads stood in for; the GPU
    smoke runs the same flow on GPU 0): the store's save side registered next to the pool, one pass copied into the
    ring and put by a save thread, then a load compared with the store's copy -- clean, one bit off, one page the
    store no longer holds."""
    import kv_pool_reference_check as ref

    seen = ref.run("cpu", monkeypatch, tmp_path, cuda_fakes=True)
    assert seen["save_threads"] >= 1 and seen["load_threads"] == 1 and len(seen["started"]) == 1
    assert len(seen["registered"]) == 3  # the load staging, the loader's staging, the copy-on-save ring
    assert seen["pool"].snapshots == [[0, 1, 2, 3, 4, 5, 8, 9, 10, 11]] and seen["puts"] == 10
    assert seen["clean"] == (10, 0, 0, None)
    assert seen["flipped"] == (10, 1, 0, seen["flipped_key"])
    assert seen["missing"] == (9, 1, 1, seen["flipped_key"])
    assert seen["pool_closed"] and seen["store_closed"]
