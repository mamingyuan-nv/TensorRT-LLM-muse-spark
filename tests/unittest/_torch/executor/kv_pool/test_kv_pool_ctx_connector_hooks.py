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

- the Mooncake store connector's leader (scheduler.py): the V2 scheduler's gate queues each request's directory
  lookup and defers it while unanswered; the reservation takes the directory's answer (full-attention blocks owned
  from block 0, a window only at a complete window end, rewinding as mainline does -- checked against the worker's
  own `_find_prefix_hit` over random stored sets); the confirmed load is bound; saves skip what the pool owns; the
  superseded window is the directory's to retire; `request_reset` gives back what the request held, with its path;
- the worker (worker.py): no Mooncake client, the pool's loader threads, no probe, no staged load, no put;
- the V2 scheduler's gate (scheduler_v2.py) leaves deferred first chunks out of the pass;
- the production wiring (ctx_side.start_ctx_pool) with the mover link, directory client and copy engine stood in
  for. The coordinator's and transfer.py's hooks: test_kv_pool_ctx_disagg_hooks.py.
Every hook is inert with the switch off: each section has its off case (the mainline suites are the rest)."""

__extra_import_path__ = ["."]

import random
import threading
import time
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, TPB, WIN, WINDOW_TOKENS, World, page_data, request_transfers  # noqa: E402
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (  # noqa: E402
    PrefixLoad,
    RequestData,
    SchedulerOutput,
)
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
        enable_attention_dp=attention_dp,
        kv_connector_config=SimpleNamespace(connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)))


def make_request(request_id, tokens, urid=None, **fields):
    request = SimpleNamespace(
        request_id=request_id, py_request_id=request_id, cache_salt=None, lora_task_id=None, multimodal_hashes=None,
        multimodal_positions=None, multimodal_lengths=None, get_tokens=lambda _beam=0, t=tuple(tokens): list(t),
        py_disaggregated_params=SimpleNamespace(disagg_request_id=urid), is_context_init_state=True,
        is_last_context_chunk=False, context_current_position=0, context_chunk_size=None,
        state=LlmRequestState.CONTEXT_INIT, is_finished_due_to_cancellation=False, py_kv_transfer_timed_out=False)
    request.__dict__.update(fields)
    return request


def hashes_of(tokens):
    return list(BlockHashChain(TPB).extend(tokens))


def pool_world(monkeypatch, mode="unique", **kw):
    monkeypatch.setenv("TRTLLM_KV_POOL", mode)
    return World(mode=mode, **kw)


def store(w, hashes, fa_blocks, window, seed=1):
    data = {}
    for b in range(fa_blocks):
        data[(FA, b)] = page_data(FA, seed * 1000 + b)
        w.directory.put(FA, hashes[b], data[(FA, b)])
    for b in window:
        data[(WIN, b)] = page_data(WIN, seed * 1000 + 500 + b)
        w.directory.put(WIN, hashes[b], data[(WIN, b)])
    return data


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
        data = store(w, hashes, 10, (6, 7, 8, 9))  # FA [0, 10) and the window of the end at block 10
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
        bind = w.directory.ops("bind")[0]
        assert (bind["first"], bind["end"], bind["windows"], bind["urid"]) == (0, 10, {str(WIN): [6, 7, 8, 9]}, 501)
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
        signed = {(h["meta"]["kind"], b) for h, op, f, _p in w.mover.results if op in ("sig", "win_landed")
                  for b in h["meta"]["blocks"] if f["ok"]}
        assert signed == {("fa", 10), ("fa", 11), ("fa", 12), ("window", 9), ("window", 10), ("window", 11),
                          ("window", 12)}
        meta = [h["meta"] for h, op, _f, _p in w.mover.results if op == "win_landed"][0]
        assert (meta["end"], meta["resume"]) == (13, 10)
        assert not scheduler.request_finished(request, [])  # nothing pinned for a save
        assert w.pool.handoff(1, [("gen0", 1, 501)])
        scheduler.request_reset(request)
        w.pump()
        assert w.directory.handoffs and not [f for f in w.directory.ops("load_done") if f["final"]]
        assert worker.probes == [] and w.pool.counts["admit_unanswered"] == 0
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


def test_a_directory_that_does_not_answer_defers_the_request_and_never_offers_a_miss(store_config, monkeypatch):
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        store(w, hashes_of(tokens), 10, (6, 7, 8, 9))
        request = make_request(1, tokens)
        w.directory.lookup_status = "unknown"
        for _ in range(4):
            assert scheduler.pool_pending_answers([request]) == [request]
            w.pump()
            time.sleep(0.05)  # past the retry delay
        assert w.pool.answer(1) is None and w.pool.counts["lookup_unknown"] >= 2
        assert scheduler.estimate_prefix_tokens(request, 0) == 0  # an estimate only, nothing decided
        w.directory.lookup_status = "ok"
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
    w = pool_world(monkeypatch)
    try:
        w.directory.move = True
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        hashes = hashes_of(tokens)
        store(w, hashes, 10, (6, 7, 8, 9))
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
        assert w.directory.held()  # the moved segments stay pinned to the hand-off (M1)
        scheduler.request_reset(request)
        w.pump()
        finals = [f for f in w.directory.ops("load_done") if f["final"]]
        assert [f["reason"] for f in finals] == [reason] and w.directory.held() == {} and not w.directory.lost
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
        store(w, hashes, 10, (6, 7, 8, 9))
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
        assert [f["reason"] for f in w.directory.ops("load_done") if f["final"]] == ["restart"]
        assert w.directory.held() == {} and w.pool.answer(1) is not None
        assert scheduler.pool_pending_answers([request]) == [] and len(w.directory.ops("lookup")) == 1
        assert scheduler.reserve_prefix(request, 0, 8)[0] == 10 * TPB
        load = PrefixLoad(8, 1, 0, 10 * TPB, True, [windows, list(range(14))], tokens, None)
        scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
        w.pump()
        pages = [(FA, hashes[b], b) for b in range(10)] + [(WIN, hashes[b], 30 + b) for b in range(6, 10)]
        assert w.pool.load(1, pages, w.load_copier).ok
        assert w.pool.handoff(1, [("gen0", 1, 501)])
        w.pump()
        assert [h["bind"] for h in w.directory.handoffs] == [2] and not w.directory.void_handoffs
    finally:
        w.close()


def test_the_pool_window_rule_is_the_workers_over_random_stored_sets():
    """resume_point (the directory's answer) against MooncakeStoreConnectorWorker._find_prefix_hit (the store's
    probes) on the same stored windows: same hit, outcome, full-attention end and end window; the pool's
    present-from never later than the worker's (it knows every stored block, the worker only those it probed)."""
    rng = random.Random(7)
    for case in range(600):
        sinks, first = rng.choice((0, 1)), rng.choice((0, 0, 2, 3))
        fa_hit, rewind, fallback = rng.randrange(0, 24), rng.choice((0, 4, 8, 16, 40)), rng.random() < 0.7
        end = first + fa_hit
        stored = frozenset(b for b in range(end + 2) if rng.random() < rng.choice((0.3, 0.8, 0.95)))
        worker = object.__new__(MooncakeStoreConnectorWorker)
        worker._addressing = SimpleNamespace(tokens_per_block=TPB)
        worker._life_cycles = {WIN: None}
        worker._peer_namespaces = {FA: ("ns", ), WIN: ("ns", )}
        worker._window_fallback = fallback
        worker.sink_blocks = lambda g, s=sinks: s if g == WIN else 0
        worker.stale_blocks = lambda g, h, s=sinks: stale_blocks(s, g, h)
        worker._count_leading = lambda hashes, groups, n=fa_hit: n
        worker._probe_window_blocks = lambda hashes, lo, by_group, st=stored: {
            g: {b for b in blocks if b in st} for g, blocks in by_group.items()}
        hit, outcome, fa_end, end_window = worker._find_prefix_hit([b"h"] * (fa_hit + 3), first, rewind)
        got = kc.resume_point(first, fa_hit, {WIN: stored}, sink_blocks=worker.sink_blocks,
                              stale_end=lambda g, h, s=sinks: stale_blocks(s, g, h)[1], tokens_per_block=TPB,
                              rewind_tokens=rewind, fallback=fallback)
        assert (got[0], got[2], got[3], got[4]) == (hit.blocks, outcome, fa_end, end_window), case
        if hit.blocks:
            assert got[1][WIN] <= hit.window_present_from[WIN], case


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
        assert started[0]["device_regions"](FA, 2) == [(0x2000 + 2 * (24 << 10), 24 << 10),
                                                        (0x2001 + 2 * (40 << 10), 40 << 10)]
        with pytest.raises(RuntimeError, match="existence probe"):
            worker._probe(["k"])
        with pytest.raises(RuntimeError, match="store load"):
            worker._load_pages([], None, 0)
        with pytest.raises(RuntimeError, match="store put"):
            worker._put([])
        # a parked request's load: the bind is queued by the leader, the loader thread takes its answer
        hashes, data = w.store_chain(1, 6)
        w.pool.lookup_ahead(1, None, hashes)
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


def test_start_ctx_pool_attaches_says_hello_and_registers_the_pool(monkeypatch):
    import torch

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

            def import_arena(self, device=None):
                return w.m0

            def post(self, header, payload=b"", on_result=None, timeout=5.0):
                return w.mover.post(header, payload, on_result, timeout)

        connected = []

        def connect(address, *, role, machine, on_message):
            connected.append((address, role, machine))
            return w.directory

        monkeypatch.setattr(km, "MoverLink", Link)
        monkeypatch.setattr(kc.DirectoryLink, "connect", classmethod(
            lambda cls, address, *, machine, timeout_s=1.0, connect_fn=None: cls(connect(
                address, role="ctx", machine=machine, on_message=None), timeout_s=timeout_s)))
        monkeypatch.setattr(kr, "BatchCopier", lambda stream, **kw: SimpleNamespace(stream=stream, kw=kw))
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
        pool = kc.start_ctx_pool(kv_layout=layout, device_regions=w.device.regions, rank=3, device_index=None,
                                 load_streams=[SimpleNamespace(cuda_stream=11), SimpleNamespace(cuda_stream=12)],
                                 save_stream=SimpleNamespace(cuda_stream=13))
        assert kc.active() is pool and pool.mode == "unique" and pool.machine == "m0" and pool.rank == 3
        assert attached == [("/run/kvpool/mover.sock", pool.layout.fingerprint(), 3, "ctx")]
        assert connected == [("/run/kvpool/directory.addr", "ctx", "m0")]
        hello = w.directory.ops("hello")[0]
        assert hello["fingerprint"] == pool.layout.fingerprint() and hello["role"] == "ctx" and hello["rank"] == 3
        assert [c.stream for c in pool.load_copiers] == [11, 12] and pool.save_copier.stream == 13
        assert pool.ring.free_grains() == 4 and pool.lease.free_grains() == 20 and len(pool._check_rows) == 1
        assert pool.layout.window_groups == (WIN, ) and pool.layout.fa_groups == (FA, )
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
