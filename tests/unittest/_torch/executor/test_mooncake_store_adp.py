# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""mooncake-store under attention data parallelism (s8mc; e2e_agentx/DEP_MOONCAKE_DESIGN.md).

Covers what the PR's single-process suite cannot: owner-local manager behaviour
(no collective on the request path, local completion, dummies), rank-independent
keys shared across ranks and servers, byte-exact save -> pool -> load across
ranks through the real host staging path (CUDA), the endpoint GC, the
connector-aware admission estimate and the cold-page-codec guard line.
"""

import contextlib
import ctypes
import json
import os
import time
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc_module
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    KvCacheConnectorScheduler,
    KvCacheConnectorWorker,
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageRemoval,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
    PrefixHit,
    layout_digest,
)

TOKENS_PER_BLOCK = 4
WINDOW = 2 * TOKENS_PER_BLOCK


# ---- fakes ----


class ByteStore:
    """A pool that keeps the bytes: put copies out of host buffers, get copies back in."""

    def __init__(self):
        self.data = {}
        self.registered = []
        self.workers = []
        self.removed = []
        self.leased = set()

    @property
    def objects(self):
        return self.data.keys()

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return 0

    def batch_is_exist(self, keys):
        return [1 if key in self.data else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        out = []
        for key, addrs, szs in zip(keys, addresses, sizes):
            if key in self.data:
                out.append(-1)  # OBJECT_ALREADY_EXISTS
                continue
            self.data[key] = b"".join(ctypes.string_at(int(a), int(n)) for a, n in zip(addrs, szs))
            out.append(sum(szs))
        return out

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        out = []
        for key, addrs, szs in zip(keys, addresses, sizes):
            blob = self.data.get(key)
            if blob is None or len(blob) != sum(szs):
                out.append(-1)
                continue
            offset = 0
            for a, n in zip(addrs, szs):
                ctypes.memmove(int(a), blob[offset : offset + int(n)], int(n))
                offset += int(n)
            out.append(sum(szs))
        return out

    def remove(self, key):
        if key in self.leased:
            return -706  # OBJECT_HAS_LEASE
        if self.data.pop(key, None) is None:
            return -704  # OBJECT_NOT_FOUND
        self.removed.append(key)
        return 0

    def close(self):
        pass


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


@pytest.fixture
def byte_store(monkeypatch):
    store = ByteStore()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _config, **_kwargs: None)
    yield store
    for worker in store.workers:
        worker.shutdown()
    worker_module._LOCAL_WORKER = None
    worker_module._LOCAL_WORKER_READY.clear()


def make_llm_args(*, attention_dp=True, compression=None):
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TOKENS_PER_BLOCK),
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=attention_dp,
        kv_cache_compression_config=compression,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )


@contextlib.contextmanager
def make_worker(store, monkeypatch, *, rank, world=8, layout=None, **llm_kwargs):
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: rank)
    monkeypatch.setattr(worker_module, "mpi_world_size", lambda: world)
    worker = MooncakeStoreConnectorWorker(make_llm_args(**llm_kwargs))
    store.workers.append(worker)
    if layout is not None:
        worker.register_kv_cache_layout(layout)
    try:
        yield worker
    finally:
        worker.shutdown()


def fake_layout(*, num_slots=16, window=None):
    """Fake addresses (no device): for key and lookup tests only."""
    full = KvCacheLayerGroupLayout(
        layer_group_id=0,
        layer_ids=(0,),
        window_size=None,
        regions=(
            KvCacheRegion(
                base=0x1000,
                size=64,
                stride=64,
                num_slots=num_slots,
                buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
            ),
        ),
    )
    groups = [full]
    if window:
        groups.append(
            KvCacheLayerGroupLayout(
                layer_group_id=1,
                layer_ids=(1,),
                window_size=window,
                regions=(
                    KvCacheRegion(
                        base=0x100000,
                        size=128,
                        stride=128,
                        num_slots=num_slots,
                        buffers=(KvCacheBufferRef(layer_id=1, role="key"),),
                    ),
                ),
            )
        )
    return KvCacheLayout(tokens_per_block=TOKENS_PER_BLOCK, groups=tuple(groups))


# ---- keys: rank-independent under attention DP ----


def test_attention_dp_keys_name_no_rank_and_carry_the_layout(store_config, byte_store, monkeypatch):
    layout = fake_layout(window=WINDOW)
    with make_worker(byte_store, monkeypatch, rank=3, layout=layout) as rank3:
        with make_worker(byte_store, monkeypatch, rank=5, layout=layout) as rank5:
            for group in (0, 1):
                assert rank3._namespaces[group].prefix == rank5._namespaces[group].prefix
                assert "/w1r0/" in rank3._namespaces[group].prefix
                assert f"~L{layout_digest(layout)}" in rank3._namespaces[group].prefix
                # One namespace per group: a lookup asks about one shard only.
                assert len(rank3._peer_namespaces[group]) == 1


def test_tensor_parallel_keys_are_unchanged(store_config, byte_store, monkeypatch):
    with make_worker(
        byte_store, monkeypatch, rank=5, attention_dp=False, layout=fake_layout()
    ) as worker:
        prefix = worker._namespaces[0].prefix
        assert "/w8r5/" in prefix and "~L" not in prefix
        assert len(worker._peer_namespaces[0]) == 8


def test_layout_digest_changes_with_any_page_format_field():
    base = fake_layout(window=WINDOW)
    other_window = fake_layout(window=2 * WINDOW)
    other_tpb = KvCacheLayout(tokens_per_block=8, groups=base.groups)
    digests = {layout_digest(base), layout_digest(other_window), layout_digest(other_tpb)}
    assert len(digests) == 3
    assert layout_digest(base) == layout_digest(fake_layout(window=WINDOW))


def test_a_page_saved_on_one_rank_is_found_by_another_and_by_another_server(
    store_config, byte_store, monkeypatch
):
    layout = fake_layout()
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(5 * TOKENS_PER_BLOCK))))
    with make_worker(byte_store, monkeypatch, rank=3, layout=layout) as rank3:
        for block in range(4):
            byte_store.data[rank3._namespaces[0].key(hashes[block])] = b"x" * 64
        with make_worker(byte_store, monkeypatch, rank=6, layout=layout) as rank6:
            assert rank6.count_prefix_hit(hashes) == 4
        # "Another server": a separately built worker of another DEP instance (rank 0 there).
        with make_worker(byte_store, monkeypatch, rank=0, world=4, layout=layout) as other:
            assert other.count_prefix_hit(hashes) == 4


# ---- exactness: device bytes -> staging -> pool -> staging -> device, across ranks ----


def device_layout(pools, *, page_bytes, num_slots, window=None):
    """Two regions per group, each backed by a real device tensor (pools: list of tensors)."""
    groups = []
    index = 0
    for group_id, win in enumerate((None, window) if window else (None,)):
        regions = []
        for part in range(2):
            tensor = pools[index]
            index += 1
            size = page_bytes * (part + 1)
            regions.append(
                KvCacheRegion(
                    base=tensor.data_ptr(),
                    size=size,
                    stride=size,
                    num_slots=num_slots,
                    buffers=(KvCacheBufferRef(layer_id=group_id, role=("key", "value")[part]),),
                )
            )
        groups.append(
            KvCacheLayerGroupLayout(
                layer_group_id=group_id,
                layer_ids=(group_id,),
                window_size=win,
                regions=tuple(regions),
            )
        )
    return KvCacheLayout(tokens_per_block=TOKENS_PER_BLOCK, groups=tuple(groups))


def slot_bytes(pools, layout, group_id, slot):
    out = []
    first = 2 * group_id
    for part, region in enumerate(layout.group(group_id).regions):
        tensor = pools[first + part]
        out.append(tensor[slot * region.stride : slot * region.stride + region.size].cpu())
    return torch.cat(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")
def test_pool_round_trip_is_byte_exact_across_ranks(store_config, byte_store, monkeypatch, tmp_path):
    torch.cuda.set_device(0)
    page, slots = 4096, 12
    sizes = [page * slots, 2 * page * slots] * 2

    def pools(seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return [
            torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen)
            for n in sizes
        ]

    src_pools, dst_pools = pools(1), pools(2)
    src_layout = device_layout(src_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    dst_layout = device_layout(dst_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    assert layout_digest(src_layout) == layout_digest(dst_layout)  # same format, other addresses
    monkeypatch.setenv(worker_module.DIGEST_DIR_ENV, str(tmp_path / "digests"))
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(9 * TOKENS_PER_BLOCK))))
    src_slots, dst_slots = [1, 4, 7, 9], [11, 0, 5, 2]
    with make_worker(byte_store, monkeypatch, rank=2, layout=src_layout) as saver:
        transfers = RequestTransfers(
            10, [PageTransfer(hashes[b], g, s) for b, s in enumerate(src_slots) for g in (0, 1)]
        )
        written, present, _ = saver._put([transfers])
        assert (written, present) == (8, 0)
        # A second save of the same pages writes nothing (first writer wins).
        assert saver._put([transfers])[:2] == (0, 8)
        with make_worker(byte_store, monkeypatch, rank=7, layout=dst_layout) as loader:
            loads = RequestTransfers(
                20, [PageTransfer(hashes[b], g, s) for b, s in enumerate(dst_slots) for g in (0, 1)]
            )
            stream = torch.cuda.current_stream()
            loader._load_pages([loads], loader._load_staging, int(stream.cuda_stream))
            torch.cuda.synchronize()
            for s_slot, d_slot in zip(src_slots, dst_slots):
                for g in (0, 1):
                    assert torch.equal(
                        slot_bytes(src_pools, src_layout, g, s_slot),
                        slot_bytes(dst_pools, dst_layout, g, d_slot),
                    )
            # Untouched destination slots kept their bytes.
            untouched = [s for s in range(slots) if s not in dst_slots]
            fresh = pools(2)
            for s in untouched:
                assert torch.equal(
                    slot_bytes(dst_pools, dst_layout, 0, s), slot_bytes(fresh, dst_layout, 0, s)
                )
    # The debug digests agree key by key between the save (S) and the load (L).
    seen = {}
    for name in os.listdir(tmp_path / "digests"):
        for line in open(tmp_path / "digests" / name):
            op, key, digest = line.split()
            seen.setdefault(key, {}).setdefault(op, set()).add(digest)
    assert len(seen) == 8
    for key, ops in seen.items():
        assert ops["S"] == ops["L"] and len(ops["S"]) == 1, key


# ---- endpoint GC ----


class GcWindowWorker:
    """Lookup stand-in with a window of `WINDOW` tokens and no sinks."""

    windowed_group_ids = (1,)

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        return 0, max(0, (history_length - WINDOW) // TOKENS_PER_BLOCK)

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        return PrefixHit(0)

    def count_prefix_hit(self, block_hashes):
        return 0


def make_request(request_id, tokens, *, position=0, last_chunk=True):
    return SimpleNamespace(
        request_id=request_id,
        cache_salt=None,
        lora_task_id=None,
        multimodal_hashes=None,
        multimodal_positions=None,
        multimodal_lengths=None,
        get_tokens=lambda _beam=0, _tokens=tuple(tokens): list(_tokens),
        context_current_position=position,
        context_chunk_size=len(tokens) - position,
        is_context_init_state=True,
        is_last_context_chunk=last_chunk,
    )


def data(request_id, tokens, full_pages, window_pages):
    return RequestData(
        request_id=request_id,
        new_tokens=list(tokens),
        new_block_ids=[],
        computed_position=0,
        num_scheduled_tokens=len(tokens),
        new_block_ids_by_layer_group=[list(full_pages), list(window_pages)],
    )


def test_gc_lists_the_window_the_request_resumed_from(store_config, monkeypatch):
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    # The previous turn ended at block 5; this prompt resumes there and ends at block 10.
    tokens = list(range(10 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens, position=5 * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK)
    pages = list(range(10))
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[data(1, tokens, pages, pages)])
    )
    chain = list(BlockHashChain(TOKENS_PER_BLOCK).extend(tokens))
    # Old window = the blocks read at history 5 blocks: [3, 5). New window: [8, 10). Disjoint.
    assert [r.layer_group_id for r in meta.window_removals] == [1, 1]
    assert [r.block_hash for r in meta.window_removals] == [chain[3], chain[4]]
    # The new window itself was saved.
    saved = [p for t in meta.saves for p in t.pages if p.layer_group_id == 1]
    assert {p.block_hash for p in saved} == {chain[8], chain[9]}


def test_gc_keeps_what_the_new_window_still_reads_and_is_off_by_default(store_config, monkeypatch):
    tokens = list(range(6 * TOKENS_PER_BLOCK))
    pages = list(range(6))
    for gc in ("0", "1"):
        monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, gc)
        scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
        scheduler._worker = GcWindowWorker()
        # Resumed at block 5, ends at block 6: old window [3, 5), new window [4, 6).
        request = make_request(1, tokens, position=5 * TOKENS_PER_BLOCK)
        scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK)
        meta = scheduler.build_connector_meta(
            SchedulerOutput(new_requests=[data(1, tokens, pages, pages)])
        )
        chain = list(BlockHashChain(TOKENS_PER_BLOCK).extend(tokens))
        expected = [chain[3]] if gc == "1" else []
        assert [r.block_hash for r in meta.window_removals] == expected


def test_gc_nothing_for_a_cold_prompt(store_config, monkeypatch):
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    tokens = list(range(6 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[data(1, tokens, range(6), range(6))])
    )
    assert meta.window_removals == []


def test_worker_gc_removes_after_the_delay_and_tolerates_leases(store_config, byte_store, monkeypatch):
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_DELAY_ENV, "0.2")
    with make_worker(byte_store, monkeypatch, rank=1, layout=fake_layout(window=WINDOW)) as worker:
        assert worker._gc_thread is not None
        hashes = [bytes([i]) * 16 for i in range(4)]
        keys = [worker._namespaces[1].key(h) for h in hashes]
        for key in keys:
            byte_store.data[key] = b"w" * 128
        full_key = worker._namespaces[0].key(hashes[0])
        byte_store.data[full_key] = b"f" * 64
        byte_store.leased.add(keys[3])
        removals = [PageRemoval(h, 1) for h in hashes] + [PageRemoval(hashes[0], 0)]
        worker.bind_connector_meta(MooncakeStoreMetadata(window_removals=removals))
        worker.wait_for_save(None)
        assert keys[0] in byte_store.data  # not before the delay
        deadline = time.monotonic() + 5
        while len(byte_store.removed) < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sorted(byte_store.removed) == sorted(keys[:3])
        assert keys[3] in byte_store.data  # leased: refused, kept
        assert full_key in byte_store.data  # full-attention pages are never removed
        assert worker._gc_stats["refused"] == 1


# ---- connector-aware estimate ----


class CountingWorker(GcWindowWorker):
    windowed_group_ids = ()

    def __init__(self, hit):
        self.hit = hit
        self.queries = []

    def count_prefix_hit(self, block_hashes):
        self.queries.append(list(block_hashes))
        return min(self.hit, len(block_hashes))


def test_estimate_reserves_nothing_and_matches_the_lookup(store_config):
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = CountingWorker(hit=3)
    tokens = list(range(10 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    estimate = scheduler.estimate_prefix_tokens(request, 2 * TOKENS_PER_BLOCK)
    assert estimate == 3 * TOKENS_PER_BLOCK
    assert scheduler._requests == {}  # no state left behind
    # A partial local match estimates from its block start.
    assert scheduler.estimate_prefix_tokens(request, 2 * TOKENS_PER_BLOCK + 1) == (
        3 * TOKENS_PER_BLOCK - 1
    )
    count, _ = scheduler.reserve_prefix(request, 2 * TOKENS_PER_BLOCK, reservation_id=1)
    assert count == estimate


# ---- owner-local manager ----


class _AdpScheduler(KvCacheConnectorScheduler):
    supports_attention_dp = True

    def __init__(self):
        self.calls = []

    def build_connector_meta(self, scheduler_output):
        self.calls.append("meta")
        return "meta"

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def reserve_prefix(self, request, num_computed_tokens, reservation_id):
        self.calls.append(("reserve", request.request_id, reservation_id))
        return 2 * TOKENS_PER_BLOCK, True

    def release_prefix_reservation(self, request, reservation_id, start, end):
        self.calls.append(("release", reservation_id, start, end))

    def request_finished(self, request, cache_block_ids):
        self.calls.append(("finished", request.request_id))
        return True

    def estimate_prefix_tokens(self, request, local_end):
        return 7

    def update_state_after_alloc(self, request, block_ids):
        self.calls.append(("alloc", request.request_id))


class _AdpWorker(KvCacheConnectorWorker):
    supports_attention_dp = True

    def __init__(self):
        self._metadata = None
        self.finished_loads = []

    def register_kv_cache_layout(self, layout):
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
        return list(finished_gen_req_ids), list(started_loading_req_ids)

    def get_finished_prefix_loads(self):
        out, self.finished_loads = self.finished_loads, []
        return out

    def get_failed_prefix_loads(self):
        out, self.failed_loads = getattr(self, "failed_loads", []), []
        return out


class _FlatWorker(_AdpWorker):
    supports_attention_dp = False


def _no_collective(*_args, **_kwargs):
    raise AssertionError("a collective was called on the attention-DP request path")


@pytest.fixture
def adp_manager(monkeypatch):
    monkeypatch.setattr(kvc_module, "mpi_rank", lambda: 3)
    monkeypatch.setattr(kvc_module, "mpi_world_size", lambda: 8)
    # Bring-up's one-time capability probe is the only allowed collective.
    monkeypatch.setattr(kvc_module, "mpi_allgather", lambda value: [value] * 8)
    manager = KvCacheConnectorManager(_AdpWorker(), _AdpScheduler(), enable_attention_dp=True)
    manager.configure_prefix_reservations(True)
    assert manager.prefix_reservations_enabled
    monkeypatch.setattr(kvc_module, "mpi_allgather", _no_collective)
    monkeypatch.setattr(kvc_module, "mpi_broadcast", _no_collective)
    yield manager
    manager.shutdown()


def _llm_request(request_id, **flags):
    return SimpleNamespace(
        request_id=request_id,
        py_request_id=request_id,
        state=None,
        cache_salt=None,
        get_tokens=lambda _beam=0: list(range(12)),
        is_attention_dp_dummy=flags.get("adp_dummy", False),
        is_dummy_request=flags.get("dummy", False),
        is_cuda_graph_dummy=False,
    )


def test_manager_refuses_a_connector_without_attention_dp_support(monkeypatch):
    monkeypatch.setattr(kvc_module, "mpi_rank", lambda: 0)
    with pytest.raises(NotImplementedError, match="supports_attention_dp"):
        KvCacheConnectorManager(_FlatWorker(), _AdpScheduler(), enable_attention_dp=True)


def test_manager_runs_owner_local_without_collectives(adp_manager):
    scheduler = adp_manager.scheduler
    request = _llm_request(11)
    reservation = adp_manager.reserve_prefix(request, 0)
    # Ids are unique across ranks: rank 3 of 8 starts at 4 and steps by 8.
    assert reservation.reservation_id == 4 and reservation.is_async
    second = adp_manager.reserve_prefix(_llm_request(12), 0)
    assert second.reservation_id == 12
    adp_manager.release_prefix_reservation(_llm_request(12))
    assert ("release", 12, 0, 2 * TOKENS_PER_BLOCK) in scheduler.calls
    # request_finished is answered locally and pins the request.
    assert adp_manager.request_finished(_llm_request(13), [], [[1]]) is True
    # get_finished retires a save without asking the other ranks.
    finished = adp_manager.get_finished()
    assert [r.request_id for r in finished] == [13]
    assert adp_manager.estimate_prefix_tokens(request, 0) == 7


def test_manager_completes_a_prefix_load_locally(adp_manager):
    request = _llm_request(21)
    adp_manager.reserve_prefix(request, 0)
    adp_manager.accept_prefix_load(request, 0, 2 * TOKENS_PER_BLOCK, [[0, 1]])
    (rid,) = list(adp_manager._prefix_loads)
    adp_manager._bound_prefix_load_ids.add(rid)
    adp_manager.mark_prefix_loads_dispatched()
    assert adp_manager.has_pending_load(request)
    adp_manager.worker.finished_loads = [rid]
    adp_manager.get_finished()
    # No other rank reports it; the local tracker (size 1) completes it.
    assert adp_manager.apply_local_prefix_load_completions() == 1
    assert not adp_manager.has_pending_load(request)


def test_manager_ignores_dummies(adp_manager):
    dummy = _llm_request(31, adp_dummy=True)
    assert adp_manager.reserve_prefix(dummy, 0) is None
    assert adp_manager.request_finished(dummy, [], [[1]]) is False
    adp_manager.update_state_after_alloc(dummy, [], [[1]])
    assert adp_manager.query_num_new_matched_tokens(dummy, 0) == (0, False)
    assert adp_manager.estimate_prefix_tokens(dummy, 0) == 0
    assert not [c for c in adp_manager.scheduler.calls if c != "meta"]


def test_tensor_parallel_manager_still_broadcasts(monkeypatch):
    calls = []
    monkeypatch.setattr(kvc_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kvc_module, "mpi_broadcast", lambda res, root=0: calls.append(res) or res)
    manager = KvCacheConnectorManager(_AdpWorker(), _AdpScheduler())
    assert manager.request_finished(_llm_request(41), [], [[1]]) is True
    assert calls == [True]
    assert manager.estimate_prefix_tokens(_llm_request(41), 0) == 0  # TP: never per-rank


# ---- cold-page codec guard ----


def test_codec_inert_line_when_compression_is_configured(store_config, byte_store, monkeypatch):
    messages = []
    monkeypatch.setattr(worker_module.logger, "warning", lambda msg, *a, **k: messages.append(msg))
    compression = SimpleNamespace(algorithm="quantization_for_cold_page", quant="nvfp4")
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout(), compression=compression):
        pass
    assert any("cold-page codec inert under mooncake-store" in m for m in messages)
    messages.clear()
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout()):
        pass
    assert not any("cold-page codec" in m for m in messages)


# ---- load retry ----


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")
def test_a_transient_get_failure_is_retried_and_lands_exact(store_config, byte_store, monkeypatch):
    torch.cuda.set_device(0)
    page, slots = 2048, 4
    gen = torch.Generator(device="cuda").manual_seed(5)
    src = [torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen)
           for n in (page * slots, 2 * page * slots)]
    dst = [torch.zeros_like(t) for t in src]
    src_layout = device_layout(src, page_bytes=page, num_slots=slots)
    dst_layout = device_layout(dst, page_bytes=page, num_slots=slots)
    block_hash = b"\x05" * 16
    with make_worker(byte_store, monkeypatch, rank=0, layout=src_layout) as saver:
        saver._put([RequestTransfers(1, [PageTransfer(block_hash, 0, 3)])])
    real_get = byte_store.batch_get_into_multi_buffers
    calls = []

    def flaky(keys, addresses, sizes):
        calls.append(list(keys))
        if len(calls) == 1:
            return [-1 for _ in keys]  # e.g. a transfer timeout
        return real_get(keys, addresses, sizes)

    monkeypatch.setattr(byte_store, "batch_get_into_multi_buffers", flaky)
    with make_worker(byte_store, monkeypatch, rank=4, layout=dst_layout) as loader:
        stream = torch.cuda.current_stream()
        loader._load_pages(
            [RequestTransfers(2, [PageTransfer(block_hash, 0, 1)])],
            loader._load_staging,
            int(stream.cuda_stream),
        )
        torch.cuda.synchronize()
    assert len(calls) == 2
    assert torch.equal(slot_bytes(src, src_layout, 0, 3), slot_bytes(dst, dst_layout, 0, 1))


# ---- deployment: indirect master address ----


def test_config_reads_the_master_address_from_a_file_or_the_environment(tmp_path, monkeypatch):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
        MASTER_ADDRESS_WAIT_ENV,
        MooncakeStoreConnectorConfig,
    )

    addr = tmp_path / "master.addr"
    cfg = tmp_path / "mooncake.json"
    cfg.write_text(json.dumps({"master_server_address": f"file:{addr}", "model_key": "m"}))
    monkeypatch.setenv(MASTER_ADDRESS_WAIT_ENV, "0")
    with pytest.raises(ValueError, match="holds no host:port"):
        MooncakeStoreConnectorConfig.from_file(str(cfg))
    addr.write_text("10.1.2.3:8700\n")
    assert MooncakeStoreConnectorConfig.from_file(str(cfg)).master_server_address == "10.1.2.3:8700"
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    addr.write_text("10.1.2.4:8700 666\n")  # an earlier job's master
    with pytest.raises(ValueError, match="holds no host:port"):
        MooncakeStoreConnectorConfig.from_file(str(cfg))
    addr.write_text("10.1.2.5:8700 777\n")
    assert MooncakeStoreConnectorConfig.from_file(str(cfg)).master_server_address == "10.1.2.5:8700"
    cfg.write_text(json.dumps({"master_server_address": "env:MY_MASTER", "model_key": "m"}))
    monkeypatch.setenv("MY_MASTER", "10.9.9.9:8700")
    assert MooncakeStoreConnectorConfig.from_file(str(cfg)).master_server_address == "10.9.9.9:8700"
    cfg.write_text(json.dumps({"master_server_address": "10.0.0.1:50051", "model_key": "m"}))
    assert MooncakeStoreConnectorConfig.from_file(str(cfg)).master_server_address == "10.0.0.1:50051"


# ---- failed-load restart (TP-capable) ----


def test_tracker_reports_a_failure_negated():
    from tensorrt_llm._torch.pyexecutor.connectors.prefix_load_completion import (
        PrefixLoadCompletionTracker,
    )

    tracker = PrefixLoadCompletionTracker(None)
    tracker.track(5)
    tracker.track(6)
    tracker.report({-5, 6})
    assert tracker.take_completed() == [-5, 6]
    assert tracker.take_completed() == []


def test_a_failed_prefix_load_restarts_its_request_without_an_offer(adp_manager):
    request = _llm_request(51)
    adp_manager.reserve_prefix(request, 0)
    adp_manager.accept_prefix_load(request, 0, 2 * TOKENS_PER_BLOCK, [[0, 1]])
    (rid,) = list(adp_manager._prefix_loads)
    adp_manager._bound_prefix_load_ids.add(rid)
    adp_manager.mark_prefix_loads_dispatched()
    adp_manager.worker.failed_loads = [rid]
    adp_manager.get_finished()
    assert adp_manager.apply_local_prefix_load_completions() == 1
    assert adp_manager.take_failed_load_requests() == [request]
    assert not adp_manager.has_pending_load(request)
    assert adp_manager.finished_async_loading_requests == {}  # not resumed
    # The retry is not offered the same stored prefix.
    assert adp_manager.reserve_prefix(request, 0) is None
    adp_manager.request_finished(request, [], [[1]])
    assert adp_manager.reserve_prefix(request, 0) is not None


def test_tensor_parallel_estimate_is_opt_in_and_broadcast(monkeypatch):
    calls = []
    monkeypatch.setattr(kvc_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kvc_module, "mpi_broadcast", lambda res, root=0: calls.append(res) or res)
    manager = KvCacheConnectorManager(_AdpWorker(), _AdpScheduler())
    assert manager.estimate_prefix_tokens(_llm_request(61), 0) == 0 and calls == []
    monkeypatch.setenv(kvc_module.TP_ESTIMATE_ENV, "1")
    assert manager.estimate_prefix_tokens(_llm_request(61), 0) == 7 and calls == [7]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")
def test_restart_mode_reports_a_failed_async_load_instead_of_raising(
    store_config, byte_store, monkeypatch
):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
        PrefixLoadTransfers,
    )

    torch.cuda.set_device(0)
    monkeypatch.setenv(worker_module.RESTART_FAILED_LOADS_ENV, "1")
    monkeypatch.setenv(worker_module.LOAD_RETRIES_ENV, "0")
    page, slots = 1024, 4
    dst = [torch.zeros(n, dtype=torch.uint8, device="cuda") for n in (page * slots, 2 * page * slots)]
    layout = device_layout(dst, page_bytes=page, num_slots=slots)
    with make_worker(byte_store, monkeypatch, rank=1, layout=layout) as worker:
        load = PrefixLoadTransfers(9, True, RequestTransfers(3, [PageTransfer(b"\x0a" * 16, 0, 1)]))
        worker.bind_connector_meta(MooncakeStoreMetadata(prefix_loads=[load]))
        worker.start_load_kv(torch.cuda.current_stream())
        deadline = time.monotonic() + 10
        failed = []
        while not failed and time.monotonic() < deadline:
            failed = worker.get_failed_prefix_loads()
            time.sleep(0.02)
        assert failed == [9]
        assert worker.get_finished_prefix_loads() == []  # no raise: restart mode


# ---- tensor parallelism: shard keys across instances, GC of the own shard ----


def test_tp_instances_share_shard_keys_and_gc_removes_only_its_shard(
    store_config, byte_store, monkeypatch
):
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_DELAY_ENV, "0.1")
    layout = fake_layout(window=WINDOW)
    hashes = [bytes([i]) * 16 for i in range(3)]
    with make_worker(byte_store, monkeypatch, rank=2, world=4, attention_dp=False, layout=layout) as a2:
        with make_worker(byte_store, monkeypatch, rank=2, world=4, attention_dp=False, layout=layout) as b2:
            assert a2._namespaces[1].prefix == b2._namespaces[1].prefix and "/w4r2/" in a2._namespaces[1].prefix
            # A block is whole only when all 4 shards hold it.
            for r in range(4):
                for h in hashes[:2]:
                    for g in (0, 1):
                        byte_store.data[a2._peer_namespaces[g][r].key(h)] = b"f" * 64
            byte_store.data.pop(a2._peer_namespaces[0][3].key(hashes[1]))
            assert b2.count_prefix_hit(hashes) == 1
            # Window removals name a block; each rank removes its own shard's key.
            for r in range(4):
                byte_store.data[a2._peer_namespaces[1][r].key(hashes[0])] = b"w" * 128
            a2.bind_connector_meta(MooncakeStoreMetadata(window_removals=[PageRemoval(hashes[0], 1)]))
            a2.wait_for_save(None)
            deadline = time.monotonic() + 5
            while not byte_store.removed and time.monotonic() < deadline:
                time.sleep(0.02)
            assert byte_store.removed == [a2._namespaces[1].key(hashes[0])]
            assert all(
                a2._peer_namespaces[1][r].key(hashes[0]) in byte_store.data for r in (0, 1, 3)
            )


# ---- pool-aware KV-cache-aware ADP routing ----


def test_pool_aware_router_raises_every_ranks_match_to_the_pool_match(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as router_module

    class Dist:
        tp_size, tp_rank = 2, 0
        mapping = SimpleNamespace(dp_size=2)

        def __init__(self):
            self.sent = None

        def tp_allgather(self, data):
            self.sent = list(data)
            # rank 1: no local match anywhere; it probed request index 1 (id 21) in the pool.
            other = [20, 0, 0, 21, 0, 4000] if len(data) == 6 else [20, 0, 21, 0]
            return [list(data), other]

    connector = SimpleNamespace(estimate_prefix_tokens=lambda req, local: 9000 if req.request_id == 20 else 1)
    kvm = SimpleNamespace(
        enable_block_reuse=True,
        kv_connector_manager=connector,
        probe_prefix_match_length=lambda tokens, lora, cache_salt=None: 100,
    )
    items = [
        SimpleNamespace(id=i, request=SimpleNamespace(input_token_ids=list(range(10000)), lora_config=None,
                                                        cache_salt=None))
        for i in (20, 21)
    ]
    for pool_aware, expected in (("0", [{20: 100, 21: 100}, {20: 0, 21: 0}]),
                                 ("1", [{20: 9000, 21: 4000}, {20: 9000, 21: 4000}])):
        monkeypatch.setenv("TRTLLM_ADP_ROUTER_POOL_AWARE", pool_aware)
        router = router_module.KVCacheAwareADPRouter(Dist(), kvm)
        router.gather_prefix_matches(items)
        assert router._all_ranks_prefix_matches == expected
