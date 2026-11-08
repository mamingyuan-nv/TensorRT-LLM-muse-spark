# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mcp: P1 (one store lookup per request) and P3 (batched staging copies); DEP_MOONCAKE_DESIGN 11.5.

Both are off by default; these tests turn each on and check it is exact: P1
answers only what an earlier lookup of the same request verified (same scope,
same or later start block, within the TTL), and P3 moves the same bytes as the
per-region path, through one cudaMemcpyBatchAsync per staging batch.
"""

import time
from types import SimpleNamespace

import pytest
import torch
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
    byte_store,
    device_layout,
    make_llm_args,
    make_request,
    make_worker,
    slot_bytes,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import PrefixHit

BLOCKS = 10


# ---- P1: one lookup per request ----


class FullAttentionPool:
    """Lookup stand-in without windows: every block below `end_block` is stored."""

    windowed_group_ids = ()

    def __init__(self, end_block):
        self.end_block = end_block
        self.probes = []

    def count_prefix_hit(self, block_hashes):
        # Candidates always run up to the prompt's last block, so their count gives the start block.
        first = LAST_BLOCK - len(block_hashes)
        self.probes.append(first)
        return max(0, min(len(block_hashes), self.end_block - first))

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        return 0, 0


PROMPT = list(range(BLOCKS * TOKENS_PER_BLOCK))
#: Lookups stop one token short of the prompt, so at block 9 for a 10-block prompt.
LAST_BLOCK = (len(PROMPT) - 1) // TOKENS_PER_BLOCK
PROMPT_HASHES = list(BlockHashChain(TOKENS_PER_BLOCK).extend(PROMPT))


def scheduler_with(worker, monkeypatch, on=True, ttl=None):
    monkeypatch.setenv(scheduler_module.LOOKUP_CACHE_ENV, "1" if on else "0")
    if ttl is not None:
        monkeypatch.setenv(scheduler_module.LOOKUP_CACHE_TTL_ENV, str(ttl))
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = worker
    return scheduler


def shim(request_id, cache_salt=None):
    """What the router hands `seed_lookup`: an id and the reuse-scope fields, no tokens."""
    return SimpleNamespace(
        request_id=request_id,
        cache_salt=cache_salt,
        lora_task_id=None,
        multimodal_hashes=None,
        multimodal_positions=None,
        multimodal_lengths=None,
        get_tokens=lambda _beam=0: [],
    )


def test_estimate_then_reservation_ask_the_master_once(store_config, monkeypatch):
    pool = FullAttentionPool(end_block=7)
    scheduler = scheduler_with(pool, monkeypatch)
    request = make_request(1, PROMPT)
    assert scheduler.estimate_prefix_tokens(request, 2 * TOKENS_PER_BLOCK) == 5 * TOKENS_PER_BLOCK
    # The local match grew meanwhile: the reservation starts later and is answered from the cache.
    count, _ = scheduler.reserve_prefix(request, 3 * TOKENS_PER_BLOCK, reservation_id=1)
    assert count == 4 * TOKENS_PER_BLOCK
    assert pool.probes == [2]
    assert scheduler.lookup_cache_stats == {"hit": 1, "probe": 1, "seeded": 0}


def test_off_by_default_every_lookup_asks(store_config, monkeypatch):
    pool = FullAttentionPool(end_block=7)
    scheduler = scheduler_with(pool, monkeypatch, on=False)
    request = make_request(1, PROMPT)
    scheduler.estimate_prefix_tokens(request, 2 * TOKENS_PER_BLOCK)
    scheduler.reserve_prefix(request, 2 * TOKENS_PER_BLOCK, reservation_id=1)
    assert pool.probes == [2, 2]
    assert scheduler._lookup_cache == {}


def test_an_earlier_start_asks_again(store_config, monkeypatch):
    """A remembered lookup verified nothing below its start block (the local match shrank)."""
    pool = FullAttentionPool(end_block=7)
    scheduler = scheduler_with(pool, monkeypatch)
    request = make_request(1, PROMPT)
    scheduler.estimate_prefix_tokens(request, 3 * TOKENS_PER_BLOCK)
    count, _ = scheduler.reserve_prefix(request, 1 * TOKENS_PER_BLOCK, reservation_id=1)
    assert count == 6 * TOKENS_PER_BLOCK
    assert pool.probes == [3, 1]


def test_a_seeded_lookup_answers_until_it_expires(store_config, monkeypatch):
    pool = FullAttentionPool(end_block=6)
    scheduler = scheduler_with(pool, monkeypatch, ttl=0.2)
    request = make_request(9, PROMPT)
    scheduler.seed_lookup(shim(9), 6 * TOKENS_PER_BLOCK, {})
    assert scheduler.estimate_prefix_tokens(request, 0) == 6 * TOKENS_PER_BLOCK
    assert pool.probes == []
    time.sleep(0.3)
    assert scheduler.estimate_prefix_tokens(request, 0) == 6 * TOKENS_PER_BLOCK
    assert pool.probes == [0]


def test_a_seed_from_another_scope_is_not_used(store_config, monkeypatch):
    pool = FullAttentionPool(end_block=6)
    scheduler = scheduler_with(pool, monkeypatch)
    scheduler.seed_lookup(shim(9, cache_salt="tenant-a"), 9 * TOKENS_PER_BLOCK, {})
    request = make_request(9, PROMPT)  # unsalted: hashed in another scope
    assert scheduler.estimate_prefix_tokens(request, 0) == 6 * TOKENS_PER_BLOCK
    assert pool.probes == [0]


def test_reset_and_finish_forget_the_lookup(store_config, monkeypatch):
    pool = FullAttentionPool(end_block=6)
    scheduler = scheduler_with(pool, monkeypatch)
    request = make_request(3, PROMPT)
    scheduler.estimate_prefix_tokens(request, 0)
    scheduler.request_reset(request)
    scheduler.estimate_prefix_tokens(request, 0)
    scheduler.request_finished(request, [])
    scheduler.estimate_prefix_tokens(request, 0)
    assert pool.probes == [0, 0, 0]


def test_the_reservation_reuses_the_cached_hash_chain(store_config, monkeypatch):
    pool = FullAttentionPool(end_block=6)
    scheduler = scheduler_with(pool, monkeypatch)
    request = make_request(5, PROMPT)
    scheduler.estimate_prefix_tokens(request, 0)
    chain = scheduler._lookup_cache[5].chain
    scheduler.reserve_prefix(request, 0, reservation_id=1)
    assert scheduler._requests[5].chain is chain
    assert list(chain.hashes) == PROMPT_HASHES


class WindowPool:
    """Lookup stand-in with one window group: the hit ends one block short, its window from three back."""

    windowed_group_ids = (1,)

    def __init__(self):
        self.probes = 0

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        self.probes += 1
        return PrefixHit(len(block_hashes) - 1, {1: first_block + len(block_hashes) - 3})

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        return 0, max(0, (history_length - WINDOW) // TOKENS_PER_BLOCK)


def test_a_cached_window_hit_keeps_the_verified_window(store_config, monkeypatch):
    pool = WindowPool()
    scheduler = scheduler_with(pool, monkeypatch)
    request = make_request(4, PROMPT)
    # Candidates are blocks 0..8 (one token short of the prompt): hit 8 blocks, window stored from block 6.
    assert scheduler.lookup_detail(request, 0) == (8 * TOKENS_PER_BLOCK, {1: 6})
    count, _ = scheduler.reserve_prefix(request, 2 * TOKENS_PER_BLOCK, reservation_id=1)
    assert count == 6 * TOKENS_PER_BLOCK and pool.probes == 1
    assert scheduler._requests[4].reservations[1].window_present_from == {1: 6}
    # Starting past the window's first stored block clips it to the start.
    scheduler.release_prefix_reservation(request, 1, 2 * TOKENS_PER_BLOCK, 8 * TOKENS_PER_BLOCK)
    count, _ = scheduler.reserve_prefix(request, 7 * TOKENS_PER_BLOCK, reservation_id=2)
    assert count == 1 * TOKENS_PER_BLOCK and pool.probes == 1
    assert scheduler._requests[4].reservations[2].window_present_from == {1: 7}


def test_a_seed_without_every_window_is_not_remembered(store_config, monkeypatch):
    pool = WindowPool()
    scheduler = scheduler_with(pool, monkeypatch)
    scheduler.seed_lookup(shim(4), 8 * TOKENS_PER_BLOCK, {1: -1})
    assert 4 not in scheduler._lookup_cache
    scheduler.seed_lookup(shim(4), 8 * TOKENS_PER_BLOCK, {1: 6})
    assert scheduler.lookup_cache_stats["seeded"] == 1
    count, _ = scheduler.reserve_prefix(make_request(4, PROMPT), 0, reservation_id=1)
    assert count == 8 * TOKENS_PER_BLOCK and pool.probes == 0


def test_router_seeds_every_ranks_cache_from_the_probing_rank(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as router_module

    monkeypatch.setenv("TRTLLM_ADP_ROUTER_POOL_AWARE", "1")
    monkeypatch.setenv(scheduler_module.LOOKUP_CACHE_ENV, "1")
    seeded = []

    class Connector:
        def pool_window_groups(self):
            return (1,)

        def pool_lookup_detail(self, request, local_end):
            assert local_end == 0 and len(request.get_tokens(0)) == 10000
            return (9000, (200,)) if request.request_id == 20 else (0, (-1,))

        def seed_pool_lookup(self, request, end_tokens, present_from):
            seeded.append((request.request_id, request.cache_salt, end_tokens, present_from))

    class Dist:
        tp_size, tp_rank = 2, 0
        mapping = SimpleNamespace(dp_size=2)

        def tp_allgather(self, data):
            assert len(data) == 2 * 4  # per request: id, local match, pool match, one window field
            other = [20, 0, 0, -1, 21, 0, 4000, 120]  # rank 1 probed request index 1 (id 21)
            return [list(data), other]

    kvm = SimpleNamespace(
        enable_block_reuse=True,
        kv_connector_manager=Connector(),
        probe_prefix_match_length=lambda tokens, lora, cache_salt=None: 100,
    )
    items = [
        SimpleNamespace(
            id=i,
            request=SimpleNamespace(
                input_token_ids=list(range(10000)), lora_config=None, cache_salt="s%d" % i
            ),
        )
        for i in (20, 21)
    ]
    router = router_module.KVCacheAwareADPRouter(Dist(), kvm)
    router.gather_prefix_matches(items)
    assert router._all_ranks_prefix_matches == [{20: 9000, 21: 4000}, {20: 9000, 21: 4000}]
    assert seeded == [(20, "s20", 9000, (200,)), (21, "s21", 4000, (120,))]


# ---- P3: batched staging copies ----


class FakePool:
    def __init__(self, slot_bytes):
        self.slot_bytes = slot_bytes

    def slot_address(self, index):
        return 1_000_000 + index * self.slot_bytes

    def _check_fits(self, total):
        assert total <= self.slot_bytes


def test_batch_regions_follow_the_per_region_order():
    pool = FakePool(slot_bytes=100)
    addresses = [[10, 20, 30], [40, 50]]
    sizes = [[5, 6, 7], [8, 9]]
    dsts, srcs, lens = staging_module._batch_regions(pool, [0, 1], addresses, sizes, to_host=True)
    assert dsts == [1_000_000, 1_000_005, 1_000_011, 1_000_100, 1_000_108]
    assert srcs == [10, 20, 30, 40, 50] and lens == [5, 6, 7, 8, 9]
    dsts, srcs, _ = staging_module._batch_regions(pool, [1], addresses, sizes, to_host=False)
    assert (dsts, srcs) == ([40, 50], [1_000_100, 1_000_108])


def test_a_missing_batched_api_falls_back_once(monkeypatch):
    monkeypatch.setattr(staging_module, "cudart", SimpleNamespace())
    monkeypatch.setattr(staging_module, "_BATCH_DISABLED", [])
    monkeypatch.setenv(staging_module.BATCHED_COPIES_ENV, "1")
    assert staging_module._batched_copies_enabled()
    assert staging_module._memcpy_batch([1], [2], [3], stream=1234) is False
    assert staging_module._BATCH_DISABLED and not staging_module._batched_copies_enabled()


def test_the_default_stream_takes_the_per_region_path_without_disabling(monkeypatch):
    monkeypatch.setattr(staging_module, "_BATCH_DISABLED", [])
    before = staging_module.BATCH_COPY_STATS["default_stream_batches"]
    assert staging_module._memcpy_batch([1], [2], [3], stream=0) is False
    assert staging_module._BATCH_DISABLED == []
    assert staging_module.BATCH_COPY_STATS["default_stream_batches"] == before + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")
def test_batched_copies_round_trip_byte_exact(store_config, byte_store, monkeypatch):
    torch.cuda.set_device(0)
    monkeypatch.setenv(staging_module.BATCHED_COPIES_ENV, "1")
    monkeypatch.setattr(staging_module, "_BATCH_DISABLED", [])
    before = dict(staging_module.BATCH_COPY_STATS)
    page, slots = 4096, 12
    sizes = [page * slots, 2 * page * slots] * 2

    def pools(seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return [
            torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen)
            for n in sizes
        ]

    src_pools, dst_pools = pools(11), pools(12)
    fresh = pools(12)
    src_layout = device_layout(src_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    dst_layout = device_layout(dst_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    hashes = PROMPT_HASHES
    src_slots, dst_slots = [1, 4, 7, 9], [11, 0, 5, 2]
    with make_worker(byte_store, monkeypatch, rank=2, layout=src_layout) as saver:
        # The save thread owns a stream of its own; a direct `_put` gets one the same way.
        saver._save_stream = torch.cuda.Stream()
        saves = RequestTransfers(
            10, [PageTransfer(hashes[b], g, s) for b, s in enumerate(src_slots) for g in (0, 1)]
        )
        assert saver._put([saves])[:2] == (8, 0)
        with make_worker(byte_store, monkeypatch, rank=7, layout=dst_layout) as loader:
            loads = RequestTransfers(
                20, [PageTransfer(hashes[b], g, s) for b, s in enumerate(dst_slots) for g in (0, 1)]
            )
            stream = torch.cuda.Stream()
            loader._load_pages([loads], loader._load_staging, int(stream.cuda_stream))
            stream.synchronize()
    for s_slot, d_slot in zip(src_slots, dst_slots):
        for g in (0, 1):
            assert torch.equal(
                slot_bytes(src_pools, src_layout, g, s_slot),
                slot_bytes(dst_pools, dst_layout, g, d_slot),
            )
    for s in (s for s in range(slots) if s not in dst_slots):
        for g in (0, 1):
            assert torch.equal(slot_bytes(dst_pools, dst_layout, g, s), slot_bytes(fresh, dst_layout, g, s))
    after = staging_module.BATCH_COPY_STATS
    assert staging_module._BATCH_DISABLED == []
    # One gather call for the save batch and one scatter call for the load batch, 16 regions each.
    assert after["batched_calls"] - before["batched_calls"] == 2
    assert after["batched_copies"] - before["batched_copies"] == 32
    assert after["fallback_batches"] == before["fallback_batches"]
