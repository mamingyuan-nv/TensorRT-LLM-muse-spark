# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mcs: N save threads (TRTLLM_MOONCAKE_STORE_SAVE_THREADS) and lease-aware endpoint GC
(TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_LEASE_AWARE). Both off by default (s8mcs/SAVE_PATH.md).

Save threads: the default starts exactly one thread and one save staging pool; N threads each own a pool and a
stream, drain the one queue, write the same bytes, and a write refused because a racing thread stored the same key
first is counted as present. Lease-aware GC: removals of a pass are queued only once its saves landed, a refused
removal whose key is still stored is retried after the delay up to the retry cap, and a key no longer stored is not.
"""

import threading
import time
from types import SimpleNamespace

import pytest
import torch
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
    byte_store,
    device_layout,
    fake_layout,
    make_worker,
    slot_bytes,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageRemoval,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.validation import validate_node_budget

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def _device_pools(seed, page, slots):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen)
        for n in [page * slots, 2 * page * slots] * 2
    ]


# ---- save threads ----


def test_one_save_thread_and_pool_by_default(store_config, byte_store, monkeypatch):
    monkeypatch.delenv(worker_module.SAVE_THREADS_ENV, raising=False)
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout()) as worker:
        assert len(worker._save_threads) == 1
        assert worker._save_thread is worker._save_threads[0]
        assert worker._save_thread.name == "mooncake-store-save-0"
        assert len(worker._save_stagings) == 1 and worker._save_staging is worker._save_stagings[0]
    assert worker._save_threads == [] and worker._save_thread is None


def test_n_save_threads_each_own_a_pool_and_all_stop(store_config, byte_store, monkeypatch):
    monkeypatch.setenv(worker_module.SAVE_THREADS_ENV, "3")
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout()) as worker:
        assert len(worker._save_threads) == 3
        assert all(thread.is_alive() for thread in worker._save_threads)
        assert len({pool.slot_address(0) for pool in worker._save_stagings}) == 3
        threads = list(worker._save_threads)
    # shutdown queued one sentinel per thread
    assert not any(thread.is_alive() for thread in threads)
    assert worker._save_stagings == []


def test_save_threads_must_be_positive(store_config, byte_store, monkeypatch):
    monkeypatch.setenv(worker_module.SAVE_THREADS_ENV, "0")
    with pytest.raises(ValueError, match=worker_module.SAVE_THREADS_ENV):
        with make_worker(byte_store, monkeypatch, rank=0):
            pass


def test_node_budget_counts_one_pool_per_save_thread():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.staging import MAX_STAGING_BUFFER_BYTES

    config = SimpleNamespace(global_segment_size=0, role=SimpleNamespace(loads=False, saves=True))
    available = validation.NODE_BUDGET_RESERVE_BYTES + 2 * MAX_STAGING_BUFFER_BYTES
    validate_node_budget(config, ranks_on_node=1, available_bytes=available, save_threads=2)
    with pytest.raises(Exception):
        validate_node_budget(config, ranks_on_node=1, available_bytes=available, save_threads=3)


@CUDA
def test_n_save_threads_store_byte_exact_pages(store_config, byte_store, monkeypatch):
    """Six passes through three save threads (overlapping pages included) land every page once, byte-exact."""
    torch.cuda.set_device(0)
    page, slots = 4096, 12
    src_pools, dst_pools = _device_pools(31, page, slots), _device_pools(32, page, slots)
    src_layout = device_layout(src_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    dst_layout = device_layout(dst_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(12 * TOKENS_PER_BLOCK))))
    monkeypatch.setenv(worker_module.SAVE_THREADS_ENV, "3")
    with make_worker(byte_store, monkeypatch, rank=2, layout=src_layout) as saver:
        stream = torch.cuda.current_stream()
        for request in range(6):
            # pass r saves blocks r and r+1, so neighbouring passes share a page
            blocks = (request, request + 1)
            saver.bind_connector_meta(
                MooncakeStoreMetadata(
                    saves=[
                        RequestTransfers(
                            100 + request,
                            [PageTransfer(hashes[b], g, b) for b in blocks for g in (0, 1)],
                        )
                    ]
                )
            )
            saver.wait_for_save(stream)
        ids = [100 + r for r in range(6)]
        assert _wait(lambda: not saver._outstanding_saves)
        assert sorted(saver.get_finished(ids, [])[0]) == ids
        assert len(byte_store.data) == 7 * 2  # blocks 0..6, two groups, each stored once
        with make_worker(byte_store, monkeypatch, rank=5, layout=dst_layout) as loader:
            loads = RequestTransfers(200, [PageTransfer(hashes[b], g, b) for b in range(7) for g in (0, 1)])
            load_stream = torch.cuda.Stream()
            loader._load_pages([loads], loader._load_staging, int(load_stream.cuda_stream))
            load_stream.synchronize()
    for b in range(7):
        for g in (0, 1):
            assert torch.equal(slot_bytes(src_pools, src_layout, g, b), slot_bytes(dst_pools, dst_layout, g, b))


@CUDA
def test_a_write_lost_to_a_racing_thread_counts_as_present(store_config, byte_store, monkeypatch):
    torch.cuda.set_device(0)
    page, slots = 4096, 4
    pools = _device_pools(41, page, slots)
    layout = device_layout(pools, page_bytes=page, num_slots=slots)
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(2 * TOKENS_PER_BLOCK))))
    monkeypatch.setenv(worker_module.SAVE_THREADS_ENV, "2")
    with make_worker(byte_store, monkeypatch, rank=0, layout=layout) as saver:
        saver._save_stream = torch.cuda.Stream()
        transfers = RequestTransfers(1, [PageTransfer(hashes[0], 0, 0), PageTransfer(hashes[1], 0, 1)])
        racing_key = saver._namespaces[0].key(hashes[1])
        real_put = byte_store.batch_put_from_multi_buffers

        def put_after_a_racer(keys, addresses, sizes, *args, **kwargs):
            byte_store.data[racing_key] = b"r" * 8  # another thread stored it after our existence probe
            return real_put(keys, addresses, sizes, *args, **kwargs)

        monkeypatch.setattr(byte_store, "batch_put_from_multi_buffers", put_after_a_racer)
        written, present, written_bytes = saver._put([transfers])
        assert (written, present) == (1, 1)
        assert written_bytes == 3 * page  # one page: regions of 1x and 2x `page`


# ---- lease-aware endpoint GC ----


def _gc_worker(byte_store, monkeypatch, *, lease_aware, retries=2, delay="0.2"):
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_DELAY_ENV, delay)
    monkeypatch.setenv(worker_module.ENDPOINT_GC_LEASE_AWARE_ENV, "1" if lease_aware else "0")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_RETRIES_ENV, str(retries))
    return make_worker(byte_store, monkeypatch, rank=1, layout=fake_layout(window=WINDOW))


def _window_keys(worker, n):
    hashes = [bytes([0x40 + i]) * 16 for i in range(n)]
    return hashes, [worker._namespaces[1].key(h) for h in hashes]


def test_lease_aware_gc_retries_a_leased_window_and_drops_a_gone_one(store_config, byte_store, monkeypatch):
    with _gc_worker(byte_store, monkeypatch, lease_aware=True) as worker:
        hashes, keys = _window_keys(worker, 3)
        byte_store.data[keys[0]] = b"w" * 64
        byte_store.data[keys[1]] = b"w" * 64
        byte_store.leased.add(keys[1])  # re-leased by a lookup that ran before the new window landed
        # keys[2] is not stored: removed elsewhere, or evicted
        worker.bind_connector_meta(MooncakeStoreMetadata(window_removals=[PageRemoval(h, 1) for h in hashes]))
        worker.wait_for_save(None)  # no saves in this pass: queued at hand-over
        assert _wait(lambda: worker._gc_stats["retried"] == 1)
        assert byte_store.removed == [keys[0]]
        assert worker._gc_stats["gone"] == 1 and keys[1] in byte_store.data
        byte_store.leased.discard(keys[1])  # the lease lapses
        assert _wait(lambda: keys[1] in byte_store.removed)
        assert worker._gc_stats["removed"] == 2 and worker._gc_stats["gave_up"] == 0


def test_lease_aware_gc_gives_up_after_its_retries(store_config, byte_store, monkeypatch):
    with _gc_worker(byte_store, monkeypatch, lease_aware=True, retries=1, delay="0.1") as worker:
        hashes, keys = _window_keys(worker, 1)
        byte_store.data[keys[0]] = b"w" * 64
        byte_store.leased.add(keys[0])
        worker.bind_connector_meta(MooncakeStoreMetadata(window_removals=[PageRemoval(hashes[0], 1)]))
        worker.wait_for_save(None)
        assert _wait(lambda: worker._gc_stats["gave_up"] == 1)
        assert worker._gc_stats["refused"] == 2 and worker._gc_stats["retried"] == 1
        assert keys[0] in byte_store.data and not worker._gc_heap


def test_gc_default_drops_a_refused_removal(store_config, byte_store, monkeypatch):
    with _gc_worker(byte_store, monkeypatch, lease_aware=False, delay="0.1") as worker:
        hashes, keys = _window_keys(worker, 1)
        byte_store.data[keys[0]] = b"w" * 64
        byte_store.leased.add(keys[0])
        worker.bind_connector_meta(MooncakeStoreMetadata(window_removals=[PageRemoval(hashes[0], 1)]))
        worker.wait_for_save(None)
        assert _wait(lambda: worker._gc_stats["refused"] == 1)
        time.sleep(0.3)
        assert worker._gc_stats["retried"] == 0 and not worker._gc_heap and keys[0] in byte_store.data


def _held_save(worker, monkeypatch):
    """Make the save thread's `_put` block until released."""
    release, entered = threading.Event(), threading.Event()
    real_put = worker._put

    def blocking_put(*args, **kwargs):
        entered.set()
        assert release.wait(30.0)
        return real_put(*args, **kwargs)

    monkeypatch.setattr(worker, "_put", blocking_put)
    return release, entered


@pytest.mark.parametrize("lease_aware", [True, False])
def test_removals_wait_for_the_pass_saves_only_when_lease_aware(store_config, byte_store, monkeypatch, lease_aware):
    with _gc_worker(byte_store, monkeypatch, lease_aware=lease_aware, delay="0.1") as worker:
        hashes, keys = _window_keys(worker, 2)
        for key in keys:
            byte_store.data[key] = b"w" * 64
        release, entered = _held_save(worker, monkeypatch)
        removals = [PageRemoval(h, 1) for h in hashes]
        if lease_aware:
            # what wait_for_save hands the thread when the pass also saves (minus the CUDA event)
            worker._save_queue.put(
                (SimpleNamespace(synchronize=lambda: None), [RequestTransfers(7, [])], time.monotonic(), removals)
            )
        else:
            worker.bind_connector_meta(MooncakeStoreMetadata(window_removals=removals))
            worker.wait_for_save(None)
            worker._save_queue.put(
                (SimpleNamespace(synchronize=lambda: None), [RequestTransfers(7, [])], time.monotonic())
            )
        assert entered.wait(10.0)
        time.sleep(0.3)  # past the delay while the save is still in flight
        if lease_aware:
            assert worker._gc_stats["queued"] == 0 and not byte_store.removed
        else:
            assert sorted(byte_store.removed) == sorted(keys)
        release.set()
        assert _wait(lambda: sorted(byte_store.removed) == sorted(keys))
        assert worker._gc_stats["queued"] == 2


@CUDA
def test_wait_for_save_hands_removals_to_the_save_thread_when_lease_aware(store_config, byte_store, monkeypatch):
    torch.cuda.set_device(0)
    page, slots = 4096, 4
    pools = _device_pools(51, page, slots)
    layout = device_layout(pools, page_bytes=page, num_slots=slots, window=WINDOW)
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_DELAY_ENV, "0.1")
    monkeypatch.setenv(worker_module.ENDPOINT_GC_LEASE_AWARE_ENV, "1")
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(3 * TOKENS_PER_BLOCK))))
    with make_worker(byte_store, monkeypatch, rank=1, layout=layout) as worker:
        old = worker._namespaces[1].key(hashes[0])
        byte_store.data[old] = b"o" * 64
        release, entered = _held_save(worker, monkeypatch)
        worker.bind_connector_meta(
            MooncakeStoreMetadata(
                saves=[RequestTransfers(9, [PageTransfer(hashes[2], 1, 2)])],
                window_removals=[PageRemoval(hashes[0], 1)],
            )
        )
        worker.wait_for_save(torch.cuda.current_stream())
        assert entered.wait(10.0)
        assert worker._gc_stats["queued"] == 0  # held with the pass's saves
        release.set()
        assert _wait(lambda: old in byte_store.removed)
        assert worker._namespaces[1].key(hashes[2]) in byte_store.data  # the new window landed first


# ---- vectorized staging layout (_batch_regions) ----


def _reference_batch_regions(pool, indices, addresses, sizes, to_host):
    """The per-region loop `_batch_regions` was before s8mcs (v2s8main-full staging.py), verbatim."""
    dsts, srcs, lens = [], [], []
    for index in indices:
        page_addresses, page_sizes = addresses[index], sizes[index]
        pool._check_fits(sum(page_sizes))
        slot = pool.slot_address(index)
        offset = 0
        for address, size in zip(page_addresses, page_sizes, strict=True):
            if to_host:
                dsts.append(slot + offset)
                srcs.append(address)
            else:
                dsts.append(address)
                srcs.append(slot + offset)
            lens.append(size)
            offset += size
    return dsts, srcs, lens


def _production_layout():
    """The smoke's registered layout (996879): lg0 46 SWA layers 3,014,656 B/page, lg1 16 layers 1 MiB/page, 1 region."""
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
        KvCacheBufferRef,
        KvCacheLayerGroupLayout,
        KvCacheLayout,
        KvCacheRegion,
    )

    def group(gid, layers, page, slots, base, window):
        return KvCacheLayerGroupLayout(
            layer_group_id=gid,
            layer_ids=tuple(range(layers)),
            window_size=window,
            regions=(
                KvCacheRegion(
                    base=base, size=page, stride=page, num_slots=slots,
                    buffers=tuple(KvCacheBufferRef(layer_id=layer, role="key") for layer in range(layers)),
                ),
            ),
        )

    return KvCacheLayout(
        tokens_per_block=TOKENS_PER_BLOCK,
        groups=(
            group(0, 46, 3014656, 8125, 0x7F3A_0000_0000, 2048),
            group(1, 16, 1048576, 93440, 0x7F52_0000_0000, None),
        ),
    )


def test_batch_regions_numpy_matches_the_loop_on_real_layouts(byte_store):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.addressing import PageAddressing

    layouts = [_production_layout()]
    if torch.cuda.is_available():
        page, slots = 4096, 48
        pools = _device_pools(61, page, slots)
        layouts.append(device_layout(pools, page_bytes=page, num_slots=slots, window=WINDOW))  # 2 regions/page
    for layout in layouts:
        addressing = PageAddressing(layout)
        widest = max(addressing.bytes_per_page(g) for g in addressing.layer_group_ids)
        # A real pool (pinned when CUDA is up); the fake store only records the registration.
        pool = staging_module.HostStagingPool(slot_bytes=widest, num_slots=40, store=byte_store, label="t")
        groups = list(addressing.layer_group_ids)
        batches = [
            [(groups[0], (7 * i + 3) % 48) for i in range(40)],  # one group, full batch
            [(groups[-1], 40 - i) for i in range(40)],
            [(groups[i % len(groups)], (11 * i) % 48) for i in range(40)],  # groups mixed, equal region counts
        ]
        for batch in batches:
            buffers = [addressing.buffers(g, slot) for g, slot in batch]
            addresses = [a for a, _ in buffers]
            sizes = [z for _, z in buffers]
            for indices in (range(len(batch)), [5, 0, 39, 17, 2], [12]):
                for to_host in (True, False):
                    new = staging_module._batch_regions(pool, indices, addresses, sizes, to_host=to_host)
                    old = _reference_batch_regions(pool, indices, addresses, sizes, to_host)
                    assert new == old
                    assert all(type(x) is int for column in new for x in column)


def test_batch_regions_numpy_keeps_the_loop_checks():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import staging as staging_module

    class Pool:
        slot_bytes, num_slots = 100, 4

        def slot_address(self, index):
            if not 0 <= index < self.num_slots:
                raise IndexError(index)
            return 1_000 + index * self.slot_bytes

        def _check_fits(self, total):
            if total > self.slot_bytes:
                raise ValueError(total)

    pool = Pool()
    with pytest.raises(ValueError):
        staging_module._batch_regions(pool, [0, 1], [[1], [2]], [[50], [101]], to_host=True)
    with pytest.raises(IndexError):
        staging_module._batch_regions(pool, [0, 4], [[1]] * 5, [[10]] * 5, to_host=True)
    # mixed region counts take the loop, same result as before
    addresses, sizes = [[10, 20, 30], [40, 50]], [[5, 6, 7], [8, 9]]
    assert staging_module._batch_regions(pool, [0, 1], addresses, sizes, True) == _reference_batch_regions(
        pool, [0, 1], addresses, sizes, True
    )
    assert staging_module._batch_regions(pool, [], [], [], True) == ([], [], [])


def test_drop_checkpoint_page_cache_advises_every_file(tmp_path, monkeypatch):
    """Before the segment mount the checkpoint's file pages are dropped (posix_fadvise DONTNEED on every file, OCI
    1742958 host OOM); a path that is not a local directory (an HF id) is left alone."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation

    (tmp_path / "sub").mkdir()
    (tmp_path / "a.safetensors").write_bytes(b"x" * 100)
    (tmp_path / "sub" / "b.safetensors").write_bytes(b"y" * 50)
    seen = []
    monkeypatch.setattr(validation.os, "posix_fadvise", lambda fd, off, n, adv: seen.append((off, n, adv)))
    files, total, seconds = validation.drop_checkpoint_page_cache(str(tmp_path))
    assert (files, total) == (2, 150) and seconds >= 0
    assert seen == [(0, 0, validation.os.POSIX_FADV_DONTNEED)] * 2
    assert validation.drop_checkpoint_page_cache("org/some-model") is None
    assert validation.drop_checkpoint_page_cache("") is None
