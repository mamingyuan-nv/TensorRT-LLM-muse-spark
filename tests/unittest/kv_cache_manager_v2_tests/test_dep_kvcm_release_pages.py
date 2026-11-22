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
"""KVCacheManagerV2 (C++) KvCache.release_block_pages: an active cache's full-attention pages of a block range go back
to the pool while the cache stays open (a finished request's pages freed piece by piece as their bytes leave the GPU);
the rest of the cache, other requests and the close are unaffected; window groups and inactive caches are refused;
prompt pages stay put while a decoding cache grows. Also the DFlash allocation check a short dummy allocation trips.

GPU only (KVCM v2 allocates its pools with CUDA VMM). Run in the image built from the same commit.
"""

import pytest
import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    GPU_LEVEL,
    AttentionLayerConfig,
    BufferConfig,
    CudaStream,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TPB = 4


@pytest.fixture(scope="module", autouse=True)
def cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(quota: int = 8 << 20) -> KVCacheManager:
    layers = [AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=4096)]),
              AttentionLayerConfig(layer_id=1, buffers=[BufferConfig(role="key", size=4096)], sliding_window_size=8)]
    return KVCacheManager(KVCacheManagerConfig(tokens_per_block=TPB, cache_tiers=[GpuCacheTierConfig(quota=quota)],
                                               layers=layers, enable_stats=True))


def _free(manager: KVCacheManager) -> int:
    return sum(s.free for s in manager.get_storage_statistics(GPU_LEVEL))


def _cache(manager: KVCacheManager, tokens, stream):
    cache = manager.create_kv_cache(None, tokens)
    assert cache.resume(stream)
    assert cache.resize(len(tokens))
    return cache


def test_release_block_pages_frees_the_range_and_keeps_the_rest():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = int(manager.get_layer_group_id(0))
    try:
        free0 = _free(manager)
        cache = _cache(manager, list(range(100, 132)), stream)  # 8 full blocks
        before = [int(i) for i in cache.get_base_page_indices(fa)]
        assert len(before) == 8 and BAD_PAGE_INDEX not in before
        held = free0 - _free(manager)
        assert cache.release_block_pages(fa, 2, 5) == 3
        after = [int(i) for i in cache.get_base_page_indices(fa)]
        assert after[2:5] == [BAD_PAGE_INDEX] * 3
        assert after[:2] == before[:2] and after[5:] == before[5:]  # the rest stays where it was
        assert _free(manager) == free0 - held + 3
        assert cache.release_block_pages(fa, 2, 5) == 0  # idempotent
        assert cache.release_block_pages(fa, 6, 100) == 2  # clamped to the blocks it has
        cache.close()
        assert _free(manager) == free0  # the rest at close; nothing freed twice
    finally:
        manager.shutdown()


def test_released_pages_go_to_others_and_the_holder_still_closes_cleanly():
    """A released slot may serve another request at once; the holder's remaining pages never do."""
    manager = _manager(quota=1 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = int(manager.get_layer_group_id(0))
    try:
        free0 = _free(manager)
        first = _cache(manager, list(range(0, 32)), stream)
        assert first.release_block_pages(fa, 0, 4) == 4
        remaining = set(int(i) for i in first.get_base_page_indices(fa)[4:])
        others = []
        while True:  # fill the pool: the released slots must be handed out too
            cache = manager.create_kv_cache(None, list(range(1000 + 16 * len(others), 1016 + 16 * len(others))))
            if not cache.resume(stream) or not cache.resize(16):
                cache.close()
                break
            others.append(cache)
        taken = [int(i) for c in others for i in c.get_base_page_indices(fa)]
        assert others and not (set(taken) & remaining) and len(taken) == len(set(taken))
        for c in others:
            c.close()
        first.close()
        assert _free(manager) == free0
    finally:
        manager.shutdown()


def test_release_block_pages_refuses_window_groups_and_inactive_caches():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    swa = int(manager.get_layer_group_id(1))
    fa = int(manager.get_layer_group_id(0))
    try:
        cache = _cache(manager, list(range(9, 41)), stream)
        with pytest.raises(Exception):
            cache.release_block_pages(swa, 0, 2)
        cache.suspend()
        with pytest.raises(Exception):
            cache.release_block_pages(fa, 0, 2)
        cache.close()
    finally:
        manager.shutdown()


def test_dflash_short_allocation_trips_the_check():
    """The failure mode the long-chain gate found (2097654, 17:05:01): an attention-DP dummy whose pages could not be
    allocated (the pool 0.985 full of pages held for the write-back, no live request) has a drafter block outside its
    allocation -- dflash.py's device-side check fires and the whole gen dies. The cap and the never-held reserve make
    that state impossible; this keeps the check's trip condition on record."""
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker, dflash_allocated_ctx_limit

    block = 8
    allocated = dflash_allocated_ctx_limit(torch.tensor([0, 2]), 32, block)  # a dummy with no pages, a live request
    assert allocated.tolist() == [0, 56]
    DFlashWorker._check_block_within_allocation(torch.tensor([0, 40]), allocated, block)  # within: passes
    with pytest.raises(RuntimeError):
        DFlashWorker._check_block_within_allocation(torch.tensor([7, 40]), allocated, block)  # the dummy's 7 > 0


def test_prompt_pages_stay_put_while_the_cache_grows_for_decode():
    """Pre-copy (TRTLLM_DEP_KVCM_PRECOPY, 11-21): a decoding request's prompt pages are copied to the host before it
    finishes, so the pages of its full prompt blocks must be the same ones at the finish as at the hand-off. Growing
    the cache for decode, other requests coming and going around it and another request's pages being released never
    move them (the generation rank also compares the page indices at the finish and drops a pre-copy whose pages
    moved; the gate's audit checks the bytes)."""
    manager = _manager(quota=2 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = int(manager.get_layer_group_id(0))
    try:
        cache = _cache(manager, list(range(500, 532)), stream)  # 8 full prompt blocks
        prompt = [int(i) for i in cache.get_base_page_indices(fa)][:8]
        assert len(prompt) == 8 and BAD_PAGE_INDEX not in prompt
        others = []
        for step in range(1, 33):
            assert cache.resize(32 + step)  # decode: one more token per step
            if step % 4 == 0:
                other = manager.create_kv_cache(None, list(range(5000 + 64 * step, 5032 + 64 * step)))
                if other.resume(stream) and other.resize(32):
                    others.append(other)
                else:
                    other.close()
            if step % 8 == 0 and others:
                done = others.pop(0)
                done.release_block_pages(fa, 0, 4)
                done.close()
            assert [int(i) for i in cache.get_base_page_indices(fa)][:8] == prompt
        assert len(cache.get_base_page_indices(fa)) >= 16  # it did grow
        for other in others:
            other.close()
        cache.close()
    finally:
        manager.shutdown()
