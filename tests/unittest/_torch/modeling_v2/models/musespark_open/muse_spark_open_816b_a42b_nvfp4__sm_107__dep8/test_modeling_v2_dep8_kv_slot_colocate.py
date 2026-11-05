# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path kv_slot_colocate: the executor hook and the manager it builds.

CPU (the hook, ``kernels.kv_slot_colocate.KvSlotColocate``):

* for the image's ``KVCacheManagerV2`` it answers one subclass with ``KvColocateMixin`` (the same class
  for every manager the executor builds); for any other resolved class, and for a KV cache config that
  rebalances the pools, it keeps the resolved class;
* the plan's executor hooks carry it as ``RuntimeHooks.kv_cache_manager_class``.

GPU (a real KV cache manager V2 of the checkpoint's 16 global layers, FP8, 32-token pages):

* inert unless requested: the image's class keeps the image's order on any library (``kv_offset`` 1,
  two mapping columns);
* with engine edit E2's libth_common.so loaded (the rebuilt libraries mounted), the subclass co-locates
  the pool: ``kv_offset`` 4, V = K + 128 KiB for every layer, a third mapping column with the K page
  offsets 0, 1, 2, 3, 8, 9, 10, 11, ..., 27, ``get_buffers`` based at each layer's K page; without it
  (the image's libraries) the manager stays in the image's order and reports no co-located pool;
* the order variable is never left set after a construction;
* the split-KV path's KV view (``global_decode_splitkv``, ported to the third column) bases each layer
  at the pool pointer + its K page offset and shifts the V view by ``kv_offset``.
"""

from __future__ import annotations

import os
import types

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    runtime,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    kv_slot_colocate,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate import (  # noqa: E501
    manager as kv_manager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

NUM_LAYERS = 62
GLOBAL_LAYERS = [i for i in range(NUM_LAYERS) if i % 4 == 1]
KV_HEADS, HEAD_DIM, PAGE = 16, 64, 32
PAGE_BYTES = KV_HEADS * PAGE * HEAD_DIM
#: K page offsets of the 16 global layers in the co-located order K(4a..4a+3) V(4a..4a+3).
COLOCATED_K_PAGES = [8 * (i // 4) + i % 4 for i in range(16)]


# --------------------------------------------------------------------------
# CPU: the hook
# --------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_the_hook_answers_one_colocated_subclass_of_kv_cache_manager_v2():
    hook = kv_slot_colocate.KvSlotColocate()
    config = types.SimpleNamespace(enable_kv_pool_rebalance=False)
    first, second = hook(KVCacheManagerV2, config), hook(KVCacheManagerV2, config)
    assert first is second
    assert issubclass(first, KVCacheManagerV2) and first is not KVCacheManagerV2
    assert issubclass(first, kv_manager.KvColocateMixin)


@pytest.mark.cpu_only
def test_the_hook_keeps_another_class_and_a_rebalancing_config():
    hook = kv_slot_colocate.KvSlotColocate()

    class Other(KVCacheManagerV2):
        pass

    assert hook(Other, types.SimpleNamespace(enable_kv_pool_rebalance=False)) is Other
    assert hook(KVCacheManagerV2, types.SimpleNamespace(enable_kv_pool_rebalance=True)) is KVCacheManagerV2


@pytest.mark.cpu_only
def test_the_plan_declares_the_hook():
    hooks = runtime.make_runtime_hooks(object(), dispatch.plan_of("kv_slot_colocate"))
    assert isinstance(hooks.kv_cache_manager_class, kv_slot_colocate.KvSlotColocate)
    assert hooks.context_admission is None
    both = runtime.make_runtime_hooks(object(), dispatch.plan_of("kv_slot_colocate", "adp_context_admission"))
    assert both.kv_cache_manager_class is not None and both.context_admission is not None


# --------------------------------------------------------------------------
# GPU: the manager
# --------------------------------------------------------------------------


def _manager(cls, max_tokens=65536):
    import tensorrt_llm
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType
    return cls(
        KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=False),
        cache_type.SELF,
        num_layers=len(GLOBAL_LAYERS),
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        tokens_per_block=PAGE,
        max_seq_len=8192,
        max_batch_size=8,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.float8_e4m3fn),
        layer_mask=[i in GLOBAL_LAYERS for i in range(NUM_LAYERS)],
    )


def _addresses(manager, local):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import PageIndexMode, Role

    k = manager.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.SHARED)
    v = manager.impl.get_mem_pool_base_address(local, Role.VALUE, PageIndexMode.SHARED)
    return k, v


def _close(manager):
    shutdown = getattr(manager, "shutdown", None)
    if shutdown is not None:
        shutdown()


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")


def test_the_image_class_keeps_the_image_order():
    _gpu()
    manager = _manager(KVCacheManagerV2)
    try:
        assert manager.kv_cache_pool_mapping.shape[1] == 2
        assert int(manager.kv_offset[0]) == 1
        for local in range(len(GLOBAL_LAYERS)):
            k, v = _addresses(manager, local)
            assert v - k == PAGE_BYTES
        assert kv_manager.KV_GROUP_ENV not in os.environ
    finally:
        _close(manager)


def test_the_colocated_class_reorders_the_pool_with_the_rebuilt_libraries():
    _gpu()
    cls = kv_slot_colocate.KvSlotColocate()(KVCacheManagerV2, types.SimpleNamespace(enable_kv_pool_rebalance=False))
    before = os.environ.get(kv_manager.KV_GROUP_ENV)
    manager = _manager(cls)
    try:
        assert os.environ.get(kv_manager.KV_GROUP_ENV) == before
        if not kv_slot_colocate.engine_reads_k_page_offset():
            # The image's libraries: nothing reordered, the image's order and two columns.
            assert manager.kv_colocated_pools() == {}
            assert manager.kv_cache_pool_mapping.shape[1] == 2
            assert int(manager.kv_offset[0]) == 1
            pytest.skip("the image's libth_common.so is loaded: the co-located order needs the rebuilt libraries")
        assert manager.kv_colocated_pools() == {0: 4}
        assert int(manager.kv_offset[0]) == 4
        assert manager.kv_cache_pool_mapping.shape[1] == 3
        assert [manager.kv_layer_k_page_offset(local) for local in range(16)] == COLOCATED_K_PAGES
        base = int(manager.kv_cache_pool_pointers[0].reshape(-1)[0])
        for local, layer in enumerate(GLOBAL_LAYERS):
            k, v = _addresses(manager, local)
            assert v - k == 4 * PAGE_BYTES
            assert k - base == COLOCATED_K_PAGES[local] * PAGE_BYTES
            assert manager.get_buffers(layer, kv_layout="HND").data_ptr() == k
            assert (k >> 17) & 1 == 0  # address bit 17 clear on K, so V = K + 2^17 flips only bit 17
    finally:
        _close(manager)


def test_the_split_kv_view_reads_the_k_page_column():
    """The split-KV path's view of a global layer: based at the pool pointer + the layer's K page
    offset (third column when written, else layer-in-pool x 2), V shifted by kv_offset."""
    _gpu()
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_decode_splitkv import (  # noqa: E501
        decode,
    )

    cls = kv_slot_colocate.KvSlotColocate()(KVCacheManagerV2, types.SimpleNamespace(enable_kv_pool_rebalance=False))
    for manager_cls in (KVCacheManagerV2, cls):
        manager = _manager(manager_cls)
        try:
            base = int(manager.kv_cache_pool_pointers[0].reshape(-1)[0])
            kv_offset = int(manager.kv_offset[0])
            for local, layer in enumerate(GLOBAL_LAYERS):
                attention = types.SimpleNamespace(layer_idx=layer, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM)
                path = object.__new__(decode.LayerDecode)
                path._kv = None
                view = path._kv_view(attention, manager)
                assert view, f"layer {layer}: no view"
                got_local, pool, halves, k_view, v_view = view
                row = manager.kv_cache_pool_mapping[got_local].tolist()
                k_page = row[2] if len(row) >= 3 and row[2] >= 0 else row[1] * 2
                assert (got_local, pool) == (local, 0)
                assert halves.data_ptr() == base + k_page * PAGE_BYTES
                assert v_view.data_ptr() - k_view.data_ptr() == kv_offset * PAGE_BYTES
        finally:
            _close(manager)
