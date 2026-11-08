# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""F2's attention-DP padding reserve against a *real* KVCacheManagerV2 (main 11-08: every full4 liveness fix shows it
ENGAGES as the pool fills).

The test_py_executor stub executor, with its KV manager replaced by a real sliding-window + full-attention manager
(host_cache_size 0, small pool). The pool is filled with generation-init requests until ``prepare_disagg_gen_init``
fails. Then the rank's empty batch is padded:

* with the reserve held, the real dummy allocation fails and the pad takes the reserve over: the batch carries it, so
  ``_can_queue`` would not veto the fleet; a rolled-back pad parks it again;
* without it, the dummy cannot be allocated and the batch stays empty -- the 994365 / 997387 veto.

It also shows that the capacity pre-check reads total capacity, not free pages (it passes on the full pool), so the
failure surfaces only at the real allocation, and that freeing the reserve to re-allocate would not work there: a new
dummy's KV cache has to pass resume's utilization gate. Allocates real KV cache pools.
"""

import gc
import importlib.util
import types
from pathlib import Path

import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import GPU_LEVEL, KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType
MAX_SEQ = 512
PROMPT = 480

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")

_spec = importlib.util.spec_from_file_location("_tpe_stub_rm", Path(__file__).with_name("test_py_executor.py"))
_tpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tpe)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(pe.ADP_PAD_RESERVE_ENV, raising=False)


@pytest.fixture
def manager():
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    mgr = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(max_tokens=2048, enable_block_reuse=False, host_cache_size=0,
                                      max_attention_window=[64, MAX_SEQ]),
        kv_cache_type=CacheType.SELF, num_layers=2, num_kv_heads=4, head_dim=64, tokens_per_block=32,
        max_seq_len=MAX_SEQ, max_batch_size=256, mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.HALF, vocab_size=32000)
    yield mgr
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


def free_pages(mgr):
    return min(stat.available for stat in mgr._get_storage_statistics(GPU_LEVEL))


def rank_with(mgr):
    stub = _tpe._StubADPExecutor()
    stub.kv_cache_manager = mgr
    for helper in ("_count_schedulable_active_requests", "_has_adp_dummy_kv_capacity",
                   "_should_skip_dummy_for_benchmark_disagg"):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    stub.active_requests = [_tpe._make_adp_request(_tpe._STATE_GENERATION_IN_PROGRESS, request_id=7)]
    stub.expected_num_active_requests = 1
    return stub


def fill(mgr):
    """Admit 480-token generation-init requests until one no longer fits (pages, well below the index-mapper slot limit),
    then grow the admitted ones a token at a time (``try_allocate_generation``) until fewer free pages remain than even
    a 1-token dummy needs (one per life cycle)."""
    held = []
    for rid in range(100, 400):
        req = LlmRequest(request_id=rid, max_new_tokens=8, input_tokens=list(range(PROMPT)),
                         sampling_config=SamplingConfig(1), is_streaming=False)
        req.state = LlmRequestState.DISAGG_GENERATION_INIT
        if not mgr.prepare_disagg_gen_init(req):
            mgr.free_resources(req)
            break
        held.append(req)
    for req in held:
        for _ in range(MAX_SEQ - PROMPT - 16):  # stay below max_seq_len (the page index buffer's length)
            if free_pages(mgr) < 2 or not mgr.try_allocate_generation(req):
                break
        if free_pages(mgr) < 2:
            break
    return held


def test_with_the_reserve_a_full_rank_still_pads(manager):
    stub = rank_with(manager)
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    assert reserve is not None
    held = fill(manager)
    assert len(held) >= 2 and free_pages(manager) < 2  # not even a 1-token dummy fits
    assert stub._has_adp_dummy_kv_capacity(None)  # the pre-check reads capacity, not free pages
    scheduled = ScheduledRequests()

    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert scheduled.batch_size == 1 and scheduled.generation_requests == [reserve]  # taken over: no veto
    assert reserve.is_attention_dp_dummy and stub._adp_pad_reserve is None
    PyExecutor._finalize_adp_dummy_allocation(stub, False)  # if the fleet still could not queue ...
    assert stub._adp_pad_reserve is reserve  # ... it is parked again, its pages kept
    PyExecutor._pad_empty_attention_dp_batch(stub, ScheduledRequests())
    for req in held + [reserve]:
        manager.free_resources(req)


def test_without_the_reserve_a_full_rank_cannot_pad(manager, monkeypatch):
    monkeypatch.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    stub = rank_with(manager)
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert getattr(stub, "_adp_pad_reserve", None) is None
    held = fill(manager)
    scheduled = ScheduledRequests()

    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert scheduled.batch_size == 0  # the empty batch that vetoes the fleet in _can_queue
    for req in held:
        manager.free_resources(req)
