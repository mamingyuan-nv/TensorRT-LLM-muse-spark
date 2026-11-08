# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""F2: the attention-DP padding reserve of PyExecutor (default on with attention DP).

A rank whose pool cannot allocate its empty-batch padding dummy schedules an empty batch, and ``_can_queue`` then vetoes
the forward on every attention-DP rank. Each rank therefore parks that very dummy (``ADP_PAD_RESERVE_REQUEST_ID``) and
the empty-batch pad takes it over when its own allocation fails. Covered here, with the stub executor of
test_py_executor.py:

* a full rank still pads (allocation failure, or a full speculative pool); the batch carries the reserve;
* a rolled-back pad (the fleet still cannot queue) parks the reserve again instead of freeing it;
* the reserve is acquired only when it can be allocated, outside warmup, once, and never enters active_requests;
* with room, the padding calls equal the reserve-off ones; no attention DP or the env off: no reserve.
No GPU required (the real-manager test is test_py_executor_adp_pad_reserve_real_manager.py).
"""

import importlib.util
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import NoFreeSlotsError
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

_spec = importlib.util.spec_from_file_location("_tpe_stub", Path(__file__).with_name("test_py_executor.py"))
_tpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tpe)
_GEN = _tpe._STATE_GENERATION_IN_PROGRESS
RESERVE = pe.ADP_PAD_RESERVE_REQUEST_ID
DUMMY = pe.ATTENTION_DP_DUMMY_REQUEST_ID


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(pe.ADP_PAD_RESERVE_ENV, raising=False)
    return monkeypatch


def _rank(**kwargs):
    stub = _tpe._StubADPExecutor(**kwargs)
    for helper in ("_count_schedulable_active_requests", "_has_adp_dummy_kv_capacity",
                   "_should_skip_dummy_for_benchmark_disagg"):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    stub.active_requests = [_tpe._make_adp_request(_GEN)]
    stub.expected_num_active_requests = 1
    return stub


def _full_pool(stub):
    """The dummy's own allocation fails; the reserve, already allocated, is untouched."""
    real = stub.kv_cache_manager.add_dummy_requests.side_effect

    def add(**kwargs):
        if kwargs["request_ids"] == [DUMMY]:
            stub.add_dummy_calls.append(kwargs)
            return None
        return real(**kwargs)

    stub.kv_cache_manager.add_dummy_requests.side_effect = add


def _calls(stub, rid):
    return [c for c in stub.add_dummy_calls if c["request_ids"] == [rid]]


def test_the_reserve_is_the_empty_batch_dummy_allocated_once_outside_active_requests():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert len(_calls(stub, RESERVE)) == 1
    call = _calls(stub, RESERVE)[0]
    assert call["is_gen"] is True and call["token_nums"] is None and call["prepare_resource"] is True
    assert call["max_num_draft_tokens"] == stub.max_total_draft_tokens
    assert stub._adp_pad_reserve is not None
    assert all(r.py_request_id != RESERVE for r in stub.active_requests)


def test_no_reserve_when_it_cannot_be_allocated_in_warmup_without_attention_dp_or_with_the_env_off(clean_env):
    failed = _rank()
    failed.kv_cache_manager.add_dummy_requests.side_effect = lambda **kw: None
    PyExecutor._acquire_adp_pad_reserve(failed)
    warm = _rank(is_warmup=True)
    PyExecutor._acquire_adp_pad_reserve(warm)
    no_adp = _rank(enable_attention_dp=False)
    PyExecutor._acquire_adp_pad_reserve(no_adp)
    clean_env.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    off = _rank()
    PyExecutor._acquire_adp_pad_reserve(off)
    for stub in (failed, warm, no_adp, off):
        assert getattr(stub, "_adp_pad_reserve", None) is None
    for stub in (warm, no_adp, off):
        assert _calls(stub, RESERVE) == []


def test_a_full_rank_pads_its_empty_batch_with_the_reserve():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    _full_pool(stub)
    scheduled = ScheduledRequests()

    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert len(_calls(stub, DUMMY)) == 1  # its own allocation was tried first
    assert scheduled.batch_size == 1 and scheduled.generation_requests == [reserve]
    assert reserve.is_attention_dp_dummy is True and reserve in stub.active_requests
    assert stub._adp_pad_reserve is None and stub._pending_adp_dummy_request is reserve
    stub.kv_cache_manager.free_resources.assert_not_called()


def test_a_full_speculative_pool_is_padded_with_the_reserve_and_its_slot():
    stub = _rank()
    spec = Mock()
    stub.resource_manager.get_resource_manager.return_value = spec
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    spec.add_dummy_requests.side_effect = NoFreeSlotsError("slots full")
    scheduled = ScheduledRequests()

    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert scheduled.generation_requests == [reserve] and stub._adp_pad_reserve is None
    freed = [c.args[0] for c in stub.kv_cache_manager.free_resources.call_args_list]
    assert [r.py_request_id for r in freed] == [DUMMY]  # the new dummy is given back, the reserve kept


def test_a_rolled_back_pad_parks_the_reserve_again():
    stub = _rank()
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    _full_pool(stub)
    PyExecutor._pad_empty_attention_dp_batch(stub, ScheduledRequests())

    PyExecutor._finalize_adp_dummy_allocation(stub, False)  # another rank still could not queue

    assert stub._adp_pad_reserve is reserve and reserve not in stub.active_requests
    assert reserve.is_attention_dp_dummy is False
    stub.kv_cache_manager.free_resources.assert_not_called()


def test_without_a_reserve_a_full_rank_degrades_as_before():
    stub = _rank()
    _full_pool(stub)
    scheduled = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)
    assert scheduled.batch_size == 0 and stub._pending_adp_dummy_request is None


def test_with_room_the_padding_calls_equal_the_reserve_off_ones(clean_env):
    def padding(env_off):
        if env_off:
            clean_env.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
        else:
            clean_env.delenv(pe.ADP_PAD_RESERVE_ENV, raising=False)
        stub = _rank()
        PyExecutor._acquire_adp_pad_reserve(stub)
        scheduled = ScheduledRequests()
        PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)
        dummy = scheduled.generation_requests[0]
        return _calls(stub, DUMMY), scheduled.batch_size, dummy.py_request_id, stub.kv_cache_manager.free_resources.call_count

    on, off = padding(False), padding(True)
    assert on == off and on[1] == 1 and on[2] == DUMMY and on[3] == 0  # the reserve is never touched with room


def test_the_reserve_id_is_distinct_from_every_other_permanent_id():
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm

    ids = {RESERVE, DUMMY, kvm.CUDA_GRAPH_DUMMY_REQUEST_ID, kvm._GUARD_PAGE_REQUEST_ID}
    assert len(ids) == 4
    assert RESERVE < kvm.CUDA_GRAPH_DUMMY_REQUEST_ID - (1 << 20)
