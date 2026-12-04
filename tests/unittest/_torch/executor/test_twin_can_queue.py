# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor._twin_can_queue on executor stubs (no GPU): one exchange per iteration, at its first _can_queue, with the
requests a KV connector will park counted out; the connector's second _can_queue keeps the verdict."""

import socket
import threading
import types

import pytest

from tensorrt_llm._torch.pyexecutor import twin_lockstep as tl
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor


def _twin(inst, sock):
    t = object.__new__(tl.Twin)
    t.instance, t.local_rank, t.local_size = inst, 0, 8
    t.channel, t._sock, t._pair_pg = "socket", sock, None
    t.band = (8, 31)
    t.exchange_us, t.gone, t.seq, t.iterations = [], False, 0, 0
    t.lockstep_steps = t.pads = t.eager_steps = t.both_idle = 0
    t._report_every, t._trace = 0, None
    return t


class _Req(types.SimpleNamespace):
    pass


class _Batch:
    def __init__(self, gen=0, ctx=0):
        self.generation_requests = [_Req(is_attention_dp_dummy=False, py_request_id=i + 1) for i in range(gen)]
        self.context_requests = [_Req(is_attention_dp_dummy=False, py_request_id=100 + i) for i in range(ctx)]

    def all_requests(self):
        return self.context_requests + self.generation_requests

    @property
    def batch_size(self):
        return len(self.context_requests) + len(self.generation_requests)


def _executor(twin, parked=0):
    ex = object.__new__(PyExecutor)
    ex._twin = twin
    ex._head_split = None
    ex.kv_connector_manager = types.SimpleNamespace(
        capacity_only=False, count_scheduled_requests_pending_load=lambda batch: parked)
    ex._twin_can_pad = lambda: True
    ex.pads = []
    ex._twin_pad = lambda batch: (ex.pads.append(1), batch.generation_requests.append(
        _Req(is_attention_dp_dummy=True, py_request_id=0)))
    return ex


def _first_both(ea, eb, ba, bb):
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("b", eb._twin_can_queue(bb)))
    ea._twin_fresh = eb._twin_fresh = True
    th.start()
    out["a"] = ea._twin_can_queue(ba)
    th.join(5)
    return out["a"], out["b"]


def test_parked_requests_are_counted_out_and_second_call_keeps_the_verdict():
    tl.set_lockstep_graphs(True)
    sa, sb = socket.socketpair()
    ea, eb = _executor(_twin(0, sa), parked=2), _executor(_twin(1, sb))
    # side A: 2 context requests the connector parks + 12 generation rows -> pure generation for the exchange
    ba, bb = _Batch(gen=12, ctx=2), _Batch(gen=10)
    (qa, _), (qb, _) = _first_both(ea, eb, ba, bb)
    assert qa and qb and ea._twin_last_step.lockstep and ea._twin_last_step.pad_batch == 12
    # the connector parks the two context requests; the second call exchanges nothing (side B never calls again)
    ba.context_requests = []
    assert ea._twin_can_queue(ba) == (True, True)
    assert ea._twin.iterations == 1


def test_all_parked_pads_and_an_unpredicted_empty_batch_raises():
    sa, sb = socket.socketpair()
    ea, eb = _executor(_twin(0, sa), parked=3), _executor(_twin(1, sb))
    ba, bb = _Batch(ctx=3), _Batch(gen=16)
    (qa, _), (qb, _) = _first_both(ea, eb, ba, bb)
    assert qa and qb and ea.pads == [1]  # nothing of A's would forward: it pads for the lockstep step
    ba.context_requests = []
    assert ea._twin_can_queue(ba) == (True, True)  # the pad dummy keeps the batch
    # an emptied lockstep batch the prediction did not see
    sa2, sb2 = socket.socketpair()
    ea2, eb2 = _executor(_twin(0, sa2), parked=0), _executor(_twin(1, sb2))
    ba2, bb2 = _Batch(gen=9), _Batch(gen=9)
    _first_both(ea2, eb2, ba2, bb2)
    ba2.generation_requests = []
    with pytest.raises(RuntimeError, match="emptied a lockstep batch"):
        ea2._twin_can_queue(ba2)
