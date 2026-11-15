# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor glue of fair queueing for context admission (late binding, TLLM_ADP_CTX_LATE_BIND=<U>).

Drives the real ``_fetch_new_requests`` on an executor built without ``__init__`` (one simulated rank of an
attention-DP group; the allgather returns the other ranks' rank states as given), with the real FCFS waiting queue,
``get_from_waiting_queue`` and ``DefaultADPRouter``. Covered: with the knob off (and on an executor without the
late-binding attributes) every waiting request is popped and placed as before; with it on, a round pops at most the
summed room, places at most each rank's room, keeps the rest in the shared queue in arrival order, and puts a request
no rank could take back at the front; ``num_fetch_requests`` counts placed requests only; the first-use INFO lines
(knob on; first hold) are logged once; conversation-affinity routing turns the knob off with a warning.
"""

from types import SimpleNamespace

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as pe
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler import waiting_queue as _waiting_queue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ConversationAwareADPRouter,
    DefaultADPRouter,
    RankState,
)

pytestmark = pytest.mark.cpu_only

KNOB = "TLLM_ADP_CTX_LATE_BIND"
TP = 4
MAX_ACTIVE = 8


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    monkeypatch.setattr(pe, "merge_requests", lambda reqs, **kwargs: list(reqs))


def _dist(peers):
    """Rank 0 of TP ranks; the allgather returns rank 0's own payload and the given peers' rank states."""
    dist = SimpleNamespace(rank=0, tp_rank=0, tp_size=TP, has_cp_helix=False, cp_config={}, cp_rank=0, cp_size=1)
    dist.tp_allgather = lambda data: [list(data)] + [s.serialize() for s in peers[1:]]
    return dist


def _executor(peers, router_cls=DefaultADPRouter, slots=None, monkeypatch=None):
    ex = object.__new__(pe.PyExecutor)
    ex.enable_attention_dp = True
    ex.dist = _dist(peers)
    ex.adp_router = (router_cls(dist=ex.dist) if router_cls is DefaultADPRouter else router_cls(
        dist=ex.dist, max_sessions=8, fair_share_multiplier=2.0, new_conv_placement="least_tokens"))
    ex.enable_iter_perf_stats = False
    ex.max_num_active_requests = MAX_ACTIVE
    ex.is_benchmark_disagg = False
    ex._mm_encoder_item_scheduling_enabled = False
    ex.num_fetch_requests = 0
    ex.num_fetch_requests_cur_rank = 0
    ex._adp_light_broadcast = False
    ex._enable_non_overlap_adp_forward_intent = True
    ex.should_exclude_last_generation_logits = False
    ex._fast_request_build = False
    ex._fetch_and_enqueue_requests = lambda waiting_queue, total_num_live_requests: None
    if slots is not None:
        monkeypatch.setenv(KNOB, str(slots))
        ex._init_ctx_late_bind()
    return ex


def _peer(rank, active, unstarted):
    state = RankState(rank=rank, num_active_requests=active, num_active_tokens=1_000 * active)
    state.num_unstarted_ctx = unstarted
    return state


def _queue(n, start=0):
    q = FCFSWaitingQueue()
    # The image's FCFSWaitingQueue reads request.priority on add (its default-priority warning); the stub carries it.
    priority = getattr(_waiting_queue, "DEFAULT_REQUEST_PRIORITY", None)
    q.add_requests([RequestQueueItem(start + i, SimpleNamespace(num_input_tokens=100 + i, py_scheduling_params=None,
                                                                priority=priority))
                    for i in range(n)])
    return q


def _ids(q):
    out = []
    while q:
        out.append(q.pop_request().id)
    return out


def _local(active_unstarted, active_started=0):
    """Rank 0's own active requests: unstarted context first chunks and started ones."""
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    reqs = [SimpleNamespace(state=LlmRequestState.CONTEXT_INIT, is_first_context_chunk=True, py_orig_prompt_len=1_000)
            for _ in range(active_unstarted)]
    reqs += [SimpleNamespace(state=LlmRequestState.CONTEXT_INIT, is_first_context_chunk=False, py_orig_prompt_len=1_000)
             for _ in range(active_started)]
    return reqs


def test_knob_off_places_everything_as_before(monkeypatch):
    peers = [None, _peer(1, 3, 3), _peer(2, 0, 0), _peer(3, 1, 1)]
    q = _queue(6)
    ex = _executor(peers)  # no late-binding attributes at all (built without __init__)
    ex._fetch_new_requests(q, _local(2))
    assert len(q) == 0 and ex.num_fetch_requests == 6
    q2 = _queue(6)
    ex2 = _executor(peers, slots=0, monkeypatch=monkeypatch)
    mine2 = ex2._fetch_new_requests(q2, _local(2))
    assert len(q2) == 0 and ex2.num_fetch_requests == 6 and ex2._ctx_late_bind == 0
    assert ex._fetch_new_requests(_queue(0), _local(2)) == [] and mine2 is not None


def test_late_binding_pops_the_room_and_keeps_the_rest_in_order(monkeypatch):
    infos = []
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    # U = 2; rank 0 (local) holds 2 unstarted, rank 1 none, rank 2 one, rank 3 two: room [0, 2, 1, 0].
    peers = [None, _peer(1, 1, 0), _peer(2, 2, 1), _peer(3, 2, 2)]
    ex = _executor(peers, slots=2, monkeypatch=monkeypatch)
    assert any(f"{KNOB}=2" in m and "fair queueing" in m for m in infos)
    q = _queue(6)
    mine = ex._fetch_new_requests(q, _local(2))
    assert mine == [] and ex.num_fetch_requests == 3
    assert _ids(q) == [3, 4, 5]  # the rest wait in arrival order
    assert sum("first hold" in m for m in infos) == 1
    ex._fetch_new_requests(_queue(6, start=10), _local(2))
    assert sum("first hold" in m for m in infos) == 1  # logged once


def test_a_request_no_rank_can_take_goes_back_to_the_front(monkeypatch):
    # Rank 0 already holds 5 requests (the busiest); fair share caps it at 5, so its room of 2 cannot be used.
    peers = [None, _peer(1, 0, 0), _peer(2, 0, 2), _peer(3, 0, 2)]
    ex = _executor(peers, slots=2, monkeypatch=monkeypatch)
    q = _queue(6)
    mine = ex._fetch_new_requests(q, _local(0, active_started=5))
    # Four popped (the summed room); rank 1 took two (the default router places the longest first: 3 and 2);
    # 0 and 1 go back to the front, ahead of 4 and 5.
    assert mine == [] and ex.num_fetch_requests == 2
    assert _ids(q) == [0, 1, 4, 5]


def test_conversation_affinity_turns_late_binding_off(monkeypatch):
    warnings = []
    monkeypatch.setattr(pe.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))
    peers = [None, _peer(1, 0, 0), _peer(2, 0, 0), _peer(3, 0, 0)]
    ex = _executor(peers, router_cls=ConversationAwareADPRouter, slots=2, monkeypatch=monkeypatch)
    assert ex._ctx_late_bind == 0 and any(KNOB in m for m in warnings)
