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
"""Generation rank hints (E1'): the router names an attention-DP rank of the hinted generation server
(DisaggregatedParams.gen_rank_hint); the generation server's held-KV placement takes it when that rank is open and
within the slack (TLLM_ADP_GEN_RANK_HINT_SLACK requests) of the rank its key picks, else places as usual and counts the
hint broken. Every rank decides the same: the rule reads only the request and the gathered rank states, and the light
broadcast's view carries the hint."""

import asyncio
import pickle

import pytest

from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.request_utils import light_request_queue_item
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter, RankHintStats
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.serve.router import LoadBalancingRouter

pytestmark = pytest.mark.cpu_only


def _item(rid, tokens, hint=None):
    req = trtllm.Request(input_token_ids=list(range(1, tokens + 1)), max_tokens=4)
    req.py_conversation_params = None
    req.py_disaggregated_params = DisaggregatedParams(request_type="generation_only", gen_rank_hint=hint)
    return RequestQueueItem(rid, req)


def _place(items, counts, held, cap=4, slack=1.0, stats=None, group=1):
    placement = {r: [] for r in range(len(counts))}
    stats = stats if stats is not None else RankHintStats()
    placed, _ = DefaultADPRouter._place_by_held_kv(items, placement, list(counts), list(held), cap, cap,
                                                   rank_hint_slack=slack, hint_stats=stats, rank_hint_group=group)
    return {r: [i.id for i in v] for r, v in placed.items()}, stats


def test_hint_honored_within_slack():
    # rank 1 is the key's pick (fewer requests); rank 0 is one request's share above it: within slack 1
    placed, st = _place([_item(1, 100, hint=0)], counts=[1, 0], held=[0, 0])
    assert placed == {0: [1], 1: []} and (st.honored, st.broken_load, st.broken_closed) == (1, 0, 0)
    placed, st = _place([_item(1, 100)], counts=[1, 0], held=[0, 0])  # without a hint the key picks rank 1
    assert placed == {0: [], 1: [1]} and st.honored == 0


def test_hint_broken_beyond_slack_or_on_a_closed_rank():
    # rank 0 holds 3 requests' KV and slots: load 1.0 against rank 1's 0.25, past the slack of 1 request (0.25)
    placed, st = _place([_item(1, 100, hint=0)], counts=[3, 0], held=[300, 0])
    assert placed == {0: [], 1: [1]} and (st.honored, st.broken_load, st.broken_closed) == (0, 1, 0)
    placed, st = _place([_item(1, 100, hint=0)], counts=[4, 0], held=[0, 0])  # rank 0 at the cap: closed
    assert placed == {0: [], 1: [1]} and (st.honored, st.broken_load, st.broken_closed) == (0, 0, 1)
    placed, st = _place([_item(1, 100, hint=0)], counts=[3, 0], held=[300, 0], slack=4.0)  # a wider slack takes it
    assert placed == {0: [1], 1: []} and st.honored == 1


def test_group_hint_takes_the_best_rank_of_the_group():
    """A hint for rank 0 with groups of 2: rank 0 is past the slack but rank 1 (same group, same Grace) is not."""
    placed, st = _place([_item(1, 100, hint=0)], counts=[3, 1, 0, 0], held=[300, 100, 0, 0])
    assert placed[0] == [] and placed[1] == [] and st.broken_load == 1  # rank-level: broken, goes to 2 or 3
    placed, st = _place([_item(1, 100, hint=0)], counts=[3, 1, 0, 0], held=[300, 100, 0, 0], group=2)
    assert placed[1] == [1] and st.honored == 1


def test_hints_ignored_when_off():
    placed, st = _place([_item(1, 100, hint=0)], counts=[1, 0], held=[0, 0], slack=None)
    assert placed == {0: [], 1: [1]} and (st.honored, st.broken_load, st.broken_closed) == (0, 0, 0)


def test_every_rank_decides_the_same_from_the_light_view():
    """Rank 0 places from the full requests, the others from the light broadcast's views: the same placement and
    the same counts, over a round where the hints keep landing on one rank until it is past the slack."""
    def round_items():
        return [_item(10 + i, 50 + 10 * i, hint=1) for i in range(6)] + [_item(20, 80), _item(21, 300, hint=0)]

    full, st_full = _place(round_items(), counts=[0, 0, 0], held=[0, 0, 0], cap=8)
    light, st_light = _place([light_request_queue_item(i) for i in round_items()], counts=[0, 0, 0],
                             held=[0, 0, 0], cap=8)
    assert full == light
    assert (st_full.honored, st_full.broken_load, st_full.broken_closed) == (
        st_light.honored, st_light.broken_load, st_light.broken_closed)
    assert st_full.honored >= 1 and st_full.broken_load >= 1  # the round both honors and breaks hints


def test_light_view_unchanged_without_a_hint():
    light = light_request_queue_item(_item(1, 10)).request.py_disaggregated_params
    assert getattr(light, "gen_rank_hint", None) is None
    assert "gen_rank_hint" not in light.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2][1]
    hinted = light_request_queue_item(_item(1, 10, hint=3)).request.py_disaggregated_params
    assert pickle.loads(pickle.dumps(hinted)).gen_rank_hint == 3


def test_router_rank_hints_spread_and_are_consumed():
    async def go():
        router = LoadBalancingRouter(server_role=None, servers=["g1"], use_tokens=False)
        ranks = [await router.hint_rank("g1", 4) for _ in range(4)]
        assert sorted(ranks) == [0, 1, 2, 3]  # outstanding hints count: one per rank
        await router.drop_rank_hint("g1", ranks[0])
        assert await router.hint_rank("g1", 4) == ranks[0]  # the consumed one is the least hinted again

    asyncio.run(go())


# ----------------------------------------------------------------------- retries first (TLLM_DISAGG_RETRY_FIRST)
def _retry_item(rid, retry_of):
    item = _item(rid, 10)
    item.request.py_disaggregated_params = DisaggregatedParams(request_type="generation_only", retry_of=retry_of)
    return item


def _queue_after(waiting, new, retries_first):
    from tensorrt_llm._torch.pyexecutor.request_utils import enqueue_new_requests
    from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue

    q = FCFSWaitingQueue()
    q.add_requests(waiting)
    enqueue_new_requests(q, new, retries_first)
    return [i.id for i in q]


def test_retries_go_first_once_in_arrival_order():
    waiting = [_item(1, 10), _item(2, 10)]
    new = [_retry_item(5, 50), _item(6, 10), _retry_item(7, 70)]
    assert _queue_after(waiting, new, retries_first=True) == [5, 7, 1, 2, 6]
    assert _queue_after(waiting, new, retries_first=False) == [1, 2, 5, 6, 7]  # off: today's order


def test_every_rank_orders_retries_the_same_from_the_light_view():
    waiting = [_item(1, 10), _item(2, 10)]
    full = _queue_after(waiting, [_retry_item(5, 50), _item(6, 10), _retry_item(7, 70)], True)
    light_waiting = [light_request_queue_item(i) for i in (_item(1, 10), _item(2, 10))]
    light_new = [light_request_queue_item(i) for i in (_retry_item(5, 50), _item(6, 10), _retry_item(7, 70))]
    assert _queue_after(light_waiting, light_new, True) == full
    view = light_new[0].request.py_disaggregated_params
    assert view.retry_of == 50 and "retry_of" not in light_new[1].request.py_disaggregated_params.__reduce_ex__(
        pickle.HIGHEST_PROTOCOL)[2][1]
