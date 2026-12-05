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
"""Early generation-server hints (TRTLLM_DISAGG_GEN_HINT): chosen at context dispatch without a reservation, honored
at generation routing while within the slack, broken otherwise; and the protocol fields stay off the wire unset."""

import asyncio

from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams
from tensorrt_llm.serve.router import LoadBalancingRouter


def _req(i):
    return CompletionRequest(model="m", prompt=f"p{i}")


def test_hints_spread_and_reserve_nothing():
    asyncio.run(_hints_spread_and_reserve_nothing())


async def _hints_spread_and_reserve_nothing():
    router = LoadBalancingRouter(server_role=None, servers=["g1", "g2", "g3"], use_tokens=False)
    hints = [await router.hint_server() for _ in range(3)]
    assert sorted(hints) == ["g1", "g2", "g3"]  # outstanding hints count as load for the next hint
    assert all(router._get_server_load(s) == 0 for s in ["g1", "g2", "g3"])  # no reservation


def test_hint_honored_within_slack_broken_beyond():
    asyncio.run(_hint_honored_within_slack_broken_beyond())


async def _hint_honored_within_slack_broken_beyond():
    router = LoadBalancingRouter(server_role=None, servers=["g1", "g2"], use_tokens=False)
    hint = await router.hint_server()
    other = "g2" if hint == "g1" else "g1"
    # the hinted server took one more request meanwhile: within slack 1 it is still used
    await router.get_next_server(_req(100), exclude_server=other)
    server, info = await router.get_hinted_server(_req(1), hint, slack=1)
    assert server == hint and info["hint"] == "honored"
    # now it leads by 2 > slack: the request goes to the least loaded one
    hint2 = hint
    router.__dict__.setdefault("_gen_hint_counts", {})[hint2] = 1
    server, info = await router.get_hinted_server(_req(2), hint2, slack=1)
    assert server == other and info["hint"] == "broken"
    assert router._gen_hint_counts[hint2] == 0  # the hint was consumed either way


def test_protocol_fields_absent_unless_set():
    p = DisaggregatedParams(request_type="context_only")
    dumped = p.model_dump(mode="json", exclude_unset=True)
    assert not {"gen_server_hint", "prefix_stream_blocks", "retry_of"} & set(dumped)
    p.gen_server_hint = "g1"
    p.retry_of = 42
    dumped = p.model_dump(mode="json", exclude_unset=True)
    assert dumped["gen_server_hint"] == "g1" and dumped["retry_of"] == 42


def test_fields_reach_the_engine_and_only_set_ones_come_back():
    """The context worker's engine gets the hint and retry_of (LLM-API params); a response carries retry_of /
    prefix_stream_blocks back only when they are set, so the wire is unchanged otherwise."""
    from tensorrt_llm.serve.openai_protocol import to_disaggregated_params, to_llm_disaggregated_params

    p = DisaggregatedParams(request_type="context_only", disagg_request_id=9, gen_server_hint="g2", retry_of=9)
    llm = to_llm_disaggregated_params(p)
    assert (llm.gen_server_hint, llm.retry_of, llm.prefix_stream_blocks) == ("g2", 9, None)
    back = to_disaggregated_params(llm).model_dump(mode="json", exclude_unset=True)
    assert back["retry_of"] == 9 and "prefix_stream_blocks" not in back and "gen_server_hint" not in back
    plain = to_disaggregated_params(to_llm_disaggregated_params(DisaggregatedParams(request_type="context_only")))
    assert not {"retry_of", "prefix_stream_blocks"} & set(plain.model_dump(mode="json", exclude_unset=True))


def test_server_id_comes_from_server_info_and_reaches_the_engine():
    """The router names a server by the id its ranks declare (/server_info instance_name, reported with prefix
    streaming on) next to its address (gen_server_hint stays the address); unknown: no id."""
    from tensorrt_llm.serve.openai_protocol import to_llm_disaggregated_params

    router = LoadBalancingRouter(server_role=None, servers=["g1", "g2"], use_tokens=False)
    router._server_info["g1"] = {"instance_name": "uuid-g1", "disaggregated_params": {}}
    assert router.server_instance_name("g1") == "uuid-g1"
    assert router.server_instance_name("g2") is None and router.server_instance_name("g3") is None
    p = DisaggregatedParams(request_type="context_only", gen_server_hint="g1", gen_server_id="uuid-g1", gen_rank_hint=3)
    llm = to_llm_disaggregated_params(p)
    assert (llm.gen_server_hint, llm.gen_server_id, llm.gen_rank_hint) == ("g1", "uuid-g1", 3)
    assert "gen_server_id" not in DisaggregatedParams(request_type="context_only").model_dump(mode="json",
                                                                                              exclude_unset=True)


def test_fleet_workers_learn_instance_names_from_the_coordinator():
    """A fleet worker's routers mirror the coordinator's server list and never fetch /server_info; the coordinator's
    cluster info carries the servers' instance names, so a worker still names a hinted server by its id."""
    from unittest.mock import AsyncMock

    from tensorrt_llm.llmapi.disagg_utils import CtxGenServerConfig, DisaggServerConfig, RouterConfig, ServerRole
    from tensorrt_llm.serve.disagg_coordinator import CoordinatorClient, DisaggCoordinatorService
    from tensorrt_llm.serve.router import CoordinatorDelegatingRouter

    owner_gen = LoadBalancingRouter(server_role=None, servers=["gen:8001", "gen:8002"], use_tokens=False)
    owner_gen._server_info = {"gen:8001": {"instance_name": "uuid-1"}, "gen:8002": {"tokens_per_block": 32}}
    owner_ctx = LoadBalancingRouter(server_role=None, servers=["ctx:8000"], use_tokens=False)
    svc = object.__new__(DisaggCoordinatorService)
    svc._ctx_router, svc._gen_router, svc._disagg_cluster_manager = owner_ctx, owner_gen, None
    svc.is_ready = AsyncMock(return_value=True)
    info = asyncio.run(svc.cluster_info())
    assert info["server_instance_names"] == {"context": {}, "generation": {"gen:8001": "uuid-1"}}

    config = DisaggServerConfig(
        server_configs=[CtxGenServerConfig(type="ctx", hostname="ctx", port=8000),
                        CtxGenServerConfig(type="gen", hostname="gen", port=8001),
                        CtxGenServerConfig(type="gen", hostname="gen", port=8002)],
        ctx_router_config=RouterConfig(type="load_balancing", server_role=ServerRole.CONTEXT, args={}),
        gen_router_config=RouterConfig(type="load_balancing", server_role=ServerRole.GENERATION, args={}),
    )
    client = CoordinatorClient("http://coordinator", config)
    assert isinstance(client.gen_router, CoordinatorDelegatingRouter)
    assert client.gen_router.server_instance_name("gen:8001") is None  # the worker's own routers fetched nothing

    async def apply():
        await client._apply_cluster_info(info)
        await client.stop()

    asyncio.run(apply())
    assert client.gen_router.server_instance_name("gen:8001") == "uuid-1"
    assert client.gen_router.server_instance_name("gen:8002") is None
    owner_gen._server_info = {}  # no server reports a name: the key is left out
    assert "server_instance_names" not in asyncio.run(svc.cluster_info())
