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
    assert "gen_server_hint" not in dumped and "prefix_stream_blocks" not in dumped
    p.gen_server_hint = "g1"
    assert p.model_dump(mode="json", exclude_unset=True)["gen_server_hint"] == "g1"
