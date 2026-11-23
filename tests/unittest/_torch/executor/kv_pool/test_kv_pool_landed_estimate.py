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
"""What the pool connector's prefix estimate says once a request's pool load landed (TRTLLM_KV_POOL), on CPU.

The V2 scheduler retakes a landed pool request's uncached-prompt estimate (test_scheduler_v2_pool_landed_estimate.py);
this is what it gets: the real leader (MooncakeStoreConnectorScheduler) over the real CtxPool, directory and mover
(ctx_fakes.World). The estimate is the prefix the load placed -- with the directory's answer in late (the first
estimate, before it, is 0), after an M4 move, after a resume inside a deeper end's tail -- so the request is priced by
its uncached tokens. And the opposite error: a request restarting from its prompt (offered nothing by the connector)
is estimated at 0 in pool mode, never by a prefix it will not load; the store's estimate is unchanged.
"""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import pytest
from test_kv_pool_ctx_connector_hooks import (BAD, FA, TPB, WIN, PoolWorker,  # noqa: F401
                                               MooncakeStoreConnectorScheduler, PrefixLoad, SchedulerOutput,
                                               hashes_of, llm_args, make_request, pool_world, store, store_config)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager

pytestmark = pytest.mark.cpu_only


def land(w, scheduler, request, tokens, hit, windows):
    """Reserve `hit` blocks, build the load, bind, load and verify it: the load landed."""
    assert scheduler.reserve_prefix(request, 0, 7) == (hit * TPB, True)
    output = SchedulerOutput(prefix_loads=[PrefixLoad(7, 1, 0, hit * TPB, True,
                                                      [windows, list(range(len(tokens) // TPB + 1))], tokens, None)])
    pages = scheduler.build_connector_meta(output).prefix_loads[0].transfers.pages
    w.pump()  # the bind
    result = w.pool.load(1, [(p.layer_group_id, p.block_hash, p.page_index) for p in pages], w.load_copier)
    assert result.ok and w.pool.verdict(1).ok
    w.pump()  # the verdict's and an M4 move's messages


@pytest.mark.parametrize("move", [False, True], ids=["copy", "m4_move"])
def test_a_landed_request_is_estimated_at_the_prefix_its_load_placed(store_config, monkeypatch, move):
    w = pool_world(monkeypatch, load_is_move=move)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args())
        scheduler._worker = PoolWorker(w.pool)
        tokens = list(range(13 * TPB + 2))
        hashes = hashes_of(tokens)
        store(w, hashes, 10)
        request = make_request(1, tokens, urid=501)
        assert scheduler.estimate_prefix_tokens(request, 0) == 0  # the answer is not in: the lookup is queued
        w.pump()  # the answer comes in late
        assert scheduler.estimate_prefix_tokens(request, 0) == 10 * TPB
        land(w, scheduler, request, tokens, 10, [BAD] * 6 + [30 + b for b in range(6, 14)])
        request.context_current_position = 10 * TPB
        assert scheduler.estimate_prefix_tokens(request, 0) == 10 * TPB  # the uncached tokens: len(tokens) - 10 blocks
    finally:
        w.close()


def test_after_a_resume_inside_a_deeper_end_s_tail_the_estimate_is_the_resumed_prefix(store_config, monkeypatch):
    tail = 3
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL", "1")
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL_TOKENS", str(tail * TPB))
    monkeypatch.delenv("TRTLLM_KV_POOL_REWIND_TAIL", raising=False)
    w = pool_world(monkeypatch)
    try:
        scheduler = MooncakeStoreConnectorScheduler(llm_args(rewind_tokens=16))
        scheduler._worker = PoolWorker(w.pool)
        old = list(range(12 * TPB))
        w.store(hashes_of(old), 12, win=scheduler._pool_window_blocks(12))
        tokens = old[:10 * TPB] + [1000 + i for i in range(3 * TPB + 2)]  # blocks 10, 11 rewritten: resume inside
        request = make_request(1, tokens, urid=501)
        assert scheduler.pool_pending_answers([request]) == [request]
        w.pump()
        assert scheduler.pool_pending_answers([request]) == []
        land(w, scheduler, request, tokens, 10, [BAD] * 6 + [30 + x for x in range(6, 14)])
        request.context_current_position = 10 * TPB
        assert scheduler.estimate_prefix_tokens(request, 0) == 10 * TPB
    finally:
        w.close()


class Leader:
    """A connector leader whose estimate offers 40 tokens; `pool`: in pool mode (it has a context pool)."""

    def __init__(self, pool):
        self._kv_pool = object() if pool else None

    def estimate_prefix_tokens(self, request, local_end):
        return 40


@pytest.mark.parametrize("pool", [False, True], ids=["store", "pool"])
def test_a_restarting_request_is_never_priced_by_a_prefix_it_will_not_load(pool):
    """A bad verdict, a failed or lost load: the executor marks the request no-offer before the scheduler retakes its
    estimate. In pool mode the estimate is 0 then (its lookup answer may still be held for it); the store's estimate
    is mainline's (the off arm is unchanged)."""
    manager = SimpleNamespace(capacity_only=False, enable_attention_dp=True, scheduler=Leader(pool),
                              _no_offer_request_ids=set())
    request = SimpleNamespace(request_id=7, is_dummy=False, is_dummy_request=False)
    estimate = KvCacheConnectorManager.estimate_prefix_tokens
    assert estimate(manager, request, 0) == 40
    manager._no_offer_request_ids.add(7)
    assert estimate(manager, request, 0) == (0 if pool else 40)
