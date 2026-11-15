# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Endpoint GC of the resumed-from prompt-end window (count retention N >= 2 was removed in round 4,
V/oci1109/ROUND4.md 2.3 / 2.10: the retained second end did not serve shrink turns at c200 and cost pool capacity).

The real MooncakeStoreConnectorScheduler (window stub worker, no GPU) over one conversation's turns 5 -> 10 -> 15 blocks:
each save queues the window the request resumed from, with that end on the evictor message (gc_end).
"""

from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    GcWindowWorker,
    data,
    make_llm_args,
    make_request,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import MooncakeStoreConnectorScheduler

TOKENS = list(range(20 * TOKENS_PER_BLOCK))
CHAIN = list(BlockHashChain(TOKENS_PER_BLOCK).extend(TOKENS))


def _scheduler(monkeypatch, evictor=False):
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.delenv(scheduler_module.WINDOW_REWIND_TAIL_ENV, raising=False)
    monkeypatch.delenv(worker_module.COPY_ON_SAVE_ENV, raising=False)
    if evictor:
        monkeypatch.setenv(scheduler_module.EVICTOR_ENV, "127.0.0.1:1")
    else:
        monkeypatch.delenv(scheduler_module.EVICTOR_ENV, raising=False)
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    return scheduler


def _turn(scheduler, request_id, resume, end):
    """One prompt that resumes at block `resume` and ends at block `end`: its prompt-end pass's metadata."""
    tokens = TOKENS[: end * TOKENS_PER_BLOCK]
    request = make_request(request_id, tokens, position=resume * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, resume * TOKENS_PER_BLOCK)
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[data(request_id, tokens, range(end), range(end))])
    )
    scheduler.confirm_forwarded_saves()
    scheduler.request_finished(request, [])
    return meta


def _removed(meta):
    return [CHAIN.index(r.block_hash) for r in meta.window_removals]


def _gc_end(meta):
    (save,) = [t for t in meta.saves if t.endpoint is not None]
    return save.endpoint.gc_end


def test_each_save_queues_the_resumed_window_with_the_new_end(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, evictor=True)
    assert _removed(_turn(scheduler, 1, 0, 5)) == []
    meta = _turn(scheduler, 2, 5, 10)
    assert _removed(meta) == [3, 4] and _gc_end(meta) == 5   # end 5's window [3, 5)
    meta = _turn(scheduler, 3, 10, 15)
    assert _removed(meta) == [8, 9] and _gc_end(meta) == 10
