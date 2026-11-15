# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8lkc: the lookup cache's reset / finish behaviour and its report line.

The rollback of a first chunk the scheduler did not schedule runs release_context_admission -> free_resources ->
reset_request_state -> the Mooncake scheduler's `request_reset`, which drops the remembered lookup and the hash chain
(the rollback keeps nothing across a reset). Covered: a reset or a finish forgets the lookup, a shallower retry is
counted and asks again, the report line, and the admission diagnostics' skip counters.
"""

import gc

import pytest
import torch
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    _AdpWorker,
    make_llm_args,
    make_request,
    store_config,
)
from test_mooncake_store_connector import request_data

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc_module
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)

BLOCKS = 10
PROMPT = list(range(BLOCKS * TOKENS_PER_BLOCK))


class CountingPool:
    """Lookup stand-in without windows: every block below `end_block` is stored; records each master probe."""

    windowed_group_ids = ()

    def __init__(self, end_block):
        self.end_block = end_block
        self.probes = 0

    def count_prefix_hit(self, block_hashes):
        self.probes += 1
        return min(len(block_hashes), self.end_block)

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        return 0, 0


def _knobs(monkeypatch, cache=True):
    monkeypatch.setenv(scheduler_module.LOOKUP_CACHE_ENV, "1" if cache else "0")


def _scheduler(pool, monkeypatch, llm_args=None, **knobs):
    _knobs(monkeypatch, **knobs)
    scheduler = MooncakeStoreConnectorScheduler(llm_args or make_llm_args())
    scheduler._worker = pool
    return scheduler


def _count_chains(monkeypatch):
    built = []

    class Counting(BlockHashChain):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(scheduler_module, "BlockHashChain", Counting)
    return built


def _infos(monkeypatch):
    lines = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    return lines


# ---- connector unit level ----


def test_a_reset_with_the_cache_off_keeps_nothing(store_config, monkeypatch):
    pool = CountingPool(end_block=4)
    scheduler = _scheduler(pool, monkeypatch, cache=False)
    request = make_request(1, PROMPT)
    scheduler.reserve_prefix(request, 0, reservation_id=1)
    scheduler.request_reset(request)
    scheduler.reserve_prefix(request, 0, reservation_id=2)
    assert pool.probes == 2 and scheduler._lookup_cache == {}


def test_a_shallower_retry_is_counted_and_asks_again(store_config, monkeypatch):
    pool = CountingPool(end_block=2)
    scheduler = _scheduler(pool, monkeypatch)
    request = make_request(1, PROMPT)
    scheduler.reserve_prefix(request, 3 * TOKENS_PER_BLOCK, reservation_id=1)
    scheduler.reserve_prefix(request, 1 * TOKENS_PER_BLOCK, reservation_id=2)
    assert pool.probes == 2
    assert scheduler.lookup_cache_detail == {"miss_shallower": 1, "miss_expired": 0}


def test_the_report_line_logs_the_cache_counters_and_the_lookup_parts(store_config, monkeypatch):
    monkeypatch.setenv(scheduler_module.ADMISSION_DIAG_ENV, "1")
    monkeypatch.setattr(scheduler_module, "LOOKUP_REPORT_INTERVAL_S", 0.0)
    lines = _infos(monkeypatch)
    pool = CountingPool(end_block=4)
    scheduler = _scheduler(pool, monkeypatch)
    request = make_request(1, PROMPT)
    scheduler.reserve_prefix(request, 0, reservation_id=1)  # a probe
    scheduler.reserve_prefix(request, 0, reservation_id=2)  # answered from the remembered lookup
    scheduler.reserve_prefix(make_request(2, PROMPT), 0, reservation_id=3)  # another request: a probe
    reports = [m for m in lines if m.startswith("mooncake-store lookup report over")]
    assert len(reports) == 3
    # each report covers the lookups made before the call that logs it
    assert "cache hit 0, probe 1, seeded 0" in reports[1]
    assert "cache hit 1, probe 0" in reports[2] and "hit rate 100.0 %" in reports[2]
    assert "claim lookups 1: prompt read" in reports[2] and "master 0 calls" in reports[2]


def test_the_parts_are_not_timed_without_the_diagnostics(store_config, monkeypatch):
    monkeypatch.delenv(scheduler_module.ADMISSION_DIAG_ENV, raising=False)
    scheduler = _scheduler(CountingPool(end_block=4), monkeypatch)
    assert scheduler.lookup_parts is None


# ---- the real path: KVCacheV2Scheduler rollback on a real KVCacheManagerV2 through the real connector manager ----


def test_real_rollbacks_forget_the_lookup_and_the_chain(store_config, monkeypatch):
    """Engagement on the production chain: each pass's token budget refuses the request after prepare, the scheduler
    rolls the admission back (release_context_admission -> KVCacheManagerV2.free_resources -> reset_request_state ->
    request_reset), and the next pass claims again: every claim asks the master and hashes."""
    from test_kv_connector_v2_prefix_real_manager import make_manager
    from test_kv_connector_v2_prefix_real_manager import make_request as make_llm_request

    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, KvCacheConfig

    torch.cuda.init()
    gc.collect()
    built = _count_chains(monkeypatch)
    llm_args = make_llm_args()
    llm_args.kv_cache_config.tokens_per_block = 32
    pool = CountingPool(end_block=1)  # 32 of the 96-token prompt stored: 64 left, over the 32-token budget
    mooncake = _scheduler(pool, monkeypatch, llm_args=llm_args)
    monkeypatch.setattr(kvc_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kvc_module, "mpi_world_size", lambda: 1)
    monkeypatch.setattr(kvc_module, "mpi_allgather", lambda value: [value])
    connector = KvCacheConnectorManager(_AdpWorker(), mooncake, enable_attention_dp=True)
    connector.configure_prefix_reservations(True)
    assert connector.prefix_reservations_enabled
    resets = []
    real_reset = mooncake.request_reset
    monkeypatch.setattr(mooncake, "request_reset", lambda r: resets.append(r.request_id) or real_reset(r))
    mgr = make_manager(connector, kv_cache_config=KvCacheConfig(max_tokens=2048, enable_block_reuse=True))
    try:
        scheduler = KVCacheV2Scheduler(
            max_batch_size=4,
            max_num_tokens=32,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        )
        request = make_llm_request(1, prompt_len=96)
        for _ in range(3):
            output = scheduler.schedule_request([request], set())
            assert output.context_requests == []
            assert request.request_id not in mgr.kv_cache_map
            assert request.context_current_position == 0
        assert resets == [1, 1, 1], "each pass rolled back through the connector manager's reset"
        assert pool.probes == 3
        assert len(built) == 3
    finally:
        connector.shutdown()
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("reason", ["nochunk_budget", "prepare_refused"])
def test_admission_diagnostics_count_skips_by_reason(monkeypatch, reason):
    """The chunked path's SKIPs are counted by reason at their return sites, and the window line names them."""
    from types import SimpleNamespace

    from test_kv_connector_v2_prefix_real_manager import FakeConnectorManager, make_manager
    from test_kv_connector_v2_prefix_real_manager import make_request as make_llm_request

    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as v2
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ScheduleAction
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    monkeypatch.setenv("TRTLLM_SCHED_ADMISSION_DIAG", "1")
    monkeypatch.setenv("TRTLLM_SCHED_ADMISSION_DIAG_PASSES", "1")
    lines = []
    monkeypatch.setattr(v2.logger, "info", lambda msg, *a, **k: lines.append(msg))
    torch.cuda.init()
    gc.collect()
    mgr = make_manager(FakeConnectorManager(num_matched=0))
    try:
        scheduler = v2.KVCacheV2Scheduler(
            max_batch_size=4,
            max_num_tokens=256,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        )
        diag = scheduler._admission_diag
        assert diag is not None
        if reason == "nochunk_budget":
            monkeypatch.setattr(scheduler, "_has_context_chunk_budget", lambda budget: False)
        else:
            monkeypatch.setattr(scheduler, "_prepare_context_pair", lambda req: False)
        diag.begin_pass()
        action, _, _ = scheduler._try_schedule_context_chunked(
            make_llm_request(1, prompt_len=96), SimpleNamespace(remaining_tokens=256), lambda req: False
        )
        assert action is ScheduleAction.SKIP
        diag.end_pass(num_pending=1, num_scheduled_ctx=0)
        line = [m for m in lines if "admission diagnostics over" in m][-1]
        expected = {r: int(r == reason) for r in v2._AdmissionDiagnostics._SKIP_REASONS}
        assert line.endswith("; skips " + ", ".join(f"{r} {n}" for r, n in expected.items()))
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()
