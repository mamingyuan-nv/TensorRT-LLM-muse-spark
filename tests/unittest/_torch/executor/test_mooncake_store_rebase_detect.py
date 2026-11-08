# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mcfix detector: TRTLLM_MOONCAKE_STORE_REBASE_DETECT counts saves whose page a commit moved (logs only)."""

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
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)

BLOCKS = 6
TOKENS = list(range(BLOCKS * TOKENS_PER_BLOCK))
FULL = list(range(10, 10 + BLOCKS))
WINDOW_PAGES = list(range(20, 20 + BLOCKS))
FULL_AFTER = [30, 31, 32, 33, 14, 15]
WINDOW_AFTER = [20, 21, 22, 23, 44, 45]


def _scheduler(monkeypatch, *, detect, refresh):
    monkeypatch.setenv(scheduler_module.REBASE_DETECT_ENV, "1" if detect else "0")
    monkeypatch.setenv(scheduler_module.SAVE_REFRESH_AT_EMIT_ENV, "1" if refresh else "0")
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    return scheduler


def _first_pass(scheduler):
    request = make_request(1, TOKENS)
    scheduler.get_num_new_matched_tokens(request, 0)
    pass_data = data(1, TOKENS, FULL, WINDOW_PAGES)
    pass_data.current_block_ids_by_layer_group = [list(FULL), list(WINDOW_PAGES)]
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[pass_data]))
    return request, meta


def test_detector_counts_saves_a_commit_moved_when_refresh_is_off(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, detect=True, refresh=False)
    request, meta = _first_pass(scheduler)
    assert meta.saves  # off: addressed now, with the pages the commit is about to move
    # The request finishes; the runtime hands over its pages after the commit.
    scheduler.request_finished_by_layer_group(request, [FULL_AFTER, WINDOW_AFTER])
    # Group 0 blocks 0-3 and window blocks 4-5 moved.
    assert scheduler.rebase_stats["save_page_moved"] == 6
    assert scheduler.rebase_stats["observations"] >= 1


def test_detector_sees_nothing_moved_with_refresh_on(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, detect=True, refresh=True)
    request, meta = _first_pass(scheduler)
    assert meta.saves == []
    assert scheduler.request_finished(request, []) is True
    scheduler.build_connector_meta(
        SchedulerOutput(refreshed_block_ids_by_layer_group={1: [FULL_AFTER, WINDOW_AFTER]})
    )
    # The emitted saves use the pages held after the commit; the next observation finds them unchanged.
    state = scheduler._finishing.get(1)
    assert state is None  # emitted and done
    assert scheduler.rebase_stats["save_page_moved"] == 0
    assert scheduler.rebase_stats["changed_indices"] == 6  # the refresh saw the commit move six indices


def test_detector_off_records_nothing(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch, detect=False, refresh=False)
    request, _ = _first_pass(scheduler)
    scheduler.request_finished_by_layer_group(request, [FULL_AFTER, WINDOW_AFTER])
    assert scheduler.rebase_stats == {"save_page_moved": 0, "changed_indices": 0, "observations": 0}


class _Recorder:
    def __init__(self):
        self.lines = []

    def warning(self, message, *args, **kwargs):
        self.lines.append(("W", str(message)))

    def info(self, message, *args, **kwargs):
        self.lines.append(("I", str(message)))

    def debug(self, *args, **kwargs):
        pass

    error = warning


def test_detector_announces_itself_and_reports_totals(store_config, monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(scheduler_module, "logger", recorder)
    monkeypatch.setattr(scheduler_module, "REBASE_REPORT_INTERVAL_S", 0.0)
    scheduler = _scheduler(monkeypatch, detect=True, refresh=True)
    assert any("REBASE DETECT on (refresh-at-emit on)" in m for _, m in recorder.lines)
    _first_pass(scheduler)
    totals = [m for kind, m in recorder.lines if "REBASE DETECT totals:" in m]
    assert totals and "save_page_moved=0" in totals[-1] and "(refresh-at-emit on)" in totals[-1]


def test_detector_off_is_silent(store_config, monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(scheduler_module, "logger", recorder)
    monkeypatch.setattr(scheduler_module, "REBASE_REPORT_INTERVAL_S", 0.0)
    scheduler = _scheduler(monkeypatch, detect=False, refresh=True)
    _first_pass(scheduler)
    assert not any("REBASE DETECT" in m for _, m in recorder.lines)
