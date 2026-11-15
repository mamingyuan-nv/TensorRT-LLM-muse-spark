# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Save dedupe (TRTLLM_MOONCAKE_STORE_SAVE_DEDUPE, V/oci1109/ROUND1.md A) and the per-request probe count (C).

A request leaves out of its saves the full-attention pages already known to be stored: [from, fa_end) of its own
lookup (a request that resumes below them recomputes them), and the leading stored run of a local prefix it lists again
(probed once at the first listing). Window pages, a re-save pass, and a request with no lookup are unchanged. The
count reaches the ledger (req and save lines). The ledger req line also counts the master probes made for the request
on its rank. Layout of the fixtures: group 0 = full attention, group 1 = a window of 2 blocks, 4 tokens per block.
"""

import pytest
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
    byte_store,
    data,
    fake_layout,
    make_request,
    make_worker,
    store_config,
)
from test_mooncake_store_ledger import (
    BAD,
    BLOCKS,
    CHAIN,
    TOKENS,
    WIN_BYTES,
    _capture,
    _cos_worker,
    _fa,
    _LookupWorker,
    _pass,
    _scheduler,
    _wait,
    _win,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import RequestTransfers
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import PrefixHit

DEDUPE = {scheduler_module.SAVE_DEDUPE_ENV: "1"}
ALL = list(range(BLOCKS))


class _DedupeWorker(_LookupWorker):
    """The lookup answers `hit`; the local-prefix probe finds the first `stored` blocks' full-attention pages."""

    def __init__(self, hit, stored=0):
        super().__init__(hit)
        self.stored = stored
        self.probed = []

    def count_stored_full_attention(self, block_hashes):
        self.probed.append(list(block_hashes))
        return min(self.stored, len(block_hashes))


def _setup(monkeypatch, hit, stored=0, **env):
    scheduler = _scheduler(monkeypatch, hit, **env)
    scheduler._worker = _DedupeWorker(hit, stored)
    return scheduler


def _fa_blocks(meta):
    """Full-attention blocks listed in a pass's saves, in order."""
    return [CHAIN.index(page.block_hash) for t in meta.saves for page in t.pages if page.layer_group_id == 0]


def _window_blocks(meta):
    return [CHAIN.index(page.block_hash) for t in meta.saves for page in t.pages if page.layer_group_id == 1]


def _run(scheduler, request, window_pages=ALL):
    return scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(request.request_id, TOKENS, ALL,
                                                                             window_pages)]))


# ---- what is left out ----


@pytest.mark.parametrize("dedupe", [False, True])
def test_window_miss_recompute_skips_the_stored_full_attention_blocks(store_config, monkeypatch, dedupe):
    """No usable window: the request recomputes from 0, and the probe found full-attention pages for [0, 7)."""
    req_lines = _capture(monkeypatch, scheduler_module, "req")
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="window_miss", fa_end=7), **(DEDUPE if dedupe else {}))
    request = make_request(1, TOKENS, position=0)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    meta = _run(scheduler, request)
    (save,) = meta.saves
    assert _fa_blocks(meta) == ([7, 8, 9] if dedupe else ALL)
    assert _window_blocks(meta) == [8, 9]  # the end's window is never left out
    assert save.end_block == BLOCKS and save.skipped == (7 if dedupe else 0)
    assert scheduler._worker.probed == []  # nothing below the lookup to probe
    scheduler.request_finished(request, [])
    (line,) = req_lines
    assert (line["skipped"], line["probes"]) == ("7" if dedupe else "0", "1")


def test_recovered_hit_skips_the_recomputed_blocks_below_the_full_attention_end(store_config, monkeypatch):
    """Resumes at the older end 3 (loaded), recomputes [3, 10); the full-attention pages of [3, 8) were stored."""
    scheduler = _setup(monkeypatch, PrefixHit(3, {1: 1}, outcome="recovered", fa_end=8), **DEDUPE)
    request = make_request(2, TOKENS, position=0)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (3 * TOKENS_PER_BLOCK, False)
    request.context_current_position = 3 * TOKENS_PER_BLOCK  # the runtime resumes after the load
    meta = _run(scheduler, request, [BAD] + ALL[1:])
    assert [CHAIN.index(p.block_hash) for t in meta.loads for p in t.pages if p.layer_group_id == 0] == [0, 1, 2]
    assert _fa_blocks(meta) == [8, 9]
    assert meta.saves[0].skipped == 5


def test_local_prefix_listed_again_skips_only_its_leading_stored_run(store_config, monkeypatch):
    """Local match 5 blocks and no store offer beyond it: [0, 5) is listed again. Its probe finds blocks 0-3 stored, so
    block 4 (absent: written back) and the computed [5, 10) are listed. Probed once, across chunks."""
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="fa_miss", fa_end=5), stored=4, **DEDUPE)
    request = make_request(3, TOKENS, position=5 * TOKENS_PER_BLOCK, last_chunk=False)
    request.context_chunk_size = 2 * TOKENS_PER_BLOCK
    assert scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK) == (0, False)
    first = _run(scheduler, request)
    assert _fa_blocks(first) == [4, 5, 6]
    request.context_current_position = 7 * TOKENS_PER_BLOCK
    request.context_chunk_size = 3 * TOKENS_PER_BLOCK
    request.is_last_context_chunk = True
    second = scheduler.build_connector_meta(SchedulerOutput(cached_requests=[data(3, [], [], [])]))
    assert _fa_blocks(second) == [7, 8, 9]
    assert scheduler._worker.probed == [CHAIN[0:5]]
    assert second.saves[0].skipped == 4


def test_local_prefix_fully_stored_is_left_out_whole(store_config, monkeypatch):
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="fa_miss", fa_end=5), stored=5, **DEDUPE)
    request = make_request(4, TOKENS, position=5 * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK)
    meta = _run(scheduler, request)
    assert _fa_blocks(meta) == [5, 6, 7, 8, 9]
    assert meta.saves[0].skipped == 5


def test_seeded_lookup_skips_up_to_the_seeded_end(store_config, monkeypatch):
    """The pool-aware router seeded "stored up to block 5" (from block 0); the local match is 7 blocks, so the store
    offers nothing and [0, 7) is listed again: [0, 5) is known stored; past 5 one probe finds nothing more."""
    scheduler = _setup(monkeypatch, PrefixHit(0), **DEDUPE, **{scheduler_module.LOOKUP_CACHE_ENV: "1"})
    request = make_request(5, TOKENS, position=7 * TOKENS_PER_BLOCK)
    scheduler.seed_lookup(request, 5 * TOKENS_PER_BLOCK, {1: 3})
    assert scheduler.get_num_new_matched_tokens(request, 7 * TOKENS_PER_BLOCK) == (0, False)
    meta = _run(scheduler, request)
    assert _fa_blocks(meta) == [5, 6, 7, 8, 9]
    assert scheduler._worker.probed == [CHAIN[5:10]]


def test_seeded_recovered_request_skips_the_stored_run_past_the_seeded_end(store_config, monkeypatch):
    """Seeded end 3 (an older end: the newest one's window was lost); the request loads [0, 3) and recomputes [3, 10).
    The seed does not say where the full-attention pages stop: one probe from block 3 finds [3, 8) stored."""
    scheduler = _setup(monkeypatch, PrefixHit(0), stored=5, **DEDUPE, **{scheduler_module.LOOKUP_CACHE_ENV: "1"})
    request = make_request(12, TOKENS, position=0)
    scheduler.seed_lookup(request, 3 * TOKENS_PER_BLOCK, {1: 1})
    assert scheduler.get_num_new_matched_tokens(request, 0) == (3 * TOKENS_PER_BLOCK, False)
    request.context_current_position = 3 * TOKENS_PER_BLOCK
    meta = _run(scheduler, request, [BAD] + ALL[1:])
    assert _fa_blocks(meta) == [8, 9]
    assert scheduler._worker.probed == [CHAIN[3:10]]
    assert meta.saves[0].skipped == 5


def test_no_lookup_means_nothing_is_left_out(store_config, monkeypatch):
    """A partial-block local match is never probed: no knowledge, the whole prompt is listed."""
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="window_miss", fa_end=9), stored=9, **DEDUPE)
    request = make_request(6, TOKENS, position=5 * TOKENS_PER_BLOCK + 1)
    assert scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK + 1) == (0, False)
    meta = _run(scheduler, request)
    assert _fa_blocks(meta) == ALL and meta.saves[0].skipped == 0
    assert scheduler._worker.probed == []


def test_a_re_save_pass_lists_everything(store_config, monkeypatch):
    """A re-save (non copy-on-save) refreshes stored pages on purpose, so its pass is not deduplicated."""
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="window_miss", fa_end=7), **DEDUPE,
                       **{worker_module.RESAVE_MIN_TOKENS_ENV: "1"})
    request = make_request(7, TOKENS, position=0)
    scheduler.get_num_new_matched_tokens(request, 0)
    assert _fa_blocks(_run(scheduler, request)) == ALL


def test_engagement_line_once(store_config, monkeypatch):
    infos = []
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="window_miss", fa_end=7), **DEDUPE)
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    for request_id in (8, 9):
        request = make_request(request_id, TOKENS, position=0)
        scheduler.get_num_new_matched_tokens(request, 0)
        _run(scheduler, request)
    lines = [m for m in infos if m.startswith("mooncake-store save dedupe: request")]
    assert len(lines) == 1 and "leaves out 7 full-attention pages" in lines[0] and "[(0, 7)]" in lines[0]


# ---- the worker: the full-attention-only existence count and the save line ----


def test_full_attention_count_ignores_the_window_groups(store_config, byte_store, monkeypatch):
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout(window=WINDOW)) as worker:
        for block_hash in CHAIN[:4]:
            byte_store.data[worker._namespaces[0].key(block_hash)] = b"f"
        assert worker.count_prefix_hit(CHAIN[:6]) == 0  # needs the window pages too
        assert worker.count_stored_full_attention(CHAIN[:6]) == 4
        assert worker.count_stored_full_attention([]) == 0


def test_save_line_carries_the_skipped_count_through_a_ring_cut(store_config, byte_store, monkeypatch):
    lines = _capture(monkeypatch, worker_module, "save")
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=WIN_BYTES)
    try:
        end = RequestTransfers(3, [_win(8), _win(9), _fa(9)], end_block=10, end_hash=CHAIN[9], skipped=7)
        _pass(worker, [end], [])
        assert _wait(lambda: len(lines) == 1)
        assert (lines[0]["skipped"], lines[0]["dropped"]) == ("7", "2")
    finally:
        cm.__exit__(None, None, None)


# ---- C: master probes per request ----


def test_probes_counted_per_request(store_config, monkeypatch):
    """The admission estimate probes; the reservation that follows is answered by the lookup cache: one probe. Without
    the cache both ask the master. A seeded answer is no probe here."""
    lines = _capture(monkeypatch, scheduler_module, "req")
    hit = PrefixHit(5, {1: 3}, outcome="full", fa_end=5)
    for cache, expected in (("1", "1"), ("0", "2")):
        scheduler = _setup(monkeypatch, hit, **{scheduler_module.LOOKUP_CACHE_ENV: cache})
        request = make_request(10, TOKENS, position=0)
        scheduler.estimate_prefix_tokens(request, 0)
        scheduler.get_num_new_matched_tokens(request, 0)
        scheduler.request_finished(request, [])
        assert lines.pop()["probes"] == expected
        assert scheduler._probes == {}
    scheduler = _setup(monkeypatch, hit, **{scheduler_module.LOOKUP_CACHE_ENV: "1"})
    request = make_request(11, TOKENS, position=0)
    scheduler.seed_lookup(request, 5 * TOKENS_PER_BLOCK, {1: 3})
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.request_finished(request, [])
    assert lines.pop()["probes"] == "0"


def test_probe_counts_of_requests_never_finished_here_are_capped(store_config, monkeypatch):
    """A router probe for a request another rank owns is counted here but never finished here."""
    monkeypatch.setattr(scheduler_module, "PROBE_COUNTS_CAP", 2)
    scheduler = _setup(monkeypatch, PrefixHit(0, outcome="fa_miss", fa_end=0))
    for request_id in (20, 21, 22):
        scheduler.lookup_detail(make_request(request_id, TOKENS), 0)
    assert scheduler._probes == {22: 1}
