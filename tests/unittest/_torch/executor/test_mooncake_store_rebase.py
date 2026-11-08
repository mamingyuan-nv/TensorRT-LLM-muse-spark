# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mcfix: commit-time rebase moves a page the connector still means to save (real KVCacheManagerV2).

T1 (smoke1 996879) stored wrong bytes for 48 sliding-window pages. The mechanism, reproduced here deterministically:
the connector learns a request's page slots once, from the allocation deltas (`update_state_after_alloc`), and saves
from those slots after the pass. But when the pass's blocks are committed, `KvCache::_commitBlock` rebases every full
block whose tokens the radix tree already holds onto the tree's page (`allowSeqRebasing()` is always true) and releases
the request's own page. A save that reads the slot it was given then reads a freed page that the next request may
already own.

Two requests with the same prompt are scheduled before either commits (two conversations sharing a prefix, or a
continuation whose lookup could not use the local copy), so both compute it; the second commit rebases.
"""

import gc

import pytest
import torch
from test_kv_connector_v2_prefix_real_manager import (
    TOKENS_PER_BLOCK,
    FakeConnectorManager,
    make_manager,
    run,
    schedule,
)

from test_mooncake_store_adp import store_config  # noqa: F401 - fixture used by name

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")

PROMPT_LEN = 4 * TOKENS_PER_BLOCK


def _request(request_id, first_token=0, prompt_len=PROMPT_LEN):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=4,
        input_tokens=list(range(first_token, first_token + prompt_len)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


@pytest.fixture
def rebasing_manager():
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    connector = FakeConnectorManager(num_matched=0)  # no store offers: both requests compute the prompt
    mgr = make_manager(connector, max_batch_size=16)
    yield mgr, connector
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


def _alloc_pages(connector, request_id):
    """What the connector was told for this request: the allocation deltas, concatenated per layer group."""
    out = None
    for rid, by_group in connector.allocs_by_group:
        if rid != request_id or by_group is None:
            continue
        out = [list(g) for g in by_group] if out is None else [a + list(g) for a, g in zip(out, by_group)]
    return out


def test_commit_rebase_releases_the_page_a_save_was_given(rebasing_manager):
    mgr, connector = rebasing_manager
    first, second = _request(1), _request(2)  # same tokens
    assert schedule(mgr, first)
    assert schedule(mgr, second)  # matched before `first` committed: nothing to reuse yet
    batch = run(mgr, first, second)

    given = _alloc_pages(connector, 2)
    assert given is not None, "the connector was told the second request's pages"
    full_blocks = PROMPT_LEN // TOKENS_PER_BLOCK
    before = mgr.get_page_indices_by_layer_group(second)
    assert [g[:full_blocks] for g in before] == [g[:full_blocks] for g in given]

    # The forward pass ran; the executor moves the cursor and commits (py_executor: move_to_next_context_chunk,
    # then update_context_resources).
    for request in (first, second):
        request.move_to_next_context_chunk()
    mgr.update_context_resources(batch)

    after_first = mgr.get_page_indices_by_layer_group(first)
    after_second = mgr.get_page_indices_by_layer_group(second)
    moved = [
        (group, block)
        for group in range(len(after_second))
        for block in range(full_blocks)
        if after_second[group][block] != given[group][block]
    ]
    # The rebase: the second request now reads the first request's committed pages ...
    assert moved, "commit did not rebase: the second request still owns every page it was given"
    for group, block in moved:
        assert after_second[group][block] == after_first[group][block]
        assert after_second[group][block] != BAD_PAGE_INDEX
    # ... and the pages the connector was told to save from belong to no live request any more.
    released = {(group, given[group][block]) for group, block in moved}
    live = {(g, p) for r in (first, second) for g, pages in enumerate(mgr.get_page_indices_by_layer_group(r)) for p in pages}
    assert not (released & live)

    # They are handed out again: fill the pool with other prompts and one of them gets a released page.
    others, reused = [], set()
    for k in range(3, 16):
        other = _request(k, first_token=10_000 * k, prompt_len=8 * TOKENS_PER_BLOCK)
        if not schedule(mgr, other):
            break
        run(mgr, other)
        others.append(other)
        for g, pages in enumerate(mgr.get_page_indices_by_layer_group(other)):
            reused |= {(g, p) for p in pages} & released
        if reused:
            break
    assert reused, "the released pages never came back from the allocator"


# ---- the connector against the same sequence: off saves the released pages, refresh-at-emit the held ones ----


@pytest.mark.parametrize("refresh", [False, True])
def test_connector_saves_from_the_pages_held_after_the_commit(rebasing_manager, store_config, monkeypatch, refresh):
    from test_mooncake_store_adp import make_llm_args

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
        KvCacheConnectorSchedulerOutputRequest,
        SchedulerOutput,
    )
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import PrefixHit

    class NoWindowWorker:
        windowed_group_ids = ()

        def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
            return PrefixHit(0)

        def count_prefix_hit(self, block_hashes):
            return 0

    mgr, _connector = rebasing_manager
    monkeypatch.setenv(scheduler_module.SAVE_REFRESH_AT_EMIT_ENV, "1" if refresh else "0")
    llm_args = make_llm_args()
    llm_args.kv_cache_config.tokens_per_block = TOKENS_PER_BLOCK
    scheduler = scheduler_module.MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = NoWindowWorker()

    first, second = _request(1), _request(2)
    assert schedule(mgr, first)
    assert schedule(mgr, second)
    scheduler.get_num_new_matched_tokens(second, 0)
    batch = run(mgr, first, second)
    builder = KvCacheConnectorSchedulerOutputRequest()
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[builder.update_and_build_data(second, mgr)])
    )
    for request in (first, second):
        request.move_to_next_context_chunk()
    mgr.update_context_resources(batch)  # the commit rebases `second` onto `first`'s pages
    held = {(g, p) for g, pages in enumerate(mgr.get_page_indices_by_layer_group(second)) for p in pages}

    if not refresh:
        saved = {(p.layer_group_id, p.page_index) for t in meta.saves for p in t.pages}
        assert saved and not saved <= held, "off: the save names pages the commit released (the T1 bug)"
        return
    assert meta.saves == [] and meta.save_holds == [second.request_id]
    assert scheduler.request_finished(second, []) is True  # last chunk done, saves still owed: pinned
    meta = scheduler.build_connector_meta(
        SchedulerOutput(
            refreshed_block_ids_by_layer_group={
                r.request_id: mgr.get_page_indices_by_layer_group(r) for r in scheduler.requests_to_refresh()
            }
        )
    )
    saved = {(p.layer_group_id, p.page_index) for t in meta.saves for p in t.pages}
    assert meta.saves and all(t.release_hold for t in meta.saves)
    assert saved and saved <= held, "refresh-at-emit: every saved page is one the request holds after its commit"


# ---- s8host: the scheduler's page-list fast paths emit what the replaced code did, on real pages ----


class _NoWindowWorker:
    windowed_group_ids = ()

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import PrefixHit

        return PrefixHit(0)

    def count_prefix_hit(self, block_hashes):
        return 0


@pytest.mark.parametrize("layout", ["full", "vswa"])
@pytest.mark.parametrize("refresh", [False, True])
def test_s8host_scheduler_is_identical_on_real_pages(store_config, monkeypatch, layout, refresh):
    """Two schedulers fed the same real manager reads, one with the replaced code patched in; everything they emit,
    hold and count must match. The sliding-window layout carries stale ordinals (sentinels) and the commit rebases."""
    import copy

    from test_kv_connector_v2_prefix_real_manager import make_vswa_manager
    from test_mooncake_store_adp import make_llm_args
    from test_mooncake_store_s8host import _typed, reference_changed, reference_int_list

    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
        KvCacheConnectorSchedulerOutputRequest,
        SchedulerOutput,
    )
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module

    torch.cuda.init()
    gc.collect()
    connector = FakeConnectorManager(num_matched=0)
    make = make_manager if layout == "full" else make_vswa_manager
    mgr = make(connector, max_batch_size=16)
    prompt_len = PROMPT_LEN if layout == "full" else 5 * TOKENS_PER_BLOCK
    monkeypatch.setenv(scheduler_module.SAVE_REFRESH_AT_EMIT_ENV, "1" if refresh else "0")
    monkeypatch.setenv(scheduler_module.REBASE_DETECT_ENV, "1")
    llm_args = make_llm_args()
    llm_args.kv_cache_config.tokens_per_block = TOKENS_PER_BLOCK
    fast = scheduler_module.MooncakeStoreConnectorScheduler(llm_args)
    replaced = scheduler_module.MooncakeStoreConnectorScheduler(llm_args)
    for scheduler in (fast, replaced):
        scheduler._worker = _NoWindowWorker()

    def both(call):
        """`call` on each scheduler, the second with the replaced code; the results must be identical."""
        got = call(fast)
        with monkeypatch.context() as patch:
            patch.setattr(scheduler_module, "_int_list", reference_int_list)
            patch.setattr(scheduler_module, "_changed_indices", reference_changed)
            want = call(replaced)
        assert _typed(got) == _typed(want)
        return got

    try:
        first, second = _request(1, prompt_len=prompt_len), _request(2, prompt_len=prompt_len)
        assert schedule(mgr, first)
        assert schedule(mgr, second)
        both(lambda s: s.get_num_new_matched_tokens(second, 0))
        batch = run(mgr, first, second)
        request_data = KvCacheConnectorSchedulerOutputRequest().update_and_build_data(second, mgr)
        output = SchedulerOutput(new_requests=[request_data])
        both(lambda s: s.build_connector_meta(copy.deepcopy(output)))
        for request in (first, second):
            request.move_to_next_context_chunk()
        mgr.update_context_resources(batch)  # rebases `second` onto `first`'s pages; the window drops its tail
        final = mgr.get_page_indices_by_layer_group(second)
        if layout == "vswa":
            assert any(BAD_PAGE_INDEX in group for group in final), "no stale ordinal reached the scheduler"
        if refresh:
            both(lambda s: s.request_finished(second, []))
            refreshed = {r.request_id: mgr.get_page_indices_by_layer_group(r) for r in fast.requests_to_refresh()}
            assert refreshed
            both(
                lambda s: s.build_connector_meta(
                    SchedulerOutput(refreshed_block_ids_by_layer_group=copy.deepcopy(refreshed))
                )
            )
        else:
            both(lambda s: s.request_finished_by_layer_group(second, copy.deepcopy(final)))
        for scheduler in (fast, replaced):
            assert scheduler.rebase_stats["observations"] > 0
        assert fast.rebase_stats == replaced.rebase_stats
        if layout == "full":
            assert fast.rebase_stats["changed_indices"] > 0, "the commit's rebase never reached the detector"
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()
