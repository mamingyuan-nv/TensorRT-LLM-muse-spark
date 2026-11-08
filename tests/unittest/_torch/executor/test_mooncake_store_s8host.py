# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8host: the connector's page-index host path, output-identical to the code it replaced.

Each fast path is checked against the code it replaced, kept here verbatim as the reference:
 - `_mask_stale_ordinals` (kv_cache_manager_v2) against the per-ordinal loop of `get_page_indices_by_layer_group`;
 - `_int_list` (mooncake-store scheduler) against `[int(i) for i in indices]`;
 - `_changed_indices` against the rebase detector's per-index walk;
 - the scheduler over many passes, refresh-at-emit and the detector on, against the same scheduler with the references
   patched in.
"Identical" means equal entry for entry *and* of the same entry types. Real-manager states, sliding-window stale
ordinals included, are in test_kv_connector_v2_prefix_real_manager.py and test_mooncake_store_rebase.py.
"""

import dataclasses
import random

import numpy as np
import pytest
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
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
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as manager_module
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

# ---- the replaced code, verbatim ----


def reference_mask(indices, stale_start, stale_end):
    for ordinal in range(stale_start, min(stale_end, len(indices))):
        indices[ordinal] = BAD_PAGE_INDEX


def reference_int_list(indices):
    return [int(i) for i in indices]


def reference_changed(view, indices):
    n = min(len(view), len(indices))
    if list(indices[:n]) != view[:n]:
        return sum(
            1
            for old, new in zip(view[:n], indices[:n])
            if old != new and old != BAD_PAGE_INDEX and new != BAD_PAGE_INDEX
        )
    return 0


def _typed(value):
    """`value` with every leaf paired with its type, so equal-but-differently-typed entries compare unequal."""
    if dataclasses.is_dataclass(value):
        return (type(value).__name__, tuple(_typed(getattr(value, f.name)) for f in dataclasses.fields(value)))
    if isinstance(value, dict):
        return ("dict", tuple((_typed(k), _typed(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_typed(v) for v in value))
    return (type(value), value)


def _mask_outcome(mask, base, stale_start, stale_end):
    """The list `mask` leaves, or the exception it raises and the list as it left it (the loop raises IndexError for a
    negative start below the list's length)."""
    indices = list(base)
    try:
        mask(indices, stale_start, stale_end)
    except Exception as error:  # noqa: BLE001 - the exception type is part of what must match
        return ("raised", type(error), _typed(indices))
    return ("returned", _typed(indices))


def _pages(rng, n, *, low=1_000, high=4_000_000):
    """`n` page indices, each a freshly allocated int (as the cache manager's binding hands them out)."""
    return [int(str(rng.randrange(low, high))) for _ in range(n)]


# ---- _mask_stale_ordinals ----


def test_mask_matches_the_loop_on_every_small_range():
    rng = random.Random(0)
    for length in range(0, 10):
        base = _pages(rng, length)
        for start in range(-12, 13):
            for end in range(-12, 14):
                want = _mask_outcome(reference_mask, base, start, end)
                got = _mask_outcome(manager_module._mask_stale_ordinals, base, start, end)
                assert got == want, (length, start, end)


def test_mask_matches_the_loop_on_long_sliding_window_lists():
    rng = random.Random(1)
    for _ in range(300):
        length = rng.choice([0, 1, 64, 255, 256, 257, 1800, 3600, 3601])
        base = _pages(rng, length)
        if length and rng.random() < 0.5:  # some lists already carry sentinels (blocks with no page)
            for k in rng.sample(range(length), min(length, 5)):
                base[k] = BAD_PAGE_INDEX
        start = rng.randrange(-length - 3, length + 4) if length else rng.randrange(-3, 4)
        end = rng.randrange(-length - 3, length + 6) if length else rng.randrange(-3, 6)
        if rng.random() < 0.3:
            start = 0  # the common case: no sinks
        want = _mask_outcome(reference_mask, base, start, end)
        got = _mask_outcome(manager_module._mask_stale_ordinals, base, start, end)
        assert got == want, (length, start, end)


def test_mask_accepts_numpy_bounds_like_the_loop():
    rng = random.Random(2)
    base = _pages(rng, 100)
    for start, end in [(np.int64(0), np.int64(40)), (np.int32(5), np.int32(200)), (np.int64(-3), np.int64(2))]:
        want = _mask_outcome(reference_mask, base, start, end)
        assert _mask_outcome(manager_module._mask_stale_ordinals, base, start, end) == want


# ---- _int_list ----


def _int_list_cases():
    rng = random.Random(3)
    big = _pages(rng, 3600)
    with_sentinels = list(big)
    with_sentinels[:3000] = [BAD_PAGE_INDEX] * 3000
    return [
        [],
        [BAD_PAGE_INDEX],
        [0, 1, 2],
        big,
        with_sentinels,
        [5, True, 7],  # a bool among ints: the comprehension makes it 1
        [np.int64(5), 6],
        [np.int32(-1)] * 4,
        tuple(big[:50]),
        np.array(big[:50], dtype=np.int64),
        np.array(big[:50], dtype=np.int32),
        range(10, 20),
        type("IntListSubclass", (list,), {})(big[:10]),
    ]


@pytest.mark.parametrize("indices", _int_list_cases(), ids=lambda c: type(c).__name__ + f"[{len(c)}]")
def test_int_list_matches_the_comprehension(indices):
    got = scheduler_module._int_list(indices)
    want = reference_int_list(indices)
    assert type(got) is list
    assert _typed(got) == _typed(want)
    assert got is not indices
    if type(indices) is list and all(type(i) is int for i in indices):
        # The copy holds the very objects `int(i)` returns for exact ints.
        assert all(a is b for a, b in zip(got, want))


def test_int_list_is_a_new_list():
    indices = [10_000_001, 10_000_002]
    got = scheduler_module._int_list(indices)
    got.append(3)
    got[0] = 4
    assert indices == [10_000_001, 10_000_002]


# ---- _changed_indices ----


def _perturbed(rng, view):
    """What the next observation of a request's pages can look like: masked, rebased, grown, shrunk, re-typed."""
    new = list(view)
    if new and rng.random() < 0.6:  # the sliding window advanced: a stretch turns into sentinels
        lo = rng.randrange(len(new))
        hi = min(len(new), lo + rng.randrange(1, 300))
        new[lo:hi] = [BAD_PAGE_INDEX] * (hi - lo)
    for _ in range(rng.randrange(0, 6) if new else 0):  # rebases: a block reads back as another page
        new[rng.randrange(len(new))] = int(str(rng.randrange(1_000, 4_000_000)))
    if new and rng.random() < 0.2:  # a sentinel back to a page (a reloaded block)
        new[rng.randrange(len(new))] = int(str(rng.randrange(1_000, 4_000_000)))
    if rng.random() < 0.5:
        new.extend(_pages(rng, rng.randrange(0, 300)))  # the request grew
    elif new and rng.random() < 0.3:
        del new[rng.randrange(len(new)) :]  # shorter than the view
    if rng.random() < 0.5:  # same values, fresh objects (as each read of the binding hands out)
        new = [int(str(i)) for i in new]
    kind = rng.random()
    if kind < 0.1:
        return tuple(new)
    if kind < 0.2:
        return np.array(new, dtype=np.int64)
    if kind < 0.25:
        return [np.int64(i) for i in new]
    return new


@pytest.mark.parametrize("chunk", [1, 3, 8, 256])
def test_changed_indices_matches_the_walk(monkeypatch, chunk):
    monkeypatch.setattr(scheduler_module, "_CHANGED_SCAN_CHUNK", chunk)
    rng = random.Random(4 + chunk)
    for _ in range(400):
        view = reference_int_list(_pages(rng, rng.choice([0, 1, 7, 255, 256, 257, 513, 1800])))
        for k in rng.sample(range(len(view)), min(len(view), rng.randrange(0, 4))):
            view[k] = BAD_PAGE_INDEX
        new = _perturbed(rng, view)
        assert scheduler_module._changed_indices(view, new) == reference_changed(view, new)


def test_changed_indices_counts_the_same_on_chunk_edges():
    view = list(range(10_000, 10_000 + 600))
    for position in (0, 254, 255, 256, 257, 511, 512, 599):
        new = list(view)
        new[position] = 99_999_999
        assert scheduler_module._changed_indices(view, new) == reference_changed(view, new) == 1
        new[position] = BAD_PAGE_INDEX
        assert scheduler_module._changed_indices(view, new) == reference_changed(view, new) == 0


# ---- the scheduler, many passes, against itself with the references patched in ----

PROMPT_BLOCKS = 40


def _current(rng, num_blocks, history, rebased, *, kind):
    """The pages a request holds after `history` tokens: group 0 full attention, group 1 the window (GcWindowWorker)."""
    full = [rebased.get((0, b), 100_000 + b) for b in range(num_blocks)]
    stale = max(0, (history - WINDOW) // TOKENS_PER_BLOCK)
    window = [BAD_PAGE_INDEX if b < stale else rebased.get((1, b), 200_000 + b) for b in range(num_blocks)]
    groups = [[int(str(i)) for i in full], [int(str(i)) for i in window]]  # fresh objects on every read
    if kind == "tuple":
        return [tuple(g) for g in groups]
    if kind == "numpy":
        return [np.array(g, dtype=np.int64) for g in groups]
    if kind == "numpy_ints":
        return [[np.int64(i) for i in g] for g in groups]
    return groups


def _refresh_reads(scheduler, prompts, rebased, rng, *, in_flight):
    """The refreshed page indices the connector manager hands over: for what `requests_to_refresh` names, or (in_flight,
    what it named before s8host) also for every in-flight request with deferred saves."""
    names = {r.request_id for r in scheduler.requests_to_refresh()}
    if in_flight:
        names |= {rid for rid, state in scheduler._requests.items() if state.deferred}
    return {
        rid: _current(rng, PROMPT_BLOCKS, len(prompts[rid]), rebased[rid], kind="list") for rid in sorted(names)
    }


def _drive(monkeypatch, *, refresh, detect, reference, seed, in_flight=False):
    """Two chunked prompts over many passes, rebases between passes, then their finish; returns everything emitted."""
    monkeypatch.setenv(scheduler_module.SAVE_REFRESH_AT_EMIT_ENV, "1" if refresh else "0")
    monkeypatch.setenv(scheduler_module.REBASE_DETECT_ENV, "1" if detect else "0")
    monkeypatch.setattr(scheduler_module, "_CHANGED_SCAN_CHUNK", 3)  # several slices per list
    if reference:
        monkeypatch.setattr(scheduler_module, "_int_list", reference_int_list)
        monkeypatch.setattr(scheduler_module, "_changed_indices", reference_changed)
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    rng = random.Random(seed)
    prompts = {
        rid: list(range(1000 * rid, 1000 * rid + PROMPT_BLOCKS * TOKENS_PER_BLOCK)) for rid in (1, 2)
    }
    position = {rid: 0 for rid in prompts}
    rebased = {rid: {} for rid in prompts}
    trace = []
    for rid, tokens in prompts.items():
        scheduler.get_num_new_matched_tokens(make_request(rid, tokens), 0)
    for step in range(40):
        live = [rid for rid in prompts if position[rid] < len(prompts[rid])]
        if not live:
            break
        new_requests, cached_requests = [], []
        for rid in live:
            tokens = prompts[rid]
            chunk = TOKENS_PER_BLOCK * rng.randrange(1, 8)
            end = min(len(tokens), position[rid] + chunk)
            request = make_request(rid, tokens, position=position[rid], last_chunk=end == len(tokens))
            request.context_chunk_size = end - position[rid]
            scheduler._requests[rid].request = request
            for _ in range(rng.randrange(0, 3)):  # the previous pass's commit rebased some blocks
                if position[rid]:
                    block = rng.randrange(position[rid] // TOKENS_PER_BLOCK)
                    rebased[rid][(rng.randrange(2), block)] = 300_000 + rng.randrange(10_000)
            kind = rng.choice(["list"] * 5 + ["tuple", "numpy", "numpy_ints"])
            num_blocks = -(-end // TOKENS_PER_BLOCK)
            current = _current(rng, num_blocks, position[rid], rebased[rid], kind=kind)
            first = position[rid] == 0
            request_data = data(rid, tokens if first else [], [], [])
            request_data.new_block_ids_by_layer_group = [
                [int(i) for i in g[len(g) - (num_blocks - position[rid] // TOKENS_PER_BLOCK) :]] for g in current
            ]
            request_data.current_block_ids_by_layer_group = current
            (new_requests if first else cached_requests).append(request_data)
            position[rid] = end
        refreshed = _refresh_reads(scheduler, prompts, rebased, rng, in_flight=in_flight)
        meta = scheduler.build_connector_meta(
            SchedulerOutput(
                new_requests=new_requests,
                cached_requests=cached_requests,
                refreshed_block_ids_by_layer_group=refreshed,
            )
        )
        trace.append(("meta", step, _typed(meta)))
        for rid, state in sorted({**scheduler._requests, **scheduler._finishing}.items()):
            trace.append(("state", step, rid, _typed(state.pages), _typed(state.page_view)))
        for rid in live:
            if position[rid] == len(prompts[rid]):
                final = _current(rng, PROMPT_BLOCKS, len(prompts[rid]), rebased[rid], kind="list")
                request = scheduler._requests[rid].request
                trace.append(("finished", step, rid, scheduler.request_finished_by_layer_group(request, final)))
    # The finishing requests' deferred saves, from their pages after the last commit.
    for _ in range(2):
        refreshed = _refresh_reads(scheduler, prompts, rebased, rng, in_flight=in_flight)
        meta = scheduler.build_connector_meta(SchedulerOutput(refreshed_block_ids_by_layer_group=refreshed))
        trace.append(("drain", _typed(meta)))
    trace.append(("stats", dict(scheduler.rebase_stats)))
    return trace


@pytest.mark.parametrize("refresh,detect", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scheduler_emits_the_same_with_the_replaced_code(store_config, monkeypatch, refresh, detect, seed):
    with monkeypatch.context() as patch:
        fast = _drive(patch, refresh=refresh, detect=detect, reference=False, seed=seed)
    with monkeypatch.context() as patch:
        reference = _drive(patch, refresh=refresh, detect=detect, reference=True, seed=seed)
    assert fast == reference
    saves = [entry for entry in fast if entry[0] in ("meta", "drain")]
    assert saves, "the scenario emitted nothing to compare"
    if detect:
        assert fast[-1][1]["observations"] > 0 and fast[-1][1]["changed_indices"] > 0, (
            "the scenario never exercised the detector's count"
        )


@pytest.mark.parametrize("detect", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_refresh_reads_for_in_flight_requests_change_nothing(store_config, monkeypatch, detect, seed):
    """`requests_to_refresh` names only finished requests now; the reads it used to ask for in-flight ones as well
    were never used, so handing them over anyway emits the same."""
    with monkeypatch.context() as patch:
        finished_only = _drive(patch, refresh=True, detect=detect, reference=False, seed=seed)
    with monkeypatch.context() as patch:
        with_in_flight = _drive(patch, refresh=True, detect=detect, reference=False, seed=seed, in_flight=True)
    assert finished_only == with_in_flight


def test_requests_to_refresh_names_finished_requests_only(store_config, monkeypatch):
    monkeypatch.setenv(scheduler_module.SAVE_REFRESH_AT_EMIT_ENV, "1")
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = GcWindowWorker()
    tokens = list(range(6 * TOKENS_PER_BLOCK))
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    request_data = data(1, tokens, list(range(10, 16)), list(range(20, 26)))
    request_data.current_block_ids_by_layer_group = [list(range(10, 16)), list(range(20, 26))]
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[request_data]))
    assert meta.save_holds == [1] and scheduler._requests[1].deferred
    assert scheduler.requests_to_refresh() == []
    assert scheduler.request_finished(request, []) is True
    assert [r.request_id for r in scheduler.requests_to_refresh()] == [1]
