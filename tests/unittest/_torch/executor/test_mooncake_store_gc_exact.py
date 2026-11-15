# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-end endpoint GC (TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_EXACT, r18p's "n1t"; V/oci1109/HANDOFF_R18E.md).

The N = 1 endpoint GC removes, at a prompt end, the window unit [unit_from(p), p) of the point p the request resumed
from. When p is no stored prompt end -- a point inside another end E's rewind tail, or a local-cache block -- that range
holds E's commit page and most of E's unit while the evictor (gc_end p != E) keeps E indexed: a zombie end. With the
knob the window is retired only when every window page of p's unit is in the store (the lookup's stored run, else one
existence probe).

Served components: the real MooncakeStoreConnectorScheduler and MooncakeStoreConnectorWorker (window layout registered)
over a pool fake that keeps every key (ByteStore); the stored prompt end is written as the keys a save would leave.
Layout: group 0 = full attention, group 1 = a window of 4 blocks, 4 tokens per block, rewind tail of 2 blocks (the served
geometry in small: W 64 / T 16 blocks there); the stored end E = 10 has the unit [unit_from(10), 10) = [4, 10), its window
at E [6, 10) and the commit page E - T - 1 = 7, which every resume point of E in [8, 10] reads.
"""

import pytest
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    byte_store,
    data,
    fake_layout,
    make_llm_args,
    make_request,
    make_worker,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import PrefixLoad, SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.eviction import commit_block
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import MooncakeStoreConnectorScheduler

WINDOW = 4 * TOKENS_PER_BLOCK
TAIL = 2
END = 10
#: Conversation X: its prompt ends at block 10 (stored); 14 blocks of tokens.
X = list(range(14 * TOKENS_PER_BLOCK))
X_CHAIN = list(BlockHashChain(TOKENS_PER_BLOCK).extend(X))
#: A request that shares X's first 9 blocks and diverges in block 9: it resumes at 9, inside E's rewind tail.
Y = X[: 9 * TOKENS_PER_BLOCK] + [10_000 + t for t in range(5 * TOKENS_PER_BLOCK)]


@pytest.fixture
def served(store_config, byte_store, monkeypatch):
    """(scheduler factory, worker, store): the worker first (it reads its own knobs), then each scheduler."""
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "1")
    monkeypatch.delenv(scheduler_module.EVICTOR_ENV, raising=False)
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout(window=WINDOW)) as worker:

        def make(exact="1", evictor=True, **env):
            monkeypatch.setenv(scheduler_module.ENDPOINT_GC_EXACT_ENV, exact)
            if evictor:
                monkeypatch.setenv(scheduler_module.EVICTOR_ENV, "127.0.0.1:1")  # endpoint descriptors (gc_end) only
            for key, value in env.items():
                monkeypatch.setenv(key, value)
            scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
            scheduler._worker = worker
            # As WINDOW_REWIND_TAIL_ENV=1 with 8 tail tokens under copy-on-save sets them.
            scheduler._tail_blocks = TAIL
            scheduler._window_rewind_tokens = TAIL * TOKENS_PER_BLOCK
            return scheduler

        yield make, worker, byte_store


def _keys(worker, group, blocks, chain=X_CHAIN):
    return [ns.key(chain[b]) for b in blocks for ns in worker._peer_namespaces[group]]


def _store_end(scheduler, worker, store, end=END):
    """What X's prompt end at `end` leaves in the pool: full-attention pages [0, end), window unit [unit_from, end)."""
    for key in _keys(worker, 0, range(end)) + _keys(worker, 1, range(scheduler._unit_from(1, end), end)):
        store.data[key] = b"x"


def _turn(scheduler, request_id, tokens, end, local=0, reserve=False):
    """One prompt of `end` blocks: lookup after `local` locally cached blocks, the first chunk at local + what the
    store offered (synchronously, or through a confirmed prefix load), its last pass's metadata."""
    request = make_request(request_id, tokens[: end * TOKENS_PER_BLOCK], position=0)
    if reserve:
        offered, _ = scheduler.reserve_prefix(request, local * TOKENS_PER_BLOCK, 7)
    else:
        offered, _ = scheduler.get_num_new_matched_tokens(request, local * TOKENS_PER_BLOCK)
    start = local * TOKENS_PER_BLOCK + offered
    request.context_current_position = start
    request.context_chunk_size = end * TOKENS_PER_BLOCK - start
    # The runtime gives the window group pages only for the blocks its window reads from the first chunk on.
    _, window_from = scheduler._require_worker().stale_blocks(1, start)
    window_pages = [b if b >= window_from else scheduler_module.BAD_PAGE_INDEX for b in range(end)]
    if reserve and offered:
        # The confirmed load runs while the request is parked; its first chunk is scheduled after it.
        pages = [list(range(end)), window_pages]
        load = PrefixLoad(7, request_id, local * TOKENS_PER_BLOCK, start, True, pages, list(tokens), None)
        scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
        scheduler.confirm_forwarded_saves()
    meta = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[data(request_id, tokens[: end * TOKENS_PER_BLOCK], range(end), window_pages)])
    )
    scheduler.confirm_forwarded_saves()
    scheduler.request_finished(request, [])
    return meta


def _removed(meta, chain=X_CHAIN):
    return sorted(chain.index(r.block_hash) for r in meta.window_removals)


def _gc_end(meta):
    (save,) = [t for t in meta.saves if t.endpoint is not None]
    return save.endpoint.gc_end


def test_the_layout_the_cases_rest_on(served):
    make, worker, _store = served
    scheduler = make()
    assert scheduler._unit_from(1, END) == 4 and scheduler._unit_from(1, 9) == 3
    unit = scheduler.endpoint_unit_blocks(END)[1]
    window_from = worker.stale_blocks(1, END * TOKENS_PER_BLOCK)[1]
    assert window_from == 6 and commit_block(END, unit, worker.sink_blocks(1), window_from) == 7


def test_knob_off_reproduces_the_zombie(served):
    """Today's GC at a rewind-tail point: X's commit page 7 and most of its unit go, and gc_end names 9, not 10."""
    make, worker, store = served
    scheduler = make(exact="0")
    _store_end(scheduler, worker, store)
    meta = _turn(scheduler, 1, Y, 14)
    assert _removed(meta) == [3, 4, 5, 6, 7] and _gc_end(meta) == 9


def test_a_resume_inside_a_rewind_tail_keeps_the_end(served, monkeypatch):
    make, worker, store = served
    infos = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    scheduler = make()
    _store_end(scheduler, worker, store)
    meta = _turn(scheduler, 1, Y, 14)
    assert meta.window_removals == [] and _gc_end(meta) == 0
    stats = scheduler.gc_exact_stats
    assert stats["kept_lookup"] == 1 and stats["probes"] == 0
    assert any("resumed at block 9, which is no whole stored prompt end" in m for m in infos)


def test_a_resume_at_the_stored_end_retires_it_as_before(served):
    make, worker, store = served
    for exact in ("0", "1"):
        scheduler = make(exact=exact)
        _store_end(scheduler, worker, store)
        meta = _turn(scheduler, 2, X, 14)
        assert _removed(meta) == [4, 5, 6, 7] and _gc_end(meta) == END
    assert scheduler.gc_exact_stats["retired_lookup"] == 1 and scheduler.gc_exact_stats["probes"] == 0


def test_a_local_resume_at_the_stored_end_is_probed_and_retired(served):
    make, worker, store = served
    scheduler = make()
    _store_end(scheduler, worker, store)
    meta = _turn(scheduler, 3, X, 14, local=END)
    assert _removed(meta) == [4, 5, 6, 7] and _gc_end(meta) == END
    assert scheduler.gc_exact_stats["retired_probe"] == 1 and scheduler.gc_exact_stats["probes"] == 1


def test_a_local_resume_at_no_stored_end_keeps_the_window(served):
    make, worker, store = served
    scheduler = make()
    _store_end(scheduler, worker, store)
    meta = _turn(scheduler, 4, Y, 14, local=9)
    assert meta.window_removals == [] and _gc_end(meta) == 0
    assert scheduler.gc_exact_stats["kept_probe"] == 1


def test_a_store_resume_below_the_local_boundary_probes_only_below_it(served, monkeypatch):
    """The local cache holds 8 blocks, the store supplies 8..10: the lookup's run stops at its first block 8, so the
    unit's [4, 8) is probed."""
    make, worker, store = served
    scheduler = make()
    _store_end(scheduler, worker, store)
    asked = []
    real = worker.window_blocks_stored
    monkeypatch.setattr(worker, "window_blocks_stored", lambda h, b: asked.append(dict(b)) or real(h, b))
    meta = _turn(scheduler, 5, X, 14, local=8)
    assert asked == [{1: [4, 5, 6, 7]}]
    assert _removed(meta) == [4, 5, 6, 7] and _gc_end(meta) == END


def test_a_confirmed_prefix_load_carries_the_same_decision(served):
    make, worker, store = served
    scheduler = make()
    _store_end(scheduler, worker, store)
    meta = _turn(scheduler, 6, Y, 14, reserve=True)
    assert meta.window_removals == [] and scheduler.gc_exact_stats["kept_lookup"] == 1
    meta = _turn(scheduler, 7, X, 14, reserve=True)
    assert _removed(meta) == [4, 5, 6, 7] and scheduler.gc_exact_stats["retired_lookup"] == 1


def test_a_failed_probe_keeps_the_window(served, monkeypatch):
    make, worker, store = served
    scheduler = make()
    _store_end(scheduler, worker, store)
    monkeypatch.setattr(worker, "_probe", lambda keys: None)
    meta = _turn(scheduler, 8, X, 14, local=END)
    assert meta.window_removals == [] and scheduler.gc_exact_stats["kept_probe_failed"] == 1


def test_the_per_minute_line(served, monkeypatch):
    make, worker, store = served
    infos = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    monkeypatch.setattr(scheduler_module, "LOOKUP_REPORT_INTERVAL_S", 0.0)
    scheduler = make()
    _store_end(scheduler, worker, store)
    _turn(scheduler, 9, Y, 14)
    lines = [m for m in infos if m.startswith("mooncake-store endpoint GC exact-end check, last")]
    assert lines and "kept 1 (lookup gap)" in lines[-1] and "in all retired 0, kept 1" in lines[-1]


def test_the_knob_is_refused_without_the_rank_side_gc(served, monkeypatch):
    make, _worker, _store = served
    errors = []
    monkeypatch.setattr(scheduler_module.logger, "error", lambda msg, *a, **k: errors.append(str(msg)))
    monkeypatch.setenv(worker_module.ENDPOINT_GC_ENV, "0")
    scheduler = make()
    assert scheduler._gc_exact is False
    assert any(m.startswith(f"{scheduler_module.ENDPOINT_GC_EXACT_ENV}=1 ignored") for m in errors)


def test_off_by_default_and_engaged_by_name(served, monkeypatch):
    make, _worker, _store = served
    infos = []
    monkeypatch.setattr(scheduler_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    assert make(exact="0")._gc_exact is False
    assert make()._gc_exact is True
    assert any("endpoint GC exact-end check on (TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_EXACT=1)" in m for m in infos)
