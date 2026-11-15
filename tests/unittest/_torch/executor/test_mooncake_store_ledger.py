# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool ledger lines (V/oci1109/POOL_DEEPDIVE.md 7.2; read by tools/pool_ledger.py).

  mooncake-store ledger req:  one per finished request (scheduler.request_finished)
  mooncake-store ledger save: one per prompt-end save, after its put (worker save thread)
  mooncake-store ledger gc:   one per request per removal batch of the endpoint GC (worker GC thread)

Each field is checked against the value it is defined from. The worker tests use a host-only ring stand-in and the
byte store, so they run without a GPU.
"""

import time

from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
    GcWindowWorker,
    byte_store,
    data,
    fake_layout,
    make_llm_args,
    make_request,
    make_worker,
    store_config,
)
from test_mooncake_store_s8final import _HostRing, _pass
from test_mooncake_store_s8mcs import _gc_worker, _wait, _window_keys

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    MooncakeStoreMetadata,
    PageRemoval,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import MooncakeStoreConnectorScheduler
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import PrefixHit

BLOCKS = 10
TOKENS = list(range(BLOCKS * TOKENS_PER_BLOCK))
CHAIN = list(BlockHashChain(TOKENS_PER_BLOCK).extend(TOKENS))
BAD = -1  # BAD_PAGE_INDEX


def _capture(monkeypatch, module, kind):
    """Ledger lines of `kind` logged through `module.logger.info`, as dicts of their key=value fields."""
    seen = []
    tag = f"mooncake-store ledger {kind}: "

    def info(msg, *args, **kwargs):
        msg = str(msg)
        if msg.startswith(tag):
            seen.append(dict(item.split("=", 1) for item in msg[len(tag):].split()))

    monkeypatch.setattr(module.logger, "info", info)
    return seen


def _h(block_hash):
    return block_hash.hex()[:12]


class _LookupWorker(GcWindowWorker):
    """GcWindowWorker whose lookup answers `hit` (ledger fields included)."""

    def __init__(self, hit):
        self.hit = hit

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        return self.hit


def _scheduler(monkeypatch, hit=PrefixHit(0), **env):
    monkeypatch.delenv(scheduler_module.WINDOW_REWIND_TAIL_ENV, raising=False)
    monkeypatch.delenv(worker_module.COPY_ON_SAVE_ENV, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = _LookupWorker(hit)
    return scheduler


# ---- scheduler: the request line and the end marked on the save ----


def test_request_line_for_a_local_match_and_the_lookup_outcome(store_config, monkeypatch):
    """Local cache 5 blocks, nothing from the store: resume = local, pool 0; the lookup's outcome and its window
    count at the full-attention end come from the probe it made."""
    lines = _capture(monkeypatch, scheduler_module, "req")
    probe = PrefixHit(0, outcome="window_miss", fa_end=7, end_window=(1, 2))
    scheduler = _scheduler(monkeypatch, probe)
    request = make_request(1, TOKENS, position=5 * TOKENS_PER_BLOCK)
    assert scheduler.get_num_new_matched_tokens(request, 5 * TOKENS_PER_BLOCK) == (0, False)
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(1, TOKENS, range(BLOCKS), range(BLOCKS))]))
    # The prompt-end pass carries its end for the save line.
    (save,) = meta.saves
    assert save.end_block == BLOCKS and save.end_hash == CHAIN[BLOCKS - 1]
    scheduler.request_finished(request, [])
    (line,) = lines
    assert line == {
        "rank": line["rank"],
        "req": "1",
        "root": _h(CHAIN[3]),
        "isl": str(len(TOKENS)),
        "local": str(5 * TOKENS_PER_BLOCK),
        "resume": str(5 * TOKENS_PER_BLOCK),
        "pool": "0",
        "computed": str(len(TOKENS) - 5 * TOKENS_PER_BLOCK),
        "end_block": str(BLOCKS),
        "end_hash": _h(CHAIN[BLOCKS - 1]),
        "resume_hash": _h(CHAIN[4]),
        "reason": "window_miss",
        "fa_end_block": "7",
        "end_window": "1/2",
        "probes": "1",
        "skipped": "0",
        "t": line["t"],
    }
    assert abs(float(line["t"]) - time.time()) < 60


def test_request_line_for_a_seeded_store_hit(store_config, monkeypatch):
    """The pool-aware router's probe on another rank seeded the lookup: the store supplies 5 blocks (pool = resume -
    local), the outcome is "seeded" and the window count unknown."""
    lines = _capture(monkeypatch, scheduler_module, "req")
    scheduler = _scheduler(monkeypatch, **{scheduler_module.LOOKUP_CACHE_ENV: "1"})
    request = make_request(2, TOKENS, position=0)
    scheduler.seed_lookup(request, 5 * TOKENS_PER_BLOCK, {1: 3})
    assert scheduler.get_num_new_matched_tokens(request, 0) == (5 * TOKENS_PER_BLOCK, False)
    request.context_current_position = 5 * TOKENS_PER_BLOCK  # the runtime resumes after the load
    window_pages = [BAD] * 3 + list(range(3, BLOCKS))  # the window group holds no page below its window
    scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(2, TOKENS, range(BLOCKS), window_pages)]))
    scheduler.request_finished(request, [])
    (line,) = lines
    assert (line["local"], line["resume"], line["pool"], line["computed"]) == ("0", "20", "20", "20")
    assert (line["reason"], line["fa_end_block"], line["end_window"]) == ("seeded", "-1", "-")
    assert line["resume_hash"] == _h(CHAIN[4])


def test_request_line_keeps_the_owners_own_probe_through_the_lookup_cache(store_config, monkeypatch):
    """The owner's admission estimate probes and fills the cache; the reservation answered from it reports that
    probe's outcome, not "seeded"."""
    lines = _capture(monkeypatch, scheduler_module, "req")
    probe = PrefixHit(5, {1: 3}, outcome="rewound", fa_end=6, end_window=(1, 2))
    scheduler = _scheduler(monkeypatch, probe, **{scheduler_module.LOOKUP_CACHE_ENV: "1"})
    request = make_request(3, TOKENS, position=0)
    assert scheduler.estimate_prefix_tokens(request, 0) == 5 * TOKENS_PER_BLOCK
    scheduler._worker.hit = PrefixHit(0, outcome="fa_miss")  # a second probe would answer this
    assert scheduler.get_num_new_matched_tokens(request, 0) == (5 * TOKENS_PER_BLOCK, False)
    scheduler.request_finished(request, [])
    (line,) = lines
    assert (line["reason"], line["fa_end_block"], line["end_window"]) == ("rewound", "6", "1/2")
    assert line["resume"] == "-1" and line["computed"] == "-1"  # never scheduled


def test_request_line_is_off_with_the_knob(store_config, monkeypatch):
    lines = _capture(monkeypatch, scheduler_module, "req")
    scheduler = _scheduler(monkeypatch, **{worker_module.LEDGER_ENV: "0"})
    request = make_request(4, TOKENS)
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.request_finished(request, [])
    assert lines == []


def test_only_the_prompt_end_pass_is_marked(store_config, monkeypatch):
    scheduler = _scheduler(monkeypatch)
    request = make_request(5, TOKENS, position=0, last_chunk=False)
    request.context_chunk_size = 5 * TOKENS_PER_BLOCK
    scheduler.get_num_new_matched_tokens(request, 0)
    meta = scheduler.build_connector_meta(SchedulerOutput(new_requests=[data(5, TOKENS, range(5), range(5))]))
    assert all(t.end_block is None and t.end_hash == b"" for t in meta.saves)


# ---- worker: lookup outcome, window count and full-attention end ----


class _FailWindowProbes:
    """Byte store whose existence probe fails for window-group keys."""

    def __init__(self, store, window_prefix):
        self._store, self._prefix = store, window_prefix

    def __getattr__(self, name):
        return getattr(self._store, name)

    def batch_is_exist(self, keys):
        if any(key.startswith(self._prefix) for key in keys):
            raise RuntimeError("probe failed")
        return self._store.batch_is_exist(keys)


def test_lookup_reports_outcome_full_attention_end_and_window_count(store_config, byte_store, monkeypatch):
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout(window=WINDOW)) as worker:
        hashes = CHAIN[:6]
        for block_hash in hashes:
            byte_store.data[worker._namespaces[0].key(block_hash)] = b"f"
        # The end at 6 reads window blocks [4, 6); only block 5 is stored.
        byte_store.data[worker._namespaces[1].key(hashes[5])] = b"w"
        hit = worker.find_prefix_hit(hashes, 0)
        assert (hit.blocks, hit.outcome, hit.fa_end, hit.end_window) == (0, "window_miss", 6, (1, 2))
        byte_store.data[worker._namespaces[1].key(hashes[4])] = b"w"
        hit = worker.find_prefix_hit(hashes, 0)
        assert (hit.blocks, hit.outcome, hit.fa_end, hit.end_window) == (6, "full", 6, (2, 2))
        assert hit == PrefixHit(6, hit.window_present_from)  # ledger fields do not take part in equality
        # Lookups from a later block count only the window pages beyond the device's match.
        hit = worker.find_prefix_hit(hashes[5:], 5)
        assert (hit.fa_end, hit.end_window) == (6, (1, 1))
        worker._store = _FailWindowProbes(byte_store, worker._namespaces[1].prefix)
        hit = worker.find_prefix_hit(hashes, 0)
        assert (hit.blocks, hit.outcome, hit.fa_end) == (0, "probe_failed", 6)
        assert worker._lookup_stats.counts["window_miss"] == 2  # the stats keep their vocabulary


# ---- worker: the prompt-end save line ----


def _cos_worker(byte_store, monkeypatch, capacity, put=None):
    """A lease-aware GC worker on copy-on-save with a host ring of `capacity` bytes (see test_mooncake_store_s8final);
    `put(snapshot)` replaces the put (default: every page written)."""
    cm = _gc_worker(byte_store, monkeypatch, lease_aware=True, delay="0.1")
    worker = cm.__enter__()
    worker._copy_on_save = True
    worker._snapshot_ring = _HostRing(capacity)
    monkeypatch.setattr(worker_module, "_memcpy_batch", lambda *a, **k: True)
    monkeypatch.setattr(
        worker, "_put_snapshot", lambda snapshot: put(snapshot) if put else (len(snapshot.keys), 0, 0)
    )
    return cm, worker


def _drained(worker):
    return _wait(lambda: worker._save_queue.qsize() == 0 and not worker._snapshot_ring._used)


def _fa(block):
    return PageTransfer(CHAIN[block], 0, block)


def _win(block):
    return PageTransfer(CHAIN[block], 1, block)


FA_BYTES, WIN_BYTES = 64, 128  # fake_layout page sizes of the full-attention and window groups


def test_save_line_counts_ring_cuts_over_all_passes_and_the_gc_outcome(store_config, byte_store, monkeypatch):
    lines = _capture(monkeypatch, worker_module, "save")
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=FA_BYTES)
    try:
        hashes, _ = _window_keys(worker, 2)
        # Earlier chunk of request 2 (no end): two of its three full-attention pages are cut.
        _pass(worker, [RequestTransfers(2, [_fa(0), _fa(1), _fa(2)])], [])
        assert _drained(worker) and lines == []
        # The prompt-end pass: request 1 fits whole; request 2 keeps its window and one of three full-attention pages.
        worker._snapshot_ring = _HostRing((2 * WIN_BYTES + FA_BYTES) + (2 * WIN_BYTES + FA_BYTES))
        first = RequestTransfers(1, [_win(8), _win(9), _fa(9)], end_block=10, end_hash=CHAIN[9])
        second = RequestTransfers(2, [_win(6), _win(7), _fa(5), _fa(6), _fa(7)], end_block=8, end_hash=CHAIN[7])
        _pass(worker, [first, second], [PageRemoval(hashes[0], 1, 1), PageRemoval(hashes[1], 1, 2)])
        assert _wait(lambda: len(lines) == 2)
        by_req = {line["req"]: line for line in lines}
        one, two = by_req["1"], by_req["2"]
        assert (one["end_block"], one["end_hash"], one["window"], one["pages"]) == ("10", _h(CHAIN[9]), "2/2", "3/3")
        assert (one["dropped"], one["fa_dropped"], one["put_missing"], one["gc"]) == ("0", "0", "0", "queued")
        assert (two["end_block"], two["end_hash"], two["window"], two["pages"]) == ("8", _h(CHAIN[7]), "2/2", "3/5")
        assert (two["dropped"], two["fa_dropped"], two["put_missing"], two["gc"]) == ("4", "4", "0", "withheld")
        assert worker._ledger_drops == {}  # counts end with the line
    finally:
        cm.__exit__(None, None, None)


def test_save_line_reports_a_cut_window_and_a_failed_put(store_config, byte_store, monkeypatch):
    lines = _capture(monkeypatch, worker_module, "save")
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=WIN_BYTES)
    try:
        _pass(worker, [RequestTransfers(3, [_win(8), _win(9), _fa(9)], end_block=10, end_hash=CHAIN[9])], [])
        assert _wait(lambda: len(lines) == 1)
        assert (lines[0]["window"], lines[0]["pages"], lines[0]["dropped"], lines[0]["fa_dropped"]) == (
            "1/2", "1/3", "2", "1")
        assert lines[0]["gc"] == "-"
    finally:
        cm.__exit__(None, None, None)
    lines.clear()
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=1 << 20,
                             put=lambda snapshot: (len(snapshot.keys) - 1, 0, 0))
    try:
        _pass(worker, [RequestTransfers(4, [_win(8), _win(9), _fa(9)], end_block=10, end_hash=CHAIN[9])], [])
        assert _wait(lambda: len(lines) == 1)
        assert (lines[0]["window"], lines[0]["dropped"], lines[0]["put_missing"]) == ("2/2", "0", "1")
    finally:
        cm.__exit__(None, None, None)


def test_no_save_line_without_an_end_or_with_the_knob_off(store_config, byte_store, monkeypatch):
    lines = _capture(monkeypatch, worker_module, "save")
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=1 << 20)
    try:
        _pass(worker, [RequestTransfers(5, [_fa(0), _fa(1)])], [])
        assert _drained(worker)
        time.sleep(0.1)
        assert lines == []
    finally:
        cm.__exit__(None, None, None)
    monkeypatch.setenv(worker_module.LEDGER_ENV, "0")
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=FA_BYTES)
    try:
        _pass(worker, [RequestTransfers(6, [_win(8), _fa(8), _fa(9)], end_block=10, end_hash=CHAIN[9])], [])
        assert _drained(worker)
        time.sleep(0.1)
        assert lines == [] and worker._ledger_drops == {}
    finally:
        cm.__exit__(None, None, None)


def test_drop_counts_are_capped(store_config, byte_store, monkeypatch):
    monkeypatch.setattr(worker_module, "LEDGER_DROPS_CAP", 2)
    cm, worker = _cos_worker(byte_store, monkeypatch, capacity=0)
    try:
        for request_id in (7, 8, 9):
            _pass(worker, [RequestTransfers(request_id, [_fa(0)])], [])
        assert _drained(worker)
        assert list(worker._ledger_drops) == [9]
    finally:
        cm.__exit__(None, None, None)


# ---- worker: the endpoint GC line ----


def test_gc_line_per_superseding_request_with_retries(store_config, byte_store, monkeypatch):
    lines = _capture(monkeypatch, worker_module, "gc")
    with _gc_worker(byte_store, monkeypatch, lease_aware=True, retries=1, delay="0.1") as worker:
        hashes, keys = _window_keys(worker, 3)
        byte_store.data[keys[0]] = b"w"
        byte_store.data[keys[1]] = b"w"
        byte_store.leased.add(keys[1])  # request 7's second page is leased again
        # keys[2] (request 8's) is gone already
        removals = [PageRemoval(hashes[0], 1, 7), PageRemoval(hashes[1], 1, 7), PageRemoval(hashes[2], 1, 8)]
        worker.bind_connector_meta(MooncakeStoreMetadata(window_removals=removals))
        worker.wait_for_save(None)
        assert _wait(lambda: len(lines) == 3)  # two in the first batch, request 7's retry after it
        first = {line["req"]: line for line in lines[:2]}
        assert {k: first["7"][k] for k in ("removed", "refused", "gone", "retry", "gave_up", "attempt")} == {
            "removed": "1", "refused": "1", "gone": "0", "retry": "1", "gave_up": "0", "attempt": "0"}
        assert {k: first["8"][k] for k in ("removed", "refused", "gone", "retry", "gave_up")} == {
            "removed": "0", "refused": "1", "gone": "1", "retry": "0", "gave_up": "0"}
        last = lines[2]
        assert (last["req"], last["attempt"], last["refused"], last["gave_up"]) == ("7", "1", "1", "1")
        assert worker._gc_stats["gave_up"] == 1 and worker._gc_stats["removed"] == 1
