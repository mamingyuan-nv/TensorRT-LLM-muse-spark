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
"""The pool evictor's LRU clock: the decode-end refresh and the measured eviction age (lru_rules.py, eviction.py;
TRTLLM_MOONCAKE_STORE_DECODE_END_REFRESH).

What matters:
* refresh order: an end whose response finished later leaves later; a refresh re-ages the retained ends on its path
  first; it never moves an end back; a finish that is early (before its endpoint), late (after its end left), missing
  or unknown changes nothing and is counted;
* the index stays consistent: references are what the retained ends imply and every end has its live heap entry,
  under a random mix of saves, refreshes and evictions;
* the eviction age is measured over ordinary ends and moves no end;
* the wire: endpoint and refresh frames, the frontend's refresher over a real socket, the generation client naming
  finished requests, and the scheduler naming a request's end.

No GPU and no Mooncake: the store is an in-process fake (bytes per key, a set of leased keys), the evictor is the real
one in process, and the clock is a number the test moves.
"""

import asyncio
import json
import random
import threading
from collections import Counter
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction, lru_rules
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain, ReuseScope
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    ENDPOINT_GC_EXACT_ENV,
    EVICTOR_ENV,
    LOOKUP_CACHE_ENV,
    SAVE_DEDUPE_ENV,
    WINDOW_REWIND_TAIL_ENV,
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    COPY_ON_SAVE_ENV,
    ENDPOINT_GC_ENV,
    PrefixHit,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TPB = 4
WIN, FA = 0, 1  # layer groups as in Muse Spark: lg0 sliding window, lg1 full attention
NS = {WIN: "ns/lg0", FA: "ns/lg1"}
FA_BYTES, WIN_BYTES = 64, 30


def tokens(base: int, blocks: int) -> list:
    return list(range(base, base + blocks * TPB))


def chain(toks) -> list:
    hashes = BlockHashChain(TPB, ReuseScope())
    hashes.extend(toks)
    return list(hashes.hashes)


def fa_key(block_hash: bytes) -> str:
    return f"{NS[FA]}/{block_hash.hex()}"


def win_key(block_hash: bytes) -> str:
    return f"{NS[WIN]}/{block_hash.hex()}"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeStore:
    """Bytes per key; a removal of a leased key is refused, as Mooncake's remove(force=False) is."""

    def __init__(self):
        self.data = {}
        self.leased = set()

    def put(self, key: str, size: int) -> None:
        self.data.setdefault(key, size)

    def batch_remove(self, keys, force=False):
        out = []
        for key in keys:
            if key in self.leased:
                out.append(eviction.OBJECT_HAS_LEASE)
            elif key in self.data:
                del self.data[key]
                out.append(0)
            else:
                out.append(eviction.OBJECT_NOT_FOUND)
        return out

    def has(self, block_hash: bytes) -> bool:
        return fa_key(block_hash) in self.data

    def bytes(self) -> int:
        return sum(self.data.values())


class Pool:
    """A fake store, the real evictor over it, a context rank's saves and the frontend's refreshes, all sent through
    the evictor's message handlers."""

    def __init__(self, *, small_tokens=0, small_s=300.0):
        self.store = FakeStore()
        self.clock = Clock()
        self.evictor = eviction.PoolEvictor(
            self.store.batch_remove, lambda: (self.store.bytes(), 1 << 40), high=0.9, low=0.8, clock=self.clock,
            demote_small_tokens=small_tokens, demote_small_s=small_s,
        )

    def save(self, toks, *, rid=None, skip=0, gc_end=0, clean=True):
        """A prompt's saves land (its full-attention blocks from `skip` on, the window at its end), then its
        endpoint."""
        hashes = chain(toks)
        end = len(hashes)
        for block in range(skip, end):
            self.store.put(fa_key(hashes[block]), FA_BYTES)
        self.store.put(win_key(hashes[end - 1]), WIN_BYTES)
        frames = eviction.endpoint_message(
            end_block=end, resume_block=skip, hashes=hashes, unit_blocks={WIN: [end - 1]}, commit={WIN: end - 1},
            namespaces=NS, bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB,
            clean=clean, gc_end=gc_end, rank=0, request_id=rid,
        )
        self.evictor.receive(json.loads(frames[1]), frames[2])
        return hashes

    def finished(self, *rids):
        frames = lru_rules.refresh_message(rids)
        assert frames[0] == lru_rules.REFRESH_MAGIC and frames[2] == b""
        self.evictor.refresh_message(json.loads(frames[1]))

    def unit(self, hashes):
        return self.evictor.index.units.get(hashes[-1])

    def evict_one(self):
        """One LRU eviction, as a pass under pressure takes it: the uid of the end that went."""
        unit = self.evictor.index.next_victim()
        assert self.evictor.evict_unit(unit, self.clock()) is not None
        return unit.uid

def check_index(pool: Pool) -> None:
    """Every reference the index keeps is what its entries imply; every end has its heap entry."""
    index = pool.evictor.index
    blocks, pages = Counter(), Counter()
    for unit in index.units.values():
        blocks.update(unit.hash_at(b) for b in range(unit.end))
        pages.update((g, unit.hash_at(b)) for g, b in unit.pages)
    assert dict(blocks) == index.block_refs
    assert dict(pages) == index.page_refs
    heap = set(index._heap)
    for unit in index.units.values():
        assert (unit.priority, unit.version, unit.uid) in heap
        assert unit.priority == index._priority(unit, unit.stamp)


# ---------------------------------------------------------------------------------------------------------------
# decode-end refresh


def test_a_refresh_orders_ends_by_when_their_response_finished():
    def first_out(refresh: bool) -> str:
        pool = Pool()
        a = pool.save(tokens(0, 6), rid=1)  # A's prefill ends first ...
        pool.clock.now += 5
        b = pool.save(tokens(1000, 6), rid=2)  # ... B's 5 s later
        pool.clock.now += 15
        if refresh:
            pool.finished(1)  # A's response finished at +20 s; B's is still streaming
        check_index(pool)
        return {a[-1]: "A", b[-1]: "B"}[pool.evict_one()]

    assert first_out(refresh=False) == "A"
    assert first_out(refresh=True) == "B"


def test_a_refresh_reages_the_retained_ends_on_its_path_first():
    pool = Pool()
    head = tokens(0, 4)
    e0 = pool.save(head, rid=10)  # turn 1 ends at block 4
    pool.clock.now += 1
    e1 = pool.save(head + tokens(500, 3), rid=11)  # turn 2 extends it (no endpoint GC here: turn 1 stays retained)
    pool.clock.now += 1
    other = pool.save(tokens(9000, 5), rid=12)
    pool.clock.now += 30
    pool.finished(11)
    u0, u1 = pool.unit(e0), pool.unit(e1)
    assert u0.stamp == u1.stamp == pool.clock.now and u0.version < u1.version
    assert pool.evictor.refresh.stats["refreshed"] == 1
    assert pool.evictor.refresh.moved_s == pytest.approx(31.0)  # turn 2's end was saved 31 s before its finish
    check_index(pool)
    assert [pool.evict_one() for _ in range(3)] == [other[-1], e0[-1], e1[-1]]
    check_index(pool)


def test_a_refresh_never_moves_an_end_back():
    pool = Pool()
    h = pool.save(tokens(0, 5), rid=1)
    unit = pool.unit(h)
    stamp, version = unit.stamp, unit.version
    pool.evictor.index.refresh(unit, stamp - 10.0)
    assert (unit.stamp, unit.version) == (stamp, version)
    pool.finished(1)  # in the same instant as the save: nothing to move
    assert (unit.stamp, unit.version) == (stamp, version)
    assert pool.evictor.refresh.moved_s == 0.0
    check_index(pool)


def test_a_finish_before_its_endpoint_is_counted_and_the_endpoint_stamps_itself():
    pool = Pool()
    pool.finished(5)  # a decode shorter than the save's landing
    assert pool.evictor.refresh.stats["unknown"] == 1
    pool.clock.now += 2
    h = pool.save(tokens(0, 5), rid=5)
    stats = pool.evictor.refresh.stats
    assert stats["early"] == 1 and stats["saved"] == 0 and 5 not in pool.evictor.refresh.ends
    assert pool.unit(h).stamp == pool.clock.now


def test_a_finish_after_its_end_left_the_index_changes_nothing():
    pool = Pool()
    gone = pool.save(tokens(5000, 4), rid=3)
    pool.clock.now += 1
    t1 = tokens(0, 4)
    e1 = pool.save(t1, rid=1)
    pool.clock.now += 3
    # The next turn resumed exactly at turn 1's end: its endpoint GC retires that end before turn 1's response ended.
    e2 = pool.save(t1 + tokens(700, 3), rid=2, skip=4, gc_end=4)
    assert pool.unit(e1) is None and pool.unit(e2) is not None
    assert pool.evict_one() == gone[-1]  # and this one the LRU took while its response was streaming
    before = {uid: (u.stamp, u.version) for uid, u in pool.evictor.index.units.items()}
    pool.finished(1, 3)
    assert pool.evictor.refresh.stats["gone"] == 2 and pool.evictor.refresh.stats["refreshed"] == 0
    assert {uid: (u.stamp, u.version) for uid, u in pool.evictor.index.units.items()} == before
    check_index(pool)


def test_an_end_whose_finish_never_comes_keeps_its_save_time_and_is_forgotten():
    pool = Pool()
    h = pool.save(tokens(0, 5), rid=9)
    stamp = pool.unit(h).stamp
    pool.clock.now += lru_rules.REQUEST_ENDS_TTL_S + 1
    assert pool.evictor.run_pass() == 0  # under the watermark: only the expiries run
    assert pool.evictor.refresh.stats["expired"] == 1 and 9 not in pool.evictor.refresh.ends
    assert pool.unit(h).stamp == stamp
    pool.finished(9)
    assert pool.evictor.refresh.stats["unknown"] == 1 and pool.unit(h).stamp == stamp
    assert "decode-end refresh: ends named 1" in pool.evictor.report(0, 1)


def test_a_malformed_refresh_is_counted_not_raised():
    pool = Pool()
    pool.evictor.refresh_message({"ids": ["x"]})
    pool.evictor.refresh_message({})
    assert pool.evictor.stats["malformed"] == 2


# ---------------------------------------------------------------------------------------------------------------
# the index under a random mix


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_index_stays_consistent_under_a_random_mix(seed):
    """Conversations in four trees with a shared head: turns are saved (some resume exactly at the previous end, whose
    window the endpoint GC then retires), finish (refresh, sometimes late or twice), and the LRU evicts. After every
    step the references are what the retained ends imply and every end has its live heap entry; a refresh never makes
    an end older."""
    rng = random.Random(seed)
    pool = Pool()
    heads = [tokens(100_000 * (t + 1), 3) for t in range(4)]
    lasts = []  # (tokens, rid) of each conversation's last prompt
    saved = []
    rid = 0
    for _ in range(500):
        pool.clock.now += rng.random() * 2.0
        op = rng.random()
        if op < 0.45 or not pool.evictor.index.units:
            rid += 1
            if lasts and rng.random() < 0.6:
                base, _ = rng.choice(lasts)
                exact = rng.random() < 0.5
                toks = base + tokens(rid * 1000, rng.randint(1, 3))
                blocks = len(base) // TPB
                pool.save(toks, rid=rid, skip=blocks, gc_end=blocks if exact and pool.unit(chain(base)) else 0)
            else:
                toks = rng.choice(heads) + tokens(rid * 1000, rng.randint(1, 3))
                pool.save(toks, rid=rid)
            lasts.append((toks, rid))
            saved.append(rid)
        elif op < 0.8:
            finished = rng.choice(saved)
            hashes = chain(next(t for t, r in lasts if r == finished))
            unit = pool.unit(hashes)
            before = unit.stamp if unit is not None else None
            pool.finished(finished)
            if unit is not None and pool.unit(hashes) is unit:
                assert unit.stamp >= before
        else:
            pool.evict_one()
        if rng.random() < 0.05:
            pool.evictor.run_pass()  # expiries
        check_index(pool)
    stats = pool.evictor.refresh.stats
    # Not vacuous: ends were refreshed, retired before their finish, and evicted.
    assert stats["refreshed"] >= 30 and pool.evictor.stats["units_evicted"] >= 30
    assert stats["gone"] + stats["unknown"] >= 10


# ---------------------------------------------------------------------------------------------------------------
# the measured eviction age (reported; no decision reads it)


def test_the_eviction_age_is_measured_and_moves_no_end():
    pool = Pool(small_tokens=5 * TPB, small_s=300.0)  # ends under 5 blocks are small, ordered 300 s older
    evictor = pool.evictor
    for i in range(lru_rules.EvictionAges.MIN_SAMPLES):
        unit = pool.unit(pool.save(tokens(10_000 * (i + 1), 6)))
        assert evictor.evict_unit(unit, unit.stamp + 200.0) is not None
    small = pool.unit(pool.save(tokens(2 * 10 ** 6, 2)))
    assert evictor.evict_unit(small, small.stamp + 5.0) is not None  # small ends do not count ...
    dirty = pool.unit(pool.save(tokens(3 * 10 ** 6, 6), clean=False))
    assert evictor.evict_unit(dirty, dirty.stamp + 1.0) is not None  # ... nor unclean ones
    assert evictor.ages.count == lru_rules.EvictionAges.MIN_SAMPLES and evictor.ages.median == 200.0
    later = pool.unit(pool.save(tokens(4 * 10 ** 6, 2)))
    assert evictor.index.demote_small_s == 300.0 and later.priority == pool.clock.now - 300.0  # the fixed lead
    assert "median LRU eviction age 200 s" in evictor.report(0, 1)


def test_eviction_ages_median_is_recomputed_in_steps():
    ages = lru_rules.EvictionAges()
    for i in range(ages.MIN_SAMPLES - 1):
        assert not ages.add(10.0)
    assert ages.add(10.0) and ages.median == 10.0
    for _ in range(ages.EVERY - 1):
        assert not ages.add(1000.0)
    assert ages.add(1000.0) and ages.median == 10.0  # 256 of 384 samples are 10 s
    for _ in range(ages.WINDOW):
        ages.add(50.0)
    assert ages.median == 50.0 and len(ages.ages) == ages.WINDOW


# ---------------------------------------------------------------------------------------------------------------
# the wire


def test_an_endpoint_names_its_request_only_when_asked():
    hashes = chain(tokens(0, 4))
    kwargs = dict(end_block=4, resume_block=0, hashes=hashes, unit_blocks={WIN: [3]}, commit={WIN: 3}, namespaces=NS,
                  bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB,
                  clean=True, gc_end=0, rank=2)
    header = json.loads(eviction.endpoint_message(**kwargs)[1])
    assert "rid" not in header
    header = json.loads(eviction.endpoint_message(**kwargs, request_id=1 << 41)[1])
    assert header["rid"] == 1 << 41


class _RecordingSocket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames, flags=0):
        self.sent.append(list(frames))


def _publisher():
    publisher = object.__new__(eviction.EndpointPublisher)
    publisher._worker = SimpleNamespace(
        _rank=3, _addressing=SimpleNamespace(tokens_per_block=TPB), _endpoint_gc=False,
        windowed_group_ids=(WIN,), sink_blocks=lambda group: 0, stale_blocks=lambda group, history: (0, 0),
        _namespaces={g: SimpleNamespace(prefix=p, bytes_per_page=FA_BYTES if g == FA else WIN_BYTES)
                     for g, p in NS.items()},
    )
    publisher._lock = threading.Lock()
    publisher._socket = _RecordingSocket()
    publisher._again = type("Again", (Exception,), {})
    publisher._noblock = 0
    publisher.sent = publisher.dropped = 0
    publisher.busy_s = publisher.max_call_s = 0.0
    publisher._next_report = float("inf")
    return publisher


def test_the_publisher_names_the_request_of_an_end_and_the_evictor_maps_it():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import EndpointRef

    publisher = _publisher()
    hashes = chain(tokens(0, 5))
    publisher(EndpointRef(5, 2, SimpleNamespace(hashes=hashes), {WIN: [4]}, rid=1 << 42), True)
    publisher(EndpointRef(5, 2, SimpleNamespace(hashes=hashes), {WIN: [4]}), True)
    (named, plain) = publisher._socket.sent
    assert named[0] == plain[0] == eviction.MAGIC and publisher.sent == 2
    assert json.loads(named[1])["rid"] == 1 << 42 and "rid" not in json.loads(plain[1])
    pool = Pool()
    pool.evictor.receive(json.loads(named[1]), named[2])
    assert pool.evictor.refresh.ends[1 << 42][0] == hashes[-1]


def test_the_frontend_refresher_names_finished_requests_over_a_real_socket(tmp_path, monkeypatch):
    zmq = pytest.importorskip("zmq")
    from tensorrt_llm.serve import decode_end_refresh as frontend

    assert frontend.REFRESH_MAGIC == lru_rules.REFRESH_MAGIC
    assert frontend.DECODE_END_REFRESH_ENV == lru_rules.DECODE_END_REFRESH_ENV
    assert frontend.EVICTOR_ENV == EVICTOR_ENV
    monkeypatch.delenv(frontend.DECODE_END_REFRESH_ENV, raising=False)
    assert frontend.DecodeEndRefresher.from_env() is None
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    port = pull.bind_to_random_port("tcp://127.0.0.1")
    address_file = tmp_path / "evictor.addr"
    monkeypatch.setenv(frontend.DECODE_END_REFRESH_ENV, "1")
    monkeypatch.setenv(frontend.EVICTOR_ENV, f"file:{address_file}")
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    refresher = frontend.DecodeEndRefresher.from_env()
    request = SimpleNamespace(disaggregated_params=SimpleNamespace(disagg_request_id=42, ctx_request_id=None))
    try:
        refresher.finished(request)  # the evictor has not written its address yet: dropped, counted, no wait
        assert refresher.unresolved == 1 and refresher.sent == 0
        address_file.write_text(f"127.0.0.1:{port} 76\n")  # an earlier job's file is not this job's evictor
        refresher._retry_at = 0.0
        refresher.finished(request)
        assert refresher.unresolved == 2
        address_file.write_text(f"127.0.0.1:{port} 77\n")
        refresher._retry_at = 0.0
        refresher.finished(request)
        refresher.finished(SimpleNamespace(disaggregated_params=None))
        assert refresher.sent == 1 and refresher.unnamed == 1
        assert pull.poll(5000)
        frames = pull.recv_multipart()
    finally:
        refresher.close()
        pull.close(0)
        context.term()
    pool = Pool()
    h = pool.save(tokens(0, 5), rid=42)
    pool.clock.now += 9
    assert frames[0] == lru_rules.REFRESH_MAGIC
    pool.evictor.refresh_message(json.loads(frames[1]))
    assert pool.unit(h).stamp == pool.clock.now


def test_the_generation_client_names_a_request_once_it_finished_successfully():
    pytest.importorskip("aiohttp")
    pytest.importorskip("msgspec")
    from tensorrt_llm.serve import openai_client

    client = openai_client.OpenAIHttpClient.__new__(openai_client.OpenAIHttpClient)
    named, finished = [], []
    client._decode_end = SimpleNamespace(finished=named.append)
    client._metrics_collector = SimpleNamespace(completed_requests=SimpleNamespace(inc=lambda: None))

    async def finish_request(request, session, success=True, req_id=None):
        finished.append(success)

    client._router = SimpleNamespace(finish_request=finish_request)
    client._session = None
    asyncio.run(client._finish_request("ok"))
    asyncio.run(client._finish_request("failed", success=False))
    assert named == ["ok"] and finished == [True, False]


# ---------------------------------------------------------------------------------------------------------------
# the scheduler: a request's end names it (decode-end refresh)

WINDOW_TOKENS = 16


class _Worker:
    """The leader's view of the process-local worker for one sliding-window and one full-attention group."""

    windowed_group_ids = (WIN,)

    def __init__(self):
        self.hit = PrefixHit(0, outcome="fa_miss", fa_end=0)
        self.endpoint_publisher = None
        self._namespaces = {WIN: SimpleNamespace(prefix=NS[WIN], bytes_per_page=WIN_BYTES),
                            FA: SimpleNamespace(prefix=NS[FA], bytes_per_page=FA_BYTES)}
        self._addressing = SimpleNamespace(tokens_per_block=TPB)
        self._endpoint_gc = False
        self._rank = 0

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        if layer_group_id != WIN:
            return 0, 0
        return 0, max(0, (history_length + 1 - WINDOW_TOKENS) // TPB)

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        return self.hit

    def count_prefix_hit(self, block_hashes):
        return 0

    def window_blocks_stored(self, block_hashes, blocks_by_group):
        return {g: set() for g in blocks_by_group}


@pytest.fixture
def rules_env(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(json.dumps({
        "metadata_server": "http://127.0.0.1:8080/metadata", "master_server_address": "127.0.0.1:50051",
        "protocol": "tcp", "device_name": "", "global_segment_size": "1GiB", "local_buffer_size": "256MiB",
        "model_key": "test-model",
    }))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    for name in (ENDPOINT_GC_ENV, ENDPOINT_GC_EXACT_ENV, WINDOW_REWIND_TAIL_ENV, LOOKUP_CACHE_ENV, SAVE_DEDUPE_ENV,
                 COPY_ON_SAVE_ENV, lru_rules.DECODE_END_REFRESH_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(EVICTOR_ENV, "127.0.0.1:1")
    monkeypatch.setenv(COPY_ON_SAVE_ENV, "1")  # as deployed: a pass's pages come from its scheduler output
    return monkeypatch


def _scheduler(worker):
    llm_args = SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB,
                                        block_reuse_config=SimpleNamespace(swa_endpoint_rewind_tokens=0)),
        tensor_parallel_size=1, pipeline_parallel_size=1, context_parallel_size=1, sparse_attention_config=None,
        kv_connector_config=SimpleNamespace(connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)),
    )
    scheduler = MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = worker
    return scheduler


def _request(request_id, toks):
    return SimpleNamespace(
        request_id=request_id, cache_salt=None, lora_task_id=None, multimodal_hashes=None, multimodal_positions=None,
        multimodal_lengths=None, get_tokens=lambda _beam=0, _tokens=tuple(toks): list(_tokens),
        is_context_init_state=True, is_last_context_chunk=False, context_current_position=0, context_chunk_size=None,
    )


def _prefill(scheduler, request, toks, chunk_tokens, *, until=None):
    """Schedule `request`'s prompt chunk by chunk (until `until` tokens): each pass's connector metadata."""
    passes, position, first = [], 0, True
    end = len(toks) if until is None else until
    while position < end:
        size = min(chunk_tokens, len(toks) - position)
        request.context_current_position = position
        request.context_chunk_size = size
        request.is_last_context_chunk = position + size >= len(toks)
        blocks = -(-(position + size) // TPB)
        _, held_from = scheduler._worker.stale_blocks(WIN, position)
        pages = [[request.request_id * 10_000 + b if b >= held_from else BAD_PAGE_INDEX for b in range(blocks)],
                 [request.request_id * 10_000 + 1_000 + b for b in range(blocks)]]
        data = RequestData(request_id=request.request_id, new_tokens=list(toks) if first else [], new_block_ids=[],
                           computed_position=position, num_scheduled_tokens=size,
                           current_block_ids_by_layer_group=pages)
        output = SchedulerOutput()
        (output.new_requests if first else output.cached_requests).append(data)
        passes.append(scheduler.build_connector_meta(output))
        scheduler.confirm_forwarded_saves()
        position += size
        first = False
    return passes


@pytest.mark.parametrize("refresh", [False, True], ids=["off", "on"])
def test_the_scheduler_names_the_request_of_its_end_only_with_the_refresh(rules_env, refresh):
    if refresh:
        rules_env.setenv(lru_rules.DECODE_END_REFRESH_ENV, "1")
    worker = _Worker()
    scheduler = _scheduler(worker)
    toks = tokens(0, 24)
    request = _request(1, toks)
    worker.hit = PrefixHit(0, outcome="window_miss", fa_end=10, end_window=(0, 4))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    passes = _prefill(scheduler, request, toks, 32)
    endpoint = passes[-1].saves[0].endpoint
    assert endpoint is not None and endpoint.rid == (1 if refresh else None)


def test_the_scheduler_names_nothing_without_the_evictor(rules_env):
    rules_env.setenv(lru_rules.DECODE_END_REFRESH_ENV, "1")
    rules_env.delenv(EVICTOR_ENV)
    scheduler = _scheduler(_Worker())
    assert not scheduler._endpoint_rid


def test_a_socket_error_never_fails_a_frontend_finish():
    """The evictor is advisory: a refresh that cannot be sent is counted, never raised."""
    from tensorrt_llm.serve import decode_end_refresh as frontend

    def broken(*args, **kwargs):
        raise RuntimeError("socket closed")

    refresher = frontend.DecodeEndRefresher("127.0.0.1:1")
    refresher._socket = SimpleNamespace(send_multipart=broken)
    refresher._noblock = 0
    refresher.send(5)
    assert refresher.dropped == 1 and refresher.sent == 0
