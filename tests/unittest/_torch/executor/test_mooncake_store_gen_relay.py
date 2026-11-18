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
"""Gen relay (TRTLLM_MOONCAKE_STORE_GEN_RELAY): the lease protocol, the evictor's lease bookkeeping and eviction order,
the generation rank's completion relay, and the failure paths.

Runs without a GPU, KVCM or Mooncake: the store is an in-process fake that keeps the bytes it is handed, the
generation rank's "device" pages are host memory a fake addressing points at, its copier is a memmove, and its link
to the evictor calls a real `PoolEvictor` in process (through the same frame handler the service uses).
"""

import ctypes
import functools
import json
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction, gen_relay
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain, ReuseScope
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.staging import HostSnapshotRing

pytestmark = pytest.mark.cpu_only

TPB = 4
FA, WIN = 1, 0  # layer groups as in Muse Spark: lg0 sliding window, lg1 full attention
NS = {WIN: "ns/lg0", FA: "ns/lg1"}
FA_BYTES = 64  # two regions of 32 B per full-attention page
WIN_BYTES = 30
FLOOR_TOKENS = 8  # -> floor block 2
SEED = ReuseScope().seed()


def prompt(base: int, blocks: int):
    return list(range(base, base + blocks * TPB))


def chain(tokens):
    hashes = BlockHashChain(TPB, ReuseScope())
    hashes.extend(tokens)
    return list(hashes.hashes)


def page_bytes(block_hash: bytes, size: int = FA_BYTES) -> bytes:
    """What a "computed" page of a block holds, on every rank (deterministic in the block's content)."""
    return (block_hash * (size // len(block_hash) + 1))[:size]


def fa_key(block_hash: bytes) -> str:
    return f"{NS[FA]}/{block_hash.hex()}"


class FakeStore:
    """Keeps bytes per key. Puts read the source address (host memory here, as the ring is)."""

    def __init__(self):
        self.data = {}
        self.lock = threading.Lock()
        self.put_fail = set()
        self.puts = []

    def register_buffer(self, address, size):
        return 0

    def unregister_buffer(self, address):
        return 0

    def put_bytes(self, key, value):
        with self.lock:
            self.data[key] = bytes(value)

    def batch_put_from_multi_buffers(self, keys, addresses, sizes):
        out = []
        with self.lock:
            for key, (address,), (size,) in zip(keys, addresses, sizes):
                self.puts.append(key)
                if key in self.put_fail:
                    out.append(-200)
                elif key in self.data:
                    out.append(-705)  # already there
                else:
                    self.data[key] = ctypes.string_at(address, size)
                    out.append(0)
        return out

    def batch_is_exist(self, keys):
        with self.lock:
            return [1 if key in self.data else 0 for key in keys]

    def batch_remove(self, keys, force=False):
        with self.lock:
            out = []
            for key in keys:
                if key in self.data:
                    del self.data[key]
                    out.append(0)
                else:
                    out.append(eviction.OBJECT_NOT_FOUND)
            return out


class Ctx:
    """A context rank: stores a prompt's pages write-through and sends its endpoint (with a lease) to the evictor."""

    def __init__(self, store, evictor, lock):
        self.store, self.evictor, self.lock = store, evictor, lock

    def prefill(self, tokens, *, lease_id=None, floor=2, clean=True, window_blocks=None):
        hashes = chain(tokens)
        end = len(hashes)
        for block_hash in hashes:
            if fa_key(block_hash) not in self.store.data:
                self.store.put_bytes(fa_key(block_hash), page_bytes(block_hash))
        window = window_blocks if window_blocks is not None else [end - 1]
        for block in window:
            self.store.put_bytes(f"{NS[WIN]}/{hashes[block].hex()}", page_bytes(hashes[block], WIN_BYTES))
        frames = eviction.endpoint_message(
            end_block=end, resume_block=0, hashes=hashes, unit_blocks={WIN: window}, commit={WIN: window[-1]},
            namespaces=NS, bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB,
            clean=clean, gc_end=0, rank=0, lease=(lease_id, floor) if lease_id is not None else None,
        )
        with self.lock:
            self.evictor.receive(json.loads(frames[1]), frames[2])
        return hashes


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make_pool(fill_bytes=None, **kwargs):
    """(store, evictor, ctx, lock, clock); fill() reports `fill_bytes[0]` of 1000 when set, else the store's bytes."""
    store = FakeStore()
    clock = Clock()
    state = {"fill": fill_bytes}

    def fill():
        if state["fill"] is not None:
            return state["fill"], 1000
        return sum(len(v) for v in store.data.values()), 1000

    kwargs.setdefault("lease_min_age_s", 0.0)  # the master read lease is modelled only where a test says so
    kwargs.setdefault("relay_liveness_s", 0.0)  # relay liveness is modelled only where a test says so
    evictor = eviction.PoolEvictor(lambda keys: store.batch_remove(keys, False), fill, high=0.9, low=0.8,
                                   clock=clock, **kwargs)
    lock = threading.RLock()
    return store, evictor, Ctx(store, evictor, lock), lock, clock, state


def sweep(evictor):
    """Every live lease swept as far as it goes: a pass whose need covers all leased bytes (the real LeaseBook path)."""
    return evictor.leases.evict(1 << 62, evictor._clock(), evictor._remove)


def release(evictor, lease_id, blocks):
    reply = eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.release_frames(lease_id, blocks, 0, 7))
    assert reply[0] == b"gen"
    return gen_relay.parse_reply(reply[1:])


# ---------------------------------------------------------------------------------------------------------------
# protocol


def test_endpoint_message_carries_a_lease_only_when_given():
    hashes = chain(prompt(0, 6))
    kwargs = dict(end_block=6, resume_block=0, hashes=hashes, unit_blocks={WIN: [5]}, commit={WIN: 5}, namespaces=NS,
                  bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB,
                  clean=True, gc_end=0, rank=3)
    assert "lease" not in json.loads(eviction.endpoint_message(**kwargs)[1])
    header = json.loads(eviction.endpoint_message(**kwargs, lease=(42, 2))[1])
    assert header["lease"] == {"id": 42, "from": 2}
    # The publisher's view of an endpoint: a floor at or past the end means nothing to lease.
    assert eviction._endpoint_lease(SimpleNamespace(lease=(42, 2)), 6) == (42, 2)
    assert eviction._endpoint_lease(SimpleNamespace(lease=(42, 6)), 6) is None
    assert eviction._endpoint_lease(SimpleNamespace(), 6) is None


def test_release_reply_round_trip_and_malformed_messages():
    store, evictor, ctx, lock, clock, state = make_pool()
    # Unknown lease: answered, not an error.
    header, hashes = release(evictor, 5, 10)
    assert header["status"] == "unknown" and header["seq"] == 7 and hashes == b""
    # Wrong tag or garbage: no reply, counted.
    assert eviction.handle_relay_frames(evictor, [b"gen", b"", b"other", b"{}"]) is None
    assert eviction.handle_relay_frames(evictor, [b"gen", b"", eviction.RELAY_MAGIC, b"not json"]) is None
    reply = eviction.handle_relay_frames(evictor, [b"gen", b"", eviction.RELAY_MAGIC, b'{"op": "release"}'])
    assert json.loads(reply[3])["status"] == "malformed"
    assert evictor.stats["malformed"] == 3
    # A reply whose blob does not match its ranges is refused by the generation side.
    bad = [b"", gen_relay.RELAY_MAGIC, json.dumps({"status": "relay", "ranges": [[1, 3]]}).encode(), b"x" * 16]
    assert gen_relay.parse_reply(bad) is None
    bad = [b"", gen_relay.RELAY_MAGIC, json.dumps({"status": "relay", "ranges": [[3, 1]]}).encode(), b""]
    assert gen_relay.parse_reply(bad) is None


def test_range_helpers():
    assert gen_relay.merge_ranges([(5, 7), (1, 3), (3, 4), (6, 9), (10, 10)]) == [[1, 4], [5, 9]]
    assert eviction.runs([7, 2, 3, 4, 9]) == [[2, 5], [7, 8], [9, 10]]
    assert gen_relay._runs(np.array([2, 3, 4, 7, 9, 10])) == [[2, 5], [7, 8], [9, 11]]
    assert gen_relay._subtract([[0, 10]], [[2, 4], [6, 7]]) == [[0, 2], [4, 6], [7, 10]]
    assert gen_relay.range_blocks([[0, 10], [12, 13]]) == 11


def test_chain_hashes_equal_the_connector_chain():
    tokens = prompt(7, 700)
    assert gen_relay.chain_hashes(tokens, TPB, SEED, 700, yield_every=64) == b"".join(chain(tokens))
    assert gen_relay.chain_hashes(tokens, TPB, SEED, 10) == b"".join(chain(tokens)[:10])
    assert gen_relay.chain_hashes(tokens[:-1], TPB, SEED, 700) == b"".join(chain(tokens)[:699])


# ---------------------------------------------------------------------------------------------------------------
# lease bookkeeping


def test_grant_needs_a_clean_end_and_ignores_late_and_duplicate_grants():
    store, evictor, ctx, lock, clock, state = make_pool()
    ctx.prefill(prompt(0, 8), lease_id=1, clean=False)
    assert evictor.leases.stats["granted"] == 0
    ctx.prefill(prompt(100, 8), lease_id=2)
    ctx.prefill(prompt(100, 8), lease_id=2)
    assert evictor.leases.stats["granted"] == 1 and evictor.leases.stats["dup"] == 1
    # Released before its grant arrived (a decode shorter than the save): the late grant is ignored.
    assert release(evictor, 3, 8)[0]["status"] == "unknown"
    ctx.prefill(prompt(200, 8), lease_id=3)
    assert evictor.leases.stats["late"] == 1 and 3 not in evictor.leases.live
    # A floor at the end: nothing to lease.
    ctx.prefill(prompt(300, 2), lease_id=4)
    assert 4 not in evictor.leases.live


def test_session_unique_blocks_exclude_the_floor_and_blocks_another_session_holds():
    store, evictor, ctx, lock, clock, state = make_pool()
    shared = prompt(0, 5)
    # A sibling session (another lane of the tree) shares blocks [0, 5).
    ctx.prefill(shared + prompt(500, 3))
    # This conversation's earlier turn, an ancestor on the leased path: it does NOT protect its blocks.
    ctx.prefill(shared + prompt(900, 2))
    hashes = ctx.prefill(shared + prompt(900, 2) + prompt(1000, 4), lease_id=9, floor=2)
    lease = evictor.leases.live[9]
    assert evictor.leases.removable(lease) == [10, 9, 8, 7, 6, 5]
    # A floor above the shared prefix stops the walk there.
    lease.floor = 8
    assert evictor.leases.removable(lease) == [10, 9, 8]
    assert hashes[5] == chain(shared + prompt(900, 2))[5]


def test_leased_blocks_go_first_oldest_lease_first_and_nothing_below_the_watermark():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=850)
    old_unit = ctx.prefill(prompt(5000, 6))  # an old end LRU would evict first
    clock.now += 10
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    clock.now += 1
    b = ctx.prefill(prompt(100, 8), lease_id=2)
    # Below the high watermark (0.9): nothing goes, leases or not.
    assert evictor.run_pass() == 0
    state["fill"] = 950  # need 150 B = 3 FA pages of 64 B
    assert evictor.run_pass() == 3 * FA_BYTES
    # Only what the pass needs, tail first: blocks [5, 8) of the oldest lease; [2, 5) stay in the pool, leased.
    assert evictor.leases.live[1].removed == [[5, 8]] and not evictor.leases.live[1].swept
    assert not evictor.leases.live[2].removed
    assert all(fa_key(a[block]) in store.data for block in range(5))
    assert all(fa_key(h) in store.data for h in b + old_unit)
    assert evictor.stats["units_evicted"] == 0
    # The next pass continues below the removed tail of the same lease, then the next lease, before any LRU unit.
    evictor.run_pass()
    assert evictor.leases.live[1].removed == [[2, 8]] and not evictor.leases.live[2].removed
    evictor.run_pass()  # lease 1 has nothing left above its floor: lease 2's tail
    assert evictor.leases.live[1].swept and evictor.leases.live[2].removed == [[5, 8]]
    assert all(fa_key(a[block]) in store.data for block in range(2))  # below the floor
    assert all(fa_key(h) in store.data for h in old_unit)


def test_a_lease_sweep_stops_at_the_need_and_does_not_overshoot_the_low_watermark():
    """Stress 1984133: removing a whole session-unique suffix per lease left the fill 4 % under the low mark
    (0.903 with low 0.94): capacity evicted for nothing. A pass frees at least its need, by less than one block."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=None)
    for lease_id in (1, 2):
        ctx.prefill(prompt(100 * lease_id, 40), lease_id=lease_id)  # 38 leasable blocks each
    used = sum(len(v) for v in store.data.values())
    evictor._fill = lambda: (sum(len(v) for v in store.data.values()), int(used / 0.95))  # fill 0.95
    capacity = int(used / 0.95)
    need = used - int(0.8 * capacity)
    freed = evictor.run_pass()
    assert need <= freed < need + FA_BYTES
    left = sum(len(v) for v in store.data.values())
    assert 0.8 * capacity - FA_BYTES < left <= 0.8 * capacity
    assert not evictor.leases.live[1].swept or not evictor.leases.live[2].removed


def test_lease_budget_bounds_the_removal_rate():
    # 200 B/s with a 2-s burst (400 B); each lease has 384 B leasable; each pass needs 4200 B (more than all leases),
    # so the budget, not the need, decides.
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=5000, lease_budget_gibps=200 / (1 << 30))
    for lease_id in (1, 2, 3):
        ctx.prefill(prompt(100 * lease_id, 8), lease_id=lease_id)
    live = evictor.leases.live
    evictor.run_pass()  # bucket 400 -> lease 1 (384, 16 left) -> lease 2 overdraws once (-368)
    assert live[1].removed and live[2].removed and not live[3].removed
    assert evictor.leases.stats["budget_stops"] == 1
    clock.now += 0.1
    evictor.run_pass()  # bucket -348: no lease sweep
    assert not live[3].removed and evictor.leases.stats["budget_stops"] == 2
    clock.now += 2.5
    evictor.run_pass()  # bucket +152 -> lease 3
    assert live[3].removed
    # Over the whole run: at most burst + rate x time + one sweep of overdraft.
    assert evictor.leases.stats["removed_bytes"] <= 400 + 200 * 2.6 + 384


def test_a_refused_block_stays_and_is_retried_later():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    in_use = fa_key(a[7])
    real = evictor._remove

    def remove(keys):
        return [eviction.OBJECT_HAS_LEASE if key == in_use else store.batch_remove([key])[0] for key in keys]

    evictor._remove = remove
    sweep(evictor)
    lease = evictor.leases.live[1]
    # A lookup reads block 7: it stays (and is not counted as gone), the rest of the suffix goes.
    assert lease.removed == [[2, 7]]
    assert in_use in store.data and evictor.leases.stats["refused_keys"] == 1 and lease.retry_at > clock.now
    assert not lease.swept
    evictor._remove = real
    state["fill"] = 850
    clock.now += 1
    evictor.run_pass()
    assert lease.removed == [[2, 7]]  # no pressure, and the retry time is not reached anyway
    clock.now += eviction.LEASE_RETRY_S
    state["fill"] = 950
    sweep(evictor)
    assert lease.removed == [[2, 8]] and lease.swept and in_use not in store.data


# ---------------------------------------------------------------------------------------------------------------
# completion relay (evictor side)


def test_release_names_exactly_what_went_and_a_landing_reages_the_end():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    sweep(evictor)
    header, hashes = release(evictor, 1, 8)
    assert header["status"] == "relay" and header["ranges"] == [[2, 8]]
    assert hashes == b"".join(a[2:8])
    assert header["ns"] == {str(FA): NS[FA]} and header["groups"] == [FA] and header["bpp"] == {str(FA): FA_BYTES}
    assert 1 in evictor.leases.relaying and 1 not in evictor.leases.live
    unit = evictor.index.units[a[7]]
    version = unit.version
    clock.now += 3
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.landed_frames(1, [], 0))
    assert 1 not in evictor.leases.relaying and unit.clean and unit.version > version
    assert unit.priority == clock.now
    assert evictor.leases.stats["landed_ok_blocks"] == 6
    # A second release of a finished lease is unknown (tombstoned), never a second relay.
    assert release(evictor, 1, 8)[0]["status"] == "unknown"


def test_release_without_removals_says_none_and_the_lease_stops_being_evictable():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=850)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    assert release(evictor, 1, 8)[0]["status"] == "none"
    state["fill"] = 950
    evictor.run_pass()
    # Not leased any more: only the LRU order applies (the end itself is the only unit, so it goes whole).
    assert evictor.leases.stats["removed_keys"] == 0


def test_a_generation_rank_holding_fewer_blocks_cannot_restore_the_rest():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    sweep(evictor)
    header, _ = release(evictor, 1, 5)
    assert header["ranges"] == [[2, 5]]
    assert not evictor.index.units[a[7]].clean  # blocks 5-7 are not coming back
    assert evictor.leases.stats["release_short"] == 1


# ---------------------------------------------------------------------------------------------------------------
# failure paths (evictor side)


def test_relay_that_never_lands_and_lease_never_released_mark_the_end_first():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950, lease_ttl_s=100, relay_ttl_s=10)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    b = ctx.prefill(prompt(100, 8), lease_id=2)
    sweep(evictor)
    sweep(evictor)
    assert release(evictor, 1, 8)[0]["status"] == "relay"
    # Relay timeout: released, never landed.
    clock.now += 11
    state["fill"] = 100
    evictor.run_pass()
    assert evictor.leases.stats["relay_expired"] == 1 and not evictor.index.units[a[7]].clean
    # Generation restart: lease 2 is never released.
    clock.now += 100
    evictor.run_pass()
    assert evictor.leases.stats["expired"] == 1 and not evictor.index.units[b[7]].clean
    # Unclean ends are the next victims.
    assert evictor.index.next_victim().uid in (a[7], b[7])


def test_landing_with_failed_blocks_and_a_drop_mark_the_end():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    b = ctx.prefill(prompt(100, 8), lease_id=2)
    sweep(evictor)
    sweep(evictor)
    release(evictor, 1, 8)
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.landed_frames(1, [[3, 4]], 0))
    assert not evictor.index.units[a[7]].clean and evictor.leases.stats["landed_failed_blocks"] == 1
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.drop_frames(2, 0))
    assert not evictor.index.units[b[7]].clean and evictor.leases.stats["dropped"] == 1
    assert 2 not in evictor.leases.live


def test_ctx_hit_during_a_lease_shares_the_blocks_and_the_relay_still_restores_what_went():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a_tokens = prompt(0, 8)
    a = ctx.prefill(a_tokens, lease_id=1)
    sweep(evictor)
    assert fa_key(a[5]) not in store.data
    # Another session reads A's prefix while A decodes: the lookup misses at block 2, it recomputes and writes back.
    b = ctx.prefill(a_tokens[:6 * TPB] + prompt(700, 3), lease_id=None)
    assert fa_key(a[5]) in store.data
    lease = evictor.leases.live[1]
    # Blocks [0, 6) are now held by another session: nothing more of them may go under A's lease.
    assert evictor.leases.removable(lease) == []
    header, hashes = release(evictor, 1, 8)
    # What went is still named (the generation rank puts it; a key already there counts as landed).
    assert header["ranges"] == [[2, 8]]


def test_a_leased_end_retired_by_a_later_turn_still_gets_its_blocks_back():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a_tokens = prompt(0, 8)
    a = ctx.prefill(a_tokens, lease_id=1)
    sweep(evictor)
    # The same conversation's next turn (overlapping the decode) resumed at A's end; the endpoint GC retires A.
    hashes = chain(a_tokens + prompt(900, 2))
    frames = eviction.endpoint_message(
        end_block=10, resume_block=8, hashes=hashes, unit_blocks={WIN: [9]}, commit={WIN: 9}, namespaces=NS,
        bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB, clean=True,
        gc_end=8, rank=0)
    evictor.receive(json.loads(frames[1]), frames[2])
    assert a[7] not in evictor.index.units
    header, blob = release(evictor, 1, 8)
    # Still named: the later turn's end holds those blocks now and needs them back.
    assert header["status"] == "relay" and header["ranges"] == [[2, 8]] and blob == b"".join(a[2:8])
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.landed_frames(1, [], 0))
    assert evictor.leases.stats["landed_ok_blocks"] == 6


class LeasingStore(FakeStore):
    """Mooncake's read lease, as the master implements it (functional job 1982223): an existence probe, a read and a
    put lease the object for --default_kv_lease_ttl; removing a leased object answers OBJECT_HAS_LEASE and removes
    nothing."""

    def __init__(self, clock, ttl_s=10.0):
        super().__init__()
        self.clock, self.ttl_s = clock, ttl_s
        self.until = {}

    def _lease(self, key):
        self.until[key] = self.clock() + self.ttl_s

    def put_bytes(self, key, value):
        super().put_bytes(key, value)
        self._lease(key)

    def batch_is_exist(self, keys):
        out = super().batch_is_exist(keys)
        for key, status in zip(keys, out):
            if status == 1:
                self._lease(key)
        return out

    def batch_remove(self, keys, force=False):
        out = []
        with self.lock:
            for key in keys:
                if key not in self.data:
                    out.append(eviction.OBJECT_NOT_FOUND)
                elif self.until.get(key, 0.0) > self.clock():
                    out.append(eviction.OBJECT_HAS_LEASE)
                else:
                    del self.data[key]
                    out.append(0)
        return out


def leasing_pool(min_age_s, ttl_s=10.0, lease_ttl_s=1800.0):
    clock = Clock()
    store = LeasingStore(clock, ttl_s)
    state = {"fill": 950}
    evictor = eviction.PoolEvictor(lambda keys: store.batch_remove(keys, False), lambda: (state["fill"], 1000),
                                   high=0.9, low=0.8, clock=clock, lease_min_age_s=min_age_s, lease_ttl_s=lease_ttl_s,
                                   relay_liveness_s=0.0)
    lock = threading.RLock()
    return store, evictor, Ctx(store, evictor, lock), lock, clock, state


def test_probing_a_leased_prompt_keeps_its_blocks_under_the_master_read_lease():
    """Job 1982223, failure 1: the harness probed the leased blocks (batch_is_exist) every ~0.5 s while it applied
    pressure; each probe renewed the master's read lease, so every sweep was refused (refused 33280, 0 removed) and
    the evictor fell back to LRU. Real PoolEvictor, store with Mooncake's lease semantics."""
    store, evictor, ctx, lock, clock, state = leasing_pool(min_age_s=0.0)
    older = [ctx.prefill(prompt(5000 + 100 * i, 8)) for i in range(6)]  # older, unleased conversations
    clock.now += 1
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    for step in range(40):  # 20 s of probing every 0.5 s, an eviction pass every 4 s
        clock.now += 0.5
        store.batch_is_exist([fa_key(h) for h in a[2:]])
        if step % 8 == 7:
            evictor.run_pass()
    lease = evictor.leases.live[1]
    assert lease.removed == [] and evictor.leases.stats["refused_keys"] > 0
    assert all(fa_key(h) in store.data for h in a[2:])
    # The pressure went to the LRU order instead (the oldest unleased conversations).
    assert fa_key(older[0][-1]) not in store.data and fa_key(older[-1][-1]) in store.data
    # Probing stops: once the read lease lapsed (and the refusal backoff ran out), the next sweep removes the
    # leasable blocks, never the floor.
    clock.now = max(clock.now + 10.5, lease.retry_at + 0.01)
    sweep(evictor)
    assert lease.removed == [[2, 8]]
    assert all(fa_key(h) in store.data for h in a[:2])


def test_a_lease_is_not_swept_before_the_master_read_lease_of_its_own_save_lapsed():
    """The fix on the evictor side: the context rank's own save and lookup lease the request's blocks for the master's
    TTL; a lease is first swept --lease-min-age-s after its grant, so no removal RPC is wasted on refusals."""
    store, evictor, ctx, lock, clock, state = leasing_pool(min_age_s=10.0)
    a = ctx.prefill(prompt(0, 8), lease_id=1)  # the puts lease every page for 10 s
    removes = []
    real = evictor._remove

    def counted(keys):
        removes.extend(keys)
        return real(keys)

    evictor._remove = counted
    clock.now += 5.0
    evictor.run_pass()
    assert not [k for k in removes if k.startswith(NS[FA])] and evictor.leases.stats["refused_keys"] == 0
    assert evictor.leases.stats["too_young"] >= 1
    clock.now += 5.5
    sweep(evictor)
    assert evictor.leases.live[1].removed == [[2, 8]] and evictor.leases.stats["refused_keys"] == 0


def test_a_release_after_the_lease_expired_is_answered_expired_and_nothing_is_relayed():
    """Job 1982223, failure 2: the leases (--lease-ttl-s 120) expired during the 600-s pressure phase, before the
    generation rank finished the requests: every release answered "unknown" (now "expired") and nothing was
    relayed. Real PoolEvictor and a real GenRelay talking to it."""
    store, evictor, ctx, lock, clock, state = leasing_pool(min_age_s=0.0, ttl_s=0.0, lease_ttl_s=120.0)
    gen = Gen(store, evictor, lock)
    try:
        tokens = prompt(0, 12)
        hashes = ctx.prefill(tokens, lease_id=41)
        sweep(evictor)
        assert evictor.leases.live[41].removed == [[2, 12]]
        clock.now += 121
        state["fill"] = 100
        evictor.run_pass()  # expiry: the end has holes nothing will fill
        assert 41 not in evictor.leases.live and evictor.leases.stats["expired"] == 1
        assert not evictor.index.units[hashes[11]].clean
        store.puts.clear()
        taken, _ = gen.finish(gen.admit(41, tokens))
        assert taken and store.puts == []
        assert gen.relay._stats.counts.get("release_expired") == 1
        assert evictor.leases.stats["release_expired"] == 1
        # The harness now checks the lease is still live before it finishes the requests (describe).
        reply = eviction.handle_relay_frames(
            evictor, [b"h", b"", eviction.RELAY_MAGIC, json.dumps({"op": "describe", "ids": [41, 99]}).encode()])
        described = json.loads(reply[3])
        assert described["leases"] == {"41": {"state": "expired"}, "99": {"state": "unknown"}}
    finally:
        assert gen.relay.close(timeout_s=5.0)


def test_the_lru_order_never_evicts_an_end_whose_lease_is_live_or_relaying():
    """Job 1982223: with its leases refused and expired, the LRU order evicted the leased ends whole (their floor
    blocks and window went: "below the floor 0/512 kept"). A conversation in flight on a generation rank is the
    newest there is; its end is skipped while its lease is live or relaying, and evictable again after."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)  # the oldest end, leased
    clock.now += 1
    b = ctx.prefill(prompt(100, 8))
    sweep(evictor)  # the lease sweep covers the need
    assert evictor.leases.live[1].removed == [[2, 8]]
    evictor.run_pass()  # nothing leasable left: the LRU order skips A and takes B
    assert a[7] in evictor.index.units and b[7] not in evictor.index.units
    assert evictor.stats["skipped_leased"] >= 1 and all(fa_key(h) in store.data for h in a[:2])
    release(evictor, 1, 8)  # relaying: still skipped
    evictor.run_pass()
    assert a[7] in evictor.index.units
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.landed_frames(1, [[2, 8]], 0))  # landed, failed
    assert not evictor.leases.holds(a[7])
    evictor.run_pass()  # no lease holds it now (and it is unclean): it goes
    assert a[7] not in evictor.index.units


def test_no_lease_is_granted_without_a_live_relay():
    """Review: leases were granted (and swept first) even when no generation relay could ever release them (relay
    off, misconfigured, disabled, restarted): the newest conversations would lose their blocks. Grants now need a
    relay that said alive within --relay-liveness-s."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950, relay_liveness_s=30.0)

    def say(op, rank=0):
        eviction.handle_relay_frames(evictor, [b"gen", b"", eviction.RELAY_MAGIC,
                                               json.dumps({"op": op, "rank": rank}).encode()])

    a = ctx.prefill(prompt(0, 8), lease_id=1)
    assert 1 not in evictor.leases.live and evictor.leases.stats["no_relay"] == 1
    evictor.run_pass()  # an ordinary end: nothing leased goes first
    assert evictor.leases.stats["removed_keys"] == 0
    say("alive")
    ctx.prefill(prompt(100, 8), lease_id=2)
    assert 2 in evictor.leases.live
    clock.now += 31  # silent for longer than the window
    ctx.prefill(prompt(200, 8), lease_id=3)
    assert 3 not in evictor.leases.live
    say("alive", rank=5)
    say("bye", rank=5)  # a relay that disabled itself or shut down
    ctx.prefill(prompt(300, 8), lease_id=4)
    assert 4 not in evictor.leases.live and evictor.leases.stats["no_relay"] == 3


def test_a_gen_relay_says_alive_while_it_works_and_bye_when_it_stops():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950, relay_liveness_s=30.0)
    gen = Gen(store, evictor, lock)
    try:
        deadline = time.monotonic() + 2
        while not evictor.leases.relay_alive(clock.now) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert evictor.leases.relay_alive(clock.now) == 1
    finally:
        assert gen.relay.close(timeout_s=5.0)
    assert evictor.leases.relay_alive(clock.now) == 0


def test_a_later_turn_retiring_the_leased_end_carries_the_lease():
    """Review: when the next turn's endpoint GC retired a leased end, the lease pointed at nothing: the later end was
    neither protected from LRU nor marked when the relay failed. The lease is now rebound to the later end."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a_tokens = prompt(0, 8)
    a = ctx.prefill(a_tokens, lease_id=1)
    sweep(evictor)
    assert evictor.leases.live[1].removed == [[2, 8]]
    hashes = chain(a_tokens + prompt(900, 2))
    frames = eviction.endpoint_message(
        end_block=10, resume_block=8, hashes=hashes, unit_blocks={WIN: [9]}, commit={WIN: 9}, namespaces=NS,
        bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB, clean=True,
        gc_end=8, rank=0)
    evictor.receive(json.loads(frames[1]), frames[2])
    later = evictor.index.units[hashes[9]]
    assert a[7] not in evictor.index.units and evictor.leases.live[1].uid == later.uid
    assert evictor.leases.holds(later.uid) and evictor.leases.stats["rebound"] == 1
    # Still only its own blocks: [floor, 8), not the later turn's.
    assert evictor.leases.removable(evictor.leases.live[1]) == []
    evictor.run_pass()  # LRU skips the later end while the lease lives
    assert hashes[9] in evictor.index.units
    header, _ = release(evictor, 1, 8)
    assert header["status"] == "relay" and header["ranges"] == [[2, 8]] and header["floor"] == 2
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.landed_frames(1, [[2, 8]], 0))
    assert not later.clean  # the failure marks the end that holds the path now


def test_a_release_whose_path_no_end_holds_relays_nothing():
    """Review (orphaned re-puts): put back blocks that no retained end indexes would never be removed again."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    sweep(evictor)
    evictor.index._forget(evictor.index.units[a[7]])  # any way an end could leave the index under a lease
    header, _ = release(evictor, 1, 8)
    assert header["status"] == "none" and evictor.leases.stats["release_orphan"] == 1
    assert not evictor.leases.holds(a[7])


def test_a_fork_snapshot_on_the_path_protects_its_blocks():
    """Review: a fork snapshot is the branch point other sessions resume at, not this conversation's earlier turn."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    tokens = prompt(0, 6) + prompt(700, 4)
    hashes = chain(tokens)
    frames = eviction.endpoint_message(
        end_block=6, resume_block=0, hashes=hashes, unit_blocks={WIN: [5]}, commit={WIN: 5}, namespaces=NS,
        bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB, clean=True,
        gc_end=0, rank=0, fork=True)
    evictor.receive(json.loads(frames[1]), frames[2])
    ctx.prefill(tokens, lease_id=1)
    assert evictor.leases.removable(evictor.leases.live[1]) == [9, 8, 7, 6]


def test_a_failed_lease_marks_the_ancestor_ends_whose_blocks_went():
    """Review: blocks an earlier end of the same conversation relies on may go with the lease; when they do not come
    back, that end has holes too and goes first."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    earlier = ctx.prefill(prompt(0, 6))
    hashes = ctx.prefill(prompt(0, 6) + prompt(700, 4), lease_id=1)
    sweep(evictor)
    assert evictor.leases.live[1].removed == [[2, 10]]
    eviction.handle_relay_frames(evictor, [b"gen"] + gen_relay.drop_frames(1, 0))
    assert not evictor.index.units[hashes[9]].clean and not evictor.index.units[earlier[5]].clean


def test_refused_sweeps_back_off():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    a = ctx.prefill(prompt(0, 8), lease_id=1)
    evictor._remove = lambda keys: [eviction.OBJECT_HAS_LEASE] * len(keys)
    delays = []
    for _ in range(6):
        lease = evictor.leases.live[1]
        clock.now = max(clock.now, lease.retry_at) + 0.01
        evictor.leases.evict(1, clock.now, evictor._remove)
        delays.append(round(lease.retry_at - clock.now, 2))
    assert delays == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


def test_the_report_names_the_largest_end_lru_evicted():
    """Stress 1987532: LRU frees whole ends, so a pass can leave the fill up to one end below --low; the 30-s line names
    the largest end evicted (this period and in the run) so a fill dip can be told from a drift."""
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    ctx.prefill(prompt(0, 4))
    clock.now += 1
    ctx.prefill(prompt(1000, 12))
    assert "largest end evicted" not in evictor.report(950, 1000)  # nothing evicted yet
    evictor.run_pass()  # need 150 B: the older, smaller end goes
    small = evictor.stats["max_unit_bytes"]
    assert evictor.stats["units_evicted"] == 1 and small >= 4 * FA_BYTES
    assert evictor.period_max_unit_bytes == small
    assert "largest end evicted 0.00 GiB this period, 0.00 GiB in the run" in evictor.report(950, 1000)
    assert evictor.period_max_unit_bytes == 0  # the report starts a new period
    evictor.run_pass()  # the larger end goes next
    assert evictor.stats["units_evicted"] == 2 and evictor.stats["max_unit_bytes"] >= 12 * FA_BYTES > small
    assert evictor.period_max_unit_bytes == evictor.stats["max_unit_bytes"]


def test_describe_reports_live_leases_without_touching_them():
    store, evictor, ctx, lock, clock, state = leasing_pool(min_age_s=0.0, ttl_s=0.0)
    ctx.prefill(prompt(0, 8), lease_id=7)
    sweep(evictor)
    reply = eviction.handle_relay_frames(
        evictor, [b"h", b"", eviction.RELAY_MAGIC, json.dumps({"op": "describe", "ids": [7]}).encode()])
    lease = json.loads(reply[3])["leases"]["7"]
    assert lease["state"] == "live" and lease["removed"] == 6 and lease["leasable"] == 6 and lease["swept"]
    assert 7 in evictor.leases.live


# ---------------------------------------------------------------------------------------------------------------
# generation rank


class FakeAddressing:
    """Pages of the full-attention group in host memory: two 32-B regions per page (K then V), far apart."""

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        self.k = (ctypes.c_uint8 * (num_slots * 32))()
        self.v = (ctypes.c_uint8 * (num_slots * 32))()

    def bytes_per_page(self, group):
        assert group == FA
        return FA_BYTES

    def regions(self, group):
        assert group == FA
        return [(ctypes.addressof(self.k), 32, 32), (ctypes.addressof(self.v), 32, 32)]

    def write(self, page, value: bytes):
        ctypes.memmove(ctypes.addressof(self.k) + 32 * page, value[:32], 32)
        ctypes.memmove(ctypes.addressof(self.v) + 32 * page, value[32:64], 32)


class Done:
    def synchronize(self):
        pass


def host_copier(dsts, srcs, sizes):
    for dst, src, size in zip(dsts, srcs, sizes):
        ctypes.memmove(dst, src, size)
    return Done()


class InProcessLink:
    """The generation rank's DEALER socket, answered by the evictor in process (under the test's lock)."""

    def __init__(self, evictor, lock, answer=True):
        self.evictor, self.lock, self.answer = evictor, lock, answer
        self.sent = []
        self.seq = 0

    def next_seq(self):
        self.seq += 1
        return self.seq

    def request(self, frames, seq, timeout_s):
        self.sent.append(json.loads(frames[2]))
        if not self.answer:
            time.sleep(timeout_s)
            return None
        with self.lock:
            reply = eviction.handle_relay_frames(self.evictor, [b"gen"] + frames)
        return gen_relay.parse_reply(reply[1:])

    def send(self, frames):
        self.sent.append(json.loads(frames[2]))
        with self.lock:
            eviction.handle_relay_frames(self.evictor, [b"gen"] + frames)

    def close(self):
        pass


class FakeKVCache:
    """KVCM v2's `_KVCache`: `get_base_page_indices` is a zero-copy int32 numpy view in production."""

    def __init__(self, pages):
        self.pages = {g: np.asarray(p, dtype=np.int32) for g, p in pages.items()}

    def get_base_page_indices(self, group, beam_id=0):
        return self.pages[group]


def gen_request(request_id, tokens, **overrides):
    fields = dict(py_request_id=request_id, is_generation_only_request=True, py_prompt_len=len(tokens),
                  py_decoding_iter=3, py_kv_transfer_timed_out=False,
                  is_disagg_generation_transmission_in_progress=False, is_attention_dp_dummy=False,
                  is_dummy_request=False)
    fields.update(overrides)
    request = SimpleNamespace(**fields)
    request.get_tokens = lambda beam: list(tokens) + [999999] * 5  # prompt, then generated tokens
    return request


class Gen:
    """A generation rank holding requests' prompt KV, with a GenRelay on fakes."""

    def __init__(self, store, evictor, lock, *, ring_bytes=4096, answer=True, prefixes=None, hold_max_s=2.0,
                 ask_timeout_s=0.5, busy=None, sleep=time.sleep, **settings):
        self.addressing = FakeAddressing(256)
        self.kv = SimpleNamespace(kv_cache_map={})
        self.next_page = 0
        self.links = []

        def link_factory():
            link = InProcessLink(evictor, lock, answer)
            self.links.append(link)
            return link

        settings.setdefault("put_batch", 3)
        settings = gen_relay.RelaySettings(floor_tokens=FLOOR_TOKENS, ring_bytes=ring_bytes,
                                           ask_timeout_s=ask_timeout_s, hold_max_s=hold_max_s, put_threads=2,
                                           **settings)
        self.ring = HostSnapshotRing(capacity=ring_bytes, store=store, label="test gen relay")
        self.relay = gen_relay.GenRelay(
            addressing=self.addressing, fa_groups=[FA], prefixes=prefixes or {FA: NS[FA]}, store=store,
            ring=self.ring, link_factory=link_factory, copier=host_copier, scope_seed=lambda request: SEED,
            tokens_per_block=TPB, settings=settings, rank=0, busy=busy, sleep=sleep)

    def admit(self, request_id, tokens, *, content_tokens=None):
        """The request's prompt KV arrives (pages in reverse order, to catch an ordinal/slot mix-up)."""
        hashes = chain(content_tokens if content_tokens is not None else tokens)
        pages = list(range(self.next_page + len(hashes) - 1, self.next_page - 1, -1))
        self.next_page += len(hashes)
        for block, page in enumerate(pages):
            self.addressing.write(page, page_bytes(hashes[block]))
        self.kv.kv_cache_map[request_id] = FakeKVCache({FA: pages})
        return gen_request(request_id, tokens)

    def finish(self, request, timeout=5.0):
        """The executor's side: take, then poll release_ready until the request comes back."""
        taken = self.relay.take(request, self.kv)
        if not taken:
            return False, None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            released = self.relay.release_ready()
            if released:
                assert released == [request]
                # The executor terminates it next; the relay declines it then.
                assert self.relay.take(request, self.kv) is False
                return True, time.monotonic()
            time.sleep(0.001)
        raise AssertionError("the relay never released the request's pages")

    def wait_landed(self, evictor, lock, lease_id, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with lock:
                if lease_id not in evictor.leases.relaying:
                    return
            time.sleep(0.001)
        raise AssertionError(f"lease {lease_id} never landed")


@pytest.fixture
def pool():
    store, evictor, ctx, lock, clock, state = make_pool(fill_bytes=950)
    gens = []
    yield store, evictor, ctx, lock, clock, state, gens
    for gen in gens:  # a test that failed before its own close
        gen.relay.close(timeout_s=5.0)


def closes_relays(test):
    """Every relay a test starts is stopped and joined inside the test itself (the thread-leak check runs before
    fixture teardown), and must be: close() joins all of its threads."""

    @functools.wraps(test)
    def run(pool, *args, **kwargs):
        try:
            return test(pool, *args, **kwargs)
        finally:
            gens = pool[-1]
            closed = [gen.relay.close(timeout_s=5.0) for gen in gens]
            assert all(closed), "a relay thread outlived close()"
            assert not [t for t in threading.enumerate() if t.name.startswith("gen-relay")]

    return run


@closes_relays
def test_relay_puts_back_exactly_the_evicted_blocks_byte_for_byte(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=11)
    request = gen.admit(11, tokens)
    with lock:
        sweep(evictor)
    assert evictor.leases.live[11].removed == [[2, 12]]
    removed = list(range(2, 12))
    store.puts.clear()
    taken, _ = gen.finish(request)
    assert taken
    gen.wait_landed(evictor, lock, 11)
    # Exactly the removed blocks were put, and each holds the page the context rank stored, byte for byte.
    assert sorted(store.puts) == sorted(fa_key(hashes[b]) for b in removed)
    for block in range(12):
        assert store.data[fa_key(hashes[block])] == page_bytes(hashes[block])
    assert evictor.leases.stats["landed_ok_blocks"] == 10 and evictor.index.units[hashes[11]].clean


@closes_relays
def test_nothing_evicted_means_no_copy_and_an_immediate_release(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    state["fill"] = 100
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    tokens = prompt(0, 12)
    ctx.prefill(tokens, lease_id=12)
    store.puts.clear()
    taken, _ = gen.finish(gen.admit(12, tokens))
    assert taken and store.puts == []
    assert gen.relay._stats.counts.get("release_none") == 1


@closes_relays
def test_a_lease_naming_another_prompt_puts_nothing_and_marks_the_end(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    ctx_tokens = prompt(0, 12)
    hashes = ctx.prefill(ctx_tokens, lease_id=13)
    with lock:
        sweep(evictor)
    # The generation rank's request 13 is a different prompt (an id mix-up): its chain does not match.
    other = prompt(50000, 12)
    store.puts.clear()
    gen.finish(gen.admit(13, other))
    gen.wait_landed(evictor, lock, 13)
    assert store.puts == []
    assert not evictor.index.units[hashes[11]].clean
    assert gen.relay._stats.counts["hash_mismatch_blocks"] == 10


@closes_relays
def test_ask_timeout_lets_the_pages_go_and_drops_the_lease(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock, answer=False, ask_timeout_s=0.05)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=14)
    with lock:
        sweep(evictor)
    started = time.monotonic()
    taken, released_at = gen.finish(gen.admit(14, tokens))
    assert taken and released_at - started < 1.0
    deadline = time.monotonic() + 2
    while 14 in evictor.leases.live and time.monotonic() < deadline:
        time.sleep(0.005)
    # The drop reached the evictor: the end has holes and goes first.
    assert evictor.leases.stats["dropped"] == 1 and not evictor.index.units[hashes[11]].clean
    assert gen.relay._stats.counts["ask_timeout"] == 1


@closes_relays
def test_a_namespace_mismatch_disables_the_relay_without_a_put(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock, prefixes={FA: "other/model/lg1"})
    gens.append(gen)
    tokens = prompt(0, 12)
    ctx.prefill(tokens, lease_id=15)
    with lock:
        sweep(evictor)
    store.puts.clear()
    gen.finish(gen.admit(15, tokens))
    assert store.puts == [] and gen.relay._disabled
    # From then on, finished requests are freed at once and their leases dropped.
    tokens2 = prompt(100, 12)
    ctx.prefill(tokens2, lease_id=16)
    assert gen.relay.take(gen.admit(16, tokens2), gen.kv) is False


@closes_relays
def test_a_full_ring_past_the_hold_bound_drops_the_rest_and_frees_the_pages(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    # The ring fits 4 blocks per chunk (256 B / 64 B / 4 -> chunks of 1 block); someone holds all of it.
    gen = Gen(store, evictor, lock, ring_bytes=256, hold_max_s=0.1)
    gens.append(gen)
    blocker = gen.ring.take(256)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=17)
    with lock:
        sweep(evictor)
    started = time.monotonic()
    taken, released_at = gen.finish(gen.admit(17, tokens))
    assert taken and released_at - started < 1.0
    gen.wait_landed(evictor, lock, 17)
    assert gen.relay._stats.counts["ring_full_blocks"] == 10
    assert not evictor.index.units[hashes[11]].clean
    gen.ring.give_back(blocker)


@closes_relays
def test_put_failures_are_reported_and_existing_keys_count_as_landed(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=18)
    with lock:
        sweep(evictor)
    store.put_fail.add(fa_key(hashes[4]))
    store.put_bytes(fa_key(hashes[6]), page_bytes(hashes[6]))  # a context rank wrote it back meanwhile
    gen.finish(gen.admit(18, tokens))
    gen.wait_landed(evictor, lock, 18)
    assert evictor.leases.stats["landed_failed_blocks"] == 1
    assert not evictor.index.units[hashes[11]].clean
    assert fa_key(hashes[4]) not in store.data
    assert store.data[fa_key(hashes[6])] == page_bytes(hashes[6])


@closes_relays
def test_a_copy_error_midway_reports_the_uncopied_blocks_and_frees_the_pages(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    # 1024-B ring -> chunks of 4 blocks: 10 removed blocks = 3 chunks; the second copy fails.
    gen = Gen(store, evictor, lock, ring_bytes=1024)
    gens.append(gen)
    calls = []

    def flaky(dsts, srcs, sizes):
        calls.append(len(dsts))
        if len(calls) == 2:
            raise RuntimeError("copy engine fault")
        return host_copier(dsts, srcs, sizes)

    gen.relay._copier = flaky
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=21)
    with lock:
        sweep(evictor)
    taken, _ = gen.finish(gen.admit(21, tokens))
    assert taken
    gen.wait_landed(evictor, lock, 21)
    # The first chunk (blocks 2-5) landed; 6-11 did not, and the evictor knows (the end goes first).
    for block in range(2, 6):
        assert store.data[fa_key(hashes[block])] == page_bytes(hashes[block])
    assert all(fa_key(hashes[b]) not in store.data for b in range(6, 12))
    assert evictor.leases.stats["landed_failed_blocks"] == 6
    assert not evictor.index.units[hashes[11]].clean
    assert gen.ring._out == deque() or all(item[2] for item in gen.ring._out)


@closes_relays
def test_a_floor_lower_on_the_context_side_still_relays_every_named_block(pool):
    """Review: the two roles' floors are set independently; the generation rank now captures pages from block 0 and
    relays whatever the evictor names (and warns once about the mismatch)."""
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)  # floor 8 tokens = 2 blocks
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=51, floor=1)
    with lock:
        sweep(evictor)
    assert evictor.leases.live[51].removed == [[1, 12]]
    gen.finish(gen.admit(51, tokens))
    gen.wait_landed(evictor, lock, 51)
    assert all(store.data[fa_key(h)] == page_bytes(h) for h in hashes)
    assert evictor.leases.stats["landed_ok_blocks"] == 11 and gen.relay._floor_warned


@closes_relays
def test_a_dead_relay_thread_disables_the_relay(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    gen.relay._puts.put(None)  # one put thread exits as if it had died
    deadline = time.monotonic() + 3
    while gen.relay._disabled is None and time.monotonic() < deadline:
        gen.relay._threads_checked = -1e9
        gen.relay.release_ready()
        time.sleep(0.01)
    assert gen.relay._disabled and "died" in gen.relay._disabled
    tokens = prompt(0, 12)
    ctx.prefill(tokens, lease_id=52)
    assert gen.relay.take(gen.admit(52, tokens), gen.kv) is False


@closes_relays
def test_take_declines_what_it_must_not_relay(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    tokens = prompt(0, 12)
    request = gen.admit(19, tokens)
    for override in (dict(is_generation_only_request=False), dict(is_attention_dp_dummy=True),
                     dict(py_prompt_len=2 * TPB)):
        assert gen.relay.take(SimpleNamespace(**{**vars(request), **override}), gen.kv) is False
    # Prompt KV that may not have fully arrived: declined, and the evictor is told (drop).
    ctx.prefill(tokens, lease_id=19)
    not_received = SimpleNamespace(**{**vars(request), "py_decoding_iter": 0})
    assert gen.relay.take(not_received, gen.kv) is False
    deadline = time.monotonic() + 2
    while 19 in evictor.leases.live and time.monotonic() < deadline:
        time.sleep(0.005)
    assert 19 not in evictor.leases.live and evictor.leases.stats["dropped"] == 1
    # A page the cache cannot name: declined.
    gen.kv.kv_cache_map[19] = FakeKVCache({FA: [0, 1, -1]})
    assert gen.relay.take(request, gen.kv) is False
    # Executor host time is recorded per call.
    assert len(gen.relay._stats.take_us) == 5


@closes_relays
def test_abandoned_job_is_released_by_the_executor_watchdog(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock, hold_max_s=0.05, ask_timeout_s=0.05)
    gens.append(gen)
    gen.relay._jobs.put(gen_relay.RelayJob(0, None, 0, 0, {}, 0.0, 0.0, state="drop"))  # keep the thread busy-ish
    # Stop the relay thread from picking anything up: stall its queue behind a lock it cannot get.
    stall = threading.Event()
    real_relay = gen.relay._relay

    def stalled(job, link):
        stall.wait(2)
        return real_relay(job, link)

    gen.relay._relay = stalled
    tokens = prompt(0, 12)
    ctx.prefill(tokens, lease_id=20)
    request = gen.admit(20, tokens)
    assert gen.relay.take(request, gen.kv)
    deadline = time.monotonic() + 2
    released = []
    while not released and time.monotonic() < deadline:
        released = gen.relay.release_ready()
        time.sleep(0.01)
    try:
        assert released == [request] and gen.relay._stats.counts["abandoned"] == 1
    finally:
        stall.set()


def test_executor_hooks_hold_and_release(monkeypatch):
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    PyExecutor = py_executor.PyExecutor
    terminated = []
    held = []

    class Relay:
        def __init__(self):
            self.ready = []

        def take(self, request, kv_cache_manager):
            if request in held:
                held.remove(request)
                return False
            held.append(request)
            return True

        def release_ready(self):
            out, self.ready = self.ready, []
            return out

    relay = Relay()
    executor = SimpleNamespace(_gen_relay=relay, kv_cache_manager="kvm", kv_connector_manager=None,
                               _disagg_pp_termination_handler=None, _is_kv_manager_v2=True)
    executor._do_terminate_request = terminated.append
    executor._terminate_request = lambda request: PyExecutor._terminate_request(executor, request)
    request = SimpleNamespace(py_request_id=1, py_from_adp_pad_reserve=False, is_dummy_request=False)
    PyExecutor._terminate_request(executor, request)
    assert terminated == [] and held == [request]
    relay.ready = [request]
    PyExecutor._gen_relay_release(executor)
    assert terminated == [request]


# ---------------------------------------------------------------------------------------------------------------
# executor-thread cost (nothing per block on the executor thread)


@closes_relays
def test_take_and_poll_cost_do_not_grow_with_the_prompt(pool):
    """`take` of the largest prompt the trace has (29 GiB = ~29.7k blocks) and the per-iteration poll stay far below
    the decode-step budget (target < 1 ms mean, < 10 ms max per step): one numpy slice per group, no per-block loop."""
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    jobs = gen.relay._jobs
    gen.relay._jobs = SimpleNamespace(put=lambda job: None)  # measure the executor side alone
    timings = {}
    for blocks in (100, 4096, 29696):
        kv = SimpleNamespace(kv_cache_map={})
        best = float("inf")
        for trial in range(20):
            request_id = 100000 * blocks + trial
            kv.kv_cache_map[request_id] = FakeKVCache({FA: np.arange(blocks, dtype=np.int32)})
            request = SimpleNamespace(
                py_request_id=request_id, is_generation_only_request=True, py_prompt_len=blocks * TPB,
                py_decoding_iter=3, py_kv_transfer_timed_out=False, is_disagg_generation_transmission_in_progress=False,
                is_attention_dp_dummy=False, is_dummy_request=False)
            started = time.perf_counter()
            assert gen.relay.take(request, kv)
            best = min(best, time.perf_counter() - started)
        timings[blocks] = best * 1e6
    polls = []
    for _ in range(200):
        started = time.perf_counter()
        gen.relay.release_ready()
        polls.append((time.perf_counter() - started) * 1e6)
    gen.relay._jobs = jobs
    print(f"take us by prompt blocks {timings}; poll us p50 {sorted(polls)[100]:.1f} max {max(polls):.1f}")
    assert timings[29696] < 1000.0
    # Flat in the prompt length (a per-block loop would make the 29.7k-block take ~300x the 100-block one).
    assert timings[29696] < 20 * timings[100] + 200.0
    assert sorted(polls)[100] < 100.0


def test_context_lease_rule():
    scheduler_module = pytest.importorskip("tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler")
    Scheduler = getattr(scheduler_module, "MooncakeStoreConnectorScheduler", None)
    if Scheduler is None:
        pytest.skip("needs the full package")
    fake = SimpleNamespace(_gen_relay=True, _lease_floor=512, _lease_l1x_logged=False, _l1x=lambda: None)
    state = SimpleNamespace(request=SimpleNamespace(is_context_only_request=True, py_request_id=77), chain=None)
    assert Scheduler._lease_for(fake, state, 77, 600) == (77, 512)
    assert Scheduler._lease_for(fake, state, 77, 512) is None  # nothing above the floor
    state.request.is_context_only_request = False
    assert Scheduler._lease_for(fake, state, 77, 600) is None  # aggregated serving: no generation server holds it
    state.request.is_context_only_request = True
    covered = SimpleNamespace(covers=lambda chain: True)
    fake._l1x = lambda: covered
    assert Scheduler._lease_for(fake, state, 77, 600) is None  # L1-exclusive: its blocks are not in the pool
    fake._gen_relay = False
    fake._l1x = lambda: None
    started = time.perf_counter()
    for _ in range(1000):
        Scheduler._lease_for(fake, state, 77, 600)
    assert (time.perf_counter() - started) / 1000 < 50e-6  # per request finishing its prompt on the ctx executor


@closes_relays
def test_close_stops_and_joins_every_thread_and_releases_what_the_relay_owns(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    released = []
    gen = Gen(store, evictor, lock, answer=False, ask_timeout_s=0.3)
    gens.append(gen)
    gen.relay._on_close = lambda: released.append(True)
    assert len([t for t in threading.enumerate() if t.name.startswith("gen-relay")]) == 3
    # One job mid-ask (the evictor never answers), two queued behind it: close waits for the ask only.
    for lease_id in (31, 32, 33):
        tokens = prompt(100 * lease_id, 12)
        ctx.prefill(tokens, lease_id=lease_id)
        assert gen.relay.take(gen.admit(lease_id, tokens), gen.kv)
    time.sleep(0.05)
    started = time.monotonic()
    assert gen.relay.close(timeout_s=5.0)
    assert time.monotonic() - started < 2.0
    assert not [t for t in threading.enumerate() if t.name.startswith("gen-relay")]
    assert released == [True]
    # The queued requests were let go (their pages come back to the executor), their leases dropped.
    assert sorted(r.py_request_id for r in gen.relay.release_ready()) == [31, 32, 33]
    assert gen.relay._stats.counts.get("shutdown_dropped") == 2
    deadline = time.monotonic() + 2
    while evictor.leases.stats["dropped"] < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert evictor.leases.stats["dropped"] == 3
    # Idempotent.
    assert gen.relay.close() and released == [True]


@closes_relays
def test_a_held_request_gets_no_second_response_and_its_tokens_are_untouched(pool):
    """K4R c880 (job 1983969) aborted on 'StreamInput must be either an integer or a list of integers' at the gen's
    detokenizer. That error is raised for an int token id outside u32 (negative, or >= 2**32) -- not for numpy ints
    or lists. The relay creates no response and never writes a token: a finished request it holds left
    active_requests before take(), the release path only frees it, and get_tokens() is read. An OSL=1 warm-up
    request that finishes at its first gen step (decoding_iter 1) goes through the same path."""
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    PyExecutor = py_executor.PyExecutor
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock)
    gens.append(gen)
    tokens = prompt(0, 12)
    ctx.prefill(tokens, lease_id=61)
    request = gen.admit(61, tokens)
    request.py_decoding_iter = 1  # OSL=1: finished at its first gen step
    request.py_from_adp_pad_reserve = False
    before = list(request.get_tokens(0))
    responses, terminated = [], []
    executor = SimpleNamespace(_gen_relay=gen.relay, kv_cache_manager=gen.kv, kv_connector_manager=None,
                               _disagg_pp_termination_handler=None, _is_kv_manager_v2=True)
    executor._enqueue_responses = responses.append
    executor._do_terminate_request = terminated.append
    executor._terminate_request = lambda r: PyExecutor._terminate_request(executor, r)
    PyExecutor._terminate_request(executor, request)  # held
    assert terminated == [] and gen.relay.held() == 1
    deadline = time.monotonic() + 5
    while not terminated and time.monotonic() < deadline:
        PyExecutor._gen_relay_release(executor)
        time.sleep(0.005)
    assert terminated == [request] and responses == []
    PyExecutor._gen_relay_release(executor)
    assert terminated == [request]  # once
    assert list(request.get_tokens(0)) == before and all(type(t) is int for t in before)


# ---------------------------------------------------------------------------------------------------------------
# pacing, and yielding to the context -> generation KV transfers (K4R c920: an unpaced relay -- 1 GiB copies, 256-page
# puts at 35-45 GB/s per call -- went with transfer p99 of 10-150 s and 3.2 M refused receive grants)


def test_pacer_keeps_the_long_run_rate_after_one_burst():
    clock = Clock()
    pacer = gen_relay.Pacer(100.0, 200, clock=clock, sleep=lambda s: None)
    # An idle stage sends its burst at once (up to burst + one call ahead of the rate) ...
    assert [pacer.reserve(100, clock.now) for _ in range(3)] == [0.0, 0.0, 0.0]
    # ... then waits for the rate.
    assert pacer.reserve(100, clock.now) == pytest.approx(1.0)
    assert pacer.reserve(100, clock.now) == pytest.approx(2.0)
    # A deadline the wait would overrun refuses the bytes and reserves nothing.
    assert pacer.reserve(100, clock.now, deadline=clock.now + 2.5) is None
    assert pacer.reserve(100, clock.now, deadline=clock.now + 3.0) == pytest.approx(3.0)
    # Over any span, what went is at most burst + one call + rate * span.
    clock.now += 100.0
    start, t, sent = clock.now, clock.now, 0
    for _ in range(200):
        t += pacer.reserve(37, t)
        sent += 37
        assert sent <= 200 + 37 + 100.0 * (t - start) + 1e-6
    assert sent / (t - start) == pytest.approx(100.0, rel=0.1)
    # Rate 0 never waits; wait() sleeps what reserve() says.
    assert gen_relay.Pacer(0.0, 1).reserve(1 << 40, 0.0) == 0.0
    slept = []
    paced = gen_relay.Pacer(10.0, 10, clock=lambda: 0.0, sleep=slept.append)
    assert [paced.wait(10), paced.wait(10), paced.wait(10)] == [0.0, 0.0, pytest.approx(1.0)]
    assert slept == [pytest.approx(1.0)]


def test_receive_pressure_reads_the_bounce_grant_counters():
    clock = Clock()
    stats = {"grants": 3, "retries": 5, "inflight_bytes": 0}
    busy = gen_relay.ReceivePressure(stats, 1000, window_s=0.2, fill=0.5, clock=clock)
    assert not busy()  # refusals from before the probe existed do not count
    stats["retries"] += 1  # a grant refused: the receive region had no room
    assert busy()
    clock.now += 0.1
    assert busy()
    clock.now += 0.15
    assert not busy()
    stats["inflight_bytes"] = 500  # half the region granted and not yet scattered
    assert busy()
    stats["inflight_bytes"] = 499
    assert not busy()

    def executor(bounce):
        worker = SimpleNamespace(_bounce=bounce)
        return SimpleNamespace(kv_cache_transceiver=SimpleNamespace(_transfer_worker=worker))

    probe = gen_relay.ReceivePressure.of_executor(
        executor(SimpleNamespace(_jit_stats=stats, _recv_alloc=SimpleNamespace(capacity=1000))))
    assert probe is not None and probe._capacity == 1000 and probe() is False
    stats["inflight_bytes"] = 600
    assert probe() is False  # the default fill trigger is 3/4 of the region
    stats["inflight_bytes"] = 750
    assert probe() is True
    assert gen_relay.ReceivePressure.of_executor(executor(SimpleNamespace(_jit_stats=stats, _recv_alloc=None))) is None
    assert gen_relay.ReceivePressure.of_executor(executor(None)) is None
    assert gen_relay.ReceivePressure.of_executor(SimpleNamespace(kv_cache_transceiver=None)) is None


def test_relay_settings_read_the_pacing_knobs(monkeypatch):
    defaults = gen_relay.RelaySettings()
    assert defaults.put_batch == 64 and defaults.rate_bytes_per_s == 4 << 30
    assert defaults.copy_rate_bytes_per_s == 0 and defaults.copy_chunk_bytes == 256 << 20
    assert defaults.burst_bytes == 256 << 20 and defaults.yield_max_s == pytest.approx(0.05)
    monkeypatch.setenv(gen_relay.RATE_GIBPS_ENV, "2")
    monkeypatch.setenv(gen_relay.COPY_RATE_GIBPS_ENV, "8")
    monkeypatch.setenv(gen_relay.BURST_MIB_ENV, "64")
    monkeypatch.setenv(gen_relay.COPY_CHUNK_MIB_ENV, "128")
    monkeypatch.setenv(gen_relay.YIELD_MS_ENV, "20")
    settings = gen_relay.RelaySettings.from_env()
    assert settings.rate_bytes_per_s == 2 << 30 and settings.copy_rate_bytes_per_s == 8 << 30
    assert settings.burst_bytes == 64 << 20 and settings.copy_chunk_bytes == 128 << 20
    assert settings.yield_max_s == pytest.approx(0.02)
    monkeypatch.setenv(gen_relay.YIELD_MS_ENV, "0")
    assert gen_relay.RelaySettings.from_env().yield_max_s == 0  # 0 turns yielding off
    for env, bad in ((gen_relay.RATE_GIBPS_ENV, "-1"), (gen_relay.BURST_MIB_ENV, "0"),
                     (gen_relay.COPY_CHUNK_MIB_ENV, "0"), (gen_relay.YIELD_MS_ENV, "-5")):
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError):
            gen_relay.RelaySettings.from_env()
        monkeypatch.delenv(env)


def refuse(evictor, store, key):
    """The store refuses to remove `key` (a lookup reads it): the lease names two ranges around it."""

    def remove(keys):
        return [eviction.OBJECT_HAS_LEASE if k == key else store.batch_remove([k])[0] for k in keys]

    evictor._remove = remove


@closes_relays
def test_small_copy_chunks_and_put_batches_land_every_named_block_byte_for_byte(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock, copy_chunk_bytes=3 * FA_BYTES, put_batch=2)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=61)
    real = evictor._remove
    refuse(evictor, store, fa_key(hashes[6]))
    with lock:
        sweep(evictor)
    evictor._remove = real
    assert evictor.leases.live[61].removed == [[2, 6], [7, 12]]
    store.puts.clear()
    gen.finish(gen.admit(61, tokens))
    gen.wait_landed(evictor, lock, 61)
    # Chunks of 3 blocks straddle the two named ranges; every block lands under its own hash.
    assert sorted(store.puts) == sorted(fa_key(hashes[b]) for b in range(2, 12) if b != 6)
    assert all(store.data[fa_key(h)] == page_bytes(h) for h in hashes)
    stats = gen.relay._stats
    assert stats.copy_calls == 3 and stats.put_calls == 6  # 9 blocks: 3 chunks of 3, each put as 2 + 1
    assert evictor.leases.stats["landed_ok_blocks"] == 9


@closes_relays
def test_puts_follow_the_rate(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    slept = []
    # 256 B/s, burst 64 B; 10 pages of 64 B put in batches of 3, 3, 3, 1.
    gen = Gen(store, evictor, lock, sleep=slept.append, rate_bytes_per_s=256.0, burst_bytes=64)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=63)
    with lock:
        sweep(evictor)
    gen.finish(gen.admit(63, tokens))
    gen.wait_landed(evictor, lock, 63)
    assert all(store.data[fa_key(h)] == page_bytes(h) for h in hashes)
    # The fake sleep does not sleep: the waits add up to what the rate asks (0 + 0.5 + 1.25 + 2.0 s, the clock
    # moving a little between batches).
    assert len(slept) == 3 and sum(slept) == pytest.approx(3.75, abs=0.05)
    assert gen.relay._stats.pace_s == pytest.approx(sum(slept))
    gen.relay._report(time.monotonic())  # the 30-s line formats the new fields


@closes_relays
def test_the_relay_waits_while_the_kv_receive_path_is_busy(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    probe = {"busy": True, "polls": 0}

    def busy():
        probe["polls"] += 1
        return probe["busy"]

    gen = Gen(store, evictor, lock, busy=busy, yield_max_s=5.0)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=64)
    with lock:
        sweep(evictor)
    store.puts.clear()
    request = gen.admit(64, tokens)
    assert gen.relay.take(request, gen.kv)
    time.sleep(0.2)
    # KV transfers are arriving: the relay copies and puts nothing meanwhile.
    assert store.puts == [] and gen.relay._stats.copy_bytes == 0 and probe["polls"] > 10
    probe["busy"] = False
    deadline = time.monotonic() + 5
    while not gen.relay.release_ready():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    gen.wait_landed(evictor, lock, 64)
    assert sorted(store.puts) == sorted(fa_key(hashes[b]) for b in range(2, 12))
    assert gen.relay._stats.yields >= 1 and gen.relay._stats.yield_s >= 0.15


@closes_relays
def test_a_busy_receive_path_delays_each_step_at_most_the_bound(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock, busy=lambda: True, yield_max_s=0.02)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=65)
    with lock:
        sweep(evictor)
    started = time.monotonic()
    taken, released_at = gen.finish(gen.admit(65, tokens))
    gen.wait_landed(evictor, lock, 65)
    # One copy chunk and four put batches, each after one bounded wait: everything lands, well within the hold.
    assert taken and released_at - started < 1.0
    assert all(store.data[fa_key(h)] == page_bytes(h) for h in hashes)
    assert gen.relay._stats.yields == 5 and evictor.leases.stats["landed_ok_blocks"] == 10


@closes_relays
def test_a_copy_never_waits_past_the_hold_bound(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    gen = Gen(store, evictor, lock, busy=lambda: True, yield_max_s=5.0, hold_max_s=0.1)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=66)
    with lock:
        sweep(evictor)
    store.puts.clear()
    started = time.monotonic()
    taken, released_at = gen.finish(gen.admit(66, tokens))
    gen.wait_landed(evictor, lock, 66)
    # The receive path stayed busy through the hold bound: the pages went back on time, nothing was relayed, and the
    # evictor learned the end has holes.
    assert taken and released_at - started < 1.0
    assert store.puts == [] and gen.relay._stats.counts["paced_out_blocks"] == 10
    assert evictor.leases.stats["landed_failed_blocks"] == 10 and not evictor.index.units[hashes[11]].clean


@closes_relays
def test_a_copy_rate_that_cannot_fit_the_hold_bound_relays_what_fits(pool):
    store, evictor, ctx, lock, clock, state, gens = pool
    # Chunks of 2 blocks (128 B) at 640 B/s with a 1-byte burst: a chunk every 0.2 s; the hold bound is 0.5 s.
    gen = Gen(store, evictor, lock, copy_chunk_bytes=2 * FA_BYTES, copy_rate_bytes_per_s=640.0, burst_bytes=1,
              hold_max_s=0.5)
    gens.append(gen)
    tokens = prompt(0, 12)
    hashes = ctx.prefill(tokens, lease_id=67)
    with lock:
        sweep(evictor)
    store.puts.clear()
    started = time.monotonic()
    taken, released_at = gen.finish(gen.admit(67, tokens))
    gen.wait_landed(evictor, lock, 67)
    assert taken and released_at - started < 1.5
    out = gen.relay._stats.counts["paced_out_blocks"]
    assert 0 < out < 10 and len(store.puts) == 10 - out
    assert evictor.leases.stats["landed_failed_blocks"] == out and not evictor.index.units[hashes[11]].clean


def test_a_failing_probe_turns_yielding_off(pool):
    store, evictor, ctx, lock, clock, state, gens = pool

    def broken():
        raise RuntimeError("no bounce stats")

    gen = Gen(store, evictor, lock, busy=broken)
    try:
        assert gen.relay._make_way(gen.relay._put_pacer, 64) is True
        assert gen.relay._busy is None
    finally:
        assert gen.relay.close(timeout_s=5.0)

