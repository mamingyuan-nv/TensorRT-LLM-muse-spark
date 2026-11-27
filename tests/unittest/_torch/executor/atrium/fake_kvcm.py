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
"""A fake KV cache manager and data plane for atrium's rank logic: no GPU, every byte checkable.

What it models of KVCM v2 (only what ``AtriumRank`` and the engine hooks rely on):
- per layer group a slot space handed out in descending order; a reuse tree from block key (token prefix, group) to
  page; pages with holders (caches) are held, committed pages without holders are droppable (LRU-evicted when the
  free list runs dry);
- a request cache: FA pages for every block, window pages only for the live window at its history; a commit inserts
  full blocks into the tree and unlocks window pages that went stale (they stay in the tree, droppable);
- receive caches (local match, fresh slots, publish rebasing onto pages the tree already has), lent external pages,
  holds of a finished cache.
Memory: every pool slot of every store is a small uint64 vector; the "model" writes a pattern that is a function of
the token prefix, the layer group and the pool, so any misplaced, stale or shifted page is caught.
"""

import collections
import hashlib
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

TPB = 4
WINDOW = 8  # tokens
FA, WIN = 1, 0
WORDS = 2
POOLS = {WIN: 2, FA: 1}
PAGE_BYTES = {WIN: 3 * 16, FA: 16}


def pattern(tokens: np.ndarray, block: int, lg: int, pool: int) -> np.ndarray:
    h = hashlib.blake2b(np.asarray(tokens[: (block + 1) * TPB], np.int64).tobytes() + bytes([lg, pool]),
                        digest_size=8 * WORDS).digest()
    return np.frombuffer(h, np.uint64).copy()


class World:
    """All memory of a deployment: GPU pools per rank, host arenas per rank."""

    def __init__(self):
        self.mem: Dict[tuple, Dict[int, List[np.ndarray]]] = {}
        self.copies = 0
        self.bytes = 0
        self.nic_bytes = collections.Counter()  # "read" / "write" bytes over the (fake) NIC
        self.fabric_gen_host = 0  # copy-engine copies touching another node's generation host

    def add(self, key, num_slots: Dict[int, int]):
        self.mem[key] = {lg: [np.zeros((n, WORDS), np.uint64) for _ in range(POOLS[lg])] for lg, n in num_slots.items()}

    def page(self, key, lg, slot) -> list:
        return [p[slot].copy() for p in self.mem[key][lg]]


@dataclass
class Page:
    lg: int
    slot: int
    holders: int = 0
    key: Optional[bytes] = None  # in the tree when set
    tick: int = 0


@dataclass
class Cache:
    cid: int
    tokens: np.ndarray
    fa: List[int]  # slot per block (-1: none)
    win: List[int]
    history: int = 0
    committed: int = 0  # blocks
    closed: bool = False


class FakeKvcm:
    def __init__(self, world: World, name: str, num_slots: Dict[int, int]):
        self.world = world
        self.name = name
        self.num_slots = dict(num_slots)
        world.add(("gpu", name), num_slots)
        self.free = {lg: list(range(n)) for lg, n in num_slots.items()}  # pop() -> descending order
        self.pages: Dict[tuple, Page] = {}
        self.tree: Dict[tuple, int] = {}  # (lg, key) -> slot
        self.clock = itertools.count(1)
        self.cids = itertools.count(1)
        self.external: Dict[int, tuple] = {}
        self.tags = itertools.count(1 << 40)

    # -------------------------------------------------------------------- pages
    def _alloc(self, lg) -> int:
        if not self.free[lg]:
            victims = [p for (g, s), p in self.pages.items() if g == lg and p.holders == 0 and p.key is not None]
            if not victims:
                raise MemoryError(f"{self.name}: no page in group {lg}")
            v = min(victims, key=lambda p: p.tick)
            del self.tree[(lg, v.key)]
            del self.pages[(lg, v.slot)]
            self.free[lg].append(v.slot)
        s = self.free[lg].pop()
        self.pages[(lg, s)] = Page(lg, s, holders=1, tick=next(self.clock))
        return s

    def _hold(self, lg, s):
        p = self.pages[(lg, s)]
        p.holders += 1
        p.tick = next(self.clock)

    def _unhold(self, lg, s):
        p = self.pages[(lg, s)]
        p.holders -= 1
        assert p.holders >= 0
        if p.holders == 0 and p.key is None:
            del self.pages[(lg, s)]
            self.free[lg].append(s)

    @staticmethod
    def bkey(tokens, block) -> bytes:
        return hashlib.blake2b(np.asarray(tokens[: (block + 1) * TPB], np.int64).tobytes(), digest_size=16).digest()

    def live_first(self, history: int) -> int:
        return max(0, (history + 1 - WINDOW) // TPB)

    # -------------------------------------------------------------------- matching
    def match(self, tokens, n_tokens: int) -> int:
        """Deepest block m with FA [0, m) and the window at m in the tree."""
        nb = n_tokens // TPB
        m = 0
        while m < nb and (FA, self.bkey(tokens, m)) in self.tree:
            m += 1
        while m > 0:
            lo = max(0, m - -(-(WINDOW - 1) // TPB))
            if all((WIN, self.bkey(tokens, j)) in self.tree for j in range(lo, m)):
                break
            m -= 1
        return m

    def new_cache(self, tokens, match_tokens: Optional[int]) -> Cache:
        c = Cache(next(self.cids), np.asarray(tokens), [], [])
        m = self.match(tokens, match_tokens) if match_tokens else 0
        for j in range(m):
            s = self.tree[(FA, self.bkey(tokens, j))]
            self._hold(FA, s)
            c.fa.append(s)
        c.history = m * TPB
        lo = self.live_first(c.history)
        for j in range(m):
            if j >= lo:
                s = self.tree[(WIN, self.bkey(tokens, j))]
                self._hold(WIN, s)
                c.win.append(s)
            else:
                c.win.append(-1)
        c.committed = m
        return c

    def grow(self, c: Cache, n_blocks: int, history: Optional[int] = None):
        if history is not None:
            c.history = max(c.history, history)
        lo = self.live_first(c.history)
        while len(c.fa) < n_blocks:
            j = len(c.fa)
            c.fa.append(self._alloc(FA))
            c.win.append(self._alloc(WIN) if j >= lo else -1)

    def commit(self, c: Cache, upto_tokens: int, history_to: Optional[int] = None):
        """Commit full blocks up to `upto_tokens`; history advances; stale window pages are unlocked."""
        nb = upto_tokens // TPB
        for j in range(c.committed, nb):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                k = self.bkey(c.tokens, j)
                if (lg, k) in self.tree and self.tree[(lg, k)] != s:
                    # rebase onto the tree's page
                    t = self.tree[(lg, k)]
                    self._hold(lg, t)
                    self._unhold(lg, s)
                    lst[j] = t
                else:
                    self.tree[(lg, k)] = s
                    self.pages[(lg, s)].key = k
        c.committed = max(c.committed, nb)
        c.history = max(c.history, upto_tokens if history_to is None else history_to)
        self._unlock_stale(c)

    def _unlock_stale(self, c: Cache):
        lo = self.live_first(c.history)
        for j in range(min(lo, len(c.win))):
            if c.win[j] >= 0 and j < c.committed:
                self._unhold(WIN, c.win[j])
                c.win[j] = -1

    def close(self, c: Cache):
        if c.closed:
            return
        for lg, lst in ((FA, c.fa), (WIN, c.win)):
            for s in lst:
                if s >= 0:
                    self._unhold(lg, s)
        c.closed = True

    def free_bytes(self) -> Dict[int, int]:
        out = {}
        for lg, n in self.num_slots.items():
            evictable = sum(1 for (g, _), p in self.pages.items() if g == lg and p.holders == 0)
            out[lg] = (len(self.free[lg]) + evictable) * PAGE_BYTES[lg]
        return out

    def write_pattern(self, c: Cache, b0: int, b1: int):
        mem = self.world.mem[("gpu", self.name)]
        for j in range(b0, b1):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                for p in range(POOLS[lg]):
                    mem[lg][p][s] = pattern(c.tokens, j, lg, p)


class _Rs:
    def __init__(self):
        self.cache = None
        self.local = 0
        self.slots = {}
        self.first_block = {}


class _HoldH:
    def __init__(self, cache, fa_slots):
        self.cache = cache
        self.fa_slots = fa_slots


class FakeBackend:
    """``AtriumRank``'s backend over ``FakeKvcm`` (events complete when polled ``delay`` times)."""

    tokens_per_block = TPB
    fa_lg = FA
    win_lg = WIN
    window = WINDOW

    def __init__(self, kvcm: FakeKvcm, rewind: int, arena_slots: Dict[int, int], delay: int = 1, nic: bool = True):
        self.k = kvcm
        self.world = kvcm.world
        self.nic = "fake-nic" if nic else None
        self.node = kvcm.name.split("-")[1]
        self.window_blocks = -(-(WINDOW - 1 + rewind) // TPB)
        self.arena_slots = dict(arena_slots)
        self.world.add(("host", kvcm.name), arena_slots)
        self.delay = delay
        self.events = {}
        self.evid = itertools.count(1)
        self.exec_copies = 0

    # layout / registration
    def bind_thread(self):
        pass

    def fingerprint(self):
        return "fake-v1"

    def groups_desc(self):
        return [{"lg": WIN, "window": WINDOW, "page_bytes": PAGE_BYTES[WIN], "num_slots": self.k.num_slots[WIN],
                 "tpb": TPB},
                {"lg": FA, "window": None, "page_bytes": PAGE_BYTES[FA], "num_slots": self.k.num_slots[FA],
                 "tpb": TPB}]

    def capacity_bytes(self):
        return {lg: n * PAGE_BYTES[lg] for lg, n in self.k.num_slots.items()}

    def export_pools(self):
        return {"gpu": self.k.name}

    def arena_desc(self):
        return {"size": 1, "blob": self.k.name.encode(), "base": 0,
                "num_slots": {str(k): v for k, v in self.arena_slots.items()}}

    # NIC: one-sided transfers between this rank's memory and a peer's arena, complete after `delay` polls
    def nic_desc(self):
        return {"meta": self.k.name.encode(), "devices": "fake"} if self.nic else None

    def nic_transfer(self, op, local_store, local_slots, arena, remote_slots):
        assert self.nic, "NIC transfer without a NIC agent"
        assert arena.get("nic"), "NIC transfer to an arena without a NIC registration"
        remote = ("host", arena["blob"].decode() if isinstance(arena["blob"], bytes) else arena["blob"])
        for lg, ls in local_slots.items():
            ls, rs = np.asarray(ls), np.asarray(remote_slots[lg])
            assert ls.size == rs.size
            for p in range(POOLS[lg]):
                if op == "read":
                    self.world.mem[local_store][lg][p][ls] = self.world.mem[remote][lg][p][rs]
                else:
                    self.world.mem[remote][lg][p][rs] = self.world.mem[local_store][lg][p][ls]
            self.world.nic_bytes[op] += int(ls.size) * PAGE_BYTES[lg]
        return self.record()

    def nic_state(self, h):
        return "DONE" if self.done(h) else "PROC"

    def forget_arena(self, idx):
        pass

    def page_bytes(self, lg):
        return PAGE_BYTES[lg]

    # stores
    def gpu_store(self):
        return ("gpu", self.k.name)

    def peer_store(self, export, name):
        return ("gpu", export["gpu"])

    def arena_store(self, arena, own):
        return ("host", arena["blob"].decode() if isinstance(arena["blob"], bytes) else arena["blob"])

    def free_bytes(self):
        return self.k.free_bytes()

    # copies and events
    def copy(self, dst_store, dst, src_store, src):
        for store in (dst_store, src_store):
            # copy engines touching another node's host of a generation node (fabric through its GPUs)
            if store[0] == "host" and store[1].startswith("gen-") and store[1].split("-")[1] != self.node:
                self.world.fabric_gen_host += 1
        for lg in dst:
            d, s = np.asarray(dst[lg]), np.asarray(src[lg])
            assert d.size == s.size
            for p in range(POOLS[lg]):
                self.world.mem[dst_store][lg][p][d] = self.world.mem[src_store][lg][p][s]
            self.world.copies += 1

    def exec_copy(self, dst_store, dst, src_store, src):
        self.exec_copies += 1
        self.copy(dst_store, dst, src_store, src)

    def record(self):
        e = next(self.evid)
        self.events[e] = self.delay
        return e

    def exec_event(self):
        return self.record()

    def done(self, e):
        if e is None:
            return True
        left = self.events.get(e, 0)
        if left <= 0:
            return True
        self.events[e] = left - 1
        return False

    def sync(self, e):
        self.events[e] = 0

    def wait_event(self, e):
        pass

    def destroy(self, e):
        self.events.pop(e, None)

    # caches
    def cache_slots(self, cache, lg, n):
        lst = cache.fa if lg == FA else cache.win
        out = np.full(n, -1, np.int64)
        m = min(n, len(lst))
        out[:m] = lst[:m]
        return out

    def receive_alloc(self, scope, tokens, end, rewind, match_end=None):
        k = self.k
        rs = _Rs()
        c = k.new_cache(tokens, end if match_end is None else match_end)
        rs.cache = c
        rs.local = len(c.fa) * TPB
        q = end // TPB
        hist = max(rs.local, end - rewind)
        c.history = hist
        first_w = max(len(c.fa), k.live_first(hist))
        lb = len(c.fa)
        while len(c.fa) < q:
            j = len(c.fa)
            c.fa.append(k._alloc(FA))
            c.win.append(k._alloc(WIN) if j >= first_w else -1)
        rs.slots = {FA: np.asarray(c.fa[lb:q], np.int64), WIN: np.asarray(c.win[first_w:q], np.int64)}
        rs.first_block = {FA: lb, WIN: first_w}
        return rs

    def receive_wait_ready(self, rs):
        pass

    def receive_publish(self, rs, ev, slice_blocks):
        c = rs.cache
        q = len(c.fa)
        # stale window pages stay held by the receive cache (committed before history passes them)
        for j in range(c.committed, q):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                key = self.k.bkey(c.tokens, j)
                if (lg, key) in self.k.tree and self.k.tree[(lg, key)] != s:
                    t = self.k.tree[(lg, key)]
                    self.k._hold(lg, t)
                    self.k._unhold(lg, s)
                    lst[j] = t
                else:
                    self.k.tree[(lg, key)] = s
                    self.k.pages[(lg, s)].key = key
        c.committed = q
        # worst case of KVCM v2: the commit advances the history and unlocks the window pages before the live window
        # (they stay in the tree, droppable): the receive cache no longer holds the rewind tail
        c.history = max(c.history, q * TPB)
        self.k._unlock_stale(c)

    def receive_slots(self, rs, lg, n):
        return self.cache_slots(rs.cache, lg, n)

    def receive_close(self, rs):
        self.k.close(rs.cache)

    def borrow_window(self, n):
        slots = []
        for _ in range(n):
            slots.append(self.k._alloc(WIN))
        tags = [next(self.k.tags) for _ in slots]
        for t, s in zip(tags, slots):
            self.k.external[t] = (WIN, s)
        return tags, np.asarray(slots, np.int64)

    def release_window(self, tags):
        for t in tags:
            lg, s = self.k.external.pop(t)
            self.k._unhold(lg, s)

    def hold(self, cache, k):
        kv = self.k
        for j, s in enumerate(cache.win):
            if s >= 0:
                kv._unhold(WIN, s)
                cache.win[j] = -1
        for j in range(k, len(cache.fa)):
            if cache.fa[j] >= 0:
                kv._unhold(FA, cache.fa[j])
                cache.fa[j] = -1
        return _HoldH(cache, np.asarray(cache.fa[:k], np.int64))

    def hold_release(self, h, a, b):
        for j in range(a, b):
            s = h.cache.fa[j]
            assert s >= 0, f"double release of ordinal {j}"
            self.k._unhold(FA, s)
            h.cache.fa[j] = -1

    def hold_close(self, h):
        self.k.close(h.cache)

    # checksums
    def checksum(self, store, lg, slots):
        mem = self.world.mem[store][lg]
        out = []
        for s in np.asarray(slots).tolist():
            h = hashlib.blake2b(b"".join(p[s].tobytes() for p in mem), digest_size=8).digest()
            out.append(int.from_bytes(h, "little"))
        return np.asarray(out, np.uint64)

    def checksum_all(self, store, lg, slots):
        return self.checksum(store, lg, slots)
