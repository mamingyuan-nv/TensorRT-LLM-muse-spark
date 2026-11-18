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
"""L1/L2 exclusivity for full-attention KV on context ranks, Python only (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=1).

With write-through, every full-attention (FA) block a prefill computes is put to the Mooncake store (L2) at once, and
the store keeps it longer than the rank's KV cache (L1) does, so L1 holds a subset of L2 and adds no unique capacity.
Here an eligible request's FA blocks stay in L1 only; each executor iteration, before anything allocates pages, the
pre-saver copies the coldest FA blocks of L1 that L2 does not hold into the copy-on-save ring, and the save threads
put them like any other save (same keys, ledger, DIGEST2). L1 and L2 then hold mostly different blocks: the overlap is
the cold window plus blocks promoted back from L2.

Pieces:
* Write-through off: the scheduler leaves an eligible request's FA pages out of its saves (default reuse scope: no
  cache salt, LoRA or multimodal digests); sliding-window prompt-end window saves are unchanged.
* `l1_mirror.L1Mirror`: KVCM's FA eviction order, from a private native event sink (kv_cache_manager_v2.py attaches
  one when this is on and no KV cache events are configured) and the scheduler's holds and releases.
* Resolution from the page table: the scheduler's hold carries the request's page per block (`hold(..., pages=)`), so
  a block is resolved when its stored event is taken in, with no lookup; what no hold gave a page (or two holds gave two
  pages) is resolved as below.
* Resolution, at store time: each iteration, the blocks stored since the last one get their pages from a match on the
  path to the end of their run (a prefill chunk: one match per chunk resolves all of it), while the request that
  committed them still holds them (the match is pruned to the last sliding-window endpoint whose window is on the
  device; the running request's window always is, the window of a chain that went cold often is not). Run ends its
  request already released go first, then the held ones; the per-iteration budget (matches and host time) grows while
  run ends wait. The match is a transient suspended KV cache on the path, created and closed at once under the KV
  cache manager's API lock (KvCacheMatcher; TRTLLM_MOONCAKE_STORE_L1_RESOLVE=introspection uses the unlocked
  `_introspection.reuse_match_pages` instead), only for blocks a request holds or released at most RELEASE_GRACE_S
  ago: holding a page nobody holds would re-push it at the most-recent end on release (page.cpp). A small byte
  *reference* of each resolved page (a few 32-byte samples per region) is copied to pinned host memory then, ordered
  after the commit's producing writes.
* Pre-save, each iteration: the coldest resolved blocks of the cold window are copied from their recorded pages, no
  match needed. The window follows the measured eviction rate: it holds the next TRTLLM_MOONCAKE_STORE_L1_PRESAVE_LEAD_S
  seconds of evictions, between _PRESAVE_GIB and _PRESAVE_MAX_GIB; an iteration copies at most _MIB_PER_ITER and
  leaves _RING_RESERVE of the copy-on-save ring free.
* Safety of the unheld read: a committed full page never changes and never moves while its block is in the tree (GPU
  is the only tier while a connector is attached, and pool rebalancing is off), and its removal is reported by the
  sink synchronously, before its slot can be reused; the drain happens at the top of the iteration, before anything
  allocates, and the copy is enqueued right after it. The copy is ordered after the block's producing writes (an event
  recorded at the start of the iteration that saw it stored) and both executor streams (the current stream, the
  execution stream) wait for it, so every later writer of the slot -- the forward and allocation-side copies on the
  execution stream, synchronous loads on the current stream, asynchronous and peer loads behind an event recorded on
  the current stream later -- comes after it.
* Byte guard: with every copied page the same samples are copied twice more, from the ring (what is put) and from the
  device after the copy (still the block's page then); a save thread compares both with the reference before the put
  and drops every page of a block that differs (counted, logged), so a stale mapping or an unordered writer can cost a
  cache entry but never publish another block's bytes.
* L2 dedup: after an asynchronous load lands every FA block of a stored prompt end in this rank's L1, the evictor is
  told to remove that end's FA blocks no other retained end shares first when the pool needs room (never window pages;
  eviction.py demotion).
* Rescue at eviction (TRTLLM_MOONCAKE_STORE_L1_RESCUE, default on): the pre-save works ahead of the evictions it
  predicts, but KVCM evicts what it evicts -- a 28 GiB prefix load evicts 28 GiB in one allocation, and holds the
  mirror never sees (a donor's pin, a transient cache) reorder its LRU. So the sink is also drained right after the
  iteration's allocations, before anything can write the pages they took (the worker's `start_load_kv`: before the
  loads it starts, the forward and anything else on either executor stream), and every block that just left, is
  resolved and the store does not hold is copied into the ring then, both streams fenced on the copy, with the same
  byte guard. If the ring is short the executor thread waits for the save threads to free it, at most
  TRTLLM_MOONCAKE_STORE_L1_RESCUE_WAIT_MS per iteration (the GPU is still on the previous forward under the overlap
  scheduler); what does not fit is lost ("rescue short"). Blocks a load promoted from the store go last.
* Bounded apply without a stall: stored runs are taken in within APPLY_BLOCKS per drain point, but removals of known
  blocks are applied at once (they are cheap and say which pages are about to be reused), so the pre-save and the
  rescue go on while a burst of stored events waits.
* Store copies: blocks the request's lookup found in the store count as in it (never pre-saved, not lost); blocks an
  asynchronous load promoted are not pre-saved and are rescued last (l1_mirror.py).
* Loss f: FA blocks that leave L1 without a copy are recomputed if asked for again; one INFO line per 30 s counts them
  by reason with the eviction rate, the pre-save and rescue volume, the mirror and the per-iteration cost by phase.
  f counts blocks only this rank held: lost / (lost + pre-saved + rescued).

Needs copy-on-save (TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE=1) and attention DP (or one rank).
"""

import ctypes
import dataclasses
import math
import os
import threading
import time
import traceback
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass
from itertools import islice
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm.logger import logger

from .l1_mirror import DEFAULT_SEED, IN_STORE, PROMOTED, L1Mirror, MirrorNode, wire_hash
from .metadata import PageTransfer, RequestTransfers
from .staging import _DEVICE_TO_HOST, _memcpy_async, _memcpy_batch
from .worker import COPY_ON_SAVE_ENV, LOAD_STATS_INTERVAL, _Snapshot

__all__ = [
    "L1_EXCLUSIVE_ENV",
    "L1Presaver",
    "L1Settings",
    "l1_exclusive_enabled",
]

#: Set to 1 for L1/L2 exclusivity of full-attention KV on context ranks (default off: write-through as before).
#: kv_cache_manager_v2.py reads the same name to attach the private event sink.
L1_EXCLUSIVE_ENV = "TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE"
#: Seconds of evictions, at the measured rate, the pre-save window holds (the coldest blocks, copied to the store).
PRESAVE_LEAD_S_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_LEAD_S"
DEFAULT_PRESAVE_LEAD_S = 4.0
#: The window's floor and ceiling, GiB per rank (the ceiling bounds what L1 and L2 both hold).
PRESAVE_GIB_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_GIB"
DEFAULT_PRESAVE_GIB = 4.0
PRESAVE_MAX_GIB_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MAX_GIB"
DEFAULT_PRESAVE_MAX_GIB = 16.0
#: MiB one iteration copies at most (1 GiB copies in ~7 ms at the ~150 GB/s measured, overlapping the previous forward).
PRESAVE_MIB_PER_ITER_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MIB_PER_ITER"
DEFAULT_PRESAVE_MIB_PER_ITER = 2048.0
#: Slot lookups (one per full-attention group and resolved path: a whole chunk each) per iteration at most, and the
#: host milliseconds they may take; both scale up to RESOLVE_RAMP times while run ends wait from one iteration to the
#: next (at least one lookup per iteration).
PRESAVE_MATCHES_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MATCHES_PER_ITER"
DEFAULT_PRESAVE_MATCHES = 32
RESOLVE_MS_ENV = "TRTLLM_MOONCAKE_STORE_L1_RESOLVE_MS"
DEFAULT_RESOLVE_MS = 8.0
RESOLVE_RAMP = 2
#: Share of the copy-on-save ring the pre-save leaves free for the passes' own (window) saves.
RING_RESERVE_ENV = "TRTLLM_MOONCAKE_STORE_L1_RING_RESERVE"
DEFAULT_RING_RESERVE = 0.25
#: Seconds a pre-saved block counts as held by the store; one reused after that is saved again when it is cold again
#: (the pool ages copies out: L2 lifetime was 246-275 s on the E11 replays).
TRUST_S_ENV = "TRTLLM_MOONCAKE_STORE_L1_TRUST_S"
DEFAULT_TRUST_S = 240.0
#: 0 turns off the evictor demotion of promoted ends (default on with L1-exclusive and the pool evictor).
DEMOTE_ENV = "TRTLLM_MOONCAKE_STORE_L1_DEMOTE"
#: Blocks of KV events (stored or removed) the mirror takes in per iteration at most (0: no limit). A long prefix loaded
#: or evicted at once puts tens of thousands of blocks in one drain (one iteration of job 1971869 spent ~0.5 s of
#: executor time on one); the rest waits for the next iterations, and nothing is pre-saved until the mirror caught up.
#: A block costs ~2-5 us of host time to take in, so 4096 keep this phase within ~20 ms (a context rank's iteration
#: stores ~512 blocks per 16k tokens, plus what loads and evictions add).
APPLY_BLOCKS_ENV = "TRTLLM_MOONCAKE_STORE_L1_APPLY_BLOCKS_PER_ITER"
DEFAULT_APPLY_BLOCKS = 4096
#: Host milliseconds the stored runs taken in at the top of an iteration may take (at least one part each time: the
#: rest waits, removals of known blocks go ahead regardless), and the part size the time is checked between.
APPLY_MS_ENV = "TRTLLM_MOONCAKE_STORE_L1_APPLY_MS"
DEFAULT_APPLY_MS = 15.0
APPLY_PART = 512
#: Iterations a backlog is worked off in (when nothing more arrives): while one lasts, the per-iteration bound is at
#: least its largest size / this, so a sustained stream of more blocks than the bound neither starves the pre-save
#: for long nor ends in one huge apply.
CATCH_UP_ITERS = 8
#: 0 turns off the rescue at eviction (default on): blocks that just left the cache, are resolved and the store does not
#: hold are copied right after the iteration's allocations, before anything reuses their pages.
RESCUE_ENV = "TRTLLM_MOONCAKE_STORE_L1_RESCUE"
#: Milliseconds per iteration the executor thread may wait for ring space for a rescue (the save threads free it as
#: their puts land; ~20 GiB/s per thread was measured). 0: copy what fits, never wait.
RESCUE_WAIT_MS_ENV = "TRTLLM_MOONCAKE_STORE_L1_RESCUE_WAIT_MS"
DEFAULT_RESCUE_WAIT_MS = 200.0
#: Largest share of the ring one rescue batch takes (the save threads drain one batch while the next is copied).
RESCUE_BATCH_SHARE = 0.5
#: Host seconds between looks at the ring while a rescue waits for room.
RESCUE_POLL_S = 0.0005
#: How blocks' pages are found at store time: "cache" a transient suspended KV cache created on the blocks' path and
#: closed right away, under the KV cache manager's API lock (safe beside the cross-worker pin thread of
#: TRTLLM_KV_L1_GLOBAL, which creates and closes caches off the executor thread; three calls that drop the GIL and
#: take the lock, and only for blocks a request holds or just released); "introspection" the unlocked
#: `_introspection.reuse_match_pages` (one call per group, any block; only where the executor thread is the KV cache
#: manager's only caller, as without TRTLLM_KV_L1_GLOBAL: the intra-worker L1's pins are made and closed on it).
#: Unset: "cache" with TRTLLM_KV_L1_GLOBAL on, "introspection" otherwise.
RESOLVE_ENV = "TRTLLM_MOONCAKE_STORE_L1_RESOLVE"

#: Eviction-rate estimators (seconds): the window follows the larger, so it grows within a second of a burst and
#: shrinks over tens of seconds.
RATE_FAST_TAU_S = 1.0
RATE_SLOW_TAU_S = 10.0
#: Byte guard: samples per page region (start, middle, end), each this long.
SAMPLE_BYTES = 32
#: Pinned host bytes for the references being captured (a few iterations' worth; ~180k pages at 96 B).
SAMPLE_BUFFER_BYTES = 16 << 20
#: References captured per iteration at most (a load resolved from its page table brings tens of thousands of blocks at
#: once; ~2-3 us of host time each): blocks only this rank holds first, then promoted ones, then store copies; the rest
#: wait for the next iterations with their pages.
CAPTURES_PER_ITER = 8192
#: Pending blocks no run end covers looked at per iteration, once every run end had its turn (retries, chains whose
#: end left the cache).
RESOLVE_CANDIDATES = 64
#: Seconds after its request released a block during which the locked resolver still matches its path: the request's
#: KV cache most likely still holds the pages (the transfer to the generation server), and where it does not, the
#: transient cache's close puts them back where the release put them, give or take what was released since.
RELEASE_GRACE_S = 2.0
#: Matched paths whose tokens are kept for the next chunk of the same prompt (at most ~0.5 MiB each at 135k tokens).
PATH_CACHE = 32
#: Iteration-start events kept for ordering a copy after a block's producing writes (older blocks use the oldest).
READY_EVENTS = 16
#: The request id pre-save queue items carry (no request waits on them).
PRESAVE_REQUEST_ID = -1
#: Consecutive pre-save failures after which it turns itself off (write-through stays off for requests already
#: listed; new ones are written through again).
MAX_ERRORS = 8
#: Seconds after which a hold the scheduler never released is dropped (leak guard).
HOLD_TTL_S = 3600.0
#: Promotions noted at once, at most (a load that never lands is never popped).
PROMOTIONS_CAP = 4096
#: A life cycle id no layout has: the sink publishes nothing new once the pre-saver turned itself off.
NO_LIFE_CYCLE = 1 << 30
#: Guard mismatches logged with their details (then one line per 1000).
GUARD_LOG_FIRST = 20


def l1_exclusive_enabled() -> bool:
    return os.environ.get(L1_EXCLUSIVE_ENV, "0") == "1"


@dataclass(frozen=True)
class L1Settings:
    lead_s: float
    window_min_bytes: int
    window_max_bytes: int
    iter_bytes: int
    max_matches: int
    ring_reserve: float
    trust_s: float
    demote: bool
    apply_blocks: int = DEFAULT_APPLY_BLOCKS
    resolver: str = "cache"
    resolve_ms: float = DEFAULT_RESOLVE_MS
    rescue: bool = True
    rescue_wait_ms: float = DEFAULT_RESCUE_WAIT_MS
    apply_ms: float = DEFAULT_APPLY_MS

    @staticmethod
    def from_env() -> "L1Settings":
        gib, mib = float(1 << 30), float(1 << 20)
        floor = int(float(os.environ.get(PRESAVE_GIB_ENV, DEFAULT_PRESAVE_GIB)) * gib)
        return L1Settings(
            lead_s=max(0.0, float(os.environ.get(PRESAVE_LEAD_S_ENV, DEFAULT_PRESAVE_LEAD_S))),
            window_min_bytes=floor,
            window_max_bytes=max(
                floor,
                int(float(os.environ.get(PRESAVE_MAX_GIB_ENV, DEFAULT_PRESAVE_MAX_GIB)) * gib),
            ),
            iter_bytes=int(
                float(os.environ.get(PRESAVE_MIB_PER_ITER_ENV, DEFAULT_PRESAVE_MIB_PER_ITER)) * mib
            ),
            max_matches=max(1, int(os.environ.get(PRESAVE_MATCHES_ENV, DEFAULT_PRESAVE_MATCHES))),
            ring_reserve=min(
                0.9, max(0.0, float(os.environ.get(RING_RESERVE_ENV, DEFAULT_RING_RESERVE)))
            ),
            trust_s=float(os.environ.get(TRUST_S_ENV, DEFAULT_TRUST_S)),
            demote=os.environ.get(DEMOTE_ENV, "1") != "0",
            apply_blocks=max(0, int(os.environ.get(APPLY_BLOCKS_ENV, DEFAULT_APPLY_BLOCKS))),
            resolver={"introspection": "introspection", "cache": "cache"}.get(
                os.environ.get(RESOLVE_ENV, "").strip().lower(), "auto"
            ),
            resolve_ms=max(0.0, float(os.environ.get(RESOLVE_MS_ENV, DEFAULT_RESOLVE_MS))),
            rescue=os.environ.get(RESCUE_ENV, "1") != "0",
            rescue_wait_ms=max(
                0.0, float(os.environ.get(RESCUE_WAIT_MS_ENV, DEFAULT_RESCUE_WAIT_MS))
            ),
            apply_ms=max(0.0, float(os.environ.get(APPLY_MS_ENV, DEFAULT_APPLY_MS))),
        )


class _Run:
    """A drained KV event, read once. The native event (nanobind `def_ro` of a std::vector) builds a new Python list
    at every attribute access -- 640k ints for the tokens of a 20k-block load -- so it is read exactly once, here,
    and the backlog hands the mirror parts of it (`take`) without copying what is left.

    A removed run splits anywhere (the mirror applies its blocks one by one). A stored run splits at a block boundary
    when its tokens are whole blocks: the rest names the last block taken as its parent, exactly what the mirror links
    an unsplit run's next block to. A stored run with a partial block (which the mirror does not track) is not split.
    """

    __slots__ = ("block_hashes", "token_ids", "parent_block_hash", "lora_id", "start")

    def __init__(self, block_hashes, token_ids=None, parent_block_hash=None, lora_id=None):
        self.block_hashes = block_hashes
        self.token_ids = token_ids
        self.parent_block_hash = parent_block_hash
        self.lora_id = lora_id
        #: Blocks of this run the mirror has taken already.
        self.start = 0

    @classmethod
    def read(cls, event) -> "_Run":
        tokens = getattr(event, "token_ids", None)
        if tokens is None:
            return cls([int(h) for h in event.block_hashes])
        return cls(
            [int(h) for h in event.block_hashes],
            list(tokens),
            getattr(event, "parent_block_hash", None),
            getattr(event, "lora_id", None),
        )

    @property
    def stored(self) -> bool:
        return self.token_ids is not None

    def left(self) -> int:
        return len(self.block_hashes) - self.start

    def waiting_wires(self):
        return islice(self.block_hashes, self.start, None)

    def splittable(self, tokens_per_block: int) -> bool:
        return (
            self.token_ids is None
            or len(self.token_ids) == len(self.block_hashes) * tokens_per_block
        )

    def take(self, blocks: int, tokens_per_block: int) -> "_Run":
        """The next `blocks` blocks (all that is left if fewer, or if the run cannot be split), as a run of their
        own; this run keeps the rest."""
        begin = self.start
        if blocks >= self.left() or not self.splittable(tokens_per_block):
            end = len(self.block_hashes)
        else:
            end = begin + blocks
        if begin == 0 and end == len(self.block_hashes):
            head = _Run(self.block_hashes, self.token_ids, self.parent_block_hash, self.lora_id)
        else:
            head = _Run(
                self.block_hashes[begin:end],
                None
                if self.token_ids is None
                else self.token_ids[begin * tokens_per_block : end * tokens_per_block],
                self.parent_block_hash
                if begin == 0 or self.token_ids is None
                else self.block_hashes[begin - 1],
                self.lora_id,
            )
        self.start = end
        return head

    def keep_only(self, wires: List[int]) -> None:
        """A removed run's waiting blocks become `wires` (the others were applied ahead)."""
        self.block_hashes = wires
        self.start = 0


# ---- native pieces (stood in for by fakes in unit tests) ----


class CudaOps:
    """The pre-saver's CUDA work: an ordering marker per iteration, the reference samples and the pre-save copy."""

    def __init__(self):
        self._marker = torch.cuda.Stream()
        self._copy = torch.cuda.Stream()
        self._sample = torch.cuda.Stream()
        self._timings: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def mark(self, streams: Sequence[torch.cuda.Stream]) -> torch.cuda.Event:
        """An event after everything queued so far on `streams` (recorded on a stream of our own: no new edges)."""
        for stream in streams:
            self._marker.wait_stream(stream)
        event = torch.cuda.Event()
        event.record(self._marker)
        return event

    def host_buffer(self, nbytes: int) -> Tuple[int, object]:
        """Pinned host memory: (address, the object keeping it alive)."""
        buffer = torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=True)
        return int(buffer.data_ptr()), buffer

    @staticmethod
    def _issue(dsts, srcs, lens, handle: int) -> None:
        if not _memcpy_batch(dsts, srcs, lens, handle):
            for dst, src, size in zip(dsts, srcs, lens):
                _memcpy_async(dst, src, size, _DEVICE_TO_HOST, handle)

    def sample(self, dsts, srcs, lens, *, after, fence) -> torch.cuda.Event:
        """Small device-to-host copies after `after`, on a stream of their own; `fence` waits for them."""
        stream = self._sample
        if after is not None:
            stream.wait_event(after)
        with torch.cuda.stream(stream):
            self._issue(dsts, srcs, lens, int(stream.cuda_stream))
        done = torch.cuda.Event()
        done.record(stream)
        for other in fence:
            other.wait_event(done)
        return done

    def copy(
        self,
        dsts: Sequence[int],
        srcs: Sequence[int],
        lens: Sequence[int],
        *,
        after,
        fence: Sequence[torch.cuda.Stream],
        before_fn: Optional[Callable[[], None]] = None,
        after_fn: Optional[Callable[[], None]] = None,
    ) -> torch.cuda.Event:
        """Copy device ranges to host after `after`; every stream in `fence` waits for the copy."""
        stream = self._copy
        if after is not None:
            stream.wait_event(after)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            if before_fn is not None:
                before_fn()
            started.record(stream)
            self._issue(dsts, srcs, lens, int(stream.cuda_stream))
            finished.record(stream)
            if after_fn is not None:
                after_fn()
        done = torch.cuda.Event()
        done.record(stream)
        for other in fence:
            other.wait_event(done)
        self._timings.append((started, finished))
        return done

    def drain(self) -> None:
        """Wait for every copy issued so far (a failed pre-save gives its ring range back only after them)."""
        self._copy.synchronize()

    def take_copy_ms(self) -> Tuple[float, int]:
        """GPU milliseconds of the copies that have completed since the last call, and how many."""
        total, count, pending = 0.0, 0, []
        for started, finished in self._timings:
            if finished.query():
                total += started.elapsed_time(finished)
                count += 1
            else:
                pending.append((started, finished))
        self._timings = pending
        return total, count


class KvCacheMatcher:
    """The pages of a path from a transient suspended KV cache: created on the path's tokens (it matches the radix
    tree and holds the matched pages, allocating nothing), read, and closed at once -- every call under the KV cache
    manager's API lock. The holds share the holder of a page someone already holds (`Page::hold`, page.cpp), so for
    blocks their committing request still holds the close changes no eviction order; the pre-saver resolves only
    such blocks with it (`requires_hold`)."""

    requires_hold = True

    def __init__(self, impl, tokens_per_block: int, backoff: int = 0):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

        self._impl = impl
        self._scope = ReuseScope(lora_id=None, salt=None)
        self._tokens_per_block = int(tokens_per_block)
        #: The manager's reuse match backoff (tokens a match leaves for the drafter, `reuse_match_backoff`).
        self.backoff = int(backoff)

    def match_groups(self, tokens: bytes, groups: Sequence[int]):
        """Per group, (tokens of the whole blocks matched, [(page, tokens_per_block) or None per block])."""
        view = np.frombuffer(tokens, dtype="<i4")
        cache = self._impl.create_kv_cache(self._scope, view)
        try:
            matched = int(cache.num_committed_tokens)
            blocks = matched // self._tokens_per_block
            if (
                self.backoff > 0
                and matched % self._tokens_per_block
                and len(view) - matched <= self.backoff
            ):
                # The match backoff cut the path's last block short; the cache holds that block's page all the
                # same (the tree's committed page, held as is: the copy a partial reuse makes waits for resume).
                blocks += 1
            out = []
            for group in groups:
                indices = list(cache.get_aggregated_page_indices(int(group), valid_only=False))[
                    :blocks
                ]
                out.append(
                    (
                        len(indices) * self._tokens_per_block,
                        [None if p < 0 else (int(p), self._tokens_per_block) for p in indices],
                    )
                )
            return out
        finally:
            cache.close()


class NativeMatcher:
    """`_introspection.reuse_match_pages` in the default reuse scope, zero-copy where the bindings allow it. Takes no
    lock: only where the executor thread is the KV cache manager's only caller (TRTLLM_MOONCAKE_STORE_L1_RESOLVE)."""

    requires_hold = False

    def __init__(self, impl):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope, _introspection

        self._impl = impl
        self._scope = ReuseScope(lora_id=None, salt=None)
        self._introspection = _introspection
        try:
            # The wrapper copies the tokens into a list; the native call also takes an int32 array as is.
            self._native = _introspection._cpp().reuse_match_pages
        except Exception:  # noqa: BLE001 - fall back to the wrapper
            self._native = None

    def __call__(
        self, tokens: bytes, life_cycle_id: int
    ) -> Tuple[int, List[Optional[Tuple[int, Optional[int]]]]]:
        if self._native is not None:
            view = np.frombuffer(tokens, dtype="<i4")
            num_tokens, raw = self._native(self._impl, self._scope, view, int(life_cycle_id), False)
            return int(num_tokens), [
                None if entry is None else (int(entry[0]), None if entry[1] < 0 else int(entry[1]))
                for entry in raw
            ]
        values = array("i")
        values.frombytes(tokens)
        return self._introspection.reuse_match_pages(
            self._impl, self._scope, values.tolist(), int(life_cycle_id)
        )


def native_root_wire(tokens_per_block: int) -> Callable[[Sequence[int]], Optional[int]]:
    """KVCM's wire hash of a first block with these tokens in the default reuse scope (root-level check)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope, sequence_to_blockchain_keys

    scope = ReuseScope(lora_id=None, salt=None)

    def root_wire(tokens: Sequence[int]) -> Optional[int]:
        keys = sequence_to_blockchain_keys(tokens_per_block, scope, [int(t) for t in tokens])
        next(keys, None)  # the root key labels no block
        step = next(keys, None)
        return None if step is None else wire_hash(step[1])

    return root_wire


def sample_plan(sizes: Sequence[int]) -> List[Tuple[int, int, int]]:
    """(region, offset, length) of the byte guard's samples of one page: start, middle and end of each region."""
    plan = []
    for region, size in enumerate(sizes):
        size = int(size)
        if size <= SAMPLE_BYTES:
            plan.append((region, 0, size))
            continue
        offsets = sorted({0, (size // 2) // SAMPLE_BYTES * SAMPLE_BYTES, size - SAMPLE_BYTES})
        plan.extend((region, offset, SAMPLE_BYTES) for offset in offsets)
    return plan


class _SampleBuffer:
    """Pinned host memory handed out as contiguous ranges in FIFO order (references being captured)."""

    def __init__(self, base: int, capacity: int):
        self.base = base
        self.capacity = capacity
        self._head = 0
        self._out: Deque[Tuple[int, int]] = deque()

    def take(self, size: int) -> Optional[int]:
        if size <= 0 or size > self.capacity:
            return None
        tail = self._out[0][0] if self._out else None
        if tail is None:
            self._head = 0
            start = 0
        elif self._head > tail:
            start = (
                self._head if self._head + size <= self.capacity else (0 if size <= tail else None)
            )
        elif self._head < tail:
            start = self._head if self._head + size <= tail else None
        else:
            start = None
        if start is None:
            return None
        self._out.append((start, size))
        self._head = start + size
        return start

    def give_back_oldest(self) -> None:
        self._out.popleft()


# ---- stats ----


class _Stats:
    """Per-interval totals of the executor thread (the mirror keeps its own cumulative counts). `puts` and `guard`
    (cumulative) and the demote counts are written by save and loader threads under the pre-saver's lock."""

    PHASES = ("apply", "resolve", "select", "queue", "sched_drain", "sched_rescue")

    def __init__(self):
        self.reset(time.monotonic())
        self.puts = {"written": 0, "present": 0, "failed": 0, "items": 0}
        self.guard = {"checked": 0, "dropped": 0}
        self.demotes = 0
        self.demotes_partial = 0

    def reset(self, now: float) -> None:
        self.since = now
        self.iters = 0
        self.host_ms: List[float] = []
        self.phase_ms = {phase: [0.0, 0.0] for phase in self.PHASES}  # sum, max
        self.matches = 0
        self.queued_blocks = 0
        self.queued_bytes = 0
        self.ring_short = 0
        self.ring_full = 0
        self.refs_short = 0
        self.window_bytes_max = 0
        self.behind = 0
        self.behind_blocks = 0
        #: Run ends left for a later iteration (most at once), and iterations that left some.
        self.tips_left = 0
        self.tips_left_iters = 0
        #: The slowest slot lookup (host ms) and the longest path looked up (blocks).
        self.lookup_ms_max = 0.0
        self.lookup_blocks_max = 0
        #: Rescues: blocks copied at eviction (and bytes), blocks offered that did not fit, executor milliseconds spent
        #: waiting for ring room (total and most in one iteration), host milliseconds of the after-schedule drains.
        self.rescued_blocks = 0
        self.rescued_bytes = 0
        self.rescue_short = 0
        self.rescue_wait_ms = 0.0
        self.rescue_wait_ms_max = 0.0
        self.after_ms: List[float] = []
        #: Removals applied ahead of waiting stored events.
        self.removed_ahead = 0

    def phase(self, name: str, seconds: float) -> None:
        entry = self.phase_ms[name]
        ms = 1e3 * seconds
        entry[0] += ms
        entry[1] = max(entry[1], ms)


class _PresaveBatch:
    """One pre-save put: its blocks, and those the byte guard let through (all of them until it ran)."""

    __slots__ = ("kept",)

    def __init__(self, wires: List[int]):
        self.kept = wires


# ---- the pre-saver ----


class L1Presaver:
    """Owned by the worker; driven by the executor (`presave`), the scheduler (holds, releases, promotions), the save
    threads (byte guard, put results) and the loader threads (`on_load_landed`)."""

    def __init__(
        self,
        worker,
        settings: L1Settings,
        *,
        ops=None,
        matcher_factory: Optional[Callable] = None,
        root_wire: Optional[Callable[[Sequence[int]], Optional[int]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        addressing = worker._addressing
        self._worker = worker
        self._rank = worker._rank
        self._settings = settings
        self._clock = clock
        self.fa_groups: Tuple[int, ...] = tuple(
            g for g in addressing.layer_group_ids if g not in worker._life_cycles
        )
        if not self.fa_groups:
            raise ValueError("L1-exclusive needs a full-attention layer group")
        self._addressing = addressing
        self._num_slots = {g: addressing.num_slots(g) for g in self.fa_groups}
        self._page_bytes = {g: addressing.bytes_per_page(g) for g in self.fa_groups}
        self.block_bytes = sum(self._page_bytes.values())
        self.tokens_per_block = addressing.tokens_per_block
        # The byte guard's samples per page, and where they sit in a page as the ring holds it (regions concatenated).
        self._plans: Dict[int, List[Tuple[int, int, int]]] = {}
        self._ring_spans: Dict[int, List[Tuple[int, int]]] = {}
        #: Per group, (base, stride, size) of each region: a page's region r is at base + stride * slot.
        self._geometry: Dict[int, List[Tuple[int, int, int]]] = {}
        for group in self.fa_groups:
            first, sizes = addressing.buffers(group, 0)
            second = addressing.buffers(group, 1)[0] if addressing.num_slots(group) > 1 else first
            self._geometry[group] = [
                (int(a), int(b) - int(a), int(z)) for a, b, z in zip(first, second, sizes)
            ]
            plan = sample_plan(sizes)
            starts = [sum(sizes[:region]) for region in range(len(sizes))]
            self._plans[group] = plan
            self._ring_spans[group] = [
                (starts[region] + offset, length) for region, offset, length in plan
            ]
        self.ref_len = sum(length for g in self.fa_groups for _, _, length in self._plans[g])
        self.mirror = L1Mirror(
            self.tokens_per_block,
            self.block_bytes,
            root_wire=root_wire
            if root_wire is not None
            else native_root_wire(self.tokens_per_block),
            cap=2 * max(self._num_slots.values()),
            trust_s=settings.trust_s,
            clock=clock,
        )
        self._ops = ops
        if matcher_factory is None:
            tpb = self.tokens_per_block
            matcher_factory = (
                (lambda impl: KvCacheMatcher(impl, tpb))
                if settings.resolver == "cache"
                else NativeMatcher
            )
        self._matcher_factory = matcher_factory
        self._matcher = None
        #: What the mirror has not taken in yet (APPLY_BLOCKS_ENV), oldest first: ("event", event, blocks), ("end",
        #: None, 0) after each drain, ("call", (function, args), 0) for a hold or release that came while events waited.
        self._backlog: Deque[Tuple[str, object, int]] = deque()
        self._backlog_blocks = 0
        #: Blocks per iteration the current backlog is worked off at (0: no backlog); never lowered while it lasts.
        self._catch_up_rate = 0
        self._removed_seen = 0
        #: Consecutive iterations that left run ends unresolved (scales the resolution budget, RESOLVE_RAMP).
        self._resolve_carry = 0
        self._sink = None
        self._samples: Optional[_SampleBuffer] = None
        self._sample_keepalive = None
        #: References being captured, oldest first: (done event, buffer offset, nodes).
        self._sample_batches: Deque[Tuple[object, int, List[MirrorNode], List[int]]] = deque()
        #: Paths matched lately: leaf wire -> (leaf, tokens root..leaf), most recent last.
        self._paths: "OrderedDict[int, Tuple[MirrorNode, int, bytes]]" = OrderedDict()
        self.engaged = False
        self.iteration = 0
        self._ready: "OrderedDict[int, object]" = OrderedDict()
        self._errors = 0
        self._lock = threading.Lock()
        self._promotions: Dict[int, Tuple[bytes, int]] = {}
        #: Blocks the byte guard refused (save threads append, the executor thread applies).
        self._guard_dropped: Deque[int] = deque()
        #: Blocks of pre-save puts that came back short (save threads append, the executor thread applies).
        self._put_failed: Deque[int] = deque()
        #: Resolved blocks whose reference found no room in the sample buffer yet (captured in a later iteration).
        self._capture_wait: List[Tuple[MirrorNode, int]] = []
        self._guard_logged = 0
        self._stats = _Stats()
        self._reported_counts = dict(self.mirror.counts)
        self._reported_puts = dict(self._stats.puts)
        self._reported_guard = dict(self._stats.guard)
        #: Eviction rate estimates, bytes/s (fast and slow), and the last iteration's start.
        self.rate_fast = 0.0
        self.rate_slow = 0.0
        self._last_step: Optional[float] = None
        self.window_bytes = settings.window_min_bytes
        #: This iteration's executor streams (the hook's, plus the stream `after_schedule` was given): every copy is
        #: fenced on them. Empty until the first hook.
        self._fence: List = []
        #: Seconds the rescue may still wait for ring room in this iteration.
        self._rescue_wait_left = 0.0
        if settings.rescue:
            self.mirror.rescue = self._rescue

    @classmethod
    def create(cls, worker) -> Optional["L1Presaver"]:
        """The pre-saver the environment asks for, or None (off, or not possible on this rank: logged)."""
        if not l1_exclusive_enabled():
            return None
        why = None
        if not worker._config.role.saves:
            why = "this rank's role does not save"
        elif not worker._copy_on_save or worker._snapshot_ring is None:
            why = f"it copies into the copy-on-save ring, which is off ({COPY_ON_SAVE_ENV}=1 turns it on)"
        elif not worker._attention_dp and worker._world_size > 1:
            why = "it needs attention DP (each rank's own scheduler, requests and KV cache events)"
        elif all(g in worker._life_cycles for g in worker._addressing.layer_group_ids):
            why = "the layout has no full-attention layer group"
        if why is not None:
            logger.error(
                f"mooncake-store rank {worker._rank}: {L1_EXCLUSIVE_ENV}=1 ignored: {why}; full-attention pages are "
                "written through as before"
            )
            return None
        settings = L1Settings.from_env()
        if settings.resolver != "cache":
            from ..l1_peer.global_settings import l1_global_enabled

            if settings.resolver == "auto":
                settings = dataclasses.replace(
                    settings, resolver="cache" if l1_global_enabled() else "introspection"
                )
            elif l1_global_enabled():
                logger.warning(
                    f"mooncake-store rank {worker._rank}: {RESOLVE_ENV}=introspection ignored: the cross-worker "
                    "L1's pin thread creates and closes KV caches beside the executor thread, and the unlocked "
                    "lookup would walk the radix tree under it; resolving with the locked transient cache"
                )
                settings = dataclasses.replace(settings, resolver="cache")
        presaver = cls(worker, settings)
        logger.warning(
            f"mooncake-store rank {worker._rank}: L1-exclusive armed (engages at the first executor iteration): "
            f"full-attention groups {list(presaver.fa_groups)}, {presaver.block_bytes} B per block, byte guard "
            f"{presaver.ref_len} B per block"
        )
        return presaver

    # ---- engagement ----

    def _bind(self, kv_cache_manager) -> bool:
        sink = getattr(kv_cache_manager, "l1_exclusive_event_sink", None)
        impl = getattr(kv_cache_manager, "impl", None)
        if sink is None or impl is None:
            self._disable(
                "the KV cache manager has no private event sink (KV cache events are configured for another "
                f"consumer, {L1_EXCLUSIVE_ENV} was not set when it was built, or it is not KVCacheManagerV2)"
            )
            return False
        if self._ops is None:
            self._ops = CudaOps()
        base, self._sample_keepalive = self._ops.host_buffer(SAMPLE_BUFFER_BYTES)
        self._samples = _SampleBuffer(base, SAMPLE_BUFFER_BYTES)
        sink.set_target_life_cycle(int(self.fa_groups[0]))
        self._sink = sink
        self._matcher = self._matcher_factory(impl)
        if isinstance(self._matcher, KvCacheMatcher):
            self._matcher.backoff = int(getattr(kv_cache_manager, "reuse_match_backoff", 0) or 0)
        self.engaged = True
        s = self._settings
        gib = float(1 << 30)
        logger.warning(
            f"mooncake-store rank {self._rank}: L1-exclusive engaged: full-attention write-through off for requests "
            f"in the default reuse scope; pre-save window {s.lead_s:g} s of evictions within "
            f"[{s.window_min_bytes / gib:.1f}, {s.window_max_bytes / gib:.1f}] GiB, at most "
            f"{s.iter_bytes / (1 << 20):.0f} MiB per iteration leaving {100 * s.ring_reserve:.0f} % of the ring, "
            f"{s.max_matches} slot lookups and {s.resolve_ms:g} ms per iteration (x{RESOLVE_RAMP} while run ends "
            f"wait; at store time, a chunk per lookup, {s.resolver}), at most {s.apply_blocks} "
            f"blocks of KV events taken in per iteration, store copies trusted {s.trust_s:.0f} s, "
            f"evictor demotion {'on' if s.demote else 'off'}"
        )
        return True

    def _disable(self, why: str) -> None:
        logger.error(
            f"mooncake-store rank {self._rank}: L1-exclusive off: {why}; full-attention pages are written through "
            "as before"
        )
        self.engaged = False
        self._worker.l1_presaver = None
        self._worker.l1_presave = None
        sink, self._sink = self._sink, None
        self._backlog.clear()
        self._backlog_blocks = 0
        self._catch_up_rate = 0
        if sink is not None:
            # Nothing drains it any more: aim it at no life cycle (no new block is published) and empty it.
            sink.set_target_life_cycle(NO_LIFE_CYCLE)
            sink.drain_iteration_events()

    # ---- scheduler side (executor thread) ----

    def covers(self, chain) -> bool:
        """Whether a request with this hash chain keeps its full-attention pages in L1 (no write-through)."""
        return self.engaged and getattr(chain, "seed", None) == DEFAULT_SEED

    def _mirror_call(self, function, *args) -> None:
        """Call a mirror update now, or after the KV events still waiting, in the order the two came in."""
        if self._backlog:
            self._backlog.append(("call", (function, args), 0))
        else:
            function(*args)

    def hold(
        self,
        request_id: int,
        hashes: Sequence[bytes],
        upto: int,
        pages=None,
        stored: Optional[Tuple[int, int]] = None,
        promoted: Optional[Tuple[int, int]] = None,
        first_tokens=None,
    ) -> None:
        """A running request holds blocks [0, upto) of its chain (`hashes` only grows; blocks [0, upto) are fixed).

        Args:
            pages: The request's page table: page indices by block ordinal per layer group, a mapping (the
                scheduler's `pages`) or a sequence indexed by layer group id; the newly held blocks are resolved with
                it (only appended to by the caller, so kept by reference while KV events wait).
            stored: Blocks [from, end) the request's lookup found in the store.
            promoted: Blocks [from, end) of an asynchronous load whose store copy the evictor demotes.
            first_tokens: The first block's tokens (the slot engine's; this one reads the KV events' tokens).
        """
        rows = None
        if pages is not None:
            get = (
                pages.get
                if hasattr(pages, "get")
                else (lambda g: pages[g] if 0 <= g < len(pages) else None)
            )
            rows = [get(group) for group in self.fa_groups]
        self._mirror_call(self.mirror.hold, request_id, hashes, upto, rows, stored, promoted)

    def release(
        self, request_id: int, pages_by_layer_group: Optional[Sequence[Sequence[int]]] = None
    ) -> None:
        slots = None
        if pages_by_layer_group:
            slots = [
                pages_by_layer_group[g] if g < len(pages_by_layer_group) else None
                for g in self.fa_groups
            ]
            if self._backlog:
                # Read after the waiting events: a copy, in case the caller reuses its lists.
                slots = [None if row is None else list(row) for row in slots]
        self._mirror_call(self.mirror.release, request_id, slots)

    def note_promotion(self, request_id: int, end_hash: bytes, blocks: int) -> bool:
        """An asynchronous load will bring `blocks` full-attention blocks ending at `end_hash` into this L1. True when
        the evictor will be told to demote their store copy once the load lands (then they are promoted)."""
        if not self._settings.demote or getattr(self._worker, "endpoint_publisher", None) is None:
            return False
        with self._lock:
            if len(self._promotions) >= PROMOTIONS_CAP:
                self._promotions.clear()
            self._promotions[request_id] = (end_hash, int(blocks))
        return True

    # ---- loader side (loader threads) ----

    def on_load_landed(self, transfers: RequestTransfers, landed: bool) -> None:
        """A noted load ended: if it landed every full-attention block of the end, have the evictor demote it."""
        with self._lock:
            promotion = self._promotions.pop(transfers.request_id, None)
        if promotion is None or not landed:
            return
        end_hash, blocks = promotion
        for group in self.fa_groups:
            pages = [page for page in transfers.pages if page.layer_group_id == group]
            if len(pages) != blocks or not pages or pages[-1].block_hash != end_hash:
                with self._lock:
                    self._stats.demotes_partial += 1
                return
        publisher = getattr(self._worker, "endpoint_publisher", None)
        demote = getattr(publisher, "demote", None)
        if demote is None:
            return
        try:
            demote(end_hash, blocks)
        except Exception as exc:  # noqa: BLE001 - the evictor is advisory; a load must not fail on it
            logger.warning(f"mooncake-store: demote publish failed: {type(exc).__name__}: {exc}")
            return
        with self._lock:
            self._stats.demotes += 1

    # ---- save side (save threads) ----

    def _on_put(
        self, batch: "_PresaveBatch", landed: bool, written: int, present: int, written_bytes: int
    ) -> None:
        """A pre-save put's result (save thread). Which pages of a short put failed is not known: every block the
        byte guard let through goes back to the cold end unsaved, and the executor thread pre-saves it again."""
        pages = len(batch.kept) * len(self.fa_groups)
        failed = max(0, pages - written - present) if landed else pages
        with self._lock:
            puts = self._stats.puts
            puts["items"] += 1
            puts["written"] += written
            puts["present"] += present
            puts["failed"] += failed
            if failed:
                self._put_failed.extend(batch.kept)

    def _guard(
        self,
        snapshot: _Snapshot,
        blocks: List[Tuple[int, bytes, int, int, int, Tuple[int, ...]]],
        batch: "_PresaveBatch",
    ) -> _Snapshot:
        """The byte guard (save thread, after the copy completed, before the put): keep a block's pages only if the
        samples of what was copied and of the device page after the copy both equal its reference.

        `blocks` holds per block (wire, reference, its first page index in the snapshot -- one page per full-attention
        group follows --, the address of its post-copy samples, its depth and pages for the log).
        """
        groups = self.fa_groups
        spans_of = [self._ring_spans[group] for group in groups]
        keep: List[int] = []
        dropped: List[Tuple[int, str]] = []
        kept_blocks: List[int] = []
        for wire, ref, first, post, depth, slots in blocks:
            pages = range(first, first + len(groups))
            try:
                got = b"".join(
                    ctypes.string_at(snapshot.addresses[page] + offset, length)
                    for page, spans in zip(pages, spans_of)
                    for offset, length in spans
                )
                after = ctypes.string_at(post, len(ref))
            except Exception as exc:  # noqa: BLE001 - a guard that cannot look refuses
                dropped.append((wire, f"guard error {type(exc).__name__}: {exc}"))
                continue
            if got == ref and after == ref:
                keep.extend(pages)
                kept_blocks.append(wire)
                continue
            at = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), None)
            moved = next((i for i, (a, b) in enumerate(zip(after, ref)) if a != b), None)
            dropped.append(
                (
                    wire,
                    f"block {wire:#x} depth {depth} slots {slots}: copied samples "
                    f"{'differ at byte ' + str(at) if at is not None else 'match'}, "
                    f"device after the copy {'differs at byte ' + str(moved) if moved is not None else 'matches'}",
                )
            )
        with self._lock:
            self._stats.guard["checked"] += len(blocks)
            self._stats.guard["dropped"] += len(dropped)
            self._guard_dropped.extend(wire for wire, _ in dropped)
            logged, self._guard_logged = self._guard_logged, self._guard_logged + len(dropped)
        for index, (wire, detail) in enumerate(dropped):
            count = logged + index + 1
            if count <= GUARD_LOG_FIRST or count % 1000 == 0:
                logger.error(
                    f"mooncake-store rank {self._rank} L1-exclusive byte guard: dropped block {wire:#x} instead of "
                    f"publishing it ({detail}); {count} dropped so far"
                )
        batch.kept = kept_blocks
        if not dropped:
            return snapshot
        meta = snapshot.meta
        moved = {old: new for new, old in enumerate(keep)}
        return dataclasses.replace(
            snapshot,
            keys=[snapshot.keys[i] for i in keep],
            addresses=[snapshot.addresses[i] for i in keep],
            sizes=[snapshot.sizes[i] for i in keep],
            meta=[meta[i] for i in keep] if meta else meta,
            before={moved[i]: t for i, t in snapshot.before.items() if i in moved},
            after={moved[i]: t for i, t in snapshot.after.items() if i in moved},
            verify=None,
        )

    # ---- the executor hook ----

    def presave(self, kv_cache_manager, current_stream=None, execution_stream=None) -> None:
        """Once per executor iteration, before scheduling allocates: resolve, then pre-save (executor thread)."""
        began = time.perf_counter()
        if not self.engaged:
            try:
                bound = self._bind(kv_cache_manager)
            except Exception as exc:  # noqa: BLE001 - a pre-save is an optimisation; the forward must go on
                self._disable(f"binding failed: {type(exc).__name__}: {exc}")
                return
            if not bound:
                return
        try:
            self._step([s for s in (current_stream, execution_stream) if s is not None])
            self._errors = 0
        except Exception as exc:  # noqa: BLE001 - a pre-save is an optimisation; the forward must go on
            self._errors += 1
            logger.error(
                f"mooncake-store rank {self._rank} L1-exclusive pre-save failed ({self._errors} in a row): "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )
            if self._errors >= MAX_ERRORS:
                self._disable(f"{self._errors} pre-save failures in a row")
                return
        stats = self._stats
        stats.iters += 1
        stats.host_ms.append(1e3 * (time.perf_counter() - began))
        if time.monotonic() - stats.since >= LOAD_STATS_INTERVAL:
            try:
                # Behind the KV events still waiting, like any release.
                self._mirror_call(self.mirror.expire_holds, HOLD_TTL_S)
                logger.info(f"mooncake-store rank {self._rank} L1-exclusive: {self.report()}")
            except Exception as exc:  # noqa: BLE001 - the report must not stop the executor
                stats.reset(time.monotonic())
                logger.error(
                    f"mooncake-store rank {self._rank} L1-exclusive report failed: {type(exc).__name__}: {exc}"
                )

    def _step(self, fence: Sequence) -> None:
        stats = self._stats
        t0 = time.perf_counter()
        self.iteration += 1
        iteration = self.iteration
        self._fence = list(fence)
        self._rescue_wait_left = self._settings.rescue_wait_ms * 1e-3
        self._ready[iteration] = self._ops.mark(fence)
        while len(self._ready) > READY_EVENTS:
            self._ready.popitem(last=False)
        # A block applied late is ordered after the later iteration's event: conservative.
        self._take_in(iteration)
        self._update_rate()
        while self._guard_dropped:
            self.mirror.guard_dropped(self._guard_dropped.popleft())
        while self._put_failed:
            self.mirror.put_failed(self._put_failed.popleft())
        self._harvest_samples()
        t1 = time.perf_counter()
        stats.phase("apply", t1 - t0)
        self._resolve(iteration, fence)
        t2 = time.perf_counter()
        stats.phase("resolve", t2 - t1)
        if self._backlog:
            # Stored runs wait (bounded apply); removals of known blocks did not (`_remove_ahead`), so what the mirror
            # shows is still in the cache and the pre-save goes on.
            stats.behind += 1
            stats.behind_blocks = max(stats.behind_blocks, self._backlog_blocks)
        ring = self._worker._snapshot_ring
        budget = min(
            self._settings.iter_bytes,
            ring.largest() - int(ring.capacity * self._settings.ring_reserve),
        )
        picked = []
        if budget < self.block_bytes + self.ref_len:
            stats.ring_short += 1
        else:
            # Each block also brings its post-copy samples into the ring.
            budget = budget * self.block_bytes // (self.block_bytes + self.ref_len)
            picked = self.mirror.select(self.window_bytes, budget)
        t3 = time.perf_counter()
        stats.phase("select", t3 - t2)
        if picked and self._queue_copy(picked, fence):
            self.mirror.mark_saved(picked)
            stats.queued_blocks += len(picked)
            stats.queued_bytes += len(picked) * self.block_bytes
        stats.phase("queue", time.perf_counter() - t3)

    def after_schedule(self, stream=None) -> None:
        """The second drain of an iteration, right after its allocations and before anything writes the pages they
        took (the worker's `start_load_kv`, executor thread): blocks they evicted are rescued (`_rescue`), fenced on
        this iteration's streams and `stream`. Only removals of known blocks are applied here (`_remove_ahead`), so
        the cost is the evicted blocks' (and their copies'); stored runs wait for the top of the next iteration."""
        if not self.engaged or self._sink is None or not self._fence:
            return
        began = time.perf_counter()
        try:
            if stream is not None and not any(stream == s for s in self._fence):
                self._fence.append(stream)
            self._take_in(self.iteration + 1, apply=False)
            self._errors = 0
        except Exception as exc:  # noqa: BLE001 - a pre-save is an optimisation; the forward must go on
            self._errors += 1
            logger.error(
                f"mooncake-store rank {self._rank} L1-exclusive after-schedule drain failed ({self._errors} in a "
                f"row): {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )
            if self._errors >= MAX_ERRORS:
                self._disable(f"{self._errors} pre-save failures in a row")
        finally:
            self._stats.after_ms.append(1e3 * (time.perf_counter() - began))

    def _take_in(self, iteration: int, apply: bool = True) -> None:
        """Apply this iteration's share of what waits for the mirror: the backlog, then the new drain, in order.

        At most `apply_blocks` blocks of events (more while a large backlog lasts: it is worked off in at most
        `CATCH_UP_ITERS` iterations once nothing more arrives; all of it once it outgrew the mirror's cap), and no
        more than `apply_ms` of host time once a part went in (parts of APPLY_PART blocks). Each drain is applied
        as its own `L1Mirror.apply`, in parts when a bound cuts it (`final=False` until its end); a run a bound cuts
        is split at a block boundary (`_Run.take`), or taken whole when it cannot be. Holds and releases that
        came while events waited run between the drains they came between. Removals of known blocks left waiting
        go ahead (`_remove_ahead`); with `apply` False that is all that is applied (the after-schedule drain).
        """
        backlog = self._backlog
        stats = self._stats
        began = time.perf_counter()
        drained = self._sink.drain_iteration_events()
        if drained or backlog:
            for event in drained:
                run = _Run.read(event)
                blocks = run.left()
                backlog.append(("event", run, blocks))
                self._backlog_blocks += blocks
            backlog.append(("end", None, 0))
        if not apply:
            drained_at = time.perf_counter()
            stats.phase("sched_drain", drained_at - began)
            if backlog:
                self._remove_ahead(iteration)
            stats.phase("sched_rescue", time.perf_counter() - drained_at)
            return
        deadline = began + self._settings.apply_ms * 1e-3
        limit = self._settings.apply_blocks
        if limit <= 0 or self._backlog_blocks > self.mirror.cap:
            budget = self._backlog_blocks
        else:
            self._catch_up_rate = budget = max(
                self._catch_up_rate, limit, -(-self._backlog_blocks // CATCH_UP_ITERS)
            )
        part: List = []
        in_part = 0
        progressed = False
        while backlog:
            kind, item, blocks = backlog[0]
            if kind == "end":
                backlog.popleft()
                self.mirror.apply(part, iteration, final=True)
                part, in_part = [], 0
            elif kind == "call":
                backlog.popleft()
                item[0](*item[1])
            else:
                if budget <= 0 or (progressed and time.perf_counter() >= deadline):
                    break
                head = item.take(min(blocks, budget, APPLY_PART), self.tokens_per_block)
                take = len(head.block_hashes)  # all of it for a stored run with a partial block
                part.append(head)
                if item.left():
                    backlog[0] = ("event", item, item.left())
                else:
                    backlog.popleft()
                self._backlog_blocks -= take
                budget -= take
                in_part += take
                progressed = True
                if in_part >= APPLY_PART:
                    self.mirror.apply(part, iteration, final=False)
                    part, in_part = [], 0
        if part:
            self.mirror.apply(part, iteration, final=False)
        if backlog:
            self._remove_ahead(iteration)
        else:
            self._catch_up_rate = 0

    def _remove_ahead(self, iteration: int) -> None:
        """While stored runs wait, apply the waiting removals of blocks the mirror knows that no waiting stored event
        names (a block detached and attached again stays in order): their pages are about to be reused, so they are
        rescued now, and the pre-save does not pick them."""
        backlog = self._backlog
        stores: set = set()
        removals: List[int] = []
        for index, (kind, item, blocks) in enumerate(backlog):
            if kind != "event" or not blocks:
                continue
            if item.stored:
                stores.update(item.waiting_wires())
            else:
                removals.append(index)
        nodes = self.mirror.nodes
        ahead: List[int] = []
        for index in removals:
            _, item, blocks = backlog[index]
            keep = []
            for wire in item.waiting_wires():
                if wire in nodes and wire not in stores:
                    ahead.append(wire)
                else:
                    keep.append(wire)
            if len(keep) != blocks:
                item.keep_only(keep)
                backlog[index] = ("event", item, len(keep))
                self._backlog_blocks -= blocks - len(keep)
        if ahead:
            self.mirror.remove_now(ahead, iteration)
            self._stats.removed_ahead += len(ahead)

    def _update_rate(self) -> None:
        """Follow the eviction rate: full-attention bytes leaving L1 per second, a fast and a slow estimate."""
        now = self._clock()
        removed = self.mirror.removed_total - self._removed_seen
        self._removed_seen = self.mirror.removed_total
        last, self._last_step = self._last_step, now
        if last is None:
            return
        dt = max(1e-3, now - last)
        instant = max(0, removed) * self.block_bytes / dt
        self.rate_fast += (1.0 - math.exp(-dt / RATE_FAST_TAU_S)) * (instant - self.rate_fast)
        self.rate_slow += (1.0 - math.exp(-dt / RATE_SLOW_TAU_S)) * (instant - self.rate_slow)
        s = self._settings
        self.window_bytes = int(
            min(
                s.window_max_bytes,
                max(s.window_min_bytes, max(self.rate_fast, self.rate_slow) * s.lead_s),
            )
        )
        self._stats.window_bytes_max = max(self._stats.window_bytes_max, self.window_bytes)

    def _ready_event(self, iteration: int):
        """The first retained iteration-start event at or after `iteration` (the oldest one for an older block)."""
        event = None
        for at, candidate in self._ready.items():
            event = candidate
            if at >= iteration:
                break
        return event

    # ---- resolution ----

    def _page_of(self, depth: int, results) -> Tuple[Optional[str], Optional[Tuple[int, ...]]]:
        """The block's page per full-attention group at `depth` of a match, or why the match cannot vouch for it."""
        tpb = self.tokens_per_block
        found = []
        for group, (num_tokens, pages) in zip(self.fa_groups, results):
            if num_tokens < (depth + 1) * tpb or depth >= len(pages) or pages[depth] is None:
                return "unreachable", None
            slot, tokens_in_block = pages[depth]
            if tokens_in_block != tpb:
                return "partial", None
            if not 0 <= slot < self._num_slots[group]:
                return "unreachable", None
            found.append(int(slot))
        return None, tuple(found)

    def _resolve(self, iteration: int, fence: Sequence) -> None:
        """Capture the references of blocks resolved from page tables (`L1Mirror.resolved_now`: no lookup), at most
        CAPTURES_PER_ITER per iteration; then resolve the blocks stored lately that no hold gave a page, a whole chunk
        per match: a tip (the newest pending block of a stored run, `L1Mirror.tips`) is matched on its path, which
        gives the pages of every pending block above it as well.

        Order: tips their request released first, the earliest released first -- they are the next to go cold, and
        once the request's KV cache closes, their sliding window (and with it the match) can go too -- then the held
        ones, newest first: a held tip can wait, its request keeps the window, and the request's next chunk becomes
        the tip that covers it. Budget: `max_matches` matches and `resolve_ms` of host time per iteration, both
        scaled up to RESOLVE_RAMP times while tips are left over from one iteration to the next; at least one match
        per iteration. Once every tip had its turn, pending blocks no tip covers (a retry, a chain whose tip left the
        cache) are matched as their own tips with what is left.
        """
        mirror = self.mirror
        s = self._settings
        began = time.perf_counter()
        ramp = min(RESOLVE_RAMP, 1 + self._resolve_carry)
        deadline = began + ramp * s.resolve_ms * 1e-3
        max_matches = ramp * s.max_matches
        groups = len(self.fa_groups)
        room = 0 if self._samples is None else self._samples.capacity // max(1, self.ref_len)
        now = self._clock()
        released: List[MirrorNode] = []
        held: List[MirrorNode] = []
        for tip in list(mirror.tips.values()):
            if mirror.pending.get(tip.wire) is not tip:
                del mirror.tips[tip.wire]
            elif tip.slots is None:
                (held if mirror.is_held(tip) else released).append(tip)
        released.sort(key=lambda n: -math.inf if n.released_at is None else n.released_at)
        held.reverse()
        work = released + held
        matches = 0
        left = 0
        # Blocks resolved earlier whose reference found no room then go first (still the block's page while the
        # block is in the tree: a committed page never changes).
        waiting, mirror.resolved_now = self._capture_wait + mirror.resolved_now, []
        resolved: List[MirrorNode] = []
        seen = set()
        for n, epoch in waiting:
            if (
                n.epoch == epoch
                and mirror.nodes.get(n.wire) is n
                and n.slots is not None
                and n.ref is None
                and id(n) not in seen
            ):
                seen.add(id(n))
                resolved.append(n)
        self._capture_wait = []
        tried = set()
        try:
            for index, tip in enumerate(work):
                if len(resolved) >= room or (
                    matches and (matches + groups > max_matches or time.perf_counter() >= deadline)
                ):
                    left = len(work) - index
                    break
                matches += self._resolve_path(tip, now, resolved, tried)
            else:
                for candidate in list(
                    islice(reversed(mirror.pending.values()), RESOLVE_CANDIDATES)
                ):
                    if (
                        len(resolved) >= room
                        or matches + groups > max_matches
                        or time.perf_counter() >= deadline
                    ):
                        break
                    if candidate.wire not in tried:
                        matches += self._resolve_path(candidate, now, resolved, tried)
        finally:
            # Whatever was resolved before a lookup raised still gets its reference.
            self._resolve_carry = self._resolve_carry + 1 if left else 0
            stats = self._stats
            stats.matches += matches
            if left:
                stats.tips_left_iters += 1
                stats.tips_left = max(stats.tips_left, left)
            if len(resolved) > CAPTURES_PER_ITER:
                resolved.sort(
                    key=lambda n: 2 if n.store_copy == IN_STORE else int(n.store_copy == PROMOTED)
                )
                self._capture_wait.extend((n, n.epoch) for n in resolved[CAPTURES_PER_ITER:])
                del resolved[CAPTURES_PER_ITER:]
            if resolved:
                self._capture(resolved, iteration, fence)

    def _resolve_path(
        self, candidate: MirrorNode, now: float, resolved: List[MirrorNode], tried: set
    ) -> int:
        """Match the path to `candidate` and resolve the pending blocks of its tail; the matches it took."""
        mirror = self.mirror
        if mirror.pending.get(candidate.wire) is not candidate or candidate.slots is not None:
            return 0
        if (
            getattr(self._matcher, "requires_hold", False)
            and not mirror.is_held(candidate)
            and not mirror.released_within(candidate, RELEASE_GRACE_S, now)
        ):
            # The transient cache's close would re-push pages nobody holds any more at the most-recent end. Give up
            # (with the unresolved blocks above it that nobody holds either) unless the scheduler's hold may still
            # wait in the backlog.
            if not self._backlog:
                cursor: Optional[MirrorNode] = candidate
                while (
                    cursor is not None
                    and mirror.pending.get(cursor.wire) is cursor
                    and cursor.slots is None
                    and not mirror.is_held(cursor)
                    and not mirror.released_within(cursor, RELEASE_GRACE_S, now)
                ):
                    mirror.resolve_failed(cursor, "unheld", give_up_after=1)
                    cursor = cursor.parent
            return 0
        walk = self._path_tokens(candidate)
        if walk is None:
            mirror.resolve_failed(candidate, "unreachable", give_up_after=1)
            return 0
        tokens, tail = walk
        match_groups = getattr(self._matcher, "match_groups", None)
        began = time.perf_counter()
        if match_groups is not None:
            results = match_groups(tokens, self.fa_groups)
        else:
            results = [self._matcher(tokens, group) for group in self.fa_groups]
        stats = self._stats
        stats.lookup_ms_max = max(stats.lookup_ms_max, 1e3 * (time.perf_counter() - began))
        stats.lookup_blocks_max = max(
            stats.lookup_blocks_max, len(tokens) // (4 * self.tokens_per_block)
        )
        # From the newest block up: the blocks to resolve are the path's tail; the first block resolved before is
        # checked against this match too (a different page undoes it), and the walk ends there.
        for node in tail:
            tried.add(node.wire)
            verdict, slots = self._page_of(node.depth, results)
            if node.slots is not None:
                if verdict is None:
                    mirror.set_slots(node, slots)
                break
            if node.wire not in mirror.pending:
                continue
            if verdict is not None:
                mirror.resolve_failed(node, verdict)
            elif mirror.set_slots(node, slots):
                resolved.append(node)
        return len(self.fa_groups)

    def _path_tokens(self, node: MirrorNode) -> Optional[Tuple[bytes, List[MirrorNode]]]:
        """The tokens of the path root..`node`, and its tail: `node` and the unresolved pending blocks above it, up to
        and including the first block that is not (resolved before, or given up), newest first; None when the chain
        above is not whole.

        A prompt is committed chunk by chunk, each chunk's run hanging off the previous one's last block, so the
        tokens come from the nearest path matched lately (PATH_CACHE) instead of a walk from the root every chunk.
        """
        walk: List[MirrorNode] = []
        prefix = b""
        cursor: Optional[MirrorNode] = node
        while cursor is not None:
            cached = self._paths.get(cursor.wire)
            if cached is not None and cached[0] is cursor and cached[1] == cursor.epoch:
                prefix = cached[2]
                break
            walk.append(cursor)
            cursor = cursor.parent
        if cursor is None:
            if not walk or walk[-1].depth != 0:
                return None
        elif cursor.depth != len(prefix) // (4 * self.tokens_per_block) - 1:
            return None
        chain = walk if cursor is None else [*walk, cursor]
        for below, above in zip(chain, chain[1:]):
            if below.conn is None or below.depth != above.depth + 1:
                return None
        tokens = prefix + b"".join(n.tokens for n in reversed(walk))
        self._paths[node.wire] = (node, node.epoch, tokens)
        self._paths.move_to_end(node.wire)
        while len(self._paths) > PATH_CACHE:
            self._paths.popitem(last=False)
        pending = self.mirror.pending
        tail: List[MirrorNode] = []
        cursor = node
        while cursor is not None:
            tail.append(cursor)
            if cursor.slots is not None or pending.get(cursor.wire) is not cursor:
                break
            cursor = cursor.parent
        return tokens, tail

    def _sample_sources(self, node: MirrorNode) -> List[Tuple[int, int]]:
        """(device address, length) of every sample of the block's pages, in reference order."""
        sources = []
        for group, slot in zip(self.fa_groups, node.slots):
            geometry = self._geometry[group]
            for region, offset, length in self._plans[group]:
                base, stride, _ = geometry[region]
                sources.append((base + stride * slot + offset, length))
        return sources

    def _capture(self, nodes: List[MirrorNode], iteration: int, fence: Sequence) -> None:
        """Copy the reference samples of freshly resolved blocks to pinned memory, after their producing writes."""
        count = len(nodes)
        offset = self._samples.take(count * self.ref_len)
        while offset is None and count > 1:
            count //= 2
            offset = self._samples.take(count * self.ref_len)
        if count < len(nodes) or offset is None:
            # No room for all (the buffer holds a few iterations' worth): the rest keep their pages and get their
            # references in a later iteration.
            self._capture_wait.extend(
                (n, n.epoch) for n in (nodes[count:] if offset is not None else nodes)
            )
            self._stats.refs_short += 1
            if offset is None:
                return
            nodes = nodes[:count]
        base = self._samples.base + offset
        dsts: List[int] = []
        srcs: List[int] = []
        lens: List[int] = []
        position = base
        for node in nodes:
            for address, length in self._sample_sources(node):
                dsts.append(position)
                srcs.append(address)
                lens.append(length)
                position += length
        # This iteration's own marker: every write queued before the commit that stored them.
        done = self._ops.sample(dsts, srcs, lens, after=self._ready[iteration], fence=fence)
        self._sample_batches.append((done, offset, nodes, [n.epoch for n in nodes]))

    def _harvest_samples(self) -> None:
        """Move completed references from pinned memory onto their blocks (oldest batches first)."""
        while self._sample_batches:
            done, offset, nodes, epochs = self._sample_batches[0]
            if not done.query():
                break
            self._sample_batches.popleft()
            base = self._samples.base + offset
            for index, (node, epoch) in enumerate(zip(nodes, epochs)):
                if node.epoch == epoch:  # not reused for another block meanwhile
                    self.mirror.set_ref(
                        node, ctypes.string_at(base + index * self.ref_len, self.ref_len)
                    )
            self._samples.give_back_oldest()

    # ---- the copy ----

    def _rescue(self, nodes: List[MirrorNode]) -> List[int]:
        """Copy blocks KVCM just evicted (the mirror's `rescue`): resolved, not in the store, blocks a load promoted
        last. Called at a drain, before anything reuses their pages: right after the iteration's allocations
        (`after_schedule`), or at the top of the next iteration for anything evicted later. Batches of at most half
        the ring; while the ring is short the executor thread waits for the save threads, within this iteration's
        RESCUE_WAIT_MS. Returns the wires copied (the rest are lost, "rescue short")."""
        fence = self._fence
        if not fence or self._ops is None:
            return []
        ring = self._worker._snapshot_ring
        per_block = self.block_bytes + self.ref_len
        batch_cap = max(1, int(ring.capacity * RESCUE_BATCH_SHARE) // per_block)
        stats = self._stats
        rescued: List[int] = []
        waited = 0.0
        index = 0
        while index < len(nodes):
            count = min(len(nodes) - index, batch_cap, ring.largest() // per_block)
            if count > 0:
                batch = nodes[index : index + count]
                if self._queue_copy(batch, fence):
                    rescued.extend(node.wire for node in batch)
                    index += count
                    continue
            if waited >= self._rescue_wait_left:
                break
            began = time.perf_counter()
            time.sleep(RESCUE_POLL_S)
            waited += time.perf_counter() - began
        self._rescue_wait_left = max(0.0, self._rescue_wait_left - waited)
        stats.rescued_blocks += index
        stats.rescued_bytes += index * self.block_bytes
        stats.rescue_short += len(nodes) - index
        stats.rescue_wait_ms += 1e3 * waited
        stats.rescue_wait_ms_max = max(stats.rescue_wait_ms_max, 1e3 * waited)
        return rescued

    def _queue_copy(self, nodes: List[MirrorNode], fence: Sequence) -> bool:
        """Copy `nodes`' pages into the ring, then their samples once more from the device, and queue the put (with
        the byte guard) on the save threads, as copy-on-save does. False when the ring had no room for them."""
        worker = self._worker
        need = len(nodes) * (self.block_bytes + self.ref_len)
        ring = worker._snapshot_ring
        offset = ring.take(need)
        if offset is None:
            self._stats.ring_full += 1
            return False
        queued = issued = False
        try:
            base = ring.address(offset)
            post_base = base + len(nodes) * self.block_bytes
            dsts: List[int] = []
            srcs: List[int] = []
            lens: List[int] = []
            keys: List[str] = []
            slot_addresses: List[int] = []
            totals: List[int] = []
            # Page records only for DIGEST2 (its alias claims and digests); the save path needs none. Everything else
            # kept per block until the put is a tuple of plain values, which the garbage collector stops tracking:
            # nothing per block outlives the iteration as a tracked object (see L1Mirror RECYCLE_AFTER_ITERS).
            digest2 = worker._dg2 is not None
            pages: List[PageTransfer] = []
            guard: List[Tuple[int, bytes, int, int, int, Tuple[int, ...]]] = []
            position = base
            prefixes = {g: worker._namespaces[g].prefix + "/" for g in self.fa_groups}
            for index, node in enumerate(nodes):
                digest = node.conn.hex()
                first_page = len(slot_addresses)
                for group, slot in zip(self.fa_groups, node.slots):
                    slot_addresses.append(position)
                    for region_base, stride, size in self._geometry[group]:
                        dsts.append(position)
                        srcs.append(region_base + stride * slot)
                        lens.append(size)
                        position += size
                    totals.append(self._page_bytes[group])
                    keys.append(prefixes[group] + digest)
                    if digest2:
                        pages.append(PageTransfer(node.conn, group, slot))
                guard.append(
                    (
                        node.wire,
                        node.ref,
                        first_page,
                        post_base + index * self.ref_len,
                        node.depth,
                        node.slots,
                    )
                )
            # The same samples again, from the device right after the copy (same stream, before the fence lifts).
            post_position = post_base
            for node in nodes:
                for address, length in self._sample_sources(node):
                    dsts.append(post_position)
                    srcs.append(address)
                    lens.append(length)
                    post_position += length
            transfers = RequestTransfers(PRESAVE_REQUEST_ID, pages)
            meta = worker._dg2_meta([transfers]) if digest2 else None
            snapshot = _Snapshot(offset, keys, slot_addresses, totals, meta)
            batch = _PresaveBatch([node.wire for node in nodes])
            snapshot.on_put = lambda landed, written, present, nbytes: self._on_put(
                batch, landed, written, present, nbytes
            )
            snapshot.verify = lambda snap: self._guard(snap, guard, batch)
            picked = (
                [i for i in range(len(keys)) if worker._dg2_selected(meta[i][1], keys[i])]
                if meta
                else []
            )
            device = {
                i: self._addressing.buffers(pages[i].layer_group_id, pages[i].page_index)
                for i in picked
            }

            def before_fn():
                for i in picked:
                    snapshot.before[i] = worker._device_copy(*device[i])

            def after_fn():
                for i in picked:
                    snapshot.after[i] = worker._device_copy(*device[i])

            # Recorded for the alias diagnostic while the pages are read; released once the copy is ordered.
            worker._claim([transfers], "presave")
            try:
                issued = True
                done = self._ops.copy(
                    dsts,
                    srcs,
                    lens,
                    after=self._ready_event(max(node.ready_iter for node in nodes)),
                    fence=fence,
                    before_fn=before_fn if picked else None,
                    after_fn=after_fn if picked else None,
                )
            finally:
                worker._release([transfers], "presave")
            worker._save_queue.put((done, [transfers], time.monotonic(), None, snapshot))
            queued = True
        finally:
            if not queued:
                if issued:
                    # Some copies may be on the stream already: the range is free once they are done.
                    drain = getattr(self._ops, "drain", None)
                    if drain is not None:
                        drain()
                ring.give_back(offset)
        return True

    # ---- report ----

    def report(self) -> str:
        """The interval's line (and start the next interval)."""
        now = time.monotonic()
        stats, mirror = self._stats, self.mirror
        elapsed = max(1e-9, now - stats.since)
        counts = dict(mirror.counts)
        d = {key: value - self._reported_counts.get(key, 0) for key, value in counts.items()}
        self._reported_counts = counts
        with self._lock:
            puts = dict(stats.puts)
            guard = dict(stats.guard)
            demotes, demotes_partial = stats.demotes, stats.demotes_partial
            stats.demotes = stats.demotes_partial = 0
        p = {key: value - self._reported_puts.get(key, 0) for key, value in puts.items()}
        g = {key: value - self._reported_guard.get(key, 0) for key, value in guard.items()}
        self._reported_puts, self._reported_guard = puts, guard
        gib = float(1 << 30)
        block_gib = self.block_bytes / gib
        leaving = d["lost"] + d["removed_presaved"] + d["removed_rescued"]
        host = sorted(stats.host_ms)
        host_part = (
            f"{sum(host) / len(host):.2f} ms/iter mean, p90 {host[int(0.9 * (len(host) - 1))]:.2f}, max {host[-1]:.2f}"
            if host
            else "n/a"
        )
        iters = max(1, stats.iters)
        phases = ", ".join(
            f"{name} {total / iters:.2f}/{peak:.1f}"
            for name, (total, peak) in stats.phase_ms.items()
        )
        after = sorted(stats.after_ms)
        after_part = (
            f"{sum(after) / len(after):.2f} ms mean, max {after[-1]:.2f} over {len(after)}"
            if after
            else "n/a"
        )
        copy_ms, copies = self._ops.take_copy_ms() if self._ops is not None else (0.0, 0)
        sink_stats = getattr(self._sink, "stats", None)
        dropped = getattr(sink_stats, "dropped_events", 0) if sink_stats is not None else 0
        ring = self._worker._snapshot_ring
        line = (
            f"eviction {d['removed'] * block_gib / elapsed:.3f} GiB/s ({max(self.rate_fast, self.rate_slow) / gib:.3f} "
            f"now), window {self.window_bytes / gib:.1f} GiB (max {stats.window_bytes_max / gib:.1f}); presaved "
            f"{stats.queued_blocks} blocks ({stats.queued_bytes / gib:.2f} GiB, "
            f"{stats.queued_bytes / gib / elapsed:.3f} GiB/s) in {elapsed:.0f}s; puts written {p['written']} "
            f"present {p['present']} failed {p['failed']} ({d['put_failed']} blocks sent back); byte "
            f"guard checked {g['checked']} dropped {g['dropped']}; L1 removals {d['removed']}: presaved "
            f"{d['removed_presaved']}, rescued {d['removed_rescued']}, in store {d['removed_in_store']}, promoted "
            f"{d['removed_promoted']}, lost {d['lost']} ({d['lost'] * block_gib:.2f} GiB, f "
            f"{100.0 * d['lost'] / max(1, leaving):.2f} %: never tried {d['lost_never_tried']}, unresolved "
            f"{d['lost_unresolved']}, guard {d['lost_guard']}, rescue short {d['lost_rescue_short']}), held "
            f"{d['removed_held']}, untracked {d['removed_untracked']}, unknown {d['removed_unknown']}; rescue "
            f"{stats.rescued_blocks} blocks ({stats.rescued_bytes / gib:.2f} GiB), short {stats.rescue_short}, "
            f"waited {stats.rescue_wait_ms:.0f} ms (at most {stats.rescue_wait_ms_max:.0f} in one iteration), "
            f"removals ahead of stored runs {stats.removed_ahead}, after-schedule {after_part}; "
            f"mirror {mirror.tracked} blocks "
            f"({mirror.tracked * block_gib:.1f} GiB: cold saved {len(mirror.cold_saved)}, lru {len(mirror.lru)}, held "
            f"{mirror.held}, unresolved {len(mirror.pending)}), untracked {mirror.untracked}; resolved {d['resolved']} "
            f"(from page tables {d['resolved_from_pages']}, page mismatch {d['page_mismatch']}, marked in store "
            f"{d['marked_in_store']}, promoted {d['marked_promoted']}; unreachable {d['resolve_unreachable']}, "
            f"partial {d['resolve_partial']}, unheld {d['resolve_unheld']}, conflict "
            f"{d['resolve_conflict']}, release mismatch {d['release_mismatch']}) in {stats.matches} slot lookups, "
            f"{len(mirror.tips)} run ends waiting (left over in {stats.tips_left_iters} iters, at most "
            f"{stats.tips_left}), slowest lookup {stats.lookup_ms_max:.1f} ms (longest path "
            f"{stats.lookup_blocks_max} blocks, {self._settings.resolver}); "
            f"mirror behind {stats.behind} iters (at most {stats.behind_blocks} blocks), refs pending "
            f"{len(self._sample_batches)} batches; "
            f"ring short {stats.ring_short} iters, ring full {stats.ring_full}, refs short {stats.refs_short}, ring "
            f"free {ring.largest() / gib:.2f} of {ring.capacity / gib:.2f} GiB; host {host_part} over {stats.iters} "
            f"iters (per phase mean/max ms: {phases}); copy {copy_ms:.1f} GPU ms over {copies}; events stored "
            f"{d['stored']} (untracked {d['stored_untracked']}, restored {d['restored']}), sink dropped {dropped} "
            f"(cumulative), overflow {d['overflow']}, holds expired {d['holds_expired']}, trust expired "
            f"{d['trust_expired']}; demotes {demotes} (partial {demotes_partial})"
        )
        stats.reset(now)
        return line
