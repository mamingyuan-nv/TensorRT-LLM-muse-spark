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
"""Pool evictor: cost-aware, endpoint-atomic eviction of the shared Mooncake KV pool (TRTLLM_MOONCAKE_STORE_EVICTOR).

The Mooncake master evicts key by key, oldest lease first. A lookup leases the
prefix it finds while a fresh save's lease is its write time, so the master trims
the newest tail of a conversation first and leaves prefixes whose sliding-window
endpoint is gone: bytes no lookup can use. The pool evictor replaces that order
for the KV this connector stores:

* The unit is a stored prompt end E: its sliding-window pages (sinks, window and
  rewind tail, `MooncakeStoreConnectorScheduler.endpoint_unit_blocks`) plus the
  full-attention blocks on E's path that no other retained end needs. Pages
  shared with another retained unit are reference counted and never removed.
* Order is least recently used: a unit's time is its last save, and a save that
  extends a unit's path re-ages it, so a conversation's retained ends age together
  and leave together (whole-conversation LRU). V/oci1109/ROUND3.md section 4: on the
  H1 replay (c200, 1,536 GiB, causal policies only) LRU loses 1,126 tok/req, the
  GDSF order this replaces 1,610, a return-hazard x tokens / GiB order 1,638+.
* A unit is removed through one commit page first: the window page every resume
  point of the unit reads. Mooncake refuses to remove a leased key, and every
  lookup that could resume in the unit leases that page, so a refused commit
  means the unit is in use and nothing of it is removed. After a commit no new
  lookup can resume there and the rest of the unit goes; any key a lookup still
  leases is retried once its lease has lapsed.
* Small-unit demotion (--demote-small-tokens N, off by default): a unit whose prompt end is shallower than N tokens
  is ordered as if it had been saved --demote-small-s seconds earlier, so it leaves before the paused deep ends
  LRU would otherwise push out first. Decision-time and identity-free (only the end's depth). Why
  (V/oci1109/HANDOFF_R23P.md, g3 1822553): 84 % of requests with a prompt under 16 k tokens are the last request of
  their conversation, and a fresh unit's 230 MiB window plus its own blocks then sit in the pool until LRU reaches
  them (~300 s), while the deep conversations that come back after the harness's 300 s idle cap are evicted at
  ~300 s (77 % of those returns miss). Pool replay (pool_sim_r23p, 16 k / 300 s, served n1t): 81 % of the demoted
  ends are never used again, 11 % again within 60 s; U -868 (g3) / -396 (g2) tok/req alone, -297 / -247 on top of
  +150 GiB of pool.
* Every remove is `batch_remove(keys, force=False)`. There is no force path:
  a leased (read in flight) or incomplete (put in flight) key is never removed.
* Demotion (L1-exclusive, l1_exclusive.py): a rank whose asynchronous load brought every full-attention block of a
  stored prompt end into its KV cache sends that end's uid; when the pool needs room, the full-attention blocks no
  other retained end shares go first, before any unit is evicted. Window pages are never demoted, and a demoted end
  stays indexed (its blocks come back when that rank pre-saves them).

Removing a key never changes what a request computes. The master evicts keys
all the time, and every resume is probed and loaded byte for byte or restarted.

Two halves:
* `EndpointPublisher`, on every saving rank. The worker calls it on a save thread
  once all of a request's saves have landed, never on the executor thread. It
  sends one message (non-blocking ZMQ PUSH; when the evictor cannot take it, the
  message is dropped and counted, which costs cache efficiency only).
* `PoolEvictor`, one process per pool beside the master
  (`python -m tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.eviction`).
  It keeps the unit index, reads the pool's fill from the master's metrics and
  evicts once fill > --high until it is <= --low. It never probes (a probe
  leases). The master's own watermark stays above --high as a backstop.
"""

import argparse
import heapq
import json
import os
import threading
import time
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from tensorrt_llm.logger import logger

from .config import _resolve_indirect_address, local_address
from .keys import HASH_DIGEST_BYTES
from .scheduler import EVICTOR_ENV

def _note(message: str) -> None:
    """Lifecycle lines (start, first eviction, 30 s counters). Logged at WARNING like the connector's own
    registration line, so they show at a deployment's usual log level (TLLM_LOG_LEVEL may pin it)."""
    logger.warning(message)


__all__ = [
    "EndpointPublisher",
    "PoolEvictor",
    "UnitIndex",
    "commit_block",
    "demote_message",
    "endpoint_message",
    "feedback_message",
    "undemote_message",
]

#: Message tag; bumped with any change to the message layout.
MAGIC = b"mooncake-store-evict/2"
#: Demotion message tag (L1-exclusive): frames [tag, JSON header {uid, blocks, rank[, reply, class, residual_s]}, b""].
#: `reply`: where the holding rank takes feedback (FEEDBACK_MAGIC); `class`: what holds the other copy ("ctx_l1": a
#: context rank's KV cache); `residual_s`: that copy's expected remaining life. Older evictors ignore the extra fields.
DEMOTE_MAGIC = b"mooncake-store-demote/1"
#: The holding rank evicted blocks it was told were demoted without writing them back: their store copies must stay.
#: Frames [tag, JSON header {rank, n}, the blocks' 16-byte chain hashes concatenated].
UNDEMOTE_MAGIC = b"mooncake-store-undemote/1"
#: Evictor -> holding rank, once per pass and reply address: the demoted blocks whose store copies it removed (the rank
#: then writes them back when it evicts them). Frames [tag, JSON header {n}, 16-byte chain hashes concatenated].
FEEDBACK_MAGIC = b"mooncake-store-demoted/1"
#: The one queue of store copies another copy backs ("a copy lives elsewhere"), shared with the gen relay's leases:
#: classes in removal order, and within a class the copy whose other copy is expected to live longest goes first.
ELSEWHERE_CLASSES = ("gen_lease", "ctx_l1", "gen_kept")
#: Seconds a block an UNDEMOTE named is kept from demotion removal, and how many are remembered.
KEEP_S = 600.0
KEEP_CAP = 1 << 20
#: Demoted ends queued at once, at most (oldest dropped first).
DEMOTE_QUEUE_CAP = 65536
#: Mooncake ErrorCode values (mooncake-store/include/types.h) a remove can answer with.
REPLICA_IS_NOT_READY = -703
OBJECT_NOT_FOUND = -704
OBJECT_HAS_LEASE = -706
OBJECT_HAS_REPLICATION_TASK = -708
#: Answers meaning someone is reading or writing the key right now: it stays, and the unit with it.
IN_USE = (OBJECT_HAS_LEASE, REPLICA_IS_NOT_READY, OBJECT_HAS_REPLICATION_TASK)
#: Seconds before a key a lookup still leased is offered to the master again; longer than default_kv_lease_ttl.
GARBAGE_RETRY_S = 65.0
GARBAGE_MAX_TRIES = 5
STATS_PERIOD_S = 30.0
#: The index accounting line (r17p 11-12, decision-neutral): what the evictor indexes vs what the master holds.
INDEX_PERIOD_S = 60.0
PUBLISH_HWM = 4096
#: The evictor's Mooncake client transfer buffer (it never reads or writes a value).
EVICTOR_LOCAL_BUFFER = 16 << 20


def _max_rss_gib() -> float:
    """This process's peak resident set (the evictor runs beside the master on the ctx head node, whose host memory
    is the binding budget: DIAG-M-E4 1004968 died of a host OOM there with no evictor line to attribute it)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / float(1 << 20)  # Linux: KiB


def commit_block(end_block: int, unit_blocks: Sequence[int], sinks: int, window_from: int) -> int:
    """The block of a unit's sliding-window group that every resume point of the unit reads.

    A resume at p reads the window [stale_from(p), p). The unit covers resume points p in [E - T, E], where T is the
    rewind tail (0 without it): the lowest non-sink block of the unit is stale_from(E - T) and `window_from` =
    stale_from(E), so T = window_from - lowest. Every such window holds [window_from, E - T); its last block is the
    commit page. Should the tail reach as far as the window (no common block), E - 1 is used: a resume at E still
    needs it, a rewound one may then outlive the commit by its own lease, which only delays the unit's removal.
    """
    lowest = min((b for b in unit_blocks if b >= sinks), default=end_block - 1)
    tail = max(0, window_from - lowest)
    block = end_block - tail - 1
    return block if block >= window_from else end_block - 1


def endpoint_message(
    *,
    end_block: int,
    resume_block: int,
    hashes: Sequence[bytes],
    unit_blocks: Dict[int, List[int]],
    commit: Dict[int, int],
    namespaces: Dict[int, str],
    bytes_per_page: Dict[int, int],
    window_groups: Sequence[int],
    tokens_per_block: int,
    clean: bool,
    gc_end: int,
    rank: int,
    fork: bool = False,
) -> List[bytes]:
    """The frames one saved prompt end travels as: tag, JSON header, the chain hashes of blocks [0, end_block).

    `fork` marks a fork snapshot (fork_snapshot.py); the header carries it only then.
    """
    header = {
        "end": int(end_block),
        "resume": int(resume_block),
        "unit": {str(g): list(blocks) for g, blocks in unit_blocks.items()},
        "commit": {str(g): int(b) for g, b in commit.items()},
        "ns": {str(g): p for g, p in namespaces.items()},
        "bpp": {str(g): int(b) for g, b in bytes_per_page.items()},
        "window": [int(g) for g in window_groups],
        "tpb": int(tokens_per_block),
        "clean": bool(clean),
        "gc_end": int(gc_end),
        "rank": int(rank),
        **({"fork": True} if fork else {}),
    }
    return [MAGIC, json.dumps(header, separators=(",", ":")).encode(), b"".join(hashes[:end_block])]


def demote_message(*, end_hash: bytes, blocks: int, rank: int, reply: Optional[str] = None,
                   kind: Optional[str] = None, residual_s: Optional[float] = None) -> List[bytes]:
    """The frames of one demotion: the end's uid (the chain hash of its last block) and the blocks the load brought;
    optionally where to send feedback, the class of the other copy and its expected remaining life."""
    header = {"uid": bytes(end_hash).hex(), "blocks": int(blocks), "rank": int(rank)}
    if reply is not None:
        header["reply"] = str(reply)
    if kind is not None:
        header["class"] = str(kind)
    if residual_s is not None:
        header["residual_s"] = round(float(residual_s), 3)
    return [DEMOTE_MAGIC, json.dumps(header, separators=(",", ":")).encode(), b""]


def undemote_message(*, rank: int, hashes: bytes) -> List[bytes]:
    """One UNDEMOTE: a batch of 16-byte chain hashes the holding rank evicted without writing back."""
    header = {"rank": int(rank), "n": len(hashes) // 16}
    return [UNDEMOTE_MAGIC, json.dumps(header, separators=(",", ":")).encode(), bytes(hashes)]


def feedback_message(hashes: bytes) -> List[bytes]:
    """One FEEDBACK: a batch of 16-byte chain hashes whose demoted store copies the evictor removed."""
    return [FEEDBACK_MAGIC, json.dumps({"n": len(hashes) // 16}).encode(), bytes(hashes)]


@dataclass
class EndpointUnit:
    """One retained prompt end, as the evictor indexes it."""

    end: int
    path: bytes
    #: Sliding-window pages of the unit: (layer group, block).
    pages: List[Tuple[int, int]]
    #: The commit page per sliding-window group (one of `pages`).
    commit: List[Tuple[int, int]]
    clean: bool
    priority: float = 0.0
    version: int = 0
    #: A fork snapshot (the header's "fork"): the window at a point inside a prompt, never demoted as small.
    fork: bool = False

    def hash_at(self, block: int) -> bytes:
        return self.path[block * HASH_DIGEST_BYTES : (block + 1) * HASH_DIGEST_BYTES]

    @property
    def uid(self) -> bytes:
        """Content identity of the end: the chain hash of its last block names the whole path."""
        return self.hash_at(self.end - 1)


@dataclass
class Removal:
    """What evicting one unit removes: its commit keys first, then the rest."""

    unit: EndpointUnit
    commit_keys: List[str]
    rest_keys: List[str]
    key_bytes: Dict[str, int] = field(default_factory=dict)


class UnitIndex:
    """Retained endpoint units, their shared pages' reference counts, and the LRU order. Pure bookkeeping, no I/O."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, *, demote_small_tokens: int = 0,
                 demote_small_s: float = 0.0):
        self.units: Dict[bytes, EndpointUnit] = {}
        #: Small-unit demotion: an end shallower than this many tokens is ordered `demote_small_s` seconds older (0: off).
        self.demote_small_tokens = int(demote_small_tokens)
        self.demote_small_s = float(demote_small_s)
        #: Small units indexed so far, and retained now (decision-neutral counters; O(1) for the 30-s report).
        self.small_added = 0
        self.small_retained = 0
        #: Fork snapshot units indexed so far, and retained now (decision-neutral counters, like the small ones).
        self.fork_added = 0
        self.fork_retained = 0
        #: Full-attention path blocks: chain hash -> retained units whose path holds it.
        self.block_refs: Dict[bytes, int] = {}
        #: Sliding-window pages: (layer group, chain hash) -> retained units holding it.
        self.page_refs: Dict[Tuple[int, bytes], int] = {}
        self.namespaces: Dict[int, str] = {}
        self.bytes_per_page: Dict[int, int] = {}
        self.window_groups: Tuple[int, ...] = ()
        self.global_groups: Tuple[int, ...] = ()
        self.tokens_per_block = 0
        self._clock = clock
        self._heap: List[Tuple[float, int, bytes]] = []
        self._version = 0

    # ---- intake ----

    def _layout(self, header: dict) -> None:
        namespaces = {int(g): p for g, p in header["ns"].items()}
        if not self.namespaces:
            self.namespaces = namespaces
            self.bytes_per_page = {int(g): int(b) for g, b in header["bpp"].items()}
            self.window_groups = tuple(int(g) for g in header["window"])
            self.global_groups = tuple(g for g in sorted(namespaces) if g not in self.window_groups)
            self.tokens_per_block = int(header["tpb"])
        elif namespaces != self.namespaces:
            raise ValueError("an endpoint from a different key namespace reached this evictor (one evictor per pool)")

    def key(self, group: int, block_hash: bytes) -> str:
        return f"{self.namespaces[group]}/{block_hash.hex()}"

    def unit_bytes(self, unit: EndpointUnit) -> int:
        full = unit.end * sum(self.bytes_per_page[g] for g in self.global_groups)
        return full + sum(self.bytes_per_page[g] for g, _ in unit.pages)

    def is_small(self, unit: EndpointUnit) -> bool:
        # A fork snapshot is a shared ancestor of the ends forking there, not the last turn of a short conversation.
        return bool(self.demote_small_tokens and self.tokens_per_block) and not unit.fork and \
            unit.end * self.tokens_per_block < self.demote_small_tokens

    def _priority(self, unit: EndpointUnit) -> float:
        if not unit.clean:
            return float("-inf")  # an end that did not store every page goes first
        if self.is_small(unit):
            return self._clock() - self.demote_small_s
        return self._clock()

    def _push(self, unit: EndpointUnit) -> None:
        self._version += 1
        unit.version = self._version
        unit.priority = self._priority(unit)
        heapq.heappush(self._heap, (unit.priority, unit.version, unit.uid))

    def add(self, header: dict, path: bytes) -> Optional[EndpointUnit]:
        """Index one saved prompt end (re-age it if already retained). Returns the unit, None if malformed."""
        self._layout(header)
        end = int(header["end"])
        if end <= 0 or len(path) < end * HASH_DIGEST_BYTES:
            return None
        path = path[: end * HASH_DIGEST_BYTES]
        # The end whose window the endpoint GC queued with this save leaves the index, not by our hand: the resumed end
        # (the end the request resumed from).
        gc_end = int(header.get("gc_end", 0))
        if 0 < gc_end < end:
            older = self.units.get(path[(gc_end - 1) * HASH_DIGEST_BYTES : gc_end * HASH_DIGEST_BYTES])
            if older is not None and older.end == gc_end:
                self._forget(older)
        unit = EndpointUnit(
            end=end,
            path=path,
            pages=[(int(g), int(b)) for g, blocks in header["unit"].items() for b in blocks if 0 <= int(b) < end],
            commit=[(int(g), int(b)) for g, b in header["commit"].items() if 0 <= int(b) < end],
            clean=bool(header["clean"]),
            fork=bool(header.get("fork", False)),
        )
        existing = self.units.get(unit.uid)
        if existing is not None and existing.fork and not unit.fork:
            # A prompt end where a fork snapshot is retained: the same window, plus the end's rewind tail. Index the
            # end in its place, so its tail pages are the unit's too.
            self._forget(existing)
            existing = None
        if existing is not None:
            existing.clean = existing.clean or unit.clean
            self._push(existing)
            return existing
        for block in range(end):
            h = unit.hash_at(block)
            self.block_refs[h] = self.block_refs.get(h, 0) + 1
        for group, block in unit.pages:
            page = (group, unit.hash_at(block))
            self.page_refs[page] = self.page_refs.get(page, 0) + 1
        self.units[unit.uid] = unit
        if self.is_small(unit):
            self.small_added += 1
            self.small_retained += 1
        if unit.fork:
            self.fork_added += 1
            self.fork_retained += 1
        # Ends on this path that are still retained were just used as its prefix: re-age them first, so that among a
        # conversation's ends of one time the older (shallower) one goes before the new one.
        for block in range(end - 1):
            ancestor = self.units.get(unit.hash_at(block))
            if ancestor is not None and ancestor.end == block + 1:
                self._push(ancestor)
        self._push(unit)
        return unit

    def keys_of(self, unit: EndpointUnit) -> Set[str]:
        """Every key the unit's end needs: its path in each full-attention group and its sliding-window pages."""
        keys = {self.key(g, unit.hash_at(b)) for b in range(unit.end) for g in self.global_groups}
        keys.update(self.key(g, unit.hash_at(b)) for g, b in unit.pages)
        return keys

    def _forget(self, unit: EndpointUnit) -> None:
        """Drop a unit from the index, releasing its references (removes nothing from the pool)."""
        if self.units.pop(unit.uid, None) is None:
            return
        if self.is_small(unit):
            self.small_retained -= 1
        if unit.fork:
            self.fork_retained -= 1
        for block in range(unit.end):
            h = unit.hash_at(block)
            refs = self.block_refs.get(h, 0) - 1
            if refs > 0:
                self.block_refs[h] = refs
            else:
                self.block_refs.pop(h, None)
        for group, block in unit.pages:
            page = (group, unit.hash_at(block))
            refs = self.page_refs.get(page, 0) - 1
            if refs > 0:
                self.page_refs[page] = refs
            else:
                self.page_refs.pop(page, None)

    # ---- eviction ----

    def next_victim(self) -> Optional[EndpointUnit]:
        """The lowest-priority retained unit, taken off the order (put it back with `keep`)."""
        while self._heap:
            _, version, uid = heapq.heappop(self._heap)
            unit = self.units.get(uid)
            if unit is not None and unit.version == version:
                return unit
        return None

    def keep(self, units: Iterable[EndpointUnit]) -> None:
        """Return units whose commit was refused (in use) to the order, unchanged."""
        for unit in units:
            heapq.heappush(self._heap, (unit.priority, unit.version, unit.uid))

    def removal(self, unit: EndpointUnit) -> Removal:
        """The keys only this unit holds, commit page(s) first. Shared pages and blocks are not touched."""
        key_bytes: Dict[str, int] = {}
        exclusive_pages = [
            (g, b) for g, b in unit.pages if self.page_refs.get((g, unit.hash_at(b)), 0) <= 1
        ]
        commit_pages = [p for p in unit.commit if p in exclusive_pages]
        if not commit_pages and exclusive_pages:
            # The common window page is shared with another retained end: commit on the highest page only this
            # unit holds, so a lookup that needs it still blocks the removal.
            per_group: Dict[int, int] = {}
            for g, b in exclusive_pages:
                per_group[g] = max(per_group.get(g, -1), b)
            commit_pages = sorted(per_group.items())
        commit_keys = []
        for g, b in commit_pages:
            k = self.key(g, unit.hash_at(b))
            commit_keys.append(k)
            key_bytes[k] = self.bytes_per_page[g]
        rest = []
        for g, b in exclusive_pages:
            if (g, b) in commit_pages:
                continue
            k = self.key(g, unit.hash_at(b))
            rest.append(k)
            key_bytes[k] = self.bytes_per_page[g]
        self._fa_suffix(unit, rest, key_bytes)
        return Removal(unit, commit_keys, rest, key_bytes)

    def _fa_suffix(self, unit: EndpointUnit, rest: List[str], key_bytes: Dict[str, int]) -> None:
        """Full-attention blocks: the suffix of the path no other retained end shares (references only fall along a
        path, since every end that holds block i holds all blocks before it)."""
        block = unit.end - 1
        while block >= 0 and self.block_refs.get(unit.hash_at(block), 0) <= 1:
            for g in self.global_groups:
                k = self.key(g, unit.hash_at(block))
                rest.append(k)
                key_bytes[k] = self.bytes_per_page[g]
            block -= 1

    def fa_removal(self, unit: EndpointUnit) -> Removal:
        """Demotion: only the full-attention blocks no other retained end shares; no window page, no commit."""
        rest: List[str] = []
        key_bytes: Dict[str, int] = {}
        self._fa_suffix(unit, rest, key_bytes)
        return Removal(unit, [], rest, key_bytes)

    def evicted(self, unit: EndpointUnit) -> None:
        self._forget(unit)

    def __len__(self) -> int:
        return len(self.units)


# ---------------------------------------------------------------------------------------------------------------
# rank side


class EndpointPublisher:
    """`MooncakeStoreConnectorWorker.endpoint_publisher`: sends a request's saved prompt end to the pool evictor.

    Called on a save thread (any of them) once all of the request's saves have landed; `clean` is False when one of
    its save items did not store every page. Never blocks: a message the socket cannot queue is dropped and counted.
    """

    def __init__(self, worker, address: str):
        import zmq

        self._worker = worker
        self._lock = threading.Lock()
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUSH)
        self._socket.setsockopt(zmq.SNDHWM, PUBLISH_HWM)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(f"tcp://{address}")
        self._again = zmq.Again
        self._noblock = zmq.NOBLOCK
        self.address = address
        self.sent = 0
        self.dropped = 0
        #: Demotions sent and blocks undemoted (L1-exclusive; dropped messages count in `dropped`).
        self.demoted = 0
        self.undemoted = 0
        #: Seconds spent inside publish calls (a bound on the GIL time the evictor costs a save thread).
        self.busy_s = 0.0
        self.max_call_s = 0.0
        self._next_report = time.monotonic() + STATS_PERIOD_S

    @staticmethod
    def from_env(worker) -> Optional["EndpointPublisher"]:
        """The publisher EVICTOR_ENV asks for (host:port, file:<path> or env:<NAME>), or None when it is unset."""
        value = os.environ.get(EVICTOR_ENV, "").strip()
        if not value:
            return None
        address = _resolve_indirect_address(value)
        publisher = EndpointPublisher(worker, address)
        _note(f"mooncake-store rank {worker._rank}: publishing saved prompt ends to the pool evictor at {address}")
        return publisher

    def __call__(self, endpoint, clean: bool) -> None:
        start = time.perf_counter()
        worker = self._worker
        end = int(endpoint.end_block)
        hashes = endpoint.chain.hashes
        if end <= 0 or len(hashes) < end:
            return
        tokens = worker._addressing.tokens_per_block
        commit = {}
        for group, blocks in endpoint.unit_blocks.items():
            sinks = worker.sink_blocks(group)
            _, window_from = worker.stale_blocks(group, end * tokens)
            commit[group] = commit_block(end, blocks, sinks, max(int(window_from), sinks))
        frames = endpoint_message(
            end_block=end,
            resume_block=endpoint.resume_block,
            hashes=hashes,
            unit_blocks=endpoint.unit_blocks,
            commit=commit,
            namespaces={g: ns.prefix for g, ns in worker._namespaces.items()},
            bytes_per_page={g: ns.bytes_per_page for g, ns in worker._namespaces.items()},
            window_groups=worker.windowed_group_ids,
            tokens_per_block=tokens,
            clean=clean,
            # A pass that did not store every page withholds its GC removals (the worker's H2 rule), so the older end
            # stays in the pool and in the index (review 4).
            gc_end=int(getattr(endpoint, "gc_end", 0)) if worker._endpoint_gc and clean else 0,
            rank=worker._rank,
            fork=bool(getattr(endpoint, "fork", False)),
        )
        with self._lock:
            try:
                self._socket.send_multipart(frames, flags=self._noblock)
                self.sent += 1
            except self._again:
                self.dropped += 1
            took = time.perf_counter() - start
            self.busy_s += took
            self.max_call_s = max(self.max_call_s, took)
            now = time.monotonic()
            if now >= self._next_report:
                self._next_report = now + STATS_PERIOD_S
                _note(
                    f"mooncake-store rank {worker._rank} evictor publisher: sent {self.sent}, dropped {self.dropped}, "
                    f"{self.busy_s * 1e3:.1f} ms in publish calls (max {self.max_call_s * 1e3:.2f} ms)"
                    + (f", demotions sent {self.demoted}" if self.demoted else "")
                )

    def demote(self, end_hash: bytes, blocks: int, reply: Optional[str] = None,
               residual_s: Optional[float] = None) -> None:
        """L1-exclusive: an asynchronous load brought every full-attention block of the stored end `end_hash` names
        into this rank's KV cache. Called on a loader thread; never blocks (a message the socket cannot queue is
        dropped and counted)."""
        frames = demote_message(end_hash=end_hash, blocks=blocks, rank=self._worker._rank, reply=reply,
                                kind="ctx_l1" if reply is not None else None, residual_s=residual_s)
        if self._send(frames):
            self.demoted += 1

    def undemote(self, hashes: bytes) -> None:
        """L1-exclusive: blocks this rank evicted without writing them back (their demoted store copies must stay).
        One message for a whole batch of 16-byte chain hashes."""
        if hashes and self._send(undemote_message(rank=self._worker._rank, hashes=hashes)):
            self.undemoted += len(hashes) // 16

    def _send(self, frames: List[bytes]) -> bool:
        with self._lock:
            try:
                self._socket.send_multipart(frames, flags=self._noblock)
                return True
            except self._again:
                self.dropped += 1
                return False

    def close(self) -> None:
        with self._lock:
            self._socket.close(linger=0)
            self._context.term()


# ---------------------------------------------------------------------------------------------------------------
# pool side


def read_pool_fill(metrics_url: str, timeout: float = 5.0) -> Tuple[int, int]:
    """(allocated bytes, capacity bytes) from the master's Prometheus metrics."""
    with urllib.request.urlopen(metrics_url, timeout=timeout) as response:  # nosec B310 - operator-given URL
        text = response.read().decode()
    totals = {"master_allocated_bytes": 0, "master_total_capacity_bytes": 0}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in totals:
            totals[name] += int(float(line.rsplit(" ", 1)[1]))
    return totals["master_allocated_bytes"], totals["master_total_capacity_bytes"]


class PoolEvictor:
    """Keeps the pool's fill under --high by removing whole endpoint units, least recently used first.

    `remove(keys)` is the store's `batch_remove(keys, force=False)`; `fill()` returns (allocated, capacity) bytes.
    """

    def __init__(
        self,
        remove: Callable[[List[str]], List[int]],
        fill: Callable[[], Tuple[int, int]],
        *,
        high: float = 0.97,
        low: float = 0.96,
        max_units_per_pass: int = 1024,
        clock: Callable[[], float] = time.monotonic,
        demote_small_tokens: int = 0,
        demote_small_s: float = 300.0,
    ):
        if not 0.0 < low < high <= 1.0:
            raise ValueError(f"need 0 < low < high <= 1, got low={low} high={high}")
        if demote_small_tokens < 0 or demote_small_s < 0:
            raise ValueError(f"need demote_small_tokens >= 0 and demote_small_s >= 0, got {demote_small_tokens} / "
                             f"{demote_small_s}")
        self._remove = remove
        self._fill = fill
        self.high, self.low = high, low
        self.max_units_per_pass = max_units_per_pass
        self._clock = clock
        self.index = UnitIndex(clock, demote_small_tokens=demote_small_tokens,
                               demote_small_s=demote_small_s if demote_small_tokens else 0.0)
        self.small_engaged = False
        #: Keys of evicted units a lookup still leased: key -> (retry at, tries).
        self.garbage: Dict[str, Tuple[float, int]] = {}
        self.stats = {
            "received": 0, "malformed": 0, "units_evicted": 0, "refused_in_use": 0, "removed_keys": 0,
            "removed_bytes": 0, "leased_keys": 0, "gone_keys": 0, "garbage_removed": 0, "garbage_given_up": 0,
            "passes": 0, "errors": 0,
            "demote_received": 0, "demote_unknown": 0, "demote_queued": 0, "demoted_units": 0, "demoted_keys": 0,
            "demoted_bytes": 0, "demote_leased": 0, "demote_gone": 0, "undemoted": 0, "kept_skipped": 0,
            "feedback_blocks": 0,
        }
        self.engaged = False
        #: Demoted ends (L1-exclusive), oldest first: their exclusive full-attention blocks go first under pressure.
        #: Demoted ends: uid -> (feedback address or None, expiry of the other copy). Removed longest-lived first.
        self.demoted: Dict[bytes, Tuple[Optional[str], float]] = {}
        self._demote_heap: List[Tuple[float, int, bytes]] = []
        self._demote_seq = 0
        #: Chain hashes of blocks a holding rank evicted without writing back (UNDEMOTE): never removed by demotion.
        self.kept: "OrderedDict[bytes, float]" = OrderedDict()
        #: Per feedback address, the chain hashes this pass removed by demotion (`take_feedback`).
        self.feedback: Dict[str, List[bytes]] = {}
        self.demote_engaged = False

    def receive(self, header: dict, path: bytes) -> None:
        self.stats["received"] += 1
        try:
            unit = self.index.add(header, path)
        except (KeyError, ValueError, IndexError) as exc:
            self.stats["malformed"] += 1
            logger.warning(f"mooncake-store evictor: dropped a malformed endpoint message: {exc}")
            return
        if unit is None:
            self.stats["malformed"] += 1
            return
        if not self.small_engaged and self.index.small_added:
            self.small_engaged = True
            _note(
                f"mooncake-store evictor small-unit demotion engaged: first end under {self.index.demote_small_tokens} "
                f"tokens indexed (end block {unit.end}), ordered {self.index.demote_small_s:g} s older"
            )
        if self.garbage:
            # A save stored (or found) these keys again for a retained end: they are no longer garbage.
            for key in self.index.keys_of(unit) & self.garbage.keys():
                self.garbage.pop(key, None)

    def demote(self, header: dict) -> None:
        """Queue the end a demotion names (a retained, clean unit at least `blocks` deep); anything else is ignored."""
        self.stats["demote_received"] += 1
        try:
            uid = bytes.fromhex(header["uid"])
            blocks = int(header.get("blocks", 0))
        except (KeyError, ValueError, TypeError):
            self.stats["malformed"] += 1
            return
        unit = self.index.units.get(uid)
        if unit is None or not unit.clean or unit.end < blocks:
            self.stats["demote_unknown"] += 1
            return
        if uid in self.demoted:
            return
        if len(self.demoted) >= DEMOTE_QUEUE_CAP:
            self.demoted.pop(next(iter(self.demoted)))
        expiry = self._clock() + max(0.0, float(header.get("residual_s") or 0.0))
        reply = header.get("reply")
        self.demoted[uid] = (str(reply) if reply else None, expiry)
        self._demote_seq += 1
        heapq.heappush(self._demote_heap, (-expiry, -self._demote_seq, uid))
        self.stats["demote_queued"] += 1
        if not self.demote_engaged:
            self.demote_engaged = True
            _note(
                f"mooncake-store evictor demotion engaged: first end promoted into a rank's KV cache (end block "
                f"{unit.end}, rank {header.get('rank')}); its unshared full-attention blocks go first under pressure"
            )

    def undemote(self, header: dict, blob: bytes) -> None:
        """A holding rank evicted these blocks without writing them back: their store copies are the only ones."""
        now = self._clock()
        kept = self.kept
        for start in range(0, len(blob) - len(blob) % 16, 16):
            block = blob[start:start + 16]
            kept[block] = now + KEEP_S
            kept.move_to_end(block)
            self.stats["undemoted"] += 1
        while kept and (len(kept) > KEEP_CAP or next(iter(kept.values())) < now):
            kept.popitem(last=False)

    def take_feedback(self) -> Dict[str, bytes]:
        """Per feedback address, the chain hashes removed by demotion since the last call (one FEEDBACK frame each)."""
        out = {reply: b"".join(hashes) for reply, hashes in self.feedback.items() if hashes}
        self.feedback = {}
        return out

    def _next_demoted(self) -> Optional[Tuple[bytes, Optional[str]]]:
        """The demoted end whose other copy is expected to live longest (the newest among equals)."""
        while self._demote_heap:
            _, _, uid = heapq.heappop(self._demote_heap)
            entry = self.demoted.pop(uid, None)
            if entry is not None:
                return uid, entry[0]
        self.demoted.clear()
        return None

    def _evict_demoted(self, need: int) -> int:
        """Remove demoted ends' unshared full-attention blocks, the end whose other copy is expected to live longest
        first (ELSEWHERE_CLASSES), until `need` bytes are freed; blocks a holding rank asked to keep (UNDEMOTE) stay.
        The removed blocks' chain hashes go back to the holding rank as feedback: it writes them back when it evicts
        them.

        No commit page and no garbage retry: a key a load still leases stays (the end is in use), and a block a rank
        pre-saves again later is the store's copy of a cold block, which a retry must not take.
        """
        freed = 0
        kept = self.kept
        while self.demoted and freed < need:
            picked = self._next_demoted()
            if picked is None:
                break
            uid, reply = picked
            unit = self.index.units.get(uid)
            if unit is None:
                continue
            plan = self.index.fa_removal(unit)
            keys = []
            for key in plan.rest_keys:
                if kept and bytes.fromhex(key.rsplit("/", 1)[-1]) in kept:
                    self.stats["kept_skipped"] += 1
                else:
                    keys.append(key)
            for key, rc in zip(keys, self._remove_keys(keys)):
                if rc == 0:
                    freed += plan.key_bytes[key]
                    self.stats["demoted_keys"] += 1
                    self.stats["demoted_bytes"] += plan.key_bytes[key]
                    if reply is not None:
                        self.feedback.setdefault(reply, []).append(bytes.fromhex(key.rsplit("/", 1)[-1]))
                        self.stats["feedback_blocks"] += 1
                elif rc in IN_USE:
                    self.stats["demote_leased"] += 1
                else:
                    self.stats["demote_gone"] += 1
            self.stats["demoted_units"] += 1
        return freed

    def _remove_keys(self, keys: List[str]) -> List[int]:
        if not keys:
            return []
        try:
            return [int(rc) for rc in self._remove(keys)]
        except Exception as exc:  # noqa: BLE001 - a failed RPC removes nothing; the next pass retries
            self.stats["errors"] += 1
            logger.warning(f"mooncake-store evictor: batch_remove failed: {type(exc).__name__}: {exc}")
            return [OBJECT_HAS_LEASE] * len(keys)

    def _retry_garbage(self, now: float) -> None:
        due = [k for k, (at, _) in self.garbage.items() if at <= now]
        for key, rc in zip(due, self._remove_keys(due)):
            at, tries = self.garbage.pop(key)
            if rc == 0:
                self.stats["garbage_removed"] += 1
            elif rc in IN_USE and tries + 1 < GARBAGE_MAX_TRIES:
                self.garbage[key] = (now + GARBAGE_RETRY_S, tries + 1)
            elif rc in IN_USE:
                self.stats["garbage_given_up"] += 1

    def evict_unit(self, unit: EndpointUnit, now: float) -> Optional[int]:
        """Evict one unit, commit first. Returns the bytes freed, or None if it is in use (nothing removed)."""
        done = self._remove_unit(unit, now)
        if done is None:
            return None
        freed, plan = done
        self.stats["units_evicted"] += 1
        self.stats["removed_bytes"] += freed
        if not self.engaged:
            self.engaged = True
            _note(
                f"mooncake-store evictor engaged: first unit evicted (end block {unit.end}, "
                f"{len(plan.commit_keys)} commit + {len(plan.rest_keys)} keys, {freed / (1 << 20):.1f} MiB freed)"
            )
        return freed

    def _remove_unit(self, unit: EndpointUnit, now: float) -> Optional[Tuple[int, Removal]]:
        """Remove the keys only `unit` holds, commit first, and drop it from the index: (bytes freed, the plan), or None
        if its commit is in use (nothing removed). Keys a lookup still leases after the commit are retried as garbage."""
        plan = self.index.removal(unit)
        if plan.commit_keys:
            answers = self._remove_keys(plan.commit_keys)
            if all(rc in IN_USE for rc in answers):
                return None
            results = list(zip(plan.commit_keys, answers))
        else:
            results = []
        # Committed (or nothing of the unit is exclusive): the rest is unreachable for new lookups.
        results += list(zip(plan.rest_keys, self._remove_keys(plan.rest_keys)))
        freed = 0
        for key, rc in results:
            if rc == 0:
                freed += plan.key_bytes[key]
                self.stats["removed_keys"] += 1
            elif rc in IN_USE:
                self.stats["leased_keys"] += 1
                self.garbage[key] = (now + GARBAGE_RETRY_S, 0)
            else:
                self.stats["gone_keys"] += 1
        self.index.evicted(unit)
        return freed, plan

    def run_pass(self) -> int:
        """One eviction pass. Returns the bytes freed."""
        now = self._clock()
        self.stats["passes"] += 1
        self._retry_garbage(now)
        allocated, capacity = self._fill()
        if capacity <= 0 or allocated <= self.high * capacity:
            return 0
        need = allocated - self.low * capacity
        freed, in_use = self._evict_demoted(need), []
        for _ in range(self.max_units_per_pass):
            if freed >= need:
                break
            unit = self.index.next_victim()
            if unit is None:
                break
            got = self.evict_unit(unit, now)
            if got is None:
                self.stats["refused_in_use"] += 1
                in_use.append(unit)
            else:
                freed += got
        self.index.keep(in_use)
        return freed

    def index_report(self, allocated: int, capacity: int) -> str:
        """The index accounting line (read-only; no eviction decision reads it): full-attention blocks and sliding-window
        pages the index holds, each shared block / page counted once (block_refs / page_refs are keyed by content),
        against the master's allocated bytes, so unindexed = allocated - fa_bytes - window_bytes - garbage."""
        index = self.index
        fa_blocks = len(index.block_refs)
        fa_page_bytes = sum(index.bytes_per_page.get(g, 0) for g in index.global_groups)
        window_bytes = sum(index.bytes_per_page.get(g, 0) for g, _ in index.page_refs)
        unclean = sum(1 for unit in index.units.values() if not unit.clean)
        return (
            f"mooncake-store evictor index: fa_blocks={fa_blocks} fa_keys={fa_blocks * len(index.global_groups)} "
            f"fa_bytes={fa_blocks * fa_page_bytes} window_pages={len(index.page_refs)} window_bytes={window_bytes} "
            f"units={len(index)} unclean_units={unclean} garbage_keys={len(self.garbage)} "
            f"allocated={int(allocated)} capacity={int(capacity)}"
            + (f" fork_units={index.fork_retained} fork_added={index.fork_added}" if index.fork_added else "")
            + f" t={time.time():.3f}"
        )

    def report(self, allocated: int, capacity: int) -> str:
        s = self.stats
        return (
            f"mooncake-store evictor: fill {allocated / max(1, capacity):.3f} of {capacity / (1 << 40):.2f} TiB; "
            f"units retained {len(self.index)}, evicted {s['units_evicted']} ({s['removed_bytes'] / (1 << 30):.1f} GiB, "
            f"{s['removed_keys']} keys), refused in use {s['refused_in_use']}, leased keys {s['leased_keys']}, "
            f"gone {s['gone_keys']}, garbage {len(self.garbage)} (removed {s['garbage_removed']}, given up "
            f"{s['garbage_given_up']}); received {s['received']} (malformed {s['malformed']}), errors {s['errors']}; "
            f"evictor max RSS {_max_rss_gib():.2f} GiB"
            + (
                f"; small-unit demotion < {self.index.demote_small_tokens} tok by {self.index.demote_small_s:g} s: "
                f"{self.index.small_added} small ends indexed, {self.index.small_retained} retained"
                if self.index.demote_small_tokens else ""
            )
            + (
                f"; L1 demotions received {s['demote_received']} (unknown {s['demote_unknown']}, queued "
                f"{s['demote_queued']}, pending {len(self.demoted)}): {s['demoted_units']} ends, "
                f"{s['demoted_bytes'] / (1 << 30):.1f} GiB ({s['demoted_keys']} keys) removed, leased "
                f"{s['demote_leased']}, gone {s['demote_gone']}"
                if s["demote_received"] else ""
            )
        )


def serve(evictor: PoolEvictor, bind: str, *, interval: float, stop: Optional[threading.Event] = None,
          address_file: Optional[str] = None, fill: Optional[Callable[[], Tuple[int, int]]] = None) -> None:
    """Take endpoint messages and run an eviction pass every `interval` seconds until `stop` is set."""
    import zmq

    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.setsockopt(zmq.RCVHWM, 0)
    pull.setsockopt(zmq.LINGER, 0)
    base, _, port = bind.rpartition(":")
    if int(port) == 0:
        port = pull.bind_to_random_port(base)
    else:
        pull.bind(bind)
        port = int(port)
    if address_file:
        host = local_address()
        tmp = f"{address_file}.tmp"
        with open(tmp, "w") as handle:
            handle.write(f"{host}:{port} {os.environ.get('SLURM_JOB_ID', '')}\n")
        os.replace(tmp, address_file)
    _note(
        f"mooncake-store evictor started: listening on port {port}, high {evictor.high}, low {evictor.low}, "
        f"pass every {interval:g}s, removes with force=False only"
        + (f", small-unit demotion: ends under {evictor.index.demote_small_tokens} tokens ordered "
           f"{evictor.index.demote_small_s:g} s older" if evictor.index.demote_small_tokens else "")
    )
    poller = zmq.Poller()
    poller.register(pull, zmq.POLLIN)
    #: Feedback sockets, one per holding rank's address (a DEMOTE's "reply").
    replies: Dict[str, object] = {}
    next_pass = time.monotonic() + interval
    next_report = time.monotonic() + STATS_PERIOD_S
    next_index = time.monotonic() + INDEX_PERIOD_S
    try:
        while stop is None or not stop.is_set():
            timeout_ms = max(0, int((next_pass - time.monotonic()) * 1e3))
            if poller.poll(timeout_ms):
                while True:
                    try:
                        frames = pull.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if len(frames) != 3 or frames[0] not in (MAGIC, DEMOTE_MAGIC, UNDEMOTE_MAGIC):
                        evictor.stats["malformed"] += 1
                        continue
                    if frames[0] == DEMOTE_MAGIC:
                        evictor.demote(json.loads(frames[1]))
                        continue
                    if frames[0] == UNDEMOTE_MAGIC:
                        evictor.undemote(json.loads(frames[1]), frames[2])
                        continue
                    evictor.receive(json.loads(frames[1]), frames[2])
            now = time.monotonic()
            if now >= next_pass:
                next_pass = now + interval
                try:
                    evictor.run_pass()
                except Exception as exc:  # noqa: BLE001 - the master's watermark is the backstop meanwhile
                    evictor.stats["errors"] += 1
                    logger.warning(f"mooncake-store evictor: pass failed: {type(exc).__name__}: {exc}")
                for reply, hashes in evictor.take_feedback().items():
                    sender = replies.get(reply)
                    if sender is None:
                        sender = replies[reply] = context.socket(zmq.PUSH)
                        sender.setsockopt(zmq.SNDHWM, PUBLISH_HWM)
                        sender.setsockopt(zmq.LINGER, 0)
                        sender.connect(reply)
                    try:
                        sender.send_multipart(feedback_message(hashes), flags=zmq.NOBLOCK)
                    except zmq.Again:
                        evictor.stats["errors"] += 1
            if now >= next_report and fill is not None:
                next_report = now + STATS_PERIOD_S
                try:
                    filled = fill()
                    _note(evictor.report(*filled))
                    if now >= next_index:
                        next_index = now + INDEX_PERIOD_S
                        _note(evictor.index_report(*filled))
                except Exception:  # noqa: BLE001 - a report is diagnostics only
                    pass
    finally:
        for sender in replies.values():
            sender.close(linger=0)
        pull.close(linger=0)
        context.term()


def main(argv: Optional[Sequence[str]] = None) -> None:
    from .config import CONFIG_PATH_ENV, MooncakeStoreConnectorConfig
    from .worker import _open_store

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--bind", default="tcp://0.0.0.0:0", help="ZMQ PULL endpoint (port 0: any free port)")
    parser.add_argument("--address-file", help="write '<host>:<port> <job>' here once listening (EVICTOR_ENV file:)")
    parser.add_argument("--metrics", required=True, help="the master's metrics URL, e.g. http://host:8702/metrics")
    parser.add_argument("--config", default=os.environ.get(CONFIG_PATH_ENV), help="Mooncake JSON config of the pool")
    parser.add_argument("--high", type=float, default=0.97)
    parser.add_argument("--low", type=float, default=0.96)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--demote-small-tokens", type=int, default=0,
                        help="order prompt ends shallower than this many tokens --demote-small-s older (0: off)")
    parser.add_argument("--demote-small-s", type=float, default=300.0)
    parser.add_argument("--capacity-cap-gib", type=float, default=0.0,
                        help="treat the pool as at most this many GiB: --high / --low apply to min(the master's capacity, "
                             "this), so the pool a run uses does not depend on how much host memory its nodes could lend "
                             "(0: off, the master's capacity). HBM lent by ctx ranks "
                             "(TRTLLM_MOONCAKE_STORE_LEND_HBM) is mounted as more pool segments, so a cap sized for "
                             "host memory alone keeps the pool at its host size: add the lent HBM (e.g. 32 ranks x "
                             "TRTLLM_MOONCAKE_STORE_LEND_HBM_GIB)")
    args = parser.parse_args(argv)
    if not args.config:
        parser.error(f"--config or {CONFIG_PATH_ENV} is required")
    import dataclasses

    config = MooncakeStoreConnectorConfig.from_file(args.config)
    # A client that lends nothing: it only ever removes keys.
    # Lends nothing and only removes keys: no segment, and a token transfer buffer instead of the arm's (1 GiB, pinned
    # for RDMA) -- the evictor runs on the ctx head node, whose host memory is the binding budget (ROUND3 4.1, review 1).
    store, _ = _open_store(dataclasses.replace(config, global_segment_size=0, local_buffer_size=EVICTOR_LOCAL_BUFFER))

    def remove(keys: List[str]) -> List[int]:
        return store.batch_remove(keys, False)

    cap_bytes = int(args.capacity_cap_gib * (1 << 30))
    cap_state = {"logged_gib": -1}

    def fill() -> Tuple[int, int]:
        allocated, capacity = read_pool_fill(args.metrics)
        if cap_bytes > 0 and capacity > 0:
            if abs(capacity / (1 << 30) - cap_state["logged_gib"]) >= 10:  # segments mount one by one
                cap_state["logged_gib"] = capacity / (1 << 30)
                _note(f"mooncake-store evictor: --capacity-cap-gib {args.capacity_cap_gib:.0f}: pool capacity "
                      f"{capacity / (1 << 30):.0f} GiB -> watermarks apply to {min(capacity, cap_bytes) / (1 << 30):.0f} GiB"
                      f"{' (the cap does NOT bind)' if capacity <= cap_bytes else ''}")
            capacity = min(capacity, cap_bytes)
        return allocated, capacity

    evictor = PoolEvictor(remove, fill, high=args.high, low=args.low, demote_small_tokens=args.demote_small_tokens,
                          demote_small_s=args.demote_small_s)
    try:
        serve(evictor, args.bind, interval=args.interval, address_file=args.address_file, fill=fill)
    finally:
        store.close()


if __name__ == "__main__":
    main()
