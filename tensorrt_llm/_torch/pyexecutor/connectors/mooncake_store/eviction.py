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
  +150 GiB of pool. With --demote-small-ratio R the lead is R x the measured median LRU eviction age instead
  (lru_rules.py): a fixed 300 s lead with a horizon under 300 s sends every small end first, the moment it is saved.
* Decode-end refresh (lru_rules.py; TRTLLM_MOONCAKE_STORE_DECODE_END_REFRESH on the context ranks and the frontend):
  an endpoint carries its request id, and when that request's generation response has finished the frontend names
  it (REFRESH_MAGIC); the end and the retained ends on its path are re-aged then, as by a save of the end.
* In-flight holds (inflight.py; TRTLLM_MOONCAKE_STORE_INFLIGHT_HOLD on the context ranks, --inflight-holds here): a
  request sends its prompt path at its lookup (HOLD_MAGIC) and the hold ends when its endpoint arrives. Counted
  always (the chain-break counters); with --inflight-holds protect no held full-attention block is removed, so an
  end evicted while a request that relies on its blocks is in flight no longer leaves that request's end over holes.
* Every remove is `batch_remove(keys, force=False)`. There is no force path:
  a leased (read in flight) or incomplete (put in flight) key is never removed.
* Demotion (L1-exclusive, l1_exclusive.py): a rank whose asynchronous load brought every full-attention block of a
  stored prompt end into its KV cache sends that end's uid; when the pool needs room, the full-attention blocks no
  other retained end shares go first, before any unit is evicted. Window pages are never demoted, and a demoted end
  stays indexed (its blocks come back when that rank pre-saves them).

* Leases (gen relay, gen_relay.py; off unless a context rank sends them): a context-only request handed to a
  generation server leaves a copy of its prompt KV in that server's HBM for the whole decode. Its endpoint message
  then carries "lease": {"id": the disaggregated request id, "from": the first leasable block}. While the lease is
  live, the request's session-unique full-attention blocks [from, end) -- held by no retained end other than its own
  and its ancestors on the same path -- are the FIRST bytes the evictor removes under pressure (oldest lease first:
  decode times are heavy-tailed, so the oldest live lease has the longest expected remaining decode, the most
  capacity-seconds per relayed byte), within an optional relay budget (--lease-budget-gibps). At completion the
  generation rank asks which blocks went (`release`, a request/reply on --relay-bind), copies exactly those from its
  pages and puts them back (`landed`). Nothing is removed below the watermark, so relay traffic follows eviction
  pressure. A lease the generation side never releases (restart, error) expires after --lease-ttl-s; if blocks were
  removed its unit is marked unclean (evicted first), since its chain has holes.

* Checksum receipts (worker.RECEIPTS_ENV, used only with this evictor): every page a saving rank puts has an 8-byte
  receipt "<page key>#c<fold>" whose name carries the page's checksum, hard-pinned by the saver. The saver sends
  RECEIPT_MAGIC messages with (layer group, block hash, fold) of every receipt that landed, and whether its page was
  stored; the evictor keeps them per page (`PoolEvictor.receipts`). A receipt's name is shared by every writer of the
  same bytes under the same key, so the evictor never removes one while its page may be stored or about to be:
    - a page becomes a candidate when it is known absent: a removal of it answered success or "not found" (every
      removal path: LRU units, garbage retries, demotions, leases, the sweep of windows a save's endpoint GC retired
      -- --receipt-sweep-s after the save), its saver said its put failed, or the slow scan of the table
      (--receipt-scan-s per round) found it gone (the master evicted it, a load removed it);
    - --receipt-grace-s (60 s) later the page is probed: present again -> it keeps its receipts; still absent -> the
      receipts are removed, and the page is probed once more right after: if it reappeared in between (a saver put it
      again with the same bytes, whose receipt put found the old name and did nothing), the receipts are put back
      (hard-pinned). The saver also checks its receipts once after each page batch and puts back any that went
      missing, which covers a page that lands after that last probe.
  A receipt whose removal is refused (a load checked it within the lease) is tried again later, by the same rules.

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
import itertools
import json
import os
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from tensorrt_llm.logger import logger

from .config import _resolve_indirect_address, local_address
from .inflight import DEFAULT_HOLD_TTL_S, HOLD_MAGIC, HOLD_MODES, InflightHolds, hold_message, release_message
from .keys import HASH_DIGEST_BYTES
from .lru_rules import REFRESH_MAGIC, DecodeEndRefresh, EvictionAges
from .scheduler import EVICTOR_ENV

def _note(message: str) -> None:
    """Lifecycle lines (start, first eviction, 30 s counters). Logged at WARNING like the connector's own
    registration line, so they show at a deployment's usual log level (TLLM_LOG_LEVEL may pin it)."""
    logger.warning(message)


__all__ = [
    "EndpointPublisher",
    "LeaseBook",
    "PoolEvictor",
    "UnitIndex",
    "commit_block",
    "demote_message",
    "endpoint_message",
    "feedback_message",
    "parse_receipts",
    "receipts_message",
    "undemote_message",
]

#: Message tag; bumped with any change to the message layout.
MAGIC = b"mooncake-store-evict/2"
#: Demotion message tag (L1-exclusive): frames [tag, JSON header {uid, blocks, rank[, reply, class, residual_s]}, b""].
#: `reply`: where the holding rank takes feedback (FEEDBACK_MAGIC); `class`: what holds the other copy ("ctx_l1": a
#: context rank's KV cache); `residual_s`: that copy's expected remaining life. Older evictors ignore the extra fields.
DEMOTE_MAGIC = b"mooncake-store-demote/1"
#: Gen relay (gen_relay.py) request/reply tag on the --relay-bind ROUTER socket: frames [b"", tag, JSON header(, blob)].
RELAY_MAGIC = b"mooncake-store-relay/1"
#: Released lease ids remembered, so a grant that arrives after its release (a decode shorter than the save) is ignored.
LEASE_TOMBSTONES = 65536
#: Seconds a lease whose block removal was refused (a lookup is reading it) waits before the next removal attempt.
LEASE_RETRY_S = 2.0
#: Seconds after its grant before a lease is first swept: the master's read lease (--default_kv_lease_ttl, 10 s in the
#: recipes) that the context rank's own lookup and save probes put on the request's blocks must have lapsed, or every
#: removal is refused (functional job 1982223). Set equal to the master's lease TTL.
DEFAULT_LEASE_MIN_AGE_S = 10.0
#: The holding rank evicted blocks it was told were demoted without writing them back: their store copies must stay.
#: Frames [tag, JSON header {rank, n}, the blocks' 16-byte chain hashes concatenated].
UNDEMOTE_MAGIC = b"mooncake-store-undemote/1"
#: Evictor -> holding rank, once per pass and reply address: the demoted blocks whose store copies it removed (the rank
#: then writes them back when it evicts them). Frames [tag, JSON header {n}, 16-byte chain hashes concatenated].
FEEDBACK_MAGIC = b"mooncake-store-demoted/1"
#: Checksum receipts a saving rank put (worker.RECEIPTS_ENV): frames [tag, JSON header {n, rank, ns: {group: key
#: prefix}, stored: whether the pages were stored (false: their put failed)}, n records of RECEIPT_RECORD bytes: layer
#: group (u8), 16-byte chain hash, fold (u64 little endian)].
RECEIPT_MAGIC = b"mooncake-store-receipts/1"
RECEIPT_RECORD = 1 + HASH_DIGEST_BYTES + 8
#: Receipt separator in a key (worker.RECEIPT_SEPARATOR).
RECEIPT_SEPARATOR = "#c"
#: Pages whose receipts the evictor remembers at most (oldest forgotten first; a forgotten receipt stays in the pool).
DEFAULT_RECEIPT_CAP = 1 << 24
#: Seconds after a save retired a window (gc_end) before the evictor sweeps its pages' receipts: past the worker's
#: endpoint-GC delay, so the worker has usually removed the pages by then.
DEFAULT_RECEIPT_SWEEP_S = 120.0
#: Seconds a page must stay absent before its receipts are removed (a save of the same page in flight lands well
#: within it).
DEFAULT_RECEIPT_GRACE_S = 60.0
#: Seconds per round of the scan that probes every tracked page for one gone without the evictor knowing (0: off).
DEFAULT_RECEIPT_SCAN_S = 3600.0
#: Pages probed per pass at most, by the scan and by the receipt checks each, and per existence call.
RECEIPT_SCAN_MAX = 8192
RECEIPT_CHECKS_MAX = 16384
RECEIPT_PROBE_CHUNK = 4096
#: Seconds before a receipt whose removal was refused (leased: a load checked it) is tried again.
RECEIPT_RETRY_S = 15.0
#: The one queue of store copies another copy backs ("a copy lives elsewhere"), shared with the gen relay's leases:
#: classes in removal order, and within a class the copy whose other copy is expected to live longest goes first.
ELSEWHERE_CLASSES = ("gen_lease", "ctx_l1", "gen_kept")
#: Seconds a block an UNDEMOTE named is kept from demotion removal, and how many are remembered.
KEEP_S = 600.0
KEEP_CAP = 1 << 20
#: No lease is granted unless a generation relay said "alive" within this many seconds (they say it every
#: gen_relay.HEARTBEAT_S): a lease nobody can release would only make the newest conversations lose their blocks.
DEFAULT_RELAY_LIVENESS_S = 30.0
#: Refused sweeps back off: LEASE_RETRY_S, x2 per refusal, at most this.
LEASE_RETRY_MAX_S = 30.0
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
#: The evictor's Mooncake client transfer buffer (it reads no value; it writes only the 8-byte checksum receipts it puts
#: back, rarely).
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
    lease: Optional[Tuple[int, int]] = None,
    request_id: Optional[int] = None,
    origin: int = 0,
) -> List[bytes]:
    """The frames one saved prompt end travels as: tag, JSON header, the chain hashes of blocks [0, end_block).

    `fork` marks a fork snapshot (fork_snapshot.py); the header carries it only then. `lease` (gen relay): (the
    disaggregated request id, the first leasable block) of a context-only request whose prompt a generation server
    now holds; the header carries it only then. `request_id` (decode-end refresh, in-flight holds): the request whose
    end this is, with the sender's `origin` (`EndpointPublisher.origin`, which its holds carry too); only then.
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
        **({"lease": {"id": int(lease[0]), "from": int(lease[1])}} if lease is not None else {}),
        **({"rid": int(request_id), "o": int(origin)} if request_id is not None else {}),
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


def receipts_message(*, entries: Sequence[Tuple[int, bytes, int]], namespaces: Dict[int, str],
                     rank: int, stored: bool = True) -> List[bytes]:
    """One RECEIPTS message: the (layer group, chain hash, fold) of pages whose receipt this rank put, the key prefix of
    each group (a page key is "<prefix>/<hash hex>", its receipt "<page key>#c<fold as 16 hex digits>"), and whether
    those pages were stored (False: their put failed, the receipts are orphans unless another writer stores them)."""
    import struct

    records = []
    for group, block_hash, fold in entries:
        if not 0 <= int(group) < 256 or len(block_hash) != HASH_DIGEST_BYTES:
            continue
        records.append(bytes((int(group),)) + bytes(block_hash) + struct.pack("<Q", int(fold) & ((1 << 64) - 1)))
    header = {"n": len(records), "rank": int(rank), "ns": {str(g): p for g, p in namespaces.items()}}
    if not stored:
        header["stored"] = False
    return [RECEIPT_MAGIC, json.dumps(header, separators=(",", ":")).encode(), b"".join(records)]


def parse_receipts(blob: bytes) -> List[Tuple[int, bytes, int]]:
    """RECEIPTS records -> [(layer group, chain hash, fold)]."""
    import struct

    out = []
    for start in range(0, len(blob) - len(blob) % RECEIPT_RECORD, RECEIPT_RECORD):
        record = blob[start:start + RECEIPT_RECORD]
        out.append((record[0], bytes(record[1:1 + HASH_DIGEST_BYTES]),
                    struct.unpack("<Q", record[1 + HASH_DIGEST_BYTES:])[0]))
    return out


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
    #: Its last use on the evictor's clock (a save, or a decode-end refresh): the LRU time `priority` derives from.
    stamp: float = 0.0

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
    #: The lowest full-attention block the plan removes (the unit's end when none), and the blocks of the unshared
    #: suffix below it that an in-flight hold kept in the pool (inflight.py, protect mode).
    fa_from: int = -1
    kept: int = 0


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
        #: Set by `add`: (uid of the end its save's endpoint GC retired, the saved end), else None.
        self.last_retired: Optional[Tuple[bytes, "EndpointUnit"]] = None
        #: Set by `add`: the sliding-window pages (layer group, chain hash) the retired end alone held -- the pages the
        #: worker's endpoint GC removes (checksum receipts are swept after them).
        self.last_released: List[Tuple[int, bytes]] = []
        #: In-flight holds (inflight.py, --inflight-holds protect): whether an in-flight request relies on a
        #: full-attention block, which then is in no removal plan (None: no holds).
        self.pinned: Optional[Callable[[bytes], bool]] = None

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

    def _priority(self, unit: EndpointUnit, at: float) -> float:
        if not unit.clean:
            return float("-inf")  # an end that did not store every page goes first
        if self.is_small(unit):
            return at - self.demote_small_s
        return at

    def _push(self, unit: EndpointUnit, at: Optional[float] = None) -> None:
        """(Re-)order `unit` as last used at `at` (now)."""
        at = self._clock() if at is None else at
        self._version += 1
        unit.version = self._version
        unit.stamp = at
        unit.priority = self._priority(unit, at)
        heapq.heappush(self._heap, (unit.priority, unit.version, unit.uid))

    def refresh(self, unit: EndpointUnit, at: Optional[float] = None) -> None:
        """Decode-end refresh (lru_rules.py): the request whose prompt end `unit` is finished its generation at `at`
        (now), so its chain was in use until then. Re-ages the retained ends on its path and then the unit, as a save of
        the end does, and never to an earlier time."""
        at = self._clock() if at is None else at
        for block in range(unit.end - 1):
            ancestor = self.units.get(unit.hash_at(block))
            if ancestor is not None and ancestor.end == block + 1 and ancestor.stamp < at:
                self._push(ancestor, at)
        if unit.stamp < at:
            self._push(unit, at)

    def add(self, header: dict, path: bytes) -> Optional[EndpointUnit]:
        """Index one saved prompt end (re-age it if already retained). Returns the unit, None if malformed."""
        self._layout(header)
        self.last_retired = None
        self.last_released = []
        end = int(header["end"])
        if end <= 0 or len(path) < end * HASH_DIGEST_BYTES:
            return None
        path = path[: end * HASH_DIGEST_BYTES]
        # The end whose window the endpoint GC queued with this save leaves the index, not by our hand: the resumed end
        # (the end the request resumed from).
        gc_end = int(header.get("gc_end", 0))
        retired = None
        if 0 < gc_end < end:
            older = self.units.get(path[(gc_end - 1) * HASH_DIGEST_BYTES : gc_end * HASH_DIGEST_BYTES])
            if older is not None and older.end == gc_end:
                self._forget(older, released=self.last_released)
                retired = older.uid
        unit = EndpointUnit(
            end=end,
            path=path,
            pages=[(int(g), int(b)) for g, blocks in header["unit"].items() for b in blocks if 0 <= int(b) < end],
            commit=[(int(g), int(b)) for g, b in header["commit"].items() if 0 <= int(b) < end],
            clean=bool(header["clean"]),
            fork=bool(header.get("fork", False)),
        )
        existing = self.units.get(unit.uid)
        if retired is not None:
            self.last_retired = (retired, existing if existing is not None and not (existing.fork and not unit.fork)
                                 else unit)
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

    def _forget(self, unit: EndpointUnit, released: Optional[List[Tuple[int, bytes]]] = None) -> None:
        """Drop a unit from the index, releasing its references (removes nothing from the pool). `released` collects
        the sliding-window pages no retained unit holds any more."""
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
                if released is not None:
                    released.append(page)

    def held(self, group: int, block_hash: bytes) -> bool:
        """Whether a retained unit holds this page (a full-attention block on its path, or a window page)."""
        if group in self.window_groups:
            return self.page_refs.get((group, block_hash), 0) > 0
        return self.block_refs.get(block_hash, 0) > 0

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
        fa_from, kept = self._fa_suffix(unit, rest, key_bytes)
        return Removal(unit, commit_keys, rest, key_bytes, fa_from, kept)

    def _fa_suffix(self, unit: EndpointUnit, rest: List[str], key_bytes: Dict[str, int]) -> Tuple[int, int]:
        """Full-attention blocks: the suffix of the path no other retained end shares (references only fall along a
        path, since every end that holds block i holds all blocks before it), down to the first block an in-flight
        hold pins (a hold's path holds every block below a block it holds, so nothing below goes either).

        Returns (the lowest block listed, or the end; the unshared blocks below it a pin kept).
        """
        block = unit.end - 1
        pinned = self.pinned
        while block >= 0 and self.block_refs.get(unit.hash_at(block), 0) <= 1:
            if pinned is not None and pinned(unit.hash_at(block)):
                break
            for g in self.global_groups:
                k = self.key(g, unit.hash_at(block))
                rest.append(k)
                key_bytes[k] = self.bytes_per_page[g]
            block -= 1
        fa_from = block + 1
        kept = 0
        if pinned is not None:
            while block >= 0 and self.block_refs.get(unit.hash_at(block), 0) <= 1:
                kept += 1
                block -= 1
        return fa_from, kept

    def fa_removal(self, unit: EndpointUnit) -> Removal:
        """Demotion: only the full-attention blocks no other retained end shares; no window page, no commit."""
        rest: List[str] = []
        key_bytes: Dict[str, int] = {}
        fa_from, kept = self._fa_suffix(unit, rest, key_bytes)
        return Removal(unit, [], rest, key_bytes, fa_from, kept)

    def evicted(self, unit: EndpointUnit) -> None:
        self._forget(unit)

    def __len__(self) -> int:
        return len(self.units)


# ---------------------------------------------------------------------------------------------------------------
# leases (gen relay)


def merge_ranges(ranges: Sequence[Sequence[int]]) -> List[List[int]]:
    """Sorted, disjoint, merged [lo, hi) block ranges."""
    out: List[List[int]] = []
    for lo, hi in sorted((int(a), int(b)) for a, b in ranges if int(b) > int(a)):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def runs(blocks: Sequence[int]) -> List[List[int]]:
    """[lo, hi) ranges of a set of block ordinals."""
    return merge_ranges([(b, b + 1) for b in blocks])


def range_blocks(ranges: Sequence[Sequence[int]]) -> int:
    return sum(int(hi) - int(lo) for lo, hi in ranges)


@dataclass
class Lease:
    """A context-only request's prompt end whose KV a generation rank holds while it decodes (gen relay).

    Bookkeeping is per request: what went is a few [lo, hi) block ranges (a leased end loses one suffix, split only
    where a lookup was reading a block), never an object per block.
    """

    lease_id: int
    #: The leased unit (its end's uid) and its first leasable block; blocks [floor, end) may go while the lease lives.
    uid: bytes
    floor: int
    end: int
    granted: float
    rank: int = -1
    #: [lo, hi) ranges of blocks removed (or found gone) while the lease was live: what comes back.
    removed: List[List[int]] = field(default_factory=list)
    #: No removal is tried before this time (a block was refused: a lookup is reading it), and refusals so far.
    retry_at: float = 0.0
    refusals: int = 0
    #: Nothing more of it is removable (swept down to its floor or to a block another session holds).
    swept: bool = False
    #: When the generation rank released it, and the ranges it was told to put back.
    released: float = 0.0
    relay_ranges: List[List[int]] = field(default_factory=list)
    #: The unit's chain hashes (a reference, not a copy): what went is named even if the unit left the index meanwhile
    #: (a later turn on the same path retired it: that turn's end holds the blocks now, and needs them back).
    path: bytes = b""

    def removed_blocks(self) -> int:
        return range_blocks(self.removed)


class LeaseBook:
    """Live and relaying leases over a `UnitIndex`: what may go first, what went, what comes back. Pure bookkeeping;
    removals go through the callable `evict` is given. Runs in the evictor process, never on an executor thread.

    Session-unique blocks of a leased unit U: walking down from U's last block to its floor, block b may go while no
    retained end other than U and U's ancestors (ends on U's own path: the same conversation's earlier turns) holds
    it. Another end on b's path holds every block below b too, so the walk stops at the first such block.
    """

    def __init__(self, index: UnitIndex, *, ttl_s: float = 1800.0, relay_ttl_s: float = 60.0,
                 budget_bytes_per_s: float = 0.0, burst_s: float = 2.0,
                 min_age_s: float = DEFAULT_LEASE_MIN_AGE_S, liveness_s: float = DEFAULT_RELAY_LIVENESS_S):
        if ttl_s <= 0 or relay_ttl_s <= 0 or budget_bytes_per_s < 0 or burst_s <= 0 or min_age_s < 0:
            raise ValueError(f"bad lease settings: ttl {ttl_s}, relay ttl {relay_ttl_s}, budget {budget_bytes_per_s}, "
                             f"burst {burst_s}, min age {min_age_s}")
        self.index = index
        #: A lease is not swept before this many seconds after its grant (the master's read lease on its blocks).
        self.min_age_s = float(min_age_s)
        #: Leases are granted only while a generation relay said "alive" within this many seconds (0: always).
        self.liveness_s = float(liveness_s)
        #: Generation rank -> the last time its relay said "alive".
        self.alive: Dict[int, float] = {}
        self.ttl_s = float(ttl_s)
        self.relay_ttl_s = float(relay_ttl_s)
        self.budget_bytes_per_s = float(budget_bytes_per_s)
        self.burst_s = float(burst_s)
        #: Grant order, oldest first.
        self.live: "OrderedDict[int, Lease]" = OrderedDict()
        self.relaying: Dict[int, Lease] = {}
        #: Ended lease ids -> how they ended ("released", "expired", "dropped").
        self.tombstones: "OrderedDict[int, str]" = OrderedDict()
        self._bucket = self.budget_bytes_per_s * self.burst_s
        self._bucket_at: Optional[float] = None
        self.engaged = False
        self.stats = {
            "granted": 0, "late": 0, "dup": 0, "lease_evictions": 0, "removed_keys": 0, "removed_bytes": 0,
            "refused_keys": 0, "gone_keys": 0, "budget_stops": 0, "release_relay": 0, "release_none": 0,
            "release_unknown": 0, "release_short": 0, "relay_blocks": 0, "relay_bytes": 0, "landed_ok_blocks": 0,
            "landed_failed_blocks": 0, "landed_unknown": 0, "dropped": 0, "expired": 0, "relay_expired": 0,
            "broken_units": 0, "too_young": 0, "no_relay": 0, "rebound": 0, "release_orphan": 0,
            "release_expired": 0,
        }
        #: Seconds spent sweeping leases (walk + removal RPCs), in all and the longest single sweep.
        self.sweep_s = 0.0
        self.sweep_max_s = 0.0
        #: Live or relaying leases per unit uid: such an end is never evicted whole by the LRU order (a generation rank
        #: holds or is putting back its blocks; its window and floor are what the conversation's next turn reads).
        self._holds: Dict[bytes, int] = {}

    def _hold(self, uid: bytes) -> None:
        self._holds[uid] = self._holds.get(uid, 0) + 1

    def _unhold(self, uid: bytes) -> None:
        count = self._holds.get(uid, 0) - 1
        if count > 0:
            self._holds[uid] = count
        else:
            self._holds.pop(uid, None)

    def holds(self, uid: bytes) -> bool:
        """Whether a live or relaying lease covers the end `uid` (the LRU order skips it)."""
        return uid in self._holds

    # ---- grant / release ----

    def relay_alive(self, now: float) -> int:
        """Generation relays that said "alive" within the liveness window."""
        return sum(1 for seen in self.alive.values() if now - seen <= self.liveness_s)

    def heard(self, rank: int, now: float, alive: bool = True) -> None:
        if alive:
            self.alive[int(rank)] = now
        else:
            self.alive.pop(int(rank), None)

    def rebind(self, old_uid: bytes, unit: EndpointUnit) -> None:
        """A later turn's endpoint GC retired the end `old_uid`; `unit` (the later end) holds its path now. Its
        leases follow: the LRU order protects the later end, and a failure marks it."""
        if old_uid not in self._holds or unit.uid == old_uid:
            return
        for lease in itertools.chain(self.live.values(), self.relaying.values()):
            if lease.uid == old_uid:
                lease.uid = unit.uid
                self._unhold(old_uid)
                self._hold(unit.uid)
                self.stats["rebound"] += 1

    def _tombstone(self, lease_id: int, how: str = "released") -> None:
        self.tombstones[lease_id] = how
        while len(self.tombstones) > LEASE_TOMBSTONES:
            self.tombstones.popitem(last=False)

    def grant(self, lease_id: int, floor: int, unit: EndpointUnit, rank: int, now: float) -> bool:
        """Lease `unit`'s blocks [floor, end) to `lease_id` (once). False for a late, duplicate or empty lease."""
        if lease_id in self.tombstones:
            self.stats["late"] += 1
            return False
        if lease_id in self.live or lease_id in self.relaying:
            self.stats["dup"] += 1
            return False
        if self.liveness_s and not self.relay_alive(now):
            # No generation relay is alive to release it: the end is an ordinary one.
            self.stats["no_relay"] += 1
            return False
        floor = max(0, int(floor))
        if floor >= unit.end:
            return False
        self.live[lease_id] = Lease(lease_id, unit.uid, floor, unit.end, now, int(rank), path=unit.path)
        self._hold(unit.uid)
        self.stats["granted"] += 1
        return True

    def release(self, lease_id: int, gen_blocks: int, now: float) -> Tuple[dict, bytes]:
        """The generation rank finished `lease_id` and holds `gen_blocks` prompt blocks: the ranges to put back, and
        their blocks' chain hashes (16 B each, in order).

        The lease stops being evictable here, so what the reply does not name stays in the pool.
        """
        lease = self.live.pop(lease_id, None)
        if lease is None:
            if lease_id in self.relaying:
                self.stats["dup"] += 1
                return {"status": "dup"}, b""
            if self.tombstones.get(lease_id) == "expired":
                self.stats["release_expired"] += 1
                return {"status": "expired"}, b""
            # Released before its grant arrived (or never granted): remember it, so a late grant is ignored.
            self._tombstone(lease_id)
            self.stats["release_unknown"] += 1
            return {"status": "unknown"}, b""
        lease.released = now
        unit = self.index.units.get(lease.uid)
        if not lease.removed:
            # Nothing went.
            self._tombstone(lease_id)
            self._unhold(lease.uid)
            self.stats["release_none"] += 1
            return {"status": "none"}, b""
        if unit is None and not self.index.block_refs.get(self._top_hash(lease)):
            # No retained end holds this path any more: what went would come back as keys nothing indexes, which no
            # eviction could ever remove again.
            self._tombstone(lease_id)
            self._unhold(lease.uid)
            self.stats["release_orphan"] += 1
            return {"status": "none"}, b""
        limit = int(gen_blocks)
        ranges = [[lo, min(hi, limit)] for lo, hi in lease.removed if lo < limit]
        if range_blocks(ranges) < lease.removed_blocks():
            # The generation rank holds fewer prompt blocks than went: the rest cannot come back.
            self.stats["release_short"] += 1
            self._broken_lease(lease)
        if not ranges:
            self._tombstone(lease_id)
            self._unhold(lease.uid)
            return {"status": "none"}, b""
        lease.relay_ranges = ranges
        self.relaying[lease_id] = lease
        blocks = range_blocks(ranges)
        self.stats["release_relay"] += 1
        self.stats["relay_blocks"] += blocks
        self.stats["relay_bytes"] += blocks * sum(self.index.bytes_per_page[g] for g in self.index.global_groups)
        header = {
            "status": "relay",
            "id": int(lease_id),
            "end": int(lease.end),
            "ranges": ranges,
            "groups": [int(g) for g in self.index.global_groups],
            "ns": {str(g): self.index.namespaces[g] for g in self.index.global_groups},
            "bpp": {str(g): int(self.index.bytes_per_page[g]) for g in self.index.global_groups},
            "tpb": int(self.index.tokens_per_block),
            "floor": int(lease.floor),
        }
        width = HASH_DIGEST_BYTES
        return header, b"".join(lease.path[lo * width:hi * width] for lo, hi in ranges)

    def landed(self, lease_id: int, failed: Sequence[Sequence[int]], now: float) -> None:
        """The relay of `lease_id` is over; `failed` lists the [lo, hi) ranges it could not put back."""
        lease = self.relaying.pop(lease_id, None)
        if lease is None:
            self.stats["landed_unknown"] += 1
            return
        self._tombstone(lease_id)
        self._unhold(lease.uid)
        failed_blocks = range_blocks(merge_ranges(failed))
        self.stats["landed_ok_blocks"] += max(0, range_blocks(lease.relay_ranges) - failed_blocks)
        self.stats["landed_failed_blocks"] += failed_blocks
        unit = self.index.units.get(lease.uid)
        if failed_blocks:
            self._broken_lease(lease)
        elif unit is not None:
            # Whole again, and as fresh as a save now: the conversation's next turn reads it within seconds.
            self.index._push(unit)

    def describe(self, lease_ids: Sequence[int]) -> dict:
        """Read-only state of the named leases (harnesses and operators; never a removal decision): live / relaying /
        released (tombstoned) / unknown, removed blocks, age."""
        out = {}
        for lease_id in lease_ids:
            lease = self.live.get(lease_id) or self.relaying.get(lease_id)
            if lease is not None:
                out[str(lease_id)] = {
                    "state": "live" if lease_id in self.live else "relaying", "removed": lease.removed_blocks(),
                    "leasable": lease.end - lease.floor, "swept": lease.swept, "granted": lease.granted,
                }
            else:
                out[str(lease_id)] = {"state": self.tombstones.get(lease_id, "unknown")}
        return out

    def drop(self, lease_id: int, now: float) -> None:
        """The generation rank will not relay `lease_id` (an error, a request it does not hold)."""
        lease = self.live.pop(lease_id, None) or self.relaying.pop(lease_id, None)
        self._tombstone(lease_id)
        if lease is None:
            return
        self._unhold(lease.uid)
        self.stats["dropped"] += 1
        if lease.removed:
            self._broken_lease(lease)

    def expire(self, now: float) -> None:
        """Leases nobody released within the TTL (a generation restart): their removed blocks are not coming back."""
        while self.live:
            lease = next(iter(self.live.values()))
            if now - lease.granted <= self.ttl_s:
                break
            self.live.pop(lease.lease_id)
            self._tombstone(lease.lease_id, "expired")
            self._unhold(lease.uid)
            self.stats["expired"] += 1
            if lease.removed:
                self._broken_lease(lease)
        for lease_id in [i for i, lease in self.relaying.items() if now - lease.released > self.relay_ttl_s]:
            lease = self.relaying.pop(lease_id)
            self._tombstone(lease_id, "expired")
            self._unhold(lease.uid)
            self.stats["relay_expired"] += 1
            self._broken_lease(lease)

    @staticmethod
    def _top_hash(lease: Lease) -> bytes:
        return lease.path[(lease.end - 1) * HASH_DIGEST_BYTES:lease.end * HASH_DIGEST_BYTES]

    def _broken_lease(self, lease: Lease) -> None:
        """What `lease` removed is not coming back: every retained end whose chain runs through those blocks has
        holes -- the leased end (or the later end it was rebound to) and the same conversation's earlier ends on its
        path above the floor -- and goes first. Fork snapshots are never swept through (see `removable`)."""
        unit = self.index.units.get(lease.uid)
        if unit is not None:
            self._broken(unit)
        width = HASH_DIGEST_BYTES
        low = min((lo for lo, _ in lease.removed), default=lease.end)
        for block in range(low, lease.end):
            other = self.index.units.get(lease.path[block * width:(block + 1) * width])
            if other is not None and other.end == block + 1 and other is not unit:
                self._broken(other)

    def _broken(self, unit: EndpointUnit) -> None:
        """`unit`'s full-attention chain has holes nothing will fill: order it first (an unclean end goes first)."""
        if unit.clean:
            self.stats["broken_units"] += 1
        unit.clean = False
        self.index._push(unit)

    # ---- eviction ----

    def removable(self, lease: Lease) -> List[int]:
        """Blocks of `lease` that may go now, highest first (see the class doc); empty if its unit left the index."""
        index = self.index
        unit = index.units.get(lease.uid)
        if unit is None:
            return []
        # The lease covers [floor, lease.end) even after a later end it was rebound to extended the path.
        top = min(unit.end, lease.end)
        ancestor_ends = []
        for block in range(lease.floor, top - 1):
            other = index.units.get(unit.hash_at(block))
            # A fork snapshot is the branch point other sessions resume at: it protects its blocks like a foreign end.
            if other is not None and other.end == block + 1 and not other.fork:
                ancestor_ends.append(block + 1)
        ancestor_ends.sort(reverse=True)
        removed = lease.removed
        out: List[int] = []
        covering = k = 0
        block = top - 1
        pinned = index.pinned
        while block >= lease.floor:
            while k < len(ancestor_ends) and ancestor_ends[k] > block:
                covering += 1
                k += 1
            if index.block_refs.get(unit.hash_at(block), 0) - 1 - covering > 0:
                break
            if pinned is not None and pinned(unit.hash_at(block)):
                break  # an in-flight request relies on it (and on every block below it)
            if not any(lo <= block < hi for lo, hi in removed):
                out.append(block)
            block -= 1
        return out

    def _refill(self, now: float) -> None:
        if not self.budget_bytes_per_s:
            return
        if self._bucket_at is not None:
            self._bucket = min(self.budget_bytes_per_s * self.burst_s,
                               self._bucket + (now - self._bucket_at) * self.budget_bytes_per_s)
        self._bucket_at = now

    def evict(self, need: int, now: float, remove_keys: Callable[[List[str]], List[int]],
              between: Optional[Callable[[], None]] = None) -> int:
        """Remove live leases' session-unique blocks, oldest lease first and each one tail first, until `need` bytes are
        freed (or the budget runs out); a lease keeps what the need did not take. Returns the bytes freed.
        `between` runs after each lease (the service answers releases there, so a long pass does not delay them; a
        lease released meanwhile is skipped)."""
        if not self.live:
            return 0
        self._refill(now)
        freed = 0
        for lease in list(self.live.values()):
            if freed >= need:
                break
            if self.live.get(lease.lease_id) is not lease:
                continue
            if self.budget_bytes_per_s and self._bucket <= 0:
                self.stats["budget_stops"] += 1
                break
            if now - lease.granted < self.min_age_s:
                # Grant order: every later lease is younger still. Its blocks are under the master's read lease.
                self.stats["too_young"] += 1
                break
            if lease.swept or lease.retry_at > now:
                continue
            started = time.perf_counter()
            blocks = self.removable(lease)
            if not blocks:
                lease.swept = True
                continue
            unit = self.index.units[lease.uid]
            groups = self.index.global_groups
            width = len(groups)
            block_bytes = sum(self.index.bytes_per_page[group] for group in groups)
            # Tail first, and only as much as the pass still needs: the rest stays in the pool (and leased) for a later
            # pass. Removing a whole session-unique suffix at once overshot the low watermark by up to a prompt
            # (stress 1984133: fill 0.903 with low 0.94).
            refused = False
            got = 0
            went: List[int] = []
            cursor = 0
            while cursor < len(blocks) and freed + got < need:
                take = max(1, int(-(-(need - freed - got) // max(1, block_bytes))))
                chunk = blocks[cursor:cursor + take]
                cursor += len(chunk)
                keys = [self.index.key(group, unit.hash_at(block)) for block in chunk for group in groups]
                answers = remove_keys(keys)
                for position, block in enumerate(chunk):
                    block_went = False
                    for offset, group in enumerate(groups):
                        index = position * width + offset
                        rc = answers[index] if index < len(answers) else None
                        if rc == 0:
                            got += self.index.bytes_per_page[group]
                            self.stats["removed_keys"] += 1
                            block_went = True
                        elif rc in IN_USE or rc is None:
                            refused = True
                            self.stats["refused_keys"] += 1
                        else:
                            # Already gone (the master's own eviction, a GC): the relay restores it all the same.
                            self.stats["gone_keys"] += 1
                            block_went = True
                    if block_went:
                        went.append(block)
            if went:
                lease.removed = merge_ranges(lease.removed + runs(went))
            freed += got
            self.stats["removed_bytes"] += got
            self.stats["lease_evictions"] += 1
            if self.budget_bytes_per_s:
                self._bucket -= got
            if refused:
                lease.refusals += 1
                lease.retry_at = now + min(LEASE_RETRY_MAX_S, LEASE_RETRY_S * 2 ** (lease.refusals - 1))
            elif cursor >= len(blocks):
                lease.swept = True
            # else: what the need did not take stays leased; the next pass continues below the removed tail.
            took = time.perf_counter() - started
            self.sweep_s += took
            self.sweep_max_s = max(self.sweep_max_s, took)
            if got and not self.engaged:
                self.engaged = True
                _note(
                    f"mooncake-store evictor lease eviction engaged: first leased blocks removed (lease "
                    f"{lease.lease_id}, blocks [{min(went or blocks)}, {max(went or blocks) + 1}) of end {unit.end}, "
                    f"floor {lease.floor}, "
                    f"{got / (1 << 20):.1f} MiB); a generation rank holds them until its relay puts them back"
                )
            if between is not None:
                between()
        return freed

    def report(self) -> str:
        s = self.stats
        return (
            f"leases live {len(self.live)} relaying {len(self.relaying)}: granted {s['granted']} (late {s['late']}, "
            f"dup {s['dup']}), swept {s['lease_evictions']} ({s['removed_bytes'] / (1 << 30):.1f} GiB, "
            f"{s['removed_keys']} keys; refused {s['refused_keys']}, gone {s['gone_keys']}; budget stops "
            f"{s['budget_stops']}, too young {s['too_young']}; sweep time {self.sweep_s:.1f} s, max "
            f"{self.sweep_max_s * 1e3:.0f} ms); released "
            f"relay {s['release_relay']} / none {s['release_none']} / unknown {s['release_unknown']} / short "
            f"{s['release_short']}; relay {s['relay_blocks']} blocks ({s['relay_bytes'] / (1 << 30):.1f} GiB), landed "
            f"ok {s['landed_ok_blocks']} failed {s['landed_failed_blocks']}; dropped {s['dropped']}, expired "
            f"{s['expired']}, relay expired {s['relay_expired']}, broken units {s['broken_units']}; relays alive "
            f"{self.relay_alive(time.monotonic()) if self.alive else 0}, not granted (no relay) {s['no_relay']}, "
            f"rebound {s['rebound']}, orphan releases {s['release_orphan']}, released after expiry "
            f"{s['release_expired']}"
        )


# ---------------------------------------------------------------------------------------------------------------
# rank side


def _endpoint_lease(endpoint, end: int) -> Optional[Tuple[int, int]]:
    """The (lease id, first leasable block) an endpoint carries (gen relay); None without one or above the end."""
    lease = getattr(endpoint, "lease", None)
    if lease is None:
        return None
    lease_id, floor = int(lease[0]), int(lease[1])
    return (lease_id, floor) if 0 <= floor < int(end) else None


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
        #: Names this sender: an in-flight hold is keyed by (origin, request id), so request ids local to a process
        #: (non-disaggregated) cannot collide across ranks (inflight.py).
        self.origin = int.from_bytes(os.urandom(8), "little") >> 1
        #: In-flight holds sent, and releases (inflight.py; dropped messages count in `dropped`).
        self.holds = 0
        self.releases = 0
        self.sent = 0
        self.dropped = 0
        #: Demotions sent and blocks undemoted (L1-exclusive; dropped messages count in `dropped`).
        self.demoted = 0
        self.undemoted = 0
        #: Checksum receipts announced, and those in dropped messages (also counted in `dropped`).
        self.receipts_sent = 0
        self.receipts_dropped = 0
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
        rid = getattr(endpoint, "rid", None)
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
            lease=_endpoint_lease(endpoint, end) if clean else None,
            request_id=rid,
            origin=self.origin if rid is not None else 0,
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
                    + (f", receipts announced {self.receipts_sent} (dropped {self.receipts_dropped})"
                       if self.receipts_sent or self.receipts_dropped else "")
                    + (f", in-flight holds {self.holds} (releases {self.releases})" if self.holds else "")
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

    def receipts(self, entries: Sequence[Tuple[int, bytes, int]], stored: bool = True) -> None:
        """Checksum receipts (worker.RECEIPTS_ENV): (layer group, chain hash, fold) of the receipts one put batch
        landed, `stored` whether their pages were stored. Called on a save thread; never blocks (a message the socket
        cannot queue is dropped and counted: those receipts then stay in the pool)."""
        if not entries:
            return
        worker = self._worker
        frames = receipts_message(entries=entries, rank=worker._rank, stored=stored,
                                  namespaces={g: ns.prefix for g, ns in worker._namespaces.items()})
        if self._send(frames):
            self.receipts_sent += len(entries)
        else:
            self.receipts_dropped += len(entries)

    def hold(self, request_id: int, hashes: Sequence[bytes], end: int, write_from: int, stop: int) -> None:
        """In-flight hold (inflight.py): request `request_id`, just looked up, relies on its prompt path, the chain
        hashes of blocks [0, end); it writes from `write_from`, its full-attention hit stopped at `stop` (-1: unknown).
        Called once per request at its lookup; never blocks (a message the socket cannot queue is dropped and
        counted)."""
        frames = hold_message(origin=self.origin, request_id=request_id, rank=self._worker._rank,
                              path=b"".join(hashes[:end]), end=end, write_from=write_from, stop=stop)
        if self._send(frames):
            self.holds += 1

    def release(self, request_id: int) -> None:
        """In-flight hold: request `request_id` finished without listing a prompt end, so no endpoint will end its
        hold."""
        if self._send(release_message(origin=self.origin, request_id=request_id, rank=self._worker._rank)):
            self.releases += 1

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
        lease_ttl_s: float = 1800.0,
        relay_ttl_s: float = 60.0,
        lease_budget_gibps: float = 0.0,
        lease_min_age_s: float = DEFAULT_LEASE_MIN_AGE_S,
        relay_liveness_s: float = DEFAULT_RELAY_LIVENESS_S,
        receipt_cap: int = DEFAULT_RECEIPT_CAP,
        receipt_sweep_s: float = DEFAULT_RECEIPT_SWEEP_S,
        receipt_grace_s: float = DEFAULT_RECEIPT_GRACE_S,
        receipt_scan_s: float = DEFAULT_RECEIPT_SCAN_S,
        exist: Optional[Callable[[List[str]], List[int]]] = None,
        put_receipt: Optional[Callable[[str, int], bool]] = None,
        demote_small_ratio: float = 0.0,
        inflight_holds: str = "count",
        hold_ttl_s: float = DEFAULT_HOLD_TTL_S,
    ):
        if not 0.0 < low < high <= 1.0:
            raise ValueError(f"need 0 < low < high <= 1, got low={low} high={high}")
        if demote_small_tokens < 0 or demote_small_s < 0:
            raise ValueError(f"need demote_small_tokens >= 0 and demote_small_s >= 0, got {demote_small_tokens} / "
                             f"{demote_small_s}")
        if not 0.0 <= demote_small_ratio < 1.0:
            raise ValueError(f"need 0 <= demote_small_ratio < 1, got {demote_small_ratio}")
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
            "demoted_bytes": 0, "demote_leased": 0, "demote_gone": 0, "skipped_leased": 0, "undemoted": 0,
            "kept_skipped": 0, "feedback_blocks": 0, "max_unit_bytes": 0,
        }
        #: The largest end LRU evicted since the last report: one eviction frees a whole end (its window commit makes
        #: the rest unreachable), so the fill can end up to one end below --low (stress 1987532: a 23 GiB end, 3.7 % of
        #: a 0.62 TiB pool, took the fill from 0.946 to 0.911; in a 6.6 TiB pool it is 0.3 %).
        self.period_max_unit_bytes = 0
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
        #: Gen relay leases (LeaseBook): empty unless context ranks send leases with their endpoints.
        self.leases = LeaseBook(self.index, ttl_s=lease_ttl_s, relay_ttl_s=relay_ttl_s,
                                budget_bytes_per_s=lease_budget_gibps * (1 << 30), min_age_s=lease_min_age_s,
                                liveness_s=relay_liveness_s)
        #: Called between removals of a long pass (the service answers lease releases there); None: nothing.
        self.between: Optional[Callable[[], None]] = None
        #: Checksum receipts (RECEIPT_MAGIC): page (2-byte key-prefix id + chain hash) -> the fold, or a tuple of folds
        #: when several writers put the page; oldest announced or scanned first (the order the cap forgets by and the
        #: scan walks).
        self.receipts: "OrderedDict[bytes, object]" = OrderedDict()
        self.receipt_cap = max(1, int(receipt_cap))
        self.receipt_sweep_s = float(receipt_sweep_s)
        self.receipt_grace_s = max(0.0, float(receipt_grace_s))
        self.receipt_scan_s = max(0.0, float(receipt_scan_s))
        #: `batch_is_exist` (1 / 0 / negative per key) and a pinned put of one receipt (name, fold) -> landed; without
        #: `exist` no receipt is ever removed (nothing can tell the page is gone).
        self._exist = exist
        self._put_receipt = put_receipt
        #: Pages known absent, pending removal of their receipts: page -> since when; checks due in a heap.
        self.receipt_absent: Dict[bytes, float] = {}
        self.receipt_due: List[Tuple[float, int, bytes]] = []
        self._receipt_seq = 0
        self._scan_at: Optional[float] = None
        self._scan_carry = 0.0
        #: Key prefixes ("<namespace>/<model>/w<W>r<R>/lg<g>/t<T>b<B>"; a page key is "<prefix>/<hash hex>") by id.
        self.prefix_ids: Dict[str, int] = {}
        self.id_prefix: List[str] = []
        #: Window pages a save's endpoint GC retired: (due, receipt-table key), due-ordered.
        self.receipt_sweep: Deque[Tuple[float, bytes]] = deque()
        self.receipt_stats = {"received": 0, "unstored": 0, "absent": 0, "back": 0, "removed": 0, "gone": 0,
                              "leased": 0, "reput": 0, "reput_failed": 0, "forgotten": 0, "swept_pages": 0,
                              "sweep_held": 0, "scanned": 0, "orphans": 0, "probe_failed": 0}
        #: The LRU clock (lru_rules.py): request id -> end for the decode-end refresh, and the measured eviction age
        #: the small-end lead is a proportion of (--demote-small-ratio; 0: the fixed --demote-small-s).
        self.refresh = DecodeEndRefresh(self.index, clock=clock)
        self.ages = EvictionAges()
        self.demote_small_ratio = float(demote_small_ratio) if demote_small_tokens else 0.0
        #: In-flight holds and the chain-break counters (inflight.py): empty unless context ranks send holds.
        self.holds = InflightHolds(self.index, mode=inflight_holds, ttl_s=hold_ttl_s, clock=clock)
        if self.holds.protect:
            self.index.pinned = self.holds.pinned

    # ---- checksum receipts ----

    def receive_receipts(self, header: dict, blob: bytes) -> None:
        """Remember the receipts one put batch of a saving rank landed (RECEIPT_MAGIC); those of pages whose put
        failed are candidates for removal at once (removed after the grace if the page is still absent)."""
        try:
            ids = {int(group): self._prefix_id(str(prefix)) for group, prefix in header.get("ns", {}).items()}
            records = parse_receipts(blob)
            stored = bool(header.get("stored", True))
        except (TypeError, ValueError, AttributeError):
            self.stats["malformed"] += 1
            return
        receipts = self.receipts
        now = self._clock()
        for group, block_hash, fold in records:
            pid = ids.get(group)
            if pid is None:
                self.stats["malformed"] += 1
                continue
            page = pid.to_bytes(2, "little") + block_hash
            known = receipts.get(page)
            if known is None:
                receipts[page] = fold
            else:
                if isinstance(known, tuple):
                    if fold not in known:
                        receipts[page] = known + (fold,)
                elif known != fold:
                    receipts[page] = (known, fold)
                receipts.move_to_end(page)
            if not stored:
                self._mark_absent(page, now)
        self.receipt_stats["received"] += len(records)
        if not stored:
            self.receipt_stats["unstored"] += len(records)
        while len(receipts) > self.receipt_cap:
            page, _ = receipts.popitem(last=False)
            self.receipt_absent.pop(page, None)
            self.receipt_stats["forgotten"] += 1

    def _prefix_id(self, prefix: str) -> int:
        pid = self.prefix_ids.get(prefix)
        if pid is None:
            if len(self.id_prefix) >= 1 << 16:
                raise ValueError("more than 65536 key prefixes")
            pid = self.prefix_ids[prefix] = len(self.id_prefix)
            self.id_prefix.append(prefix)
        return pid

    def _page_of(self, key: str) -> Optional[bytes]:
        """The receipt-table key of a page key (None for anything else, receipts and tombstones included)."""
        prefix, _, tail = key.rpartition("/")
        pid = self.prefix_ids.get(prefix)
        if pid is None or len(tail) != 2 * HASH_DIGEST_BYTES:
            return None
        try:
            return pid.to_bytes(2, "little") + bytes.fromhex(tail)
        except ValueError:
            return None

    def _page_key(self, page: bytes) -> str:
        """The page key of a receipt-table key."""
        return f"{self.id_prefix[int.from_bytes(page[:2], 'little')]}/{page[2:].hex()}"

    def _held(self, key: str) -> bool:
        """Whether a retained unit holds the page `key` names (False for a key outside the index's namespaces)."""
        prefix, _, tail = key.rpartition("/")
        group = next((g for g, p in self.index.namespaces.items() if p == prefix), None)
        return group is not None and self.index.held(group, bytes.fromhex(tail))

    @staticmethod
    def _folds(folds) -> Tuple[int, ...]:
        return folds if isinstance(folds, tuple) else (folds,)

    def _receipt_name(self, page: bytes, fold: int) -> str:
        return f"{self._page_key(page)}{RECEIPT_SEPARATOR}{int(fold):016x}"

    def _mark_absent(self, page: bytes, now: float) -> None:
        """`page` is known absent: its receipts are removed --receipt-grace-s from now if it still is."""
        if page in self.receipt_absent or page not in self.receipts:
            return
        self.receipt_absent[page] = now
        self._schedule(page, now + self.receipt_grace_s)
        self.receipt_stats["absent"] += 1

    def _schedule(self, page: bytes, due: float) -> None:
        self._receipt_seq += 1
        heapq.heappush(self.receipt_due, (due, self._receipt_seq, page))

    def _follow_receipts(self, keys: Sequence[str], answers: Sequence[int]) -> None:
        """Right after a removal: every page it removed or found gone becomes a candidate (its receipts go after the
        grace, if it is still absent then). Nothing is removed here: a saver may be putting the page again."""
        if not self.receipts:
            return
        now = self._clock()
        for key, rc in zip(keys, answers):
            if rc != 0 and rc != OBJECT_NOT_FOUND:
                continue
            page = self._page_of(key)
            if page is not None and page in self.receipts:
                self._mark_absent(page, now)

    def _probe_pages(self, pages: Sequence[bytes]) -> Optional[List[int]]:
        """Existence of the pages (1 / 0 / negative), in RECEIPT_PROBE_CHUNK calls; None when a call failed."""
        if self._exist is None:
            return None
        keys = [self._page_key(page) for page in pages]
        out: List[int] = []
        try:
            for start in range(0, len(keys), RECEIPT_PROBE_CHUNK):
                part = keys[start:start + RECEIPT_PROBE_CHUNK]
                answer = [int(a) for a in self._exist(part)]
                if len(answer) != len(part):
                    raise ValueError(f"{len(answer)} answers for {len(part)} keys")
                out.extend(answer)
        except Exception as exc:  # noqa: BLE001 - tried again later
            self.stats["errors"] += 1
            self.receipt_stats["probe_failed"] += 1
            logger.warning(f"mooncake-store evictor: receipt page probe failed: {type(exc).__name__}: {exc}")
            return None
        return out

    def _receipt_checks(self, now: float) -> None:
        """The candidates whose grace ran out: a page present again keeps its receipts; one still absent loses them,
        then is probed once more, and if it reappeared meanwhile the removed receipts are put back."""
        due: List[bytes] = []
        seen: Set[bytes] = set()
        heap = self.receipt_due
        while heap and heap[0][0] <= now and len(due) < RECEIPT_CHECKS_MAX:
            _, _, page = heapq.heappop(heap)
            if page in self.receipt_absent and page in self.receipts and page not in seen:
                seen.add(page)
                due.append(page)
        if not due:
            return
        answers = self._probe_pages(due)
        if answers is None:
            for page in due:
                self._schedule(page, now + self.receipt_grace_s)
            return
        gone: List[bytes] = []
        for page, answer in zip(due, answers):
            if answer == 1:
                del self.receipt_absent[page]
                self.receipts.move_to_end(page)
                self.receipt_stats["back"] += 1
            elif answer == 0 and now - self.receipt_absent[page] >= self.receipt_grace_s:
                gone.append(page)
            else:
                self._schedule(page, max(now, self.receipt_absent[page]) + self.receipt_grace_s)
        if not gone:
            return
        names: List[str] = []
        owners: List[Tuple[bytes, int]] = []
        for page in gone:
            for fold in self._folds(self.receipts[page]):
                names.append(self._receipt_name(page, fold))
                owners.append((page, fold))
        try:
            results = [int(rc) for rc in self._remove(names)]
            if len(results) != len(names):
                raise ValueError(f"{len(results)} answers for {len(names)} keys")
        except Exception as exc:  # noqa: BLE001 - tried again later
            self.stats["errors"] += 1
            logger.warning(f"mooncake-store evictor: receipt batch_remove failed: {type(exc).__name__}: {exc}")
            for page in gone:
                self._schedule(page, now + RECEIPT_RETRY_S)
            return
        kept: Dict[bytes, List[int]] = {}
        removed: Dict[bytes, List[int]] = {}
        for (page, fold), rc in zip(owners, results):
            if rc == 0:
                self.receipt_stats["removed"] += 1
                removed.setdefault(page, []).append(fold)
            elif rc in IN_USE:
                self.receipt_stats["leased"] += 1
                kept.setdefault(page, []).append(fold)
            else:
                self.receipt_stats["gone"] += 1
        for page in gone:
            if page in kept:
                left = tuple(kept[page])
                self.receipts[page] = left if len(left) > 1 else left[0]
                self._schedule(page, now + RECEIPT_RETRY_S)
            else:
                del self.receipts[page]
                del self.receipt_absent[page]
        if removed:
            self._put_back(list(removed), removed, now)

    def _put_back(self, pages: List[bytes], folds: Dict[bytes, List[int]], now: float) -> None:
        """Right after removing receipts: probe their pages again; any present (or that cannot be told) gets the
        removed receipts back, pinned, and is tracked again."""
        answers = self._probe_pages(pages)
        for i, page in enumerate(pages):
            if answers is not None and answers[i] == 0:
                continue
            landed = []
            for fold in folds[page]:
                ok = False
                if self._put_receipt is not None:
                    try:
                        ok = bool(self._put_receipt(self._receipt_name(page, fold), fold))
                    except Exception as exc:  # noqa: BLE001 - counted; the page then fails its loads unverifiable
                        logger.warning(f"mooncake-store evictor: receipt put-back failed: {type(exc).__name__}: {exc}")
                self.receipt_stats["reput" if ok else "reput_failed"] += 1
                if ok:
                    landed.append(fold)
            if landed:
                known = self.receipts.get(page)
                merged = tuple(landed) if known is None else tuple(dict.fromkeys(self._folds(known) + tuple(landed)))
                self.receipts[page] = merged if len(merged) > 1 else merged[0]
                if answers is None:
                    self._mark_absent(page, now)

    def _scan_receipts(self, now: float) -> None:
        """The slow scan: probe the pages tracked longest without news, a whole round per --receipt-scan-s; a page
        found gone becomes a candidate (the master evicted it, a load removed it, its saver's message was lost)."""
        if self._exist is None or self.receipt_scan_s <= 0 or not self.receipts:
            self._scan_at = now
            return
        if self._scan_at is None:
            self._scan_at = now
            return
        budget = self._scan_carry + len(self.receipts) * max(0.0, now - self._scan_at) / self.receipt_scan_s
        self._scan_at = now
        take = int(min(budget, RECEIPT_SCAN_MAX, len(self.receipts)))
        self._scan_carry = min(budget - take, float(RECEIPT_SCAN_MAX))
        if take <= 0:
            return
        pages = list(itertools.islice(self.receipts, take))
        for page in pages:
            self.receipts.move_to_end(page)
        probe = [page for page in pages if page not in self.receipt_absent]
        if not probe:
            return
        answers = self._probe_pages(probe)
        if answers is None:
            return
        self.receipt_stats["scanned"] += len(probe)
        for page, answer in zip(probe, answers):
            if answer == 0:
                self.receipt_stats["orphans"] += 1
                self._mark_absent(page, now)

    def _sweep_receipts(self, now: float) -> None:
        """The window pages a save's endpoint GC retired, once due: a page no retained end holds again is removed (the
        worker has usually done so: "not found"), which makes it a candidate (`_follow_receipts`); a leased one is
        retried as garbage."""
        sweep = self.receipt_sweep
        keys = []
        while sweep and sweep[0][0] <= now:
            _, page = sweep.popleft()
            if page not in self.receipts:
                continue
            key = self._page_key(page)
            if self._held(key):
                self.receipt_stats["sweep_held"] += 1
                continue
            keys.append(key)
        if not keys:
            return
        self.receipt_stats["swept_pages"] += len(keys)
        for key, rc in zip(keys, self._remove_keys(keys)):
            if rc in IN_USE:
                self.garbage[key] = (now + GARBAGE_RETRY_S, 0)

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
        if "rid" in header:
            # Its request is named (lru_rules.py, inflight.py): the end holds the request's path from now on, and its
            # generation's finish re-ages it.
            try:
                rid, origin = int(header["rid"]), int(header.get("o", 0))
            except (TypeError, ValueError):
                self.stats["malformed"] += 1
            else:
                self.holds.end((origin, rid), landed=True)
                self.refresh.saved(rid, unit)
        if self.garbage:
            # A save stored (or found) these keys again for a retained end: they are no longer garbage.
            for key in self.index.keys_of(unit) & self.garbage.keys():
                self.garbage.pop(key, None)
        if self.index.last_retired is not None:
            self.leases.rebind(*self.index.last_retired)
            self.index.last_retired = None
        if self.index.last_released and self.receipts:
            # The worker's endpoint GC removes these window pages; their receipts are swept once it has.
            due = self._clock() + self.receipt_sweep_s
            for group, block_hash in self.index.last_released:
                page = self._page_of(self.index.key(group, block_hash))
                if page is not None and page in self.receipts:
                    self.receipt_sweep.append((due, page))
        self.index.last_released = []
        lease = header.get("lease")
        if lease is not None and bool(header.get("clean")):
            try:
                lease_id, floor = int(lease["id"]), int(lease["from"])
            except (KeyError, TypeError, ValueError):
                self.stats["malformed"] += 1
                return
            self.leases.grant(lease_id, floor, unit, int(header.get("rank", -1)), self._clock())

    def rule_message(self, tag: bytes, header: dict, blob: bytes) -> None:
        """A decode-end refresh from the frontend (REFRESH_MAGIC, lru_rules.py) or an in-flight hold from a context
        rank (HOLD_MAGIC, inflight.py)."""
        if tag == REFRESH_MAGIC:
            try:
                ids = [int(request_id) for request_id in header["ids"]]
            except (KeyError, TypeError, ValueError):
                self.stats["malformed"] += 1
                return
            for request_id in ids:
                self.refresh.finished(request_id)
            return
        ended = self.holds.message(header, blob)
        if ended is not None:
            self._give_back(ended)

    def _give_back(self, hold) -> None:
        """A hold was released without its end (protect mode): remove the blocks it alone kept in the pool."""
        orphans = self.holds.orphans(hold)
        if not orphans or not self.index.namespaces:
            return
        groups = self.index.global_groups
        keys = [self.index.key(g, block_hash) for block_hash in orphans for g in groups]
        now = self._clock()
        for key, rc in zip(keys, self._remove_keys(keys)):
            if rc == 0:
                self.holds.stats["orphans_removed"] += 1
            elif rc in IN_USE:
                self.garbage[key] = (now + GARBAGE_RETRY_S, 0)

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
        """`batch_remove(keys)`; the checksum receipts of every page it removed (or found gone) go right after."""
        if not keys:
            return []
        try:
            answers = [int(rc) for rc in self._remove(keys)]
        except Exception as exc:  # noqa: BLE001 - a failed RPC removes nothing; the next pass retries
            self.stats["errors"] += 1
            logger.warning(f"mooncake-store evictor: batch_remove failed: {type(exc).__name__}: {exc}")
            return [OBJECT_HAS_LEASE] * len(keys)
        self._follow_receipts(keys, answers)
        return answers

    def _retry_garbage(self, now: float) -> None:
        due = [k for k, (at, _) in self.garbage.items() if at <= now]
        if due and self.holds.refs:
            due = self._garbage_past_holds(due, now)
        for key, rc in zip(due, self._remove_keys(due)):
            at, tries = self.garbage.pop(key)
            if rc == 0:
                self.stats["garbage_removed"] += 1
            elif rc in IN_USE and tries + 1 < GARBAGE_MAX_TRIES:
                self.garbage[key] = (now + GARBAGE_RETRY_S, tries + 1)
            elif rc in IN_USE:
                self.stats["garbage_given_up"] += 1

    def _garbage_past_holds(self, due: List[str], now: float) -> List[str]:
        """The due garbage keys minus the full-attention ones an in-flight hold covers: protect mode keeps them (no
        longer garbage: a request relies on them); count mode removes them as before and remembers it."""
        fa_prefixes = {self.index.namespaces[g] for g in self.index.global_groups if g in self.index.namespaces}
        out, held = [], []
        for key in due:
            prefix, _, tail = key.rpartition("/")
            if prefix in fa_prefixes and len(tail) == 2 * HASH_DIGEST_BYTES:
                block_hash = bytes.fromhex(tail)
                if self.holds.pinned(block_hash):
                    held.append(block_hash)
                    if self.holds.protect:
                        self.garbage.pop(key, None)
                        self.holds.stats["garbage_kept"] += 1
                        continue
            out.append(key)
        self.holds.note_removed(held, now)
        return out

    def evict_unit(self, unit: EndpointUnit, now: float) -> Optional[int]:
        """Evict one unit, commit first. Returns the bytes freed, or None if it is in use (nothing removed)."""
        done = self._remove_unit(unit, now)
        if done is None:
            return None
        freed, plan = done
        self.stats["units_evicted"] += 1
        self.stats["removed_bytes"] += freed
        self.stats["max_unit_bytes"] = max(self.stats["max_unit_bytes"], freed)
        self.period_max_unit_bytes = max(self.period_max_unit_bytes, freed)
        if unit.clean and not self.index.is_small(unit) and self.ages.add(now - unit.stamp) and self.demote_small_ratio:
            # The small-end lead follows the measured horizon (lru_rules.py).
            self.index.demote_small_s = self.demote_small_ratio * self.ages.median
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
        # In-flight holds (inflight.py): what a pin kept, or (count mode) the held blocks this removes.
        self.holds.stats["kept_blocks"] += plan.kept
        if self.holds.refs and 0 <= plan.fa_from < unit.end:
            self.holds.note_removed((unit.hash_at(b) for b in range(plan.fa_from, unit.end)), now)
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
        if self.receipt_sweep:
            self._sweep_receipts(now)
        if self.receipt_due:
            self._receipt_checks(now)
        self._scan_receipts(now)
        self.leases.expire(now)
        self.refresh.expire(now)
        self.holds.expire(now)
        allocated, capacity = self._fill()
        if capacity <= 0 or allocated <= self.high * capacity:
            return 0
        need = allocated - self.low * capacity
        # Leased blocks first (a generation rank holds a copy and puts back what went), then demoted ends (a context
        # rank's L1 holds a copy), then whole ends by LRU.
        freed = self.leases.evict(need, now, self._remove_keys, self.between)
        if freed < need:
            freed += self._evict_demoted(need - freed)
        in_use = []
        for count in range(self.max_units_per_pass):
            if freed >= need:
                break
            if self.between is not None and count and count % 16 == 0:
                self.between()
            unit = self.index.next_victim()
            if unit is None:
                break
            if self.leases.holds(unit.uid):
                # A generation rank holds (or is putting back) its blocks: the conversation is in flight.
                self.stats["skipped_leased"] += 1
                in_use.append(unit)
                continue
            got = self.evict_unit(unit, now)
            if got is None:
                self.stats["refused_in_use"] += 1
                in_use.append(unit)
            else:
                freed += got
        self.index.keep(in_use)
        return freed

    def relay(self, header: dict, blob: bytes = b"") -> Optional[Tuple[dict, bytes]]:
        """A generation rank's relay message (gen_relay.py): `release` gets a reply, `landed` and `drop` none."""
        now = self._clock()
        op = header.get("op")
        try:
            if op == "describe":
                return {"status": "ok", "now": now, "leases": self.leases.describe([int(i) for i in header["ids"]]),
                        "relays_alive": self.leases.relay_alive(now), "stats": dict(self.leases.stats)}, b""
            if op in ("alive", "bye"):
                self.leases.heard(int(header["rank"]), now, alive=op == "alive")
                return None
            lease_id = int(header["id"])
            if op == "release":
                return self.leases.release(lease_id, int(header.get("blocks", 0)), now)
            if op == "landed":
                self.leases.landed(lease_id, [(int(lo), int(hi)) for lo, hi in header.get("failed", ())], now)
                return None
            if op == "drop":
                self.leases.drop(lease_id, now)
                return None
        except (KeyError, TypeError, ValueError):
            pass
        self.stats["malformed"] += 1
        return ({"status": "malformed"}, b"") if op in ("release", "describe") else None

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
            + (f" receipt_pages={len(self.receipts)}" if self.receipt_stats["received"] else "")
            + (f" holds={len(self.holds.holds)} held_blocks={len(self.holds.refs)}"
               if self.holds.stats["holds"] else "")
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
            + (f"; {self.leases.report()}, LRU skipped {s['skipped_leased']} leased ends"
               if self.leases.stats["granted"] or self.leases.stats["release_unknown"] else "")
            + self._receipt_report()
            + self._largest_end_report()
            + self._clock_report()
        )

    def _clock_report(self) -> str:
        """The LRU clock (lru_rules.py) and the in-flight holds (inflight.py), when they have anything to say."""
        out = ""
        ages = self.ages
        if ages.median is not None:
            out += f"; median LRU eviction age {ages.median:.0f} s (last {len(ages.ages)} ordinary ends evicted)"
            if self.demote_small_ratio:
                out += (f", small-end lead {self.index.demote_small_s:.0f} s = {self.demote_small_ratio:g} x the "
                        "median")
        refresh = self.refresh.stats
        if refresh["saved"] or refresh["unknown"] or refresh["early"]:
            out += f"; {self.refresh.report()}"
        if self.holds.stats["holds"] or self.holds.stats["malformed"]:
            out += f"; {self.holds.report()}"
        return out

    def _receipt_report(self) -> str:
        r = self.receipt_stats
        if not r["received"]:
            return ""
        return (f"; checksum receipts: announced {r['received']} ({r['unstored']} of unstored pages), pages tracked "
                f"{len(self.receipts)}, absent pages {r['absent']} ({len(self.receipt_absent)} pending, back "
                f"{r['back']}), removed {r['removed']} (gone {r['gone']}, leased {r['leased']}), put back {r['reput']} "
                f"(failed {r['reput_failed']}), forgotten {r['forgotten']}, scanned {r['scanned']} (orphans "
                f"{r['orphans']}, probe failures {r['probe_failed']}), swept pages {r['swept_pages']} (held again "
                f"{r['sweep_held']}, {len(self.receipt_sweep)} pending)")

    def _largest_end_report(self) -> str:
        """The largest end LRU evicted in this period and in the run (resets the period)."""
        period, self.period_max_unit_bytes = self.period_max_unit_bytes, 0
        if not self.stats["units_evicted"]:
            return ""
        return (f"; largest end evicted {period / (1 << 30):.2f} GiB this period, "
                f"{self.stats['max_unit_bytes'] / (1 << 30):.2f} GiB in the run")


def _bind(socket, bind: str) -> int:
    base, _, port = bind.rpartition(":")
    if int(port) == 0:
        return socket.bind_to_random_port(base)
    socket.bind(bind)
    return int(port)


def _write_address_file(address_file: str, port: int) -> None:
    host = local_address()
    tmp = f"{address_file}.tmp"
    with open(tmp, "w") as handle:
        handle.write(f"{host}:{port} {os.environ.get('SLURM_JOB_ID', '')}\n")
    os.replace(tmp, address_file)


def handle_relay_frames(evictor: PoolEvictor, frames: List[bytes]) -> Optional[List[bytes]]:
    """One ROUTER message [identity, b"", RELAY_MAGIC, header(, blob)]: the reply frames, or None (no reply)."""
    if len(frames) < 4 or frames[1] != b"" or frames[2] != RELAY_MAGIC:
        evictor.stats["malformed"] += 1
        return None
    try:
        header = json.loads(frames[3])
    except ValueError:
        evictor.stats["malformed"] += 1
        return None
    answer = evictor.relay(header, frames[4] if len(frames) > 4 else b"")
    if answer is None:
        return None
    reply, blob = answer
    reply["seq"] = header.get("seq")
    return [frames[0], b"", RELAY_MAGIC, json.dumps(reply, separators=(",", ":")).encode(), blob]


def serve(evictor: PoolEvictor, bind: str, *, interval: float, stop: Optional[threading.Event] = None,
          address_file: Optional[str] = None, fill: Optional[Callable[[], Tuple[int, int]]] = None,
          relay_bind: Optional[str] = None, relay_address_file: Optional[str] = None) -> None:
    """Take endpoint messages and run an eviction pass every `interval` seconds until `stop` is set.

    With `relay_bind` (gen relay), also answer generation ranks' lease releases on a ROUTER socket there, between
    passes, so a reply always reflects every removal made so far.
    """
    import zmq

    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.setsockopt(zmq.RCVHWM, 0)
    pull.setsockopt(zmq.LINGER, 0)
    port = _bind(pull, bind)
    if address_file:
        _write_address_file(address_file, port)
    router = None
    if relay_bind:
        router = context.socket(zmq.ROUTER)
        router.setsockopt(zmq.RCVHWM, 0)
        router.setsockopt(zmq.SNDHWM, 0)
        router.setsockopt(zmq.LINGER, 0)
        relay_port = _bind(router, relay_bind)
        if relay_address_file:
            _write_address_file(relay_address_file, relay_port)
        budget = evictor.leases.budget_bytes_per_s / (1 << 30)
        _note(f"mooncake-store evictor: gen relay leases answered on port {relay_port} (TTL {evictor.leases.ttl_s:g} "
              f"s, relay TTL {evictor.leases.relay_ttl_s:g} s, first sweep {evictor.leases.min_age_s:g} s after the "
              f"grant, budget {f'{budget:g} GiB/s' if budget else 'unlimited'})")
    _note(
        f"mooncake-store evictor started: listening on port {port}, high {evictor.high}, low {evictor.low}, "
        f"pass every {interval:g}s, removes with force=False only"
        + (f", small-unit demotion: ends under {evictor.index.demote_small_tokens} tokens ordered "
           f"{evictor.index.demote_small_s:g} s older" if evictor.index.demote_small_tokens else "")
        + (f" until the median eviction age is measured, then {evictor.demote_small_ratio:g} x it"
           if evictor.demote_small_ratio else "")
        + f", in-flight holds (if context ranks send them): {evictor.holds.mode}"
    )
    poller = zmq.Poller()
    poller.register(pull, zmq.POLLIN)

    def answer_relays() -> None:
        while True:
            try:
                frames = router.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            reply = handle_relay_frames(evictor, frames)
            if reply is not None:
                router.send_multipart(reply)

    if router is not None:
        poller.register(router, zmq.POLLIN)
        evictor.between = answer_relays
    #: Feedback sockets, one per holding rank's address (a DEMOTE's "reply").
    replies: Dict[str, object] = {}
    next_pass = time.monotonic() + interval
    next_report = time.monotonic() + STATS_PERIOD_S
    next_index = time.monotonic() + INDEX_PERIOD_S
    try:
        while stop is None or not stop.is_set():
            timeout_ms = max(0, int((next_pass - time.monotonic()) * 1e3))
            ready = dict(poller.poll(timeout_ms))
            if pull in ready:
                while True:
                    try:
                        frames = pull.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if len(frames) != 3 or frames[0] not in (MAGIC, DEMOTE_MAGIC, UNDEMOTE_MAGIC, RECEIPT_MAGIC,
                                                             REFRESH_MAGIC, HOLD_MAGIC):
                        evictor.stats["malformed"] += 1
                        continue
                    if frames[0] in (REFRESH_MAGIC, HOLD_MAGIC):
                        try:
                            header = json.loads(frames[1])
                        except ValueError:
                            evictor.stats["malformed"] += 1
                            continue
                        evictor.rule_message(frames[0], header, frames[2])
                        continue
                    if frames[0] == RECEIPT_MAGIC:
                        evictor.receive_receipts(json.loads(frames[1]), frames[2])
                        continue
                    if frames[0] == DEMOTE_MAGIC:
                        evictor.demote(json.loads(frames[1]))
                        continue
                    if frames[0] == UNDEMOTE_MAGIC:
                        evictor.undemote(json.loads(frames[1]), frames[2])
                        continue
                    evictor.receive(json.loads(frames[1]), frames[2])
            if router is not None and router in ready:
                answer_relays()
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
        evictor.between = None
        for sender in replies.values():
            sender.close(linger=0)
        pull.close(linger=0)
        if router is not None:
            router.close(linger=0)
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
    parser.add_argument("--demote-small-ratio", type=float, default=0.0,
                        help="order small ends (--demote-small-tokens) this fraction of the measured median LRU "
                             "eviction age older instead of --demote-small-s, which stays the lead until enough "
                             "evictions are measured (0: off; lru_rules.py)")
    parser.add_argument("--inflight-holds", choices=HOLD_MODES, default="count",
                        help="what the context ranks' in-flight holds (TRTLLM_MOONCAKE_STORE_INFLIGHT_HOLD) do: count "
                             "= the chain-break counters only; protect = also keep every full-attention block an "
                             "in-flight request relies on (inflight.py)")
    parser.add_argument("--hold-ttl-s", type=float, default=DEFAULT_HOLD_TTL_S,
                        help="an in-flight hold whose request's end never arrives is dropped after this long, removing "
                             "nothing (its request may still be running)")
    parser.add_argument("--relay-bind", default="",
                        help="gen relay: ZMQ ROUTER endpoint generation ranks release their leases on (e.g. "
                             "tcp://0.0.0.0:0; empty: off, leases context ranks send are still honoured but expire)")
    parser.add_argument("--relay-address-file",
                        help="write '<host>:<port> <job>' of --relay-bind here "
                             "(TRTLLM_MOONCAKE_STORE_GEN_RELAY_EVICTOR=file:<it>)")
    parser.add_argument("--lease-ttl-s", type=float, default=1800.0,
                        help="a lease nobody released after this long is dropped (its unit marked unclean if "
                             "blocks went)")
    parser.add_argument("--relay-ttl-s", type=float, default=60.0,
                        help="a released lease whose relay did not land after this long counts as failed")
    parser.add_argument("--lease-min-age-s", type=float, default=DEFAULT_LEASE_MIN_AGE_S,
                        help="no lease is swept before this long after its grant: set it to the master's "
                             "--default_kv_lease_ttl (s), the read lease the context rank's own lookup and save probes "
                             "put on the request's blocks")
    parser.add_argument("--relay-liveness-s", type=float, default=DEFAULT_RELAY_LIVENESS_S,
                        help="grant leases only while a generation relay said alive within this many seconds "
                             "(0: always)")
    parser.add_argument("--receipt-cap", type=int, default=DEFAULT_RECEIPT_CAP,
                        help="checksum receipts: pages whose receipts the evictor remembers at most (oldest forgotten "
                             "first; a forgotten receipt stays in the pool)")
    parser.add_argument("--receipt-sweep-s", type=float, default=DEFAULT_RECEIPT_SWEEP_S,
                        help="checksum receipts: seconds after a save retired a window (endpoint GC) before the "
                             "evictor removes its pages (if the worker has not), which makes them candidates")
    parser.add_argument("--receipt-grace-s", type=float, default=DEFAULT_RECEIPT_GRACE_S,
                        help="checksum receipts: seconds a page must stay absent before its receipts are removed")
    parser.add_argument("--receipt-scan-s", type=float, default=DEFAULT_RECEIPT_SCAN_S,
                        help="checksum receipts: seconds per round of the scan for pages gone without the evictor "
                             "knowing (0: off)")
    parser.add_argument("--lease-budget-gibps", type=float, default=0.0,
                        help="at most this many GiB/s of leased blocks removed (= relay traffic); 0: no limit")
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

    def exist(keys: List[str]) -> List[int]:
        return list(store.batch_is_exist(keys))

    from .store_health import replicate_config

    receipt_pin = replicate_config(hard_pin=True)

    def put_receipt(name: str, fold: int) -> bool:
        """Put one checksum receipt back (8 bytes: the fold, informational), hard-pinned; True when it is there."""
        import struct

        value = struct.pack("<Q", int(fold) & ((1 << 64) - 1))
        rc = store.put(name, value, receipt_pin) if receipt_pin is not None else store.put(name, value)
        return rc == 0 or list(store.batch_is_exist([name]))[0] == 1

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
                          demote_small_s=args.demote_small_s, lease_ttl_s=args.lease_ttl_s,
                          relay_ttl_s=args.relay_ttl_s, lease_budget_gibps=args.lease_budget_gibps,
                          lease_min_age_s=args.lease_min_age_s, relay_liveness_s=args.relay_liveness_s,
                          receipt_cap=args.receipt_cap, receipt_sweep_s=args.receipt_sweep_s,
                          receipt_grace_s=args.receipt_grace_s, receipt_scan_s=args.receipt_scan_s, exist=exist,
                          put_receipt=put_receipt, demote_small_ratio=args.demote_small_ratio,
                          inflight_holds=args.inflight_holds, hold_ttl_s=args.hold_ttl_s)
    try:
        serve(evictor, args.bind, interval=args.interval, address_file=args.address_file, fill=fill,
              relay_bind=args.relay_bind or None, relay_address_file=args.relay_address_file)
    finally:
        store.close()


if __name__ == "__main__":
    main()
