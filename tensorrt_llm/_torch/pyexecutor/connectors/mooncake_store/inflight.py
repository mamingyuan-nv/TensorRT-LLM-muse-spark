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
"""In-flight holds and the chain-break counters of the pool evictor (eviction.py).

INFLIGHT_HOLD_ENV=1 on the context ranks sends the holds; --inflight-holds on the evictor says what they do. Default
off: no message, nothing changes.

Why. A context request relies on full-attention blocks it does not write itself: the prefix its lookup found stored
(the part it loads and, after a window miss, the part it recomputes but its save dedupe leaves out) and any block its
save thread finds already stored when it puts (another writer's copy). The evictor's index learns that the request
needs them only when the request's own prompt end arrives, once its last save landed: for a long prefill a minute
after its lookup, while the Mooncake master's read lease protects the found keys for only a few seconds. If the end
that holds those blocks is evicted meanwhile (or a leased key of an evicted end is retried as garbage), they are
removed, and the request's end is indexed over the holes: the conversation's next turn finds its chain broken although
it was saved seconds earlier. Offline, in the GL10 / GL11 continuations that lost their chain although its end was
saved < 240 s before (228 / 279 tokens per request; dep_kvcm/05_tests/v4/cache_rules/chain_break_offline.py), the
previous turn's saves had always landed before the next turn arrived; the break sat inside blocks the previous turn
relied on without writing them (190 / 219), and that turn had mostly come back after an idle near the LRU horizon,
its chain under eviction while it ran.

Holds. At its lookup a context rank sends one HOLD message per request: its prompt path (the chain hashes of its blocks
up to its prompt end), the block where its lookup's full-attention hit stopped, and its request id. The evictor counts
holds per block apart from the retained ends' references (`UnitIndex.block_refs`, which the index report counts as
pool bytes). A hold ends when the request's endpoint arrives (its end holds the path from then on), when its rank says
it finished without listing an end (op "release"), or after --hold-ttl-s (then it is only dropped: its request may
still be running -- a cold start queues requests past 10 minutes, KC5 2116707 had 21 over 600 s and GL16-11 2116487 16).
  * --inflight-holds count (the default): bookkeeping for the counters only; nothing is kept that would have gone.
  * --inflight-holds protect: a held block is in no removal plan (an LRU end's full-attention suffix, a demotion, a
    lease sweep) and no held key is retried as garbage. A released hold (its request finished without an end) gives
    back the blocks of its path that no retained end and no other hold references (kept for it, or written by it, and
    named by no index entry): they are removed. An expired hold removes nothing: if its request is still running, its
    blocks are what its end will name.

Chain-break counters. When a hold arrives, the block where its lookup's full-attention hit stopped is classified:
  * removed_in_flight: the evictor removed it while another in-flight request held it (count mode; protect prevents
    it), so that request's end was indexed over the hole. Each such removal explains the first lookup that meets it.
  * not_landed: another in-flight request will still write it: its saves have not reached the evictor yet.
  * indexed_absent: a retained end's path holds it, yet the pool did not: lost outside the evictor's own removals (the
    master's own eviction, a page a load found bad and removed, a save that dropped pages).
  * unindexed: nothing references it: new content, or its end was evicted by the LRU (an ordinary miss).
A lookup whose hit reached its last candidate block, or whose stop is unknown (an answer the router's probe seeded), is
not classified. Every class but `unindexed` is also logged with the request id (the context ledger's req=), so the
counters can be joined with the ledger and the client records offline.
"""

import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from tensorrt_llm.logger import logger

from .keys import HASH_DIGEST_BYTES

__all__ = [
    "BREAK_CLASSES",
    "DEFAULT_HOLD_TTL_S",
    "HOLD_MAGIC",
    "HOLD_MODES",
    "INFLIGHT_HOLD_ENV",
    "Hold",
    "InflightHolds",
    "hold_message",
    "release_message",
]

#: "1" on the context ranks: every request sends a HOLD at its lookup (needs the pool evictor, EVICTOR_ENV).
INFLIGHT_HOLD_ENV = "TRTLLM_MOONCAKE_STORE_INFLIGHT_HOLD"
#: Context rank -> evictor (its PULL socket): frames [tag, JSON header, path], the header
#: {"op": "hold", "o": the sender's origin, "rid": request id, "rank", "end": prompt end block, "write": first block the
#: request writes, "stop": where its full-attention hit stopped (-1: unknown)} with the chain hashes of blocks
#: [0, end) as the path; or {"op": "release", "o", "rid", "rank"} with an empty path.
HOLD_MAGIC = b"mooncake-store-hold/1"
HOLD_MODES = ("count", "protect")
#: A hold whose end never arrives is dropped after this long, removing nothing. In steady state a request is in flight
#: for at most about two minutes (queueing plus the longest prefill), but cold starts queue them longer: GL16-11
#: (2116487) had 13 warmup and 3 scored requests with TTFT > 600 s (longest 723 s), KC5 (2116707) 21 (longest 996 s).
DEFAULT_HOLD_TTL_S = 1200.0
#: Count mode: blocks removed while held are remembered this long, at most this many (oldest first).
REMOVED_KEEP_S = 600.0
REMOVED_CAP = 1 << 20
BREAK_CLASSES = ("removed_in_flight", "not_landed", "indexed_absent", "unindexed")
#: Chain-break log lines per minute at most (the rest are counted only).
BREAK_LOG_PER_MIN = 600

_W = HASH_DIGEST_BYTES


def hold_message(*, origin: int, request_id: int, rank: int, path: bytes, end: int, write_from: int,
                 stop: int) -> List[bytes]:
    """The frames of one hold: `path` is the chain hashes of blocks [0, end) concatenated."""
    header = {"op": "hold", "o": int(origin), "rid": int(request_id), "rank": int(rank), "end": int(end),
              "write": int(write_from), "stop": int(stop)}
    return [HOLD_MAGIC, json.dumps(header, separators=(",", ":")).encode(), bytes(path)]


def release_message(*, origin: int, request_id: int, rank: int) -> List[bytes]:
    """The frames of one release: the request finished without listing a prompt end."""
    header = {"op": "release", "o": int(origin), "rid": int(request_id), "rank": int(rank)}
    return [HOLD_MAGIC, json.dumps(header, separators=(",", ":")).encode(), b""]


@dataclass
class Hold:
    """One in-flight request's hold: the chain hashes of its prompt's blocks [0, end), and the first it writes."""

    hashes: List[bytes]
    write_from: int
    at: float
    rank: int = -1

    @property
    def end(self) -> int:
        return len(self.hashes)


class InflightHolds:
    """The evictor's in-flight holds over its `UnitIndex` (`index.block_refs`): references per held block, what the
    in-flight requests will still write, and the chain-break counters. Pure bookkeeping; removals are the evictor's."""

    def __init__(self, index, *, mode: str = "count", ttl_s: float = DEFAULT_HOLD_TTL_S, clock=time.monotonic):
        if mode not in HOLD_MODES:
            raise ValueError(f"--inflight-holds must be one of {', '.join(HOLD_MODES)}, got {mode!r}")
        if ttl_s <= 0:
            raise ValueError(f"--hold-ttl-s must be > 0, got {ttl_s}")
        self.index = index
        self.mode = mode
        self.protect = mode == "protect"
        self.ttl_s = float(ttl_s)
        self._clock = clock
        #: (sender origin, request id) -> its hold, oldest first.
        self.holds: "OrderedDict[Tuple[int, int], Hold]" = OrderedDict()
        #: Full-attention block chain hash -> live holds whose path holds it.
        self.refs: Dict[bytes, int] = {}
        #: Chain hash -> live holds that will still write the block (from their stop on).
        self.pending: Dict[bytes, int] = {}
        #: Count mode: blocks the evictor removed while a hold covered them -> when, oldest first.
        self.removed: "OrderedDict[bytes, float]" = OrderedDict()
        self.breaks: Dict[str, int] = {name: 0 for name in BREAK_CLASSES}
        self.stats: Dict[str, int] = {
            "holds": 0, "relookups": 0, "unstopped": 0, "landed": 0, "released": 0, "expired": 0,
            "unknown_releases": 0, "malformed": 0, "removed_held_blocks": 0, "kept_blocks": 0, "garbage_kept": 0,
            "orphans_removed": 0,
        }
        self._log_minute = 0.0
        self._logged = 0
        self.log_suppressed = 0

    def pinned(self, block_hash: bytes) -> bool:
        """Whether a live hold covers this full-attention block (`UnitIndex.pinned` in protect mode)."""
        return block_hash in self.refs

    # ---- messages ----

    def message(self, header: dict, path: bytes) -> Optional[Hold]:
        """One HOLD message. Returns a hold that ended without its end (op "release"), for the evictor to clean up."""
        try:
            op = header["op"]
            key = (int(header.get("o", 0)), int(header["rid"]))
            if op == "release":
                return self.end(key, landed=False)
            if op != "hold":
                raise ValueError(f"op {op!r}")
            end = int(header["end"])
            if end <= 0 or len(path) < end * _W:
                raise ValueError(f"a path of {len(path)} B for end {end}")
            write_from = min(max(0, int(header.get("write", 0))), end)
            stop = int(header.get("stop", -1))
            rank = int(header.get("rank", -1))
        except (KeyError, TypeError, ValueError):
            self.stats["malformed"] += 1
            return None
        hold = Hold([bytes(path[b * _W:(b + 1) * _W]) for b in range(end)], write_from, self._clock(), rank)
        old = self.holds.get(key)
        if old is None:
            self._classify(hold, stop, key[1])
        else:
            # The request looked up again (it was reset and scheduled anew): the same path, one hold.
            self.stats["relookups"] += 1
        self._count(hold, +1)
        if old is not None:
            self._count(old, -1)
        self.holds[key] = hold
        self.holds.move_to_end(key)
        self.stats["holds"] += 1
        return None

    def end(self, key: Tuple[int, int], *, landed: bool) -> Optional[Hold]:
        """End the hold of `key`: its end was indexed (`landed`), or it finished without one (the hold is returned)."""
        hold = self.holds.pop(key, None)
        if hold is None:
            if not landed:
                self.stats["unknown_releases"] += 1
            return None
        self._count(hold, -1)
        self.stats["landed" if landed else "released"] += 1
        return None if landed else hold

    def expire(self, now: float) -> None:
        """Drop holds older than the TTL, removing nothing for them (their request may still be running: what they kept
        is what its end will name); forget old removal records."""
        holds = self.holds
        while holds:
            _, hold = next(iter(holds.items()))
            if now - hold.at <= self.ttl_s:
                break
            holds.popitem(last=False)
            self._count(hold, -1)
            self.stats["expired"] += 1
        removed = self.removed
        while removed and now - next(iter(removed.values())) > REMOVED_KEEP_S:
            removed.popitem(last=False)

    # ---- the evictor's removals ----

    def note_removed(self, hashes: Iterable[bytes], now: float) -> None:
        """Count mode: the evictor is removing these blocks; those a live hold covers are remembered."""
        if self.protect or not self.refs:
            return
        refs, removed = self.refs, self.removed
        for block_hash in hashes:
            if block_hash in refs:
                removed[block_hash] = now
                removed.move_to_end(block_hash)
                self.stats["removed_held_blocks"] += 1
        while len(removed) > REMOVED_CAP:
            removed.popitem(last=False)

    def orphans(self, hold: Hold) -> List[bytes]:
        """Protect mode, after `hold` was released (its request finished without an end): the blocks of its path that
        no retained end and no live hold references -- kept for it while their end was evicted, or written by it --
        which no index entry will ever name. The evictor removes them."""
        if not self.protect:
            return []
        refs = self.index.block_refs
        return [h for h in hold.hashes if not refs.get(h) and h not in self.refs]

    # ---- internals ----

    def _classify(self, hold: Hold, stop: int, request_id: int) -> None:
        if not 0 <= stop < hold.end:
            self.stats["unstopped"] += 1
            return
        block_hash = hold.hashes[stop]
        if self.removed.pop(block_hash, None) is not None:
            kind = "removed_in_flight"
        elif self.pending.get(block_hash):
            kind = "not_landed"
        elif self.index.block_refs.get(block_hash):
            kind = "indexed_absent"
        else:
            kind = "unindexed"
        self.breaks[kind] += 1
        if kind != "unindexed":
            self._log(kind, request_id, hold, stop)

    def _log(self, kind: str, request_id: int, hold: Hold, stop: int) -> None:
        now = time.monotonic()
        if now - self._log_minute >= 60.0:
            self._log_minute, self._logged = now, 0
        if self._logged >= BREAK_LOG_PER_MIN:
            self.log_suppressed += 1
            return
        self._logged += 1
        logger.info(f"mooncake-store evictor chain break: {kind} req={request_id} rank={hold.rank} stop={stop} "
                    f"end={hold.end} block={hold.hashes[stop].hex()[:12]} t={time.time():.3f}")

    def _count(self, hold: Hold, delta: int) -> None:
        for table, hashes in ((self.refs, hold.hashes), (self.pending, hold.hashes[hold.write_from:])):
            for block_hash in hashes:
                count = table.get(block_hash, 0) + delta
                if count > 0:
                    table[block_hash] = count
                else:
                    table.pop(block_hash, None)

    def report(self) -> str:
        s, b = self.stats, self.breaks
        return (f"in-flight holds ({self.mode}): live {len(self.holds)} over {len(self.refs)} blocks; held "
                f"{s['holds']} (relookups {s['relookups']}), ended landed {s['landed']} / released {s['released']} / "
                f"expired "
                f"{s['expired']} (unknown releases {s['unknown_releases']}); chain breaks at the lookup stop: removed "
                f"in flight {b['removed_in_flight']}, not landed {b['not_landed']}, indexed but absent "
                f"{b['indexed_absent']}, unindexed {b['unindexed']} (no stop {s['unstopped']}); held blocks removed "
                f"{s['removed_held_blocks']}, kept {s['kept_blocks']}, garbage kept {s['garbage_kept']}, orphans "
                f"removed {s['orphans_removed']}; malformed {s['malformed']}"
                + (f", log lines suppressed {self.log_suppressed}" if self.log_suppressed else ""))
