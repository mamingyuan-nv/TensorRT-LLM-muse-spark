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
"""The context rank's side of the unified KV pool (spec 2.2-2.8, milestone M1 item 7).

`CtxPool` is one object per context rank between the Mooncake store connector's mainline hooks (scheduler.py and
worker.py call it only with TRTLLM_KV_POOL != off), the directory (through `DirectoryLink`, the one adapter to the
directory client), this machine's mover (`mover.MoverLink`) and the copy engine (`remote.BatchCopier`).

A request, stage by stage (spec 2.6):
1. Lookup-ahead. The first time the connector sees a request (the V2 scheduler's gate, an estimate, a reservation)
   `lookup_ahead` queues one `lookup` carrying the prompt's chain hashes, once; the lookup thread sends it and
   caches the answer: how far the full-attention blocks are owned contiguously from block 0 (host grains, or a
   generation rank that lands them by a time), which window-group blocks have a stored page on the chain, the
   version. The directory refreshes the units' ages and takes no read count. A timeout or "wait" leaves the request
   pending and is asked again: never "absent" (I5).
2. Admission. The V2 scheduler leaves a first chunk whose answer is not in out of the pass (`pending`: a bounded,
   counted wait, then one round later); the executor thread only reads the cached answer, and once the runtime
   confirms the reservation queues `bind` without waiting for it (`bind`; at most one call per request on the
   executor thread, I9 -- the executor thread never calls the directory itself, it only fills queues).
3. Load (a loader thread, `load`). The bind reply: read counts held on every slot read, move or copy decided per
   segment by the directory (2.2 rule 3), segments still landing "wait until t" (bounded, counted, asked again),
   never "absent". Then the copy engine copies straight from arena addresses -- this machine's arena over C2C,
   another machine's imported arena over NVLink (`remote.RemoteArenas`) -- into the request's pages, after the
   pages' release event, in batches with an event each, paced by the sources' token buckets only (2.5). Once those
   copies ran: `load_done`. Then the loaded pages (all, or TRTLLM_KV_POOL_READBACK's share) are copied back into
   this rank's check area and, once those copies ran, `readback` tasks go to the mover with the writer's
   signatures (I12). The load is reported finished only after the read-back copies ran, so no page of it is reused
   before its read-back copy read it.
4. Prefill (`snapshot`, the executor thread's `wait_for_save`). A pass's pages are copied, in the pass, into this
   machine's arena: full-attention pages into the rank's signing ring (`unique`: signed only, the ring range reused
   once the mover answered, I3) or into leased grains (`copy`: kept as their host owner); window snapshots and
   rewind tails into leased grains. Once the copies ran, `sign` tasks go to the mover, which answers `sig` /
   `win_landed` to the directory and to this rank. Which old end unit a new one supersedes is the directory's
   decision (I13): the rank only says where the new end is and which point it resumed from.
5. Hand-off. `send_completed_context` holds a request until its read-back verdict (`SendGate`, `verdict`); a bad one
   fails the request and sends `lost` (its unit is void). `release_transfer` success sends `handoff` with the
   generation peer copied in `_add_req_info` (`handoff_table`).
Every page-freeing path before the hand-off -- load failure restart, send failure, cancel, error, timeout (2.7) --
ends in `release`: in M1 the host copy stays pinned to the hand-off (I14), so nothing the directory owns is lost or
freed; the read counts and pins go back with a final `load_done`. A hand-off after that is void (I8).

The directory protocol this side relies on is in `DirectoryLink`'s doc. CUDA is never imported here: the worker
passes the stream orderings (`order_after`, `order_before`, `wait_ready`) as callables.
"""

import dataclasses
import heapq
import itertools
import os
import sys
import threading
import time
import weakref
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from . import settings as pool_settings
from .layout import PoolLayout
from .mover import pack_sigs
from .protocol import GRAIN_BYTES, HASH_BYTES, SEGMENT_BLOCKS, Grains, grains_for
from .remote import NotReady, plan_copies

__all__ = [
    "BindAnswer",
    "BoundPage",
    "CtxPool",
    "CtxTunables",
    "DirectoryLink",
    "GrainAllocator",
    "HandoffTable",
    "LoadResult",
    "LookupAnswer",
    "SendGate",
    "Verdict",
    "active",
    "gates_holding",
    "handoff_table",
    "resume_point",
]

#: Tunables, read once per process and only with the pool on (none of them is a switch).
ADMIT_WAIT_MS_ENV = "TRTLLM_KV_POOL_ADMIT_WAIT_MS"  # the gate's wait for pending lookups, per pass (5 ms)
ANSWER_TTL_S_ENV = "TRTLLM_KV_POOL_ANSWER_TTL_S"  # an answer older than this is asked again at the gate (10 s)
REQUEST_TIMEOUT_S_ENV = "TRTLLM_KV_POOL_REQUEST_TIMEOUT_S"  # one directory request (1 s)
BIND_TIMEOUT_S_ENV = "TRTLLM_KV_POOL_BIND_TIMEOUT_S"  # a bind the directory does not answer, at most (10 s)
BIND_WAIT_S_ENV = "TRTLLM_KV_POOL_BIND_WAIT_S"  # segments still landing, waited for at most (2 s)
VERIFY_TIMEOUT_S_ENV = "TRTLLM_KV_POOL_VERIFY_TIMEOUT_S"  # read-back verdicts, waited for at most (30 s)
CHECK_REGION_MIB_ENV = "TRTLLM_KV_POOL_CHECK_REGION_MIB"  # one read-back task's slice of the check area (64 MiB)
MOVER_SOCKET_ENV = "TRTLLM_KV_POOL_MOVER_SOCKET"  # this machine's mover socket (attached before the hello)
REPORT_INTERVAL_S = 60.0
LOG_FIRST = 20  # rate-limited warnings: the first ones, then every LOG_EVERY-th
LOG_EVERY = 1000


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else float(default)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number") from exc


@dataclasses.dataclass(frozen=True)
class CtxTunables:
    admit_wait_s: float = 0.005
    answer_ttl_s: float = 10.0
    request_timeout_s: float = 1.0
    bind_timeout_s: float = 10.0
    bind_wait_s: float = 2.0
    verify_timeout_s: float = 30.0
    retry_s: float = 0.02  # first retry delay of an unanswered request; doubled up to retry_max_s
    retry_max_s: float = 0.5
    arena_wait_s: float = 5.0  # another machine's arena not imported yet
    check_take_s: float = 30.0  # a free slice of the check area
    check_region_bytes: int = 64 << 20
    max_requests: int = 8192  # request states kept at most (oldest released first, counted)
    max_kept: int = 1024  # states kept for a request that runs again (`release(keep=True)`), oldest dropped first
    tombstones: int = 65536

    @classmethod
    def from_env(cls) -> "CtxTunables":
        return cls(admit_wait_s=_env_float(ADMIT_WAIT_MS_ENV, 5.0) / 1e3,
                   answer_ttl_s=_env_float(ANSWER_TTL_S_ENV, 10.0),
                   request_timeout_s=_env_float(REQUEST_TIMEOUT_S_ENV, 1.0),
                   bind_timeout_s=_env_float(BIND_TIMEOUT_S_ENV, 10.0),
                   bind_wait_s=_env_float(BIND_WAIT_S_ENV, 2.0),
                   verify_timeout_s=_env_float(VERIFY_TIMEOUT_S_ENV, 30.0),
                   check_region_bytes=int(_env_float(CHECK_REGION_MIB_ENV, 64.0) * (1 << 20)))


def _log(level: str, text: str) -> None:
    """Through tensorrt_llm's logger in an engine process, else stderr (this package also loads without it)."""
    try:
        from tensorrt_llm.logger import logger

        getattr(logger, level)(f"[kv-pool ctx] {text}")
    except Exception:  # noqa: BLE001
        print(f"[kv-pool ctx] {text}", file=sys.stderr, flush=True)


def _warn(counter: int, text: str) -> None:
    """A warning, rate-limited by its counter (the first LOG_FIRST, then every LOG_EVERY-th)."""
    if counter <= LOG_FIRST or counter % LOG_EVERY == 0:
        _log("warning", f"{text} ({counter} so far)")


# ---------------------------------------------------------------------------------------------------------------
# answers


@dataclasses.dataclass(frozen=True)
class LookupAnswer:
    """The directory's lookup answer for one request's chain, from block 0."""

    #: Full-attention blocks owned contiguously from block 0 (host grains, or a generation rank still landing them).
    fa_blocks: int
    #: Per window group, the blocks with a stored page on this chain (the union of the chain's window snapshots and
    #: rewind tails).
    windows: Mapping[int, FrozenSet[int]]
    #: (first, count, expected landing, wall-clock s) of the owned blocks still on a generation rank.
    landing: Tuple[Tuple[int, int, float], ...] = ()
    version: int = 0
    #: When it arrived (this process's monotonic clock).
    at: float = 0.0

    def window_blocks(self, group: int) -> FrozenSet[int]:
        return self.windows.get(int(group), frozenset())


@dataclasses.dataclass(frozen=True)
class BoundPage:
    """One page the bind gave: where its host copy is, the writer's signature, moved or copied (2.2 rule 3)."""

    group: int
    block: int
    runs: Tuple[Grains, ...]
    sig: int
    move: bool = False


@dataclasses.dataclass
class BindAnswer:
    """What the loader takes from a bind: `status` ok (every page bound), short (the directory's final answer has
    fewer blocks than its lookup: some page is gone), wait_timeout (a segment did not land in time) or unknown (the
    directory did not answer in time)."""

    bind: int
    status: str
    pages: Dict[Tuple[int, int], BoundPage] = dataclasses.field(default_factory=dict)
    version: int = 0
    detail: str = ""
    waited_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class LoadResult:
    ok: bool
    reoffer: bool = False  # the request may be offered a prefix again (a fresh lookup may well serve it)
    reason: str = ""
    pages: int = 0
    nbytes: int = 0
    readback_pages: int = 0


def _live_blocks(sinks: int, stale_end: int, lo: int, hi: int) -> List[int]:
    """Block ordinals in [lo, hi) a window still reads: its sinks and its tail (worker._live_blocks)."""
    return [*range(lo, min(sinks, hi)), *range(max(lo, sinks, stale_end), hi)]


def resume_point(first_block: int, fa_hit: int, stored: Mapping[int, FrozenSet[int]], *,
                 sink_blocks: Callable[[int], int], stale_end: Callable[[int, int], int], tokens_per_block: int,
                 rewind_tokens: int, fallback: bool = True) -> Tuple[int, Dict[int, int], str, int, Tuple[int, int]]:
    """Where a request resumes, from the directory's answer: (hit blocks from `first_block`, per window group the
    first block of the stored run ending at the hit, outcome, full-attention end, window pages (stored, needed) at
    that end) -- mainline's `MooncakeStoreConnectorWorker._find_prefix_hit` after its full-attention count, with
    `stored` the directory's window blocks instead of two probes.

    A window continues only at a complete window end: from the full-attention end back at most `rewind_tokens`, the
    first end whose every window group holds its sinks and live tail; with `fallback` (mainline's default), else
    the latest earlier end whose window is complete. `stale_end(group, history_tokens)` is the end of the group's
    stale range there (the cache's own life cycle)."""
    end = first_block + fa_hit
    if not stored or fa_hit <= 0:
        return max(0, fa_hit), {}, ("full" if fa_hit > 0 else "fa_miss"), end, (0, 0)

    def live(group: int, candidate: int) -> List[int]:
        return _live_blocks(sink_blocks(group), stale_end(group, candidate * tokens_per_block), first_block, candidate)

    def complete(candidate: int) -> bool:
        return all(set(live(g, candidate)) <= blocks for g, blocks in stored.items())

    def present_from(candidate: int) -> Dict[int, int]:
        out = {}
        for g, blocks in stored.items():
            block = candidate
            while block - 1 >= first_block and block - 1 in blocks:
                block -= 1
            out[g] = block
        return out

    needed = present = 0
    for g, blocks in stored.items():
        lv = live(g, end)
        needed += len(lv)
        present += sum(1 for b in lv if b in blocks)
    end_window = (present, needed)
    lowest_end = max(first_block + 1, end - -(-int(rewind_tokens) // int(tokens_per_block)))
    for candidate in range(end, lowest_end - 1, -1):
        if complete(candidate):
            return candidate - first_block, present_from(candidate), ("full" if candidate == end else "rewound"), \
                end, end_window
    if not fallback or lowest_end <= first_block + 1:
        return 0, {}, "window_miss", end, end_window
    for candidate in range(lowest_end - 1, first_block, -1):
        if complete(candidate):
            return candidate - first_block, present_from(candidate), "recovered", end, end_window
    return 0, {}, "window_miss", end, end_window


# ---------------------------------------------------------------------------------------------------------------
# the directory


def _runs_to_set(runs) -> FrozenSet[int]:
    return frozenset(b for first, count in runs for b in range(int(first), int(first) + int(count)))


def _wait_s(reply: Mapping[str, Any], now_wall: float, default: float) -> float:
    """Seconds until a "wait" reply's time: `in_s` (relative) or `until` (wall clock)."""
    if reply.get("in_s") is not None:
        return max(0.0, float(reply["in_s"]))
    if reply.get("until") is not None:
        return max(0.0, float(reply["until"]) - now_wall)
    return default


class DirectoryLink:
    """The one adapter between a context rank and the directory client (client.py, `connect(address, role, machine,
    on_message)`; the link's `send(op, payload=b"", **fields)` is fire and forget, `request(op, payload, timeout_s,
    **fields)` returns the reply dict, `{"status": "unknown"}` on a timeout or `{"status": "wait", "until": t}`, never
    "absent"). Everything protocol-shaped this side sends and expects is here, so a different directory reply format
    is reconciled in this class only.

    Requests (request / reply):
    - hello: role="ctx", machine, rank, fingerprint, layout (mover.layout_doc), mode, pid. Reply: ring, check,
      lease (grain runs [numa, segment, offset, count] of this machine's arena: this rank's signing ring, read-back
      check area, first write lease), exports ({machine: arena export}, the other machines' arenas).
    - lookup: rid, urid (the disaggregated request id), blocks, tpb, segment_blocks, lease_free; payload: the prompt's
      chain hashes, 16 B each, from block 0 (sent once per request). Reply: fa (full-attention blocks owned
      contiguously from block 0), landing [[first, count, until], ...] (those still on a generation rank), windows
      {group: [[first, count], ...]} (window-group blocks with a stored page on the chain), version.
    - bind: rid, urid, bind (this rank's id), first, end (full-attention blocks [first, end) to read), windows
      {group: [blocks]}, hit_end (where the request resumes: the move-or-copy rule's input), version (the lookup's),
      again (a second ask for segments that were landing), lease_free. Reply: pages [[group, block, [[machine,
      numa, segment, offset, count], ...], move], ...] with the writers' signatures as payload (8 B little-endian
      per page, in that order), waiting [[group, first, count, until], ...] (not landed yet), absent [[group,
      first, count], ...] (definitively gone: the final answer is shorter than the lookup's), version.
    Any reply may carry `lease` (more write grains for this rank) and `exports`.
    Messages (fire and forget):
    - load_done: rid, urid, bind, final, reason. Not final: the copies of the bind ran -- the copy-mode slots' read
      counts go back (I3). Final: the request leaves without a hand-off (2.7) -- every read count and move pin the
      bind still holds goes back; nothing is lost (M1, I14).
    - lost: rid, urid, bind, reason, pages, first: a read-back that did not match the writer's signature, a non-finite
      page, a check the mover refused or a verdict that never came: the end unit is void (I13).
    - handoff: rid, urid, bind, gen [[instance_name, instance_rank, unique_rid], ...], end, resume: the generation
      rank owns the request's blocks now; moved private segments release their host slots (I14).
    The mover's `sig` / `win_landed` / `verified` answers reach the directory from the mover itself.
    """

    def __init__(self, link, *, timeout_s: float = 1.0, on_message: Optional[Callable[[dict, bytes], None]] = None):
        self._link = link
        self.timeout_s = float(timeout_s)
        self.on_lease: Optional[Callable[[list], None]] = None
        self.on_exports: Optional[Callable[[Mapping[str, dict]], None]] = None
        self._on_message = on_message
        self.counts = {"requests": 0, "unknown": 0, "wait": 0, "sent": 0, "pushed": 0}

    @classmethod
    def connect(cls, address: str, *, machine: str, timeout_s: float = 1.0, connect=None) -> "DirectoryLink":
        """Connect through client.py (or `connect`, a stand-in with the same signature)."""
        if connect is None:
            from . import client  # the directory client, written with the directory

            connect = client.connect
        box: List["DirectoryLink"] = []

        def on_message(msg, payload=b""):
            if box:
                box[0].pushed(msg, payload)

        link = connect(address, role="ctx", machine=machine, on_message=on_message)
        out = cls(link, timeout_s=timeout_s)
        box.append(out)
        return out

    # ---- replies' side channels ----

    def _harvest(self, reply: Mapping[str, Any]) -> None:
        lease = reply.get("lease")
        if lease and self.on_lease is not None:
            self.on_lease(lease)
        exports = reply.get("exports")
        if exports and self.on_exports is not None:
            self.on_exports(exports)

    def pushed(self, msg: Mapping[str, Any], payload: bytes = b"") -> None:
        """A message the directory sent on its own: only its lease and exports are read."""
        self.counts["pushed"] += 1
        self._harvest(msg)
        if self._on_message is not None:
            self._on_message(dict(msg), payload)

    def request(self, op: str, payload: bytes = b"", **fields) -> Tuple[dict, bytes]:
        """(reply fields, reply payload); a reply without a status is "ok"."""
        self.counts["requests"] += 1
        got = self._link.request(op, payload, timeout_s=self.timeout_s, **fields)
        reply, body = (got if isinstance(got, tuple) else (got, b""))
        reply = dict(reply or {"status": "unknown"})
        if not body:
            body = reply.pop("payload", b"") or b""
        status = reply.setdefault("status", "ok")
        if status == "unknown":
            self.counts["unknown"] += 1
        elif status == "wait":
            self.counts["wait"] += 1
        if status == "ok":
            self._harvest(reply)
        return reply, bytes(body)

    def send(self, op: str, payload: bytes = b"", **fields) -> None:
        self.counts["sent"] += 1
        self._link.send(op, payload, **fields)

    # ---- typed calls ----

    def hello(self, **fields) -> dict:
        reply, _ = self.request("hello", b"", role="ctx", **fields)
        if reply.get("status") != "ok":
            raise RuntimeError(f"the kv-pool directory did not accept this context rank: {reply}")
        return reply

    @staticmethod
    def parse_lookup(reply: Mapping[str, Any], now: float) -> LookupAnswer:
        windows = {int(g): _runs_to_set(runs) for g, runs in (reply.get("windows") or {}).items()}
        landing = tuple((int(f), int(c), float(t)) for f, c, t in (reply.get("landing") or ()))
        return LookupAnswer(max(0, int(reply.get("fa", 0))), windows, landing, int(reply.get("version", 0)), now)

    @staticmethod
    def parse_bind(reply: Mapping[str, Any], payload: bytes) -> Tuple[Dict[Tuple[int, int], BoundPage], list, list]:
        """(pages by (group, block), waiting [(group, first, count, until)], absent [(group, first, count)])."""
        rows = reply.get("pages") or []
        if len(payload) != 8 * len(rows):
            raise ValueError(f"a bind reply with {len(rows)} pages and {len(payload)} B of signatures")
        sigs = [int.from_bytes(payload[8 * i:8 * i + 8], "little") for i in range(len(rows))]
        pages = {}
        for row, sig in zip(rows, sigs):
            group, block, runs = int(row[0]), int(row[1]), row[2]
            move = bool(row[3]) if len(row) > 3 else False
            pages[(group, block)] = BoundPage(group, block, tuple(Grains.of(r) for r in runs), sig, move)
        waiting = [(int(g), int(f), int(c), float(t)) for g, f, c, t in (reply.get("waiting") or ())]
        absent = [(int(g), int(f), int(c)) for g, f, c in (reply.get("absent") or ())]
        return pages, waiting, absent


# ---------------------------------------------------------------------------------------------------------------
# this machine's grains a rank writes, and the hand-off table


class GrainAllocator:
    """Grains of this machine's arena a rank may write: its signing ring, or its write lease from the directory.
    `take(count)` prefers one contiguous run (2 grains for a full-attention page, 7 for a window page) and cuts a
    page across runs only when none is long enough; `give_back` returns runs (merged). Thread-safe."""

    def __init__(self, machine: str, runs: Sequence[Sequence[int]] = ()):
        self.machine = str(machine)
        self._lock = threading.Lock()
        self._free: List[List[int]] = []  # sorted [numa, segment, offset, count]
        self.grains = 0
        self.add(runs)

    def add(self, runs: Sequence[Sequence[int]]) -> None:
        rows = [[int(r[0]), int(r[1]), int(r[2]), int(r[3])] for r in runs if int(r[3]) > 0]
        if not rows:
            return
        with self._lock:
            merged: List[List[int]] = []
            for row in sorted(self._free + rows):
                last = merged[-1] if merged else None
                if last is not None and last[0] == row[0] and last[1] == row[1] and last[2] + last[3] >= row[2]:
                    if last[2] + last[3] > row[2]:
                        raise ValueError(f"grains {row} overlap free grains {last}")
                    last[3] += row[3]
                else:
                    merged.append(list(row))
            self._free = merged
            self.grains = sum(r[3] for r in merged)

    def give_back(self, runs: Sequence[Grains]) -> None:
        self.add([[g.numa, g.segment, g.offset, g.count] for g in runs])

    def take(self, count: int) -> Optional[Tuple[Grains, ...]]:
        count = int(count)
        with self._lock:
            if count <= 0 or self.grains < count:
                return None
            for row in self._free:
                if row[3] >= count:
                    got = (Grains(self.machine, row[0], row[1], row[2], count), )
                    row[2] += count
                    row[3] -= count
                    break
            else:  # fragmented: the page takes several runs (the mover and the copies stream over them in order)
                got, left = [], count
                for row in self._free:
                    n = min(left, row[3])
                    got.append(Grains(self.machine, row[0], row[1], row[2], n))
                    row[2] += n
                    row[3] -= n
                    left -= n
                    if not left:
                        break
                got = tuple(got)
            self._free = [r for r in self._free if r[3] > 0]
            self.grains -= count
            return got

    def free_grains(self) -> int:
        with self._lock:
            return self.grains


class HandoffTable:
    """The generation peers of the requests this process sends (spec A.5): `_add_req_info` (transfer.py) copies
    `instance_name / instance_rank / unique_rid` here before `TxSession.close` -> `clear_session` deletes them;
    `release_transfer` takes them for `handoff`. Bounded: past `cap` requests the oldest is forgotten (counted; a
    generation-first broadcast leaves entries on ranks that never send)."""

    def __init__(self, cap: int = 65536):
        self.cap = int(cap)
        self._lock = threading.Lock()
        self._peers: "OrderedDict[int, Dict[int, Tuple[str, int, int]]]" = OrderedDict()
        self.counts = {"noted": 0, "taken": 0, "dropped": 0}

    def note(self, unique_rid: int, instance_name: str, instance_rank: int, peer_rid: Optional[int] = None) -> None:
        with self._lock:
            row = self._peers.get(int(unique_rid))
            if row is None:
                row = self._peers[int(unique_rid)] = {}
                while len(self._peers) > self.cap:
                    self._peers.popitem(last=False)
                    self.counts["dropped"] += 1
            row[int(instance_rank)] = (str(instance_name), int(instance_rank),
                                       int(unique_rid if peer_rid is None else peer_rid))
            self.counts["noted"] += 1

    def take(self, unique_rid: Optional[int]) -> List[Tuple[str, int, int]]:
        if unique_rid is None:
            return []
        with self._lock:
            row = self._peers.pop(int(unique_rid), None)
        if row is None:
            return []
        self.counts["taken"] += 1
        return [row[k] for k in sorted(row)]

    def forget(self, unique_rid: Optional[int]) -> None:
        if unique_rid is not None:
            with self._lock:
                self._peers.pop(int(unique_rid), None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._peers)


_HANDOFF = HandoffTable()
_ACTIVE: Optional["CtxPool"] = None
_GATES: "weakref.WeakSet" = weakref.WeakSet()


def handoff_table() -> HandoffTable:
    """The process's hand-off table (exists before the pool does: a peer's request info can arrive first)."""
    return _HANDOFF


def active() -> Optional["CtxPool"]:
    """This process's context pool once its worker registered the layout, else None."""
    return _ACTIVE


def gates_holding() -> int:
    """Requests this process's send gates hold for their verdict: their pages come back when it does (bounded by
    the verify timeout), which the V2 scheduler's deadlock detector counts as pages on their way back."""
    return sum(gate.holding() for gate in list(_GATES))


# ---------------------------------------------------------------------------------------------------------------
# the context rank's pool


@dataclasses.dataclass(eq=False)
class _Req:
    rid: int
    urid: Optional[int]
    chain: bytes  # the prompt's chain hashes, HASH_BYTES each, from block 0 (the lookup's payload)
    index: Optional[Dict[bytes, int]] = None
    answer: Optional[LookupAnswer] = None
    queued: bool = False  # a lookup is queued or in flight
    asked_at: float = 0.0
    unknown: int = 0  # consecutive unanswered lookups
    bind_id: int = 0
    bind_job: Optional[dict] = None
    bind_answer: Optional[BindAnswer] = None
    bind_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    bind_started: float = 0.0
    bind_pages: Dict[Tuple[int, int], BoundPage] = dataclasses.field(default_factory=dict)
    reads_held: bool = False  # the bind's copy-mode read counts, until the copies ran
    pins_held: bool = False  # anything the bind holds until the hand-off or a final load_done
    loaded: bool = False
    readbacks: int = 0  # posted and unanswered
    readback_posting: bool = False  # the loader is still posting this load's read-backs
    verify_deadline: float = 0.0
    verdict: Optional[Verdict] = None
    lost_binds: Set[int] = dataclasses.field(default_factory=set)  # binds whose unit `lost` already voided
    end_block: Optional[int] = None
    resume_block: Optional[int] = None
    end_reason: str = ""

    @property
    def blocks(self) -> int:
        return len(self.chain) // HASH_BYTES

    def ordinal(self, block_hash: bytes) -> Optional[int]:
        if self.index is None:
            c, n = self.chain, HASH_BYTES
            self.index = {c[i * n:(i + 1) * n]: i for i in range(len(c) // n)}
        return self.index.get(bytes(block_hash))


@dataclasses.dataclass(eq=False)
class _SignTask:
    rid: int
    group: int
    kind: str  # fa | window
    blocks: List[int]
    runs: List[Tuple[Grains, ...]]
    own: bool  # the grains become the host owner (lease) or go back to the rank (ring)
    meta: dict


class CtxPool:
    """A context rank's pool (see the module doc). The executor thread calls `pending`, `answer`, `bind`, `snapshot`,
    `release`, `handoff`, `verdict` (none of them talks to the directory: they fill queues); loader threads call
    `load`; the lookup, directory and save-completer threads (`threads=True`) or a test's `pump_*` calls do the
    rest.

    `layout`: this rank's PoolLayout. `device_regions(group, page_index)`: the page's device byte ranges in region
    order. `local_arena`: this machine's arena as this process maps it (copy-engine access); `arenas`:
    `remote.RemoteArenas` (this machine's set_local). `mover`: has `post(header, payload, on_result)`
    (`mover.MoverLink`). `load_copiers`: one `remote.BatchCopier` per loader thread; `save_copier`: the copy-on-save
    stream's. `ring` / `check` / `lease`: grain runs of this machine (the hello reply)."""

    def __init__(self, *, directory: DirectoryLink, mover, layout: PoolLayout, machine: str, rank: int,
                 local_arena, arenas, device_regions: Callable[[int, int], Sequence[Tuple[int, int]]],
                 load_copiers: Sequence[Any], save_copier, ring: Sequence[Sequence[int]] = (),
                 check: Sequence[Sequence[int]] = (), lease: Sequence[Sequence[int]] = (), mode: str = "unique",
                 readback: float = 1.0, tunables: Optional[CtxTunables] = None, threads: bool = True,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):
        from .remote import RegionPool

        if mode not in ("copy", "unique"):
            raise ValueError(f"pool mode {mode!r}: copy | unique")
        if not 0.0 <= float(readback) <= 1.0:
            raise ValueError(f"read-back share {readback}: in [0, 1]")
        self.directory = directory
        self.mover = mover
        self.layout = layout
        self.machine = str(machine)
        self.rank = int(rank)
        self.local_arena = local_arena
        self.arenas = arenas
        self.device_regions = device_regions
        self.load_copiers = list(load_copiers)
        self.save_copier = save_copier
        self.mode = mode
        self.readback = float(readback)
        self.tun = tunables or CtxTunables()
        self._clock, self._wall = clock, wall
        self.tokens_per_block = int(layout.tokens_per_block)
        self.fa_groups = frozenset(layout.fa_groups)
        self.window_groups = frozenset(layout.window_groups)
        self._gpp = {g.group_id: grains_for(g.page_bytes) for g in layout.groups}
        self._page_bytes = {g.group_id: g.page_bytes for g in layout.groups}
        self.ring = GrainAllocator(self.machine, ring)
        self.lease = GrainAllocator(self.machine, lease)
        directory.on_lease = self.lease.add
        directory.on_exports = arenas.offer
        self._check_rows: Dict[int, Tuple[int, int, int]] = {}  # region index -> (numa, segment, first grain)
        regions = []
        page_grains = max(self._gpp.values())  # a slice holds at least one page of every group
        per = max(page_grains, int(self.tun.check_region_bytes) // GRAIN_BYTES)
        self.check_grains_unused = 0
        for numa, seg, off, count in check:
            for first in range(int(off), int(off) + int(count), per):
                n = min(per, int(off) + int(count) - first)
                if n < page_grains:  # the run's tail: no page fits, a read-back there would overrun the slice
                    self.check_grains_unused += n
                    continue
                g = Grains(self.machine, int(numa), int(seg), first, n)
                self._check_rows[len(regions)] = (int(numa), int(seg), first)
                regions.append((local_arena.address(g), n * GRAIN_BYTES))
        if self.readback > 0 and not regions:
            raise ValueError(f"read-back share {self.readback} with no check area slice of {page_grains} grains")
        self.check = RegionPool(regions, self.load_copiers)
        self._lock = threading.Condition()
        self._req: "OrderedDict[int, _Req]" = OrderedDict()
        self._tombstones: "OrderedDict[int, None]" = OrderedDict()
        self._kept: "OrderedDict[int, None]" = OrderedDict()  # states kept by `release(keep=True)`, oldest first
        self._lookups: List[Tuple[float, int, int]] = []  # heap of (due, seq, rid)
        self._outbox: Deque[Tuple[str, Optional[int], dict, bytes]] = deque()
        self._timed: List[Tuple[float, int, str, Optional[int], dict, bytes]] = []  # heap of deferred outbox jobs
        self._seq = itertools.count()
        self._binds = itertools.count(1)
        self._saves: Deque[Tuple[Any, List[_SignTask]]] = deque()  # (save ticket, its tasks)
        self._sign_ready: Deque[List[_SignTask]] = deque()
        self._save_cv = threading.Condition()
        self._closed = False
        self.counts = {k: 0 for k in (
            "lookups", "lookup_unknown", "lookup_wait", "answers", "answer_expired", "deferred", "gate_waits",
            "admit_unanswered", "binds", "bind_unknown", "bind_waits", "bind_wait_timeout", "bind_short",
            "loads", "load_failed", "load_pages", "load_bytes", "arena_waits", "load_done", "readback_pages",
            "readback_tasks", "readback_bad", "verify_timeouts", "lost", "save_pages", "save_dropped", "sign_tasks",
            "sign_refused", "handoffs", "handoff_void", "handoff_no_peer", "released", "release_final",
            "evicted_states")}
        self.wait_s = {"gate": 0.0, "bind": 0.0, "arena": 0.0}
        self._reported = clock()
        self._threads: List[threading.Thread] = []
        if threads:
            for name, target in (("lookup", self._lookup_loop), ("directory", self._outbox_loop),
                                 ("save", self._save_loop)):
                t = threading.Thread(target=target, name=f"kvpool-ctx-{name}-{rank}", daemon=True)
                t.start()
                self._threads.append(t)

    # ---- request state ----

    def _state(self, rid: int) -> Optional[_Req]:
        return self._req.get(int(rid))

    def _new_state(self, rid: int, urid: Optional[int], hashes: Sequence[bytes]) -> _Req:
        st = _Req(int(rid), None if urid is None else int(urid), b"".join(bytes(h) for h in hashes))
        self._req[st.rid] = st
        self._tombstones.pop(st.rid, None)  # a new incarnation (a restarted request) is no longer released
        while len(self._req) > self.tun.max_requests:
            old_rid, old = self._req.popitem(last=False)
            self.counts["evicted_states"] += 1
            self._release_locked(old, "evicted")
        return st

    # ---- 1. lookup-ahead ----

    def lookup_ahead(self, rid: int, urid: Optional[int], hashes: Sequence[bytes]) -> None:
        """Queue the request's one lookup (any thread; never blocks on the directory)."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                st = self._new_state(rid, urid, hashes)
            elif st.answer is not None or st.queued:
                self._kept.pop(st.rid, None)
                return
            st.queued = True
            st.asked_at = self._clock()
            heapq.heappush(self._lookups, (st.asked_at, next(self._seq), st.rid))
            self._lock.notify_all()

    def answer(self, rid: int) -> Optional[LookupAnswer]:
        with self._lock:
            st = self._state(rid)
            return None if st is None else st.answer

    def pending(self, items: Sequence[Tuple[int, Optional[int], Callable[[], Sequence[bytes]]]],
                wait_s: Optional[float] = None) -> Set[int]:
        """The V2 scheduler's gate, once per pass for the first chunks without an allocation: (rid, urid, chain hashes
        callable) each. Queues the lookup of every request not asked yet (or whose answer is older than the TTL),
        waits at most `wait_s` (default the admit wait) for all of them together, and returns the rids still
        unanswered: those are admitted one round later (counted), never as "no hit" (I5)."""
        now = self._clock()
        waiting: List[int] = []
        for rid, urid, hashes in items:
            with self._lock:
                st = self._state(rid)
                if st is not None and st.answer is not None:
                    if st.bind_id or now - st.answer.at <= self.tun.answer_ttl_s:
                        continue
                    st.answer = None  # stale: ask again before it is admitted
                    self.counts["answer_expired"] += 1
            if st is None:
                self.lookup_ahead(rid, urid, hashes())
            else:
                self.lookup_ahead(rid, urid, ())
            waiting.append(int(rid))
        if not waiting:
            return set()
        budget = self.tun.admit_wait_s if wait_s is None else float(wait_s)
        if budget > 0:
            started = self._clock()
            deadline = started + budget
            with self._lock:
                self.counts["gate_waits"] += 1
                while True:
                    left = deadline - self._clock()
                    if left <= 0 or all(self._answered(r) for r in waiting):
                        break
                    self._lock.wait(left)
            self.wait_s["gate"] += self._clock() - started
        with self._lock:
            still = {r for r in waiting if not self._answered(r)}
            self.counts["deferred"] += len(still)
        return still

    def _answered(self, rid: int) -> bool:
        st = self._state(rid)
        return st is not None and st.answer is not None

    def answer_now(self, rid: int) -> Optional[LookupAnswer]:
        """A reservation that found no answer (an admission path that skipped the gate): the bounded wait of the
        gate, then None -- counted `admit_unanswered`, which must stay 0."""
        with self._lock:
            st = self._state(rid)
        if st is None:
            return None
        if st.answer is None:
            self.pending([(st.rid, st.urid, lambda: ())])
        with self._lock:
            if st.answer is None:
                self.counts["admit_unanswered"] += 1
                _warn(self.counts["admit_unanswered"], f"request {rid} reached its reservation without a directory "
                      "answer (the V2 scheduler's gate is not active): no prefix offered")
            return st.answer

    def pump_lookups(self, block: bool = False) -> int:
        """Send the due lookups (the lookup thread's work); how many were sent."""
        sent = 0
        while True:
            with self._lock:
                while not self._closed:
                    now = self._clock()
                    if self._lookups and self._lookups[0][0] <= now:
                        break
                    if not block or sent:
                        return sent
                    self._lock.wait(None if not self._lookups else max(0.0, self._lookups[0][0] - now))
                if self._closed:
                    return sent
                _, _, rid = heapq.heappop(self._lookups)
                st = self._state(rid)
                if st is None or not st.queued:
                    continue
                chain, urid = st.chain, st.urid
            self.counts["lookups"] += 1
            reply, _ = self.directory.request(
                "lookup", chain, rid=rid, urid=urid, blocks=len(chain) // HASH_BYTES, tpb=self.tokens_per_block,
                segment_blocks=SEGMENT_BLOCKS, lease_free=self.lease.free_grains())
            sent += 1
            status = reply.get("status")
            with self._lock:
                st = self._state(rid)
                if st is None or not st.queued:
                    continue
                if status == "ok":
                    st.answer = DirectoryLink.parse_lookup(reply, self._clock())
                    st.queued, st.unknown = False, 0
                    self.counts["answers"] += 1
                else:  # not an answer: the request stays pending and is asked again (I5)
                    st.unknown += 1
                    key = "lookup_wait" if status == "wait" else "lookup_unknown"
                    self.counts[key] += 1
                    delay = min(self.tun.retry_max_s, self.tun.retry_s * (1 << min(st.unknown - 1, 8)))
                    if status == "wait":
                        delay = _wait_s(reply, self._wall(), delay)
                    heapq.heappush(self._lookups, (self._clock() + delay, next(self._seq), rid))
                self._lock.notify_all()

    def _lookup_loop(self) -> None:
        while not self._closed:
            try:
                self.pump_lookups(block=True)
            except Exception as exc:  # noqa: BLE001 - counted; the requests stay pending and are asked again
                self.counts["lookup_errors"] = self.counts.get("lookup_errors", 0) + 1
                _warn(self.counts["lookup_errors"], f"lookup thread: {type(exc).__name__}: {exc}")
                time.sleep(self.tun.retry_s)

    # ---- 2. bind (queued by the executor thread, answered to the loader thread) ----

    def bind(self, rid: int, first: int, end: int, windows: Mapping[int, Sequence[int]]) -> int:
        """Queue the bind of a confirmed reservation: full-attention blocks [first, end), the window blocks it reads.
        Returns the bind id (0: the request is unknown here, nothing is bound)."""
        job_windows = {str(g): sorted(int(b) for b in blocks) for g, blocks in windows.items()}
        with self._lock:
            st = self._state(rid)
            if st is None:
                return 0
            self._kept.pop(st.rid, None)
            job = st.bind_job
            if st.bind_id and job is not None and (job["first"], job["end"], job["windows"]) == (
                    int(first), int(end), job_windows):
                return st.bind_id  # the same reservation listed again (a metadata rebuild): one bind
            if st.bind_id:
                self._final_locked(st, "rebound")  # a different range: what the old bind holds goes back first
            st.bind_id = next(self._binds)
            st.bind_answer, st.bind_pages = None, {}
            st.bind_event.clear()
            st.reads_held = st.pins_held = True
            st.loaded, st.verdict, st.readbacks = False, None, 0
            st.bind_started = self._clock()
            st.bind_job = {"rid": st.rid, "urid": st.urid, "bind": st.bind_id, "first": int(first), "end": int(end),
                           "windows": job_windows, "hit_end": int(end),
                           "version": st.answer.version if st.answer else 0}
            self.counts["binds"] += 1
            self._outbox.append(("bind", st.rid, dict(st.bind_job, again=False), b""))
            self._lock.notify_all()
            return st.bind_id

    def _send(self, op: str, key: Optional[int], payload: bytes = b"", **fields) -> None:
        """Queue a fire-and-forget message behind the same request's earlier ones (`key`: its rid)."""
        with self._lock:
            self._outbox.append(("send", key, dict(fields, op=op), payload))
            self._lock.notify_all()

    def pump_outbox(self, block: bool = False) -> int:
        """Run the queued directory jobs in order (the directory thread's work); how many ran."""
        ran = 0
        while True:
            with self._lock:
                while not self._closed:
                    now = self._clock()
                    while self._timed and self._timed[0][0] <= now:
                        _, _, kind, rid, job, payload = heapq.heappop(self._timed)
                        self._outbox.append((kind, rid, job, payload))
                    if self._outbox:
                        break
                    if not block or ran:
                        return ran
                    self._lock.wait(None if not self._timed else max(0.0, self._timed[0][0] - now))
                if self._closed:
                    return ran
                kind, rid, job, payload = self._outbox.popleft()
            ran += 1
            if kind == "send":
                fields = dict(job)
                op = fields.pop("op")
                self.directory.send(op, payload, **fields)
            else:
                self._run_bind(rid, job)

    def _outbox_loop(self) -> None:
        while not self._closed:
            try:
                self.pump_outbox(block=True)
            except Exception as exc:  # noqa: BLE001 - counted; a lost bind is answered "unknown" by its deadline
                self.counts["directory_errors"] = self.counts.get("directory_errors", 0) + 1
                _warn(self.counts["directory_errors"], f"directory thread: {type(exc).__name__}: {exc}")
                time.sleep(self.tun.retry_s)

    def _run_bind(self, rid: int, job: dict) -> None:
        with self._lock:
            st = self._state(rid)
            if st is None or st.bind_id != job["bind"] or st.bind_answer is not None:
                return  # released (or bound again) meanwhile: its final load_done is queued after this
        reply, payload = self.directory.request("bind", b"", lease_free=self.lease.free_grains(), **job)
        status = reply.get("status")
        now = self._clock()
        with self._lock:
            st = self._state(rid)
            if st is None or st.bind_id != job["bind"] or st.bind_answer is not None:
                return
            if status == "ok":
                try:
                    pages, waiting, absent = DirectoryLink.parse_bind(reply, payload)
                except (ValueError, TypeError, IndexError, KeyError) as exc:
                    self._finish_bind(st, "unknown", f"unreadable bind reply: {exc}")
                    return
                st.bind_pages.update(pages)
                if absent:
                    self.counts["bind_short"] += 1
                    self._finish_bind(st, "short", f"{sum(c for _, _, c in absent)} blocks gone since the lookup "
                                      f"(first {absent[0]})")
                    return
                if not waiting:
                    self._finish_bind(st, "ok", "", int(reply.get("version", 0)))
                    return
                if now - st.bind_started >= self.tun.bind_wait_s:
                    self.counts["bind_wait_timeout"] += 1
                    self._finish_bind(st, "wait_timeout", f"{len(waiting)} segments still landing after "
                                      f"{now - st.bind_started:.2f} s (first {waiting[0]})")
                    return
                self.counts["bind_waits"] += 1
                delay = max(0.0, max(t for *_, t in waiting) - self._wall())
                delay = min(delay, st.bind_started + self.tun.bind_wait_s - now)
                again = dict(job, again=True, waiting=[[g, f, c] for g, f, c, _ in waiting])
            else:
                if now - st.bind_started >= self.tun.bind_timeout_s:
                    self.counts["bind_unknown"] += 1
                    self._finish_bind(st, "unknown", f"no answer in {now - st.bind_started:.2f} s ({status})")
                    return
                delay = _wait_s(reply, self._wall(), self.tun.retry_s) if status == "wait" else self.tun.retry_s
                again = dict(job)
            heapq.heappush(self._timed, (now + max(delay, 0.0), next(self._seq), "bind", rid, again, b""))
            self._lock.notify_all()

    def _finish_bind(self, st: _Req, status: str, detail: str = "", version: int = 0) -> None:
        """Under self._lock: the loader's answer is final."""
        st.bind_answer = BindAnswer(st.bind_id, status, dict(st.bind_pages), version, detail,
                                    self._clock() - st.bind_started)
        st.bind_event.set()

    def take_bind(self, rid: int, timeout_s: Optional[float] = None) -> BindAnswer:
        """The loader's side: the final bind answer (waits, bounded; "unknown" past the bind deadline)."""
        with self._lock:
            st = self._state(rid)
            if st is None or not st.bind_id:
                return BindAnswer(0, "unknown", detail="no bind for this request")
        timeout = self.tun.bind_timeout_s + self.tun.bind_wait_s + 1.0 if timeout_s is None else timeout_s
        started = self._clock()
        if not st.bind_event.wait(timeout):
            with self._lock:
                if st.bind_answer is None:
                    self.counts["bind_unknown"] += 1
                    self._finish_bind(st, "unknown", f"no final bind answer in {timeout:.1f} s")
        self.wait_s["bind"] += self._clock() - started
        with self._lock:
            got = st.bind_answer
        return got if got is not None else BindAnswer(st.bind_id, "unknown", detail="released while binding")

    # ---- 3. load (a loader thread) ----

    def _submit(self, copier, plan, *, source=None, then=None):
        """One `BatchCopier.submit` of `plan_copies` output: `then` runs once every copy of it ran (I3's gate for
        `load_done`, the read-back and sign tasks; the CPU tests' ablations patch this)."""
        dsts, srcs, sizes, ends = plan
        return copier.submit(dsts, srcs, sizes, page_ends=ends, source=source, then=then)

    def _spans(self, runs: Sequence[Grains]) -> List[Tuple[int, int]]:
        """(address, bytes) of grain runs of any machine, waiting (bounded, counted) for an arena not imported yet."""
        try:
            return self.arenas.spans(runs)
        except NotReady:
            machines = sorted({g.machine for g in runs})
            started = self._clock()
            self.counts["arena_waits"] += 1
            self.arenas.wait(machines, self.tun.arena_wait_s)
            self.wait_s["arena"] += self._clock() - started
            return self.arenas.spans(runs)  # NotReady again: the load fails (re-offerable), never "absent"

    def load(self, rid: int, pages: Sequence[Tuple[int, bytes, int]], copier, *,
             wait_ready: Optional[Callable[[], None]] = None) -> LoadResult:
        """Load a confirmed reservation's pages ((group, block hash, page index) each) on `copier`'s stream: bind
        answer, copies, `load_done`, read-back (see the module doc). Never raises: a failure returns ok=False and
        sends the final `load_done` (every read count and pin goes back), re-offerable when a fresh lookup may serve
        the request."""
        self.counts["loads"] += 1
        with self._lock:
            st = self._state(rid)
        if st is None or not st.bind_id:
            return self._load_failed(st, "no bind for this request", reoffer=True)
        answer = self.take_bind(rid)
        if answer.status != "ok":
            return self._load_failed(st, f"bind {answer.status}: {answer.detail}", reoffer=True)
        planned: Dict[Any, List[Tuple[Sequence[Tuple[int, int]], List[Tuple[int, int]]]]] = {}
        loaded: List[Tuple[int, int, BoundPage]] = []  # (group, page index, bound page)
        nbytes = 0
        try:
            for group, block_hash, page_index in pages:
                block = st.ordinal(block_hash)
                bound = answer.pages.get((int(group), -1 if block is None else block))
                if bound is None:
                    self.counts["bind_short"] += 1
                    return self._load_failed(st, f"layer group {group} block {block} is not in the bind", True)
                regions = [(int(a), int(n)) for a, n in self.device_regions(int(group), int(page_index))]
                spans = self._spans(bound.runs)
                source = self.arenas.source(bound.runs[0])
                planned.setdefault(source, []).append((regions, spans))
                loaded.append((int(group), int(page_index), bound))
                nbytes += sum(n for _, n in regions)
        except Exception as exc:  # noqa: BLE001 - an arena that cannot be reached: the request restarts
            return self._load_failed(st, f"{type(exc).__name__}: {exc}", reoffer=True)
        try:
            if wait_ready is not None:
                wait_ready()  # the copies go after the pages' previous owner released them
            tickets = [self._submit(copier, plan_copies(rows, to_host=False), source=source)
                       for source, rows in planned.items()]
            self._wait_copies(copier, tickets)
        except Exception as exc:  # noqa: BLE001 - the copier drained the stream before it raised (I3)
            return self._load_failed(st, f"copy failed: {type(exc).__name__}: {exc}", reoffer=True)
        moved = sum(1 for _g, _i, bound in loaded if bound.move)
        with self._lock:
            st.reads_held = False
            st.loaded = True
            self.counts["load_done"] += 1
            self.counts["load_pages"] += len(loaded)
            self.counts["load_bytes"] += nbytes
            self.counts["load_moved_pages"] = self.counts.get("load_moved_pages", 0) + moved
        self._send("load_done", st.rid, rid=st.rid, urid=st.urid, bind=st.bind_id, final=False, reason="copied")
        posted = self._read_back(st, loaded, copier)
        self._maybe_report()
        return LoadResult(True, pages=len(loaded), nbytes=nbytes, readback_pages=posted)

    @staticmethod
    def _wait_copies(copier, tickets) -> None:
        """Every copy of `tickets` ran: only now may `load_done` give the source slots back (I3)."""
        for ticket in tickets:
            copier.wait(ticket)

    def _load_failed(self, st: Optional[_Req], reason: str, reoffer: bool) -> LoadResult:
        self.counts["load_failed"] += 1
        _warn(self.counts["load_failed"], f"request {None if st is None else st.rid}: load failed ({reason}); the "
              "request restarts" + (" with a fresh lookup" if reoffer else ""))
        if st is not None:
            with self._lock:
                st.end_reason = st.end_reason or "load_failed"
                if self._state(st.rid) is st:
                    self._final_locked(st, "load_failed")
                    st.answer = None  # the restart asks again (the old answer was too optimistic)
                    st.queued = False
        return LoadResult(False, reoffer=reoffer, reason=reason)

    def _selected(self, n: int) -> List[int]:
        """Which of a load's n pages are read back: all at 1.0, evenly spaced at a share, none at 0."""
        if self.readback >= 1.0:
            return list(range(n))
        return [i for i in range(n) if int((i + 1) * self.readback) > int(i * self.readback)]

    def _read_back(self, st: _Req, loaded: List[Tuple[int, int, BoundPage]], copier) -> int:
        """Copy the selected loaded pages into the check area, a slice at a time, and once a slice's copies ran post
        its `readback` task (the writers' signatures as payload); returns the pages read back, and only after every
        read-back copy ran. A slice is free again only once the mover answered for it (`_check_done`)."""
        chosen = [loaded[i] for i in self._selected(len(loaded))]
        if not chosen:
            with self._lock:
                st.verdict = st.verdict or Verdict(True, "not read back")
            return 0
        with self._lock:
            st.readback_posting = True
            st.verify_deadline = self._clock() + self.tun.verify_timeout_s
            bind_id = st.bind_id
        outstanding: Deque[Any] = deque()
        try:
            by_group: Dict[int, List[Tuple[int, BoundPage]]] = {}
            for group, page_index, bound in chosen:
                by_group.setdefault(group, []).append((page_index, bound))
            for group, rows in by_group.items():
                gpp = self._gpp[group]
                start = 0
                while start < len(rows):
                    region = self._take_check(copier, outstanding)
                    counted = False
                    try:
                        numa, seg, first = self._check_rows[region.index]
                        fits = region.nbytes // (gpp * GRAIN_BYTES)
                        assert fits >= 1, f"a {region.nbytes} B check slice for {gpp}-grain pages"
                        chunk = rows[start:start + fits]
                        pages = [[[numa, seg, first + j * gpp, gpp]] for j in range(len(chunk))]
                        copies = [([(int(a), int(n)) for a, n in self.device_regions(group, page_index)],
                                   [(region.address + j * gpp * GRAIN_BYTES, gpp * GRAIN_BYTES)])
                                  for j, (page_index, _bound) in enumerate(chunk)]
                        header = {"kind": "readback", "group": group, "pages": pages, "rid": st.rid,
                                  "version": bind_id, "meta": {"rid": st.rid, "urid": st.urid, "bind": bind_id}}
                        sigs = pack_sigs([bound.sig for _, bound in chunk])
                        with self._lock:
                            st.readbacks += 1
                        counted = True
                        outstanding.append(self._submit(
                            copier, plan_copies(copies, to_host=True),
                            then=lambda _t, h=header, sg=sigs, r=region: self._post_readback(st, h, sg, r, bind_id)))
                    except BaseException:
                        # No task will answer for this slice (the copier drained the stream before it raised, and a
                        # failed ticket runs no `then`): it is free again here, and not awaited.
                        if counted:
                            with self._lock:
                                st.readbacks -= 1
                        self.check.release(region)
                        raise
                    start += len(chunk)
                    self.counts["readback_tasks"] += 1
                    self.counts["readback_pages"] += len(chunk)
            self._wait_copies(copier, outstanding)
        except Exception as exc:  # noqa: BLE001 - unverifiable: the request fails at the send gate
            with self._lock:
                if st.verdict is None or st.verdict.ok:
                    st.verdict = Verdict(False, f"readback_refused: not done: {type(exc).__name__}: {exc}")
            self._lost(st, "readback_refused", 0, [], bind_id)
            for ticket in outstanding:  # nothing queued may still read the pages once the load is reported
                try:
                    copier.wait(ticket)
                except Exception:  # noqa: BLE001 - drained by the copier before it raised
                    pass
        finally:
            with self._lock:
                st.readback_posting = False
                self._settle_locked(st)
        return len(chosen)

    def _take_check(self, copier, outstanding: Deque[Any]):
        """A free slice of the check area. Slices come free when the mover answers, and a slice's task goes to the
        mover only once someone saw its copies run: this loader's own earlier slices are waited for first, oldest
        first, before it blocks (bounded) on another thread's answer."""
        while True:
            region = self.check.take(timeout=0)
            if region is not None:
                return region
            if outstanding:
                copier.wait(outstanding.popleft())
                continue
            region = self.check.take(timeout=self.tun.check_take_s)
            if region is None:
                raise TimeoutError(f"no free check area in {self.tun.check_take_s:.0f} s")
            return region

    def _post_readback(self, st: _Req, header: dict, sigs: bytes, region, bind_id: int) -> None:
        """After the read-back copies into `region` ran: the mover checks them against the writers' signatures."""
        def on_result(op: str, fields: dict, _payload: bytes) -> None:
            self._on_verified(st, region, fields, bind_id)

        try:
            self.mover.post(header, sigs, on_result)
        except Exception as exc:  # noqa: BLE001 - a check the mover cannot take is a failed check
            self._on_verified(st, region, {"ok": False, "error": f"post failed: {type(exc).__name__}: {exc}"}, bind_id)
            return
        self._check_posted(region)

    def _check_posted(self, region) -> None:
        """A slice's task is with the mover: the slice stays out until the mover answered (`_check_done`)."""

    def _check_done(self, region) -> None:
        """The mover answered for a slice: free again (after its copies, which `RegionPool.release` also guards)."""
        self.check.release(region)

    def _on_verified(self, st: _Req, region, fields: dict, bind_id: int) -> None:
        """The mover's `verified` (its reader thread) for a read-back of bind `bind_id`. An answer for a bind that is
        no longer the request's (it was released and bound again) frees its slice and voids that bind's unit when
        bad, but says nothing about the current bind's verdict."""
        self._check_done(region)
        bad = not fields.get("ok")
        why = ("readback_refused" if fields.get("error") else
               "readback_mismatch" if fields.get("mismatch_pages") else
               "readback_nonfinite" if fields.get("bad_pages") else "readback_failed")
        with self._lock:
            if self._state(st.rid) is st and st.bind_id == bind_id:
                st.readbacks -= 1
                if bad and (st.verdict is None or st.verdict.ok):
                    st.verdict = Verdict(False, f"{why}: {fields.get('error') or fields.get('first') or fields}")
                self._settle_locked(st)
            if bad:
                self.counts["readback_bad"] += 1
        if bad:
            self._lost(st, why, int(fields.get("mismatch_pages", 0) or 0), fields.get("first") or [], bind_id)

    def _settle_locked(self, st: _Req) -> None:
        if st.verdict is None and st.loaded and not st.readback_posting and st.readbacks <= 0:
            st.verdict = Verdict(True, "read back")
        self._lock.notify_all()

    def _lost(self, st: _Req, reason: str, pages: int, first, bind_id: int) -> None:
        """`lost` for the unit bind `bind_id` read from, once per bind."""
        with self._lock:
            if bind_id in st.lost_binds:
                return
            st.lost_binds.add(bind_id)
            self.counts["lost"] += 1
        _warn(self.counts["lost"], f"request {st.rid} (bind {bind_id}): {reason}; its unit is void")
        self._send("lost", st.rid, rid=st.rid, urid=st.urid, bind=bind_id, reason=reason, pages=pages,
                   first=list(first)[:4])

    # ---- the send gate's question ----

    def verdict(self, rid: int) -> Optional[Verdict]:
        """None while a load's read-back is unanswered; ok for a request without a load (or not in the pool);
        a verdict past the verify timeout is bad (counted, `lost`)."""
        timed_out = None
        with self._lock:
            st = self._state(rid)
            if st is None or not st.bind_id:
                return Verdict(True, "no load")
            if st.verdict is not None:
                return st.verdict
            if st.loaded and st.verify_deadline and self._clock() > st.verify_deadline:
                st.verdict = Verdict(False, f"verify_timeout: no verdict in {self.tun.verify_timeout_s:.0f} s")
                self.counts["verify_timeouts"] += 1
                timed_out = st
            else:
                return None
        self._lost(timed_out, "verify_timeout", 0, [], timed_out.bind_id)
        return timed_out.verdict

    # ---- 4. saves (the executor thread's wait_for_save; the save completer) ----

    def note_unit(self, rid: int, end_block: Optional[int], resume_block: Optional[int]) -> None:
        """Where the request's prompt ends (its new end unit) and the point it resumed from (the end it may
        supersede; the directory decides when, I13)."""
        with self._lock:
            st = self._state(rid)
            if st is not None:
                st.end_block = None if end_block is None else int(end_block)
                st.resume_block = None if resume_block is None else int(resume_block)

    def snapshot(self, saves: Sequence[Any], *, order_after: Optional[Callable[[], None]] = None,
                 order_before: Optional[Callable[[], None]] = None) -> int:
        """Copy-on-save into the arena, in the pass (executor thread): `saves` are RequestTransfers (request_id,
        pages of PageTransfer(block_hash, layer_group_id, page_index)). `order_after()` makes the copy stream wait
        for the pass; `order_before()` makes the pass's stream wait for the copies (nothing reuses a page before its
        copy read it). Pages no grain is free for are dropped (counted). Returns the pages copied."""
        tasks: Dict[Tuple[int, int, str], _SignTask] = {}
        rows: List[Tuple[Sequence[Tuple[int, int]], List[Tuple[int, int]]]] = []
        for entry in saves:
            with self._lock:
                st = self._state(entry.request_id)
            if st is None:
                continue  # not in the pool (it bypassed the lookup): nothing of it is signed
            for page in entry.pages:
                group = int(page.layer_group_id)
                block = st.ordinal(page.block_hash)
                if block is None:
                    continue
                kind = "fa" if group in self.fa_groups else "window"
                own = kind == "window" or self.mode == "copy"
                runs = (self.lease if own else self.ring).take(self._gpp[group])
                if runs is None:
                    self.counts["save_dropped"] += 1
                    _warn(self.counts["save_dropped"], f"no {'lease' if own else 'ring'} grains for a {kind} page "
                          f"of request {st.rid}: not saved")
                    continue
                key = (st.rid, group, kind)
                task = tasks.get(key)
                if task is None:
                    task = tasks[key] = _SignTask(st.rid, group, kind, [], [], own, {
                        "rid": st.rid, "urid": st.urid, "kind": kind, "end": st.end_block, "resume": st.resume_block,
                        "own": own})
                task.blocks.append(block)
                task.runs.append(runs)
                rows.append(([(int(a), int(n)) for a, n in self.device_regions(group, int(page.page_index))],
                             self.local_arena.spans(runs)))
        if not rows:
            return 0
        listed = list(tasks.values())
        if order_after is not None:
            order_after()
        ticket = self._submit(self.save_copier, plan_copies(rows, to_host=True),
                              then=lambda _t, ts=listed: self._signs_ready(ts))
        if order_before is not None:
            order_before()
        self.counts["save_pages"] += len(rows)
        with self._save_cv:
            self._saves.append((ticket, listed))
            self._save_cv.notify_all()
        return len(rows)

    def _signs_ready(self, tasks: List[_SignTask]) -> None:
        """A save ticket's copies ran (any thread): its sign tasks may go to the mover (the completer posts them)."""
        with self._save_cv:
            self._sign_ready.append(tasks)
            self._save_cv.notify_all()

    def complete_saves(self, block: bool = False) -> int:
        """Post the sign tasks whose copies ran, then wait for the oldest save ticket (the completer's work)."""
        posted = 0
        while True:
            with self._save_cv:
                ready = list(self._sign_ready)
                self._sign_ready.clear()
            for tasks in ready:
                for task in tasks:
                    self._post_sign(task)
                    posted += 1
            with self._save_cv:
                while not self._saves and not self._sign_ready and block and not self._closed:
                    self._save_cv.wait(0.5)
                if self._sign_ready:
                    continue
                if not self._saves:
                    return posted
                ticket, _tasks = self._saves.popleft()
            self.save_copier.wait(ticket)  # its `then` queues the tasks
            if not block and not self._saves and not self._sign_ready:
                return posted

    def _save_loop(self) -> None:
        while not self._closed:
            try:
                self.complete_saves(block=True)
            except Exception as exc:  # noqa: BLE001 - counted; the pages of that pass are not signed
                self.counts["save_errors"] = self.counts.get("save_errors", 0) + 1
                _warn(self.counts["save_errors"], f"save completer: {type(exc).__name__}: {exc}")

    def _post_sign(self, task: _SignTask) -> None:
        meta = dict(task.meta, blocks=task.blocks)
        if task.own:
            meta["grains"] = [[g.as_list()[1:] for g in runs] for runs in task.runs]
        header = {"kind": "sign", "group": task.group, "pages": [[g.as_list()[1:] for g in runs] for runs in task.runs],
                  "rid": task.rid, "version": 0, "meta": meta}
        self.counts["sign_tasks"] += 1

        def on_result(op: str, fields: dict, _payload: bytes) -> None:
            self._on_signed(task, fields)

        try:
            self.mover.post(header, b"", on_result)
        except Exception as exc:  # noqa: BLE001 - not signed: the grains go back, the blocks have no signature
            self._on_signed(task, {"ok": False, "error": f"post failed: {type(exc).__name__}: {exc}"})
            return
        self._sign_posted(task)

    def _sign_posted(self, task: _SignTask) -> None:
        """A sign task is with the mover: its grains stay out until it answered (`_sign_done`)."""

    def _sign_done(self, task: _SignTask, ok: bool) -> None:
        """A ring range is reused only once the mover read it (I3); leased grains stay the directory's once
        signed, and come back to the rank when refused."""
        if not task.own:
            for runs in task.runs:
                self.ring.give_back(runs)
        elif not ok:
            for runs in task.runs:
                self.lease.give_back(runs)

    def _on_signed(self, task: _SignTask, fields: dict) -> None:
        """The mover's `sig` / `win_landed` (its reader thread)."""
        ok = bool(fields.get("ok"))
        if not ok:
            self.counts["sign_refused"] += 1
            _warn(self.counts["sign_refused"], f"request {task.rid}: the mover refused to sign {len(task.runs)} "
                  f"{task.kind} pages of group {task.group}: {fields.get('error') or fields.get('regions')}")
        self._sign_done(task, ok)

    # ---- 5. hand-off, and the page-freeing paths ----

    def handoff(self, rid: int, peers: Sequence[Tuple[str, int, int]]) -> bool:
        """`release_transfer` succeeded (executor thread): the generation rank owns the request's blocks. Void after
        the request was released (I8): nothing is sent. Returns whether it was sent."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                if int(rid) in self._tombstones:
                    self.counts["handoff_void"] += 1
                return False
            if not peers:
                self.counts["handoff_no_peer"] += 1
            del self._req[st.rid]
            self._kept.pop(st.rid, None)
            self._tombstone_locked(st.rid)
            st.pins_held = st.reads_held = False
            self.counts["handoffs"] += 1
            self._outbox.append(("send", st.rid, {"op": "handoff", "rid": st.rid, "urid": st.urid, "bind": st.bind_id,
                                                  "gen": [list(p) for p in peers], "end": st.end_block,
                                                  "resume": st.resume_block}, b""))
            self._lock.notify_all()
        return True

    def note_end(self, rid: int, reason: str) -> None:
        """Why a request is about to free its pages (send_failed, timeout, cancelled, error, ...), for `release`."""
        with self._lock:
            st = self._state(rid)
            if st is not None and not st.end_reason:
                st.end_reason = str(reason)

    def release(self, rid: int, reason: str = "", keep: bool = False) -> bool:
        """The request's pages are being freed (the connector's request_reset): any path that frees them before the
        hand-off -- load failure restart, send failure, cancel, error, timeout (2.7). In M1 the host copy is pinned
        to the hand-off, so the directory loses nothing: the read counts and pins go back with a final load_done.
        After a hand-off there is nothing to do. `keep`: the request runs again (a claim that did not fit the pass, a
        failed load's restart) -- its bind is over but its lookup answer stays (a failed load dropped it already),
        and it is not tombstoned. Returns whether a final load_done was queued."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                return False
            self.counts["released"] += 1
            # A reason noted by who saw the failure (the coordinator: send_failed, timeout) beats the request's own.
            sent = self._final_locked(st, st.end_reason or reason or "freed")
            st.bind_event.set()
            if keep:
                self.counts["kept"] = self.counts.get("kept", 0) + 1
                st.bind_id, st.bind_answer, st.bind_pages, st.bind_job = 0, None, {}, None
                st.loaded, st.verdict, st.readbacks, st.end_reason = False, None, 0, ""
                st.index = None
                self._kept[st.rid] = None
                while len(self._kept) > self.tun.max_kept:  # kept for a request that never came back: let it go
                    old_rid, _ = self._kept.popitem(last=False)
                    old = self._req.pop(old_rid, None)
                    if old is not None:
                        self.counts["kept_dropped"] = self.counts.get("kept_dropped", 0) + 1
                        self._release_locked(old, "kept_dropped")
                return sent
            del self._req[st.rid]
            self._kept.pop(st.rid, None)
            st.queued = False
            self._tombstone_locked(st.rid)
            return sent

    def _release_locked(self, st: _Req, reason: str) -> bool:
        """Under self._lock: an evicted state (see `_new_state`)."""
        st.queued = False
        st.bind_event.set()
        self._tombstone_locked(st.rid)
        return self._final_locked(st, reason)

    def _final_locked(self, st: _Req, reason: str) -> bool:
        if not (st.pins_held or st.reads_held):
            return False
        st.pins_held = st.reads_held = False
        self.counts["release_final"] += 1
        self._outbox.append(("send", st.rid, {"op": "load_done", "rid": st.rid, "urid": st.urid, "bind": st.bind_id,
                                              "final": True, "reason": reason}, b""))
        self._lock.notify_all()
        return True

    def _tombstone_locked(self, rid: int) -> None:
        self._tombstones[int(rid)] = None
        while len(self._tombstones) > self.tun.tombstones:
            self._tombstones.popitem(last=False)

    # ---- reporting and lifecycle ----

    def stats(self) -> dict:
        with self._lock:
            live = len(self._req)
        return {"counts": dict(self.counts), "wait_s": {k: round(v, 3) for k, v in self.wait_s.items()},
                "requests": live, "ring_free": self.ring.free_grains(), "lease_free": self.lease.free_grains(),
                "check_out": self.check.in_use(), "directory": dict(self.directory.counts)}

    def _maybe_report(self) -> None:
        now = self._clock()
        if now - self._reported >= REPORT_INTERVAL_S:
            self._reported = now
            _log("info", f"rank {self.rank}: {self.stats()}")

    def close(self) -> None:
        global _ACTIVE
        with self._lock:
            self._closed = True
            self._lock.notify_all()
        with self._save_cv:
            self._save_cv.notify_all()
        for t in self._threads:
            t.join(timeout=5.0)
        if _ACTIVE is self:
            _ACTIVE = None

    def register(self) -> "CtxPool":
        """Make this the process's pool (`active()`, what the coordinator's gate and hand-off use)."""
        global _ACTIVE
        _ACTIVE = self
        return self


# ---------------------------------------------------------------------------------------------------------------
# the send gate (coordinator.send_completed_context)


class SendGate:
    """Holds a finished context-only request at `send_completed_context` until its read-back verdict (spec 2.8): no
    first token and no hand-off before it. A request without a verdict is held (`hold(request)` takes it out of
    every executor path -- out of the batch, no response -- and returns what `unhold` needs to put it back) and
    offered again at every later round; an ok verdict puts it back and lets it through (unless `unhold` says False:
    the request was cancelled or failed while held, and its own path ends it); a bad one (after `lost` went
    out) leaves it held and hands it to `fail(request, reason)`, the coordinator's rank-synchronized error path, which
    fails it from there -- a held request is never put back into a finished state that a response pass would answer.

    `pool()`: the process's CtxPool or None (no pool yet: nothing was loaded, nothing to verify); `finished(req)`:
    the coordinator's "this request is sent now" condition; `rid_of(req)`: the pool's request id (the connector's);
    `key_of(req)`: the coordinator's (what `forget` is called with)."""

    def __init__(self, pool: Callable[[], Optional[CtxPool]], *, finished: Callable[[Any], bool],
                 hold: Callable[[Any], Any], unhold: Callable[[Any, Any], None], fail: Callable[[Any, str], None],
                 rid_of: Callable[[Any], int] = lambda r: r.request_id,
                 key_of: Optional[Callable[[Any], int]] = None):
        self._pool = pool
        self._finished = finished
        self._hold, self._unhold, self._fail = hold, unhold, fail
        self._rid_of = rid_of
        self._key_of = key_of or rid_of
        self._held: "OrderedDict[int, Tuple[Any, Any]]" = OrderedDict()  # key -> (request, what unhold restores)
        self._failing: Set[int] = set()  # held, handed to `fail`, waiting for the error pass
        self.counts = {"held": 0, "released": 0, "failed": 0, "passed": 0, "rounds_held": 0, "stale": 0}
        _GATES.add(self)

    def admit(self, requests: Sequence[Any]) -> List[Any]:
        """The requests to send now: held ones whose verdict came in ok, then `requests` minus those held now."""
        pool = self._pool()
        out: List[Any] = []
        if self._held:
            self.counts["rounds_held"] += 1
            for key, (req, state) in list(self._held.items()):
                if key in self._failing:
                    continue
                verdict = pool.verdict(self._rid_of(req)) if pool is not None else Verdict(True)
                if verdict is None:
                    continue
                if verdict.ok:
                    del self._held[key]
                    if self._unhold(req, state) is False:
                        self.counts["stale"] += 1  # cancelled or failed while held: its own path ends it
                        continue
                    self.counts["released"] += 1
                    out.append(req)
                else:
                    self._failed(key, req, verdict)
        for req in requests:
            if pool is None or not self._finished(req):
                out.append(req)
                continue
            key = self._key_of(req)
            if key in self._held:
                continue
            verdict = pool.verdict(self._rid_of(req))
            if verdict is not None and verdict.ok:
                self.counts["passed"] += 1
                out.append(req)
                continue
            self._held[key] = (req, self._hold(req))
            if verdict is None:
                self.counts["held"] += 1
            else:
                self._failed(key, req, verdict)
        return out

    def _failed(self, key: int, req: Any, verdict: Verdict) -> None:
        self._failing.add(key)
        self.counts["failed"] += 1
        self._fail(req, verdict.reason)

    def forget(self, key: int) -> None:
        """The request was freed (cancelled, failed) while held."""
        self._held.pop(int(key), None)
        self._failing.discard(int(key))

    def holding(self) -> int:
        return len(self._held)


# ---------------------------------------------------------------------------------------------------------------
# production wiring (the worker calls this at layout registration; GPU and the real links)


def start_ctx_pool(*, kv_layout, device_regions: Callable[[int, int], Sequence[Tuple[int, int]]], rank: int,
                   device_index: Optional[int], load_streams: Sequence[Any], save_stream: Any) -> CtxPool:
    """Attach to this machine's mover, map the arenas, say hello to the directory, and start the pool's threads.
    `load_streams` / `save_stream`: CUDA streams (torch) the worker created on this rank's device, one per loader
    thread and the copy-on-save one."""
    from .layout import from_kv_layout
    from .mover import MoverLink, layout_doc
    from .remote import BatchCopier, RemoteArenas, SourceLimits

    s = pool_settings()
    if not s.on:
        raise RuntimeError("start_ctx_pool with TRTLLM_KV_POOL=off")
    if s.reference:
        raise NotImplementedError("TRTLLM_KV_POOL_REFERENCE (the gates' Mooncake reference arm) is not in the "
                                  "context side yet: run the gate arms without it")
    tun = CtxTunables.from_env()
    layout = from_kv_layout(kv_layout)
    socket_path = os.environ.get(MOVER_SOCKET_ENV, "").strip()
    if not socket_path:
        raise ValueError(f"the context side needs this machine's mover socket ({MOVER_SOCKET_ENV})")
    mover = MoverLink(socket_path, fingerprint=layout.fingerprint(), rank=rank, role="ctx")
    machine = mover.machine
    local = mover.import_arena(device=device_index)
    arenas = RemoteArenas(machine, device=device_index)
    arenas.set_local(local)
    directory = DirectoryLink.connect(s.directory, machine=machine, timeout_s=tun.request_timeout_s)
    hello = directory.hello(machine=machine, rank=rank, fingerprint=layout.fingerprint(), layout=layout_doc(layout),
                            mode=s.mode, pid=os.getpid())
    arenas.offer(hello.get("exports") or {})
    try:
        import torch

        share = 1.0 / max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        share = 0.25
    limits = SourceLimits(machine, share=share)
    load_copiers = [BatchCopier(int(st.cuda_stream), limits=limits) for st in load_streams]
    save_copier = BatchCopier(int(save_stream.cuda_stream), max_inflight=64)
    pool = CtxPool(directory=directory, mover=mover, layout=layout, machine=machine, rank=rank, local_arena=local,
                   arenas=arenas, device_regions=device_regions, load_copiers=load_copiers, save_copier=save_copier,
                   ring=hello.get("ring") or (), check=hello.get("check") or (), lease=hello.get("lease") or (),
                   mode=s.mode, readback=s.readback, tunables=tun)
    _log("info", f"rank {rank} on {machine}: mode {s.mode}, read-back {s.readback:g}, fingerprint "
         f"{layout.fingerprint()}, ring {pool.ring.free_grains()} / check {len(pool._check_rows)} slices / lease "
         f"{pool.lease.free_grains()} grains, {len(load_copiers)} loaders")
    return pool.register()

