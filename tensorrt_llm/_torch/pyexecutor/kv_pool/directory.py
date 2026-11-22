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
"""The pool's directory (spec 2.3, M1 item 4): one process for the whole pool that knows every object's one owner,
its read count, its version, its age and its writer-side signatures -- never its bytes.

`Directory` is a pure state machine: `handle(msg, payload)` returns the messages to send as (destination peer, msg,
payload), `tick(now)` runs the timeouts; no socket, no thread, no clock of its own (`clock=`). `DirectoryServer` is
a single-threaded selector loop over TCP around it (TCP_NODELAY, `protocol.FRAME` frames, an address file written
atomically, one stats line per minute). Field lists of every message: `protocol.FIELDS`.

Tables
- Segment rows (`_Seg`, keyed by the chain hash of their first block): a run of <= `segment_blocks` blocks of one
  chain with every block's hash and signature, the owner (HOST: a grain run of one (machine, NUMA) arena; GEN: a
  generation rank's request; CTX: a context rank writing it, copy mode), state LANDING / OWNED, version, the end units
  that use it, the last real use, and the request that moves it at its hand-off (pinned, I14). A segment is cut in
  two where a chain forks inside it or a unit ends inside it, so every unit's path is whole segments.
- Window rows (`_Win`, keyed by the end block's chain hash): the window snapshot's pages (rewind tail included), their
  signatures and grains (7 per page), state, version.
- End units (`_Unit`): a window plus the path of segments [0, end); parent, children, LRU time, `pending` (parts not
  owned by the host yet). Segments used by one unit only are its own. Eviction takes whole leaf units that nobody
  reads and nothing lands into, oldest in the pool first (I7).
- Grain arenas (`GrainArena`): per (machine, NUMA) a free list of 0.5 MiB grains: free extents that never cross an
  arena segment, in power-of-two bins; an object gets one contiguous run when one is free, else contiguous pages (2
  grains a FA page, 7 a window page), else single grains. Every grain has a state (free / writing / owned / read /
  released / quarantined).
- Host copies (`_Host`): the grains of one object plus their readers (grants) and in-flight copies (a writer's copy
  or a landing check). A copy that leaves its object is "released" and goes back to the free list only when both
  are 0 (I3); a copy of a failed or timed-out transfer is quarantined until its writer's link closes or the writer
  says it drained (I11).
- Grants (`_Grant`): what one `bind` gave a context rank to read; tasks (`_Task`): writes into host grains -- a
  generation pre-copy, a context window write, a copy-mode FA write -- each with the version it was made at.

Room. Allocation never waits on its own: no room -> evict whole leaf units, oldest in the pool first, then the oldest
of the arena that must hold the object (counted). When every grain belongs to units that are still landing, nothing
is evictable and their last parts cannot land; a pre-copy then gives up the oldest such leaf unit nobody reads
(`void_room`, counted; its generation rank is told to release those pages). The world test reaches that state.

Life of a request (unique mode): `lookup` (no read count, refreshes ages) -> `bind` (read counts; per segment move or
copy: only a private segment of the unit the request continues moves, 2.2 rule 3; landing segments answered "wait";
grains for the new end's window) -> `load_done` (copy reads end; a move stays pinned until the hand-off, I14) ->
`sig` / `win_landed` (writer signatures; never registered unless the mover passed them) -> `handoff` (moved segments
and the request's new blocks become the generation rank's; the new end unit is registered) -> `precopy_plan` (asked
by the generation rank when its pre-copy is due: grains by global placement) -> `copied` -> the slot machine's mover
-> `landed` (the host becomes the owner; the generation rank may release those pages, I2) -> `gen_end` (what it must
hold) -> tombstone (I8). When the new end has landed whole, the end it continued is deleted (I13).

`ablate` (tests only) names invariants whose enforcement is switched off, to prove the tests see each one:
  I1 stale reports (retired tasks, newer versions) applied     I8 no tombstones: a late hand-off finds the request
  I2 the generation rank released at `copied`, before the check    still bound
  I3 released grains freed with readers / copies in flight     I9 per-rank pre-copy quotas (not the same per instance)
  I4 `gen_end` tells the generation rank to hold nothing        I10 non-finite / wrong-width scans registered
  I5 landing objects answered as absent                         I11 failed / timed-out transfers' grains freed at once
  I6 ages never refreshed after creation                        I12 a landing that does not match is re-signed
  I7 per-object LRU eviction (not whole leaf units)            I13 old end deleted at the hand-off; a lost segment
  I14 every granted segment moves; the pin ends at load_done        leaves its unit standing (no whole-unit void)
"""

import gc
import hashlib
import heapq
import itertools
import json
import math
import os
import selectors
import socket
import sys
import time
from collections import deque
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):  # run by path (as mover.py): this directory is the package; tensorrt_llm is not imported
    import importlib.util as _importlib_util

    _HERE = os.path.dirname(os.path.abspath(__file__))
    _SPEC = _importlib_util.spec_from_file_location("kv_pool", os.path.join(_HERE, "__init__.py"),
                                                    submodule_search_locations=[_HERE])
    _PKG = _importlib_util.module_from_spec(_SPEC)
    sys.modules["kv_pool"] = _PKG
    _SPEC.loader.exec_module(_PKG)
    __package__ = "kv_pool"

from .protocol import (CTX, FRAME, GEN, GONE, GRAIN_BYTES, G_FREE, G_OWNED, G_QUARANTINED, G_READ,  # noqa: E402
                       G_RELEASED, G_WRITING, HASH_BYTES, HOST, LANDING, LEAVING, MAX_HEADER, MAX_PAYLOAD, MESSAGES, OK,
                       OWNED, REFUSED, ROLES, SEGMENT_BLOCKS, SIG_BYTES, WAIT, grains_for, pack_frame, pack_u64,
                       split_pages)

__all__ = ["DEFAULTS", "Directory", "DirectoryServer", "GrainArena", "INVARIANTS", "main"]

INVARIANTS = tuple(f"I{i}" for i in range(1, 15))
#: Spec 2.5's caps on what another machine's copy engines may push through one forwarding card and into one machine
#: (2116963: forwarding 24 / 48 GB/s cost the forwarding card +0.24 / +0.65 %, 164 GB/s +2.34 %, superlinear when
#: several cards forward at once). Pre-copy writes are held to them like reads: in bytes per decode step, at the
#: generation instance's step time. Constants for M0c to revise.
PRECOPY_CARD_BPS = 25e9
PRECOPY_NODE_BPS = 60e9
#: At most this many ranks of one generation instance write through one forwarding card at a time (a 16 -> 1 burst
#: lands on one context card that runs in lock step); 0: half the instance's ranks.
PRECOPY_CARD_WRITERS = 0
#: A rank's tasks span enough cards (machines) that its quota fits this share of its 1/W bucket on each (stripe).
STRIPE_MARGIN = 0.9
#: The forwarding cards' and machines' remote reads (load grants of engines elsewhere) are a bytes/s EMA over this.
READ_EMA_S = 1.0
#: A machine's segments alternate over the forwarding cards of their NUMA node when its export does not name them.
CARDS_PER_NUMA = 2
#: A generation instance's decode step while none of its ranks reported one in the last STEP_FRESH_S
#: (`precopy_plan.step_s`); the gen side's TRTLLM_KV_POOL_PRECOPY_STEP_MS default.
PRECOPY_STEP_S = 0.05
STEP_FRESH_S = 10.0
#: The per-step pre-copy quota is whole units of this many bytes (protocol.FIELDS precopy_plan).
QUOTA_UNIT_BYTES = 16 << 20
HB = HASH_BYTES
CODE = {G_FREE: 0, G_WRITING: 1, G_OWNED: 2, G_READ: 3, G_RELEASED: 4, G_QUARANTINED: 5}
RESERVED = 6  # grains an export keeps out of the free lists (rings, check areas)
_ZERO_SIG = bytes(SIG_BYTES)

DEFAULTS = {
    "fa_group": 1,  # ours: layer group 0 is a window group (layout.py)
    "win_group": 0,
    "fa_grains": 2,  # 1 MiB FA page
    "win_grains": 7,  # 3,670,016 B window page
    "segment_blocks": SEGMENT_BLOCKS,
    "task_pages": 256,  # pages per pre-copy task: one landing check
    "plan_due_s": 30.0,  # a planned copy not reported by then: timed out (quarantined, I11), planned again
    "check_timeout_s": 30.0,  # a landing check not answered by then: the same
    "sig_wait_s": 10.0,  # a landing waits this long for the writer's signatures, then counts as a mismatch
    "win_timeout_s": 30.0,  # a window write not signed by then is void
    "lookup_ttl_s": 120.0,  # a looked-up or bound request that never hands off is forgotten after this long
    "tomb_ttl_s": 900.0,
    "retired_ttl_s": 900.0,
    "plan_eta_s": 0.2,  # expected landing of a segment whose pre-copy is planned
    "gen_eta_s": 1.0,  # ... not planned yet (decode still running)
    "win_eta_s": 0.05,  # a window being signed
    "plan_wait_s": 0.05,  # `precopy_plan` before the hand-off arrived / no room: ask again after this long
    "max_attempts": 2,  # landing attempts of a segment before it is given up
    "precopy_gibps": 12.0,  # quota_bps of every generation rank (I9: the same on every rank of an instance)
    "card_bps": PRECOPY_CARD_BPS,  # pre-copy writes through one forwarding card of another machine, at most
    "node_bps": PRECOPY_NODE_BPS,  # ... into one other machine, at most
    "card_writers": PRECOPY_CARD_WRITERS,  # ranks of one generation instance per card at a time (0: half of W)
    "stripe": True,  # each request's pre-copy round-robin over the cards with the most headroom (False: one arena)
    "stripe_margin": STRIPE_MARGIN,
    "read_ema_s": READ_EMA_S,
    "precopy_step_s": PRECOPY_STEP_S,  # an instance's step while none of its ranks reported one recently
    "step_fresh_s": STEP_FRESH_S,  # a rank's step_s / tok_per_step report counts for this long
    "quota_unit": QUOTA_UNIT_BYTES,  # quota_bytes is whole units of this
    "local_weight": -1.0,  # pre-copy: < 0, the generation machine's own arena takes what other machines' cards cannot
    # (coordinator 11-22); >= 0, it competes by free grains x this weight (spec 2.5's global placement)
    "placement": "global",  # global | ctx
    "global_tries": 8,  # global-oldest evictions before the local-oldest fallback (I7)
    "debug": False,  # check_invariants() after every message and tick
    "record_events": False,  # keep evictions / supersedes / voids in `events` (tests)
    "stats_every_s": 60.0,
}


def _doc_fingerprint(doc) -> str:
    """layout.PoolLayout.fingerprint of a fingerprint document."""
    return hashlib.blake2b(json.dumps(doc, sort_keys=True).encode(), digest_size=16).hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# grains


class GrainArena:
    """The free list of one (machine, NUMA node): `segments` arena segments of `gps` grains each. Free extents
    [start, start + length) by start and by end, binned by bit length; an extent never crosses a segment. `cards`:
    the forwarding card of every segment (spec 2.5: another machine's copy engine writing a segment goes through it);
    an allocation can be held to the segments of some cards (`segs`)."""

    def __init__(self, machine: str, numa: int, segments: int, gps: int, reserved: Iterable[Sequence[int]] = (),
                 cards: Optional[Sequence[int]] = None):
        self.machine, self.numa, self.segments, self.gps = str(machine), int(numa), int(segments), int(gps)
        self.key = (self.machine, self.numa)
        self.cards = [int(c) for c in cards] if cards is not None else \
            [self.numa * CARDS_PER_NUMA + s % CARDS_PER_NUMA for s in range(self.segments)]
        if len(self.cards) != self.segments:
            raise ValueError(f"{self.key}: {len(self.cards)} forwarding cards for {self.segments} segments")
        self.state = np.zeros(self.segments * self.gps, np.uint8)
        self._len: Dict[int, int] = {}
        self._end: Dict[int, int] = {}
        self._bins: List[set] = [set() for _ in range(self.gps.bit_length() + 1)]
        self.seg_free = [0] * self.segments
        self.free = 0
        self.shape = {"one_run": 0, "paged": 0, "fragmented": 0}
        for s in range(self.segments):
            self._insert(s * self.gps, self.gps)
        for seg, off, count in reserved:
            self._carve(int(seg) * self.gps + int(off), int(count))

    @property
    def total(self) -> int:
        return self.segments * self.gps

    def _insert(self, start: int, length: int) -> None:
        self._len[start] = length
        self._end[start + length] = start
        self._bins[length.bit_length() - 1].add(start)
        self.free += length
        self.seg_free[start // self.gps] += length

    def _remove(self, start: int) -> int:
        length = self._len.pop(start)
        del self._end[start + length]
        self._bins[length.bit_length() - 1].discard(start)
        self.free -= length
        self.seg_free[start // self.gps] -= length
        return length

    def free_in(self, segs: Optional[Iterable[int]]) -> int:
        """Free grains in the segments `segs` (None: all)."""
        return self.free if segs is None else sum(self.seg_free[s] for s in segs)

    def segs_of(self, cards: Iterable[int]) -> set:
        want = set(cards)
        return {s for s, c in enumerate(self.cards) if c in want}

    def _carve(self, start: int, count: int) -> None:
        for s, n in list(self._len.items()):
            if s <= start and start + count <= s + n:
                self._remove(s)
                if start > s:
                    self._insert(s, start - s)
                if s + n > start + count:
                    self._insert(start + count, s + n - start - count)
                self.state[start:start + count] = RESERVED
                return
        raise ValueError(f"{self.key}: reserved grains [{start}, {start + count}) are not free")

    def take(self, k: int, segs: Optional[set] = None) -> int:
        """The start of `k` contiguous free grains (inside the segments `segs`, if given), -1 if none."""
        b = k.bit_length() - 1
        if b >= len(self._bins):
            return -1
        gps = self.gps
        found = -1
        for s in self._bins[b]:
            if self._len[s] >= k and (segs is None or s // gps in segs):
                found = s
                break
        if found < 0:
            for i in range(b + 1, len(self._bins)):
                for s in self._bins[i]:
                    if segs is None or s // gps in segs:
                        found = s
                        break
                if found >= 0:
                    break
        if found < 0:
            return -1
        length = self._remove(found)
        if length > k:
            self._insert(found + k, length - k)
        return found

    def give(self, start: int, k: int) -> None:
        if start % self.gps and start in self._end:
            left = self._end[start]
            k += self._remove(left)
            start = left
        end = start + k
        if end % self.gps and end in self._len:
            k += self._remove(end)
        self._insert(start, k)

    def _add(self, runs: List[List[int]], s: int, n: int) -> None:
        if runs and runs[-1][0] + runs[-1][1] == s and s % self.gps:
            runs[-1][1] += n
        else:
            runs.append([s, n])

    def alloc(self, pages: int, gpp: int, segs: Optional[set] = None) -> Optional[List[Tuple[int, int, int]]]:
        """(segment, offset, count) runs covering `pages` pages of `gpp` grains back to back: one run if one is free,
        else contiguous pages, else single grains (the fragmented fallback); only in the segments `segs` if given.
        None if fewer grains are free there."""
        need = pages * gpp
        if need > self.free_in(segs) or need <= 0:
            return None
        runs: List[List[int]] = []
        s = self.take(need, segs) if need <= self.gps else -1
        if s >= 0:
            runs.append([s, need])
            self.shape["one_run"] += 1
        else:
            split = False
            for _ in range(pages):
                s = self.take(gpp, segs)
                if s >= 0:
                    self._add(runs, s, gpp)
                    continue
                split = True
                for _ in range(gpp):
                    self._add(runs, self.take(1, segs), 1)
            self.shape["fragmented" if split else "paged"] += 1
        return [(st // self.gps, st % self.gps, n) for st, n in runs]

    def set_state(self, runs: Iterable[Tuple[int, int, int]], code: int) -> None:
        for seg, off, n in runs:
            a = seg * self.gps + off
            self.state[a:a + n] = code

    def release(self, runs: Iterable[Tuple[int, int, int]]) -> None:
        for seg, off, n in runs:
            a = seg * self.gps + off
            self.state[a:a + n] = 0
            self.give(a, n)

    def extents(self) -> List[Tuple[int, int]]:
        return sorted(self._len.items())


# ---------------------------------------------------------------------------------------------------------------
# rows


class _Host:
    __slots__ = ("arena", "runs", "pages", "gpp", "state", "readers", "inflight", "writer", "obj")

    def __init__(self, arena: GrainArena, runs, pages: int, gpp: int, state: str, writer: str = ""):
        self.arena, self.runs, self.pages, self.gpp = arena, runs, pages, gpp
        self.state, self.readers, self.inflight, self.writer, self.obj = state, 0, 0, writer, None

    @property
    def machine(self) -> str:
        return self.arena.machine

    def wire(self) -> List[List[int]]:
        return [[self.arena.numa, s, o, n] for s, o, n in self.runs]


class _Seg:
    __slots__ = ("key", "start", "n", "hashes", "sigs", "known", "owner", "rid", "gen", "state", "version", "host",
                 "units", "last_use", "task", "move_by", "attempt")

    def full(self) -> bool:
        return self.known == (1 << self.n) - 1


class _Win:
    __slots__ = ("key", "end", "pages", "sigs", "state", "version", "host", "unit", "rid", "task", "last_use")


class _Unit:
    __slots__ = ("uid", "key", "end", "path", "win", "parent", "kids", "last_use", "seq", "pending", "source", "rid",
                 "live")


class _Req:
    __slots__ = ("rid", "chain", "n", "peer", "at", "mode", "grants", "loads", "resume", "win", "sigs", "known",
                 "sig_bad", "gen", "gen_peer", "handed", "unit", "owned", "tasks", "ended", "verify_bad", "dead",
                 "expected_end")


class _Grant:
    __slots__ = ("gid", "rid", "reads", "moves", "pinned", "loaded", "handed", "dead", "peer")


class _Task:
    __slots__ = ("tid", "rid", "stamp", "kind", "writer", "arena", "parts", "dropped", "state", "deadline", "first",
                 "count", "checker")


# ---------------------------------------------------------------------------------------------------------------
# the state machine


class Directory:
    """The pool's directory as a pure state machine (see the module doc). `layout_fingerprint`: the one every rank and
    mover must report at `hello` (None: the first one reported); `arenas`: {machine: export or describe()} known
    before their movers say hello; `options`: `DEFAULTS`."""

    def __init__(self, layout_fingerprint: Optional[str] = None, clock: Callable[[], float] = time.monotonic,
                 ablate: Iterable[str] = frozenset(), arenas: Optional[Dict[str, dict]] = None, **options):
        self.ablate = frozenset(ablate)
        bad = sorted(self.ablate - set(INVARIANTS))
        if bad:
            raise ValueError(f"unknown invariants {bad}: one of {INVARIANTS}")
        unknown = sorted(set(options) - set(DEFAULTS))
        if unknown:
            raise TypeError(f"unknown directory options {unknown}")
        self.cfg = dict(DEFAULTS, **options)
        for k, v in self.cfg.items():
            setattr(self, k, v)
        self.fingerprint = layout_fingerprint
        self.regions: Dict[int, List[str]] = {}
        self.clock = clock
        self.peers: Dict[str, dict] = {}
        self.movers: Dict[str, str] = {}
        self.exports: Dict[str, dict] = {}
        self.arenas: Dict[Tuple[str, int], GrainArena] = {}
        self.ctx_machines: set = set()
        self.gen_machines: set = set()
        self.gen_peers: Dict[Tuple[str, int], str] = {}
        self.segs: Dict[bytes, _Seg] = {}
        self.units: Dict[int, _Unit] = {}
        self.by_end: Dict[bytes, _Unit] = {}
        self.reqs: Dict[str, _Req] = {}
        self.grants: Dict[int, _Grant] = {}
        self.tasks: Dict[int, _Task] = {}
        self.retired: Dict[int, _Task] = {}
        self._retired_q: deque = deque()
        self.tombs: Dict[str, Tuple[float, str]] = {}
        self._tomb_q: deque = deque()
        self.quarantine: Dict[str, List[_Host]] = {}
        self._heap: List[Tuple[float, int, int]] = []
        self._v = 0
        self._ids = itertools.count(1)
        self._hseq = itertools.count(1)
        self._out: List[Tuple[str, dict, bytes]] = []
        self._notes: Dict[str, List[list]] = {}
        self.events: List[Tuple[str, dict]] = []
        self._by: Optional[str] = None  # the request whose loss is being processed (events only)
        self.counts: Dict[str, int] = {}
        self.cpu: Dict[str, List[float]] = {}
        self._reports: Dict[str, Dict[int, Tuple[float, float, float]]] = {}  # instance -> rank -> (step, tok, t)
        self._quota: Dict[str, List[int]] = {}  # instance -> [quota units, quota epoch]
        self._card_out: Dict[Tuple[str, int], Dict[str, int]] = {}  # (machine, card) -> {writer: bytes not done}
        self._node_out: Dict[str, Dict[str, int]] = {}  # machine -> {writer: bytes not done}
        self._charges: Dict[int, Tuple[str, str, Dict[Tuple[str, int], int]]] = {}  # task -> (writer, machine, ...)
        self._peak = {"card": 0.0, "node": 0.0}
        self._reads_card: Dict[Tuple[str, int], Tuple[float, float]] = {}  # (machine, card) -> (bytes/s EMA, at)
        self._reads_node: Dict[str, Tuple[float, float]] = {}
        self._writes_card: Dict[Tuple[str, int], Tuple[float, float]] = {}  # what landed through it (stats)
        self.fa_page_bytes = self.fa_grains * GRAIN_BYTES
        self._handlers = {op: getattr(self, f"_on_{op}") for op in MESSAGES if hasattr(self, f"_on_{op}")}
        self._last_stats = clock()
        for machine, doc in (arenas or {}).items():
            self._add_arena(str(machine), doc)

    # ---- plumbing ----

    def _count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    def _event(self, kind: str, **info) -> None:
        if self.record_events:
            info["t"] = self.clock()
            self.events.append((kind, info))

    def _send(self, dest: Optional[str], msg: dict, payload: bytes = b"") -> None:
        if dest is None:
            self._count("undeliverable")
            return
        self._out.append((dest, msg, payload))

    def _reply(self, msg: dict, status: str, payload: bytes = b"", **fields) -> None:
        if "seq" in msg:
            self._send(msg.get("peer"), {"op": msg["op"], "re": msg["seq"], "status": status, **fields}, payload)

    def _bump(self, obj) -> None:
        self._v += 1
        obj.version = self._v

    def handle(self, msg: dict, payload: bytes = b"") -> List[Tuple[str, dict, bytes]]:
        """One message in, the messages it causes out: [(destination peer, msg, payload)]."""
        op = msg.get("op")
        t0 = time.perf_counter()
        fn = self._handlers.get(op)
        if fn is None:
            self._count("bad_op")
            self._reply(msg, REFUSED, error=f"unknown op {op!r}")
        else:
            self._count(f"in_{op}")
            try:
                fn(msg, bytes(payload))
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                if self.debug:
                    raise
                self._count("bad_message")  # a malformed message is refused; the tables are left as they were
                self._reply(msg, REFUSED, error=f"{type(exc).__name__}: {exc}")
        self._flush_notes()
        if self.debug:
            self.check_invariants()
        c = self.cpu.setdefault(str(op), [0, 0.0])
        c[0] += 1
        c[1] += time.perf_counter() - t0
        out, self._out = self._out, []
        return out

    def _flush_notes(self) -> None:
        """`landed` notices to generation ranks, one message per request per call."""
        if not self._notes:
            return
        notes, self._notes = self._notes, {}
        for (dest, rid), rows in notes.items():
            self._send(dest, {"op": "landed", "rid": rid, "tasks": rows})

    def _gen_dest(self, rid: str) -> Optional[str]:
        req = self.reqs.get(rid)
        if req is None:
            return None
        if req.gen_peer is None and req.gen is not None:
            req.gen_peer = self.gen_peers.get((str(req.gen[0]), int(req.gen[1])))
        return req.gen_peer

    def _note(self, rid: str, tid: int, first: int, count: int, ok: bool, retry: bool) -> None:
        """Addressed now: the request may be tombstoned before the call ends, its rank must still hear it."""
        dest = self._gen_dest(rid)
        if dest is None:
            self._count("note_without_rank")
            return
        self._notes.setdefault((dest, rid), []).append([tid, first, count, bool(ok), bool(retry)])

    # ---- hosts ----

    def _new_host(self, arena: GrainArena, runs, pages: int, gpp: int, writer: str) -> _Host:
        h = _Host(arena, runs, pages, gpp, G_WRITING, writer)
        h.inflight = 1
        arena.set_state(runs, CODE[G_WRITING])
        return h

    def _code(self, h: _Host) -> None:
        if h.state == G_OWNED:
            h.arena.set_state(h.runs, CODE[G_READ] if h.readers else CODE[G_OWNED])
        elif h.state in CODE:
            h.arena.set_state(h.runs, CODE[h.state])

    def _read(self, h: _Host) -> None:
        h.readers += 1
        if h.readers == 1:
            self._code(h)

    def _unread(self, h: _Host) -> None:
        if h.state == G_FREE:
            return  # freed under its readers (I3 ablated)
        h.readers -= 1
        if h.readers == 0:
            if h.state == G_RELEASED and h.inflight == 0:
                self._free(h)
            else:
                self._code(h)

    def _landed_io(self, h: _Host) -> None:
        """The copy or check in flight on `h` ended."""
        if h.state == G_FREE:
            return
        h.inflight = max(0, h.inflight - 1)
        if h.state == G_RELEASED and h.inflight == 0 and h.readers == 0:
            self._free(h)

    def _free(self, h: _Host) -> None:
        if h.state != G_FREE:
            h.arena.release(h.runs)
            h.state = G_FREE
            h.obj = None

    def _let_go(self, h: Optional[_Host]) -> None:
        """`h` no longer holds its object: back to the free list once nobody reads it and no copy is in flight (I3)."""
        if h is None or h.state in (G_FREE, G_QUARANTINED):
            return
        h.obj = None
        if (h.readers == 0 and h.inflight == 0) or "I3" in self.ablate:
            self._free(h)
        else:
            h.state = G_RELEASED
            self._code(h)

    def _quarantine(self, h: _Host, to: str) -> None:
        """A failed or timed-out transfer's grains: a late write may still land (I11)."""
        if h.state == G_FREE:
            return
        h.obj = None
        if "I11" in self.ablate:
            self._free(h)
            return
        h.state = G_QUARANTINED
        h.inflight = 0
        self._code(h)
        self.quarantine.setdefault(to or "", []).append(h)
        self._count("quarantined_grains", sum(n for _, _, n in h.runs))

    def _unquarantine(self, to: str, hosts: Optional[Iterable[_Host]] = None) -> None:
        held = self.quarantine.get(to, [])
        drop = held if hosts is None else [h for h in hosts if h in held]
        for h in list(drop):
            held.remove(h)
            if h.state == G_QUARANTINED:
                h.state = G_RELEASED
                if h.readers == 0:
                    self._free(h)
        if not held:
            self.quarantine.pop(to, None)

    # ---- arenas and placement ----

    def _add_arena(self, machine: str, doc: dict) -> None:
        seg_bytes = int(doc.get("segment_bytes", 16 << 30))
        grain = int(doc.get("grain_bytes", GRAIN_BYTES))
        if grain != GRAIN_BYTES or seg_bytes % grain:
            raise ValueError(f"{machine}: grains of {grain} B in segments of {seg_bytes} B")
        cards: Dict[int, List[int]] = {}  # the forwarding card of every segment, when the export names them
        if "numa" in doc:
            shape = {int(n): len(rows) for n, rows in doc["numa"].items()}
            for n, rows in doc["numa"].items():
                if rows and all(isinstance(r, dict) and r.get("forward") is not None for r in rows):
                    cards[int(n)] = [int(r["forward"]) for r in rows]
        else:
            shape = {int(n): int(c) for n, c in doc.get("segments", {}).items()}
        for n, row in (doc.get("forward") or {}).items():
            cards.setdefault(int(n), [int(c) for c in row])
        reserved: Dict[int, List[Sequence[int]]] = {}
        for numa, seg, off, count in doc.get("reserved", ()):
            reserved.setdefault(int(numa), []).append((seg, off, count))
        for numa, segments in shape.items():
            if (machine, numa) not in self.arenas and segments > 0:
                self.arenas[(machine, numa)] = GrainArena(machine, numa, segments, seg_bytes // grain,
                                                          reserved.get(numa, ()), cards.get(numa))

    def _arenas_of(self, machine: str) -> List[GrainArena]:
        return [a for (m, _), a in sorted(self.arenas.items()) if m == machine]

    def _alloc(self, cands: list, pages: int, gpp: int, valve: Optional[str] = None, global_ok: bool = True):
        """(arena, runs) for an object of `pages` pages. `cands`: (arena, weight[, segments]) -- an arena may be held to
        some of its segments (the forwarding cards with cap room). The best-weighted candidate with room; else evict
        the oldest unit of the whole pool and look again (not when `global_ok` is false: only the candidates' own
        oldest may go); after `global_tries`, the oldest unit that has grains in the best candidate (the local
        fallback, counted, I7). With `valve` (a pre-copy of that request), when nothing is evictable either, the
        oldest unit still landing in a candidate is given up for room (counted). None: no room."""
        cands = [(c[0], c[1], c[2] if len(c) > 2 else None) for c in cands]
        got = self._alloc_once(cands, pages, gpp, global_ok)
        while got is None and valve is not None and self._void_for_room(valve, [a for a, _, _ in cands]):
            got = self._alloc_once(cands, pages, gpp, global_ok)
        return got

    def _void_for_room(self, rid: str, arenas: Sequence[GrainArena] = ()) -> bool:
        """Every grain is held by units that are still landing, so nothing is evictable and their last parts cannot
        land: give up the oldest such leaf unit nobody reads (another request's first) that has grains in `arenas`.
        Its landed parts go back to the free list, its generation rank is told to release the rest."""
        best = None
        for u in self.units.values():
            if not u.live or u.kids or not u.pending or (u.win.host is not None and u.win.host.readers):
                continue
            own = self._own(u)
            if any(x.move_by is not None or (x.host is not None and x.host.readers) for x in own):
                continue
            if not any(x.host is not None for x in own) and u.win.host is None:
                continue  # nothing of it in the host: giving it up frees nothing
            if arenas and not any(self._touches(u, a) for a in arenas):
                continue
            key = (u.rid == rid, u.last_use, u.uid)
            if best is None or key < best[0]:
                best = (key, u)
        if best is None:
            return False
        self._void(best[1], "room")
        return True

    def _alloc_once(self, cands: list, pages: int, gpp: int, global_ok: bool = True):
        need = pages * gpp
        if not cands:
            return None
        for i in range(self.global_tries + 1):
            fits = [(a.free_in(segs) * w, a, segs) for a, w, segs in cands if a.free_in(segs) >= need]
            if fits:
                _, a, segs = max(fits, key=lambda x: (x[0], x[1].key))
                return a, a.alloc(pages, gpp, segs)
            if global_ok and i < self.global_tries and self._evict_one(None):
                continue
            break
        for a, _, segs in sorted(cands, key=lambda x: (-x[1], x[0].key)):
            while a.free_in(segs) < need and self._evict_one(a):
                self._count("evict_local")
            if a.free_in(segs) >= need:
                return a, a.alloc(pages, gpp, segs)
        self._count("alloc_no_room")
        return None


    def _precopy_cands(self, gen_machine: Optional[str]) -> List[Tuple[GrainArena, float]]:
        """Where a pre-copy of a rank on `gen_machine` may go, (arena, weight): every context machine's arena (1.0:
        through its forwarding cards, under their caps, striped) and the generation machine's own (0.0: only what the
        cards cannot take; with `local_weight` >= 0 it competes by free grains x that weight, or by its capacity
        share when 0 < ... is not given)."""
        local = [] if self.placement == "ctx" or not gen_machine else self._arenas_of(gen_machine)
        remote = [a for m in sorted(self.ctx_machines) if m != gen_machine for a in self._arenas_of(m)]
        if self.local_weight < 0:
            w = 0.0
        else:
            total = sum(a.total for a in local + remote) or 1
            w = self.local_weight or max(1e-3, sum(a.total for a in local) / total * (len(local) + len(remote)))
        return [(a, w) for a in local] + [(a, 1.0) for a in remote]

    # ---- the pre-copy write caps (spec 2.5) ----

    def _instance(self, peer: Optional[str]) -> str:
        return str(self.peers.get(peer, {}).get("instance", ""))

    def _fresh(self, instance: str) -> List[Tuple[float, float, float]]:
        now = self.clock()
        return [r for r in self._reports.get(str(instance), {}).values() if now - r[2] <= self.step_fresh_s]

    def _inst_step(self, instance: str) -> float:
        """The instance's decode step: the shortest step_s its ranks reported in the last `step_fresh_s`, else the
        nominal `precopy_step_s`. The per-step quota and the write caps are both counted in it."""
        fresh = self._fresh(instance)
        return min(r[0] for r in fresh) if fresh else self.precopy_step_s

    def _inst_tok(self, instance: str) -> float:
        """Tokens per decode step of the instance: the mean of its ranks' fresh reports (1.0 before any)."""
        fresh = [r[1] for r in self._fresh(instance) if r[1] > 0]
        return sum(fresh) / len(fresh) if fresh else 1.0

    def _units(self, step: float) -> int:
        return max(1, math.floor(self.precopy_gibps * (1 << 30) * step / self.quota_unit + 1e-9))

    def _quota_now(self, instance: str) -> Tuple[int, int]:
        """(quota_bytes, quota_epoch) of the instance (I9: one value for all its ranks): whole units of quota_bps
        times the instance step, changed -- with a new epoch -- only when that moves down one unit or up two."""
        units = self._units(self._inst_step(instance))
        cur = self._quota.get(instance)
        if cur is None:
            cur = self._quota[instance] = [units, 1]
        elif units <= cur[0] - 1 or units >= cur[0] + 2:
            cur[0] = units
            cur[1] += 1
            self._count("quota_epochs")
        return cur[0] * self.quota_unit, cur[1]

    def _step_bytes(self, instance: str) -> int:
        cur = self._quota.get(instance)
        return (cur[0] if cur is not None else self._units(self._inst_step(instance))) * self.quota_unit

    def _ranks(self, instance: str) -> int:
        """W: the ranks of a generation instance (those that said hello), at least 1."""
        return max(1, sum(1 for i in self.peers.values() if i["role"] == "gen" and i["instance"] == str(instance)))

    def _contrib(self, peer: str, nbytes: int, cap: float) -> float:
        """The most bytes/s rank `peer` pushes through one card (machine) with `nbytes` planned there: its gen-side
        bucket (1/W of the cap), its per-step quota, and what it has planned there over one step."""
        inst = self._instance(peer)
        step = self._inst_step(inst)
        return min(cap / self._ranks(inst), self._step_bytes(inst) / step, nbytes / step)

    def _rate(self, out: Dict[str, int], cap: float) -> float:
        return sum(self._contrib(p, b, cap) for p, b in out.items())

    def _ema_add(self, table: dict, key, nbytes: float) -> None:
        now = self.clock()
        v, t = table.get(key, (0.0, now))
        table[key] = (v * math.exp(-max(0.0, now - t) / self.read_ema_s) + nbytes / self.read_ema_s, now)

    def _ema(self, table: dict, key) -> float:
        v, t = table.get(key, (0.0, self.clock()))
        return v * math.exp(-max(0.0, self.clock() - t) / self.read_ema_s)

    def _remote_reads(self, peer: Optional[str], h: _Host) -> None:
        """A load grant read by an engine on another machine goes through the forwarding cards of its grains."""
        if self.peers.get(peer, {}).get("machine") == h.machine:
            return  # this machine's engine: local C2C, no card
        for seg, _, n in h.runs:
            self._ema_add(self._reads_card, (h.machine, h.arena.cards[seg]), n * GRAIN_BYTES)
            self._ema_add(self._reads_node, h.machine, n * GRAIN_BYTES)

    def _headroom(self, card: Tuple[str, int]) -> float:
        """Bytes/s the card still has for writes: the cap less its reads' EMA (writes yield to reads) and the writes
        planned through it."""
        return self.card_bps - self._ema(self._reads_card, card) - self._rate(self._card_out.get(card, {}),
                                                                              self.card_bps)

    def _room(self, peer: str, card: Tuple[str, int], add: int) -> bool:
        """Whether `peer` may plan `add` more bytes through forwarding card `card` of machine card[0]: the card and
        the machine stay under their caps less their reads, and the card has no more than the limit of writers of
        its instance (`card_writers`, 0: half the instance's ranks)."""
        out = self._card_out.get(card, {})
        if peer not in out:
            inst = self._instance(peer)
            limit = self.card_writers or -(-self._ranks(inst) // 2)
            if sum(1 for p in out if self._instance(p) == inst) >= limit:
                return False
        trial = dict(out)
        trial[peer] = trial.get(peer, 0) + add
        if self._rate(trial, self.card_bps) + self._ema(self._reads_card, card) > self.card_bps * (1 + 1e-9):
            return False
        trial = dict(self._node_out.get(card[0], {}))
        trial[peer] = trial.get(peer, 0) + add
        return self._rate(trial, self.node_bps) + self._ema(self._reads_node, card[0]) <= self.node_bps * (1 + 1e-9)

    def _charge(self, t: _Task, runs) -> None:
        """A write into another machine counts on the forwarding cards and the machine it goes through until its
        writer reports the copy done (`copied`, or `drained` after a failure or a timeout)."""
        per: Dict[Tuple[str, int], int] = {}
        for seg, _, n in runs:
            card = (t.arena.machine, t.arena.cards[seg])
            per[card] = per.get(card, 0) + n * GRAIN_BYTES
        writer, machine, held = self._charges.setdefault(t.tid, (t.writer, t.arena.machine, {}))
        for card, b in per.items():
            held[card] = held.get(card, 0) + b
            d = self._card_out.setdefault(card, {})
            d[writer] = d.get(writer, 0) + b
            nd = self._node_out.setdefault(machine, {})
            nd[writer] = nd.get(writer, 0) + b
            self._peak["card"] = max(self._peak["card"], self._rate(d, self.card_bps) +
                                     self._ema(self._reads_card, card))
            self._peak["node"] = max(self._peak["node"], self._rate(nd, self.node_bps) +
                                     self._ema(self._reads_node, machine))

    def _uncharge(self, tid: int, landed: bool = False) -> None:
        got = self._charges.pop(tid, None)
        if got is None:
            return
        writer, machine, held = got
        for card, b in held.items():
            if landed:
                self._ema_add(self._writes_card, card, b)
            for table, key in ((self._card_out, card), (self._node_out, machine)):
                d = table.get(key)
                if d is None:
                    continue
                d[writer] = d.get(writer, 0) - b
                if d[writer] <= 0:
                    del d[writer]
                if not d:
                    del table[key]

    def _stripe_set(self, peer: str, remote: List[GrainArena], cards: int, machines: int):
        """(the cards a rank's next tasks go round-robin over, the other cards in order) of the other machines: first
        the cards it writes through already (no new writer), then open cards with the most headroom, new machines
        first until `machines` are covered, `cards` in all. The rest are the fallback when the set is full."""
        inst = self._instance(peer)
        limit = self.card_writers or -(-self._ranks(inst) // 2)
        info = {}
        for a in remote:
            for c in set(a.cards):
                out = self._card_out.get((a.machine, c), {})
                mine = peer in out
                info[(a, c)] = (mine, mine or sum(1 for p in out if self._instance(p) == inst) < limit,
                                self._headroom((a.machine, c)))
        pool = sorted(info, key=lambda x: (not info[x][0], -info[x][2], x[0].key, x[1]))
        chosen: List[Tuple[GrainArena, int]] = []
        used: set = set()
        while len(chosen) < cards:
            opened = [x for x in pool if info[x][1]]
            if not opened:
                break
            fresh = [x for x in opened if x[0].machine not in used] if len(used) < machines else []
            pick = (fresh or opened)[0]
            chosen.append(pick)
            used.add(pick[0].machine)
            pool.remove(pick)
        return chosen, pool

    def _on_card(self, peer: str, s: _Seg, need: int, seq, state: dict):
        """(arena, card, runs) on the first card of `seq` that has room for the segment under its caps and free grains
        in its segments; None. A card passed over for its caps is noted in `state` ("capped"), an arena whose cards
        had room but no free grains too ("full": only those the room valve may help)."""
        for a, c in seq:
            if not self._room(peer, (a.machine, c), need * GRAIN_BYTES):
                state["capped"] = True
                continue
            runs = a.alloc(s.n, self.fa_grains, a.segs_of({c}))
            if runs is not None:
                return a, c, runs
            state.setdefault("full", set()).add(a)
        return None

    def _local_first(self, local, need: int, nxt) -> bool:
        """With weighted global placement: whether this machine's arena (free grains x its weight) beats the free
        grains of the card the stripe would take next (`nxt`, or None)."""
        best = max((a.free * w for a, w in local if w > 0 and a.free >= need), default=0.0)
        if not best or nxt is None:
            return bool(best)
        a, c = nxt
        return best >= a.free_in(a.segs_of({c}))

    def stripe_need(self, instance: str) -> Tuple[int, int]:
        """(cards, machines) one rank's queued tasks span so that its quota fits `stripe_margin` of its 1/W bucket
        on each: ceil(q W / (margin x 25 GB/s)) and ceil(q W / (margin x 60 GB/s)) -- 10 and 4 for DEP16, 3 and 1 for
        DEP4 at 12 GiB/s."""
        q, w = self.precopy_gibps * (1 << 30), self._ranks(instance)
        return (max(1, math.ceil(q * w / (self.stripe_margin * self.card_bps))),
                max(1, math.ceil(q * w / (self.stripe_margin * self.node_bps))))

    def planned_per_step(self) -> dict:
        """Per forwarding card and machine, at the step of the (first) generation instance: the pre-copy bytes planned
        per step, the reads' EMA per step, and the caps: what the stats line shows."""
        inst = next(iter(self._quota), "")
        step = self._inst_step(inst)
        cards = sorted(set(self._card_out) | set(self._reads_card))
        nodes = sorted(set(self._node_out) | set(self._reads_node))
        return {"step_s": round(step, 6), "quota": {i: [q[0] * self.quota_unit, q[1]] for i, q in self._quota.items()},
                "cap_card": int(self.card_bps * step), "cap_node": int(self.node_bps * step),
                "cards": {f"{m}/{c}": int(self._rate(self._card_out.get((m, c), {}), self.card_bps) * step)
                          for (m, c) in cards if (m, c) in self._card_out},
                "nodes": {m: int(self._rate(self._node_out.get(m, {}), self.node_bps) * step)
                          for m in nodes if m in self._node_out},
                "reads_card": {f"{m}/{c}": int(self._ema(self._reads_card, (m, c)) * step) for (m, c) in cards
                               if (m, c) in self._reads_card},
                "reads_node": {m: int(self._ema(self._reads_node, m) * step) for m in nodes if m in self._reads_node},
                "peak_card": int(self._peak["card"] * step), "peak_node": int(self._peak["node"] * step)}

    # ---- units, ages, eviction ----

    def _touch(self, u: _Unit, now: float, force: bool = False) -> None:
        """A real use of `u` (I6): decode end, load, lookup, creation."""
        if "I6" in self.ablate and not force:
            return
        u.last_use = now
        u.seq = next(self._hseq)
        heapq.heappush(self._heap, (now, u.seq, u.uid))
        if len(self._heap) > 4 * len(self.units) + 64:
            self._heap = [(x.last_use, x.seq, x.uid) for x in self.units.values()]
            heapq.heapify(self._heap)

    def _own(self, u: _Unit) -> List[_Seg]:
        return [s for s in u.path if len(s.units) == 1 and u.uid in s.units]

    def _evictable(self, u: _Unit) -> bool:
        if not u.live or u.kids or u.pending or u.win.host is None or u.win.host.readers:
            return False
        for s in self._own(u):
            if s.host is None or s.host.readers or s.move_by is not None or s.state != OWNED:
                return False
        return True

    def _touches(self, u: _Unit, arena: GrainArena) -> bool:
        return (u.win.host is not None and u.win.host.arena is arena) or any(
            s.host is not None and s.host.arena is arena for s in self._own(u))

    def _evict_one(self, arena: Optional[GrainArena]) -> bool:
        if "I7" in self.ablate:
            return self._evict_object(arena)
        if arena is not None:
            best = None
            for u in self.units.values():
                if self._evictable(u) and self._touches(u, arena) and (best is None or u.last_use < best.last_use):
                    best = u
            if best is None:
                return False
            self._evict(best, "local", arena.machine, arena)
            return True
        skipped = []
        found = None
        while self._heap:
            item = heapq.heappop(self._heap)
            u = self.units.get(item[2])
            if u is None or u.seq != item[1]:
                continue
            skipped.append(item)
            if self._evictable(u):
                found = u
                break
        for item in skipped:
            if found is None or item[2] != found.uid:
                heapq.heappush(self._heap, item)
        if found is None:
            return False
        self._evict(found, "global", "")
        return True

    def _evict(self, u: _Unit, how: str, machine: str, arena: Optional[GrainArena] = None) -> None:
        own = self._own(u)
        grains = sum(n for _, _, n in u.win.host.runs) + sum(n for s in own for _, _, n in s.host.runs)
        if self.record_events:
            alts = [x.key for x in self.units.values()
                    if x is not u and self._evictable(x) and (arena is None or self._touches(x, arena))]
            self._event("evict", key=u.key, end=u.end, how=how, machine=machine, last_use=u.last_use, uid=u.uid,
                        alts=alts, removed=[s.key for s in own])
        self._count(f"evicted_{how}")
        self._count("evicted_grains", grains)
        self._void(u, "evicted")

    def _evict_object(self, arena: Optional[GrainArena]) -> bool:
        """I7 ablated: the oldest object nobody reads goes alone, like a key-by-key LRU (holes in its units)."""
        best, best_t = None, None
        for s in self.segs.values():
            h = s.host
            if h is not None and not h.readers and s.move_by is None and (arena is None or h.arena is arena):
                if best is None or s.last_use < best_t:
                    best, best_t = s, s.last_use
        for u in self.units.values():
            h = u.win.host
            if h is not None and not h.readers and u.win.state == OWNED and (arena is None or h.arena is arena):
                if best is None or u.win.last_use < best_t:
                    best, best_t = u.win, u.win.last_use
        if best is None:
            return False
        self._count("evicted_objects")
        if isinstance(best, _Seg):
            self.segs.pop(best.key, None)
        self._let_go(best.host)  # its unit stays listed, with a hole
        best.host = None
        best.state = LEAVING
        return True

    def _void(self, u: _Unit, cause: str) -> None:
        """The whole unit goes: its window and the segments only it uses (I13)."""
        if not u.live:
            return
        u.live = False
        self.units.pop(u.uid, None)
        if self.by_end.get(u.key) is u:
            del self.by_end[u.key]
        self._drop_win(u.win)
        for s in u.path:
            s.units.discard(u.uid)
            if not s.units and self.segs.get(s.key) is s:
                self._drop_seg(s)
        parent = u.parent if u.parent is not None and u.parent.live else None
        if parent is not None:
            parent.kids.discard(u.uid)
        for kid in list(u.kids):
            k = self.units.get(kid)
            if k is not None:
                k.parent = parent
                if parent is not None:
                    parent.kids.add(kid)
        u.kids = set()
        if cause != "evicted":
            self._event("void", key=u.key, end=u.end, cause=cause, rid=u.rid, uid=u.uid, by=self._by)
            self._count(f"void_{cause}")

    def _drop_win(self, w: Optional[_Win]) -> None:
        if w is None or w.state == LEAVING:
            return
        w.state = LEAVING
        if w.task is not None:
            self._drop_part(w.task, w)
        self._let_go(w.host)
        w.host = None

    def _drop_seg(self, s: _Seg) -> None:
        if self.segs.get(s.key) is s:
            del self.segs[s.key]
        s.state = LEAVING
        if s.task is not None:
            self._drop_part(s.task, s)
        if s.owner == GEN and s.rid is not None:
            self._note(s.rid, 0, s.start, s.n, False, False)  # the pool gave these blocks up: release them
        self._let_go(s.host)
        s.host = None

    def _drop_part(self, t: _Task, obj) -> None:
        """`obj` left task `t` before its report: its grains wait for the writer's copy or the check to end."""
        for i, (o, h) in enumerate(t.parts):
            if o is obj:
                del t.parts[i]
                t.dropped.append(h)
                h.obj = None
                if h.state not in (G_FREE, G_QUARANTINED):
                    h.state = G_RELEASED
                    self._code(h)
                break
        obj.task = None

    def _lose(self, s: _Seg, cause: str) -> None:
        """`s` has no valid copy any more: every unit that uses it is void (I13)."""
        if "I13" in self.ablate:
            self._count(f"lost_{cause}")
            self._drop_seg(s)  # its units keep standing, with a hole
            return
        for uid in list(s.units):
            u = self.units.get(uid)
            if u is not None:
                self._void(u, cause)
        if self.segs.get(s.key) is s:
            self._drop_seg(s)

    def _set_owned(self, s: _Seg) -> None:
        if s.state != OWNED:
            s.state = OWNED
            done = []
            for uid in s.units:
                u = self.units.get(uid)
                if u is not None:
                    u.pending -= 1
                    if u.pending == 0:
                        done.append(u)
            for u in done:  # completing one may delete its predecessor, which uses this segment too
                if u.live:
                    self._complete(u)

    def _set_landing(self, s: _Seg) -> None:
        if s.state == OWNED:
            s.state = LANDING
            for uid in s.units:
                u = self.units.get(uid)
                if u is not None:
                    u.pending += 1

    def _complete(self, u: _Unit) -> None:
        """Every part of `u` is owned by the host: the end it continued may go now (I13)."""
        src, u.source = u.source, None
        if src is not None:
            self._supersede(src, u)

    def _supersede(self, src: _Unit, by: _Unit) -> None:
        if not src.live or src is by or (src.kids - {by.uid}):
            return  # gone already, or a branch point other ends hang from
        self._event("supersede", key=src.key, end=src.end, by=by.key, by_end=by.end, by_pending=by.pending)
        self._count("superseded")
        self._void(src, "superseded")

    # ---- segments ----

    def _walk(self, chain: bytes, n: int) -> List[Tuple[_Seg, int]]:
        """The registered run of `chain`: (segment, blocks of it the chain matches) from block 0; the last one may be
        partial (the chain forks or ends inside it)."""
        out = []
        b = 0
        get = self.segs.get
        while b < n:
            s = get(chain[b * HB:(b + 1) * HB])
            if s is None or s.start != b:
                break
            m = min(s.n, n - b)
            if s.hashes[:m * HB] == chain[b * HB:(b + m) * HB]:
                k = m
            else:
                k = 1
                while k < m and s.hashes[k * HB:(k + 1) * HB] == chain[(b + k) * HB:(b + k + 1) * HB]:
                    k += 1
            out.append((s, k))
            b += k
            if k < s.n:
                break
        return out

    def _split(self, s: _Seg, k: int) -> _Seg:
        """Cut `s` after its first `k` blocks; the tail is a row of its own with every reference `s` had."""
        t = _Seg()
        t.key = s.hashes[k * HB:(k + 1) * HB]
        t.start, t.n = s.start + k, s.n - k
        t.hashes, s.hashes = s.hashes[k * HB:], s.hashes[:k * HB]
        t.sigs, s.sigs = s.sigs[k * SIG_BYTES:], s.sigs[:k * SIG_BYTES]
        t.known, s.known = s.known >> k, s.known & ((1 << k) - 1)
        s.n = k
        for f in ("owner", "rid", "gen", "state", "version", "last_use", "move_by", "attempt"):
            setattr(t, f, getattr(s, f))
        t.units = set(s.units)
        t.host = None
        t.task = None
        self.segs[t.key] = t
        for uid in s.units:
            u = self.units[uid]
            u.path.insert(u.path.index(s) + 1, t)
            if t.state != OWNED:
                u.pending += 1
        if s.host is not None:
            h1, h2 = self._split_host(s.host, k)
            s.host, t.host = h1, h2
            h2.obj = t
            for g in self.grants.values():
                if any(h is h1 for h in g.reads):
                    g.reads.append(h2)
                for i, (o, h) in enumerate(list(g.moves)):
                    if o is s:
                        g.moves.append((t, h2))
        if s.task is not None:
            task = s.task
            for i, (o, h) in enumerate(task.parts):
                if o is s:
                    h1, h2 = self._split_host(h, k)
                    task.parts[i] = (s, h1)
                    task.parts.insert(i + 1, (t, h2))
                    h2.obj = t
                    break
            t.task = task
        if s.rid is not None:
            req = self.reqs.get(s.rid)
            if req is not None and s in req.owned:
                req.owned.insert(req.owned.index(s) + 1, t)
        for req in self.reqs.values():
            for gid, pages in req.loads.items():
                for i, (o, n) in enumerate(pages):
                    if o is s:
                        pages[i] = (s, k)
                        pages.insert(i + 1, (t, n - k))
                        break
        self._count("splits")
        return t

    def _split_host(self, h: _Host, pages: int) -> Tuple[_Host, _Host]:
        """`h` keeps its first `pages` pages; a new host copy takes the rest, with the same readers and copies."""
        cut = pages * h.gpp
        a, b = [], []
        for seg, off, n in h.runs:
            if cut >= n:
                a.append((seg, off, n))
                cut -= n
            elif cut > 0:
                a.append((seg, off, cut))
                b.append((seg, off + cut, n - cut))
                cut = 0
            else:
                b.append((seg, off, n))
        t = _Host(h.arena, b, h.pages - pages, h.gpp, h.state, h.writer)
        t.readers, t.inflight = h.readers, h.inflight
        h.runs, h.pages = a, pages
        for hosts in self.quarantine.values():
            if h in hosts:
                hosts.append(t)
        return h, t

    def _new_seg(self, chain: bytes, start: int, n: int, owner: str, req: _Req, now: float) -> _Seg:
        s = _Seg()
        s.key = chain[start * HB:(start + 1) * HB]
        s.start, s.n = start, n
        s.hashes = chain[start * HB:(start + n) * HB]
        s.sigs = bytes(req.sigs[start * SIG_BYTES:(start + n) * SIG_BYTES])
        known = req.known[start:start + n]
        if known == b"\x01" * n:
            s.known = (1 << n) - 1
        else:
            s.known = sum(1 << i for i in range(n) if known[i])
        s.owner, s.rid, s.gen = owner, req.rid, req.gen
        s.state = LANDING
        self._bump(s)
        s.host, s.units, s.last_use, s.task, s.move_by, s.attempt = None, set(), now, None, None, 0
        self.segs[s.key] = s
        return s

    def _to_gen(self, s: _Seg, req: _Req) -> None:
        """The moved segment's owner is the generation rank now; its host copy is released (I2: after the new owner
        is registered; I3: back to the free list once its readers left)."""
        if self.record_events:
            src = req.resume.uid if req.resume is not None else None
            self._event("move", key=s.key, rid=req.rid, private=s.units == {src})
        h = s.host
        s.owner, s.rid, s.gen, s.host, s.task, s.attempt = GEN, req.rid, req.gen, None, None, 0
        self._bump(s)
        self._set_landing(s)
        self._let_go(h)
        req.owned.append(s)
        self._count("moved_segments")

    # ---- requests ----

    def _tombstoned(self, rid: str) -> bool:
        return rid in self.tombs and "I8" not in self.ablate

    def _tombstone(self, rid: str, why: str) -> None:
        now = self.clock()
        req = self.reqs.pop(rid, None)
        if req is not None:
            req.dead = True
        if "I8" in self.ablate:
            return
        self.tombs[rid] = (now, why)
        self._tomb_q.append((now, rid))

    def _new_req(self, rid: str, chain: bytes, peer: str) -> _Req:
        r = _Req()
        r.rid, r.chain, r.n, r.peer, r.at = rid, chain, len(chain) // HB, peer, self.clock()
        r.mode, r.grants, r.loads, r.resume, r.win = "unique", {}, {}, None, None
        r.sigs, r.known, r.sig_bad = bytearray(r.n * SIG_BYTES), bytearray(r.n), False
        r.gen, r.gen_peer, r.handed, r.unit, r.owned, r.tasks = None, None, False, None, [], {}
        r.ended, r.verify_bad, r.dead, r.expected_end = False, False, False, None
        self.reqs[rid] = r
        return r

    def _gen_owned(self, req: _Req, kinds: Tuple[str, ...] = (GEN, )) -> List[_Seg]:
        """The request's segments its ranks still own (the generation rank's; with CTX also copy-mode writes)."""
        return [s for s in req.owned if s.owner in kinds and s.rid == req.rid and self.segs.get(s.key) is s]

    def _maybe_done(self, req: _Req) -> None:
        if req.handed and req.ended and not req.tasks and not self._gen_owned(req, (GEN, CTX)):
            self._tombstone(req.rid, "done")

    def _kill(self, req: _Req, why: str, drained: bool, writer: str) -> None:
        """The request is gone (cancelled, failed, its generation rank lost its KV): what only it held is lost."""
        self._by = req.rid
        try:
            self._kill_req(req, why, drained, writer)
        finally:
            self._by = None

    def _kill_req(self, req: _Req, why: str, drained: bool, writer: str) -> None:
        self._count(f"lost_req_{why}")
        if "I8" in self.ablate and not req.handed:
            # without a tombstone nothing records that this id was released: it stays bound for a late hand-off
            for g in list(req.grants.values()):
                if g.loaded:
                    self._unpin(g)
            return
        for g in list(req.grants.values()):
            g.dead = True
            for s, _ in g.moves:
                if s.move_by == req.rid:
                    s.move_by = None
            if g.loaded:
                self._unpin(g)
        if req.win is not None and req.win.unit is None:
            w, req.win = req.win, None
            t = w.task
            if t is not None and t.tid in self.tasks:
                self._settle(t, drained, writer)
                w.task = None
                w.host = None
            self._drop_win(w)
        for t in list(req.tasks.values()):
            self._settle(t, drained, writer)
        req.tasks = {}
        for s in self._gen_owned(req, (GEN, CTX)):
            self._lose(s, "lost")
        if req.unit is not None and req.unit.live and req.unit.pending:
            self._void(req.unit, "lost")
        self._tombstone(req.rid, why)

    # ---- tasks ----

    def _new_task(self, kind: str, req: _Req, writer: str, arena: GrainArena, first: int, deadline: float) -> _Task:
        t = _Task()
        t.tid, t.rid, t.kind, t.writer, t.arena = next(self._ids), req.rid, kind, writer, arena
        t.parts, t.dropped, t.state, t.deadline, t.first, t.count, t.checker = [], [], "planned", deadline, first, 0, ""
        t.stamp = self._v
        self.tasks[t.tid] = t
        req.tasks[t.tid] = t
        return t

    def _settle(self, t: _Task, drained: bool, sender: str) -> None:
        """`t`'s request is gone: its grains are free once nothing can touch them. A check in flight keeps them
        quarantined to the mover until its answer; a planned copy to its writer until that writer drains (its
        `drained` covers its own copies only, never another rank's)."""
        self._retire(t)
        for o, h in t.parts + [(None, x) for x in t.dropped]:
            if o is not None:
                o.task = None
            if t.state == "checking":
                self._quarantine(h, t.checker)
            elif t.state == "planned" and not (drained and t.writer == sender):
                self._quarantine(h, t.writer)
            else:
                self._landed_io(h)
                self._let_go(h)
        if t.state != "planned" or (drained and t.writer == sender):
            self._uncharge(t.tid)

    def _retire(self, t: _Task) -> None:
        self.tasks.pop(t.tid, None)
        req = self.reqs.get(t.rid)
        if req is not None:
            req.tasks.pop(t.tid, None)
        self.retired[t.tid] = t
        self._retired_q.append((self.clock(), t.tid))

    def _current(self, t: _Task, o) -> bool:
        """I1: a report applies to an object that is still the one the task was made for, unchanged since."""
        if "I1" in self.ablate:
            return o.state != LEAVING
        if o.task is not t or o.state == LEAVING or o.version > t.stamp:
            return False
        return isinstance(o, _Win) or self.segs.get(o.key) is o

    def _verdict(self, msg: dict, group: int) -> str:
        """accept / refuse / resign (I12 ablated) for a mover's result."""
        if msg.get("error"):
            return "refuse"
        finite = not int(msg.get("nonfinite") or 0) and not int(msg.get("bad_pages") or 0)
        want = self.regions.get(int(group))
        if want is not None and msg.get("regions") is not None:
            finite = finite and [str(r[0]) for r in msg["regions"]] == want
        if "I10" in self.ablate:
            finite = True
        if not finite:
            return "refuse"
        if int(msg.get("mismatch_pages") or 0):
            return "resign" if "I12" in self.ablate else "refuse"
        return "accept"

    def _check(self, t: _Task) -> None:
        """Send a written task to its machine's mover with the writer's signatures, or wait for them."""
        parts = [(o, h) for o, h in t.parts if self._current(t, o)]
        if not t.parts:  # every part left while it was copied: nothing to check, its grains are free now
            for h in t.dropped:
                self._landed_io(h)
            self._retire(t)
            return
        if any(not o.full() for o, _ in parts if isinstance(o, _Seg)):
            if t.state != "sigwait":
                t.state = "sigwait"
                t.deadline = self.clock() + self.sig_wait_s
            return
        mover = self.movers.get(t.arena.machine)
        if mover is None:
            if t.state != "sigwait":  # no mover yet: bounded like a missing signature
                t.state = "sigwait"
                t.deadline = self.clock() + self.check_timeout_s
            return
        pages, sigs = [], []
        for o, h in t.parts:
            pages += split_pages(h.wire(), h.pages, h.gpp)
            sigs.append(o.sigs if len(o.sigs) == h.pages * SIG_BYTES else _ZERO_SIG * h.pages)
        t.state = "checking"
        t.checker = mover
        t.deadline = self.clock() + self.check_timeout_s
        self._send(mover, {"op": "copied", "task": t.tid, "rid": t.rid, "version": t.stamp, "group": self.fa_group,
                           "pages": pages, "machine": t.arena.machine}, b"".join(sigs))

    def _apply(self, t: _Task, resign: bytes = b"") -> None:
        """A passed landing: the host owns every current part now."""
        now = self.clock()
        off = 0
        for o, h in t.parts:
            n = h.pages
            if not self._current(t, o):
                self._landed_io(h)
                self._let_go(h)
                self._note(t.rid, t.tid, o.start, o.n, False, False)
                off += n
                continue
            if resign:
                o.sigs = resign[off * SIG_BYTES:(off + n) * SIG_BYTES]
                self._count("resigned_pages", n)
            off += n
            if o.host is not None and o.host is not h:
                self._count("owner_overwritten")  # only an ablated I1 gets here
            o.owner, o.host, o.task, o.gen, o.attempt, o.last_use = HOST, h, None, None, 0, now
            h.obj = o
            h.state = G_OWNED
            h.inflight = 0
            self._code(h)
            self._bump(o)
            self._note(t.rid, t.tid, o.start, o.n, True, False)
            self._set_owned(o)
        self._count("landed_tasks")
        for h in t.dropped:
            self._landed_io(h)
        self._retire(t)
        req = self.reqs.get(t.rid)
        if req is not None:
            self._maybe_done(req)

    def _refuse(self, t: _Task, why: str, give_up: bool = False) -> None:
        """A landing that did not pass: its grains are free again (the copy and the check ran); each segment gets
        another attempt (the generation rank still holds its pages, I2) or, after `max_attempts`, is given up."""
        self._count(f"refused_{why}")
        for o, h in t.parts:
            self._landed_io(h)
            self._let_go(h)
            if not self._current(t, o):
                continue
            o.task = None
            o.attempt += 1
            if give_up or o.attempt >= self.max_attempts:
                self._note(t.rid, t.tid, o.start, o.n, False, False)
                self._lose(o, why)
            else:
                self._note(t.rid, t.tid, o.start, o.n, False, True)
        for h in t.dropped:
            self._landed_io(h)
        self._retire(t)
        req = self.reqs.get(t.rid)
        if req is not None:
            self._maybe_done(req)

    def _fail(self, t: _Task, why: str, to: str) -> None:
        """A transfer that failed or timed out: its grains are quarantined (I11), its segments planned again."""
        self._count(f"failed_{why}")
        for o, h in t.parts:
            self._quarantine(h, to)
            if t.kind == "win":
                o.task = None
                o.host = None
                if o.unit is not None:
                    self._void(o.unit, why)
                else:
                    req = self.reqs.get(t.rid)
                    if req is not None and req.win is o:
                        req.win = None
                    self._drop_win(o)
                continue
            if not self._current(t, o):
                continue
            o.task = None
            o.attempt += 1
            if o.attempt >= self.max_attempts:
                self._note(t.rid, t.tid, o.start, o.n, False, False)
                self._lose(o, why)
            else:
                self._note(t.rid, t.tid, o.start, o.n, False, True)
        for h in t.dropped:
            self._quarantine(h, to)
        self._retire(t)

    # ---- grants ----

    def _unpin(self, g: _Grant) -> None:
        if g.pinned:
            g.pinned = False
            for _, h in g.moves:
                self._unread(h)
        self._close_grant(g)

    def _close_grant(self, g: _Grant) -> None:
        """A grant goes once its copies ran, its pins are released and its moves were decided (hand-off or loss)."""
        if g.loaded and not g.pinned and (not g.moves or g.handed or g.dead) and g.gid in self.grants:
            del self.grants[g.gid]
            req = self.reqs.get(g.rid)
            if req is not None:
                req.grants.pop(g.gid, None)

    def _moves(self, req: _Req, unit: Optional[_Unit], s: _Seg) -> bool:
        """2.2 rule 3: only a private segment of the unit this request continues moves."""
        if req.mode == "copy" or s.move_by is not None:
            return False
        if "I14" in self.ablate:
            return True
        return unit is not None and s.units == {unit.uid}

    # ---- handlers ----

    def _on_hello(self, msg: dict, payload: bytes) -> None:
        peer, role = msg.get("peer"), msg.get("role")
        if role not in ROLES:
            self._reply(msg, REFUSED, error=f"role {role!r}: one of {ROLES}")
            return
        fp = msg.get("fingerprint")
        doc = msg.get("layout")
        if doc is not None and fp is not None and _doc_fingerprint(doc) != fp:
            self._count("refused_layout")
            self._reply(msg, REFUSED, error="the layout document does not have the fingerprint it came with")
            return
        if fp is None and role != "mover":
            self._count("refused_layout")
            self._reply(msg, REFUSED, error="every rank reports its layout fingerprint at hello (red team F16)")
            return
        if fp is not None:
            if self.fingerprint is None:
                self.fingerprint = fp
            elif fp != self.fingerprint:
                self._count("refused_layout")
                self._reply(msg, REFUSED, error=f"layout fingerprint {fp} differs from the pool's {self.fingerprint}")
                return
        if doc is not None and not self.regions:
            self._set_layout(doc)
        machine = str(msg.get("machine", ""))
        info = {"role": role, "machine": machine, "numa": int(msg.get("numa", 0) or 0),
                "instance": str(msg.get("instance", "")), "rank": int(msg.get("rank", -1) or 0),
                "name": msg.get("name")}
        if role == "mover":
            export = msg.get("export")
            if export is not None:
                seen = self.exports.get(machine)
                if seen is not None and seen.get("pid") != export.get("pid"):
                    self._count("refused_second_export")
                    self._reply(msg, REFUSED, error=f"a second arena export of {machine}: its mover restarted")
                    return
                try:
                    self._add_arena(machine, export)
                except (ValueError, KeyError, TypeError) as exc:
                    self._reply(msg, REFUSED, error=str(exc))
                    return
                self.exports[machine] = export
            elif not self._arenas_of(machine):
                self._count("mover_without_arena")
            self.movers[machine] = peer
            for p, i in self.peers.items():
                if i["role"] != "mover" and p != peer:
                    self._send(p, {"op": "hello", "exports": {machine: self.exports.get(machine)}})
        elif role == "ctx":
            self.ctx_machines.add(machine)
        else:
            self.gen_machines.add(machine)
            self.gen_peers[(info["instance"], info["rank"])] = peer
        self.peers[peer] = info
        self._reply(msg, OK, peer=peer, exports=self.exports, fa_group=self.fa_group, win_group=self.win_group,
                    fa_grains=self.fa_grains, win_grains=self.win_grains, segment_blocks=self.segment_blocks,
                    version=self._v)

    def _set_layout(self, doc: dict) -> None:
        fa = [g for g in doc["groups"] if g[1] is None]
        win = [g for g in doc["groups"] if g[1] is not None]
        if len(fa) == 1:
            self.fa_group = int(fa[0][0])
            self.fa_page_bytes = sum(int(r[0]) for r in fa[0][2])
            self.fa_grains = grains_for(self.fa_page_bytes)
        if len(win) == 1:
            self.win_group = int(win[0][0])
            self.win_grains = grains_for(sum(int(r[0]) for r in win[0][2]))
        self.regions = {int(g[0]): [str(r[2]) for r in g[2]] for g in doc["groups"]}

    def _eta(self, s: _Seg) -> float:
        if s.task is not None:
            return self.plan_eta_s
        return self.gen_eta_s

    def _on_lookup(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, error="released request id")
            return
        now = self.clock()
        req = self.reqs.get(rid)
        if req is not None and req.handed:
            self._reply(msg, REFUSED, rid=rid, error="this request was handed off")
            return
        if req is None or req.chain != payload:
            if req is not None and (req.grants or req.win is not None or req.tasks):
                self._reply(msg, REFUSED, rid=rid, error="a bound request cannot change its chain")
                return
            req = self._new_req(rid, payload, msg.get("peer"))
        req.peer, req.at = msg.get("peer"), now
        n = req.n
        max_end = min(int(msg.get("max_end", n - 1)), n)
        walk = self._walk(req.chain, n)
        fa = host = resume = ready = 0
        wait_s = worst = 0.0
        all_host = True
        segs, keep = [], 0
        for s, k in walk:
            owned = s.owner == HOST and s.state == OWNED
            if "I5" in self.ablate and not owned:
                break
            w = 0.0 if owned else self._eta(s)
            worst = max(worst, w)
            fa = s.start + k
            all_host = all_host and owned
            if all_host:
                host = fa
            segs.append([s.start, k, s.owner, s.host.machine if s.host is not None else "", s.version, round(w, 3)])
            if k < s.n:
                break
            u = self.by_end.get(s.hashes[-HB:])
            if u is None or not u.live or u.end != fa:
                continue
            self._touch(u, now)
            if fa > max_end or u.win.state == LEAVING:
                continue
            win_owned = u.win.state == OWNED
            if "I5" in self.ablate and not win_owned:
                continue
            resume, keep = fa, len(segs)
            wait_s = max(worst, 0.0 if win_owned else self.win_eta_s)
            if all_host and win_owned:
                ready = fa
        if ready == resume:
            wait_s = 0.0
        self._count("lookup_resume" if resume else "lookup_miss")
        if resume > ready:
            self._count("lookup_wait")
        self._reply(msg, OK, rid=rid, blocks=n, fa=fa, host=host, resume=resume, ready=ready, wait_s=round(wait_s, 3),
                    segs=segs[:keep])

    def _on_bind(self, msg: dict, payload: bytes) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, error="released request id")
            return
        now = self.clock()
        req = self.reqs.get(rid)
        if req is not None and payload and req.chain != payload and (req.grants or req.win is not None or req.tasks):
            self._reply(msg, REFUSED, rid=rid, error="a bound request cannot change its chain")
            return
        if req is None or (payload and req.chain != payload):
            if not payload:
                self._reply(msg, GONE, rid=rid, error="no chain: look the request up first")
                return
            req = self._new_req(rid, payload, peer)
        if req.handed:
            self._reply(msg, REFUSED, rid=rid, error="this request was handed off")
            return
        req.peer, req.at = peer, now
        req.mode = str(msg.get("mode", "unique"))
        want = max(0, min(int(msg.get("hit", 0)), req.n))
        frm = int(msg.get("from", 0))
        walk = self._walk(req.chain, req.n)
        unit = None
        if want > 0:
            for s, k in walk:
                if k == s.n and s.start + s.n == want:
                    u = self.by_end.get(s.hashes[-HB:])
                    if u is not None and u.live and u.end == want and u.win.state != LEAVING:
                        unit = u
                    break
        g = _Grant()
        g.gid, g.rid, g.reads, g.moves, g.pinned, g.loaded, g.handed, g.dead, g.peer = (
            next(self._ids), rid, [], [], True, False, False, False, peer)
        reads, sigs, pages = [], [], []
        wait = None
        hit = 0
        if unit is not None:
            req.resume = unit
            self._touch(unit, now)
            hit = want
            for s, k in walk:
                if s.start >= want:
                    break
                if s.start + s.n <= frm:
                    continue
                owned = s.owner == HOST and s.state == OWNED and s.host is not None
                if not owned:
                    if s.state == LANDING and "I5" not in self.ablate:
                        wait = [s.start, round(self._eta(s), 3)]
                    else:
                        hit = s.start  # gone since the lookup: shorter (the load-failure path)
                    break
                h = s.host
                self._read(h)
                self._remote_reads(peer, h)
                s.last_use = now
                move = self._moves(req, unit, s)
                if move:
                    s.move_by = rid
                    g.moves.append((s, h))
                else:
                    g.reads.append(h)
                reads.append([s.start, s.n, h.machine, h.arena.numa, int(move), h.wire()])
                sigs.append(s.sigs)
                pages.append((s, s.n))
                if s.full():
                    req.sigs[s.start * SIG_BYTES:(s.start + s.n) * SIG_BYTES] = s.sigs
                    req.known[s.start:s.start + s.n] = b"\x01" * s.n
            win = None
            if frm <= want and wait is None and hit == want:
                w = unit.win
                if w.state == OWNED and w.host is not None:
                    self._read(w.host)
                    self._remote_reads(peer, w.host)
                    g.reads.append(w.host)
                    win = [want, w.host.machine, w.host.arena.numa, w.pages, w.host.wire()]
                    sigs.append(w.sigs)
                    pages.append((w, w.pages))
                elif "I5" not in self.ablate:
                    wait = [want, self.win_eta_s]
                else:
                    hit = 0
        else:
            win = None
            if want > 0:
                self._count("bind_short")
        write = None
        fa_write = []
        if frm == 0 and int(msg.get("win_pages", 0) or 0) > 0:
            if req.win is None:
                write = self._win_write(req, int(msg["win_pages"]), peer, now)
            elif req.win.unit is None and req.win.task is not None and req.win.task.tid in self.tasks:
                write = self._write_info(req.win)  # a bind again (its first answer was lost): the same target
        if frm == 0 and req.mode == "copy":
            old = [t for t in req.tasks.values() if t.kind == "fa"]
            fa_write = [self._fa_info(t) for t in old] if old else self._fa_writes(req, peer, now)
        if g.reads or g.moves:
            self.grants[g.gid] = g
            req.grants[g.gid] = g
            req.loads[g.gid] = pages
        else:
            g.gid = 0
        status = WAIT if (wait is not None and not reads and win is None) else OK
        self._count("bind_moves", len(g.moves))
        self._count("bind_copies", len(g.reads))
        if wait is not None:
            self._count("bind_wait")
        self._reply(msg, status, b"".join(sigs), rid=rid, grant=g.gid, version=self._v, hit=hit, reads=reads,
                    wait=wait, win=win, write=write, fa_write=fa_write)

    def _win_write(self, req: _Req, pages: int, peer: str, now: float) -> Optional[dict]:
        info = self.peers.get(peer, {})
        machine = info.get("machine", "")
        cands = [(a, 2.0 if a.numa == info.get("numa", 0) else 1.0) for a in self._arenas_of(machine)]
        got = self._alloc(cands, pages, self.win_grains)
        if got is None:
            self._count("win_no_room")
            return None
        arena, runs = got
        w = _Win()
        w.key, w.end, w.pages, w.sigs, w.state = req.chain[(req.n - 1) * HB:req.n * HB], req.n, pages, b"", LANDING
        w.unit, w.rid, w.last_use = None, req.rid, now
        self._bump(w)
        w.host = self._new_host(arena, runs, pages, self.win_grains, peer)
        w.host.obj = w
        t = self._new_task("win", req, peer, arena, req.n, now + self.win_timeout_s)
        t.parts.append((w, w.host))
        t.count = pages
        w.task = t
        req.win = w
        return self._write_info(w)

    @staticmethod
    def _write_info(w: _Win) -> dict:
        t = w.task
        return {"task": t.tid, "version": t.stamp, "end": w.end, "machine": w.host.machine,
                "numa": w.host.arena.numa, "pages": w.pages, "runs": w.host.wire()}

    @staticmethod
    def _fa_info(t: _Task) -> list:
        s, h = t.parts[0]
        return [t.tid, t.stamp, s.start, s.n, h.machine, h.arena.numa, h.wire()]

    def _fa_writes(self, req: _Req, peer: str, now: float) -> List[list]:
        """Copy mode: the request's new FA blocks are written by the context rank into the arena now."""
        walk = self._walk(req.chain, req.n)
        if walk and walk[-1][1] < walk[-1][0].n:
            self._split(walk[-1][0], walk[-1][1])
        start = walk[-1][0].start + walk[-1][1] if walk else 0
        info = self.peers.get(peer, {})
        out = []
        for s in self._new_run(req, start, CTX, now):
            need = s.n * self.fa_grains
            cands = []
            for m in sorted(self.ctx_machines):
                for a in self._arenas_of(m):
                    if a.machine == info.get("machine"):
                        cands.append((a, 2.0))  # this machine's arena: C2C, no card
                        continue
                    ok = {c for c in set(a.cards) if self._room(peer, (a.machine, c), need * GRAIN_BYTES)}
                    if ok:
                        cands.append((a, 1.0, a.segs_of(ok)))
            got = self._alloc(cands, s.n, self.fa_grains)
            if got is None:
                self._drop_seg(s)
                break
            arena, runs = got
            h = self._new_host(arena, runs, s.n, self.fa_grains, peer)
            h.obj = s
            t = self._new_task("fa", req, peer, arena, s.start, now + self.plan_due_s)
            t.parts.append((s, h))
            t.count = s.n
            s.task = t
            if arena.machine != info.get("machine"):
                self._charge(t, runs)  # it goes through that machine's forwarding card
            req.owned.append(s)
            out.append(self._fa_info(t))
        return out

    def _new_run(self, req: _Req, start: int, owner: str, now: float) -> List[_Seg]:
        """New rows for blocks [start, n) of the request's chain, cut at `segment_blocks` boundaries."""
        out = []
        b = start
        sb = self.segment_blocks
        while b < req.n:
            e = min(req.n, (b // sb + 1) * sb)
            out.append(self._new_seg(req.chain, b, e - b, owner, req, now))
            b = e
        return out

    def _on_load_done(self, msg: dict, payload: bytes) -> None:
        g = self.grants.get(int(msg.get("grant", 0) or 0))
        if g is None or g.loaded:
            self._count("late_load_done")
            return
        g.loaded = True
        for h in g.reads:
            self._unread(h)
        g.reads = []
        if g.handed or g.dead or "I14" in self.ablate:
            self._unpin(g)
        self._close_grant(g)

    def _on_verified(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if msg.get("ok") and not msg.get("error"):
            self._count("verified_ok")
            return
        self._count("verified_bad")
        req = self.reqs.get(rid)
        if req is None:
            return
        req.verify_bad = True
        meta = msg.get("meta") or {}
        gids = meta.get("grants") or ([meta["grant"]] if "grant" in meta else list(req.loads))
        pages = [p for gid in gids for p in req.loads.get(int(gid), [])]
        bad = msg.get("mismatch") or []
        if msg.get("error") or not bad or int(msg.get("mismatch_pages") or 0) > len(bad):
            objs = [o for o, _ in pages]
        else:
            objs, cum, j = [], 0, 0
            marks = sorted(int(i) for i in bad)
            for o, n in pages:
                while j < len(marks) and marks[j] < cum + n:
                    if not objs or objs[-1] is not o:
                        objs.append(o)
                    j += 1
                cum += n
        for o in objs:
            if isinstance(o, _Win):
                if o.unit is not None:
                    self._void(o.unit, "verify")
            elif self.segs.get(o.key) is o:
                self._lose(o, "verify")

    def _sigs_in(self, req: _Req, first: int, sigs: List[int]) -> bool:
        """Writer signatures of blocks [first, first + len) of the request; False if one differs from a signature
        another writer registered for the same block (I12: refused, never re-signed)."""
        blob = pack_u64(sigs)
        n = len(sigs)
        if first < 0 or first + n > req.n:
            return False
        req.sigs[first * SIG_BYTES:(first + n) * SIG_BYTES] = blob
        req.known[first:first + n] = b"\x01" * n
        ok = True
        for s, k in self._walk(req.chain, min(req.n, first + n)):
            lo, hi = max(first, s.start), min(first + n, s.start + k)
            if lo >= hi:
                continue
            i0, i1 = lo - s.start, hi - s.start
            mask = ((1 << (i1 - i0)) - 1) << i0
            mine = blob[(lo - first) * SIG_BYTES:(hi - first) * SIG_BYTES]
            have = s.known & mask
            if have == mask:  # another writer signed all of these: they must agree, block by block
                ok = ok and s.sigs[i0 * SIG_BYTES:i1 * SIG_BYTES] == mine
                continue
            for i in range(i0, i1) if have else ():
                if s.known >> i & 1 and s.sigs[i * SIG_BYTES:(i + 1) * SIG_BYTES] != \
                        mine[(i - i0) * SIG_BYTES:(i - i0 + 1) * SIG_BYTES]:
                    ok = False
            if s.rid == req.rid:
                keep = bytearray(s.sigs)
                for i in range(i0, i1):
                    if not s.known >> i & 1:
                        keep[i * SIG_BYTES:(i + 1) * SIG_BYTES] = mine[(i - i0) * SIG_BYTES:(i - i0 + 1) * SIG_BYTES]
                s.sigs = bytes(keep)
                s.known |= mask
        return ok

    def _on_sig(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._count("sig_after_tomb")
            return
        req = self.reqs.get(rid)
        if req is None:
            self._count("sig_unknown")
            return
        first = int((msg.get("meta") or {}).get("first", 0))
        verdict = self._verdict(msg, int(msg.get("group", self.fa_group)))
        try:
            sigs = [int.from_bytes(payload[i:i + SIG_BYTES], "little") for i in range(0, len(payload), SIG_BYTES)]
        except ValueError:
            sigs = []
        if verdict != "accept" or len(sigs) != int(msg.get("pages", len(sigs))) or not sigs:
            self._count("sig_refused")
            self._bad_new(req, "sig")
            return
        if not self._sigs_in(req, first, sigs):
            self._count("sig_conflict")
            self._bad_new(req, "sig_conflict")
            return
        for t in list(req.tasks.values()):
            if t.state == "sigwait":
                self._check(t)

    def _bad_new(self, req: _Req, why: str) -> None:
        """The request's new blocks cannot be registered (a refused or conflicting signature): its new end is void."""
        req.sig_bad = True
        if req.unit is not None and req.unit.live:
            self._void(req.unit, why)
        for s in self._gen_owned(req, (GEN, CTX)):
            if not s.units:
                self._drop_seg(s)

    def _on_win_landed(self, msg: dict, payload: bytes) -> None:
        tid = int((msg.get("meta") or {}).get("task", 0) or 0)
        t = self.tasks.get(tid)
        if t is None or t.kind != "win":
            self._count("stale_win_landed")
            rt = self.retired.get(tid)
            if rt is not None:  # its D2H and its signing both ran: nothing more touches those grains
                self._unquarantine(rt.writer, [h for _, h in rt.parts] + rt.dropped)
            return
        w, h = t.parts[0] if t.parts else (None, None)
        verdict = self._verdict(msg, int(msg.get("group", self.win_group)))
        for x in t.dropped:
            self._landed_io(x)
        self._retire(t)
        if w is None or not self._current(t, w):
            if h is not None:
                self._landed_io(h)
                self._let_go(h)
            return
        w.task = None
        if verdict == "accept" and len(payload) == w.pages * SIG_BYTES:
            w.sigs = payload
            w.state = OWNED
            h.state = G_OWNED
            h.inflight = 0
            self._code(h)
            self._bump(w)
            self._count("win_landed")
            if w.unit is not None:
                w.unit.pending -= 1
                if w.unit.pending == 0:
                    self._complete(w.unit)
            return
        self._count("win_refused")
        self._landed_io(h)
        if w.unit is not None:
            self._void(w.unit, "win_refused")
        else:
            req = self.reqs.get(w.rid)
            if req is not None and req.win is w:
                req.win = None
            self._drop_win(w)

    def _on_handoff(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._count("handoff_after_tomb")
            return
        req = self.reqs.get(rid)
        if req is None or req.handed:
            self._count("handoff_unknown" if req is None else "handoff_twice")
            return
        if req.verify_bad:
            self._count("handoff_unverified")
            self._kill(req, "unverified", True, req.peer)
            return
        now = self.clock()
        gen = msg.get("gen") or ["", -1, ""]
        req.gen = (str(gen[0]), int(gen[1]), str(gen[2]) if len(gen) > 2 else "")
        req.gen_peer = req.gen_peer or self.gen_peers.get((req.gen[0], req.gen[1]))
        req.handed = True
        n = min(req.n, int(msg.get("blocks", req.n) or req.n))
        loaded = int(msg.get("loaded", req.resume.end if req.resume is not None else 0) or 0)
        copy_only = bool(msg.get("copy")) or req.mode == "copy"
        src = req.resume.uid if req.resume is not None else None
        max_new = int(msg.get("max_new") or 0)
        if max_new > 0:  # phase 1's estimate: max_new / tokens per step x the instance's step
            expected = max_new / self._inst_tok(req.gen[0]) * self._inst_step(req.gen[0])
            req.expected_end = now + expected
            if not copy_only and self._short_decode(req, n, loaded, src, expected):
                copy_only = True
                self._count("short_decode_copy")
        for g in list(req.grants.values()):
            g.handed = True
            for s, h in g.moves:
                if s.move_by == rid:
                    s.move_by = None
                    private = s.units == {src} or "I14" in self.ablate  # a fork may have shared it since the bind
                    if (not copy_only and private and s.owner == HOST and s.host is h and s.start + s.n <= loaded
                            and self.segs.get(s.key) is s):
                        self._to_gen(s, req)
                    else:
                        self._count("move_kept_as_copy")
            if g.loaded or "I14" in self.ablate:
                self._unpin(g)
        if req.mode != "copy":
            walk = self._walk(req.chain, n)
            if walk and walk[-1][1] < walk[-1][0].n:
                self._split(walk[-1][0], walk[-1][1])
                walk = self._walk(req.chain, n)
            start = walk[-1][0].start + walk[-1][1] if walk else 0
            fresh = self._new_run(req, start, GEN, now) if (req.win is not None and not req.sig_bad) else []
            req.owned.extend(fresh)
            path = [s for s, _ in walk] + fresh
        else:
            path = [s for s, _ in self._walk(req.chain, n)]
        if req.win is not None and req.win.state != LEAVING and not req.sig_bad and path and \
                sum(s.n for s in path) == n:
            self._new_unit(req, path, now)
        elif req.win is not None:
            w, req.win = req.win, None
            self._drop_win(w)
        if msg.get("want_drop"):
            self._send(req.peer, {"op": "drop_ok", "rid": rid})
        self._count("handoffs")
        self._maybe_done(req)

    def _short_decode(self, req: _Req, n: int, loaded: int, src: Optional[int], expected: float) -> bool:
        """2.2 rule 5: a decode too short for its pre-copy -- expected seconds x quota_bps under the chain's private
        bytes (the segments a move would hand the generation rank plus the new blocks) -- moves nothing: the host
        keeps the old blocks and the generation rank pre-copies only the new ones."""
        moving = [s for g in req.grants.values() for s, h in g.moves
                  if s.move_by == req.rid and s.owner == HOST and s.host is h and s.start + s.n <= loaded
                  and self.segs.get(s.key) is s and (s.units == {src} or "I14" in self.ablate)]
        if not moving:
            return False
        walk = self._walk(req.chain, n)
        fresh = n - (walk[-1][0].start + walk[-1][1] if walk else 0) if req.win is not None and not req.sig_bad else 0
        private = (sum(s.n for s in moving) + max(0, fresh)) * self.fa_page_bytes
        return expected * self.precopy_gibps * (1 << 30) < private

    def _new_unit(self, req: _Req, path: List[_Seg], now: float) -> None:
        key = req.chain[(req.n - 1) * HB:req.n * HB]
        old = self.by_end.get(key)
        if old is not None and old.live:
            w, req.win = req.win, None
            self._drop_win(w)  # the same end is registered already (a duplicate request)
            self._count("unit_duplicate")
            return
        u = _Unit()
        u.uid, u.key, u.end, u.path, u.win = next(self._ids), key, req.n, path, req.win
        u.kids, u.rid, u.live, u.parent, u.source = set(), req.rid, True, None, None
        for s in path[:-1]:
            p = self.by_end.get(s.hashes[-HB:])
            if p is not None and p.live and p.end == s.start + s.n:
                u.parent = p
        if u.parent is not None:
            u.parent.kids.add(u.uid)
        for s in path:
            s.units.add(u.uid)
        u.pending = sum(1 for s in path if s.state != OWNED) + (0 if u.win.state == OWNED else 1)
        req.win.unit = u
        req.unit = u
        self.units[u.uid] = u
        self.by_end[key] = u
        self._touch(u, now, force=True)
        src = req.resume if req.resume is not None and req.resume.live and req.resume is not u else None
        if src is not None and "I13" in self.ablate:
            self._supersede(src, u)  # I13 ablated: the old end goes before the new one landed
        elif src is not None:
            u.source = src
        if u.pending == 0:
            self._complete(u)

    def _on_precopy_plan(self, msg: dict, payload: bytes) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        req = self.reqs.get(rid)
        gen = msg.get("gen") or (req.gen if req is not None and req.gen else None) or ("", -1)
        inst = str(gen[0]) if gen and gen[0] != "" else self._instance(peer)
        rank = int(gen[1]) if len(gen) > 1 else -1
        step, tok = float(msg.get("step_s") or 0.0), float(msg.get("tok_per_step") or 0.0)
        if step > 0:  # this rank's measured decode step (and tokens per step): the instance's clock
            self._reports.setdefault(inst, {})[rank] = (step, tok if tok > 0 else 1.0, self.clock())
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, tasks=[], left=0, quota_bps=0, quota_bytes=0, quota_epoch=0, due_s=0)
            return
        if req is None or not req.handed:
            self._reply(msg, WAIT if req is not None else GONE, rid=rid, tasks=[], left=0, quota_bps=0,
                        quota_bytes=0, quota_epoch=0, due_s=0, wait_s=self.plan_wait_s)
            return
        req.gen_peer = peer
        now = self.clock()
        quota_bytes, epoch = self._quota_now(inst)
        if "I9" in self.ablate:  # the asking rank's own step, no instance minimum, no hysteresis: ranks diverge
            quota_bytes = self._units(step if step > 0 else self._inst_step(inst)) * self.quota_unit
        budget = int(msg.get("pages", 1 << 40) or (1 << 40))
        gen_machine = self.peers.get(peer, {}).get("machine")
        cands = self._precopy_cands(gen_machine)
        local = [(a, w) for a, w in cands if a.machine == gen_machine]
        remote = [a for a, _ in cands if a.machine != gen_machine]
        if req.expected_end is None:
            due, deadline = self.plan_due_s, now + self.plan_due_s
        else:  # the copies are due when the decode is expected to end; the timeout counts from then
            due, deadline = max(0.0, req.expected_end - now), max(now, req.expected_end) + self.plan_due_s
        todo = [s for s in self._gen_owned(req) if s.task is None]
        made: List[_Task] = []
        state = {"cur": None, "capped": False}

        def mine(x: _Seg) -> bool:  # the room valve may give up some of these while they are being planned
            return self.segs.get(x.key) is x and x.owner == GEN and x.rid == rid and x.task is None

        def place(s: _Seg, arena: GrainArena, runs, first_of_task: bool) -> None:
            h = self._new_host(arena, runs, s.n, self.fa_grains, peer)
            h.obj = s
            cur = state["cur"]
            if (first_of_task or cur is None or cur.arena is not arena or cur.count + s.n > self.task_pages
                    or cur.first + cur.count != s.start):
                cur = state["cur"] = self._new_task("pre", req, peer, arena, s.start, deadline)
                made.append(cur)
            cur.parts.append((s, h))
            cur.count += s.n
            s.task = cur
            if arena.machine != gen_machine:
                self._charge(cur, runs)

        def overflow(s: _Seg, need: int) -> bool:
            """What the other machines' cards cannot take goes to this machine's arena (local eviction only, the
            room valve last); None there too: the rest waits."""
            got = self._alloc([(a, max(w, 1.0)) for a, w in local], s.n, self.fa_grains,
                              valve=None if made else rid, global_ok=False) if local else None
            if got is None:
                return False
            if not mine(s):  # the room valve gave it up meanwhile
                got[0].release(got[1])
                return True
            if state["capped"]:
                self._count("precopy_capped_local")
            place(s, got[0], got[1], False)
            return True

        segs = []
        for s in todo:
            if budget < s.n and segs:
                break
            segs.append(s)
            budget -= s.n
        if self.stripe:
            # one card per task, round-robin over the cards with the most headroom, alternating machines; a short
            # request gets smaller tasks, not fewer: its tasks span min(its segments, the stripe need) cards
            need_cards, need_machines = self.stripe_need(inst)
            pages = sum(x.n for x in segs)
            ntasks = max(-(-pages // self.task_pages), min(len(segs), need_cards)) if segs else 0
            cuts = [0]  # exactly `ntasks` chunks of consecutive rows, as even as can be
            for i in range(ntasks):
                cuts.append(cuts[-1] + len(segs) // ntasks + (1 if i < len(segs) % ntasks else 0))
            rr, rest = self._stripe_set(peer, remote, need_cards, need_machines)
            k, evictions, stop, taken = 0, 0, False, []
            for lo, hi in zip(cuts, cuts[1:]):
                card, first = None, True  # the (arena, card) this task took
                for s in segs[lo:hi]:
                    if not mine(s):
                        continue
                    need = s.n * self.fa_grains
                    # its card; else the stripe's next card; if that one is full, a card this plan has not used yet
                    # (not another of the stripe's: that would narrow the span), then the stripe's others
                    seq = [card] if card else []
                    nxt = rr[k:k + 1]
                    seq += nxt + [x for x in rest if x not in taken] + [x for x in rr if x not in nxt] + \
                        [x for x in rest if x in taken]
                    if card is None and self._local_first(local, need, seq[0] if seq else None):
                        # weighted global placement (local_weight >= 0): this machine's arena has the most weighted
                        # free grains for this task
                        got_local = self._alloc([(a, w) for a, w in local if w > 0], s.n, self.fa_grains)
                        if got_local is not None:
                            place(s, got_local[0], got_local[1], first)
                            first = False
                            continue
                    got = self._on_card(peer, s, need, seq, state)
                    while got is None and evictions < self.global_tries and self._evict_one(None):
                        evictions += 1  # the oldest unit of the pool makes room, then the cards again
                        got = self._on_card(peer, s, need, seq, state)
                    if got is None and overflow(s, need):
                        first = True
                        continue
                    while got is None and not made and state.get("full") and \
                            self._void_for_room(rid, sorted(state["full"], key=lambda a: a.key)):
                        got = self._on_card(peer, s, need, seq, state)  # the deadlock's last resort: no grains
                    if got is None:
                        stop = True
                        break
                    a, c, runs = got
                    if not mine(s):  # given up meanwhile
                        a.release(runs)
                        continue
                    place(s, a, runs, first or (card is not None and (a, c) != card))
                    card = card or (a, c)
                    if (a, c) not in taken:
                        taken.append((a, c))
                    first = False
                if stop:
                    break
                k = (k + 1) % len(rr) if rr else 0
        else:
            # the older rule (stripe off, for its ablation): one task fills one arena first
            for s in segs:
                if not mine(s):
                    continue
                need = s.n * self.fa_grains
                opts = []
                for a in remote:
                    ok = {c for c in set(a.cards) if self._room(peer, (a.machine, c), need * GRAIN_BYTES)}
                    if ok:
                        opts.append((a, 1.0, a.segs_of(ok)))
                    elif a.free >= need:
                        state["capped"] = True
                cur = state["cur"]
                sticky = next((o for o in opts if cur is not None and o[0] is cur.arena), None)
                if sticky is not None and cur.count + s.n <= self.task_pages and sticky[0].free_in(sticky[2]) >= need:
                    place(s, sticky[0], sticky[0].alloc(s.n, self.fa_grains, sticky[2]), False)
                    continue
                got = self._alloc(opts + [(a, w) for a, w in local if w > 0], s.n, self.fa_grains,
                                  valve=None if made else rid, global_ok=bool(opts)) if opts else None
                if got is not None and mine(s):
                    place(s, got[0], got[1], False)
                elif got is not None:
                    got[0].release(got[1])
                elif not overflow(s, need):
                    break
        capped = state["capped"]
        # A task of this plan whose parts were given up while it was made (the room valve can give up this request's
        # own unit) is unplanned before it is sent: its grains are free at once, its segments planned again later.
        sent: List[_Task] = []
        for t in made:
            if not t.dropped and all(self.segs.get(o.key) is o and o.owner == GEN and o.task is t for o, _ in t.parts):
                sent.append(t)
                continue
            self._uncharge(t.tid)
            for o, h in t.parts:
                if o.task is t:
                    o.task = None
            for h in [h for _, h in t.parts] + t.dropped:
                h.inflight = 0
                self._free(h)
            self.tasks.pop(t.tid, None)
            req.tasks.pop(t.tid, None)
            self._count("plan_unsent")
        made = sent
        left = sum(s.n for s in todo if mine(s))
        tasks = [[t.tid, t.stamp, t.first, t.count, t.arena.machine, t.arena.numa,
                  [r for _, h in t.parts for r in h.wire()]] for t in made]
        status = OK if (made or not todo) else WAIT
        if status == WAIT:
            quota_bytes = epoch = 0
            if capped:
                self._count("precopy_capped_wait")
        self._count("planned_pages", sum(t.count for t in made))
        self._reply(msg, status, rid=rid, tasks=tasks, left=left, quota_bps=self.precopy_gibps * (1 << 30),
                    quota_bytes=quota_bytes, quota_epoch=epoch, due_s=round(due, 3), wait_s=self.plan_wait_s)

    def _on_copied(self, msg: dict, payload: bytes) -> None:
        peer = msg.get("peer")
        for tid in msg.get("drained") or ():
            t = self.tasks.get(int(tid)) or self.retired.get(int(tid))
            if t is not None:
                self._unquarantine(peer, [h for _, h in t.parts] + t.dropped)
            self._uncharge(int(tid))  # nothing of it is written any more: off the forwarding cards
        for tid in msg.get("failed") or ():
            t = self.tasks.get(int(tid))
            if t is not None and t.state == "planned":
                self._fail(t, "copy_failed", peer)
        tids = list(msg.get("tasks") or ())
        if msg.get("task") is not None:
            tids.append(msg["task"])
        for tid in tids:
            t = self.tasks.get(int(tid))
            if t is None:
                rt = self.retired.get(int(tid))
                if rt is not None:  # the late end of a timed-out copy: nothing more of it can land
                    self._count("stale_copied")
                    self._unquarantine(rt.writer, [h for _, h in rt.parts] + rt.dropped)
                self._uncharge(int(tid))
                continue
            if t.state != "planned":
                continue
            t.state = "copied"
            self._uncharge(t.tid, landed=True)
            if "I2" in self.ablate:
                for o, _ in t.parts:
                    self._note(t.rid, t.tid, o.start, o.n, True, False)  # released before the check
            self._check(t)

    def _on_landed(self, msg: dict, payload: bytes) -> None:
        tid = int(msg.get("task", 0) or 0)
        t = self.tasks.get(tid)
        if t is None:
            rt = self.retired.get(tid)
            self._count("stale_landed")
            if rt is not None:
                if "I1" in self.ablate and self._verdict(msg, self.fa_group) == "accept" and rt.parts:
                    self._apply(rt)
                    return
                self._unquarantine(rt.checker, [h for _, h in rt.parts] + rt.dropped)
            return
        if t.state != "checking":
            self._count("landed_unexpected")
            return
        verdict = self._verdict(msg, int(msg.get("group", self.fa_group)))
        if verdict == "accept":
            self._apply(t)
        elif verdict == "resign":
            self._apply(t, resign=payload if len(payload) == sum(h.pages for _, h in t.parts) * SIG_BYTES else
                        b"".join(o.sigs for o, _ in t.parts))
        else:
            self._refuse(t, "mismatch" if int(msg.get("mismatch_pages") or 0) else "check")

    def _on_gen_end(self, msg: dict, payload: bytes) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, hold=[])
            return
        req = self.reqs.get(rid)
        if req is None:
            self._reply(msg, GONE, rid=rid, hold=[])
            return
        now = self.clock()
        req.gen_peer = peer
        req.ended = True
        if not req.handed:
            hold = [[0, req.n]]  # the hand-off is on its way: hold everything until it is registered
        else:
            hold = [[s.start, s.n] for s in self._gen_owned(req)]
            for s, k in self._walk(req.chain, req.n):
                u = self.by_end.get(s.hashes[-HB:])
                if k == s.n and u is not None and u.live and u.end == s.start + s.n:
                    self._touch(u, now)
        if "I4" in self.ablate:
            hold = []
        self._reply(msg, OK, rid=rid, hold=hold)
        self._maybe_done(req)

    def _on_lost(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._count("lost_after_tomb")
            return
        req = self.reqs.get(rid)
        if req is None:
            self._tombstone(rid, str(msg.get("why", "lost")))
            return
        self._kill(req, str(msg.get("why", "lost")), bool(msg.get("drained")), msg.get("peer"))

    # ---- time ----

    def tick(self, now: Optional[float] = None) -> List[Tuple[str, dict, bytes]]:
        """Timeouts: copies and checks that did not report, signatures that did not come, requests that never
        handed off, old tombstones and retired tasks."""
        now = self.clock() if now is None else now
        t0 = time.perf_counter()
        for t in [t for t in self.tasks.values() if t.deadline <= now]:
            if t.tid not in self.tasks:
                continue
            if t.state == "planned":
                self._fail(t, "copy_timeout" if t.kind != "win" else "win_timeout", t.writer)
            elif t.state == "sigwait":
                self._refuse(t, "sig_timeout", give_up=True)
            elif t.state == "checking":
                self._fail(t, "check_timeout", t.checker)
        stale = [r for r in self.reqs.values() if not r.handed and now - r.at > self.lookup_ttl_s]
        for r in stale:
            self._kill(r, "expired", True, r.peer)
        while self._tomb_q and now - self._tomb_q[0][0] > self.tomb_ttl_s:
            _, rid = self._tomb_q.popleft()
            t = self.tombs.get(rid)
            if t is not None and now - t[0] > self.tomb_ttl_s:
                del self.tombs[rid]
        while self._retired_q and now - self._retired_q[0][0] > self.retired_ttl_s:
            self.retired.pop(self._retired_q.popleft()[1], None)
        self._flush_notes()
        if self.debug:
            self.check_invariants()
        c = self.cpu.setdefault("tick", [0, 0.0])
        c[0] += 1
        c[1] += time.perf_counter() - t0
        out, self._out = self._out, []
        return out

    def peer_gone(self, peer: str) -> List[Tuple[str, dict, bytes]]:
        """A connection closed: its quarantined grains are free (nothing of it can still land); a rank's requests are
        lost; a mover's checks are planned again."""
        info = self.peers.pop(peer, None)
        self._unquarantine(peer)
        for tid in [tid for tid, ch in self._charges.items() if ch[0] == peer]:
            self._uncharge(tid)  # nothing of a closed connection writes any more
        if info is not None:
            role = info["role"]
            if role == "mover" and self.movers.get(info["machine"]) == peer:
                del self.movers[info["machine"]]
                for t in [t for t in self.tasks.values() if t.checker == peer]:
                    self._fail(t, "mover_gone", "")
                    self._unquarantine("")
            for g in [g for g in self.grants.values() if g.peer == peer]:
                g.loaded = True
                for h in g.reads:
                    self._unread(h)
                g.reads = []
                g.dead = True
                self._unpin(g)
            for r in list(self.reqs.values()):
                if (role == "ctx" and r.peer == peer and not r.handed) or (role == "gen" and r.gen_peer == peer):
                    self._kill(r, "peer_gone", True, peer)
            if role == "gen":
                self.gen_peers = {k: v for k, v in self.gen_peers.items() if v != peer}
        self._flush_notes()
        out, self._out = self._out, []
        return out

    # ---- reports ----

    def stats(self) -> dict:
        free = sum(a.free for a in self.arenas.values())
        total = sum(a.total for a in self.arenas.values())
        per_msg = {op: round(c[1] / c[0] * 1e6, 1) for op, c in self.cpu.items() if c[0]}
        return {"segments": len(self.segs), "units": len(self.units), "requests": len(self.reqs),
                "grants": len(self.grants), "tasks": len(self.tasks), "tombstones": len(self.tombs),
                "quarantined": sum(len(v) for v in self.quarantine.values()), "grains_free": free,
                "grains_total": total, "host_used": round(1 - free / total, 4) if total else 0.0,
                "version": self._v, "precopy": self.planned_per_step(), "us_per_msg": per_msg,
                "counts": dict(sorted(self.counts.items()))}

    def stats_line(self) -> str:
        return "[kv-pool directory] " + json.dumps(self.stats(), separators=(",", ":"), default=str)

    def check_invariants(self) -> None:
        """Debug mode: the tables agree with each other (structure only; policies are what the tests check)."""
        codes = {key: np.zeros(a.total, np.uint8) for key, a in self.arenas.items()}
        for key, a in self.arenas.items():
            codes[key][a.state == RESERVED] = RESERVED
        seen: Dict[int, object] = {}

        def mark(h: _Host, what: str) -> None:
            assert h.state != G_FREE, f"{what}: its host copy is free"
            c = codes[h.arena.key]
            for seg, off, n in h.runs:
                a0 = seg * h.arena.gps + off
                assert not c[a0:a0 + n].any(), f"{what}: grains [{a0}, {a0 + n}) of {h.arena.key} held twice"
                c[a0:a0 + n] = CODE[G_READ] if (h.state == G_OWNED and h.readers) else CODE[h.state]
            assert sum(n for _, _, n in h.runs) == h.pages * h.gpp, f"{what}: runs do not cover its pages"
            seen[id(h)] = h

        for key, s in self.segs.items():
            assert s.key == key and len(s.hashes) == s.n * HB and len(s.sigs) == s.n * SIG_BYTES, "segment row"
            assert s.state in (LANDING, OWNED), f"segment {key.hex()} state {s.state}"
            if s.owner == HOST:
                assert s.state == OWNED and s.host is not None and s.host.obj is s, f"host segment {key.hex()}"
                mark(s.host, f"segment {key.hex()}")
            else:
                assert s.state == LANDING and s.host is None, f"{s.owner} segment {key.hex()}"
            for uid in s.units:
                assert uid in self.units, f"segment {key.hex()} names a gone unit"
        for uid, u in self.units.items():
            assert u.live and self.by_end.get(u.key) is u, f"unit {uid}"
            if "I7" not in self.ablate and "I13" not in self.ablate:
                assert sum(s.n for s in u.path) == u.end, f"unit {uid}: path of {sum(s.n for s in u.path)} blocks"
                for s in u.path:
                    assert self.segs.get(s.key) is s and uid in s.units, f"unit {uid}: a path segment is gone"
                want = sum(1 for s in u.path if s.state != OWNED) + (0 if u.win.state == OWNED else 1)
                assert u.pending == want, f"unit {uid}: pending {u.pending}, counted {want}"
            w = u.win
            assert w.state in (LANDING, OWNED), f"unit {uid}: window {w.state}"
            if w.host is not None:
                mark(w.host, f"window of unit {uid}")
            for kid in u.kids:
                assert kid in self.units and self.units[kid].parent is u, f"unit {uid}: child {kid}"
        for req in self.reqs.values():
            if req.win is not None and req.win.unit is None and req.win.host is not None:
                mark(req.win.host, f"window write of {req.rid}")
        for t in self.tasks.values():
            for o, h in t.parts:
                if id(h) not in seen and h.state != G_FREE and not (isinstance(o, _Win) and o.unit is None and
                                                                   self.reqs.get(o.rid) is not None):
                    mark(h, f"task {t.tid}")
            for h in t.dropped:
                if id(h) not in seen and h.state != G_FREE:
                    mark(h, f"task {t.tid} (dropped part)")
        for g in self.grants.values():
            for h in g.reads + [h for _, h in g.moves]:
                if id(h) not in seen and h.state not in (G_FREE, ) and "I3" not in self.ablate:
                    assert h.state in (G_RELEASED, G_OWNED, G_QUARANTINED), f"grant {g.gid}: host {h.state}"
                    if h.state == G_RELEASED:
                        mark(h, f"grant {g.gid} (released, read)")
        for t in self.retired.values():
            for h in [h for _, h in t.parts] + t.dropped:
                if id(h) not in seen and h.state == G_RELEASED:
                    mark(h, f"retired task {t.tid}")
        for to, hosts in self.quarantine.items():
            for h in hosts:
                if id(h) not in seen:
                    assert h.state == G_QUARANTINED, f"quarantine of {to}: host {h.state}"
                    mark(h, f"quarantine of {to}")
        if "I3" in self.ablate or "I1" in self.ablate:
            return
        for key, a in self.arenas.items():
            assert np.array_equal(a.state, codes[key]), f"{key}: grain states differ from the rows " \
                f"({int((a.state != codes[key]).sum())} grains)"
            free = sum(n for _, n in a.extents())
            assert free == a.free == int((a.state == 0).sum()), f"{key}: free list {free} / {a.free}"


# ---------------------------------------------------------------------------------------------------------------
# the server


class _Conn:
    __slots__ = ("sock", "peer", "inbuf", "out", "closed")

    def __init__(self, sock: socket.socket, peer: str):
        self.sock, self.peer, self.inbuf, self.out, self.closed = sock, peer, bytearray(), deque(), False


class DirectoryServer:
    """`directory` behind one TCP port: one selector loop on one thread, every connection TCP_NODELAY, frames
    `protocol.FRAME`. The address ("host:port") goes to `address_file` atomically (written, then renamed)."""

    def __init__(self, directory: Directory, host: str = "0.0.0.0", port: int = 0, address_file: str = "",
                 tick_s: float = 0.1, stats_s: Optional[float] = None, log: Callable[[str], None] = None):
        self.directory = directory
        self.tick_s = float(tick_s)
        self.stats_s = float(directory.stats_every_s if stats_s is None else stats_s)
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self._sock.listen(1024)
        self._sock.setblocking(False)
        self.port = self._sock.getsockname()[1]
        name = socket.gethostname() if host in ("0.0.0.0", "") else host
        self.address = f"{name}:{self.port}"
        self._sel = selectors.DefaultSelector()
        self._sel.register(self._sock, selectors.EVENT_READ, None)
        self._conns: Dict[str, _Conn] = {}
        self._ids = itertools.count(1)
        self._stop = False
        self.counts = {"accepted": 0, "closed": 0, "frames_in": 0, "frames_out": 0, "undeliverable": 0}
        if address_file:
            tmp = f"{address_file}.tmp.{os.getpid()}"
            with open(tmp, "w") as f:
                f.write(self.address + "\n")
            os.replace(tmp, address_file)

    def stop(self) -> None:
        self._stop = True

    def serve_forever(self) -> None:
        next_tick = time.monotonic() + self.tick_s
        next_stats = time.monotonic() + self.stats_s
        while not self._stop:
            for key, mask in self._sel.select(timeout=max(0.0, min(next_tick - time.monotonic(), self.tick_s))):
                if key.data is None:
                    self._accept()
                    continue
                c = key.data
                if mask & selectors.EVENT_READ:
                    self._read(c)
                if mask & selectors.EVENT_WRITE and not c.closed:
                    self._write(c)
            now = time.monotonic()
            if now >= next_tick:
                next_tick = now + self.tick_s
                self._route(self.directory.tick())
            if now >= next_stats:
                next_stats = now + self.stats_s
                self.log(self.directory.stats_line())
        self.close()

    def _accept(self) -> None:
        try:
            sock, _ = self._sock.accept()
        except (BlockingIOError, InterruptedError):
            return
        sock.setblocking(False)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c = _Conn(sock, f"c{next(self._ids)}")
        self._conns[c.peer] = c
        self._sel.register(sock, selectors.EVENT_READ, c)
        self.counts["accepted"] += 1

    def _read(self, c: _Conn) -> None:
        try:
            data = c.sock.recv(1 << 20)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            data = b""
        if not data:
            self._close(c)
            return
        c.inbuf += data
        while len(c.inbuf) >= FRAME.size:
            hlen, plen = FRAME.unpack_from(c.inbuf)
            if hlen > MAX_HEADER or plen > MAX_PAYLOAD:
                self.log(f"[kv-pool directory] {c.peer}: a frame of {hlen} + {plen} B: closed")
                self._close(c)
                return
            end = FRAME.size + hlen + plen
            if len(c.inbuf) < end:
                break
            try:
                msg = json.loads(bytes(c.inbuf[FRAME.size:FRAME.size + hlen]))
            except ValueError:
                self._close(c)
                return
            payload = bytes(c.inbuf[FRAME.size + hlen:end])
            del c.inbuf[:end]
            self.counts["frames_in"] += 1
            msg["peer"] = c.peer
            try:
                out = self.directory.handle(msg, payload)
            except Exception as exc:  # a bug of the directory: stop loudly (spec 2.3: its death voids the run)
                self.log(f"[kv-pool directory] {c.peer} {msg.get('op')}: {type(exc).__name__}: {exc}")
                raise
            self._route(out)

    def _route(self, out: Iterable[Tuple[str, dict, bytes]]) -> None:
        for dest, msg, payload in out:
            c = self._conns.get(dest)
            if c is None or c.closed:
                self.counts["undeliverable"] += 1
                continue
            c.out.append(pack_frame(msg, payload))
            self.counts["frames_out"] += 1
            self._write(c)

    def _write(self, c: _Conn) -> None:
        while c.out:
            buf = c.out[0]
            try:
                n = c.sock.send(buf)
            except (BlockingIOError, InterruptedError):
                n = 0
            except OSError:
                self._close(c)
                return
            if n < len(buf):
                c.out[0] = buf[n:]
                break
            c.out.popleft()
        try:
            self._sel.modify(c.sock, selectors.EVENT_READ | (selectors.EVENT_WRITE if c.out else 0), c)
        except (KeyError, ValueError, OSError):
            pass

    def _close(self, c: _Conn) -> None:
        if c.closed:
            return
        c.closed = True
        self._conns.pop(c.peer, None)
        try:
            self._sel.unregister(c.sock)
        except (KeyError, ValueError):
            pass
        c.sock.close()
        self.counts["closed"] += 1
        self._route(self.directory.peer_gone(c.peer))

    def close(self) -> None:
        for c in list(self._conns.values()):
            self._close(c)
        try:
            self._sel.unregister(self._sock)
        except (KeyError, ValueError):
            pass
        self._sock.close()
        self._sel.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="kv-pool directory: owners, read counts, versions, ages")
    parser.add_argument("--address-file", required=True, help="where the directory's host:port is written")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--fingerprint", default=None, help="the pool's layout fingerprint (default: the first)")
    parser.add_argument("--arenas", default=None, help="JSON {machine: export} known before their movers start")
    parser.add_argument("--options", default=None, help="JSON of directory options (DEFAULTS)")
    parser.add_argument("--debug", action="store_true", help="check the tables after every message")
    args = parser.parse_args(argv)
    # Host copies and their objects reference each other: the cyclic collector's full passes over the tables cost
    # 4-6 ms per pass at a 130-segment request load (one message in ten); rarer young passes keep a message < 0.5 ms.
    gc.set_threshold(50_000, 50, 100)
    options = json.loads(args.options) if args.options else {}
    if args.debug:
        options["debug"] = True
    arenas = None
    if args.arenas:
        with open(args.arenas) as f:
            arenas = json.load(f)
    directory = Directory(args.fingerprint, arenas=arenas, **options)
    server = DirectoryServer(directory, args.host, args.port, args.address_file)
    server.log(f"[kv-pool directory] serving at {server.address} (address file {args.address_file})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.log(directory.stats_line())
    return 0


if __name__ == "__main__":
    sys.exit(main())
