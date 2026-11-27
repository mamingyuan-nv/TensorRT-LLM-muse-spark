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
"""The atrium directory service: one process per deployment wrapping the engine-agnostic atrium core.

What it adds to the core (``atrium.core.directory.Directory``):

- **Participants and locations.** Every GPU worker process says hello with its layout, KV pool capacity, the FABRIC
  export of its GPU pools and its host arena. A GPU is one core location; the arenas of a node together are the node's
  host location. The directory is built once ``--expect`` workers said hello.
- **Host slots.** Host arenas are passive memory: this service hands out their slots (one allocator per arena and
  lifecycle) when it orders a move to a host and takes them back when the core drops a host copy. No engine round trip
  is needed to drop host data; leases keep the core from dropping what a reader reads.
- **Slots of every copy.** The engine's per-block slots go to the core with every call that makes a copy
  (``publish_*``, ``transfer_home``, ``complete``), so every Drop and Move the core emits names the engine pages.
- **Requests.** Keys arrive once (``admit``); later messages name the request id. Orders are routed to the process
  that owns the source (moves) or the location (drops).
- **Host-to-host moves.** A host that has to make room moves its lowest-value units to another node's host when that
  one has room (core demote target "host"), over the NIC: the process owning the destination arena reads them (or,
  towards a generation node, a context process owning the source arena writes them). No GPU is crossed. Only when
  every arena owner has a NIC agent; otherwise a full host drops.
- **Ordering.** A gen's claim that arrives before the ctx's prefill report is buffered; an admission whose load reads
  the destination of a move still in flight (a gen spilling to its host) is answered when that move completes.
- **Early lookups.** The ctx server's ingress (its rank 0, as a request arrives) names the rank the request is placed
  on and sends the tokens here; they are passed on to that rank, which admits the request at once (``prefetch``). If
  the request is placed elsewhere after all, the early one is kept under another core id (an orphan, found by
  (request, rank)) until its rank gives it up; the real one is admitted as usual.

Standalone: imports numpy, pyzmq, msgpack and the core, not ``tensorrt_llm``. Run as
``python3 -m tensorrt_llm._torch.pyexecutor.atrium.service`` or as a script.
"""

import argparse
import collections
import json
import os
import socket
import sys
import time
from typing import Dict, List, Optional

import numpy as np

if __package__:
    from . import protocol as P
else:  # run as a script
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import protocol as P  # type: ignore[no-redef]

__all__ = ["AtriumService", "ExtentAllocator", "main"]


def _core():
    from atrium.core import config as cc
    from atrium.core import directory as cd

    return cc, cd


# ----------------------------------------------------------------------------------------------- host slots
class ExtentAllocator:
    """Free slots of one arena's lifecycle space as sorted, disjoint [start, end) extents. Hands out slots in
    descending order inside each extent (KVCM v2 hands out GPU slots descending, so runs merge on both sides)."""

    def __init__(self, num_slots: int):
        self.num_slots = int(num_slots)
        self.starts: List[int] = [0] if num_slots else []
        self.ends: List[int] = [int(num_slots)] if num_slots else []
        self.free = int(num_slots)

    def alloc(self, n: int) -> Optional[np.ndarray]:
        n = int(n)
        if n <= 0:
            return np.empty(0, np.int64)
        if n > self.free:
            return None
        out = []
        # best fit first: the smallest extent that holds n, else take from the largest ones
        best = -1
        for i in range(len(self.starts)):
            size = self.ends[i] - self.starts[i]
            if size >= n and (best < 0 or size < self.ends[best] - self.starts[best]):
                best = i
        order = [best] if best >= 0 else sorted(range(len(self.starts)),
                                                 key=lambda i: self.ends[i] - self.starts[i], reverse=True)
        need = n
        taken = []
        for i in order:
            s, e = self.starts[i], self.ends[i]
            k = min(need, e - s)
            out.append(np.arange(e - 1, e - 1 - k, -1, dtype=np.int64))
            taken.append((i, k))
            need -= k
            if need == 0:
                break
        for i, k in sorted(taken, reverse=True):
            self.ends[i] -= k
            if self.ends[i] == self.starts[i]:
                del self.starts[i], self.ends[i]
        self.free -= n
        return np.concatenate(out)

    def release(self, slots) -> None:
        s = np.unique(np.asarray(slots, np.int64))
        if not s.size:
            return
        if s[0] < 0 or s[-1] >= self.num_slots:
            raise ValueError(f"slot out of range: {s[0]}..{s[-1]} of {self.num_slots}")
        # runs of consecutive slots
        brk = np.flatnonzero(np.diff(s) != 1) + 1
        for run in np.split(s, brk):
            self._insert(int(run[0]), int(run[-1]) + 1)
        self.free += int(s.size)

    def _insert(self, a: int, b: int) -> None:
        import bisect

        i = bisect.bisect_left(self.starts, a)
        if i > 0 and self.ends[i - 1] > a:
            raise ValueError(f"double free of slots [{a}, {b})")
        if i < len(self.starts) and self.starts[i] < b:
            raise ValueError(f"double free of slots [{a}, {b})")
        if i > 0 and self.ends[i - 1] == a:
            if i < len(self.starts) and self.starts[i] == b:
                self.ends[i - 1] = self.ends[i]
                del self.starts[i], self.ends[i]
            else:
                self.ends[i - 1] = b
        elif i < len(self.starts) and self.starts[i] == b:
            self.starts[i] = a
        else:
            self.starts.insert(i, a)
            self.ends.insert(i, b)


class Arena:
    __slots__ = ("idx", "owner", "node", "size", "blob", "num_slots", "alloc", "numa", "base")

    def __init__(self, idx, owner, node, size, blob, num_slots, numa, base=0):
        self.idx, self.owner, self.node, self.size, self.blob = idx, owner, node, int(size), blob
        self.base = int(base or 0)
        self.num_slots = {int(k): int(v) for k, v in num_slots.items()}
        self.alloc = {lg: ExtentAllocator(n) for lg, n in self.num_slots.items()}
        self.numa = numa


class Participant:
    __slots__ = ("name", "role", "host", "node", "device", "groups", "caps", "export", "arena", "loc", "loc_id",
                 "fingerprint", "rank", "nic")

    def __init__(self, msg: dict):
        self.name = msg["name"]
        self.role = msg["role"]
        self.host = msg["host"]
        self.device = int(msg["device"])
        self.rank = int(msg.get("rank", 0))
        self.groups = msg["groups"]  # [{lg, window, page_bytes, num_slots, pools: [slot_bytes]}]
        self.caps = {int(k): int(v) for k, v in msg["caps"].items()}  # lg -> bytes of the GPU pool
        self.export = msg.get("export")
        self.arena = msg.get("arena")
        self.nic = msg.get("nic")  # {"meta": NIXL metadata, ...} or None
        self.fingerprint = msg["fingerprint"]
        self.node = -1
        self.loc = None
        self.loc_id = -1


class SReq:
    """A request as the service tracks it."""

    __slots__ = ("ref", "keys", "ctx", "lease", "prefilled", "k", "claimed", "pending_claim", "ctx_freed",
                 "expect_gen", "finished", "claim_deadline", "t_admit", "deferred", "core_ref", "prefetch")

    def __init__(self, ref, keys, ctx, now, prefetch=False):
        self.ref, self.keys, self.ctx = ref, keys, ctx
        self.core_ref = ref  # the request's id in the core (an orphaned early lookup's differs)
        self.prefetch = bool(prefetch)
        self.lease = None
        self.prefilled = False
        self.k = 0
        self.claimed = None
        self.pending_claim = None
        self.ctx_freed = False
        self.expect_gen = False
        self.finished = False
        self.claim_deadline = None
        self.t_admit = now
        self.deferred = None


class AtriumService:
    """The service's state machine. ``handle(name, msg, now)`` returns ``[(participant name, message)]`` to send;
    ``tick(now)`` likewise. Transport-free, so tests drive it directly."""

    def __init__(self, expect: int, policy: str = "value", claim_timeout_s: float = 60.0,
                 lease_timeout_s: Optional[float] = 300.0, rewind_tokens: int = 1024,
                 watermarks: Optional[dict] = None, host_moves: bool = True):
        self.expect = int(expect)
        self.host_moves = bool(host_moves)
        self.host_moves_on = False
        self.gen_nodes: set = set()
        self.policy = policy
        self.claim_timeout_s = float(claim_timeout_s)
        self.lease_timeout_s = lease_timeout_s
        self.rewind_tokens = int(rewind_tokens)
        self.watermarks = watermarks
        self.parts: Dict[str, Participant] = {}
        self.by_loc: Dict[int, Participant] = {}
        self.host_locs: Dict[int, object] = {}  # node -> host Location
        self.arenas: List[Arena] = []
        self.arenas_of_node: Dict[int, List[Arena]] = {}
        self.core = None
        self.cfg = None
        self.fa_lg = self.win_lg = None
        self.lc_of_lg: Dict[int, str] = {}
        self.reqs: Dict[str, SReq] = {}
        self.orphans: Dict[tuple, SReq] = {}  # (request, ctx rank name) -> early lookup placed elsewhere
        self.moves: Dict[int, tuple] = {}  # move id -> (Move, dst global slots, src participant)
        self.waiting_on_move: Dict[int, List[SReq]] = collections.defaultdict(list)
        self.digests: Dict[bytes, int] = {}
        self.snap_digests: Dict[tuple, int] = {}
        #: moves to a host whose slots are still held by moves out of it (the core counts the room as soon as it
        #: orders those): (Move, first try), retried when a move ends and on ticks, aborted after slot_wait_s
        self.slot_waits: List[tuple] = []
        self.slot_wait_s = 30.0
        self._now = 0.0
        self._aborted: List[int] = []  # moves given up while routing: admissions waiting on them are answered
        self.counters = collections.Counter()
        self.cpu = collections.Counter()  # message type -> CPU seconds
        self.wall = collections.Counter()
        self.nmsg = collections.Counter()

    # ------------------------------------------------------------------------------------------ entry points
    def handle(self, name: str, msg: dict, now: float) -> List[tuple]:
        t = msg.get("t")
        c0, w0 = time.process_time(), time.perf_counter()
        self._now = now
        out: List[tuple] = []
        try:
            fn = getattr(self, f"_on_{t}", None)
            if fn is None:
                self.counters[f"unknown_msg_{t}"] += 1
            else:
                fn(name, msg, now, out)
                if self._aborted:
                    self._resolve_aborted(out)
        finally:
            self.cpu[t] += time.process_time() - c0
            self.wall[t] += time.perf_counter() - w0
            self.nmsg[t] += 1
        return out

    def tick(self, now: float) -> List[tuple]:
        out: List[tuple] = []
        if self.core is None:
            return out
        c0 = time.process_time()
        self._now = now
        self._retry_slot_waits(out)
        for r in list(self.reqs.values()):
            if r.claim_deadline is not None and now >= r.claim_deadline and not r.finished:
                self.counters["claim_timeout"] += 1
                r.claim_deadline = None
                self._finish(r, now, out)
        self._route(self.core.tick(now), out)
        self._resolve_aborted(out)
        self.cpu["tick"] += time.process_time() - c0
        self.nmsg["tick"] += 1
        return out

    @property
    def ready(self) -> bool:
        return self.core is not None

    # ------------------------------------------------------------------------------------------ hello / build
    def _on_hello(self, name, msg, now, out):
        p = Participant(msg)
        if self.parts:
            fp = next(iter(self.parts.values())).fingerprint
            if p.fingerprint != fp:
                raise ValueError(f"{name}: KV layout {p.fingerprint} differs from {fp}")
        if self.core is not None:
            old = self.parts.get(name)
            if old is None:
                self.counters["late_hello"] += 1
                out.append((name, {"t": P.WELCOME, "name": name, "late": True}))
                return
            # a restarted worker of a known name: give it its old location back, and its arena slot (whatever the
            # directory had in its old arena is gone with the old process)
            p.node, p.loc, p.loc_id = old.node, old.loc, old.loc_id
            self.parts[name] = p
            self.by_loc[p.loc_id] = p
            for ar in self.arenas:
                if ar.owner is old:
                    ar.owner = p
                    if p.arena:
                        ar.blob, ar.size = p.arena["blob"], int(p.arena["size"])
                        ar.base = int(p.arena.get("base", 0) or 0)
                    self.counters["arena_replaced"] += 1
            self.counters["rehello"] += 1
            out.append((name, {"t": P.WELCOME, "name": name}))
            # everyone learns the new arena / NIC registration (a stale mapping or connection is dropped there)
            for q in self.parts.values():
                out.append((q.name, self._ready_msg(q)))
            return
        self.parts[name] = p
        out.append((name, {"t": P.WELCOME, "name": name}))
        if len(self.parts) >= self.expect:
            self._build()
            for q in self.parts.values():
                out.append((q.name, self._ready_msg(q)))

    def _build(self):
        cc, cd = _core()
        parts = sorted(self.parts.values(), key=lambda p: (p.host, p.device, p.name))
        hosts = sorted({p.host for p in parts})
        node_of = {h: i for i, h in enumerate(hosts)}
        groups = parts[0].groups
        fa = [g for g in groups if g["window"] is None]
        win = [g for g in groups if g["window"] is not None]
        if len(fa) != 1 or len(win) > 1:
            raise ValueError(f"v1 supports one full-attention and at most one window layer group: {groups}")
        self.fa_lg = int(fa[0]["lg"])
        self.win_lg = int(win[0]["lg"]) if win else None
        lcs = []
        for g in groups:
            lc = f"lg{int(g['lg'])}"
            self.lc_of_lg[int(g["lg"])] = lc
            lcs.append(cc.LifeCycle(lc, None if g["window"] is None else int(g["window"]), int(g["page_bytes"])))
        tpb = int(parts[0].groups[0].get("tpb", 0)) or int(self._tpb_from(parts[0]))
        self.gen_nodes = {node_of[p.host] for p in parts if p.role == "gen"}
        # host -> host moves run over the NICs: only when every arena's owner has a NIC agent
        self.host_moves_on = self.host_moves and all(p.nic for p in parts if p.arena)
        pol = cc.PolicyConfig(kind=self.policy, lease_timeout_s=self.lease_timeout_s,
                              demote_targets={cc.CTX: ("host",), cc.GEN: ("host_same_node",),
                                              cc.NONE: ("host",) if self.host_moves_on else ()})
        if self.watermarks:
            pol.watermarks = dict(pol.watermarks, **self.watermarks)
        self.cfg = cc.CoreConfig(tokens_per_block=tpb, lifecycles=tuple(lcs), rewind_tokens=self.rewind_tokens,
                                 policy=pol)
        locs = []
        for p in parts:
            p.node = node_of[p.host]
            cap = {self.lc_of_lg[lg]: b for lg, b in p.caps.items()}
            p.loc = cc.Location(cc.GPU, p.node, p.device, cc.CTX if p.role == "ctx" else cc.GEN, cap, name=p.name)
            locs.append(p.loc)
        for p in parts:
            a = p.arena
            if not a:
                continue
            ar = Arena(len(self.arenas), p, p.node, a["size"], a["blob"], a["num_slots"], a.get("numa"), a.get("base"))
            self.arenas.append(ar)
            self.arenas_of_node.setdefault(p.node, []).append(ar)
        for node, ars in sorted(self.arenas_of_node.items()):
            cap = {}
            for g in groups:
                lg = int(g["lg"])
                cap[self.lc_of_lg[lg]] = sum(ar.num_slots.get(lg, 0) for ar in ars) * int(g["page_bytes"])
            loc = cc.Location(cc.HOST, node, None, cc.NONE, cap, name=f"host{node}")
            self.host_locs[node] = loc
            locs.append(loc)
        self.core = cd.Directory(self.cfg, locs)
        for p in parts:
            p.loc_id = p.loc.id
            self.by_loc[p.loc_id] = p
        self.host_loc_ids = {loc.id: node for node, loc in self.host_locs.items()}
        self.counters["built"] += 1

    @staticmethod
    def _tpb_from(p):
        raise ValueError(f"{p.name}: hello without tokens per block")

    def _ready_msg(self, p) -> dict:
        locs = [{"id": q.loc_id, "name": q.name, "role": q.role, "node": q.node, "device": q.device}
                for q in self.by_loc.values()]
        hosts = [{"id": loc.id, "node": node} for node, loc in self.host_locs.items()]
        arenas = [{"idx": a.idx, "owner": a.owner.name, "owner_loc": a.owner.loc_id, "node": a.node, "size": a.size,
                   "blob": a.blob, "num_slots": a.num_slots, "base": a.base,
                   "nic": (a.owner.nic or {}).get("meta")} for a in self.arenas]
        own = [a.idx for a in self.arenas if a.owner is p]
        return {"t": P.READY, "loc": p.loc_id, "node": p.node, "locs": locs, "hosts": hosts, "arenas": arenas,
                "own_arena": own[0] if own else None, "tpb": self.cfg.tokens_per_block,
                "fa_lg": self.fa_lg, "win_lg": self.win_lg,
                "win_blocks": int(self.cfg.win_blocks[0]) if self.cfg.win_blocks else 0}

    def _on_peer(self, name, msg, now, out):
        q = self.by_loc.get(int(msg["loc"]))
        out.append((name, {"t": P.PEER_EXPORT, "loc": int(msg["loc"]), "export": q.export if q else None}))

    def _on_bye(self, name, msg, now, out):
        self.counters["bye"] += 1

    # ------------------------------------------------------------------------------------------ slots helpers
    def _part_of(self, loc_state):
        return self.by_loc.get(loc_state.loc.id)

    def _copy_slots(self, run, a, b, st) -> Optional[np.ndarray]:
        """Slots of blocks [a, b) of `run` at location state `st` (home or not), from the copies there."""
        out = np.full(b - a, -1, np.int64)
        for c in run.ext:
            if c.loc is not st or c.b <= a or c.a >= b or c.slots is None:
                continue
            x, y = max(a, c.a), min(b, c.b)
            out[x - a:y - a] = np.asarray(c.slots)[x - c.a:y - c.a]
        return None if (out < 0).any() else out

    def _path_runs(self, keys, n=None) -> list:
        core = self.core
        n = len(keys) if n is None else min(n, len(keys))
        m = core._match(keys, n) if n else 0
        return [r for r, _, _ in core._path(core.index[keys[m - 1]], m)] if m else []

    def _tracked(self, keys, k, st, reported) -> np.ndarray:
        """Positions [0, k) whose directory copy at `st` has exactly the reported page: the engine keeps those and
        lets the others go (they duplicate a copy the directory already has there, or were not recorded)."""
        ok = np.zeros(k, bool)
        for run in self._path_runs(keys, k):
            for c in run.ext:
                if c.loc is not st or c.slots is None:
                    continue
                x, y = max(c.a, 0), min(c.b, k)
                if x < y:
                    ok[x:y] = np.asarray(c.slots, np.int64)[x - c.a:y - c.a] == reported[x:y]
        return ok

    @staticmethod
    def _ranges(mask: np.ndarray) -> bytes:
        """[a0, b0, a1, b1, ...] of the True runs of a mask, packed."""
        m = np.concatenate(([False], mask, [False]))
        d = np.flatnonzero(np.diff(m.astype(np.int8)))
        return P.pack(d)

    # ------------------------------------------------------------------------------------------ ctx admission
    def _on_admit(self, name, msg, now, out):
        req = msg["req"]
        p = self.parts[name]
        if self.core is None:
            self.counters["admit_not_ready"] += 1
            out.append((name, {"t": P.PLAN, "req": req, "q": 0, "loads": [], "tracked": False}))
            return
        prefetch = bool(msg.get("prefetch"))
        old = self.reqs.get(req)
        if old is not None:
            if prefetch:
                # the request reached a rank first (its own admission is under way): no early lookup
                self.counters["prefetch_refused"] += 1
                out.append((name, {"t": P.PLAN, "req": req, "q": 0, "loads": [], "tracked": False, "cancel": True}))
                return
            if old.ctx is not p:
                # an early lookup on another rank (or an earlier run of this request there): kept until given up
                self._orphan(old)
            else:
                del self.reqs[req]
                if not old.finished:
                    self.counters["admit_replaced"] += 1
                    self._finish_core(old.core_ref, now, out)
        keys = P.key_list(msg["keys"])
        r = SReq(req, keys, p, now, prefetch=prefetch)
        self.reqs[req] = r
        if prefetch:
            self.counters["prefetch_admits"] += 1
        self.counters["admits"] += 1
        self.counters["admit_blocks"] += len(keys)
        core = self.core
        dst = p.loc
        dst_st = core.ls[dst]
        # gen HBM is not read: the plan resumes before blocks homed on a gen GPU (unless their spill is in flight;
        # the load then reads the spill's destination once it lands)
        plan = core.lookup(keys, now, exclude_roles=("gen",))
        lease = core.acquire(plan, dst, r.core_ref, now, keys=keys)
        r.lease = lease
        r.deferred = (plan, lease, dst_st)
        if any(mv.after is not None and not mv.after.done for mv in lease.loads):
            for mv in lease.loads:
                if mv.after is not None and not mv.after.done:
                    self.waiting_on_move[mv.after.id].append(r)
            self.counters["admit_deferred"] += 1
            return
        self._answer_admit(r, out)

    def _orphan(self, r: SReq) -> None:
        key = (r.ref, r.ctx.name)
        prev = self.orphans.pop(key, None)
        if prev is not None and self.core is not None and prev.core_ref in self.core.reqs:
            self.counters["orphan_replaced"] += 1
            self._route(self.core.finish(prev.core_ref, self._now), [])
        del self.reqs[r.ref]
        if self.core is not None and r.core_ref in self.core.reqs:
            new = f"{r.ref}@{r.ctx.name}"
            self.core.rename_request(r.core_ref, new)
            r.core_ref = new
        else:
            r.core_ref = f"{r.ref}@{r.ctx.name}"
        self.orphans[key] = r
        self.counters["orphaned"] += 1

    def _ctx_req(self, name: str, ref: str) -> Optional[SReq]:
        """The request a ctx rank's message is about: the registered one if that rank admitted it, else its orphan."""
        r = self.reqs.get(ref)
        if r is not None and r.ctx.name == name:
            return r
        return self.orphans.get((ref, name))

    def _answer_admit(self, r: SReq, out):
        plan, lease, dst_st = r.deferred
        r.deferred = None
        core = self.core
        q = plan.resume_blocks
        loads = []
        ok = True
        if q > 0:
            # FA sources elsewhere: the lease's loads (a load following a spill reads the spill's target)
            for mv in lease.loads:
                if mv.after is None and mv.src.kind == "gpu" and mv.src.role == "gen":
                    ok = False
                    self.counters["load_from_gen_refused"] += 1
                    break
                if mv.kind != "fa":
                    continue
                sl = self._copy_slots(mv.run, mv.a, mv.b, core.ls[mv.src])
                if sl is None:
                    ok = False
                    self.counters["load_without_slots"] += 1
                    break
                loads.append({"src": mv.src.id, "kind": "fa", "a": mv.a, "b": mv.b, "slots": P.pack(sl)})
            # FA already at the destination (at rest there): the receiver copies it locally
            if ok:
                for loc, a, b in plan.fa_sources:
                    if loc is not dst_st.loc:
                        continue
                    sl = self._segment_slots(plan, a, b, dst_st)
                    if sl is None:
                        ok = False
                        self.counters["local_without_slots"] += 1
                        break
                    loads.append({"src": loc.id, "kind": "fa", "a": a, "b": b, "slots": P.pack(sl)})
            sn = plan._snap
            if ok:
                if sn is None or sn.slots is None or sn.q < q:
                    ok = False
                    self.counters["snap_without_slots"] += 1
                else:
                    loads.append({"src": sn.loc.loc.id, "kind": "snap", "a": sn.q - len(sn.slots), "b": sn.q,
                                  "slots": P.pack(sn.slots)})
        if not ok:
            loads, q = [], 0
            self._route(core.release(lease), out)
            r.lease = None
        msg = {"t": P.PLAN, "req": r.ref, "q": q, "loads": loads, "tracked": True}
        if q > 0 and (self.digests or self.snap_digests):
            dg = {}
            for x in loads:
                if x["kind"] == "fa":
                    for i in range(x["a"], x["b"]):
                        v = self.digests.get(r.keys[i])
                        if v is not None:
                            dg[i] = v
            msg["digests"] = dg
            sn = plan._snap
            sv = self.snap_digests.get((sn.run.keys[sn.q - 1 - sn.run.pos0], sn.q)) if sn is not None else None
            if sv is not None:
                msg["snap_digest"] = sv
        self.counters["plan_hits" if q > 0 else "plan_misses"] += 1
        self.counters["plan_hit_blocks"] += q
        for x in loads:
            src = self.by_loc.get(x["src"])
            kind = "host" if src is None else ("self" if src is r.ctx else src.role)
            self.counters[f"load_{x['kind']}_{kind}_blocks"] += x["b"] - x["a"]
        out.append((r.ctx.name, msg))

    def _segment_slots(self, plan, a, b, st):
        out = np.full(b - a, -1, np.int64)
        for run, x, y, loc_st in plan._segs:
            if loc_st is not st:
                continue
            lo, hi = max(a, x), min(b, y)
            if lo >= hi:
                continue
            sl = self._copy_slots(run, lo, hi, st)
            if sl is None:
                return None
            out[lo - a:hi - a] = sl
        return None if (out < 0).any() else out

    def _on_landed(self, name, msg, now, out):
        r = self._ctx_req(name, msg["req"])
        if r is None or r.lease is None:
            return
        if not msg.get("ok", True):
            self.counters["landed_failed"] += 1
        self.counters["landed"] += 1
        self._route(self.core.release(r.lease), out)
        r.lease = None

    # ------------------------------------------------------------------------------------------ ctx prefill / free
    def _on_prefill(self, name, msg, now, out):
        req = msg["req"]
        r = self._ctx_req(name, req)
        p = self.parts[name]
        if r is None or r.finished or self.core is None or r.ctx is not p:
            self.counters["prefill_unknown"] += 1
            out.append((name, {"t": P.ACK, "req": req, "fa_end": 0, "tracked": P.pack([]), "snap": False}))
            return
        core = self.core
        k = min(int(msg["k"]), len(r.keys))
        fa = P.unpack(msg["fa_slots"])[:k]
        before = core._match(r.keys, k) if k else 0
        st = core.ls[p.loc]
        self._route(core.publish_fa(r.keys, 0, k, p.loc, slots=P.SlotList(fa), req=r.core_ref, now=now), out)
        tracked = self._tracked(r.keys, k, st, fa)
        r.prefilled, r.k = True, k
        self.counters["prefills"] += 1
        self.counters["prefill_new_blocks"] += k - before
        self.counters["prefill_untracked_blocks"] += int((~tracked).sum())
        dg = msg.get("digests")
        if dg:
            for i, v in dg.items():
                i = int(i)
                if before <= i < k:
                    self.digests[r.keys[i]] = int(v)
        snap_ok = False
        sm = msg.get("snap")
        if sm and k > 0 and int(sm["q"]) == k:
            ss = P.SlotList(P.unpack(sm["slots"]))
            self._route(core.publish_snapshot(r.keys, k, p.loc, slots=ss, req=r.core_ref, now=now), out)
            run = core.index.get(r.keys[k - 1])
            sn = run.snaps.get(k) if run is not None else None
            snap_ok = sn is not None and sn.loc is st and sn.slots == ss
            if snap_ok and sm.get("digests") is not None:
                self.snap_digests[(r.keys[k - 1], k)] = sm["digests"]
            self.counters["snap_published" if snap_ok else "snap_refused"] += 1
        out.append((name, {"t": P.ACK, "req": req, "fa_end": k, "tracked": self._ranges(tracked), "snap": snap_ok}))
        if r.pending_claim is not None:
            g, gslots = r.pending_claim
            r.pending_claim = None
            self._claim(r, g, gslots, now, out)

    def _on_ctx_free(self, name, msg, now, out):
        r = self._ctx_req(name, msg["req"])
        if r is None:
            return
        r.ctx_freed = True
        r.expect_gen = bool(msg.get("expect_gen", False))
        if r.finished:
            self._forget(r)
            return
        if r.claimed is not None:
            return  # the gen ends it
        if r.expect_gen and r.prefilled:
            r.claim_deadline = now + self.claim_timeout_s
            return
        self._finish(r, now, out)

    # ------------------------------------------------------------------------------------------ gen
    def _on_claim(self, name, msg, now, out):
        r = self.reqs.get(msg["req"])
        g = self.parts[name]
        slots = P.unpack(msg["slots"])
        if r is None or r.finished or self.core is None:
            self.counters["claim_unknown"] += 1
            out.append((name, {"t": P.ACK, "req": msg["req"], "claim": True, "fa_end": 0, "tracked": P.pack([])}))
            return
        if not r.prefilled:
            r.pending_claim = (g, slots)
            self.counters["claim_buffered"] += 1
            return
        self._claim(r, g, slots, now, out)

    def _claim(self, r, g, slots, now, out):
        core = self.core
        k = min(r.k, len(slots))
        st = core.ls[g.loc]
        drops = core.transfer_home(r.core_ref, g.loc, now, slots=P.SlotList(slots[:k]))
        tracked = self._tracked(r.keys, k, st, slots[:k])
        r.claimed = g
        r.claim_deadline = None
        self.counters["claims"] += 1
        self.counters["claim_untracked_blocks"] += int((~tracked).sum())
        self._route(drops, out)
        out.append((g.name, {"t": P.ACK, "req": r.ref, "claim": True, "fa_end": k, "tracked": self._ranges(tracked)}))

    def _on_gen_done(self, name, msg, now, out):
        r = self.reqs.get(msg["req"])
        g = self.parts[name]
        if r is None or r.claimed is not g or r.finished:
            self.counters["gen_done_untracked"] += 1
            out.append((name, {"t": P.ORDERS, "release_req": msg["req"]}))
            return
        self.counters["gen_dones"] += 1
        self._finish(r, now, out)

    def _finish_core(self, req, now, out):
        core = self.core
        if req in core.reqs:
            self._route(core.finish(req, now), out)

    def _finish(self, r, now, out):
        r.finished = True
        r.claim_deadline = None
        self._finish_core(r.core_ref, now, out)
        if r.ctx_freed or r.claimed is not None:
            self._forget(r)

    def _forget(self, r):
        if not r.finished:
            return
        if self.reqs.get(r.ref) is r:
            del self.reqs[r.ref]
        elif self.orphans.get((r.ref, r.ctx.name)) is r:
            del self.orphans[(r.ref, r.ctx.name)]

    # ------------------------------------------------------------------------------------------ moves / capacity
    def _on_done(self, name, msg, now, out):
        mid = int(msg["id"])
        ent = self.moves.pop(mid, None)
        if ent is None:
            self.counters["done_unknown"] += 1
            return
        mv, dst_slots, src_p = ent
        core = self.core
        dst_st = core.ls[mv.dst]
        ok = bool(msg.get("ok", True))
        if ok:
            self.counters[f"move_{mv.reason}_done"] += 1
            self.counters[f"move_{mv.reason}_bytes"] += mv.nbytes
            if mv.kind == "fa":
                drops = core.complete(mv, now, slots=P.SlotList(dst_slots))
                # blocks whose home had changed meanwhile were not moved: their host slots go back
                used = np.zeros(mv.b - mv.a, bool)
                for c in mv.run.ext:
                    if c.loc is dst_st and c.slots is not None and c.a < mv.b and c.b > mv.a:
                        x, y = max(c.a, mv.a), min(c.b, mv.b)
                        used[x - mv.a:y - mv.a] = (np.asarray(c.slots, np.int64)[x - c.a:y - c.a]
                                                   == dst_slots[x - mv.a:y - mv.a])
                if (~used).any():
                    self.counters["move_unused_blocks"] += int((~used).sum())
                    self._free_host(self.fa_lg, dst_slots[~used])
            else:
                sn = mv.snap
                ss = P.SlotList(dst_slots)
                drops = core.complete(mv, now, slots=ss)
                if not (sn.loc is dst_st and sn.slots is ss):
                    self._free_host(self.win_lg, dst_slots)
            self._route(drops, out)
        else:
            self.counters[f"move_{mv.reason}_failed"] += 1
            self._route(core.abort(mv), out)
            self._free_host(self.fa_lg if mv.kind == "fa" else self.win_lg, dst_slots)
        self._resolve_waiters(mid, ok, out)
        self._retry_slot_waits(out)

    def _resolve_waiters(self, mid, ok, out):
        """Admissions whose load reads the destination of move ``mid`` (ended, or given up)."""
        core = self.core
        for r in self.waiting_on_move.pop(mid, ()):
            if r.deferred is None or r.finished:
                continue
            if ok and any(m.after is not None and not m.after.done for m in r.deferred[1].loads):
                continue
            if not ok:
                # the move it was to read from failed or was given up: the data stays where it was, not read
                plan, lease, dst_st2 = r.deferred
                r.deferred = None
                self._route(core.release(lease), out)
                r.lease = None
                out.append((r.ctx.name, {"t": P.PLAN, "req": r.ref, "q": 0, "loads": [], "tracked": True}))
                self.counters["plan_misses"] += 1
                continue
            self._answer_admit(r, out)

    def _resolve_aborted(self, out):
        while self._aborted:
            self._resolve_waiters(self._aborted.pop(), False, out)

    def _on_free(self, name, msg, now, out):
        if self.core is None:
            return
        p = self.parts[name]
        free = {self.lc_of_lg[int(lg)]: float(v) for lg, v in msg["free"].items()}
        self._route(self.core.report_free(p.loc, free, float(msg.get("shortfall", 0.0)), now), out)

    def _on_prefetch(self, name, msg, now, out):
        """An early lookup from a ctx server's ingress: passed on to the rank the request is placed on."""
        to = msg.get("to")
        if to not in self.parts or self.parts[to].role != "ctx":
            self.counters["prefetch_unknown_rank"] += 1
            return
        self.counters["prefetch_relayed"] += 1
        out.append((to, msg))

    def _on_config(self, name, msg, now, out):
        """Runtime switches from an operator (A/B arms without a restart): every rank gets them; known keys
        (rank): gen_host_path ("nic" | "fabric"), ingress (bool)."""
        cfg = {k: v for k, v in msg.items() if k != "t"}
        self.counters["config"] += 1
        for q in self.parts.values():
            out.append((q.name, {"t": P.CONFIG, **cfg}))
        out.append((name, {"t": P.CONFIG, "applied": cfg, "ranks": len(self.parts)}))

    def _on_stats(self, name, msg, now, out):
        out.append((name, {"t": P.STATS_REPLY, "stats": self.stats()}))

    def _free_host(self, lg, gslots):
        gslots = np.asarray(gslots, np.int64)
        if (gslots < 0).any():
            self.counters["host_free_unknown_blocks"] += int((gslots < 0).sum())
            gslots = gslots[gslots >= 0]
        if not gslots.size:
            return
        arena, slot = P.split_global_slot(gslots)
        for a in np.unique(arena):
            self.arenas[int(a)].alloc[lg].release(slot[arena == a])

    def _alloc_host(self, node, lg, n, prefer) -> Optional[np.ndarray]:
        ars = self.arenas_of_node.get(node, [])
        order = sorted(ars, key=lambda a: (a.owner is not prefer, -a.alloc[lg].free))
        for a in order:
            s = a.alloc[lg].alloc(n)
            if s is not None:
                return P.global_slot(a.idx, s)
        return None

    # ------------------------------------------------------------------------------------------ order routing
    def _route(self, items, out):
        """Moves to the source's process (destination slots allocated here), drops to the location's process or,
        for host locations, back to the allocator."""
        if not items:
            return
        per: Dict[str, dict] = {}
        self._route_items(items, per)
        for name, m in per.items():
            out.append((name, dict(m, t=P.ORDERS)))

    def _route_items(self, items, per):
        # drops and moves out of hosts first: they free host slots the moves into hosts may need
        items = sorted(items, key=lambda it: 0 if type(it).__name__ == "Drop" else
                       1 if type(it).__name__ == "Move" and it.src.kind == "host" else 2)
        for it in items:
            kind = type(it).__name__
            if kind == "Move":
                self._route_move(it, per)
            elif kind == "Drop":
                self._route_drop(it, per)
            else:
                self.counters["prefetch_ignored"] += 1

    def _abort(self, mv, per):
        self._aborted.append(mv.id)
        self._route_items(self.core.abort(mv), per)

    def _route_move(self, mv, per):
        core = self.core
        src, dst = mv.src, mv.dst
        if src.kind == "host" and dst.kind == "host":
            self._route_host_move(mv, per)
            return
        if src.kind != "gpu" or dst.kind != "host":
            self.counters[f"move_unsupported_{src.kind}_{dst.kind}"] += 1
            self._abort(mv, per)
            return
        sp = self.by_loc[src.id]
        lg = self.fa_lg if mv.kind == "fa" else self.win_lg
        if mv.kind == "fa":
            src_slots = self._copy_slots(mv.run, mv.a, mv.b, core.ls[src])
        else:
            src_slots = None if mv.snap.slots is None else np.asarray(mv.snap.slots, np.int64)
        if src_slots is None:
            self.counters["move_without_slots"] += 1
            self._abort(mv, per)
            return
        dst_slots = self._alloc_host(dst.node, lg, src_slots.size, prefer=sp)
        if dst_slots is None:
            self._wait_slots(mv, per)
            return
        self.moves[mv.id] = (mv, dst_slots, sp)
        self.counters[f"move_{mv.reason}_sent"] += 1
        m = per.setdefault(sp.name, {"moves": [], "drops": []})
        m["moves"].append({"id": mv.id, "kind": mv.kind, "reason": mv.reason, "dst": dst.id,
                           "src_slots": P.pack(src_slots), "dst_slots": P.pack(dst_slots)})

    def _wait_slots(self, mv, per, t0=None):
        """A move into a host that has no free slots yet: it waits if a move out of that host is running (its slots
        come back when it ends), else it is given up (two full hosts moving into each other would wait forever)."""
        node = mv.dst.node
        if any(m.src.kind == "host" and m.src.node == node for m, _, _ in self.moves.values()):
            self.counters["move_waits_host_slots"] += 1
            self.slot_waits.append((mv, self._now if t0 is None else t0))
            return
        self.counters["move_no_host_slots"] += 1
        self._abort(mv, per)

    def _retry_slot_waits(self, out):
        if not self.slot_waits:
            return
        waits, self.slot_waits = self.slot_waits, []
        per: Dict[str, dict] = {}
        for mv, t0 in waits:
            if self._now - t0 > self.slot_wait_s:
                self.counters["move_no_host_slots"] += 1
                self._abort(mv, per)
                continue
            n = len(self.slot_waits)
            self._route_move(mv, per)
            if len(self.slot_waits) > n:  # still waiting: keep its first try
                self.slot_waits[-1] = (mv, t0)
        for name, m in per.items():
            out.append((name, dict(m, t=P.ORDERS)))

    def _alloc_host_one(self, node, lg, n) -> Optional[np.ndarray]:
        """n slots in one arena of the node (the one with the most room that has them)."""
        for a in sorted(self.arenas_of_node.get(node, []), key=lambda a: -a.alloc[lg].free):
            if a.alloc[lg].free >= n:
                s = a.alloc[lg].alloc(n)
                if s is not None:
                    return P.global_slot(a.idx, s)
        return None

    def _route_host_move(self, mv, per):
        """Host -> host over the NIC. The destination slots are in one arena; its owner reads (the source may span
        arenas), except towards a generation node, where a context process owning the whole source writes."""
        core = self.core
        src, dst = mv.src, mv.dst
        lg = self.fa_lg if mv.kind == "fa" else self.win_lg
        if mv.kind == "fa":
            src_slots = self._copy_slots(mv.run, mv.a, mv.b, core.ls[src])
        else:
            src_slots = None if mv.snap.slots is None else np.asarray(mv.snap.slots, np.int64)
        if src_slots is None:
            self.counters["move_without_slots"] += 1
            self._abort(mv, per)
            return
        dst_slots = self._alloc_host_one(dst.node, lg, src_slots.size)
        if dst_slots is None:
            self._wait_slots(mv, per)
            return
        src_ar = np.unique(P.split_global_slot(src_slots)[0])
        dst_owner = self.arenas[int(P.split_global_slot(dst_slots[:1])[0][0])].owner
        src_owner = self.arenas[int(src_ar[0])].owner if src_ar.size == 1 else None
        if dst.node in self.gen_nodes and src_owner is not None and src_owner.role == "ctx" and src_owner.nic:
            ex, op = src_owner, "write"
        else:
            ex, op = dst_owner, "read"
        if not ex.nic:
            self.counters["move_host_no_nic"] += 1
            self._free_host(lg, dst_slots)
            self._abort(mv, per)
            return
        self.moves[mv.id] = (mv, dst_slots, ex)
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters[f"move_host_{op}_sent"] += 1
        m = per.setdefault(ex.name, {"moves": [], "drops": []})
        m["moves"].append({"id": mv.id, "kind": mv.kind, "reason": mv.reason, "src": src.id, "dst": dst.id,
                           "op": op, "src_slots": P.pack(src_slots), "dst_slots": P.pack(dst_slots)})

    def _route_drop(self, d, per):
        lg = self.fa_lg if d.kind == "fa" else self.win_lg
        if d.loc.kind == "host":
            if d.slots is None:
                self.counters["host_drop_without_slots"] += 1
                return
            self._free_host(lg, d.slots)
            self.counters[f"drop_host_{d.kind}_{d.reason}"] += 1
            return
        p = self.by_loc.get(d.loc.id)
        if p is None:
            return
        if d.slots is None:
            # a copy the engine never reported (a request's working copy that ended before its prefill report): its
            # pages went with the request
            self.counters[f"gpu_drop_unreported_{d.reason}"] += 1
            return
        sl = np.asarray(d.slots, np.int64)
        if (sl < 0).any():
            # positions a running request has not reported yet: its own pages, freed with it
            self.counters["gpu_drop_unknown_blocks"] += int((sl < 0).sum())
            sl = sl[sl >= 0]
            if not sl.size:
                return
        self.counters[f"drop_gpu_{p.role}_{d.kind}_{d.reason}"] += 1
        m = per.setdefault(p.name, {"moves": [], "drops": []})
        m["drops"].append({"kind": d.kind, "slots": P.pack(sl)})

    # ------------------------------------------------------------------------------------------ stats
    def stats(self) -> dict:
        s = {"counters": dict(self.counters), "cpu_ms": {k: v * 1e3 for k, v in self.cpu.items()},
             "wall_ms": {k: v * 1e3 for k, v in self.wall.items()}, "msgs": dict(self.nmsg),
             "reqs_open": len(self.reqs), "orphans": len(self.orphans), "moves_open": len(self.moves)}
        if self.core is not None:
            s["core"] = dict(self.core.counters)
            s["core_calls"] = dict(self.core.calls)
            s["unique"] = {loc.name: [hb, sb] for loc, (hb, sb) in self.core.unique_bytes().items()}
            s["host_free_slots"] = {a.idx: {lg: al.free for lg, al in a.alloc.items()} for a in self.arenas}
            adm = max(1, self.counters["admits"])
            s["cpu_ms_per_admit"] = sum(self.cpu.values()) * 1e3 / adm
        return s


# ---------------------------------------------------------------------------------------------- process main
def _my_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def main(argv=None):
    ap = argparse.ArgumentParser(description="atrium directory service")
    ap.add_argument("--bind", default="tcp://0.0.0.0:8790")
    ap.add_argument("--address-file", default="")
    ap.add_argument("--expect", type=int, required=True)
    ap.add_argument("--policy", default="value", choices=("value", "lru"))
    ap.add_argument("--claim-timeout-s", type=float, default=60.0)
    ap.add_argument("--lease-timeout-s", type=float, default=300.0)
    ap.add_argument("--tick-s", type=float, default=0.5)
    ap.add_argument("--rewind-tokens", type=int, default=1024)
    ap.add_argument("--log-s", type=float, default=30.0)
    ap.add_argument("--stats-file", default="")
    ap.add_argument("--no-host-moves", action="store_true", help="a full host drops instead of moving to another host")
    a = ap.parse_args(argv)
    import zmq

    svc = AtriumService(a.expect, policy=a.policy, claim_timeout_s=a.claim_timeout_s,
                        lease_timeout_s=a.lease_timeout_s, rewind_tokens=a.rewind_tokens,
                        host_moves=not a.no_host_moves)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.ROUTER_MANDATORY, 0)
    sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # a worker that reconnects under its name takes the name over
    sock.setsockopt(zmq.SNDHWM, 0)
    sock.setsockopt(zmq.RCVHWM, 0)
    sock.bind(a.bind)
    port = sock.getsockopt(zmq.LAST_ENDPOINT).decode().rsplit(":", 1)[1]
    addr = f"{_my_ip()}:{port}"
    if a.address_file:
        tmp = a.address_file + ".tmp"
        with open(tmp, "w") as f:
            f.write(addr + "\n")
        os.replace(tmp, a.address_file)
    print(f"[atrium-svc] listening on {addr} (expect {a.expect} workers)", flush=True)
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    t_tick = t_log = time.monotonic()
    cpu0 = time.process_time()

    def send(outs):
        for name, m in outs:
            sock.send_multipart([name.encode(), P.encode(m)])

    while True:
        ev = dict(poller.poll(timeout=int(a.tick_s * 1000)))
        now = time.monotonic()
        if sock in ev:
            for _ in range(1000):
                try:
                    ident, raw = sock.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    msg = P.decode(raw)
                    send(svc.handle(ident.decode(), msg, now))
                except Exception as exc:  # noqa: BLE001 - one bad message must not take the deployment down
                    svc.counters["handler_error"] += 1
                    print(f"[atrium-svc] ERROR handling {raw[:80]!r} from {ident!r}: {exc!r}", flush=True)
                    import traceback

                    traceback.print_exc()
        if now - t_tick >= a.tick_s:
            t_tick = now
            try:
                send(svc.tick(now))
            except Exception as exc:  # noqa: BLE001
                svc.counters["tick_error"] += 1
                print(f"[atrium-svc] ERROR in tick: {exc!r}", flush=True)
        if now - t_log >= a.log_s:
            t_log = now
            st = svc.stats()
            st["process_cpu_s"] = time.process_time() - cpu0
            st["t"] = time.time()
            c = st["counters"]
            print(f"[atrium-svc] admits {c.get('admits', 0)} hits {c.get('plan_hits', 0)} "
                  f"hit_blocks {c.get('plan_hit_blocks', 0)} prefills {c.get('prefills', 0)} "
                  f"claims {c.get('claims', 0)} open {st['reqs_open']} moves {st['moves_open']} "
                  f"cpu/admit {st.get('cpu_ms_per_admit', 0):.2f} ms process cpu {st['process_cpu_s']:.1f} s",
                  flush=True)
            if a.stats_file:
                with open(a.stats_file, "a") as f:
                    f.write(json.dumps(st, default=str) + "\n")


if __name__ == "__main__":
    main()
