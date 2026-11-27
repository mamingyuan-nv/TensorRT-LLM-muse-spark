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
"""One GPU worker's side of atrium: admissions and landings (ctx), claims (gen), holds, moves, drops.

Two threads touch an ``AtriumRank``:

- the **executor thread** calls the ``exec_*`` methods. They read a few slot ids, record one CUDA event at most and
  queue a job: no manager-wide work, no message, no hashing;
- the **pool thread** calls ``pump`` in a loop (``run``): it talks to the service, computes keys, allocates receive
  slots, issues copy-engine copies, polls their events, publishes landings, takes finished requests' caches over as
  holds and lets their pages go in bounded slices when the directory drops them.

The KV cache manager is reached only through a backend object (``backend.KvcmBackend`` on a GPU, a fake in the unit
tests), so this file holds the whole protocol logic and is tested without a GPU.

Life of a request here (DESIGN 3):

ctx  admit (keys -> service: lookup + acquire) -> PLAN -> receive slots, copies from each source (own GPU, a peer GPU,
     any host arena) -> landed (publish into the reuse tree; the request becomes schedulable) -> prefill end (FA slots
     and a window snapshot copied into lent pages -> PREFILL) -> request freed: its cache becomes a hold of FA [0, k)
     -> the directory drops what it does not keep here (after the gen claimed the chain, all of it).
gen  KV received -> CLAIM (FA home = this rank) -> request freed: its cache becomes a hold of the prompt FA -> GEN_DONE
     -> the service orders the spill to this node's host -> copies -> DONE -> the directory drops the GPU copy.
"""

import collections
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import protocol as P

__all__ = ["AtriumRank", "RankConfig"]


@dataclass
class RankConfig:
    role: str  # "ctx" | "gen"
    name: str
    host: str
    device: int
    rank: int = 0
    #: sample 1 FA block in N for checksums (0: off)
    checksum: int = 0
    #: pages released per manager call when the directory drops a held chain
    release_slice: int = 256
    #: commit slice of a landing (receive publish)
    publish_slice: int = 256
    free_report_s: float = 1.0
    log_s: float = 30.0
    abandon_s: float = 600.0
    #: one line per landing / prefill report (rung tests)
    trace: bool = False
    log: Optional[object] = None
    #: how this rank reads or writes the host memory of a generation node other than its own: "nic" (RDMA over the
    #: NICs; the gen node's GPUs are not crossed) or "fabric" (copy engines over NVLink: crosses the gen node's
    #: GPU NVLink ports; for A/B measurements only)
    gen_host_path: str = "nic"


class _Lat:
    """Latency samples (ms) with cheap percentiles."""

    def __init__(self, cap: int = 4096):
        self.v = collections.deque(maxlen=cap)
        self.n = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, ms: float) -> None:
        self.v.append(ms)
        self.n += 1
        self.total += ms
        self.max = max(self.max, ms)

    def summary(self) -> dict:
        if not self.n:
            return {"n": 0}
        a = np.fromiter(self.v, float)
        return {"n": self.n, "mean": self.total / self.n, "p50": float(np.percentile(a, 50)),
                "p99": float(np.percentile(a, 99)), "max": self.max}


@dataclass
class CtxReq:
    rid: Optional[int]  # None: an early lookup the executor has not bound yet
    ref: str
    tokens: np.ndarray
    prompt_len: int
    k: int
    scope: object
    salt: Optional[bytes]
    expect_gen: bool
    t0: float = 0.0
    state: str = "new"  # new | asked | landing | ready
    keys: Optional[bytes] = None
    q: int = 0  # blocks the plan resumes at
    landed: int = 0  # blocks of [0, q) that came from atrium (0 on a miss or failure)
    rs: object = None
    land_ev: object = None
    land_t: float = 0.0
    land_bytes: Dict[str, int] = field(default_factory=dict)
    land_check: Optional[tuple] = None
    prefill_sent: bool = False
    tracked: Optional[np.ndarray] = None
    snap: Optional[list] = None  # [tags, slots, event] published (or refused) snapshot pages
    snap_ok: Optional[bool] = None
    # window snapshot assembly (executor thread, chunk by chunk, before each commit unlocks stale window pages)
    snap_set: Optional[tuple] = None  # (tags, slots) lent pages, one per snapshot block
    snap_lo: int = 0
    snap_done: Optional[np.ndarray] = None
    snap_failed: bool = False
    rs_win: Optional[tuple] = None  # (first block, slots) of the window pages the receive cache holds
    nic: Optional[list] = None  # NIC reads of the landing still in flight
    nic_failed: bool = False
    prefetch: bool = False  # admitted early, on the ingress's word, before the executor had the request
    early_drops: Optional[set] = None
    hold: object = None
    freed: bool = False


@dataclass
class GenReq:
    rid: int
    ref: str
    k: int
    fa: np.ndarray
    tracked: Optional[np.ndarray] = None
    hold: object = None
    early_drops: Optional[set] = None


@dataclass
class Hold:
    hid: int
    ref: str
    role: str
    handle: object  # backend hold handle
    fa: np.ndarray  # FA slot of each ordinal [0, k)
    kept: np.ndarray  # bool per ordinal
    t0: float


class AtriumRank:
    def __init__(self, backend, channel, cfg: RankConfig):
        self.be = backend
        self.ch = channel
        self.cfg = cfg
        self.role = cfg.role
        self.tpb = backend.tokens_per_block
        self.fa_lg = backend.fa_lg
        self.win_lg = backend.win_lg
        self.win_blocks = backend.window_blocks
        self.loc: Optional[int] = None
        self.node: Optional[int] = None
        self.locs: Dict[int, dict] = {}
        self.host_locs: Dict[int, int] = {}
        self.arenas: Dict[int, dict] = {}
        self.own_arena: Optional[int] = None
        self.gen_nodes: set = set()
        self.ready = False
        self._stores: Dict[tuple, object] = {}
        self._store_failed: Dict[tuple, tuple] = {}
        self._backlog: List[dict] = []
        # executor <-> pool thread
        self._cv = threading.Condition()
        self._jobs = collections.deque()
        self._ctx: Dict[int, CtxReq] = {}
        self._ctx_by_ref: Dict[str, CtxReq] = {}
        self._gen: Dict[int, GenReq] = {}
        self._gen_by_ref: Dict[str, GenReq] = {}
        # pool thread only
        self._holds: Dict[int, Hold] = {}
        self._holds_by_ref: Dict[str, List[int]] = collections.defaultdict(list)
        self._slot_holds: Dict[int, list] = collections.defaultdict(list)
        #: FA slots reported to the directory by a request not yet taken over as a hold: a Drop that arrives first is
        #: remembered on the request (slot -> (request state, ordinal)) and applied when the hold is made
        self._pending_slots: Dict[int, tuple] = {}
        self._hid = 0
        self._to_release = collections.deque()  # (hid, ordinals)
        self._win_tags: Dict[int, tuple] = {}  # window slot -> (tag, snapshot record)
        self._snap_release = collections.deque()  # [tags, slots, event] waiting for their copy
        #: lent window page sets ready for the executor's snapshot copies (refilled by the pool thread)
        self._snap_reserve = collections.deque()
        self.snap_reserve_target = 2
        self._landing: List[CtxReq] = []
        self._moves: List[list] = []  # [id, event, t0, bytes, reason, NIC handles, NIC failures]
        self._held_blocks = 0
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        # stats
        self.counters = collections.Counter()
        self.lat: Dict[str, _Lat] = collections.defaultdict(_Lat)
        self.exec_ms: Dict[str, _Lat] = collections.defaultdict(_Lat)
        #: ctx: how long the scheduler waits for unanswered lookups (s), and after how long an unanswered lookup is a
        #: miss
        self.admit_wait_s = 0.0
        self.admit_timeout_s = 2.0
        #: ctx early lookups: the ingress (the server's rank 0) sends the request's tokens to the rank it is placed on
        #: (ADP rank r = adp_names[r]) through the service, which admits it before its executor has it
        self.ingress_on = True
        self.adp_names: List[str] = []
        self.default_scope = None  # the reuse scope of a request without LoRA and cache salt
        self.prefetch_timeout_s = 30.0
        self._prefetch: Dict[str, CtxReq] = {}  # early lookups not bound by the executor yet
        self._skip: set = set()  # requests whose early lookup did not match them: computed, not tracked
        self._ingress_load: Dict[int, int] = {}  # tokens sent to each ADP rank since the last rank states
        self._ingress_states = None
        self._t_pf = 0.0
        self._t_free = 0.0
        self._t_refill = 0.0
        self._t0 = time.monotonic()
        self._t_log = time.monotonic()
        self._t_sweep = time.monotonic()

    # ============================================================================== executor thread
    def exec_admit(self, rid: int, ref: str, tokens: np.ndarray, prompt_len: int, scope, salt: Optional[bytes],
                   expect_gen: bool) -> None:
        """ctx: a new request reached this rank. Starts its lookup; it is held out of scheduling until it lands."""
        t0 = time.perf_counter()
        k = (int(prompt_len) - 1) // self.tpb
        st = CtxReq(rid, str(ref), tokens, int(prompt_len), max(k, 0), scope, salt, bool(expect_gen),
                    t0=time.monotonic())
        st.snap_lo = max(0, st.k - self.win_blocks)
        with self._cv:
            old = self._ctx.get(rid)
            if old is not None or rid in self._skip:
                return
            pf = self._prefetch.pop(st.ref, None)
            if pf is not None:
                if pf.prompt_len == st.prompt_len and salt is None and np.array_equal(pf.tokens, st.tokens):
                    # its early lookup: the request takes it over (landed, landing or still asked)
                    pf.rid = rid
                    pf.expect_gen = bool(expect_gen)
                    self._ctx[rid] = pf
                    self.counters["prefetch_bound"] += 1
                    self.counters[f"prefetch_bound_{pf.state}"] += 1
                    self.lat["prefetch_head_start"].add((time.monotonic() - pf.t0) * 1e3)
                    self.exec_ms["admit"].add((time.perf_counter() - t0) * 1e3)
                    return
                # not the request it was asked for (never expected): dropped; this one computes, untracked
                self.counters["prefetch_mismatch"] += 1
                self._jobs.append(("prefetch_drop", pf))
                self._skip.add(rid)
                self.ch.wake()
                return
            self._ctx[rid] = st
            self._ctx_by_ref[st.ref] = st
            if st.k <= 0:
                st.state = "ready"
            else:
                self._jobs.append(("admit", st))
        if st.k > 0:
            self.ch.wake()
        self.exec_ms["admit"].add((time.perf_counter() - t0) * 1e3)

    def exec_known(self, rid: int) -> bool:
        return rid in self._ctx or rid in self._skip

    def exec_ingress(self, ref: str, tokens: np.ndarray, prompt_len: int, target: str) -> None:
        """ctx server ingress (rank 0, the thread that takes requests in): request ``ref`` is placed on the ADP rank
        named ``target``; its lookup starts there now, before the executor fetches it."""
        with self._cv:
            self._jobs.append(("ingress", str(ref), tokens, int(prompt_len), target))
        self.ch.wake()
        self.counters["ingress"] += 1

    def pick_rank(self, states, prompt_len: int, room=None) -> int:
        """The ADP rank for a new request at ingress: among ranks with late-bind room left (all when none has),
        the one of least active tokens (the router's balance key) counting what the ingress sent since those states
        were gathered."""
        n = len(self.adp_names)
        if states is not self._ingress_states:
            self._ingress_states = states
            self._ingress_load = {}
        load = [float(getattr(states[r], "num_active_tokens", 0)) if states and r < len(states) else 0.0
                for r in range(n)]
        sent = self._ingress_load
        left = [1] * n if room is None else [int(room[r]) - sent.get(("n", r), 0) for r in range(n)]
        ranks = [r for r in range(n) if left[r] > 0] or list(range(n))
        best = min(ranks, key=lambda r: (load[r] + sent.get(r, 0), r))
        sent[best] = sent.get(best, 0) + int(prompt_len)
        sent[("n", best)] = sent.get(("n", best), 0) + 1
        return best

    def exec_pending(self, rids, wait_s: float = 0.0) -> set:
        """ctx: of `rids` (first-chunk candidates), those that may not be scheduled yet. Waits up to `wait_s` for
        lookups still unanswered (a miss is then schedulable this pass); never waits for a landing."""
        t0 = time.perf_counter()
        with self._cv:
            if wait_s > 0:
                deadline = time.monotonic() + wait_s
                while True:
                    asking = [r for r in rids if (s := self._ctx.get(r)) is not None and s.state in ("new", "asked")]
                    left = deadline - time.monotonic()
                    if not asking or left <= 0:
                        break
                    self._cv.wait(left)
            out = set()
            now = time.monotonic()
            for r in rids:
                s = self._ctx.get(r)
                if s is None or s.state == "ready":
                    continue
                if s.state in ("new", "asked") and now - s.t0 > self.admit_timeout_s:
                    # no answer (service gone, message lost): the request computes; a late answer is refused
                    s.state = "ready"
                    self.counters["admit_timeout"] += 1
                    continue
                out.add(r)
        ms = (time.perf_counter() - t0) * 1e3
        self.exec_ms["gate"].add(ms)
        return out

    def exec_chunk(self, rid: int, cache, pos_end: int, last: bool) -> None:
        """ctx: a context chunk ending at token `pos_end` was launched; called before its commit. The window snapshot
        at the prompt end (window + rewind tail) is copied block by block, on the execution stream, from pages this
        request (or its receive cache) still holds: a commit unlocks window pages that went stale, so the tail must be
        taken from the chunk that wrote it."""
        st = self._ctx.get(rid)
        if st is None or st.k <= 0 or st.prefill_sent or st.freed:
            return
        if self.win_lg is None or st.snap_failed or pos_end < (st.snap_lo + 1) * self.tpb:
            return
        t0 = time.perf_counter()
        if st.snap_set is None:
            with self._cv:
                st.snap_set = self._snap_reserve.popleft() if self._snap_reserve else None
            if st.snap_set is None:
                st.snap_failed = True
                self.counters["snap_no_reserve"] += 1
                return
            st.snap_done = np.zeros(st.k - st.snap_lo, bool)
        self._snap_copy(st, cache, min(st.k, pos_end // self.tpb))
        if last and not st.snap_done.all():
            st.snap_failed = True
            self.counters["snap_incomplete"] += 1
        self.exec_ms["chunk"].add((time.perf_counter() - t0) * 1e3)

    def exec_prefill_end(self, rid: int, cache) -> None:
        """ctx: the last context chunk was committed. Reads the FA slots (after the commit: a commit may rebase a
        block onto the tree's page) and queues the prefill report; one CUDA event marks the forward and the snapshot
        copies on the execution stream."""
        st = self._ctx.get(rid)
        if st is None or st.k <= 0 or st.prefill_sent or st.freed:
            return
        t0 = time.perf_counter()
        if st.snap_set is not None and not st.snap_done.all():
            st.snap_failed = True
            self.counters["snap_incomplete"] += 1
        fa = self.be.cache_slots(cache, self.fa_lg, st.k)
        ev = self.be.exec_event()
        st.prefill_sent = True
        with self._cv:
            self._jobs.append(("prefill", st, fa, ev))
        self.ch.wake()
        self.exec_ms["prefill_end"].add((time.perf_counter() - t0) * 1e3)

    def _snap_copy(self, st: CtxReq, cache, upto: int) -> None:
        lo = st.snap_lo
        if upto <= lo:
            return
        need = ~st.snap_done[: upto - lo]
        if not need.any():
            return
        cur = self.be.cache_slots(cache, self.win_lg, upto)[lo:upto]
        src = np.where(need & (cur >= 0), cur, -1)
        if st.rs_win is not None:
            f, rsl = st.rs_win
            for j in np.flatnonzero(need & (src < 0)):
                b = lo + int(j)
                if f <= b < f + rsl.size:
                    src[j] = rsl[b - f]
        take = src >= 0
        if not take.any():
            return
        dst = np.asarray(st.snap_set[1], np.int64)[: upto - lo]
        store = self.be.gpu_store()
        self.be.exec_copy(store, {self.win_lg: dst[take]}, store, {self.win_lg: src[take]})
        st.snap_done[: upto - lo] |= take
        self.counters["snap_copy_blocks"] += int(take.sum())

    def exec_adopt(self, rid: int, cache, finished: bool = True) -> bool:
        """The executor is releasing request `rid`'s cache. True: atrium keeps it (do not close it)."""
        t0 = time.perf_counter()
        took = False
        if self.role == "ctx":
            if rid in self._skip:
                with self._cv:
                    self._skip.discard(rid)
            st = self._ctx.get(rid)
            if st is not None:
                with self._cv:
                    self._ctx.pop(rid, None)
                    st.freed = True
                    if st.prefill_sent and cache is not None:
                        self._jobs.append(("adopt_ctx", st, cache))
                        took = True
                    else:
                        self._jobs.append(("abandon", st))
                self.ch.wake()
        else:
            g = self._gen.get(rid)
            if g is not None:
                with self._cv:
                    self._gen.pop(rid, None)
                    if finished and cache is not None:
                        self._jobs.append(("adopt_gen", g, cache))
                        took = True
                    else:
                        self._jobs.append(("gen_abandon", g))
                self.ch.wake()
        if took:
            self.exec_ms["adopt"].add((time.perf_counter() - t0) * 1e3)
        return took

    def exec_received(self, rid: int, ref: str, cache, prompt_len: int) -> None:
        """gen: the prompt KV of `rid` arrived in its cache."""
        t0 = time.perf_counter()
        k = (int(prompt_len) - 1) // self.tpb
        if k <= 0:
            return
        fa = self.be.cache_slots(cache, self.fa_lg, k)
        if fa.size != k or (fa < 0).any():
            self.counters["claim_bad_slots"] += 1
            return
        g = GenReq(rid, str(ref), k, fa)
        with self._cv:
            self._gen[rid] = g
            self._jobs.append(("claim", g))
        self.ch.wake()
        self.exec_ms["received"].add((time.perf_counter() - t0) * 1e3)

    def holds_pages(self) -> bool:
        return bool(self._holds) or bool(self._win_tags)

    # ============================================================================== pool thread
    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name=f"atrium-{self.cfg.name}", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop = True
        self.ch.wake()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def run(self) -> None:
        self.be.bind_thread()
        self.hello()
        while not self._stop:
            try:
                self.pump()
            except Exception as exc:  # noqa: BLE001 - the pool must not take the executor down; it logs and goes on
                self.counters["pump_error"] += 1
                self._log("error", f"pump: {exc!r}")
                import traceback

                traceback.print_exc()
                time.sleep(0.05)

    def hello(self) -> None:
        be = self.be
        msg = {"t": P.HELLO, "name": self.cfg.name, "role": self.role, "host": self.cfg.host,
               "device": self.cfg.device, "rank": self.cfg.rank, "fingerprint": be.fingerprint(),
               "groups": be.groups_desc(), "caps": {str(k): v for k, v in be.capacity_bytes().items()},
               "export": be.export_pools() if self.role == "ctx" else None, "arena": be.arena_desc(),
               "nic": be.nic_desc()}
        self.ch.send(msg)

    def busy(self) -> bool:
        return bool(self._landing or self._moves or self._to_release or self._snap_release or self._jobs)

    def _wait_s(self) -> float:
        """How long the pool thread may block for messages: it wakes for GPU work in flight and releases at a few ms,
        otherwise only for a message, an executor job (wake pipe) or the next free-bytes report. Every wake-up takes
        the GIL from the executor thread, so the thread must not spin."""
        if self._jobs:
            return 0.0
        if self._landing or self._moves:
            self.counters["pump_wait_gpu"] += 1
            return 0.002
        if self._to_release:
            self.counters["pump_wait_release"] += 1
            return 0.002
        if self._snap_release:
            return 0.02
        due = self._t_free + self.cfg.free_report_s - time.monotonic()
        return min(0.25, max(0.005, due))

    def pump(self, timeout_s: Optional[float] = None) -> None:
        if timeout_s is None:
            timeout_s = self._wait_s()
        self.counters["pumps"] += 1
        msgs = self._backlog + self.ch.poll(0 if self._jobs else timeout_s)
        self._backlog = []
        if msgs:
            self.counters["pump_msgs"] += 1
            for m in msgs:
                self.counters[f"msg_{m.get('t')}"] += 1
        elif self._jobs:
            self.counters["pump_jobs"] += 1
        for m in msgs:
            self._on_msg(m)
        while True:
            with self._cv:
                if not self._jobs:
                    break
                job = self._jobs.popleft()
            getattr(self, f"_job_{job[0]}")(*job[1:])
        self._check_landings()
        self._check_moves()
        self._release_some()
        now = time.monotonic()
        if (self.role == "ctx" and self.win_lg is not None and len(self._snap_reserve) < self.snap_reserve_target
                and now >= self._t_refill):
            while len(self._snap_reserve) < self.snap_reserve_target:
                if not self._refill_reserve():
                    self._t_refill = now + 0.1  # refused: the window pool is short; try again later, not every pump
                    break
        if self.ready and now - self._t_free >= self.cfg.free_report_s:
            self._t_free = now
            self.ch.send({"t": P.FREE, "free": {str(k): v for k, v in self.be.free_bytes().items()}})
        if now - self._t_log >= self.cfg.log_s:
            self._t_log = now
            self._log("info", self.stats_line())
        if self._prefetch and now - self._t_pf >= 1.0:
            self._t_pf = now
            self._expire_prefetch(now)
        if now - self._t_sweep >= 60.0:
            self._t_sweep = now
            self._sweep(now)

    # ------------------------------------------------------------------------------ messages
    def _on_msg(self, m: dict) -> None:
        t = m.get("t")
        if t == P.READY:
            self._on_ready(m)
        elif t == P.PLAN:
            self._on_plan(m)
        elif t == P.ACK:
            self._on_ack(m)
        elif t == P.ORDERS:
            self._on_orders(m)
        elif t == P.CONFIG:
            self._on_config(m)
        elif t == P.PREFETCH:
            self._on_prefetch(m)
        elif t in (P.WELCOME, P.STATS_REPLY):
            pass
        elif t == P.PEER_EXPORT:
            self._backlog.append(m)  # answered while waiting in _peer_store; a late one is dropped next pump
            self._backlog = [x for x in self._backlog if x.get("t") != P.PEER_EXPORT]
        else:
            self.counters[f"msg_unknown_{t}"] += 1

    def _on_config(self, m: dict) -> None:
        path = m.get("gen_host_path")
        if path in ("nic", "fabric"):
            self.cfg.gen_host_path = path
        if "ingress" in m:
            self.ingress_on = bool(m["ingress"])
        self.counters["config"] += 1
        self._log("info", f"config: {m}")

    def _on_ready(self, m: dict) -> None:
        self.loc = int(m["loc"])
        self.node = int(m["node"])
        self.locs = {int(x["id"]): x for x in m["locs"]}
        self.host_locs = {int(x["id"]): int(x["node"]) for x in m["hosts"]}
        self.gen_nodes = {int(x["node"]) for x in m["locs"] if x.get("role") == "gen"}
        arenas = {int(a["idx"]): a for a in m["arenas"]}
        for idx, a in arenas.items():
            old = self.arenas.get(idx)
            if old is not None and (old.get("blob") != a.get("blob") or old.get("nic") != a.get("nic")):
                # its owner came back: what was mapped or connected of the old arena is gone
                self._stores.pop(("arena", idx), None)
                self._store_failed.pop(("arena", idx), None)
                self.be.forget_arena(idx)
                self.counters["arena_replaced"] += 1
        self.arenas = arenas
        self.own_arena = m.get("own_arena")
        if int(m["tpb"]) != self.tpb or int(m["fa_lg"]) != self.fa_lg:
            raise RuntimeError(f"atrium: service layout {m['tpb']}/{m['fa_lg']} differs from this rank's")
        if int(m.get("win_blocks", self.win_blocks)) != self.win_blocks:
            self._log("warning", f"snapshot blocks: service {m.get('win_blocks')}, this rank {self.win_blocks}")
        self.ready = True
        self._log("info", f"ready: location {self.loc} on node {self.node}, {len(self.locs)} GPUs, "
                          f"{len(self.arenas)} host arenas")

    # ------------------------------------------------------------------------------ stores
    def _store(self, loc: int, arena: Optional[int] = None):
        """The slot store of a source/destination: own GPU pools, a peer's GPU pools, a host arena."""
        if loc in self.host_locs:
            key = ("arena", int(arena))
            s = self._stores.get(key)
            if s is None:
                failed = self._store_failed.get(key)
                if failed is not None and time.monotonic() - failed[0] < 60.0:
                    raise RuntimeError(f"arena {arena} not mappable here ({failed[1]})")
                a = self.arenas[int(arena)]
                try:
                    s = self.be.arena_store(a, own=int(arena) == self.own_arena)
                except Exception as exc:  # noqa: BLE001 - remembered: no retry on every move for a minute
                    self._store_failed[key] = (time.monotonic(), repr(exc))
                    self.counters["arena_map_failed"] += 1
                    raise
                self._stores[key] = s
            return s
        if loc == self.loc:
            return self.be.gpu_store()
        key = ("gpu", loc)
        s = self._stores.get(key)
        if s is None:
            t0 = time.perf_counter()
            export = self._ask_peer(loc)
            if export is None:
                raise RuntimeError(f"atrium: no export for location {loc}")
            s = self.be.peer_store(export, self.locs.get(loc, {}).get("name", str(loc)))
            self._stores[key] = s
            self.lat["peer_import"].add((time.perf_counter() - t0) * 1e3)
        return s

    def _ask_peer(self, loc: int, timeout_s: float = 30.0):
        self.ch.send({"t": P.PEER, "loc": int(loc)})
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            for m in self.ch.poll(0.01):
                if m.get("t") == P.PEER_EXPORT and int(m["loc"]) == int(loc):
                    return m["export"]
                self._backlog.append(m)
        return None

    def _via_nic(self, arena: Optional[int]) -> bool:
        """Whether this rank reaches host arena ``arena`` over the NIC: an arena of a generation node other than its
        own (its fabric path crosses that node's GPUs)."""
        if arena is None:
            return False
        node = int(self.arenas[int(arena)]["node"])
        return node != self.node and node in self.gen_nodes and self.cfg.gen_host_path == "nic"

    def _path(self, src_loc: int, arena: Optional[int] = None) -> str:
        if src_loc == self.loc:
            return "self"
        if src_loc in self.host_locs:
            if arena is not None and arena == self.own_arena:
                return "host_own"
            if self.host_locs[src_loc] == self.node:
                return "host_node"
            if arena is not None and self._via_nic(arena):
                return "nic_host_gen"
            return "host_gen_fabric" if self.host_locs[src_loc] in self.gen_nodes else "host_remote"
        x = self.locs.get(src_loc, {})
        return f"gpu_{x.get('role', '?')}_{'node' if x.get('node') == self.node else 'remote'}"

    def _copy_into(self, dst_store, plan: dict, nic: Optional[list] = None) -> int:
        """plan: {(src loc, arena or None): {lg: ([dst slots], [src slots])}} -> copies queued (copy engines), NIC
        reads started (handles appended to ``nic``); returns bytes."""
        nbytes = 0
        for (src_loc, arena), groups in plan.items():
            dst = {lg: np.concatenate(d) for lg, (d, s) in groups.items()}
            src = {lg: np.concatenate(s) for lg, (d, s) in groups.items()}
            if self._via_nic(arena):
                nic.append(self.be.nic_transfer("read", dst_store, dst, self.arenas[int(arena)], src))
            else:
                self.be.copy(dst_store, dst, self._store(src_loc, arena), src)
            for lg, d in dst.items():
                nbytes += int(d.size) * self.be.page_bytes(lg)
        return nbytes

    def _nic_poll(self, handles: list) -> tuple:
        """(handles still in flight, failures among the others)."""
        pending, failed = [], 0
        for h in handles:
            st = self.be.nic_state(h)
            if st == "ERR":
                failed += 1
            elif st != "DONE":
                pending.append(h)
        return pending, failed

    def _nic_drain(self, handles: list, timeout_s: float = 60.0) -> int:
        """Wait for NIC transfers to end (a failed landing's or move's pages are reused only after); failures."""
        failed = 0
        t0 = time.monotonic()
        while handles and time.monotonic() - t0 < timeout_s:
            handles, f = self._nic_poll(handles)
            failed += f
            if handles:
                time.sleep(0.001)
        if handles:
            self.counters["nic_drain_timeout"] += 1
            self._log("error", f"{len(handles)} NIC transfers still running after {timeout_s} s")
        return failed + len(handles)

    @staticmethod
    def _add(plan: dict, key: tuple, lg: int, dst: np.ndarray, src: np.ndarray) -> None:
        d, s = plan.setdefault(key, {}).setdefault(lg, ([], []))
        d.append(np.asarray(dst, np.int64))
        s.append(np.asarray(src, np.int64))

    def _add_src(self, plan, src_loc, lg, dst, src):
        """Split host sources by arena (global slot ids); GPU sources as they are."""
        if src_loc in self.host_locs:
            arena, slot = P.split_global_slot(src)
            for a in np.unique(arena):
                m = arena == a
                self._add(plan, (src_loc, int(a)), lg, dst[m], slot[m])
        else:
            self._add(plan, (src_loc, None), lg, dst, src)

    # ------------------------------------------------------------------------------ ctx: admission and landing
    def _job_admit(self, st: CtxReq) -> None:
        st.keys = P.chain_keys(st.tokens, self.tpb, st.k, st.salt)
        st.state = "asked"
        msg = {"t": P.ADMIT, "req": st.ref, "keys": st.keys}
        if st.prefetch:
            msg["prefetch"] = True
        self.ch.send(msg)
        self.counters["admits"] += 1

    def _job_ingress(self, ref: str, tokens: np.ndarray, prompt_len: int, target: str) -> None:
        m = {"t": P.PREFETCH, "req": ref, "to": target, "prompt_len": int(prompt_len),
             "tokens": np.ascontiguousarray(tokens[:prompt_len], np.int32).tobytes()}
        if target == self.cfg.name:
            self._on_prefetch(m)
        else:
            self.ch.send(m)

    def _on_prefetch(self, m: dict) -> None:
        """An early lookup for a request placed on this rank: admitted now; the executor binds it when it has the
        request (exec_admit), else it is given up after prefetch_timeout_s."""
        ref = str(m["req"])
        n = int(m["prompt_len"])
        k = (n - 1) // self.tpb
        if self.role != "ctx" or not self.ingress_on or self.default_scope is None or k <= 0:
            self.counters["prefetch_ignored"] += 1
            return
        tokens = np.frombuffer(m["tokens"], np.int32).copy()
        with self._cv:
            if ref in self._ctx_by_ref:
                self.counters["prefetch_late"] += 1  # the executor had it first
                return
            st = CtxReq(None, ref, tokens, n, k, self.default_scope, None, True, t0=time.monotonic(), prefetch=True)
            st.snap_lo = max(0, st.k - self.win_blocks)
            self._ctx_by_ref[ref] = st
            self._prefetch[ref] = st
        self.counters["prefetch_in"] += 1
        self._job_admit(st)

    def _job_prefetch_drop(self, st: CtxReq) -> None:
        """An early lookup no request took: its landing ends, its receive cache closes, the directory forgets it."""
        self.counters["prefetch_dropped"] += 1
        self.counters[f"prefetch_dropped_{st.state}"] += 1
        self._job_abandon(st)

    def _expire_prefetch(self, now: float) -> None:
        with self._cv:
            old = [st for st in self._prefetch.values() if now - st.t0 > self.prefetch_timeout_s]
            for st in old:
                del self._prefetch[st.ref]
        for st in old:
            self._job_prefetch_drop(st)

    def _set_ready(self, st: CtxReq, how: str) -> None:
        with self._cv:
            st.state = "ready"
            self._cv.notify_all()
        self.counters[f"ready_{how}"] += 1
        self.lat[f"admit_to_ready_{how}"].add((time.monotonic() - st.t0) * 1e3)

    def _on_plan(self, m: dict) -> None:
        st = self._ctx_by_ref.get(m["req"])
        q = int(m.get("q", 0))
        if st is None or st.state != "asked":
            if q > 0:
                self.ch.send({"t": P.LANDED, "req": m["req"], "ok": False})
            self.counters["plan_orphan"] += 1
            return
        self.lat["admit_rtt"].add((time.monotonic() - st.t0) * 1e3)
        if m.get("cancel"):
            # an early lookup the service refused (the request reached a rank first)
            with self._cv:
                if self._prefetch.get(st.ref) is st:
                    del self._prefetch[st.ref]
                    if self._ctx_by_ref.get(st.ref) is st:
                        del self._ctx_by_ref[st.ref]
                    self.counters["prefetch_cancelled"] += 1
                    return
            self._set_ready(st, "miss")
            return
        if q <= 0 or st.freed:
            if q > 0:
                self.ch.send({"t": P.LANDED, "req": st.ref, "ok": False})
            self._set_ready(st, "miss")
            return
        try:
            ok = self._start_landing(st, m)
        except Exception as exc:  # noqa: BLE001 - a landing that cannot start is a miss, never a stuck request
            self._log("error", f"landing of {st.ref} failed to start: {exc!r}")
            ok = False
        if not ok:
            self.counters["landing_start_failed"] += 1
            self._fail_landing(st)

    def _start_landing(self, st: CtxReq, m: dict) -> bool:
        be = self.be
        q = int(m["q"])
        t0 = time.perf_counter()
        # land the window from the snapshot's first block (its rewind tail included): the receive cache then holds it,
        # so this rank can resume anywhere in it and this request's own snapshot can take its tail from it
        # The local match is capped at the snapshot's first block, so the whole window tail is landed (and held) even
        # where this rank's tree has the chain: FA blocks the tree has are copied again and rebased at publish.
        snaps = [ld for ld in m["loads"] if ld["kind"] == "snap"]
        rewind, match_end = 0, q * self.tpb
        if snaps and self.win_lg is not None:
            first = int(snaps[0]["a"])
            rewind = max(0, self.tpb * (q - first) - self.be.window)
            match_end = min(match_end, first * self.tpb)
        rs = be.receive_alloc(st.scope, st.tokens[: q * self.tpb], q * self.tpb, rewind, match_end)
        self.lat["receive_alloc"].add((time.perf_counter() - t0) * 1e3)
        if rs is None:
            self.counters["receive_alloc_refused"] += 1
            return False
        st.rs = rs
        st.q = q
        lb = rs.local // self.tpb
        fb = rs.first_block
        plan: dict = {}
        covered_fa = np.zeros(q, bool)
        covered_fa[:lb] = True
        need_win = 0
        covered_win = 0
        bytes_by_path: Dict[str, int] = collections.Counter()
        check_pos, check_dst = [], []
        digests = {int(i): int(v) for i, v in (m.get("digests") or {}).items()}
        snap_digest = m.get("snap_digest")
        snap_dst = None
        for ld in m["loads"]:
            a, b, src_loc = int(ld["a"]), int(ld["b"]), int(ld["src"])
            slots = P.unpack(ld["slots"])
            if ld["kind"] == "fa":
                lo = max(a, lb)
                if lo >= b:
                    continue
                dst = rs.slots[self.fa_lg][lo - fb[self.fa_lg]: b - fb[self.fa_lg]]
                src = slots[lo - a: b - a]
                lg = self.fa_lg
                covered_fa[lo:b] = True
                for i in range(lo, b):
                    if i in digests:
                        check_pos.append(i)
                        check_dst.append(int(dst[i - lo]))
            else:
                if self.win_lg is None:
                    continue
                f = fb[self.win_lg]
                lo, hi = max(a, f), min(b, q)
                if lo >= hi:
                    continue
                dst = rs.slots[self.win_lg][lo - f: hi - f]
                src = slots[lo - a: hi - a]
                lg = self.win_lg
                covered_win = hi - lo
                snap_dst = (lo - a, dst)
            if (dst < 0).any() or (src < 0).any() or dst.size != src.size:
                self.counters["landing_bad_slots"] += 1
                be.receive_close(rs)
                st.rs = None
                return False
            if src_loc in self.host_locs:
                arena, _ = P.split_global_slot(src)
                for ar in np.unique(arena):
                    n = int((arena == ar).sum())
                    bytes_by_path[self._path(src_loc, int(ar))] += n * be.page_bytes(lg)
            else:
                bytes_by_path[self._path(src_loc)] += int(src.size) * be.page_bytes(lg)
            self._add_src(plan, src_loc, lg, dst, src)
        if self.win_lg is not None and q - fb[self.win_lg] > 0:
            need_win = q - fb[self.win_lg]
        if not covered_fa.all() or (self.win_lg is not None and covered_win < need_win):
            self.counters["landing_not_covered"] += 1
            be.receive_close(rs)
            st.rs = None
            return False
        be.receive_wait_ready(rs)
        nic: list = []
        if any(self._via_nic(ar) for _, ar in plan):
            # a NIC write into the receive slots starts on the CPU: the slots must be free of earlier work first
            ev = be.record()
            be.sync(ev)
            be.destroy(ev)
        try:
            self._copy_into(be.gpu_store(), plan, nic)
        except Exception:
            self._nic_drain(nic)
            be.sync(be.record())
            raise
        if nic:
            st.nic = nic  # the snapshot's share is copied once the NIC reads are in (_check_landings)
        else:
            self._snap_from_landing(st, rs, q)
        st.land_ev = be.record()
        st.land_t = time.monotonic()
        st.land_bytes = dict(bytes_by_path)
        st.landed = q
        st.land_check = (check_pos, check_dst, digests, snap_digest, snap_dst)
        with self._cv:
            st.state = "landing"
            self._cv.notify_all()
        self._landing.append(st)
        self.lat["landing_issue"].add((time.perf_counter() - t0) * 1e3)
        return True

    def _snap_from_landing(self, st: CtxReq, rs, q: int) -> None:
        """The landed window blocks that this request's own snapshot (at its prompt end) needs are copied into its
        snapshot page set now, from the receive slots, while they are certainly held: after the publish the receive
        cache may no longer hold the rewind tail (and a block the tree had is rebased onto the tree's page). The
        executor's chunk hook copies the rest."""
        if self.win_lg is None or st.k <= 0 or st.snap_failed:
            return
        f = rs.first_block.get(self.win_lg, q)
        lo, hi = max(st.snap_lo, f), min(q, st.k)
        if lo >= hi:
            return
        if st.snap_set is None:
            with self._cv:
                st.snap_set = self._snap_reserve.popleft() if self._snap_reserve else None
            if st.snap_set is None:
                self.counters["snap_no_reserve_landing"] += 1
                return
            st.snap_done = np.zeros(st.k - st.snap_lo, bool)
        src = np.asarray(rs.slots[self.win_lg][lo - f: hi - f], np.int64)
        dst = np.asarray(st.snap_set[1], np.int64)[lo - st.snap_lo: hi - st.snap_lo]
        store = self.be.gpu_store()
        self.be.copy(store, {self.win_lg: dst}, store, {self.win_lg: src})
        st.snap_done[lo - st.snap_lo: hi - st.snap_lo] = True
        self.counters["snap_copy_landed_blocks"] += hi - lo

    def _nic_failed_landing(self, st: CtxReq) -> None:
        self._log("error", f"NIC read of the landing of {st.ref} failed; the request recomputes")
        self.be.destroy(st.land_ev)
        st.land_ev = self.be.record()
        self._fail_landing(st)

    def _fail_landing(self, st: CtxReq) -> None:
        if st.nic:
            self._nic_drain(st.nic)
            st.nic = None
        if st.rs is not None:
            if st.land_ev is not None:
                self.be.sync(st.land_ev)
            self.be.receive_close(st.rs)
            st.rs = None
        st.landed = 0
        self.ch.send({"t": P.LANDED, "req": st.ref, "ok": False})
        self._set_ready(st, "failed")

    def _check_landings(self) -> None:
        if not self._landing:
            return
        keep = []
        for st in self._landing:
            if st.nic:
                st.nic, failed = self._nic_poll(st.nic)
                if failed:
                    self.counters["nic_read_failed"] += failed
                    st.nic_failed = True
                if st.nic:
                    keep.append(st)
                    continue
                st.nic = None
                if st.nic_failed:
                    self._nic_failed_landing(st)
                    continue
                # the NIC bytes are in: the snapshot's share of the landing is copied now, behind the copy engines'
                self._snap_from_landing(st, st.rs, st.q)
                self.be.destroy(st.land_ev)
                st.land_ev = self.be.record()
            if not self.be.done(st.land_ev):
                keep.append(st)
                continue
            ms = (time.monotonic() - st.land_t) * 1e3
            total = sum(st.land_bytes.values())
            for path, nb in st.land_bytes.items():
                self.lat[f"load_ms_{path}"].add(ms)
                self.counters[f"load_bytes_{path}"] += nb
            self.lat["load_ms"].add(ms)
            if ms > 0:
                self.lat["load_gibps"].add(total / 2**30 / (ms / 1e3))
            if not self._verify_landing(st):
                self.be.destroy(st.land_ev)
                st.land_ev = None
                self._fail_landing(st)
                continue
            t0 = time.perf_counter()
            self.be.receive_publish(st.rs, st.land_ev, self.cfg.publish_slice)
            self.lat["receive_publish"].add((time.perf_counter() - t0) * 1e3)
            if self.win_lg is not None:
                # read after the publish: a commit may have rebased a landed page onto the tree's copy of the block
                st.rs_win = (0, self.be.receive_slots(st.rs, self.win_lg, st.q))
            self.be.destroy(st.land_ev)
            st.land_ev = None
            self.ch.send({"t": P.LANDED, "req": st.ref, "ok": True})
            if self.cfg.trace:
                self._log("info", f"landed {st.ref}: prompt {st.prompt_len} tokens, resume {st.q * self.tpb}, local "
                                  f"{st.rs.local if st.rs is not None else 0}, {ms:.2f} ms, bytes by path "
                                  f"{ {k: v for k, v in st.land_bytes.items()} }, admit->ready "
                                  f"{(time.monotonic() - st.t0) * 1e3:.1f} ms")
            self.counters["landed_blocks"] += st.q
            self.counters["landed_tokens"] += st.q * self.tpb
            self._set_ready(st, "hit")
        self._landing = keep

    def _verify_landing(self, st: CtxReq) -> bool:
        pos, dst, digests, snap_digest, snap_dst = st.land_check
        st.land_check = None
        if not self.cfg.checksum:
            return True
        bad = 0
        if pos:
            got = self.be.checksum(self.be.gpu_store(), self.fa_lg, np.asarray(dst, np.int64))
            for i, g in zip(pos, got):
                if int(g) != digests[i]:
                    bad += 1
            self.counters["checksum_fa_blocks"] += len(pos)
        if snap_digest is not None and snap_dst is not None:
            off, dst = snap_dst
            want = P.unpack(snap_digest, np.uint64)[off: off + dst.size]
            got = self.be.checksum_all(self.be.gpu_store(), self.win_lg, dst)
            self.counters["checksum_snap_blocks"] += int(dst.size)
            nbad = int((np.asarray(got, np.uint64) != want).sum()) if want.size == dst.size else int(dst.size)
            if nbad:
                bad += nbad
                self.counters["checksum_snap_bad"] += nbad
        if bad:
            self.counters["checksum_bad"] += bad
            self._log("error", f"CHECKSUM MISMATCH on the landing of {st.ref}: {bad} of {len(pos)} sampled blocks "
                               f"(+ snapshot) differ from the writer's; the request recomputes")
            return False
        return True

    # ------------------------------------------------------------------------------ ctx: prefill end, free
    def _sampled(self, keys: bytes, lo: int, hi: int) -> List[int]:
        n = self.cfg.checksum
        if not n or not keys:
            return []
        first = np.frombuffer(keys, np.uint8)[::P.KEY_BYTES]
        idx = np.arange(lo, hi)
        return [int(i) for i in idx[first[lo:hi] % n == 0]]

    def _job_prefill(self, st: CtxReq, fa: np.ndarray, ev) -> None:
        be = self.be
        be.wait_event(ev)  # the forward and the snapshot copies come first on this thread's stream
        if st.rs is not None:
            t0 = time.perf_counter()
            be.receive_close(st.rs)  # (its window pages may have been a snapshot copy's source: ordered by `ev`)
            st.rs = None
            self.lat["receive_close"].add((time.perf_counter() - t0) * 1e3)
        msg = {"t": P.PREFILL, "req": st.ref, "k": st.k, "fa_slots": P.pack(fa)}
        self._expect_slots(st, fa)
        if st.snap_set is not None:
            tags, full = st.snap_set
            st.snap_set = None
            used = np.asarray(full, np.int64)[: st.k - st.snap_lo]
            rec = [tags, full, ev, used]  # a snapshot record: lent pages, their copy's event, the slots in use
            ev = None
            if st.snap_failed:
                self._snap_release.append(rec)
            else:
                st.snap = rec
                snap = {"q": st.k, "slots": P.pack(used)}
                if self.cfg.checksum:
                    snap["digests"] = P.pack(be.checksum_all(be.gpu_store(), self.win_lg, used), np.uint64)
                msg["snap"] = snap
        if self.cfg.checksum:
            pos = self._sampled(st.keys, st.landed, st.k)
            if pos:
                got = be.checksum(be.gpu_store(), self.fa_lg, fa[pos])
                msg["digests"] = {int(i): int(v) for i, v in zip(pos, got)}
        if ev is not None:
            be.destroy(ev)
        self.ch.send(msg)
        if self.cfg.trace:
            self._log("info", f"prefill {st.ref}: k {st.k} blocks, landed {st.landed}, snapshot "
                              f"{'yes' if 'snap' in msg else 'no'}, checksummed {len(msg.get('digests', {}))}")
        self.counters["prefills"] += 1
        self.counters["prefill_new_blocks"] += st.k - st.landed
        self.counters["snap_sent" if "snap" in msg else "snap_missing"] += 1

    def _on_ack(self, m: dict) -> None:
        if m.get("claim"):
            g = self._gen_by_ref.get(m["req"])
            if g is None:
                return
            g.tracked = self._mask(m, g.k)
            if g.hold is not None:
                self._apply_tracked(g.hold, g.tracked)
                self._gen_by_ref.pop(g.ref, None)
            return
        st = self._ctx_by_ref.get(m["req"])
        if st is None:
            return
        st.tracked = self._mask(m, st.k)
        st.snap_ok = bool(m.get("snap"))
        if st.snap is not None:
            rec = st.snap
            if st.snap_ok:
                for s in rec[3].tolist():
                    self._win_tags[int(s)] = rec
            else:
                self._snap_release.append(rec)
            st.snap = None
        if st.hold is not None:
            self._apply_tracked(st.hold, st.tracked)
            self._ctx_by_ref.pop(st.ref, None)

    @staticmethod
    def _mask(m: dict, k: int) -> np.ndarray:
        r = P.unpack(m.get("tracked"))
        mask = np.zeros(k, bool)
        end = min(int(m.get("fa_end", 0)), k)
        for a, b in zip(r[0::2], r[1::2]):
            mask[int(a):min(int(b), end)] = True
        return mask

    def _job_adopt_ctx(self, st: CtxReq, cache) -> None:
        be = self.be
        if st.snap_set is not None:  # freed before its last chunk: the lent pages go back to the reserve
            self._snap_release.append([st.snap_set[0], st.snap_set[1], None, None])
            st.snap_set = None
        h = self._new_hold(st.ref, "ctx", cache, st.k)
        st.hold = h
        self._apply_early(st, h)
        self.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": st.expect_gen})
        if st.tracked is not None:
            self._apply_tracked(h, st.tracked)
            self._ctx_by_ref.pop(st.ref, None)

    def _job_abandon(self, st: CtxReq) -> None:
        if st.nic:
            self._nic_drain(st.nic)
            st.nic = None
        if st.rs is not None:
            if st.land_ev is not None:
                self.be.sync(st.land_ev)
                self._landing = [x for x in self._landing if x is not st]
            self.be.receive_close(st.rs)
            st.rs = None
        self.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": False})
        if self._ctx_by_ref.get(st.ref) is st:
            del self._ctx_by_ref[st.ref]
        self.counters["abandoned"] += 1

    def _sweep(self, now: float) -> None:
        """Requests admitted here that never ran (cancelled while waiting) are abandoned after a while."""
        stale = []
        with self._cv:
            for rid, st in list(self._ctx.items()):
                if not st.prefill_sent and st.state == "ready" and now - st.t0 > self.cfg.abandon_s:
                    stale.append(st)
                    del self._ctx[rid]
        for st in stale:
            self._job_abandon(st)

    # ------------------------------------------------------------------------------ gen
    def _job_claim(self, g: GenReq) -> None:
        self._gen_by_ref[g.ref] = g
        self._expect_slots(g, g.fa)
        self.ch.send({"t": P.CLAIM, "req": g.ref, "slots": P.pack(g.fa)})
        self.counters["claims"] += 1

    def _job_adopt_gen(self, g: GenReq, cache) -> None:
        h = self._new_hold(g.ref, "gen", cache, g.k)
        g.hold = h
        self._apply_early(g, h)
        self.ch.send({"t": P.GEN_DONE, "req": g.ref})
        self.counters["gen_dones"] += 1
        if g.tracked is not None:
            self._apply_tracked(h, g.tracked)
            self._gen_by_ref.pop(g.ref, None)

    def _job_gen_abandon(self, g: GenReq) -> None:
        self._gen_by_ref.pop(g.ref, None)
        for s in g.fa.tolist():
            ent = self._pending_slots.get(int(s))
            if ent is not None and ent[0] is g:
                del self._pending_slots[int(s)]
        self.ch.send({"t": P.GEN_DONE, "req": g.ref})

    # ------------------------------------------------------------------------------ holds
    def _expect_slots(self, st, fa: np.ndarray) -> None:
        for i, s in enumerate(np.asarray(fa).tolist()):
            self._pending_slots[int(s)] = (st, i)

    def _apply_early(self, st, h: Hold) -> None:
        for i, s in enumerate(h.fa.tolist()):
            ent = self._pending_slots.get(int(s))
            if ent is not None and ent[0] is st:
                del self._pending_slots[int(s)]
        if st.early_drops:
            self._queue_release(h, np.asarray(sorted(st.early_drops), np.int64))
            st.early_drops = None

    def _new_hold(self, ref: str, role: str, cache, k: int) -> Hold:
        t0 = time.perf_counter()
        handle = self.be.hold(cache, k)
        self.lat["hold_create"].add((time.perf_counter() - t0) * 1e3)
        self._hid += 1
        fa = np.asarray(handle.fa_slots, np.int64)
        h = Hold(self._hid, ref, role, handle, fa, np.ones(fa.size, bool), time.monotonic())
        self._holds[h.hid] = h
        self._holds_by_ref[ref].append(h.hid)
        for i, s in enumerate(fa.tolist()):
            self._slot_holds[s].append((h.hid, i))
        self._held_blocks += fa.size
        self.counters["holds"] += 1
        if fa.size == 0:
            self._close_hold(h)
        return h

    def _apply_tracked(self, h: Hold, tracked: np.ndarray) -> None:
        """Let go at once of the pages the directory does not track (it would never drop them)."""
        n = min(h.fa.size, tracked.size)
        untracked = np.flatnonzero(~tracked[:n])
        if n < h.fa.size:
            untracked = np.concatenate([untracked, np.arange(n, h.fa.size)])
        if untracked.size:
            self.counters["hold_untracked_blocks"] += int(untracked.size)
            self._queue_release(h, untracked)

    def _queue_release(self, h: Hold, ordinals: np.ndarray) -> None:
        ordinals = ordinals[h.kept[ordinals]]
        if not ordinals.size:
            return
        h.kept[ordinals] = False
        for i in ordinals.tolist():
            lst = self._slot_holds.get(int(h.fa[i]))
            if lst is not None:
                try:
                    lst.remove((h.hid, i))
                except ValueError:
                    pass
                if not lst:
                    del self._slot_holds[int(h.fa[i])]
        self._to_release.append((h.hid, np.sort(ordinals)))

    def _release_some(self) -> None:
        budget = self.cfg.release_slice
        while self._to_release and budget > 0:
            hid, ords = self._to_release[0]
            h = self._holds.get(hid)
            if h is None:
                self._to_release.popleft()
                continue
            # one contiguous run of ordinals, at most `budget`
            brk = np.flatnonzero(np.diff(ords) != 1)
            end = int(brk[0]) + 1 if brk.size else ords.size
            end = min(end, budget)
            a, b = int(ords[0]), int(ords[end - 1]) + 1
            t0 = time.perf_counter()
            self.be.hold_release(h.handle, a, b)
            self.lat["release_call"].add((time.perf_counter() - t0) * 1e3)
            self._held_blocks -= b - a
            self.counters["released_blocks"] += b - a
            budget -= b - a
            rest = ords[end:]
            if rest.size:
                self._to_release[0] = (hid, rest)
            else:
                self._to_release.popleft()
            if not h.kept.any() and not any(x[0] == hid for x in self._to_release):
                self._close_hold(h)
        while self._snap_release and (self._snap_release[0][2] is None or self.be.done(self._snap_release[0][2])):
            tags, full, ev, _ = self._snap_release.popleft()
            if ev is not None:
                self.be.destroy(ev)
            if self.role == "ctx" and len(self._snap_reserve) < self.snap_reserve_target:
                with self._cv:
                    self._snap_reserve.append((tags, full))  # reused as is: no manager call
                self.counters["snap_recycled"] += 1
            else:
                self.be.release_window(tags)
                self.counters["snap_released"] += 1

    def _refill_reserve(self) -> None:
        t0 = time.perf_counter()
        got = self.be.borrow_window(self.win_blocks)
        self.lat["snap_borrow"].add((time.perf_counter() - t0) * 1e3)
        if got is None:
            self.counters["snap_borrow_refused"] += 1
            return False
        with self._cv:
            self._snap_reserve.append((got[0], np.asarray(got[1], np.int64)))
        return True

    def _close_hold(self, h: Hold) -> None:
        t0 = time.perf_counter()
        self.be.hold_close(h.handle)
        self.lat["hold_close"].add((time.perf_counter() - t0) * 1e3)
        self._holds.pop(h.hid, None)
        lst = self._holds_by_ref.get(h.ref)
        if lst is not None:
            if h.hid in lst:
                lst.remove(h.hid)
            if not lst:
                del self._holds_by_ref[h.ref]
        self.counters["holds_closed"] += 1
        self.lat["hold_life_s"].add((time.monotonic() - h.t0) * 1e3)

    # ------------------------------------------------------------------------------ orders
    def _on_orders(self, m: dict) -> None:
        ref = m.get("release_req")
        if ref is not None:
            for hid in list(self._holds_by_ref.get(ref, ())):
                h = self._holds[hid]
                self._queue_release(h, np.flatnonzero(h.kept))
            self._gen_by_ref.pop(ref, None)
            self.counters["release_req"] += 1
        for d in m.get("drops") or ():
            slots = P.unpack(d["slots"])
            if d["kind"] == "fa":
                self._drop_fa(slots)
            else:
                self._drop_snap(slots)
        for mv in m.get("moves") or ():
            self._start_move(mv)

    def _drop_fa(self, slots: np.ndarray) -> None:
        per: Dict[int, list] = collections.defaultdict(list)
        missing = 0
        for s in slots.tolist():
            lst = self._slot_holds.get(int(s))
            if not lst:
                ent = self._pending_slots.get(int(s))
                if ent is not None:
                    st, i = ent
                    if st.early_drops is None:
                        st.early_drops = set()
                    st.early_drops.add(i)
                    self.counters["drop_fa_early"] += 1
                else:
                    missing += 1
                continue
            for hid, i in list(lst):
                per[hid].append(i)
        if missing:
            self.counters["drop_fa_unknown_slots"] += missing
        for hid, ords in per.items():
            self._queue_release(self._holds[hid], np.asarray(ords, np.int64))
        self.counters["drop_fa_blocks"] += int(slots.size) - missing

    def _drop_snap(self, slots: np.ndarray) -> None:
        recs = {}
        for s in slots.tolist():
            rec = self._win_tags.pop(int(s), None)
            if rec is None:
                self.counters["drop_snap_unknown_slots"] += 1
                continue
            recs[id(rec)] = rec
        for rec in recs.values():
            self._snap_release.append(rec)
        self.counters["drop_snaps"] += len(recs)

    def _start_move(self, mv: dict) -> None:
        be = self.be
        src = P.unpack(mv["src_slots"])
        dst = P.unpack(mv["dst_slots"])
        lg = self.fa_lg if mv["kind"] == "fa" else self.win_lg
        nic: list = []
        ev = None
        try:
            if src.size != dst.size:
                raise ValueError(f"move {mv['id']}: {src.size} source and {dst.size} destination slots")
            if mv.get("op"):
                nbytes = self._host_move(mv, lg, src, dst, nic)
            else:
                nbytes = self._gpu_move(mv, lg, src, dst, nic)
                ev = be.record()
        except Exception as exc:  # noqa: BLE001 - a move that cannot run is given up; the source stays the home
            self._log("error", f"move {mv['id']} not started: {exc!r}")
            self.counters["move_failed"] += 1
            # nothing of it may still run when the service takes the destination slots back
            self.counters["nic_move_failed"] += self._nic_drain(nic) if nic else 0
            if not mv.get("op"):
                be.sync(be.record())
            self.ch.send({"t": P.DONE, "id": mv["id"], "ok": False})
            return
        self._moves.append([mv["id"], ev, time.monotonic(), nbytes, mv["reason"], nic, 0])
        self.counters[f"moves_{mv['reason']}"] += 1

    def _host_move(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list) -> int:
        """A move between two hosts' arenas over the NIC, this process's own arena on one side: "read" (own arena
        is the destination; the source may span several arenas of its node) or "write" (own arena is the source)."""
        op = mv["op"]
        mine, theirs = (dst, src) if op == "read" else (src, dst)
        own_loc = int(mv["dst"] if op == "read" else mv["src"])
        ma, ms = P.split_global_slot(mine)
        if self.own_arena is None or (ma != int(self.own_arena)).any():
            raise ValueError(f"move {mv['id']}: {op} side not in this process's arena {self.own_arena}")
        own_store = self._store(own_loc, int(self.own_arena))
        ta, ts = P.split_global_slot(theirs)
        nbytes = 0
        for a in np.unique(ta):
            m = ta == a
            nic.append(self.be.nic_transfer(op, own_store, {lg: ms[m]}, self.arenas[int(a)], {lg: ts[m]}))
            nb = int(m.sum()) * self.be.page_bytes(lg)
            nbytes += nb
            self.counters[f"move_bytes_nic_host_{op}"] += nb
        return nbytes

    def _gpu_move(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list) -> int:
        """A move of this GPU's held blocks or snapshot to host arenas: copy engines, or the NIC for a generation
        node's host other than this one's."""
        be = self.be
        if mv["kind"] == "fa":
            for s in src.tolist():
                if not self._slot_holds.get(int(s)):
                    raise ValueError(f"move {mv['id']}: FA slot {s} is not held here")
        else:
            for s in src.tolist():
                if int(s) not in self._win_tags:
                    raise ValueError(f"move {mv['id']}: window slot {s} is not a snapshot here")
        arena, slot = P.split_global_slot(dst)
        nbytes = 0
        for a in np.unique(arena):
            msk = arena == a
            nb = int(msk.sum()) * be.page_bytes(lg)
            if self._via_nic(int(a)):
                nic.append(be.nic_transfer("write", be.gpu_store(), {lg: src[msk]}, self.arenas[int(a)],
                                           {lg: slot[msk]}))
            else:
                store = self._store(int(mv["dst"]), int(a))
                be.copy(store, {lg: slot[msk]}, be.gpu_store(), {lg: src[msk]})
            nbytes += nb
            self.counters[f"move_bytes_{self._path(int(mv['dst']), int(a))}"] += nb
        return nbytes

    def _check_moves(self) -> None:
        if not self._moves:
            return
        keep = []
        for ent in self._moves:
            mid, ev, t0, nb, reason, nic, failed = ent
            if nic:
                ent[5], f = self._nic_poll(nic)
                ent[6] += f
                if ent[5]:
                    keep.append(ent)
                    continue
            if ev is not None and not self.be.done(ev):
                keep.append(ent)
                continue
            self.be.destroy(ev)
            ok = ent[6] == 0
            ms = (time.monotonic() - t0) * 1e3
            if ok:
                self.lat[f"move_ms_{reason}"].add(ms)
                self.counters[f"move_bytes_{reason}"] += nb
            else:
                self.counters["nic_move_failed"] += ent[6]
                self._log("error", f"move {mid}: {ent[6]} NIC transfers failed")
            self.ch.send({"t": P.DONE, "id": mid, "ok": ok})
        self._moves = keep

    # ------------------------------------------------------------------------------ stats
    def stats(self) -> dict:
        return {"counters": dict(self.counters), "lat": {k: v.summary() for k, v in self.lat.items()},
                "exec_ms": {k: v.summary() for k, v in self.exec_ms.items()}, "holds": len(self._holds),
                "held_blocks": self._held_blocks, "snapshots": len(self._win_tags) // max(1, self.win_blocks),
                "landing": len(self._landing), "moves": len(self._moves), "ctx_open": len(self._ctx),
                "gen_open": len(self._gen)}

    def stats_line(self) -> str:
        c = self.counters
        lat = self.lat
        ex = self.exec_ms

        def s(d, k):
            x = d[k].summary() if k in d else {"n": 0}
            return f"{x.get('p50', 0):.2f}/{x.get('p99', 0):.2f}/{x.get('max', 0):.2f}" if x["n"] else "-"

        paths = {k[len("load_bytes_"):]: v for k, v in c.items() if k.startswith("load_bytes_")}
        return (f"[atrium] {self.cfg.name} {self.role}: admits {c['admits']} hit {c['ready_hit']} miss "
                f"{c['ready_miss']} failed {c['ready_failed']} landed_tok {c['landed_tokens']} "
                f"load_ms {s(lat, 'load_ms')} GiB {({k: round(v / 2**30, 1) for k, v in paths.items()})} "
                f"exec_ms gate {s(ex, 'gate')} prefill {s(ex, 'prefill_end')} adopt {s(ex, 'adopt')} "
                f"recv {s(ex, 'received')} | holds {len(self._holds)} blocks {self._held_blocks} snaps "
                f"{len(self._win_tags) // max(1, self.win_blocks)} moves {c['moves_spill']}/{c['moves_demote']} "
                f"rel_call {s(lat, 'release_call')} drops {c['drop_fa_blocks']} unknown "
                f"{c['drop_fa_unknown_slots']} checksum {c['checksum_fa_blocks']}/{c['checksum_bad']} "
                f"errors {c['pump_error']} pumps/s {c['pumps'] / max(1e-9, time.monotonic() - self._t0):.1f} | "
                f"rtt {s(lat, 'admit_rtt')} alloc {s(lat, 'receive_alloc')} issue {s(lat, 'landing_issue')} "
                f"publish {s(lat, 'receive_publish')} ready_hit {s(lat, 'admit_to_ready_hit')} ready_miss "
                f"{s(lat, 'admit_to_ready_miss')} chunk {s(ex, 'chunk')} borrow {s(lat, 'snap_borrow')} | "
                f"counters {dict(sorted((k, v) for k, v in c.items() if v))}")

    def _log(self, level: str, msg: str) -> None:
        log = self.cfg.log
        if log is None:
            if level in ("error", "warning") or os.environ.get("TRTLLM_ATRIUM_DEBUG") == "1":
                print(f"[atrium] {self.cfg.name} {level}: {msg}", flush=True)
            return
        getattr(log, level if level != "warning" else "warning")(f"[atrium] {self.cfg.name}: {msg}")
