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
"""atrium's engine side against the real atrium core, without a GPU: the directory service in process, every rank's
pool logic (``AtriumRank``) over a fake KV cache manager whose pages carry token-derived patterns.

Each scenario checks, after every step:
- every page a request reads after a landing holds the pattern of its own tokens (no stale, misplaced or shifted page);
- the directory's view equals the engine's: the FA pages atrium holds on each GPU are exactly the slots of the
  directory's copies there, snapshots likewise, host slots in use are exactly the host copies' (no leak, no early free);
- every copy the directory knows holds the bytes of its blocks;
- the core's own invariants (``Directory.check``).

Developer test (CPU, needs the atrium core on PYTHONPATH: ATRIUM_CORE or ../atrium next to the worktree).
"""

import collections
import os
import random
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
CORE = os.environ.get("ATRIUM_CORE", os.path.join(os.path.dirname(ROOT), "atrium"))
sys.path.insert(0, CORE)
sys.path.insert(0, HERE)
ATRIUM_PKG = os.path.join(ROOT, "tensorrt_llm", "_torch", "pyexecutor")


def _load():
    """Import the atrium package without importing tensorrt_llm (and torch)."""
    import importlib.util

    name = "atrium_pkg"
    if name in sys.modules:
        return sys.modules[name]
    pkg = os.path.join(ATRIUM_PKG, "atrium")
    spec = importlib.util.spec_from_file_location(name, os.path.join(pkg, "__init__.py"),
                                                  submodule_search_locations=[pkg])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pytest.importorskip("atrium.core.directory")
pytest.importorskip("msgpack")
A = _load()
from atrium_pkg import protocol as P  # noqa: E402
from atrium_pkg.client import LoopbackHub  # noqa: E402
from atrium_pkg.rank import AtriumRank, RankConfig  # noqa: E402
from atrium_pkg.service import AtriumService, ExtentAllocator  # noqa: E402
from fake_kvcm import FA, TPB, WIN, FakeBackend, FakeKvcm, World, pattern, POOLS  # noqa: E402

REWIND = 8  # tokens: window blocks = ceil((8 - 1 + 8) / 4) = 4, as the core's ceil((8 + 8) / 4)


class Deployment:
    def __init__(self, ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots=None, arena_slots=None, checksum=1,
                 delay=1, watermarks=None, free_report_s=1.0, nic=True, host_moves=True, gen_arena_slots=None,
                 gen_host_path="nic"):
        gpu_slots = gpu_slots or {FA: 400, WIN: 200}
        arena_slots = arena_slots or {FA: 400, WIN: 120}
        self.world = World()
        ranks = []
        for n in range(ctx_nodes + gen_nodes):
            role = "ctx" if n < ctx_nodes else "gen"
            for d in range(per_node):
                ranks.append((role, f"node{n}", d))
        self.svc = AtriumService(len(ranks), rewind_tokens=REWIND, watermarks=watermarks, host_moves=host_moves)
        self.hub = LoopbackHub(self.svc)
        self.ranks = {}
        for role, host, d in ranks:
            name = f"{role}-{host}-{d}"
            kv = FakeKvcm(self.world, name, gpu_slots)
            ar = gen_arena_slots if role == "gen" and gen_arena_slots is not None else arena_slots
            be = FakeBackend(kv, REWIND, ar, delay=delay, nic=nic)
            r = AtriumRank(be, self.hub.channel(name), RankConfig(role, name, host, d, checksum=checksum,
                                                                    release_slice=3, log_s=1e9,
                                                                    free_report_s=free_report_s,
                                                                    gen_host_path=gen_host_path))
            r.snap_reserve_target = 2
            self.ranks[name] = r
        for r in self.ranks.values():
            r.hello()
        self.pump()
        assert all(r.ready for r in self.ranks.values())
        self.tokens_of_key = {}
        self.rid = 0
        self.verified_pages = 0

    def ctx(self, i):
        return [r for r in self.ranks.values() if r.role == "ctx"][i]

    def gen(self, i):
        return [r for r in self.ranks.values() if r.role == "gen"][i]

    def pump(self, rounds=200):
        for _ in range(rounds):
            for r in self.ranks.values():
                r.pump(0)
            if not any(r.busy() or r.ch.inbox for r in self.ranks.values()):
                break
        for r in self.ranks.values():
            assert r.counters["pump_error"] == 0, r.counters
            assert r.counters["checksum_bad"] == 0, r.counters
        bad = {k: v for k, v in self.svc.counters.items()
               if v and (k.endswith("without_slots") or k in ("handler_error", "load_from_gen_refused"))}
        assert not bad, bad

    # ------------------------------------------------------------------------------------------- one request
    def remember(self, tokens):
        k = (len(tokens) - 1) // TPB
        blob = P.chain_keys(tokens, TPB, k)
        for i, key in enumerate(P.key_list(blob)):
            self.tokens_of_key[key] = (tokens, i)

    def ctx_request(self, rank, tokens, chunk=12, expect_gen=False, ref=None):
        self.rid += 1
        rid, ref = self.rid, (ref or f"r{self.rid}")
        tokens = np.asarray(tokens, np.int64)
        self.remember(tokens)
        Pn = len(tokens)
        rank.exec_admit(rid, ref, tokens, Pn, None, None, expect_gen)
        for _ in range(100):
            if not rank.exec_pending([rid]):
                break
            self.pump(5)
        assert not rank.exec_pending([rid])
        kv = rank.be.k
        c = kv.new_cache(tokens, Pn - 1)
        m = len(c.fa)
        self.verify_cache(kv, c, tokens, m)
        pos = m * TPB
        while pos < Pn:
            end = min(Pn, pos + chunk)
            kv.grow(c, -(-end // TPB))
            kv.write_pattern(c, pos // TPB, -(-end // TPB))
            rank.exec_chunk(rid, c, end, end == Pn)
            kv.commit(c, end)
            pos = end
        rank.exec_prefill_end(rid, c)
        self.pump()
        return rid, ref, c, m

    def ctx_free(self, rank, rid, c):
        if not rank.exec_adopt(rid, c):
            rank.be.k.close(c)
        self.pump()

    def handoff(self, rank_ctx, c, gen_rank, ref, tokens):
        """The transceiver: the gen allocates the prompt and receives FA + the live window from the ctx's pages."""
        self.rid += 1
        rid = self.rid
        kv = gen_rank.be.k
        Pn = len(tokens)
        g = kv.new_cache(np.asarray(tokens, np.int64), None)
        kv.grow(g, -(-Pn // TPB), history=Pn)
        src, dst = ("gpu", rank_ctx.be.k.name), ("gpu", kv.name)
        for j in range(len(g.fa)):
            for lg, a, b in ((FA, c.fa, g.fa), (WIN, c.win, g.win)):
                if b[j] >= 0:
                    assert a[j] >= 0, "the ctx lost a page the gen needs"
                    for p in range(POOLS[lg]):
                        self.world.mem[dst][lg][p][b[j]] = self.world.mem[src][lg][p][a[j]]
        gen_rank.exec_received(rid, ref, g, Pn)
        self.pump()
        return rid, g

    def gen_end(self, gen_rank, rid, g, extra_blocks=2):
        kv = gen_rank.be.k
        kv.grow(g, len(g.fa) + extra_blocks)
        if not gen_rank.exec_adopt(rid, g):
            kv.close(g)
        self.pump()

    # ------------------------------------------------------------------------------------------- checks
    def verify_cache(self, kv, c, tokens, m):
        mem = self.world.mem[("gpu", kv.name)]
        for j in range(m):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                for p in range(POOLS[lg]):
                    assert np.array_equal(mem[lg][p][s], pattern(tokens, j, lg, p)), \
                        f"{kv.name}: block {j} lg {lg} pool {p} slot {s} holds wrong bytes"
                    self.verified_pages += 1

    def check(self):
        core = self.svc.core
        core.check()
        by_loc = {p.loc_id: p for p in self.svc.parts.values()}
        fa_at = collections.defaultdict(set)
        snap_at = collections.defaultdict(set)
        host_fa, host_win = set(), set()
        for run in set(core.index.values()):
            for c in run.ext:
                if c.slots is None:
                    # a running request's working copy before its prefill report: not readable by anyone
                    assert c.pins > 0 and not c.leases and not c.moving, f"copy {c} without slots"
                    continue
                for i, s in enumerate(c.slots):
                    pos = c.a + i
                    if s < 0:
                        # a running request's working copy before its prefill report: not readable by anyone
                        assert c.pins > 0 and not c.leases and not c.moving, f"unreported slot in {c}"
                        continue
                    key = run.keys[pos - run.pos0]
                    tokens, ki = self.tokens_of_key[key]
                    assert ki == pos
                    if c.loc.loc.kind == "host":
                        host_fa.add(s)
                        ar, sl = P.split_global_slot(s)
                        store = ("host", self.svc.arenas[int(ar)].owner.name)
                    else:
                        fa_at[c.loc.loc.id].add(s)
                        store, sl = ("gpu", by_loc[c.loc.loc.id].name), s
                    if c.moving == 0:
                        got = self.world.mem[store][FA][0][int(sl)]
                        assert np.array_equal(got, pattern(tokens, pos, FA, 0)), f"copy {c} block {pos} wrong bytes"
            for q, sn in run.snaps.items():
                assert sn.slots is not None
                lo = q - len(sn.slots)
                key = run.keys[q - 1 - run.pos0]
                tokens, ki = self.tokens_of_key[key]
                for i, s in enumerate(sn.slots):
                    if sn.loc.loc.kind == "host":
                        host_win.add(s)
                        ar, sl = P.split_global_slot(s)
                        store = ("host", self.svc.arenas[int(ar)].owner.name)
                    else:
                        snap_at[sn.loc.loc.id].add(s)
                        store, sl = ("gpu", by_loc[sn.loc.loc.id].name), s
                    for p in range(POOLS[WIN]):
                        assert np.array_equal(self.world.mem[store][WIN][p][int(sl)],
                                              pattern(tokens, lo + i, WIN, p)), f"snapshot {sn} block {lo + i} wrong"
        for r in self.ranks.values():
            held = set()
            for h in r._holds.values():
                held |= {int(s) for s, k in zip(h.fa, h.kept) if k}
            # held pages are all tracked; tracked pages are held, or still a running request's own pages
            pending = set(r._pending_slots)
            assert held <= fa_at[r.loc], (r.cfg.name, "held, untracked", sorted(held - fa_at[r.loc])[:10])
            assert fa_at[r.loc] <= held | pending, (r.cfg.name, "tracked, not held",
                                                    sorted(fa_at[r.loc] - held - pending)[:10])
            assert set(r._win_tags) == snap_at[r.loc], (r.cfg.name, sorted(set(r._win_tags) ^ snap_at[r.loc])[:10])
        # host slots in use = host copies (+ destinations of moves in flight)
        inflight_fa, inflight_win = set(), set()
        for mv, dst, _ in self.svc.moves.values():
            (inflight_fa if mv.kind == "fa" else inflight_win).update(int(x) for x in dst)
        for ar in self.svc.arenas:
            for lg, used in ((FA, host_fa | inflight_fa), (WIN, host_win | inflight_win)):
                mine = {int(s) & P.ARENA_MASK for s in used if (int(s) >> P.ARENA_SHIFT) == ar.idx}
                al = ar.alloc[lg]
                assert al.free + len(mine) == al.num_slots, (ar.idx, lg, al.free, len(mine))


def toks(seed, n):
    return list(np.random.default_rng(seed).integers(1, 50, n))


# ----------------------------------------------------------------------------------------------- unit pieces
def test_chain_keys_prefix_and_salt():
    t = np.random.default_rng(0).integers(0, 1000, 400)
    a = P.key_list(P.chain_keys(t, 4, 100))
    assert a[:30] == P.key_list(P.chain_keys(t[:123], 4, 30))
    t2 = t.copy()
    t2[50] += 1
    b = P.key_list(P.chain_keys(t2, 4, 100))
    assert a[:12] == b[:12] and all(x != y for x, y in zip(a[12:], b[12:]))
    assert all(x != y for x, y in zip(a, P.key_list(P.chain_keys(t, 4, 100, salt=b"s"))))
    assert len(set(a)) == 100


def test_extent_allocator():
    al = ExtentAllocator(20)
    x = al.alloc(5)
    assert list(x) == [19, 18, 17, 16, 15]
    y = al.alloc(15)
    assert al.alloc(1) is None and al.free == 0
    al.release(x)
    al.release(y[:3])
    assert al.free == 8
    with pytest.raises(ValueError):
        al.release(x[:1])
    z = al.alloc(8)
    assert sorted(z.tolist()) == sorted(x.tolist() + y[:3].tolist())


# ----------------------------------------------------------------------------------------------- flows
def test_ctx_only_pull_from_peer_rank():
    """Rung-2 analogue: a request on ctx rank 0, then one sharing its prefix on rank 1 pulls it (no recompute)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(1, 61)
    rid, ref, c, m = d.ctx_request(r0, base)
    assert m == 0
    d.ctx_free(r0, rid, c)
    d.check()
    second = base + toks(2, 23)
    rid2, ref2, c2, m2 = d.ctx_request(r1, second)
    assert m2 == (len(base) - 1) // TPB, "the second request must resume at the first one's end"
    assert r1.counters["ready_hit"] == 1 and r1.counters["landed_blocks"] == m2
    assert r1.counters["checksum_fa_blocks"] > 0 and r1.counters["checksum_snap_blocks"] > 0
    d.ctx_free(r1, rid2, c2)
    d.check()
    # a third request on rank 0 resumes at the second one's end, pulling the new part from rank 1 and the older
    # part from its own held pages
    third = second + toks(3, 9)
    rid3, _, c3, m3 = d.ctx_request(r0, third)
    assert m3 == (len(second) - 1) // TPB
    d.ctx_free(r0, rid3, c3)
    d.check()
    assert d.verified_pages > 0


def test_rewind_resume():
    """A continuation that leaves the chain inside the rewind tail still resumes (window landed from the tail)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(5, 81)
    rid, _, c, _ = d.ctx_request(r0, base)
    d.ctx_free(r0, rid, c)
    k = (len(base) - 1) // TPB
    fork = base[: (k - 1) * TPB + 1] + toks(6, 20)  # diverges one block before the end
    rid2, _, c2, m2 = d.ctx_request(r1, fork)
    assert m2 == k - 1
    d.ctx_free(r1, rid2, c2)
    d.check()
    assert r1.counters["snap_incomplete"] == 0 and r1.counters["snap_sent"] == 1
    # the same prompt again on the first rank: a full resume, the snapshot taken from the landed tail
    rid3, _, c3, m3 = d.ctx_request(r0, base)
    assert m3 == k
    d.ctx_free(r0, rid3, c3)
    d.check()
    assert r0.counters["snap_incomplete"] == 0


def test_multi_turn_ctx_gen_host():
    """Rung-3 analogue: turns alternate ctx ranks; each turn's prefix comes back from the gen node's host."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    conv = toks(10, 41)
    g = d.gen(0)
    prev_k = 0
    for turn in range(5):
        rc = d.ctx(turn % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        assert m == prev_k, (turn, m, prev_k)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.check()
        d.gen_end(g, grid, gc)
        d.check()
        prev_k = (len(conv) - 1) // TPB
        conv = conv + toks(100 + turn, 7) + toks(200 + turn, 11)  # assistant text + next user message
    host_path = sum(v for r in (d.ctx(0), d.ctx(1)) for k, v in r.counters.items() if k == "load_bytes_nic_host_gen")
    assert host_path > 0, "the gen node's host is read over the NIC"
    assert d.world.fabric_gen_host == 0, "no copy engine touched the gen node's host from another node"
    assert g.counters["moves_spill"] >= 4
    assert not g._holds, "the gen keeps nothing after its spills landed"


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_world_under_pressure(seed):
    """Many conversations, forks, random interleavings, small memories (demotions, drops)."""
    rng = random.Random(seed)
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120},
                   arena_slots={FA: 90, WIN: 40}, delay=rng.choice([0, 1, 3]))
    convs = [toks(1000 * seed + i, rng.randint(9, 40)) for i in range(6)]
    for step in range(40):
        i = rng.randrange(len(convs))
        conv = convs[i]
        rc = d.ctx(rng.randrange(2))
        g = d.gen(rng.randrange(2))
        rid, ref, c, m = d.ctx_request(rc, conv, chunk=rng.choice([4, 8, 13, 100]), expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        if rng.random() < 0.5:
            d.ctx_free(rc, rid, c)
            d.gen_end(g, grid, gc)
        else:
            d.gen_end(g, grid, gc)
            d.ctx_free(rc, rid, c)
        for _ in range(rng.randint(0, 3)):
            for r in d.ranks.values():
                d.hub.deliver([(r.cfg.name, m)] if False else [])
            d.hub.tick()
            d.pump()
        d.check()
        if rng.random() < 0.2:  # a fork of this conversation
            cut = rng.randint(1, max(1, len(conv) - 1))
            convs.append(conv[:cut] + toks(rng.randrange(10**6), rng.randint(3, 12)))
        convs[i] = conv + toks(rng.randrange(10**6), rng.randint(1, 15))
        if len(convs[i]) > 120:
            convs[i] = toks(rng.randrange(10**6), 10)
    hits = sum(r.counters["ready_hit"] for r in d.ranks.values())
    assert hits > 0
    assert d.verified_pages > 0


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_concurrent_requests_tight_memory(seed):
    """Several requests in flight at once on every rank, memories small enough that the directory demotes ctx
    snapshots and at-rest chains to hosts and drops the lowest-value units; free bytes reported on every pump."""
    rng = random.Random(100 + seed)
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 140, WIN: 70},
                   arena_slots={FA: 50, WIN: 24}, delay=rng.choice([0, 2]), free_report_s=0.0,
                   watermarks={"ctx": (0.25, 0.35), "gen": (0.15, 0.25), "none": (0.05, 0.1)})
    convs = [toks(7000 * seed + i, rng.randint(9, 50)) for i in range(10)]
    live = []  # (stage, data)
    done = 0
    for step in range(160):
        if len(live) < 4 and rng.random() < 0.6:
            i = rng.randrange(len(convs))
            if any(x[1]["i"] == i for x in live):
                continue
            conv = convs[i]
            rc = d.ctx(rng.randrange(2))
            try:
                rid, ref, c, m = d.ctx_request(rc, conv, chunk=rng.choice([4, 8, 100]), expect_gen=True)
            except MemoryError:
                d.hub.tick()
                d.pump()
                continue
            live.append(["ctx", {"i": i, "rc": rc, "rid": rid, "ref": ref, "c": c, "conv": conv}])
        elif live:
            j = rng.randrange(len(live))
            stage, x = live[j]
            try:
                if stage == "ctx":
                    g = d.gen(rng.randrange(2))
                    x["g"] = g
                    x["grid"], x["gc"] = d.handoff(x["rc"], x["c"], g, x["ref"], x["conv"])
                    live[j][0] = "both"
                elif stage == "both":
                    if rng.random() < 0.5:
                        d.ctx_free(x["rc"], x["rid"], x["c"])
                        live[j][0] = "gen"
                    else:
                        d.gen_end(x["g"], x["grid"], x["gc"])
                        live[j][0] = "ctxonly"
                elif stage == "gen":
                    d.gen_end(x["g"], x["grid"], x["gc"])
                    live.pop(j)
                    done += 1
                elif stage == "ctxonly":
                    d.ctx_free(x["rc"], x["rid"], x["c"])
                    live.pop(j)
                    done += 1
            except MemoryError:
                pass
            if stage in ("gen", "ctxonly"):
                i = x["i"]
                convs[i] = x["conv"] + toks(rng.randrange(10**6), rng.randint(2, 20))
                if len(convs[i]) > 150:
                    convs[i] = toks(rng.randrange(10**6), 12)
        d.hub.tick()
        d.pump()
        d.check()
    assert done > 10
    svc = d.svc.counters
    moved = svc["move_demote_done"] + svc["move_spill_done"]
    assert moved > 0
    dropped = sum(v for k, v in d.svc.core.counters.items() if k.startswith("drop_capacity"))
    assert dropped > 0 or svc["move_demote_done"] > 0


def test_scheduler_gate_hides_landing_requests(monkeypatch):
    """hooks.gate: an unseen first chunk is admitted and hidden until its lookup is answered (a miss is schedulable
    in the same pass after the bounded wait), a hit stays hidden until its prefix landed; other requests pass."""
    from atrium_pkg import hooks

    monkeypatch.setattr(hooks, "_scope", lambda kvcm, req: None)
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0, r1 = d.ctx(0), d.ctx(1)
    base = toks(77, 61)
    rid, _, c, _ = d.ctx_request(r0, base)
    d.ctx_free(r0, rid, c)

    class Req:
        def __init__(self, rid, tokens, state=0, first=True):
            self.py_request_id, self.state_value, self.is_first_context_chunk = rid, state, first
            self.tokens = np.asarray(tokens, np.int32)
            self.prompt_len = len(tokens)
            self.lora_task_id = None
            self.cache_salt = None
            self.py_disaggregated_params = None
            self.is_context_only_request = False

        def get_tokens_view(self, beam):
            return self.tokens

    class Sched:
        class kv_cache_manager:
            kv_cache_map = {}

    hit = Req(9001, base + toks(78, 9))
    miss = Req(9002, toks(79, 30))
    running = Req(9003, toks(80, 30), state=5)
    reqs = [hit, miss, running]
    r1.admit_wait_s = 0.0
    out = hooks.gate(r1, Sched, reqs, 0)
    assert out == [running]  # both lookups unanswered, no wait
    d.pump()
    out = hooks.gate(r1, Sched, reqs, 0)
    assert miss in out and running in out
    for _ in range(20):
        if hit in hooks.gate(r1, Sched, reqs, 0):
            break
        d.pump(1)
    assert hit in hooks.gate(r1, Sched, reqs, 0)
    assert r1.counters["ready_hit"] == 1 and r1.counters["ready_miss"] == 1


def test_unanswered_lookup_times_out_to_a_miss():
    """A lookup the service never answers (service gone) stops holding the request after admit_timeout_s; a late
    answer is refused (its lease released)."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2)
    r0 = d.ctx(0)
    r0.admit_timeout_s = 0.0
    saved = r0.ch.send
    r0.ch.send = lambda m: None  # the service never hears it
    r0.exec_admit(5001, "lost", np.asarray(toks(91, 50), np.int32), 50, None, None, False)
    r0.pump(0)
    assert not r0.exec_pending([5001])
    assert r0.counters["admit_timeout"] == 1
    r0.ch.send = saved


def _host_world(**kw):
    """2 ctx nodes + 1 gen node, one rank each; the gen node's host holds 12 FA blocks, the ctx hosts plenty."""
    return Deployment(ctx_nodes=2, gen_nodes=1, per_node=1, gen_arena_slots={FA: 12, WIN: 8},
                      arena_slots={FA: 300, WIN: 60}, **kw)


def _fill_gen_host(d, n_convs=6):
    """Conversations served ctx -> gen; each decode end spills its prompt to the (small) gen host."""
    g = d.gen(0)
    convs = [toks(500 + i, 23) for i in range(n_convs)]
    for i, conv in enumerate(convs):
        rc = d.ctx(i % 2)
        rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
        grid, gc = d.handoff(rc, c, g, ref, conv)
        d.ctx_free(rc, rid, c)
        d.gen_end(g, grid, gc)
        d.hub.tick()
        d.pump()
        d.check()
    return convs


def test_full_host_moves_to_host_with_room():
    """A full host (the gen node's) makes room by moving units to another node's host over the NIC, not by
    dropping them; the moved chains still serve follow-up turns."""
    d = _host_world()
    convs = _fill_gen_host(d)
    svc, core = d.svc.counters, d.svc.core.counters
    assert d.svc.host_moves_on
    assert svc["move_host_read_sent"] + svc["move_host_write_sent"] > 0, dict(svc)
    assert svc["move_demote_done"] > 0
    dropped = sum(v for k, v in core.items() if k.startswith("drop_capacity"))
    assert dropped == 0, dict(core)
    assert d.world.nic_bytes["read"] + d.world.nic_bytes["write"] > 0
    assert d.world.fabric_gen_host == 0
    # every conversation resumes at its end, from wherever its blocks are now
    for i, conv in enumerate(convs):
        rc = d.ctx((i + 1) % 2)
        nxt = conv + toks(900 + i, 5)
        rid, ref, c, m = d.ctx_request(rc, nxt)
        assert m == (len(conv) - 1) // TPB, (i, m)
        d.ctx_free(rc, rid, c)
        d.check()


def test_full_host_drops_without_host_moves():
    """The same world without host -> host moves (no NIC): the full host drops (the earlier behaviour)."""
    d = _host_world(nic=False)
    _fill_gen_host(d)
    assert not d.svc.host_moves_on
    dropped = sum(v for k, v in d.svc.core.counters.items() if k.startswith("drop_capacity"))
    assert dropped > 0
    assert d.svc.counters["move_host_read_sent"] == 0


@pytest.mark.parametrize("how", ["start", "config"])
def test_gen_host_over_fabric_when_asked(how):
    """gen_host_path="fabric" (A/B arm; at start or by an operator's config message to the service): the ctx reads
    the gen node's host with its copy engines; switched back to "nic", over the NIC again."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_host_path="fabric" if how == "start" else "nic")
    if how == "config":
        d.hub.deliver(d.svc.handle("operator", {"t": "config", "gen_host_path": "fabric"}, 0.0))
        d.pump()
        assert d.ctx(0).cfg.gen_host_path == "fabric"
    conv = toks(77, 30)
    for turn in range(2):
        rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)
        grid, gc = d.handoff(d.ctx(0), c, d.gen(0), ref, conv)
        d.ctx_free(d.ctx(0), rid, c)
        d.gen_end(d.gen(0), grid, gc)
        d.check()
        if turn == 0:
            assert m == 0
            conv = conv + toks(78, 4)
        else:
            assert m == 7
    assert d.world.fabric_gen_host > 0 and d.world.nic_bytes["read"] == 0
    d.hub.deliver(d.svc.handle("operator", {"t": "config", "gen_host_path": "nic"}, 0.0))
    d.pump()
    rid, ref, c, m = d.ctx_request(d.ctx(0), conv + toks(79, 4))
    assert m == (len(conv) - 1) // TPB and d.world.nic_bytes["read"] > 0
    d.ctx_free(d.ctx(0), rid, c)
    d.check()


def _ingress_world():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    names = [d.ctx(0).cfg.name, d.ctx(1).cfg.name]
    for r in (d.ctx(0), d.ctx(1)):
        r.adp_names = names
        r.default_scope = "default"
    conv = toks(4242, 41)
    rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)
    grid, gc = d.handoff(d.ctx(0), c, d.gen(0), ref, conv)
    d.ctx_free(d.ctx(0), rid, c)
    d.gen_end(d.gen(0), grid, gc)
    d.check()
    return d, conv + toks(4343, 9)


def test_ingress_prefetch_lands_before_the_request_arrives():
    """The ingress (rank 0) names rank 1 for a follow-up turn: rank 1 admits and lands it at once; when its executor
    fetches the request, it is schedulable on that pass (no lookup, no landing left)."""
    d, nxt = _ingress_world()
    r0, r1 = d.ctx(0), d.ctx(1)
    r0.exec_ingress("turn2", np.asarray(nxt, np.int32), len(nxt), r1.cfg.name)
    d.pump()
    assert r1.counters["prefetch_in"] == 1 and r1.counters["ready_hit"] == 1
    rid, ref, c, m = d.ctx_request(r1, nxt, expect_gen=True, ref="turn2")
    assert m == 10 and r1.counters["prefetch_bound_ready"] == 1, dict(r1.counters)
    assert d.svc.counters["prefetch_admits"] == 1 and d.svc.counters["admits"] == 2
    d.ctx_free(r1, rid, c)
    d.check()


def test_ingress_prefetch_placed_elsewhere_is_given_up():
    """Placed on rank 0 after all: rank 0 admits it as usual (the early one on rank 1 becomes an orphan, still
    holding its lease); rank 1 gives it up after its timeout; nothing leaks."""
    d, nxt = _ingress_world()
    r0, r1 = d.ctx(0), d.ctx(1)
    r0.exec_ingress("turn2", np.asarray(nxt, np.int32), len(nxt), r1.cfg.name)
    d.pump()
    rid, ref, c, m = d.ctx_request(r0, nxt, expect_gen=True, ref="turn2")
    assert m == 10 and d.svc.counters["orphaned"] == 1
    assert len(d.svc.orphans) == 1
    r1._expire_prefetch(time.monotonic() + 3600)
    d.pump()
    assert r1.counters["prefetch_dropped"] == 1 and not d.svc.orphans
    assert all(not k.startswith("turn2@") for k in d.svc.core.reqs)
    grid, gc = d.handoff(r0, c, d.gen(0), ref, nxt)
    d.ctx_free(r0, rid, c)
    d.gen_end(d.gen(0), grid, gc)
    d.check()
    assert not d.svc.core.reqs and not d.svc.reqs


def test_ingress_prefetch_after_the_request_is_refused():
    """The request reached a rank before its early lookup reached the service: the early one is refused."""
    d, nxt = _ingress_world()
    r0, r1 = d.ctx(0), d.ctx(1)
    rid, ref, c, m = d.ctx_request(r0, nxt, expect_gen=True, ref="turn2")
    r0.exec_ingress("turn2", np.asarray(nxt, np.int32), len(nxt), r1.cfg.name)
    d.pump()
    assert d.svc.counters["prefetch_refused"] == 1 and r1.counters["prefetch_cancelled"] == 1
    assert not r1._prefetch and "turn2" not in r1._ctx_by_ref
    d.ctx_free(r0, rid, c)
    d.check()
