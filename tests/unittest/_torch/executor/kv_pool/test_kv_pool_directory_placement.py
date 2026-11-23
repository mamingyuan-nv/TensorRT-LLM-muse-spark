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
"""Where pulls land, at the gates' shapes (blocker #8, kv_pool/directory.py's pull_source_rule): the real directory
in pull mode (M1b) under sustained multi-turn load, every machine's mover landing pulls in its two NUMA arenas.

- STAGE1: the stage-1 gate (2152276) -- two context machines, one generation machine of four ranks. Its one generation
  machine held a third of the host pool and stayed empty all run (fill 0.0, inflow 0) while the context machines
  evicted at an age p50 of 317 s: the old rule (pull_source_rule evict) took a pull's source machine only when no
  other machine could take the chain, even by evicting.
- M1X3: one arm of the 33-node run -- seven context machines and four generation machines (one DEP16 instance, four
  ranks a machine): 22 arenas.

Under the default rule (room: the source machine last among those with free room, before any eviction; then the
pool's one LRU over every offered machine) every arena of both shapes is at least 90 % full over the last third of
the run and the per-arena eviction-age p50s agree within 10 %. The old rule fails the stage-1 shape (its generation
machine's arenas stay empty); at the M1x3 shape it does not -- four generation machines take each other's ranks'
pulls -- and needs no loopback there. The loopback share (pulled bytes whose destination is their source machine) is
what the new rule costs: about a quarter of the pulls at the stage-1 shape, about 2 % at the M1x3 one."""

__extra_import_path__ = ["."]

import heapq
import itertools
import random

import pytest
from directory_fakes import FA, FP, GEN_SOURCE, WIN, chain, export, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
STEP = 0.05  # s: one world step, a directory tick
GPS = 1024  # grains per arena segment (0.5 MiB each in the pool: only the proportions matter here)
SEGS = 2  # ... segments per NUMA arena: 2048 grains, tens of ends each (a FA block is 2 grains, a window 14)
STAGE1 = dict(ctx=("c0", "c1"), gen=("g0", ), ctx_ranks=2, gen_ranks=4, sessions=24)
M1X3 = dict(ctx=tuple(f"c{i}" for i in range(7)), gen=tuple(f"g{i}" for i in range(4)), ctx_ranks=2, gen_ranks=4,
            sessions=80)
SMALL, DEEP = (12, 30), (48, 96)  # the demotion world's first turns, blocks (small: under DEMOTE_BLOCKS)
OPTS = dict(segment_blocks=16, quiet_s=0.0, hold_valve=False, pull_gibps_fixed=64.0, theta_every_s=1e9,
            lookup_ttl_s=60.0, stats_audit_every=1000)


class PlacementWorld:
    """Sessions of growing chains (a first turn of 24-48 blocks, each next one 4-12 more after an idle gap) on random
    context ranks, handed to random generation ranks; a decode of 0.25-2 s; each pull landed 1-3 steps after its
    order. Run for `steps`, the arenas read at the end."""

    def __init__(self, shape: dict, seed: int, steps: int = 3000, small_share: float = 0.0, deep_gap: float = 60.0,
                 gap=(0.5, 2.0), first=(24, 48), grow=(4, 12), decode=(5, 40), idle: float = 60.0, **options):
        """`small_share` (the demotion world): that share of new sessions is one short turn (SMALL blocks) that never
        comes back, the rest deep (DEEP blocks first) and back after deep_gap x uniform(*gap) steps, 4-12 turns; 0:
        every session as described above. `computed` records every turn's (time, blocks computed, blocks)."""
        self.rng = random.Random(seed)  # the workload: sessions, their chains, gaps and ranks
        self.net = random.Random(seed + 1000)  # the movers' latencies (apart: two arms see the same workload)
        self.small_share, self.deep_gap, self.kind, self.computed = small_share, deep_gap, {}, []
        self.lo, self.hi = gap
        self.first, self.grow, self.decode, self.idle = first, grow, decode, idle  # blocks, blocks, steps, steps
        self.t = 100.0
        self.d = kd.Directory(FP, clock=lambda: self.t, wall=lambda: self.t, gen_writeback="pull",
                              **dict(OPTS, **options))
        self.steps = steps
        self._seq = itertools.count(1)
        self._q = []
        self._ids = itertools.count()
        self.ctx, self.gens = [], []
        for m in shape["ctx"] + shape["gen"]:
            self.ask({"op": "hello", "peer": f"mv:{m}", "role": "mover", "machine": m, "fingerprint": FP,
                      "export": dict(export(m, SEGS, GPS, numas=2), writeback=True)})
        for m in shape["ctx"]:
            for i in range(shape["ctx_ranks"]):
                peer = f"ctx:{m}:{i}"
                self.ask({"op": "hello", "peer": peer, "role": "ctx", "machine": m, "numa": i % 2,
                          "fingerprint": FP})
                self.ctx.append((peer, m))
        for j, m in enumerate(shape["gen"]):
            for i in range(shape["gen_ranks"]):
                r = j * shape["gen_ranks"] + i
                peer = f"gen:{r}"
                self.ask({"op": "hello", "peer": peer, "role": "gen", "machine": m, "instance": "G", "rank": r,
                          "numa": i * 2 // shape["gen_ranks"], "fingerprint": FP, "gen_source": GEN_SOURCE})
                self.gens.append(peer)
        self.pages = {g: itertools.count(1000) for g in self.gens}
        for sid in range(shape["sessions"]):
            self.later(self.rng.uniform(0, 40), self.turn, sid, b"", 0)

    # ---- plumbing ----

    def later(self, steps: float, fn, *args) -> None:
        heapq.heappush(self._q, (self.t + steps * STEP, next(self._ids), fn, args))

    def send(self, msg: dict, payload: bytes = b""):
        out = self.d.handle(msg, payload)
        for dest, m, _ in out:
            if m.get("op") == "pull":
                self.later(self.net.randint(1, 3), self.land, dest, m)
        return out

    def ask(self, msg: dict, payload: bytes = b"") -> dict:
        msg = dict(msg, seq=next(self._seq))
        for _, m, _ in self.send(msg, payload):
            if m.get("re") == msg["seq"]:
                return m
        raise AssertionError(f"no answer to {msg['op']}")

    def land(self, mover: str, order: dict) -> None:
        self.send({"op": "landed", "peer": mover, "task": order["task"], "rid": order["rid"],
                   "version": order["version"], "group": order["group"], "pages": len(order["pages"]),
                   "pull": "read", "ok": True, "mismatch": [], "mismatch_pages": 0, "bad": [], "bad_pages": 0,
                   "nonfinite": 0, "regions": [["e4m3", 0]], "read_s": 0.01, "mover": mover[3:]})

    # ---- one turn: lookup, bind, loads, the writer's sigs and window, hand-off; then the decode's end ----

    def turn(self, sid: int, prev: bytes, k: int) -> None:
        if not prev and self.small_share:
            self.kind[sid] = "small" if self.rng.random() < self.small_share else "deep"
        kind = self.kind.get(sid)
        first = SMALL if kind == "small" else DEEP if kind == "deep" else self.first
        n = len(prev) // H + (self.rng.randint(*first) if not prev else self.rng.randint(*self.grow))
        c = chain(f"s{sid}", n, prev)
        rid = f"s{sid}t{k}"
        peer, m = self.rng.choice(self.ctx)
        ready = self.ask({"op": "lookup", "peer": peer, "rid": rid}, c)["ready"]
        bind = self.ask({"op": "bind", "peer": peer, "rid": rid, "hit": ready, "win_pages": 2, "max_new": 1}, c)
        if bind.get("status") != "ok":
            return self.later(1, self.turn, sid, prev, k)
        if bind.get("grant"):
            self.send({"op": "load_done", "peer": peer, "rid": rid, "grant": bind["grant"]})
        hit = bind["hit"]
        self.computed.append((self.t, n - hit, n))
        self.send({"op": "sig", "peer": f"mv:{m}", "rid": rid, "group": FA, "pages": n - hit, "meta": {"first": hit},
                   "ok": True, "nonfinite": 0, "bad_pages": 0, "mismatch_pages": 0},
                  kp.pack_u64([sig_of(c[b * H:(b + 1) * H]) for b in range(hit, n)]))
        if bind.get("write"):
            w = bind["write"]
            self.send({"op": "win_landed", "peer": f"mv:{m}", "rid": rid, "group": WIN, "pages": w["pages"],
                       "meta": {"task": w["task"]}, "ok": True, "nonfinite": 0, "bad_pages": 0, "regions": None},
                      kp.pack_u64(list(range(1, w["pages"] + 1))))
        g = self.rng.choice(self.gens)
        r = int(g.split(":")[1])
        self.send({"op": "handoff", "peer": peer, "rid": rid, "gen": ["G", r, f"u-{rid}"], "blocks": n,
                   "loaded": hit, "max_new": 1, "signed_from": hit})
        self.later(self.rng.randint(*self.decode), self.end, sid, c, k, rid, g, r)

    def end(self, sid: int, c: bytes, k: int, rid: str, g: str, r: int) -> None:
        n = len(c) // H
        pages = [next(self.pages[g]) for _ in range(n)]
        self.send({"op": "gen_end", "peer": g, "rid": rid, "gen": ["G", r, f"u-{rid}"], "generation": 3,
                   "pages": {str(FA): pages}, "seq": next(self._seq)})
        kind = self.kind.get(sid)
        if kind == "small":  # its conversation's last turn
            self.later(self.rng.expovariate(1 / 20), self.turn, sid + 10000, b"", 0)
        elif kind == "deep" and k < self.rng.randint(4, 12):  # back after a long idle gap
            self.later(self.deep_gap * self.rng.uniform(self.lo, self.hi), self.turn, sid, c, k + 1)
        elif kind is None and k < self.rng.randint(1, 12):  # its next turn after an idle gap; else a new session in
            self.later(self.rng.expovariate(1 / self.idle), self.turn, sid, c, k + 1)  # its place
        else:
            self.later(self.rng.expovariate(1 / 20), self.turn, sid + 10000, b"", 0)

    def run(self) -> dict:
        """The stats line at the end, its arenas' `fill` the mean of a sample every 20 steps over the last third of
        the run (one arena's fill at one moment moves by a whole end's grains: a few % here)."""
        end = self.t + self.steps * STEP
        samples = {key: [] for key in self.d.arenas}
        step = 0
        while self.t < end:
            step += 1
            if step > 2 * self.steps // 3 and step % 20 == 0:
                for key, a in self.d.arenas.items():
                    samples[key].append(1 - a.free / a.usable)
            nxt = self.t + STEP
            while self._q and self._q[0][0] <= nxt:
                t, _, fn, args = heapq.heappop(self._q)
                self.t = max(self.t, t)
                fn(*args)
            self.t = nxt
            for dest, m, _ in self.d.tick():
                if m.get("op") == "pull":
                    self.later(self.net.randint(1, 3), self.land, dest, m)
        st = self.d.stats(full=True)
        for (m, numa), v in samples.items():
            st["arenas"][f"{m}/{numa}"]["fill"] = round(sum(v) / len(v), 4)
        return st


def spread(stats: dict):
    """(the lowest arena fill (mean over the run's last third), the eviction-age p50s' spread (max - min) / median,
    the arenas below 90 %)."""
    arenas = stats["arenas"]
    fills = {k: a["fill"] for k, a in arenas.items()}
    p50 = sorted(a["evict_p50_s"] for a in arenas.values() if a["evict_p50_s"] is not None)
    if len(p50) < len(arenas):
        return min(fills.values()), float("inf"), sorted(k for k, f in fills.items() if f < 0.90)
    return min(fills.values()), (p50[-1] - p50[0]) / p50[len(p50) // 2], sorted(k for k, f in fills.items()
                                                                                    if f < 0.90)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shape", ["stage1", "m1x3"])
def test_every_arena_fills_and_ages_alike_at_the_gates_shapes(shape, seed):
    st = PlacementWorld(STAGE1 if shape == "stage1" else M1X3, seed).run()
    low, ages, below = spread(st)
    print(f"\n[placement] {shape} seed {seed} room: lowest fill {low:.3f}, age p50 spread {ages:.3f}, loopback "
          f"{st['pull_loopback_share']}, machines {st['machines']}")
    assert not below and ages <= 0.10, (low, ages, below, {k: (a["fill"], a["evict_p50_s"])
                                                         for k, a in st["arenas"].items()})
    assert st["counts"].get("evicted_local") and st["counts"].get("pull_on_source")
    assert 0 < st["pull_loopback_share"] < (0.4 if shape == "stage1" else 0.05)


@pytest.mark.parametrize("seed", range(3))
def test_with_the_old_rule_the_stage1_gen_machine_stays_empty(seed):
    """pull_source_rule evict: every pull of the one generation machine's ranks lands on a context machine (evicting
    there) -- its arenas stay empty, as on the stage-1 gate."""
    st = PlacementWorld(STAGE1, seed, pull_source_rule="evict").run()
    low, ages, below = spread(st)
    print(f"\n[placement] stage1 seed {seed} evict: lowest fill {low:.3f}, age p50 spread {ages:.3f}, below {below}")
    assert below == ["g0/0", "g0/1"] and st["machines"]["g0"]["fill"] == 0.0 and not st["counts"].get(
        "pull_on_source")


@pytest.mark.parametrize("seed", range(3))
def test_the_old_rule_at_the_m1x3_shape(seed):
    """pull_source_rule evict at one M1x3 arm's shape: four generation machines take each other's ranks' pulls, so
    none stays empty -- the readout of what the old rule does there (no loopback at all)."""
    st = PlacementWorld(M1X3, seed, pull_source_rule="evict").run()
    low, ages, below = spread(st)
    print(f"\n[placement] m1x3 seed {seed} evict: lowest fill {low:.3f}, age p50 spread {ages:.3f}, below {below}, "
          f"loopback {st['pull_loopback_share']}")
    assert not below and ages <= 0.10 and not st["counts"].get("pull_on_source")


# ---------------------------------------------------------------------------------------------------------------
# small-end demotion (gap audit #5: mainline's evictor, --demote-small-tokens 16384 --demote-small-s 300)

TPB = 16  # tokens per block in the demotion world
DEMOTE = dict(tokens_per_block=TPB, demote_small_tokens=32 * TPB, demote_small_s=40.0)  # (ends under 32 blocks)


MIX = dict(steps=6000, small_share=0.8, deep_gap=400.0, gap=(0.8, 1.4))  # deep ends back 16-28 s later: about the
MIXED = dict(STAGE1, sessions=48)  # ... pool's eviction age without demotion (20-22 s here)


def recomputed(w: PlacementWorld) -> float:
    """U: blocks computed per turn over the run's last half (the pool full, evicting)."""
    scored = [c for t, c, _ in w.computed if t > 100.0 + w.steps * STEP / 2]
    return sum(scored) / len(scored)


@pytest.mark.parametrize("seed", range(8))
def test_small_end_demotion_lowers_what_deep_conversations_recompute(seed):
    """Four sessions in five are one short turn that never comes back (mainline: 84 % of the requests under 16 k
    tokens are their conversation's last), the others deep and back after about the pool's eviction age (mainline:
    the client's 300 s idle cap against an eviction age of 287-295 s). With demotion (the default 16384 tokens /
    300 s, here 32 blocks / 40 s) the small ends leave first and fewer deep returns miss: U is lower than with small
    ends evicted at their normal age (demote_small_s 0) on every seed (34-51 % here). The stats keep the real ages:
    evicted_demoted counts the small ends that went early, never as evicted_young."""
    on = PlacementWorld(MIXED, seed, **MIX, **DEMOTE)
    st = on.run()
    off = PlacementWorld(MIXED, seed, **MIX, **dict(DEMOTE, demote_small_s=0.0))
    st_off = off.run()
    u_on, u_off = recomputed(on), recomputed(off)
    print(f"\n[demote] seed {seed}: U {u_on:.2f} on, {u_off:.2f} off ({100 * (u_on / u_off - 1):+.1f} %); evicted "
          f"{st['counts'].get('evicted_local')} ({st['counts'].get('evicted_demoted')} demoted, "
          f"{st['counts'].get('demoted_reused', 0)} reused), age p50 {st['evict_age_s']['p50']} / "
          f"{st_off['evict_age_s']['p50']} s")
    assert u_on < u_off, (u_on, u_off)
    c = st["counts"]
    assert c.get("evicted_demoted") and not st_off["counts"].get("evicted_demoted")
    assert c.get("evicted_young", 0) <= st_off["counts"].get("evicted_young", 0)
