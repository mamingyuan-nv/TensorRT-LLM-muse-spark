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
"""Victim pages in the directory (kv_pool/victim.py; design 50_CTX_HBM_IN_POOL.md option C).

The real Directory (directory_fakes.Pool, debug: check_invariants after every message) with a fake lender: a context
rank of m0 that lends KV pages (slots with generation words; its allocation takes them back) and answers the
directory's victim_move / victim_free. A copy-mode turn puts a whole unit (FA and window) in m0's arena, so a lender
of m0 can take it. The randomized world plays turns, reclaims, offers and readers; I27 / I28 / I29 ablated must each
be caught on every seed (8).
"""

import random

import pytest
from directory_fakes import FA, FP, WIN, Pool, chain, kd, kp

from tensorrt_llm._torch.pyexecutor.kv_pool import victim as kv

pytestmark = pytest.mark.cpu_only

SRC = {"kind": "nixl", "name": "lend0", "desc": "00", "spans": [], "regions": {}, "page_bytes": 1 << 20,
       "gens": {}}


class Lender:
    """A context rank of m0 that lends `fa` / `win` KV pages: per slot a generation word (+1 whenever the slot stops
    holding a victim: revoked or given back) and the bytes it holds (the victim's key and page)."""

    def __init__(self, p: Pool, peer: str = "lend0", fa: int = 64, win: int = 32, p99: float = 0.0):
        """`p99`: the share of each pool group its own in-flight work takes at p99 (the cap leaves it free)."""
        self.p, self.peer = p, peer
        self.total = {FA: fa, WIN: win}
        self.p99 = {g: int(p99 * n) for g, n in self.total.items()}
        self.gen = {}
        self.data = {}
        self.lent = {}  # tag -> (group, slot)
        self.free = {FA: list(range(fa)), WIN: list(range(win))}
        self.tag = 0
        self.seen = 0
        self.landed_rows = {}  # key -> [(slot, generation at landing)]
        self.offered = {}  # group -> pages of the latest offer
        self.asked = {}  # group -> pages the directory asked for since that offer
        self.given_back = {}  # group -> pages it gave back since that offer (the directory may count them again)
        self.violations = []
        answer = p.ask({"op": "hello", "peer": peer, "role": "ctx", "machine": "m0", "numa": 0, "fingerprint": FP,
                        "victim_source": dict(SRC, name=peer)})[0]
        assert answer["status"] == "ok"
        self.offer()

    def offer(self, fa=None, win=None):
        self.offered = {FA: len(self.free[FA]) if fa is None else fa, WIN: len(self.free[WIN]) if win is None else win}
        self.asked = {}
        self.given_back = {}
        self.p.send({"op": "lend_offer", "peer": self.peer, "pages": {str(g): n for g, n in self.offered.items()},
                     "total": {str(g): n for g, n in self.total.items()},
                     "inflight_p99": {str(g): n for g, n in self.p99.items()}})

    def lent_pages(self, group: int) -> int:
        return sum(1 for g, _ in self.lent.values() if g == group)

    def serve(self, refuse: bool = False):
        """Answer every victim_move / victim_free sent to this lender since the last call, and what the directory
        sends in answer to those answers (a stale landing's pages come straight back)."""
        while self.seen < len(self.p.box):
            box = self.p.box[self.seen:]
            self.seen = len(self.p.box)
            self._serve(box, refuse)

    def _serve(self, box, refuse: bool):
        for dest, m, _ in box:
            if dest != self.peer:
                continue
            if m.get("op") == "victim_free":
                for t in m["tags"]:
                    if t in self.lent:
                        g, slot = self.lent.pop(t)
                        self.given_back[g] = self.given_back.get(g, 0) + 1
                        self.gen[(g, slot)] = self.gen.get((g, slot), 0) + 1
                        self.data.pop((g, slot), None)
                        self.free[g].append(slot)
            elif m.get("op") == "victim_move":
                want = {}
                for o in m["objects"]:  # what the lender said it can spare (I27, checked on the lender's side)
                    g = int(o["group"])
                    want[g] = want.get(g, 0) + o["pages"]
                    self.asked[g] = self.asked.get(g, 0) + o["pages"]
                    if self.asked[g] > self.offered.get(g, 0) + self.given_back.get(g, 0):
                        self.violations.append(f"I27: asked {self.asked[g]} pages of group {g}, offered "
                                               f"{self.offered.get(g, 0)} (+{self.given_back.get(g, 0)} given back)")
                for g, n in want.items():  # and never past total - in-flight p99 lent at once (I27's cap)
                    if self.lent_pages(g) + n > self.total[g] - self.p99[g]:
                        self.violations.append(f"I27: {self.lent_pages(g)} + {n} pages of group {g} lent, cap "
                                               f"{self.total[g] - self.p99[g]}")
                objs, ok = [], not refuse
                for o in m["objects"]:
                    g = int(o["group"])
                    if len(self.free[g]) < o["pages"]:
                        ok = False
                        break
                    slots = []
                    for page in range(o["pages"]):
                        slot = self.free[g].pop(0)
                        self.tag += 1
                        self.lent[self.tag] = (g, slot)
                        self.data[(g, slot)] = (o["key"], page)
                        slots.append([slot, self.gen.get((g, slot), 0), self.tag])
                    objs.append({"key": o["key"], "version": o["version"], "slots": slots})
                    self.landed_rows[o["key"]] = [(s[0], s[1]) for s in slots]
                if not ok:  # nothing lent: give back what this answer took
                    for o in objs:
                        for slot, _, tag in o["slots"]:
                            g, s = self.lent.pop(tag)
                            self.data.pop((g, s), None)
                            self.free[g].append(s)
                    objs = []
                self.p.send({"op": "victim_landed", "peer": self.peer, "task": m["task"], "ok": ok, "objects": objs})
                self.offer()

    def reclaim(self, n: int, only=None):
        """The lender's allocation takes `n` lent pages back at once (generation +1, no write-out); `only`: the
        (group, slot) it takes, whatever its age."""
        tags = [t for t, gs in self.lent.items() if gs == only] if only is not None else sorted(self.lent)[:n]
        for t in tags:
            g, slot = self.lent.pop(t)
            self.gen[(g, slot)] = self.gen.get((g, slot), 0) + 1
            self.data[(g, slot)] = ("reused", 0)  # the new owner's bytes
            self.free[g].append(slot)
        if tags:
            self.p.send({"op": "victim_lost", "peer": self.peer, "tags": tags})
        return tags


def copy_turn(p: Pool, rid: str, c: bytes, hit: int = 0) -> dict:
    """One copy-mode turn: the context rank writes the new FA blocks and the window into m0's arena."""
    p.lookup(rid, c)
    b, _ = p.bind(rid, hit, mode="copy")
    if b.get("grant"):
        p.load_done(rid, b["grant"])
    n = len(c) // kp.HASH_BYTES
    p.sign(rid, c, hit, n - hit)
    p.win(rid, b["write"])
    for t in b["fa_write"]:
        p.copied(rid, [t[0]], gen=0)
        p.land(t[0])
    p.handoff(rid, c, hit)
    p.gen_end(rid)
    return b


def pool(**kw) -> Pool:
    kw.setdefault("victim", True)
    kw.setdefault("victim_watermark", 1.0)  # place on every tick (the tests decide when)
    return Pool(segments=2, gps=64, **kw)


def test_with_victims_off_lenders_and_offers_change_nothing():
    p = Pool(segments=2, gps=64)
    p.ask({"op": "hello", "peer": "lend0", "role": "ctx", "machine": "m0", "numa": 0, "fingerprint": FP,
           "victim_source": SRC})
    p.send({"op": "lend_offer", "peer": "lend0", "pages": {"1": 64, "0": 32}})
    copy_turn(p, "r1", chain("a", 8))
    p.tick(0.1)
    assert p.d.victims is None and not [m for _, m, _ in p.box if str(m.get("op", "")).startswith("victim")]
    assert p.d.counts.get("victim_off_ignored") == 1


def test_a_unit_moves_to_a_lender_and_is_read_from_there():
    p = pool()
    lend = Lender(p)
    c = chain("a", 8)
    copy_turn(p, "r1", c)
    free0 = p.d.arenas[("m0", 0)].free
    p.tick(0.1)
    lend.serve()
    u = p.unit(c, 8)
    assert u is not None and u.win.host is None and all(s.owner == kp.VICTIM for s in u.path)
    assert p.d.arenas[("m0", 0)].free > free0  # the host copies went back to the free list
    assert p.d.unique_bytes()["victim"] and not p.d.orphan_bytes()
    look = p.lookup("r2", chain("a", 12, c))
    assert look["resume"] == look["ready"] == 8 and {s[2] for s in look["segs"]} == {kp.VICTIM}
    b, payload = p.bind("r2", 8, mode="copy")
    assert b["status"] == "ok" and not b["reads"] and sum(r[1] for r in b["victim_reads"]) == 8
    assert b["victim_win"] is not None and b["victim_win"][0] == 8
    want = [tuple(x) for r in b["victim_reads"] for x in r[4]]
    have = [x for k in (p.seg(c, 0).key.hex(), p.seg(c, 4).key.hex()) for x in lend.landed_rows[k]]
    assert want == have  # every slot with the generation of its landing
    assert len(payload) == (8 + u.win.pages) * kp.SIG_BYTES  # the writer signatures: FA blocks, then window pages


def misses(p: Pool) -> dict:
    return {r: n for r, n in p.d.stats()["miss_blocks"].items() if n}


def test_a_reclaimed_page_voids_its_unit_as_a_pool_eviction():
    p = pool()
    lend = Lender(p)
    c = chain("a", 8)
    copy_turn(p, "r1", c)
    p.tick(0.1)
    lend.serve()
    assert p.unit(c, 8) is not None
    lend.reclaim(1)
    assert p.unit(c, 8) is None and not p.d.victims.rows and p.d.counts.get("victim_units_lost") == 1
    lend.serve()
    assert len(lend.lent) == 0  # the rest of the unit's pages went back with it
    c2 = chain("a", 12, c)
    assert p.lookup("r2", c2)["resume"] == 0
    before = misses(p)
    p.prefill("r2", c2, hit=0)
    p.handoff("r2", c2, 0)
    after = misses(p)
    assert {k: n - before.get(k, 0) for k, n in after.items() if n != before.get(k, 0)} == {"pool_eviction": 8}


def test_a_superseded_victim_goes_back_to_its_lender():
    p = pool()
    lend = Lender(p)
    c1 = chain("a", 8)
    copy_turn(p, "r1", c1)
    p.tick(0.1)
    lend.serve()
    lent = len(lend.lent)
    assert lent
    c2 = chain("a", 12, c1)
    copy_turn(p, "r2", c2, hit=8)  # reads the victim, its new end lands whole: the old end is superseded (I13)
    lend.serve()
    assert p.unit(c1, 8) is None and p.unit(c2, 12) is not None
    assert len(lend.lent) < lent and p.d.counts.get("victim_pages_freed")


def test_a_lender_that_leaves_takes_its_victims_with_it():
    p = pool()
    lend = Lender(p)
    c = chain("a", 8)
    copy_turn(p, "r1", c)
    p.tick(0.1)
    lend.serve()
    p.d.peer_gone("lend0")
    assert p.unit(c, 8) is None and not p.d.victims.rows and not p.d.victims.lenders


def test_an_answer_for_a_unit_that_changed_gives_the_pages_back():
    p = pool()
    lend = Lender(p)
    c1 = chain("a", 8)
    copy_turn(p, "r1", c1)
    p.tick(0.1)  # the move is ordered; before the lender answers, the unit goes
    p.d._void(p.unit(c1, 8), "superseded")
    lend.serve()
    assert not p.d.victims.rows and not lend.lent and p.d.counts.get("victim_landed_stale") == 1
    copy_turn(p, "r2", chain("b", 8))
    p.tick(0.1)  # a move nobody answers in time: the host copies are unpinned, a late answer is given back
    p.tick(p.d.victim_timeout_s + 1)
    lend.serve()
    assert p.d.counts.get("victim_move_timeouts") == 1 and p.d.counts.get("victim_landed_late") == 1
    held = {t for r in p.d.victims.rows.values() for _, _, t in r.slots}
    assert set(lend.lent) == held  # the late answer's pages went back; only the move planned again holds pages


def test_placement_stays_within_the_lenders_offer():
    p = pool()
    lend = Lender(p, fa=4, win=1)  # room for half a unit
    copy_turn(p, "r1", chain("a", 8))
    p.tick(0.1)
    lend.serve()
    assert not p.d.victims.rows and p.d.counts.get("victim_moves", 0) == 0
    p = pool(ablate={"I27"})
    lend = Lender(p, fa=4, win=1)
    copy_turn(p, "r1", chain("a", 8))
    p.tick(0.1)
    assert p.d.counts.get("victim_moves") == 1  # ordered past what the lender said it can spare


def test_the_cap_total_less_inflight_p99_holds_below_the_offer_and_fresh_replaces_the_oldest():
    for policy in ("keep", "fresh"):
        p = pool(victim_policy=policy)
        lend = Lender(p, fa=16, win=8, p99=0.5)  # offers 16 / 8 free pages, but lends at most 8 / 4 at once
        c1, c2 = chain("a", 8), chain("b", 8)
        copy_turn(p, "r1", c1)
        p.tick(0.1)
        lend.serve()
        assert p.unit(c1, 8) is not None and lend.lent_pages(FA) == 8
        p.t += 10
        copy_turn(p, "r2", c2)  # a second unit of 8 FA pages: past the cap
        p.tick(0.1)
        lend.serve()
        assert not lend.violations, lend.violations
        assert lend.lent_pages(FA) <= 8
        if policy == "keep":
            assert p.unit(c1, 8) is not None and p.d.counts.get("victim_replaced_units") is None
            assert all(s.owner != kp.VICTIM for s in p.unit(c2, 8).path)  # stays on the host
        else:  # the older victim made way for the newer one
            assert p.unit(c1, 8) is None and p.d.counts.get("victim_replaced_units") == 1
            assert all(s.owner == kp.VICTIM for s in p.unit(c2, 8).path)
            look = p.lookup("r3", chain("a", 12, c1))
            assert look["resume"] == 0  # the replaced unit is a pool eviction for whoever comes back to it
    with pytest.raises(ValueError):
        pool(victim_policy="newest")


def test_reads_carry_the_generation_of_their_landing():
    for ablate, stale in ((set(), False), ({"I28"}, True)):
        p = pool(ablate=ablate)
        lend = Lender(p, fa=8, win=8)
        c1 = chain("a", 8)
        copy_turn(p, "r1", c1)
        p.tick(0.1)
        lend.serve()
        lend.reclaim(len(lend.lent))  # every slot back (generation +1), the unit is gone
        lend.offer()  # its next offer: the slots are free again
        c2 = chain("b", 8)
        copy_turn(p, "r2", c2)
        p.tick(0.1)
        lend.serve()  # the same slots again, at their new generation
        b, _ = p.bind("r3", 8, mode="copy") if p.lookup("r3", chain("b", 12, c2))["resume"] else ({}, b"")
        answered = [tuple(x) for r in b["victim_reads"] for x in r[4]]
        current = [(slot, lend.gen.get((FA, slot), 0)) for slot, _ in answered]
        assert (answered != current) == stale, (ablate, answered, current)


def test_the_readers_rule():
    assert kv.read_usable(3, 3, 3, True)
    assert not kv.read_usable(3, 3, 4, True)  # taken back during the read
    assert not kv.read_usable(3, 2, 3, True)  # the slot was re-lent since the answer
    assert not kv.read_usable(3, 3, 3, False)  # bytes that do not match the writer signatures
    assert kv.read_usable(3, 3, 4, True, ablate={"I29"})


# ---------------------------------------------------------------------------------------------------------------
# a randomized world: turns of a few sessions, reclaims, offers, readers


#: Half the turns continue an older end, and every victim read races one reclaim: with these each ablated invariant
#: (I27 / I28 / I29) failed the world on 16 of 16 seeds, with this file's lender and with the real one
#: (test_kv_pool_victim_lender), and every unablated world passed having moved, lost and read victims.
BRANCH, PROBE = 0.5, 1.0


class World:
    """Sessions take copy-mode turns on m0 (a turn continues its session's chain from its last end, or from an
    older one); the lender lends what it has, its allocation takes pages back at random and while reads run, and
    every read of lent pages is checked the way the reader checks it (read_usable): a read the rule accepts must hold
    the victim's own bytes."""

    def __init__(self, seed: int, ablate=(), steps: int = 300, lender=None, branch: float = BRANCH,
                 probe: float = PROBE):
        """`lender`: the lender's class (Lender here; test_kv_pool_victim_lender plays the real one through it);
        `branch`: the share of turns that continue an older end of their session (a retried or branched turn: the
        old ends are what the host evicts first, so these read victims); `probe`: the share of victim reads that race
        one reclaim of a slot they read (I29's probe), drawn from an RNG of its own."""
        self.rng = random.Random(seed)
        self.probe_rng = random.Random(seed + 7919)
        self.p = pool(ablate=set(ablate))
        self.lend = (lender or Lender)(self.p, fa=64, win=32, p99=0.25)  # the cap binds before the offer does
        self.ablate = set(ablate)
        self.steps = steps
        self.branch, self.probe = float(branch), float(probe)
        self.sessions = {}
        self.history = {}  # session -> every end it reached
        self.n = 0
        self.violations = []

    def read_check(self, b: dict, chain_: bytes):
        """Reads the answered slots as the reader does: the word before, the bytes, the word after."""
        rows = [(r[0], x) for r in b.get("victim_reads") or [] for x in r[4]]
        if b.get("victim_win"):
            rows += [(-1, x) for x in b["victim_win"][3]]
        race = rows and self.probe_rng.random() < self.probe
        reclaim_at = self.probe_rng.randrange(len(rows)) if race else -1  # this read races one reclaim (I29's probe)
        for i, (first, (slot, published)) in enumerate(rows):
            g = FA if first >= 0 else WIN
            held = self.lend.data.get((g, slot))
            if held is not None and held[0] != "reused":  # the directory's answer is the landing's generation (I28)
                landed = dict(self.lend.landed_rows.get(held[0], []))
                if landed.get(slot) != published:
                    self.violations.append(f"I28: slot {slot} answered at generation {published}, landed at "
                                           f"{landed.get(slot)}")
            before = self.lend.gen.get((g, slot), 0)
            if i == reclaim_at and (g, slot) in self.lend.lent.values():
                self.lend.reclaim(1, only=(g, slot))  # an allocation on the lender while this read is in flight
            data = self.lend.data.get((g, slot))
            after = self.lend.gen.get((g, slot), 0)
            sigs_ok = data is not None and data[0] != "reused"
            if "I29" in self.ablate:
                sigs_ok = True  # the reader's checks off together: the generation words and the signatures
            if kv.read_usable(published, before, after, sigs_ok, self.ablate) and (data is None or data[0] == "reused"):
                self.violations.append(f"I29: a read of slot {slot} kept bytes that are not the victim's")

    def step(self):
        p, rng = self.p, self.rng
        r = rng.random()
        if r < 0.45 or not self.sessions:
            sid = rng.randrange(6)
            base = self.sessions.get(sid)
            older = self.history.get(sid, [])[:-1]
            if self.branch and older and rng.random() < self.branch:
                base = rng.choice(older)  # a retried or branched turn: it continues an older end
            n0 = len(base) // kp.HASH_BYTES if base else 0
            c = chain(f"s{sid}", n0 + 4 * rng.randint(1, 2), base or b"")
            self.n += 1
            rid = f"r{self.n}"
            look = p.lookup(rid, c)
            hit = look["ready"] if look["ready"] == look["resume"] else 0
            b, _ = p.bind(rid, hit, mode="copy")
            if b.get("status") != "ok":
                p.lost(rid, side="ctx", drained=True, peer="ctx0")
                return
            self.read_check(b, c)
            if b.get("grant"):
                p.load_done(rid, b["grant"])
            n = len(c) // kp.HASH_BYTES
            p.sign(rid, c, b["hit"], n - b["hit"])
            if b.get("write"):
                p.win(rid, b["write"])
            for t in b.get("fa_write") or ():
                p.copied(rid, [t[0]], gen=0)
                if [x for x in p.box if x[1].get("op") == "copied" and x[1].get("task") == t[0]]:
                    p.land(t[0])  # no check: the task's rows left meanwhile (a revoked prefix voided them)
            p.handoff(rid, c, b["hit"])
            p.gen_end(rid)
            self.sessions[sid] = c
            self.history.setdefault(sid, []).append(c)
        elif r < 0.6:
            self.lend.reclaim(rng.randint(1, 6))
        elif r < 0.7:
            self.lend.offer()
        p.tick(0.05)
        self.lend.serve(refuse=rng.random() < 0.05)

    def run(self):
        for _ in range(self.steps):
            self.step()
            bad = self.violations + self.lend.violations
            if bad:
                raise AssertionError(bad[0])
        return self


@pytest.mark.parametrize("seed", range(8))
def test_randomized_victim_world(seed):
    w = World(seed).run()
    c = w.p.d.counts
    assert c.get("victim_units_in") and c.get("victim_units_lost") and c.get("victim_read_blocks"), dict(c)


@pytest.mark.parametrize("inv", sorted(kv.INVARIANTS))
def test_randomized_victim_world_fails_with_each_invariant_ablated(inv):
    caught = 0
    for seed in range(8):
        try:
            World(seed, ablate=(inv, )).run()
        except AssertionError:
            caught += 1
    assert caught == 8, f"{inv} ablated was caught on {caught} of 8 seeds"
