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
"""kv_pool/directory.py's pre-copy planner under the coordinator's two rules of 11-22.

1. Pre-copy writes into another machine pass through the forwarding card of the segment written: per decode step of the
   generation instance, at most PRECOPY_CARD_BPS through a card and PRECOPY_NODE_BPS into a machine, and at most
   PRECOPY_CARD_WRITERS ranks of one instance per card. A rank copies at most the instance's quota_bytes per step.
   What the caps cannot take goes to the generation machine's own arena; when that is full too, `wait`.
   Tested: a 16-rank burst spread under the caps, overflow local then wait, a many-step run in which every step's
   actual bytes per card and per machine (each rank writing its quota per step, task after task) stay under the caps.
2. The short-decode valve at the hand-off: expected decode = max_new / tok_per_step x the instance step; under the
   chain's private bytes at quota_bps the move becomes a copy (the host keeps the old blocks, only the new ones are
   pre-copied); the plan is due at the expected decode end."""

__extra_import_path__ = ["."]

import random

import pytest
from directory_fakes import FA, FP, WIN, Pool, chain, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
MIB, GIB = 1 << 20, 1 << 30
SEG_BYTES = 8 << 30  # 16,384 grains an arena segment here
BLOCKS = 32  # blocks per segment row (the pool's)


class Rack:
    """Context machines c0.. (one NUMA node; 8 GiB arena segments forwarded alternately by cards 0 and 1), a generation
    machine g0 with its own arena, and `ranks` generation ranks of instance G on g0."""

    def __init__(self, ctx: int = 4, ranks: int = 16, ctx_gib: int = 64, local_gib: int = 16, debug: bool = True,
                 **options):
        self.t = 100.0
        self.d = kd.Directory(FP, clock=lambda: self.t, debug=debug, segment_blocks=BLOCKS, record_events=True,
                              **options)
        self._seq = 0
        self.mover_inbox = []
        self.ctx = [f"c{i}" for i in range(ctx)]
        for m, gib in [(m, ctx_gib) for m in self.ctx] + [("g0", local_gib)]:
            seg = min(SEG_BYTES, gib << 30)
            n = max(1, (gib << 30) // seg)
            self.ask({"op": "hello", "peer": f"mv:{m}", "role": "mover", "machine": m, "fingerprint": FP,
                      "export": {"kind": "anon", "machine": m, "pid": 1, "segment_bytes": seg,
                                 "grain_bytes": kp.GRAIN_BYTES, "numa": {"0": [[0, 0]] * n},
                                 "forward": {"0": [s % 2 for s in range(n)]}}})
        for i, m in enumerate(self.ctx):  # pre-copies go to machines with context ranks (and this one)
            self.ask({"op": "hello", "peer": f"ctx{i}", "role": "ctx", "machine": m, "numa": 0, "fingerprint": FP})
        for r in range(ranks):
            self.ask({"op": "hello", "peer": f"gen{r}", "role": "gen", "machine": "g0", "instance": "G", "rank": r,
                      "fingerprint": FP})

    def send(self, msg, payload=b""):
        out = self.d.handle(msg, payload)
        self.mover_inbox += [(dest, m, p) for dest, m, p in out if m["op"] == "copied"]
        return out

    def ask(self, msg, payload=b""):
        self._seq += 1
        msg = dict(msg, seq=self._seq)
        return next(m for _, m, _ in self.send(msg, payload) if m.get("re") == msg["seq"])

    def request(self, rid: str, rank: int, segs: int, **handoff) -> bytes:
        """A request of `segs` segment rows the generation rank `rank` owns after its hand-off (nothing loaded)."""
        c = chain(rid, segs * BLOCKS)
        n = segs * BLOCKS
        self.ask({"op": "lookup", "peer": "ctx0", "rid": rid}, c)
        b = self.ask({"op": "bind", "peer": "ctx0", "rid": rid, "hit": 0, "win_pages": 1})
        self.send({"op": "sig", "peer": "mv:c0", "rid": rid, "group": FA, "pages": n, "meta": {"first": 0},
                   "ok": True, "nonfinite": 0}, kp.pack_u64([sig_of(c[i * H:(i + 1) * H]) for i in range(n)]))
        self.send({"op": "win_landed", "peer": "mv:c0", "rid": rid, "group": WIN, "pages": 1,
                   "meta": {"task": b["write"]["task"]}, "ok": True, "nonfinite": 0}, kp.pack_u64([1]))
        self.send({"op": "handoff", "peer": "ctx0", "rid": rid, "gen": ["G", rank, rid], "blocks": n, "loaded": 0,
                   **handoff})
        return c

    def plan(self, rid: str, rank: int, **fields) -> dict:
        return self.ask({"op": "precopy_plan", "peer": f"gen{rank}", "rid": rid, "gen": ["G", rank, rid], **fields})

    def land_checks(self) -> None:
        """Every landing check the directory sent a mover passes."""
        inbox, self.mover_inbox = self.mover_inbox, []
        for dest, m, _ in inbox:
            self.send({"op": "landed", "peer": dest, "task": m["task"], "rid": m["rid"], "version": m["version"],
                       "group": FA, "pages": len(m["pages"]), "ok": True, "nonfinite": 0, "mismatch_pages": 0})

    def card(self, machine: str, seg: int) -> int:
        return self.d.arenas[(machine, 0)].cards[seg]

    def check_caps(self) -> dict:
        pp = self.d.planned_per_step()
        assert all(v <= pp["cap_card"] for v in pp["cards"].values()), pp
        assert all(v <= pp["cap_node"] for v in pp["nodes"].values()), pp
        for card, out in self.d._card_out.items():
            assert len(out) <= kd.PRECOPY_CARD_WRITERS, (card, sorted(out))  # never 16 -> 1
        return pp


def test_a_16_rank_burst_is_spread_under_the_caps():
    # other machines preferred (a small local weight), two of them: 4 cards x 2 writers -- the caps decide
    r = Rack(ctx=2, ranks=16, ctx_gib=64, local_gib=64, local_weight=0.05)
    for k in range(16):
        r.request(f"q{k}", k, segs=32)  # 1 GiB each: a rank pre-copies its full quota every step
    answers = [r.plan(f"q{k}", k, step_s=0.05, tok_per_step=1.0) for k in range(16)]
    assert all(a["status"] == "ok" and a["left"] == 0 and a["tasks"] for a in answers)
    assert {(a["quota_bytes"], a["quota_epoch"]) for a in answers} == {(38 * 16 * MIB, 1)}  # 12 GiB/s x 50 ms
    pp = r.check_caps()
    assert pp["cap_card"] == int(25e9 * 0.05) and pp["cap_node"] == int(60e9 * 0.05)
    remote = {t[4] for a in answers for t in a["tasks"] if t[4] != "g0"}
    assert len(pp["cards"]) == 4 and remote == set(r.ctx)  # spread over every card of the context machines
    local = [k for k, a in enumerate(answers) if any(t[4] == "g0" for t in a["tasks"])]
    assert local and r.d.counts.get("precopy_capped_local", 0) > 0  # what the caps did not take went local
    # each card: no more than one rank at its full quota fits under 25 GB/s
    full = 38 * 16 * MIB
    for card, out in r.d._card_out.items():
        assert sum(1 for b in out.values() if b >= full) <= 1, (card, out)


def test_overflow_goes_local_then_wait_and_a_freed_card_takes_the_next():
    r = Rack(ctx=1, ranks=6, ctx_gib=64, local_gib=2)  # 2 cards elsewhere, 2 GiB here
    for k in range(6):
        r.request(f"q{k}", k, segs=32)
    answers = [r.plan(f"q{k}", k, step_s=0.05) for k in range(6)]
    status = [a["status"] for a in answers]
    assert status.count("ok") >= 3 and "wait" in status, status
    for a in answers:
        if a["status"] == "wait":
            assert (a["quota_bytes"], a["quota_epoch"], a["tasks"]) == (0, 0, [])
    r.check_caps()
    assert any(t[4] == "g0" for a in answers for t in a["tasks"])  # the local arena took overflow first
    assert r.d.counts.get("precopy_capped_wait", 0) >= 1
    # the copies of the remote plans run: their cards are free for the waiting ranks
    for k, a in enumerate(answers):
        if a["status"] == "ok":
            r.send({"op": "copied", "peer": f"gen{k}", "rid": f"q{k}", "tasks": [t[0] for t in a["tasks"]]})
    r.land_checks()
    assert not r.d._card_out
    waiting = [k for k, a in enumerate(answers) if a["status"] == "wait"]
    again = r.plan(f"q{waiting[0]}", waiting[0], step_s=0.05)
    assert again["status"] == "ok" and any(t[4] == "c0" for t in again["tasks"])
    r.check_caps()


def test_the_caps_hold_over_many_steps():
    """16 ranks, requests arriving over time; each rank copies, task after task, at most its quota_bytes per step.
    Every step's bytes written through each card and into each machine stay under the caps at the instance step."""
    rng = random.Random(7)
    step = 0.04
    r = Rack(ctx=4, ranks=16, ctx_gib=32, local_gib=32, debug=False)
    queues = {k: [] for k in range(16)}  # rank -> [[task bytes left, {(machine, card): bytes per grain run}]]
    pending = {}  # rid -> rank: GEN-owned rows not planned yet
    seq = 0
    worst = {"card": 0, "node": 0}
    for _ in range(300):
        for k in range(16):
            if rng.random() < 0.08:
                seq += 1
                rid = f"s{seq}"
                r.request(rid, k, segs=rng.randint(1, 24))
                pending[rid] = k
        for rid, k in list(pending.items()):
            a = r.plan(rid, k, step_s=step)
            if a["status"] == "ok":
                for t in a["tasks"]:
                    share = {}
                    for numa, seg, off, n in t[6]:
                        key = (t[4], r.card(t[4], seg))
                        share[key] = share.get(key, 0) + n * kp.GRAIN_BYTES
                    queues[k].append([t[0], rid, sum(share.values()), share, a["quota_bytes"]])
                if not a["left"]:
                    del pending[rid]
        written_card, written_node = {}, {}
        for k, q in queues.items():
            budget = q[0][4] if q else 0
            while q and budget > 0:
                tid, rid, left, share, _ = q[0]
                take = min(budget, left)
                for key, b in share.items():  # a task's bytes go through its cards in proportion
                    if key[0] != "g0":
                        part = take * b // sum(share.values())
                        written_card[key] = written_card.get(key, 0) + part
                        written_node[key[0]] = written_node.get(key[0], 0) + part
                budget -= take
                q[0][2] -= take
                if q[0][2] <= 0:
                    q.pop(0)
                    r.send({"op": "copied", "peer": f"gen{k}", "rid": rid, "tasks": [tid]})
        r.land_checks()
        assert all(v <= 25e9 * step for v in written_card.values()), written_card
        assert all(v <= 60e9 * step for v in written_node.values()), written_node
        worst["card"] = max([worst["card"]] + list(written_card.values()))
        worst["node"] = max([worst["node"]] + list(written_node.values()))
        r.check_caps()
        r.t += step
    assert worst["card"] > 0.5 * 25e9 * step and worst["node"] > 0  # the caps were reached, and held
    assert r.d.counts.get("planned_pages", 0) > 10000


def test_the_stats_line_shows_planned_bytes_per_step_per_card_and_node():
    r = Rack(ctx=2, ranks=4, ctx_gib=64, local_gib=8)
    for k in range(4):
        r.request(f"q{k}", k, segs=8)
        r.plan(f"q{k}", k, step_s=0.036)
    line = r.d.stats_line()
    pre = r.d.stats()["precopy"]
    assert '"precopy"' in line and pre["step_s"] == 0.036 and pre["cap_card"] == int(25e9 * 0.036)
    assert pre["quota"] == {"G": [27 * 16 * MIB, 1]} and pre["cards"] and pre["nodes"] and pre["peak_card"] > 0
    assert set(pre["nodes"]) <= {"c0", "c1"} and all(k.split("/")[0] in ("c0", "c1") for k in pre["cards"])


# ---------------------------------------------------------------------------------------------------------------
# the short-decode valve (spec 2.2 rule 5) and the plan's due time


def continued(p, max_new=None, **plan_fields):
    """r1 lands the end at 8; r2 continues it ([0, 4) and [4, 8) would move) and hands off with `max_new`."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 12, c1)
    b = p.prefill("r2", c2)
    assert [x[4] for x in b["reads"]] == [1, 1]
    extra = {} if max_new is None else {"max_new": max_new}
    p.handoff("r2", c2, 8, **extra)
    return c2


def test_a_short_decode_keeps_the_host_copy_and_plans_only_the_new_blocks():
    p = Pool(precopy_gibps=0.1)  # 107 MB/s: 1 token x 50 ms is 5.4 MB, under the 12 MiB a move would hand over
    c2 = continued(p, max_new=1)
    assert p.seg(c2, 0).owner == p.seg(c2, 4).owner == "host" and p.d.counts["short_decode_copy"] == 1
    assert [(t[2], t[3]) for t in p.plan("r2")["tasks"]] == [(8, 4)]  # only the new blocks are pre-copied
    assert p.unit(chain("s", 8), 8) is not None  # the old end keeps its blocks


def test_a_long_decode_moves():
    p = Pool(precopy_gibps=0.1)
    c2 = continued(p, max_new=1000)  # 50 s: everything fits
    assert p.seg(c2, 0).owner == p.seg(c2, 4).owner == "gen" and not p.d.counts.get("short_decode_copy")
    planned = sorted(b for t in p.plan("r2")["tasks"] for b in range(t[2], t[2] + t[3]))
    assert planned == list(range(12))  # the moved blocks and the new ones


@pytest.mark.parametrize("report", [None, (0.01, 1.0), (0.05, 4.0)])
def test_the_valve_uses_the_instance_step_or_the_nominal_one(report):
    """max_new 4 at 107 MB/s against 12 MiB: with no report the nominal 50 ms step makes it 0.2 s -- long enough; a
    fresh 10 ms step makes it 0.04 s -- short; 4 tokens a step (MTP) make it 0.05 s -- short too."""
    p = Pool(precopy_gibps=0.1)
    if report is not None:  # another request of the same instance reported its step
        c0 = chain("o", 4)
        p.prefill("r0", c0)
        p.handoff("r0", c0, 0, gen=1)
        p.plan("r0", 1, step_s=report[0], tok_per_step=report[1])
    c2 = continued(p, max_new=4)
    moved = p.seg(c2, 0).owner == "gen"
    assert moved == (report is None)


def test_no_max_new_moves_as_before():
    p = Pool(precopy_gibps=0.1)
    c2 = continued(p)
    assert p.seg(c2, 0).owner == "gen" and p.d.reqs["r2"].expected_end is None


def test_the_plan_is_due_at_the_expected_decode_end():
    p = Pool(plan_due_s=1.0)
    c = chain("d", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0, max_new=100)  # 100 tokens x 50 ms: the decode ends at t + 5 s
    p.t += 1.0
    a = p.plan("r1")
    assert a["due_s"] == 4.0 and a["tasks"]
    p.tick(4.9)  # 0.9 s past the expected end: inside plan_due_s
    assert not p.d.counts.get("failed_copy_timeout")
    p.tick(0.2)
    assert p.d.counts.get("failed_copy_timeout") == len(a["tasks"])
