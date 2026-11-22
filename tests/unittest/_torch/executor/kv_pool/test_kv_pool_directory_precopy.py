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

1. Pre-copy writes into another machine pass through the forwarding card of the segment written, and share each card's
   budget with the reads it forwards (load grants of engines on other machines, a bytes/s EMA over READ_EMA_S): per
   decode step of the generation instance, writes are planned into PRECOPY_CARD_BPS less the card's reads and
   PRECOPY_NODE_BPS less the machine's -- writes yield to reads. A rank writes at most its gen-side bucket, 1/W of a
   card and of a machine, and the instance's quota_bytes per step; each request is striped round-robin over the cards
   with the most headroom, so a rank's tasks span ceil(q W / (0.9 x 25 GB/s)) cards and ceil(q W / (0.9 x 60 GB/s))
   machines (10 and 4 for DEP16, 3 and 1 for DEP4). What the cards cannot take goes to the generation machine's own
   arena; when that is full too, `wait`. Tested: DEP16 and DEP4 plans span that many cards and machines (and do not
   with striping off), reads shrink what a card takes, overflow local then wait, a many-step run in which every
   step's actual bytes per card and per machine stay under the caps less the reads.
2. The short-decode valve at the hand-off: expected decode = max_new / tok_per_step x the instance step; under the
   chain's private bytes at quota_bps the move becomes a copy (the host keeps the old blocks, only the new ones are
   pre-copied); the plan is due at the expected decode end."""

__extra_import_path__ = ["."]

import random
from typing import Tuple

import pytest
from directory_fakes import FA, FP, WIN, Pool, chain, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
MIB, GIB = 1 << 20, 1 << 30
SEG_BYTES = 8 << 30  # 16,384 grains an arena segment here
BLOCKS = 32  # blocks per segment row (the pool's)


class Rack:
    """Context machines c0.. (one NUMA node; 8 GiB arena segments forwarded round-robin by `cards` cards), a generation
    machine g0 with its own arena, and `ranks` generation ranks of instance G on g0 (W = ranks)."""

    def __init__(self, ctx: int = 4, ranks: int = 16, ctx_gib: int = 64, local_gib: int = 16, cards: int = 4,
                 debug: bool = True, **options):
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
                                 "forward": {"0": [s % cards for s in range(n)]}}})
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

    def request(self, rid: str, rank: int, segs: int, ctx: int = 0, **handoff) -> bytes:
        """A request of `segs` segment rows the generation rank `rank` owns after its hand-off (nothing loaded)."""
        c = chain(rid, segs * BLOCKS)
        n = segs * BLOCKS
        peer, mv = f"ctx{ctx}", f"mv:{self.ctx[ctx]}"
        self.ask({"op": "lookup", "peer": peer, "rid": rid}, c)
        b = self.ask({"op": "bind", "peer": peer, "rid": rid, "hit": 0, "win_pages": 1})
        self.send({"op": "sig", "peer": mv, "rid": rid, "group": FA, "pages": n, "meta": {"first": 0},
                   "ok": True, "nonfinite": 0}, kp.pack_u64([sig_of(c[i * H:(i + 1) * H]) for i in range(n)]))
        self.send({"op": "win_landed", "peer": mv, "rid": rid, "group": WIN, "pages": 1,
                   "meta": {"task": b["write"]["task"]}, "ok": True, "nonfinite": 0}, kp.pack_u64([1]))
        self.send({"op": "handoff", "peer": peer, "rid": rid, "gen": ["G", rank, rid], "blocks": n, "loaded": 0,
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

    def span(self, answer: dict) -> Tuple[set, set]:
        """The other machines' (cards, machines) a plan's tasks go through."""
        cards = {(t[4], self.card(t[4], r[1])) for t in answer["tasks"] if t[4] != "g0" for r in t[6]}
        return cards, {m for m, _ in cards}

    def check_caps(self) -> dict:
        """Every card's planned writes plus its reads' EMA under 25 GB/s, every machine's under 60 GB/s, per step; at
        most half of an instance's ranks per card."""
        pp = self.d.planned_per_step()
        for key, v in pp["cards"].items():
            assert v + pp["reads_card"].get(key, 0) <= pp["cap_card"] * (1 + 1e-9), (key, pp)
        for key, v in pp["nodes"].items():
            assert v + pp["reads_node"].get(key, 0) <= pp["cap_node"] * (1 + 1e-9), (key, pp)
        for card, out in self.d._card_out.items():
            assert len(out) <= -(-self.d._ranks("G") // 2), (card, sorted(out))  # never 16 -> 1
        return pp


@pytest.mark.parametrize("ranks, ctx, need", [(16, 7, (10, 4)), (4, 2, (3, 1))])
def test_every_large_plan_spans_the_cards_and_machines_its_rank_needs(ranks, ctx, need):
    """DEP16 over 7 context machines x 4 cards, DEP4 over 2: each rank's plan of a large request is striped over at
    least ceil(q W / (0.9 x 25 GB/s)) cards on ceil(q W / (0.9 x 60 GB/s)) machines, under every cap."""
    r = Rack(ctx=ctx, ranks=ranks, ctx_gib=64, local_gib=64)
    assert r.d.stripe_need("G") == need
    for k in range(ranks):
        r.request(f"q{k}", k, segs=40)  # 1.25 GiB each
    answers = [r.plan(f"q{k}", k, step_s=0.05, tok_per_step=1.0) for k in range(ranks)]
    assert all(a["status"] == "ok" and a["left"] == 0 for a in answers)
    for a in answers:
        cards, machines = r.span(a)
        assert len(cards) >= need[0] and len(machines) >= need[1], (len(cards), len(machines))
    r.check_caps()
    assert r.d.counts.get("planned_pages") == ranks * 40 * BLOCKS


def test_without_striping_plans_stay_on_too_few_cards():
    """The same DEP16 burst with striping off (one task fills one arena first): the span check fails."""
    r = Rack(ctx=7, ranks=16, ctx_gib=64, local_gib=64, stripe=False)
    for k in range(16):
        r.request(f"q{k}", k, segs=40)
    answers = [r.plan(f"q{k}", k, step_s=0.05) for k in range(16)]
    short = [k for k, a in enumerate(answers) if len(r.span(a)[0]) < 10 or len(r.span(a)[1]) < 4]
    assert short  # what the striping prevents


def test_writes_yield_to_the_reads_a_card_forwards():
    """Engines of c1 load what c0 holds: c0's cards forward those reads (an EMA). A plan then takes from c0 only what
    its cards have left under the cap less the reads -- here nothing -- and goes elsewhere."""
    r = Rack(ctx=2, ranks=4, ctx_gib=64, local_gib=64, cards=1, card_bps=2e9, node_bps=4e9)
    c = r.request("held", 0, segs=8, ctx=0)  # its window and, by placement, its blocks: then a unit on c0
    a = r.plan("held", 0)
    r.send({"op": "copied", "peer": "gen0", "rid": "held", "tasks": [t[0] for t in a["tasks"]]})
    r.land_checks()
    hosts = {s.host.machine for s in r.d.segs.values() if s.host is not None}
    for i in range(8):  # 8 loads of 256 MiB each by c1's engines within a second
        rid = f"read{i}"
        r.ask({"op": "lookup", "peer": "ctx1", "rid": rid}, c + chain(rid, 8 * BLOCKS + 4, c)[8 * BLOCKS * H:])
        g = r.ask({"op": "bind", "peer": "ctx1", "rid": rid, "hit": 8 * BLOCKS, "win_pages": 0})
        assert g["status"] == "ok" and g["reads"]
        r.t += 0.05
    pp = r.check_caps()
    reads = {k: v for k, v in pp["reads_card"].items() if v}
    assert reads and set(reads) <= {f"{m}/0" for m in hosts - {"g0"}}
    r.request("next", 1, segs=8)
    b = r.plan("next", 1)
    assert b["status"] == "ok" and b["tasks"]
    for t in b["tasks"]:
        key = f"{t[4]}/0"
        assert t[4] == "g0" or pp["reads_card"].get(key, 0) < pp["cap_card"], (t[4], pp)
    r.check_caps()


def test_overflow_goes_local_then_wait_and_a_freed_card_takes_the_next():
    """One instance alone never exceeds a card's cap (W ranks x 1/W each); what fills cards is reads and the writers'
    limit. Here 8 ranks share one card of one machine (at most 4 writers of the instance): 4 go there, the next go to
    this machine's small arena, and the last wait; once the copies through the card ran, it takes a waiting rank."""
    r = Rack(ctx=1, ranks=8, ctx_gib=64, local_gib=2, cards=1)
    for k in range(8):
        r.request(f"q{k}", k, segs=32)
    answers = [r.plan(f"q{k}", k, step_s=0.05) for k in range(8)]
    status = [a["status"] for a in answers]
    remote = [k for k, a in enumerate(answers) if any(t[4] == "c0" for t in a["tasks"])]
    local = [k for k, a in enumerate(answers) if a["tasks"] and all(t[4] == "g0" for t in a["tasks"])]
    assert len(remote) == 4 and local and "wait" in status, (status, remote, local)
    for a in answers:
        if a["status"] == "wait":
            assert (a["quota_bytes"], a["quota_epoch"], a["tasks"]) == (0, 0, [])
    r.check_caps()
    assert r.d.counts.get("precopy_capped_wait", 0) >= 1 and r.d.counts.get("precopy_capped_local", 0) >= 1
    for k in remote:  # the copies through the card ran: it takes a waiting rank
        r.send({"op": "copied", "peer": f"gen{k}", "rid": f"q{k}", "tasks": [t[0] for t in answers[k]["tasks"]]})
    r.land_checks()
    waiting = [k for k, a in enumerate(answers) if a["status"] == "wait"]
    again = r.plan(f"q{waiting[0]}", waiting[0], step_s=0.05)
    assert again["status"] == "ok" and any(t[4] == "c0" for t in again["tasks"])
    r.check_caps()


def test_the_caps_hold_over_many_steps():
    """16 ranks, requests arriving over time; each rank writes per step at most the instance's quota_bytes in all and
    1/W of a card's and of a machine's cap through each (its gen-side buckets), over its queued tasks in turn. Every
    step's bytes through each card and into each machine stay under the caps; every large plan is striped."""
    rng = random.Random(7)
    step = 0.04
    r = Rack(ctx=7, ranks=16, ctx_gib=32, local_gib=32, debug=False)
    need = r.d.stripe_need("G")
    queues = {k: [] for k in range(16)}  # rank -> [[task, rid, {(machine, card): bytes left}]]
    pending = {}
    seq, worst, spans = 0, {"card": 0.0, "node": 0.0}, []
    for _ in range(300):
        for k in range(16):
            if rng.random() < 0.08:
                seq += 1
                rid = f"s{seq}"
                r.request(rid, k, segs=rng.randint(1, 24))
                pending[rid] = k
        for rid, k in list(pending.items()):
            a = r.plan(rid, k, step_s=step)
            if a["status"] != "ok":
                continue
            if sum(t[3] for t in a["tasks"]) >= 10 * BLOCKS and not any(t[4] == "g0" for t in a["tasks"]):
                spans.append(r.span(a))
            for t in a["tasks"]:
                share = {}
                for _, seg, _, n in t[6]:
                    key = (t[4], r.card(t[4], seg))
                    share[key] = share.get(key, 0) + n * kp.GRAIN_BYTES
                queues[k].append([t[0], rid, share])
            if not a["left"]:
                del pending[rid]
        card_cap, node_cap = 25e9 * step, 60e9 * step
        quota = r.d._step_bytes("G")
        written_card, written_node = {}, {}
        for k, q in queues.items():
            total, mine_card, mine_node = quota, {}, {}
            for task in list(q):  # its gen-side buckets: 1/W of each card and machine a step
                tid, rid, share = task
                for key, left in list(share.items()):
                    room = min(total, card_cap / 16 - mine_card.get(key, 0), node_cap / 16 - mine_node.get(key[0], 0))
                    if key[0] == "g0":
                        room = total
                    take = int(max(0, min(left, room)))
                    if not take:
                        continue
                    share[key] -= take
                    total -= take
                    mine_card[key] = mine_card.get(key, 0) + take
                    mine_node[key[0]] = mine_node.get(key[0], 0) + take
                    if key[0] != "g0":
                        written_card[key] = written_card.get(key, 0) + take
                        written_node[key[0]] = written_node.get(key[0], 0) + take
                if not any(share.values()):
                    q.remove(task)
                    r.send({"op": "copied", "peer": f"gen{k}", "rid": rid, "tasks": [tid]})
                if total <= 0:
                    break
        r.land_checks()
        assert all(v <= card_cap * (1 + 1e-9) for v in written_card.values()), written_card
        assert all(v <= node_cap * (1 + 1e-9) for v in written_node.values()), written_node
        worst["card"] = max([worst["card"]] + list(written_card.values()))
        worst["node"] = max([worst["node"]] + list(written_node.values()))
        r.check_caps()
        r.t += step
    assert worst["card"] >= card_cap / 16 and r.d.counts.get("planned_pages", 0) > 10000  # a full bucket somewhere
    bad = [(len(c), len(m)) for c, m in spans if len(c) < need[0] or len(m) < need[1]]
    assert spans and not bad, (len(spans), bad[:10])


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
