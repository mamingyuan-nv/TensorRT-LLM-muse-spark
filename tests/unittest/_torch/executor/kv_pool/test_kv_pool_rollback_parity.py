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
"""Rollback parity: the pool directory's lookup resumes where mainline's would, on a recorded AgentX sequence.

The M1x3 prep agent's sample of GL16-11 (job 2116487; its superseded_ends/export_sample.py), committed compacted
(data/kv_pool_rollback_sample.jsonl.gz: each query's block ids as runs of consecutive ids, tree ids anonymized; the
original, with `hashes` lists, is read just as well through KVPOOL_ROLLBACK_SAMPLE; KVPOOL_ROLLBACK_FULL=1: the whole
run's, FULL_ENV): 11 whole session trees, 2,112 requests in event order -- each request's query at its start (its
prompt's 64-token block ids) and its insert once its prompt is saved -- with the resume a mainline-like lookup gives
it: `resume_r10` (an end at most 10 blocks of 64 tokens -- 640 tokens, mainline's
TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL_TOKENS -- below the request's match point holds its window, so it resumes at
the match point; else the deepest end on its path).

The replay: one real Directory a tree (the client's cache-bust marker: trees share nothing), each 64-token block two
pool blocks of 32 tokens (chain hashes over the block ids), each insert a whole turn through the directory's protocol
(lookup, write bind, signatures, window, hand-off, the generation rank's pre-copies landing), each query a lookup with
the rank's rewind tail (20 blocks = 640 tokens) and max_end = blocks - 1. Each end registers with its own tail, as
its writer declares it: the blocks its request computed past the resume point its query got, at most 20
(ctx_side.end_tail) -- so the short turns' ends hold only their own tails. The pool's resume must be mainline's:
min(2 x resume_r10, blocks - 1) -- the share that differs is reported and must be at most 0.2 %; without the tail
(the ablation) it is the deepest end on the path, 2 x end_on_path, and the rewind requests differ."""

__extra_import_path__ = ["."]

import gzip
import hashlib
import json
import os

import pytest
from dataplane_fakes import load_kv_pool
from directory_fakes import Pool  # noqa: E402

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side import end_tail  # noqa: E402

pytestmark = pytest.mark.cpu_only

SAMPLE_ENV = "KVPOOL_ROLLBACK_SAMPLE"  # another sample of the same format (`hashes` lists or `runs`)
#: The whole run (blocker #7's parity, off unless 1): GL16-11's every tree and request -- 1,821 trees, 112,062
#: requests (data/kv_pool_rollback_full.jsonl.gz, the same export over every tree, compacted alike) -- instead of the
#: 11-tree sample; the report adds the scored window apart (phase "profiling"). Minutes, not seconds: the jhb CPU
#: runner's, not the laptop's suite.
FULL_ENV = "KVPOOL_ROLLBACK_FULL"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SAMPLE = os.environ.get(SAMPLE_ENV) or os.path.join(
    DATA, "kv_pool_rollback_full.jsonl.gz" if os.environ.get(FULL_ENV, "").strip() == "1" else
    "kv_pool_rollback_sample.jsonl.gz")
TAIL = 20  # pool blocks: 640 tokens of 32-token blocks (mainline's WINDOW_REWIND_TAIL_TOKENS=640)
SPLIT = 2  # pool blocks per 64-token dataset block


def pool_chain(tree: str, ids) -> bytes:
    """Chain hashes (16 B a block) of a request's prompt: SPLIT pool blocks per dataset block id, over its tree."""
    out, prev = bytearray(), hashlib.blake2b(tree.encode(), digest_size=16).digest()
    for i in ids:
        for half in range(SPLIT):
            prev = hashlib.blake2b(prev + int(i).to_bytes(8, "little", signed=True) + bytes([half]),
                                   digest_size=16).digest()
            out += prev
    return bytes(out)


def block_ids(e: dict) -> list:
    """A query's 64-token block ids: its `hashes`, or its `runs` ([first id, count] of consecutive ids)."""
    if "hashes" in e:
        return e["hashes"]
    return [first + i for first, count in e["runs"] for i in range(count)]


def register(pool: Pool, rid: str, c: bytes, tail=None) -> None:
    """A request's prompt saved: a turn that loads nothing (write bind), signs its blocks, writes its window, hands
    off, and the generation rank lands it: its end unit registered (rows that already exist stay), with its own tail
    (`win_tail`; None: the rank's)."""
    n = len(c) // 16
    pool.lookup(rid, c)
    answer, _ = pool.bind(rid, 0, 2, **({"win_tail": tail} if tail is not None else {}))
    pool.sign(rid, c, 0, n)
    if answer.get("write"):
        pool.win(rid, answer["write"])
    pool.handoff(rid, c, 0)
    pool.land_all(rid)
    pool.gen_end(rid)


def replay(path: str, tail: int):
    """Every tree of the sample through its own Directory; per query (pool resume, expected, no-tail expected), and
    per insert (with the tail) its own tail and whether its end registered whole."""
    rows, trees, tails = [], {}, []
    with gzip.open(path, "rt") as f:
        events = [json.loads(line) for line in f]
    by_tree = {}
    for e in events[1:]:
        by_tree.setdefault(e["tree"], []).append(e)
    for tree, evs in by_tree.items():
        pool = Pool(debug=False, segments=64, gps=8192, fa_grains=1, win_grains=1, segment_blocks=32)
        chains, resumed = {}, {}
        for e in evs:
            rid = f"r{e['idx']}"
            if e["ev"] == "query":
                c = chains[rid] = pool_chain(tree, block_ids(e))
                n = len(c) // 16
                got = pool.ask({"op": "lookup", "peer": "ctx0", "rid": rid, "max_end": n - 1,
                                **({"tail": tail} if tail else {})}, c)[0]
                want = min(SPLIT * int(e["resume_r10"]), n - 1)
                plain = min(SPLIT * int(e["end_on_path"]), n - 1)
                rows.append(dict(idx=e["idx"], n=n, got=int(got["resume"]), want=want, plain=plain,
                                 tail_unit=got.get("unit"), rollback=int(e.get("rollback_r10") or 0),
                                 phase=e.get("phase")))
                resumed[rid] = int(got["resume"])
            elif e["ev"] == "insert" and rid in chains:
                n = len(chains[rid]) // 16
                own = end_tail(TAIL, n, resumed[rid]) if tail else None  # what its turn computed, at most 20
                register(pool, rid, chains[rid], own)
                if own is not None:
                    tails.append((own, pool.unit(chains[rid], n) is not None))
        trees[tree] = dict(pool.d.counts)
    return rows, trees, tails


POOL_BLOCK_TOKENS = 32


def report(rows):
    """The share of resumes that differ from mainline's, the rewind requests served, and what the differences cost:
    blocks (and tokens, 32 a pool block) the pool resumes short of mainline (recomputed) or past it; with phases in
    the sample (the whole run's), the same for the scored ones."""
    diff = [r for r in rows if r["got"] != r["want"]]
    rolled = [r for r in rows if r["want"] != r["plain"]]
    short = sum(r["want"] - r["got"] for r in diff if r["got"] < r["want"])
    out = {"queries": len(rows), "differ": len(diff), "differ_share": round(len(diff) / max(1, len(rows)), 5),
           "rollback_queries": len(rolled), "rollback_got": sum(1 for r in rolled if r["got"] == r["want"]),
           "tail_resumes": sum(1 for r in rows if r["tail_unit"] is not None),
           "short_blocks": short, "short_tokens": short * POOL_BLOCK_TOKENS,
           "past_blocks": sum(r["got"] - r["want"] for r in diff if r["got"] > r["want"]),
           "mainline_tokens": sum(r["want"] for r in rows) * POOL_BLOCK_TOKENS,
           "examples": [{k: r[k] for k in ("idx", "n", "got", "want", "plain")} for r in diff[:8]]}
    phases = {r["phase"] for r in rows if r.get("phase")}
    if "profiling" in phases:  # the whole run's sample: the scored window apart
        scored = [r for r in rows if r.get("phase") == "profiling"]
        out["scored"] = {k: v for k, v in report([dict(r, phase=None) for r in scored]).items() if k != "examples"}
    return out


def test_the_pool_lookup_resumes_where_mainline_does_on_the_recorded_sequence():
    """With every end's own tail (the short turns' ends hold less than 20 blocks): the resumes still are mainline's."""
    rows, trees, ends = replay(SAMPLE, TAIL)
    tails = [t for t, _ in ends]
    out = dict(report(rows), ends=len(tails), short_tail_ends=sum(1 for t in tails if t < TAIL),
               short_tail_share=round(sum(1 for t in tails if t < TAIL) / max(1, len(tails)), 5),
               short_tail_registered=sum(1 for t, whole in ends if t < TAIL and whole),
               short_tail_given_up=sum(c.get("short_tail_ends", 0) for c in trees.values()),
               short_tail_hist={f"le_{b}": sum(1 for t in tails if t < TAIL and t <= b and t > b - 4)
                                for b in (3, 7, 11, 15, 19)})
    print("\nROLLBACK PARITY", json.dumps(out))
    assert out["rollback_queries"] > 50  # the sample holds the rewind pattern
    assert out["short_tail_ends"] > 0  # ... and short turns
    assert out["differ_share"] <= 0.002, out


def test_without_the_tail_every_rewind_request_resumes_shallower():
    """The ablation (TRTLLM_KV_POOL_REWIND_TAIL=0: no tail on the lookup): exact ends only -- never deeper than
    mainline, and shallower on every rewind request (and on a prompt whose own end is stored already: capped at
    blocks - 1, it falls back to the end before)."""
    rows, _, _ = replay(SAMPLE, 0)
    out = report(rows)
    print("\nROLLBACK PARITY (no tail)", json.dumps(out))
    assert out["tail_resumes"] == 0 and all(r["got"] <= r["want"] for r in rows)
    assert out["rollback_got"] == 0 and out["differ"] >= out["rollback_queries"]
