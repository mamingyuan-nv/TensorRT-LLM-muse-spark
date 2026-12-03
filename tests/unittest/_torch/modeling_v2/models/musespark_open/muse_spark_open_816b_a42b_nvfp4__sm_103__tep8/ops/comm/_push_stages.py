# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the time of the TEP8 router push (``tp_router_push``) goes at 33..128 rows (lab-run, scheme A S1 item 2).

    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _push_stages.py --out DIR [--rows 48,64,96,112,128]

Not collected by pytest. TP8 over two trays, F11 decode environment. The push's own timing build (``TIMING=1``: each
CTA stores the global timer at 8 points; the arithmetic is the served build's) runs in a CUDA graph of ``--layers``
pushes, each over its own 1 MiB-per-rank router weight, PDL on (each push's predecessor is the previous push).

Per call, on this rank's clock, with ``prev`` = the previous push's last store:
  s0 start (min over CTAs) / s1 dependency released (max) / s2 activation tile in shared memory (max) / s3 FMA tree
  done (max) / s4 cluster DSMEM exchange done (max) / s5 leaders: K-split sum, multiplier, multicast publish (max over
  cluster leaders) / s6 block leaders (expert group 0): the block's [16, 256] logits all arrived (max) / s7 their
  stores done (max).
Also: microseconds per push of the timing build and of the served build (graph, every rank).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _transport_harness import Harness  # noqa: E402

F11 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
HIDDEN = 8192
EXPERTS = 256


def graph_us(h, fn, replays=20, repeats=5):
    fn()
    fn()
    h.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    h.barrier()
    times = []
    for _ in range(repeats):
        h.comm.Barrier()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(replays):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / replays)
    return statistics.median(times), g


def stages(tim: torch.Tensor, cl: int, neg: int) -> list:
    """Per call (row of ``tim``: [grid * 8] u64): the stage times, or None."""
    out = []
    prev_end = None
    for l in range(tim.shape[0]):
        t = tim[l].view(-1, 8).double()
        grid = t.shape[0]
        idx = torch.arange(grid)
        s0 = t[:, 0]
        ok = s0 > 0
        base = s0[ok].min()
        lo, hi = base - 1e3, base + 1e6  # plausible window (ns)

        def pick(col, mask):
            v = t[mask & ok, col]
            v = v[(v > lo) & (v < hi)]
            return float(v.max()) if v.numel() else float("nan")

        everyone = torch.ones(grid, dtype=torch.bool)
        leader = (idx % cl) == 0
        block_leader = leader & (((idx // cl) % neg) == 0)
        d = dict(s0=float(base), s1=pick(1, everyone), s2=pick(2, everyone), s3=pick(3, everyone),
                 s4=pick(4, everyone), s5=pick(5, leader), s6=pick(6, block_leader), s7=pick(7, block_leader))
        if prev_end is not None:
            out.append({k: (v - prev_end) / 1e3 for k, v in d.items()})
        prev_end = d["s7"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="48,64,96,112,128")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--clusters", default="8", help="K splits per 16-row cluster to run (8 = the TEP8 default); "
                    "every one is compared byte for byte with the first")
    a = ap.parse_args()
    h = Harness(tag="push_stages")
    os.makedirs(a.out, exist_ok=True)
    push_mod = importlib.import_module(F11 + ".ops.moe.router_push")
    dev = h.device
    L = a.layers
    g = h.generator("push_stages", 0, 0, rank=0)
    weights = [(torch.randn(EXPERTS, HIDDEN, device=dev, generator=g) * 0.02).float().contiguous() for _ in range(L)]
    scale = 2.5
    results = []
    pushes = {}
    for cl in [int(x) for x in a.clusters.split(",")]:
        pushes[cl] = push_mod.RouterPush.from_mapping(h.mapping, dev, cluster=cl)
    for rows in [int(x) for x in a.rows.split(",")]:
        xs = [(torch.randn(rows, HIDDEN, device=dev, generator=h.generator("push_x", rows, l, rank=0)) * 0.5)
              .to(torch.bfloat16) for l in range(L)]
        first = None
        for cl, push in pushes.items():
            k = push.build_for(rows)
            if k is None:
                if h.rank == 0:
                    print("PUSH " + json.dumps(dict(rows=rows, cluster=cl, declined=True)), flush=True)
                continue
            grid = k.clusters(rows) * k.cluster
            neg = push_mod.EXPERTS // h.world // 16
            tim = torch.zeros(L, grid * 8, dtype=torch.int64, device=dev)
            outs = [torch.empty(rows, EXPERTS, dtype=torch.float32, device=dev) for _ in range(L)]

            def served():
                for l in range(L):
                    push(xs[l], weights[l], scale, out=outs[l])

            def timed():
                for l in range(L):
                    push(xs[l], weights[l], scale, out=outs[l], timing=tim[l])

            us_served, gs = graph_us(h, served)
            ref = [o.clone() for o in outs]
            if first is None:
                first = ref
            same_first = all(torch.equal(r.view(torch.int32), o.view(torch.int32)) for r, o in zip(first, ref))
            us_timed, gt = graph_us(h, timed)
            same = all(torch.equal(r.view(torch.int32), o.view(torch.int32)) for r, o in zip(ref, outs))
            per = []
            for _ in range(5):
                tim.zero_()
                torch.cuda.synchronize()
                h.comm.Barrier()
                gt.replay()
                torch.cuda.synchronize()
                per.extend(stages(tim.cpu(), k.cluster, neg))
            med = {key: round(statistics.median(p[key] for p in per), 3) for key in per[0]}
            row = dict(rows=rows, cluster=k.cluster, grid=grid, tpl=k.tpl, neg=neg, max_clusters=k.max_clusters,
                       regs=k.regs, smem=k.smem, timed_bits_equal=bool(all(h.allgather(same))),
                       bits_equal_first_cluster=bool(all(h.allgather(same_first))),
                       us_served=[round(x / L, 3) for x in h.allgather(us_served)],
                       us_timed=[round(x / L, 3) for x in h.allgather(us_timed)],
                       stages_by_rank=h.allgather(med))
            if h.rank == 0:
                print("PUSH " + json.dumps(row), flush=True)
                results.append(row)
            del gs, gt
            torch.cuda.synchronize()
            h.barrier()
    if h.rank == 0:
        with open(os.path.join(a.out, "push_stages.jsonl"), "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    h.barrier()


if __name__ == "__main__":
    main()
