# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Does the side-stream pool branch slow the router push on 33..128-row steps? (lab-run, scheme A S1 item 2)

    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _route_side_probe.py --out DIR [--rows 112,128,64,48]

Not collected by pytest. TP8 over two trays, F11 decode environment. Per layer (``--layers``, a multiple of 3, each
with its own router weight and pool slice), after a predecessor that writes the step's normalized hidden ``x`` on
the main stream (a copy, standing in for the post-attention hop):

* route: ``router_push.logits_routed`` (F11's router: push, step A where it takes the call) and
  ``routing.apply`` (``_full_routing_kernel`` where step A did not);
* pool: the rank's pool slice published by the served producer (``projection_publish``: split-K into the multicast
  slot, one launch; 65+ rows the WIDE_ONE launch) and ``pool_publish_rmsnorm_fp4quant`` on it.

Modes (one CUDA graph of all layers each; microseconds per layer, every rank):
``route`` / ``pool`` alone; ``concurrent`` (pool on a side stream forked after the predecessor and joined after the
route -- the served schedule); ``serial`` (route then pool on the main stream); ``pool_first`` (pool then route).
Outputs of every mode are compared byte for byte with ``serial``'s (logits, selection, weights, FP4 payload, scales).
"""

from __future__ import annotations

import argparse
import hashlib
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
POOL = 4096
EPS = 1e-5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="112,128,64,48")
    ap.add_argument("--layers", type=int, default=15)
    a = ap.parse_args()
    if a.layers % 3:
        raise SystemExit("--layers must be a multiple of 3 (the publish transport's buffer cycle)")
    h = Harness(tag="route_side")
    os.makedirs(a.out, exist_ok=True)
    push_mod = importlib.import_module(F11 + ".ops.moe.router_push")
    pub = importlib.import_module(F11 + ".ops.comm.projection_publish")
    quant = importlib.import_module(F11 + ".ops.comm.pool_publish_fp4quant")
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenRoutingMethod

    dev = h.device
    L = a.layers
    cols = pub.local_columns(POOL, h.world)
    g = h.generator("route_side", 0, 0, rank=0)
    bias = (torch.randn(EXPERTS, device=dev, generator=g) * 0.01).float()
    routing = MuseSparkOpenRoutingMethod(top_k=8, num_experts=EXPERTS, callable_e_score_correction_bias=lambda: bias,
                                         renorm_eps=1e-20)
    wr = [(torch.randn(EXPERTS, HIDDEN, device=dev, generator=g) * 0.02).float().contiguous() for _ in range(L)]
    gp = h.generator("route_side_pool", 0, 0)
    wp = [(torch.randn(cols, HIDDEN, device=dev, generator=gp) * 0.02).to(torch.bfloat16).contiguous()
          for _ in range(L)]
    gain = (torch.rand(POOL, device=dev, generator=g) * 0.2 + 0.9).to(torch.bfloat16)
    gscale = torch.tensor([448.0 * 6.0 / 8.0], device=dev, dtype=torch.float32)
    transport = pub.PublishTransport(h.mapping, cols, max_rows=128)
    side = torch.cuda.Stream(device=dev)
    results = []

    def emit(row):
        if h.rank == 0:
            print("SIDE " + json.dumps(row), flush=True)
            results.append(row)

    for rows in [int(x) for x in a.rows.split(",")]:
        xs = [(torch.randn(rows, HIDDEN, device=dev, generator=h.generator("route_side_x", rows, l, rank=0)) * 0.5)
              .to(torch.bfloat16) for l in range(L)]
        xc = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
        outs = {}
        info = dict(rows=rows, layers=L,
                    pool_producer="splitk" if pub._splitk_tactic(xs[0][: min(rows, 64)], wp[0],
                                                                transport.slot(0, min(rows, 64))) else "cublas")

        def route(l, keep):
            r = push_mod.logits_routed(h.mapping, xc, wr[l], 2.5, routing)
            if r is None:
                raise RuntimeError(f"router push declined {rows} rows")
            o, s_, w_ = r
            if s_ is None:
                s_, w_ = routing.apply(o)
            routing.clear_routing_memo()
            keep["route"].append((o, s_, w_))

        def pool(l, keep):
            buf = l % 3
            slot = transport.slot(buf, rows)
            if rows <= 64:
                pub.publish_projection(xc, wp[l], slot)
            elif not pub.publish_projection_chunked(xc, wp[l], slot):
                raise RuntimeError(f"pool publish declined {rows} rows")
            fp4, sc = quant.pool_publish_rmsnorm_fp4quant(transport, buf, rows, gain, gscale, EPS)
            keep["pool"].append((fp4, sc))

        def run(mode):
            keep = {"route": [], "pool": []}
            main = torch.cuda.current_stream(dev)
            for l in range(L):
                xc.copy_(xs[l])
                if mode == "route":
                    route(l, keep)
                elif mode == "pool":
                    pool(l, keep)
                elif mode == "serial":
                    route(l, keep)
                    pool(l, keep)
                elif mode == "pool_first":
                    pool(l, keep)
                    route(l, keep)
                elif mode == "concurrent":
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        pool(l, keep)
                    route(l, keep)
                    main.wait_stream(side)
                elif mode == "concurrent_rf":
                    # the same two branches, the route captured (and so launched) first: the pool forks from an
                    # event recorded before the route, so the branches stay independent
                    ev = torch.cuda.Event()
                    ev.record(main)
                    route(l, keep)
                    side.wait_event(ev)
                    with torch.cuda.stream(side):
                        pool(l, keep)
                    main.wait_stream(side)
            return keep

        us = {}
        for mode in ("serial", "concurrent", "concurrent_rf", "pool_first", "route", "pool"):
            try:
                keep = run(mode)  # eager (builds what it needs)
                torch.cuda.synchronize()
                run(mode)
                torch.cuda.synchronize()
                h.barrier()
                gph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gph):
                    keep = run(mode)
                h.barrier()
                gph.replay()
                torch.cuda.synchronize()
                outs[mode] = {k: [tuple(t.clone() for t in item) for item in v] for k, v in keep.items()}
                times = []
                for _ in range(5):
                    h.comm.Barrier()
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    for _ in range(20):
                        gph.replay()
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e) * 1000.0 / 20 / L)
                us[mode] = [round(x, 3) for x in h.allgather(statistics.median(times))]
                del gph
            except Exception as exc:  # noqa: BLE001
                us[mode] = repr(exc)[:300]
            torch.cuda.synchronize()
            h.barrier()

        def same(m):
            ref, got = outs.get("serial"), outs.get(m)
            if ref is None or got is None:
                return None
            ok = True
            for key in ("route", "pool"):
                for x, y in zip(ref[key], got[key]):
                    for p, q in zip(x, y):
                        ok = ok and torch.equal(p.view(torch.uint8), q.view(torch.uint8))
            return bool(all(h.allgather(ok)))

        def sha(m):
            got = outs.get(m)
            if got is None:
                return None
            hsh = hashlib.sha256()
            for key in ("route", "pool"):
                for item in got[key]:
                    for t in item:
                        hsh.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            return h.allgather(hsh.hexdigest()[:16])

        emit(dict(info, sha_serial_by_rank=sha("serial"), us_per_layer_by_rank=us,
                  us_per_layer_max={k: (max(v) if isinstance(v, list) else v) for k, v in us.items()},
                  bits_equal_serial={m: same(m) for m in ("concurrent", "concurrent_rf", "pool_first")}))
    if h.rank == 0:
        with open(os.path.join(a.out, "route_side.jsonl"), "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    h.barrier()


if __name__ == "__main__":
    # the served pool producer publishes only outside autograd (projection_publish._splitk_tactic), as the engine runs
    with torch.inference_mode():
        main()
