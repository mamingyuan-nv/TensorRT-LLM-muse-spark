# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Does the TEP8 router push's routing fold (step A) take 65..128-row decode calls, and what does each piece of the
F11 routing chain cost? (lab-run, scheme A S1 item 2)

    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _route_chain_probe.py --out DIR [--rows 48,64,72,96,128,136,248]

Not collected by pytest. TP8 over two trays, F11 decode environment (``MUSESPARK_OPEN_TEP8_ROUTER_PUSH=1`` and
``..._ROUTE=1`` come from the F11 defaults).

Per row count: the push's builds (threads per logit, resident clusters, clusters the call needs) and the routed
build's; whether ``router_push.logits_routed`` returns the selection (step A) for a ``MuseSparkOpenRoutingMethod``
as the model builds it (memo on, ``FULL_ROUTING_ALL_BATCHES`` / ``TORCH_ORDER`` from the environment) -- eagerly and
under capture; and microseconds per layer (CUDA graph of ``--layers`` layers, each its own 1 MiB-per-rank router
weight, PDL on) of: ``push`` (logits only), ``push+apply`` (logits, then ``routing.apply`` -> ``_full_routing_kernel``
where the method runs it), ``routed`` (``logits_routed``; ``apply`` hits the memo when step A took the call), and
``apply`` alone on fixed logits. Step A's selection and weights are compared byte for byte with ``apply``'s.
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
    del g
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="48,64,72,96,128,136,248")
    ap.add_argument("--layers", type=int, default=16)
    a = ap.parse_args()
    h = Harness(tag="route_chain")
    os.makedirs(a.out, exist_ok=True)
    push_mod = importlib.import_module(F11 + ".ops.moe.router_push")
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenRoutingMethod

    dev = h.device
    g = h.generator("route_chain", 0, 0, rank=0)
    bias = (torch.randn(EXPERTS, device=dev, generator=g) * 0.01).float()
    routing = MuseSparkOpenRoutingMethod(top_k=8, num_experts=EXPERTS, callable_e_score_correction_bias=lambda: bias,
                                         renorm_eps=1e-20)
    L = a.layers
    weights = [(torch.randn(EXPERTS, HIDDEN, device=dev, generator=g) * 0.02).float().contiguous() for _ in range(L)]
    scale = 2.5
    rows_list = [int(x) for x in a.rows.split(",")]
    results = []

    def emit(row):
        if h.rank == 0:
            print("PROBE " + json.dumps(row), flush=True)
            results.append(row)

    emit(dict(what="env", route_armed=bool(push_mod.route_armed()), tep8_min_rows=push_mod.TEP8_MIN_ROWS,
              tep8_max_rows=push_mod.TEP8_MAX_ROWS, route_row_max=push_mod.ROUTE_ROW_MAX,
              route_min_rows=push_mod.ROUTE_MIN_ROWS, all_batches=routing._full_routing_all_batches,
              torch_order=routing._full_routing_torch_order, memo=routing._memo_enabled))
    for rows in rows_list:
        xs = [(torch.randn(rows, HIDDEN, device=dev, generator=h.generator("route_x", rows, l, rank=0)) * 0.5)
              .to(torch.bfloat16) for l in range(L)]
        # eager: does step A take the call?
        res = push_mod.logits_routed(h.mapping, xs[0], weights[0], scale, routing)
        torch.cuda.synchronize()
        info = dict(rows=rows)
        if res is None:
            emit(dict(info, what="declined", note="push declined the call (outside its rows)"))
            continue
        out, sel, wts = res
        push = push_mod._PUSH.get(dev.index)
        info.update(builds=[dict(tpl=k.tpl, max_clusters=k.max_clusters, clusters=k.clusters(rows), fits=k.fits(rows))
                            for k in push.kernels])
        rb = push.route_kernel
        if rb is not None:
            info.update(routed_build=dict(regs=rb.regs, local_bytes=rb.local_bytes, max_clusters=rb.max_clusters,
                                          clusters=rb.clusters(rows), fits=rb.fits(rows)))
        info.update(eligible=bool(push_mod.route_eligible(routing, rows)), step_a_eager=sel is not None)
        if sel is not None:
            routing.clear_routing_memo()
            ref_sel, ref_w = routing.apply(out.clone())
            torch.cuda.synchronize()
            info.update(step_a_bits_equal=bool(torch.equal(ref_sel, sel) and
                                               torch.equal(ref_w.view(torch.int32), wts.view(torch.int32))))
        # under capture
        cap = {}

        def routed_chain():
            for l in range(L):
                r = push_mod.logits_routed(h.mapping, xs[l], weights[l], scale, routing)
                o, s_, w_ = r
                cap["step_a"] = s_ is not None
                if s_ is not None:
                    routing._routing_memo = (o, None, s_, w_)
                routing.apply(o)
                routing.clear_routing_memo()

        def push_apply_chain():
            for l in range(L):
                o = push_mod.logits(h.mapping, xs[l], weights[l], scale)
                routing.apply(o)
                routing.clear_routing_memo()

        def push_chain():
            for l in range(L):
                push_mod.logits(h.mapping, xs[l], weights[l], scale)

        fixed = [push_mod.logits(h.mapping, xs[l], weights[l], scale).clone() for l in range(L)]
        torch.cuda.synchronize()

        def apply_chain():
            for l in range(L):
                routing.apply(fixed[l])
                routing.clear_routing_memo()

        t = {}
        for name, fn in (("push", push_chain), ("push+apply", push_apply_chain), ("routed", routed_chain),
                         ("apply", apply_chain)):
            us = graph_us(h, fn)
            t[name] = [round(x / L, 3) for x in h.allgather(us)]
        info.update(step_a_captured=cap.get("step_a"), us_per_layer_by_rank=t,
                    us_per_layer_max={k: max(v) for k, v in t.items()})
        emit(dict(info, what="rows"))
        h.barrier()
    if h.rank == 0:
        with open(os.path.join(a.out, "probe.jsonl"), "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    h.barrier()


if __name__ == "__main__":
    main()
