# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank certification matrix of the dep8 all-to-all entries (lab-run: MNNVL, one MPI rank per GPU).

    srun -N1 --ntasks-per-node=4 --mpi=pmix python3 _a2a_op_matrix.py --out DIR      (EP4, one node)
    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _a2a_op_matrix.py --out DIR      (EP8, two nodes)

The entries are collectives over a symmetric MNNVL workspace, which needs an MPI world of one rank
per GPU (``MnnvlMemory`` splits ``mpi_comm()``); CI has no such group, so this is not collected by
pytest (leading underscore, no ``test_`` names). One real ``NVLinkOneSided`` workspace (256 experts,
top 8, 8,192 tokens per rank, BF16 combine rows of 4,096), re-classed by the target's own load
installers (``a2a_decode``, ``a2a_context_combine``) on a one-layer stand-in shell. Inputs are a
pure function of (case, source rank), so every rank regenerates any source's tokens and the
references need no gather; the expert stage is a stub whose BF16 output row is a hash of the row's
received bytes and the expert rank, written into the combine region (the finalize-in-workspace
layout), so a token's contribution is the same whatever slot a protocol put it in.

Checks (RESULT lines from rank 0, each the AND over ranks; a VERDICT line and file at the end):

* cells: every ``CELLS`` entry of ``a2a_v2_dispatch``, ``a2a_v2_combine`` (tokens per rank 1, 32,
  128, hot rank, uneven with zero-token ranks) and ``a2a_ctx_combine`` (129, 1,792, 8,000, 8,192, hot,
  uneven 8,000 / 6,000 / 4,000 with zero-token ranks): the round runs on the expected kernels; the
  output equals the reference (the stock FP32 tree, rounded once) bitwise and equals the same round
  on the stock kernels bitwise; at v2 rounds the receive layout (every payload, every source, the
  sanitized empty slots) and this rank's ``topk_target_ranks`` / ``topk_send_indices`` equal the
  dispatch reference exactly;
* graph: a v2 round (32 per rank) and stock + persistent-combine rounds (256, 1,792 per rank)
  captured in CUDA graphs, replayed on new inputs: bitwise the eager round and the reference;
* abandon: a v2 dispatch without its combine, ``reset_state`` on every rank (the epoch resync),
  then v2 and stock rounds: all correct, no hang;
* interleave: ``--rounds`` rounds with random per-rank counts 0..300 (shared seed) and random
  routing on the target's choice, each bitwise the same round on the stock kernels and the
  reference; the kernel pairs taken are tallied;
* agreed load: every rank holds the same library digests; a build failure on one rank (injected)
  raises on every rank.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
import zlib

sys.dont_write_bytecode = True

import torch  # noqa: E402
from mpi4py import MPI  # noqa: E402

COMM = MPI.COMM_WORLD
RANK, EP = COMM.Get_rank(), COMM.Get_size()
torch.cuda.set_device(RANK % torch.cuda.device_count())

D8 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
HIDDEN, EXPERTS, TOPK, MAX_TOKENS = 4096, 256, 8, 8192
FAILS = []


def emit(**kw):
    if RANK == 0:
        print("RESULT " + json.dumps(kw), flush=True)


def everywhere(ok: bool) -> bool:
    return all(COMM.allgather(bool(ok)))


def check(ok: bool, what: str) -> bool:
    ok = everywhere(ok)
    if not ok:
        FAILS.append(what)
    return ok


def art_of(spec_tokens):
    if spec_tokens == "uneven":
        return ([32, 0, 7, 1, 19, 0, 5, 3] if EP == 8 else [32, 0, 7, 19])[:EP]
    if spec_tokens == "uneven_ctx":
        return ([8000, 0, 6000, 4000, 0, 8000, 1, 129] if EP == 8 else [8000, 0, 6000, 4000])[:EP]
    return [int(spec_tokens)] * EP


def source_inputs(case, src, tokens, routing):
    """Rank ``src``'s four payloads in ``case``: NVFP4 bytes, block-scale bytes, top-8 ids, BF16 scales."""
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(f"{case}/{src}".encode()) & 0x7FFFFFFF)
    x = torch.randint(0, 256, (tokens, 2048), generator=gen, device="cuda", dtype=torch.uint8)
    sf = torch.randint(0, 256, (tokens, 256), generator=gen, device="cuda", dtype=torch.uint8)
    pool = EXPERTS // EP if routing == "one_rank" else EXPERTS  # one_rank: every expert in rank 0's window
    ids = torch.rand(tokens, pool, generator=gen, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32).contiguous()
    scales = torch.rand(tokens, TOPK, generator=gen, device="cuda").to(torch.bfloat16)
    return x, sf, ids, scales


def targets_and_keep(ids):
    from importlib import import_module

    target = import_module(f"{D8}.ops.comm.a2a_v2_dispatch").target_ranks(ids, EXPERTS, EP)
    keep = torch.ones_like(target, dtype=torch.bool)
    for k in range(1, TOPK):
        keep[:, k] = (target[:, k : k + 1] != target[:, :k]).all(dim=1)
    return target, keep


def stub_rows(keys, rank_of_row, rows_from=0):
    """The expert stub: a BF16 row of HIDDEN values from a 31-bit hash of (row key, expert rank, column)."""
    cols = torch.arange(HIDDEN, device="cuda", dtype=torch.int64)
    h = ((keys & 0x7FFFFFFF)[:, None] * 1103515245 + cols[None, :] * 12345 + rank_of_row[:, None] * 2654435761) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    h = h ^ (h >> 16)
    return (((h % 4096) - 2048).to(torch.float32) / 256.0).to(torch.bfloat16)


def row_keys(x):
    """A token's key: its first 8 payload bytes as an int64 (the stub sees only received bytes)."""
    return x[:, :8].contiguous().view(torch.int64).reshape(-1)


def stub_into(region, recv_x, recv_ids):
    """This rank's expert stage: region[s, j] = stub(key(received row), this rank), zero for empty slots."""
    valid = recv_ids[:, 0] >= 0
    keys = row_keys(recv_x)
    me = torch.full_like(keys, RANK)
    step = 8192
    for i in range(0, region.shape[0], step):
        rows = stub_rows(keys[i : i + step], me[i : i + step])
        region[i : i + step] = torch.where(valid[i : i + step, None], rows, torch.zeros_like(rows))


def combine_reference(x, ids):
    """out[t] = the stock tree over k of stub(key(x_t), owner of expert k) for the first k per owner."""
    target, keep = targets_and_keep(ids)
    keys = row_keys(x)
    out = torch.empty((x.shape[0], HIDDEN), dtype=torch.bfloat16, device="cuda")
    step = 1024
    for i in range(0, x.shape[0], step):
        t = target[i : i + step]
        n = t.shape[0]
        k64 = keys[i : i + step].repeat_interleave(TOPK)
        parts = stub_rows(k64, t.reshape(-1)).float().view(n, TOPK, HIDDEN)
        p = torch.where(keep[i : i + step, :, None], parts, torch.zeros_like(parts))  # a dropped k adds +0.0
        out[i : i + step] = (((p[:, 0] + p[:, 1]) + (p[:, 2] + p[:, 3])) + ((p[:, 4] + p[:, 5]) + (p[:, 6] + p[:, 7]))).to(
            torch.bfloat16
        )
    return out


def check_v2_dispatch(case, art, routing, recv, comm):
    """The v2 receive layout and this rank's routing words, exactly (slots in token order)."""
    rmax = max(art)
    rx, rsf, rids, rsc = (t.view(EP, rmax, -1) for t in recv)
    ok = True
    for src in range(EP):
        x, sf, ids, sc = source_inputs(case, src, art[src], routing)
        target, keep = targets_and_keep(ids)
        mine = ((target == RANK) & keep).any(dim=1)
        idx = mine.nonzero().flatten()
        n = idx.numel()
        ok &= torch.equal(rx[src, :n], x[idx]) and torch.equal(rsf[src, :n], sf[idx])
        ok &= torch.equal(rids[src, :n], ids[idx]) and torch.equal(rsc[src, :n].view(torch.int16), sc[idx].view(torch.int16))
        ok &= bool((rids[src, n:] == -1).all())
    x, sf, ids, sc = source_inputs(case, RANK, art[RANK], routing)
    target, keep = targets_and_keep(ids)
    L = ids.shape[0]
    if L:
        want_t = torch.where(keep, target, torch.full_like(target, -1)).to(torch.int32)
        slot = torch.full_like(target, -1)
        for r in range(EP):
            hit = (target == r) & keep
            order = torch.cumsum(hit.any(dim=1).to(torch.int64), 0) - 1
            slot = torch.where(hit, order[:, None].expand_as(slot), slot)
        state = comm._workspace_state["d8_a2a_v2_sync"]
        off_t, off_s = state["topk_offsets"]
        row = comm.workspace[comm.ep_rank]
        got_t = row[off_t : off_t + L * TOPK * 4].view(torch.int32).view(L, TOPK)
        got_s = row[off_s : off_s + L * TOPK * 4].view(torch.int32).view(L, TOPK)
        ok &= torch.equal(got_t, want_t) and torch.equal(got_s, slot.to(torch.int32))
    return bool(ok)


def run_round(comm, case, art, routing, mode="auto"):
    """One dispatch -> stub -> combine round on this rank; ``mode`` "stock" disables the target's kernels."""
    x, sf, ids, sc = source_inputs(case, RANK, art[RANK], routing)
    saved = (comm._d8_protocols, comm._d8_combines)
    if mode == "stock":
        comm._d8_protocols, comm._d8_combines = (), ()
    try:
        recv = comm.dispatch(x, sf, ids, sc, list(art), use_dp_padding=False)
        layout_ok = None
        if mode == "auto" and comm._dispatch_state.get("d8_protocol") is not None:
            layout_ok = check_v2_dispatch(case, art, routing, recv, comm)
        rmax = max(art)
        region = comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(EP * rmax, HIDDEN)
        stub_into(region, recv[0], recv[2])
        comm.payload_in_workspace = True
        out = comm.combine(region, all_rank_max_num_tokens=rmax)
        comm.payload_in_workspace = False
        torch.cuda.synchronize()
        return out.clone(), comm._d8_last_round, layout_ok, (x, ids)
    finally:
        comm._d8_protocols, comm._d8_combines = saved


def bits_equal(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def cell_round(comm, entry, cell, expect):
    case = f"{entry}/{cell.why}"
    art = art_of(cell.spec["tokens"])
    routing = cell.spec["routing"]
    out, pair, layout_ok, (x, ids) = run_round(comm, case, art, routing)
    ref = combine_reference(x, ids)
    out_s, pair_s, _, _ = run_round(comm, case, art, routing, mode="stock")
    row = dict(what="cell", entry=entry, cell=cell.why, art=art, routing=routing, kernels=list(pair),
               kernels_ok=check(tuple(pair) == expect, f"{case}: kernels {pair} != {expect}"),
               eq_reference=check(bits_equal(out, ref), f"{case}: != reference"),
               eq_stock=check(bits_equal(out, out_s) and pair_s == ("stock", "stock"), f"{case}: != stock"),
               finite=check(bool(torch.isfinite(out.float()).all()), f"{case}: not finite"))
    if expect[0] != "stock":
        row["layout_exact"] = check(bool(layout_ok), f"{case}: receive layout / routing words")
    emit(**row)


def graph_round(comm, name, rows, expect):
    art = [rows] * EP
    static = list(source_inputs(f"graph/{name}/0", RANK, rows, "uniform"))
    run_round(comm, f"graph/{name}/0", art, "uniform")  # eager warm-up on the same shapes
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    COMM.Barrier()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        recv = comm.dispatch(*static, art, use_dp_padding=False)
        region = comm.get_combine_payload_tensor_in_workspace(rows, HIDDEN, torch.bfloat16).view(EP * rows, HIDDEN)
        stub_into(region, recv[0], recv[2])
        comm.payload_in_workspace = True
        out = comm.combine(region, all_rank_max_num_tokens=rows)
        comm.payload_in_workspace = False
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    captured_pair = comm._d8_last_round
    ok = tuple(captured_pair) == expect
    for salt in (1, 2):
        fresh = source_inputs(f"graph/{name}/{salt}", RANK, rows, "uniform")
        for buf, val in zip(static, fresh):
            buf.copy_(val)
        torch.cuda.synchronize()
        COMM.Barrier()
        graph.replay()
        torch.cuda.synchronize()
        replayed = out.clone()
        eager, _, _, (x, ids) = run_round(comm, f"graph/{name}/{salt}", art, "uniform")
        ok &= bits_equal(replayed, eager) and bits_equal(replayed, combine_reference(x, ids))
    del graph
    emit(what="graph", case=name, rows=rows, kernels=list(captured_pair),
         replay_eq_eager_and_reference=check(ok, f"graph {name}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=60)
    args = ap.parse_args()
    t0 = time.time()
    import importlib

    import tensorrt_llm  # noqa: F401
    from tensorrt_llm._mnnvl_utils import MnnvlMemory
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
    from tensorrt_llm.mapping import Mapping

    d8 = types.SimpleNamespace(
        dispatch=importlib.import_module(f"{D8}.dispatch"),
        comm=importlib.import_module(f"{D8}.comm"),
        a2a_decode=importlib.import_module(f"{D8}.kernels.a2a_decode"),
        a2a_ctx=importlib.import_module(f"{D8}.kernels.a2a_context_combine"),
        library=importlib.import_module(f"{D8}.ops.comm._a2a.library"),
        v2d=importlib.import_module(f"{D8}.ops.comm.a2a_v2_dispatch"),
        v2c=importlib.import_module(f"{D8}.ops.comm.a2a_v2_combine"),
        ctxc=importlib.import_module(f"{D8}.ops.comm.a2a_ctx_combine"),
    )
    MnnvlMemory.initialize()
    mapping = Mapping(world_size=EP, rank=RANK, tp_size=EP, moe_ep_size=EP, enable_attention_dp=True, gpus_per_node=4)
    nos = NVLinkOneSided(mapping, EXPERTS, TOPK, MAX_TOKENS, hidden_size=HIDDEN, dtype=torch.bfloat16)
    shell = types.SimpleNamespace(
        llm=types.SimpleNamespace(model=types.SimpleNamespace(
            layers=[types.SimpleNamespace(feed_forward=types.SimpleNamespace(experts=types.SimpleNamespace(comm=nos)))]
        )),
        model_config=types.SimpleNamespace(mapping=mapping),
    )
    plan = d8.dispatch.plan_of("a2a_context_combine")
    d8.a2a_decode.install(shell, plan)
    d8.a2a_ctx.install(shell, plan)
    comm = nos
    v2, ctx = d8.library.a2a_v2(), d8.library.a2a_ctx()
    digests = COMM.allgather((v2.digest, ctx.digest))
    emit(what="setup", ep=EP, node=os.uname().nodename, cls=type(comm).__name__,
         protocols=[p.name for p in comm._d8_protocols], combines=[k.name for k in comm._d8_combines],
         digests=digests[0], torch_extensions_dir=os.environ.get("TORCH_EXTENSIONS_DIR"),
         agreed_digests=check(len(set(digests)) == 1, "library digests differ across ranks"),
         secs=round(time.time() - t0, 1))

    # Agreed load, negative control: a build failure injected on rank 1 raises on every rank.
    real = d8.library.library
    d8.library.library = (lambda key: (_ for _ in ()).throw(RuntimeError("injected build failure"))) if RANK == 1 else real
    try:
        d8.library.load_agreed(mapping, "a2a_v2")
        raised = False
    except RuntimeError as exc:
        raised = "failed to load on at least one rank" in str(exc)
    finally:
        d8.library.library = real
    emit(what="agreed_load_negative", injected_rank=1, raised_everywhere=check(raised, "agreed load: a rank went on"))

    for entry, module, expect in (
        ("a2a_v2_dispatch", d8.v2d.a2a_v2_dispatch, ("a2a_v2", "a2a_v2")),
        ("a2a_v2_combine", d8.v2c.a2a_v2_combine, ("a2a_v2", "a2a_v2")),
        ("a2a_ctx_combine", d8.ctxc.a2a_ctx_combine, ("stock", "a2a_ctx")),
    ):
        for cell in module.CELLS:
            cell_round(comm, entry, cell, expect)

    graph_round(comm, "v2_decode32", 32, ("a2a_v2", "a2a_v2"))
    graph_round(comm, "ctx_bucket256", 256, ("stock", "a2a_ctx"))
    graph_round(comm, "ctx_bucket1792", 1792, ("stock", "a2a_ctx"))

    # Abandon: a v2 dispatch without its combine, reset_state everywhere, then rounds.
    x, sf, ids, sc = source_inputs("abandon", RANK, 8, "uniform")
    comm.dispatch(x, sf, ids, sc, [8] * EP, use_dp_padding=False)
    abandoned_v2 = comm._dispatch_state.get("d8_protocol") is not None
    comm.reset_state()
    torch.cuda.synchronize()
    COMM.Barrier()
    ok = abandoned_v2
    for i, (rows, mode) in enumerate(((8, "auto"), (32, "auto"), (1, "auto"), (128, "auto"), (64, "stock"), (16, "auto"))):
        out, pair, _, (x, ids) = run_round(comm, f"after_abandon/{i}", [rows] * EP, "uniform", mode)
        ok &= bits_equal(out, combine_reference(x, ids))
    emit(what="abandon", abandoned_round_was_v2=abandoned_v2, rounds_after_ok=check(ok, "abandon"))

    # Interleave: random per-rank counts 0..300 (shared seed), random routing, the target's choice vs stock.
    rng = torch.Generator().manual_seed(20261104)
    tally, ok = {}, True
    for i in range(args.rounds):
        art = torch.randint(0, 301, (EP,), generator=rng).tolist()
        if max(art) == 0:
            art[0] = 1
        routing = "one_rank" if torch.rand(1, generator=rng).item() < 0.2 else "uniform"
        out, pair, layout_ok, (x, ids) = run_round(comm, f"interleave/{i}", art, routing)
        out_s, _, _, _ = run_round(comm, f"interleave/{i}", art, routing, mode="stock")
        good = bits_equal(out, out_s) and bits_equal(out, combine_reference(x, ids)) and layout_ok in (None, True)
        if not everywhere(good):
            FAILS.append(f"interleave round {i} art {art}")
            ok = False
        tally["/".join(pair)] = tally.get("/".join(pair), 0) + 1
    emit(what="interleave", rounds=args.rounds, kernel_pairs=tally, all_bitwise=ok)

    passed = not FAILS
    verdict = dict(what="verdict", all_pass=everywhere(passed), fails=FAILS, ep=EP, secs=round(time.time() - t0, 1))
    emit(**verdict)
    if RANK == 0:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"VERDICT_ep{EP}.json"), "w") as f:
            json.dump(verdict, f, indent=1)


if __name__ == "__main__":
    main()
