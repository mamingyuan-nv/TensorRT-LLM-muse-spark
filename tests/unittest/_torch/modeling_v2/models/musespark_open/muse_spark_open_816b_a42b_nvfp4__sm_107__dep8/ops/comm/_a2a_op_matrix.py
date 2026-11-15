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
* ``--bf16-rows`` (run with ``MUSESPARK_OPEN_DEP8_GEN_LEVERS=a2a_verify_256,a2a_bf16_rows``; only this section and the
  setup): the BF16-expert layers' payloads (BF16 rows of 4,096, top-8 ids, BF16 scales: 8,240 B) at 1 / 32 / 192 /
  256 tokens per rank, hot rank, uneven with zero-token ranks, in CUDA-graph replay, and interleaved with the flat
  chain's NVFP4 rounds: the round runs the v2 protocol (fence dispatch), the receive layout is exact, and the output
  equals the stock round and the reference bitwise; 300 tokens per rank stays on the stock kernels.
* ``--pad-rows`` (run with ``MUSESPARK_OPEN_DEP8_GEN_LEVERS=a2a_verify_256,a2a_bf16_rows``; only this section and the
  setup): gen lever ``gen_pad_route``'s real-row word (``kernels/a2a_decode.set_real_rows``). Every rank has L rows,
  its rows at and past its own real count R (0, 1, L/2, L - 1, L; differing per rank) are CUDA-graph-padding-like
  (all eight ids on the same experts, as identical dummies route). NVFP4 rounds (LL dispatch) at L 24 / 32 / 192 and
  BF16 rounds (fence dispatch) at 24 / 192: the rows before R equal the reference over the real rows only and the
  padded rows are zero, bitwise; every receive slot holds only real rows (layout exact); the padded rows' routing words
  are -1; the word at L and at the lever's "all rows" value equals the lever-off round bitwise; and a captured round
  replayed with a word changed between replays (L, then the mixed R, then 0) follows the word.
* ``--finalize-skip`` (only this section and the setup): ctx lever ``finalize_skip`` (r25x O4 v2) against the REAL stock
  combine (C++ ``moe_a2a_combine``, prepare + combine; stock mode) and the persistent ctx combine (auto mode, >= 129
  tokens per rank). In every stock-dispatched round the combine region is poisoned with NaN, the stub writes every row,
  then the rows the lever does not store -- rows whose received (sanitized) ids have none in this rank's window, the
  C14 SKIP kernel's predicate -- are poisoned again (in service they hold stale rows). Lines: the output equals the
  reference bitwise with no NaN; ``FinalizeSkip`` engages on every stock round and declines a v2-protocol round.
  Sensitivity: a deliberately broken predicate (a row counted local only through slots 0..3) poisons rows the combine
  reads; it must FAIL (a mismatch or a NaN) in every uniform-routing round of >= 1,792 tokens per rank, else the
  section fails.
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


def bf16_inputs(case, src, tokens, routing):
    """Rank ``src``'s three BF16-layer payloads in ``case``: BF16 rows (random bits), top-8 ids, BF16 scales."""
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(f"bf16/{case}/{src}".encode()) & 0x7FFFFFFF)
    x = torch.randint(-32768, 32768, (tokens, HIDDEN), generator=gen, device="cuda", dtype=torch.int32)
    x = x.to(torch.int16).view(torch.bfloat16)
    pool = EXPERTS // EP if routing == "one_rank" else EXPERTS
    ids = torch.rand(tokens, pool, generator=gen, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32).contiguous()
    scales = torch.rand(tokens, TOPK, generator=gen, device="cuda").to(torch.bfloat16)
    return x, ids, scales


def run_bf16_round(comm, case, art, routing, mode="auto"):
    """A BF16-layer round (the built-in MoE's dispatch call: no block scales, so the receive tuple's second entry is
    None); returns out, pair, layout_ok, (x8, ids)."""
    x, ids, sc = bf16_inputs(case, RANK, art[RANK], routing)
    saved = (comm._d8_protocols, comm._d8_combines)
    if mode == "stock":
        comm._d8_protocols, comm._d8_combines = (), ()
    try:
        recv = comm.dispatch(x, None, ids, sc, list(art), use_dp_padding=False)
        rmax = max(art)
        layout_ok = None
        if mode == "auto" and comm._dispatch_state.get("d8_protocol") is not None:
            rx, rids, rsc = (recv[i].view(EP, rmax, -1) for i in (0, 2, 3))  # recv[1]: the absent block scales (None)
            ok = True
            for src in range(EP):
                sx, sids, ssc = bf16_inputs(case, src, art[src], routing)
                target, keep = targets_and_keep(sids)
                idx = ((target == RANK) & keep).any(dim=1).nonzero().flatten()
                n = idx.numel()
                ok &= torch.equal(rx[src, :n].view(torch.int16), sx[idx].view(torch.int16))
                ok &= torch.equal(rids[src, :n], sids[idx]) and torch.equal(rsc[src, :n].view(torch.int16), ssc[idx].view(torch.int16))
                ok &= bool((rids[src, n:] == -1).all())
            layout_ok = bool(ok)
        region = comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(EP * rmax, HIDDEN)
        stub_into(region, recv[0].reshape(EP * rmax, -1).view(torch.uint8), recv[2].reshape(EP * rmax, -1))
        comm.payload_in_workspace = True
        out = comm.combine(region, all_rank_max_num_tokens=rmax)
        comm.payload_in_workspace = False
        torch.cuda.synchronize()
        return out.clone(), comm._d8_last_round, layout_ok, (x.view(torch.uint8), ids)
    finally:
        comm._d8_protocols, comm._d8_combines = saved


def bf16_section(comm):
    for name, tokens, routing, expect in (("1", 1, "uniform", "a2a_v2"), ("32", 32, "uniform", "a2a_v2"),
                                          ("192", 192, "uniform", "a2a_v2"), ("256", 256, "uniform", "a2a_v2"),
                                          ("hot192", 192, "one_rank", "a2a_v2"), ("uneven", "uneven", "uniform", "a2a_v2"),
                                          ("300", 300, "uniform", "stock")):
        art = art_of(tokens)
        out, pair, layout_ok, (x8, ids) = run_bf16_round(comm, f"cell/{name}", art, routing)
        out_s, pair_s, _, _ = run_bf16_round(comm, f"cell/{name}", art, routing, mode="stock")
        ref = combine_reference(x8, ids)
        row = dict(what="bf16_cell", case=name, art=art, routing=routing, kernels=list(pair),
                   kernels_ok=check(pair[0] == expect, f"bf16 {name}: dispatch {pair} != {expect}"),
                   eq_reference=check(bits_equal(out, ref), f"bf16 {name}: != reference"),
                   eq_stock=check(bits_equal(out, out_s) and pair_s == ("stock", "stock"), f"bf16 {name}: != stock"))
        if expect != "stock":
            row["layout_exact"] = check(bool(layout_ok), f"bf16 {name}: receive layout")
        emit(**row)
    # graph replay of a 192-token BF16 round, then interleaved BF16 / NVFP4 rounds (the served layer order)
    art = [192] * EP
    run_bf16_round(comm, "graph/0", art, "uniform")
    x, ids, sc = bf16_inputs("graph/0", RANK, 192, "uniform")
    sx, sids, ssc = x.clone(), ids.clone(), sc.clone()
    torch.cuda.synchronize()
    COMM.Barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        recv = comm.dispatch(sx, None, sids, ssc, art, use_dp_padding=False)
        region = comm.get_combine_payload_tensor_in_workspace(192, HIDDEN, torch.bfloat16).view(EP * 192, HIDDEN)
        stub_into(region, recv[0].reshape(EP * 192, -1).view(torch.uint8), recv[2].reshape(EP * 192, -1))
        comm.payload_in_workspace = True
        gout = comm.combine(region, all_rank_max_num_tokens=192)
        comm.payload_in_workspace = False
    captured = comm._d8_last_round
    ok = True
    for salt in (1, 2, 3):
        nx, nids, nsc = bf16_inputs(f"graph/{salt}", RANK, 192, "uniform")
        sx.copy_(nx); sids.copy_(nids); ssc.copy_(nsc)
        COMM.Barrier()
        g.replay()
        torch.cuda.synchronize()
        ok &= bits_equal(gout, combine_reference(nx.view(torch.uint8), nids))
    emit(what="bf16_graph", kernels=list(captured), replays_ok=check(ok and captured[0] == "a2a_v2", "bf16 graph replay"))
    del g
    ok, tally = True, {}
    rng = torch.Generator().manual_seed(20261110)
    for i in range(24):
        art = torch.randint(0, 257, (EP,), generator=rng).tolist()
        if max(art) == 0:
            art[0] = 1
        if i % 2:
            out, pair, lay, (x8, ids) = run_bf16_round(comm, f"inter/{i}", art, "uniform")
        else:
            out, pair, lay, (x8, ids) = run_round(comm, f"inter/{i}", art, "uniform")
        ok &= bits_equal(out, combine_reference(x8, ids)) and lay in (None, True)
        tally["/".join(pair)] = tally.get("/".join(pair), 0) + 1
    emit(what="bf16_interleave", kernel_pairs=tally, all_bitwise=check(ok, "bf16/nvfp4 interleave"))


PAD_IDS = list(range(TOPK))  # the padding rows' ids: identical rows route identically (all to rank 0's window)


def real_of(L):
    """The ranks' real rows of a padded round of L rows each: 0, 1, L / 2, L - 1 and L, differing per rank."""
    pattern = [L, L - 1, 0, L // 2, 1, L, L - 3 if L > 3 else 0, L // 3]
    return [max(0, min(L, r)) for r in pattern[:EP]]


def pad_inputs(case, src, L, R, bf16):
    """Rank ``src``'s round: ``source_inputs`` / ``bf16_inputs`` with the rows at and past R given the padding ids."""
    if bf16:
        x, ids, sc = bf16_inputs(case, src, L, "uniform")
        sf = None
    else:
        x, sf, ids, sc = source_inputs(case, src, L, "uniform")
    if R < L:
        ids[R:] = torch.tensor(PAD_IDS, dtype=torch.int32, device="cuda")
    return x, sf, ids, sc


def run_pad_round(comm, case, L, real, bf16):
    """One padded round with this rank's word at real[RANK]; returns out, pair, layout_ok, words_ok, (x8, ids)."""
    from importlib import import_module

    a2a = import_module(f"{D8}.kernels.a2a_decode")
    word = a2a._REAL_ROWS[0]
    word.fill_(int(real[RANK]))
    x, sf, ids, sc = pad_inputs(case, RANK, L, real[RANK], bf16)
    art = [L] * EP
    recv = comm.dispatch(x, sf, ids, sc, art, use_dp_padding=False)
    rx, rids = recv[0].reshape(EP, L, -1), recv[2].reshape(EP, L, -1)
    ok = True
    for src in range(EP):
        sx, _, sids, _ = pad_inputs(case, src, L, real[src], bf16)
        R = min(real[src], L)
        target, keep = targets_and_keep(sids[:R])
        idx = ((target == RANK) & keep).any(dim=1).nonzero().flatten()
        n = idx.numel()
        sx8 = sx.view(torch.uint8) if bf16 else sx
        ok &= torch.equal(rx[src, :n].contiguous().view(torch.uint8).flatten(), sx8[idx].contiguous().view(torch.uint8).flatten())
        ok &= torch.equal(rids[src, :n], sids[idx]) and bool((rids[src, n:] == -1).all())
    state = comm._workspace_state["d8_a2a_v2_sync"]
    off_t, off_s = state["topk_offsets"]
    row = comm.workspace[comm.ep_rank]
    got_t = row[off_t : off_t + L * TOPK * 4].view(torch.int32).view(L, TOPK)
    got_s = row[off_s : off_s + L * TOPK * 4].view(torch.int32).view(L, TOPK)
    R = min(real[RANK], L)
    words_ok = bool((got_t[R:] == -1).all()) and bool((got_s[R:] == -1).all())
    region = comm.get_combine_payload_tensor_in_workspace(L, HIDDEN, torch.bfloat16).view(EP * L, HIDDEN)
    stub_into(region, recv[0].reshape(EP * L, -1).view(torch.uint8), recv[2].reshape(EP * L, -1))
    comm.payload_in_workspace = True
    out = comm.combine(region, all_rank_max_num_tokens=L)
    comm.payload_in_workspace = False
    torch.cuda.synchronize()
    x8 = x.view(torch.uint8) if bf16 else x
    return out.clone(), comm._d8_last_round, bool(ok), words_ok, (x8, ids)


def pad_expect_ok(out, x8, ids, R):
    """Rows before R: the reference over the real rows; rows at and past R: zero; bitwise."""
    ok = bits_equal(out[:R], combine_reference(x8[:R], ids[:R])) if R else True
    return ok and bool((out[R:].view(torch.int16) == 0).all())


def pad_section(comm):
    from importlib import import_module

    a2a = import_module(f"{D8}.kernels.a2a_decode")
    word = torch.full((1,), 1 << 30, dtype=torch.int32, device="cuda")
    a2a.set_real_rows(word)
    try:
        for L, bf16 in ((24, False), (32, False), (192, False), (24, True), (192, True)):
            real = real_of(L)
            name = f"{'bf16' if bf16 else 'nvfp4'}/{L}"
            out, pair, layout_ok, words_ok, (x8, ids) = run_pad_round(comm, f"pad/{name}", L, real, bf16)
            emit(what="pad_cell", case=name, real=real, kernels=list(pair),
                 kernels_ok=check(pair[0] == "a2a_v2", f"pad {name}: dispatch {pair}"),
                 real_eq_reference_pad_zero=check(pad_expect_ok(out, x8, ids, real[RANK]), f"pad {name}: rows"),
                 layout_exact=check(layout_ok, f"pad {name}: receive layout"),
                 pad_words_minus_one=check(words_ok, f"pad {name}: routing words"))
            # the word at L, and at the lever's all-rows value: the lever-off round, bitwise
            for tag, value in (("atL", L), ("all", 1 << 30)):
                outs = []
                for on in (True, False):
                    a2a.set_real_rows(word if on else None)
                    word.fill_(value)
                    x, sf, ids2, sc = pad_inputs(f"pad/{name}/{tag}", RANK, L, L, bf16)
                    recv = comm.dispatch(x, sf, ids2, sc, [L] * EP, use_dp_padding=False)
                    region = comm.get_combine_payload_tensor_in_workspace(L, HIDDEN, torch.bfloat16).view(EP * L, HIDDEN)
                    stub_into(region, recv[0].reshape(EP * L, -1).view(torch.uint8), recv[2].reshape(EP * L, -1))
                    comm.payload_in_workspace = True
                    outs.append(comm.combine(region, all_rank_max_num_tokens=L).clone())
                    comm.payload_in_workspace = False
                    torch.cuda.synchronize()
                a2a.set_real_rows(word)
                emit(what="pad_off_equal", case=name, word=tag,
                     eq_lever_off=check(bits_equal(outs[0], outs[1]), f"pad {name} {tag}: != lever off"))
        # graph: a 192-row NVFP4 round captured with the word at L, replayed with the word changed between replays
        L = 192
        word.fill_(L)
        x, sf, ids, sc = pad_inputs("padg/0", RANK, L, L, False)
        sx, ssf, sids, ssc = x.clone(), sf.clone(), ids.clone(), sc.clone()
        run_pad_round(comm, "padg/warm", L, [L] * EP, False)
        word.fill_(L)
        torch.cuda.synchronize()
        COMM.Barrier()
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
            recv = comm.dispatch(sx, ssf, sids, ssc, [L] * EP, use_dp_padding=False)
            region = comm.get_combine_payload_tensor_in_workspace(L, HIDDEN, torch.bfloat16).view(EP * L, HIDDEN)
            stub_into(region, recv[0], recv[2])
            comm.payload_in_workspace = True
            gout = comm.combine(region, all_rank_max_num_tokens=L)
            comm.payload_in_workspace = False
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        ok = True
        for salt, real in ((1, [L] * EP), (2, real_of(L)), (3, [0] * EP), (4, real_of(L))):
            nx, nsf, nids, nsc = pad_inputs(f"padg/{salt}", RANK, L, real[RANK], False)
            sx.copy_(nx); ssf.copy_(nsf); sids.copy_(nids); ssc.copy_(nsc)
            word.fill_(real[RANK])
            torch.cuda.synchronize()
            COMM.Barrier()
            g.replay()
            torch.cuda.synchronize()
            ok &= pad_expect_ok(gout, nx, nids, real[RANK])
        del g
        emit(what="pad_graph", replays_follow_word=check(ok, "pad graph replay"))
    finally:
        a2a.set_real_rows(None)


def skip_round(comm, case, art, routing, mode, ctx_levers, broken=False):
    """One stock-dispatched round under finalize_skip (see the module docstring). Returns (out, kernel pair, engaged,
    (x, ids), rows not stored)."""
    x, sf, ids, sc = source_inputs(case, RANK, art[RANK], routing)
    saved = (comm._d8_protocols, comm._d8_combines)
    if mode == "stock":
        comm._d8_protocols, comm._d8_combines = (), ()
    try:
        recv = comm.dispatch(x, sf, ids, sc, list(art), use_dp_padding=False)
        rmax = max(art)
        region = comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(EP * rmax, HIDDEN)
        rid = recv[2].reshape(EP * rmax, TOPK)
        lo, hi = RANK * (EXPERTS // EP), (RANK + 1) * (EXPERTS // EP)
        local = (rid >= lo) & (rid < hi)
        if broken:
            local = local[:, :4]
        index = torch.where(local.any(dim=1, keepdim=True).expand(-1, TOPK), 0, -1).to(torch.int32)
        engaged = ctx_levers.FinalizeSkip()(comm, index, 1, -1)
        region.fill_(float("nan"))
        stub_into(region, recv[0], recv[2])
        unrouted = ~local.any(dim=1)
        region[unrouted] = float("nan")
        comm.payload_in_workspace = True
        out = comm.combine(region, all_rank_max_num_tokens=rmax)
        comm.payload_in_workspace = False
        torch.cuda.synchronize()
        return out.clone(), comm._d8_last_round, engaged, (x, ids), int(unrouted.sum())
    finally:
        comm._d8_protocols, comm._d8_combines = saved


def finalize_skip_section(comm):
    from importlib import import_module

    ctx_levers = import_module(f"{D8}.ctx_levers")
    cases = [("129", "uniform", "auto"), ("1792", "uniform", "auto"), ("8000", "uniform", "auto"),
             ("8192", "one_rank", "auto"), ("uneven_ctx", "uniform", "auto"),
             ("64", "uniform", "stock"), ("128", "uniform", "stock"), ("1792", "uniform", "stock"),
             ("uneven", "uniform", "stock"), ("8000", "one_rank", "stock")]
    for broken in (False, True):
        for spec, routing, mode in cases:
            art = art_of(spec)
            name = f"fskip/{'broken/' if broken else ''}{spec}/{routing}/{mode}"
            out, pair, engaged, (x, ids), skipped = skip_round(comm, name, art, routing, mode, ctx_levers, broken)
            good = bits_equal(out, combine_reference(x, ids)) and not bool(torch.isnan(out.float()).any())
            good_all = everywhere(good)
            if not broken:
                emit(what="finalize_skip", case=name, kernels=pair, engaged=engaged, not_stored=skipped,
                     rows=EP * max(art), ok=check(good_all and engaged, name))
            else:
                must_catch = max(art) >= 1792 and routing == "uniform"  # one_rank: every id local through slot 0
                emit(what="finalize_skip_sensitivity", case=name, kernels=pair, broken_variant_failed=not good_all,
                     ok=check((not good_all) or not must_catch, f"{name}: the broken predicate was NOT caught"))
    # a v2-protocol round: the lever declines it
    x, sf, ids, sc = source_inputs("fskip/v2", RANK, 32, "uniform")
    recv = comm.dispatch(x, sf, ids, sc, [32] * EP, use_dp_padding=False)
    protocol_round = comm._dispatch_state.get("d8_protocol") is not None
    declined = ctx_levers.FinalizeSkip()(comm, torch.zeros(1, TOPK, dtype=torch.int32), 1, -1) is False
    region = comm.get_combine_payload_tensor_in_workspace(32, HIDDEN, torch.bfloat16).view(EP * 32, HIDDEN)
    stub_into(region, recv[0], recv[2])
    comm.payload_in_workspace = True
    out = comm.combine(region, all_rank_max_num_tokens=32)
    comm.payload_in_workspace = False
    torch.cuda.synchronize()
    emit(what="finalize_skip_v2_round", protocol_round=protocol_round, output_ok=bits_equal(out, combine_reference(x, ids)),
         ok=check(declined and protocol_round, "a v2-protocol round was not declined"))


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
    ap.add_argument("--bf16-rows", action="store_true", help="only the BF16-row section (gen lever a2a_bf16_rows)")
    ap.add_argument("--pad-rows", action="store_true", help="only the padded-row section (gen lever gen_pad_route)")
    ap.add_argument("--finalize-skip", action="store_true", help="only the finalize_skip section (ctx lever, r25x O4)")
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

    if args.pad_rows:
        pad_section(comm)
        passed = not FAILS
        verdict = dict(what="verdict", section="pad_rows", all_pass=everywhere(passed), fails=FAILS, ep=EP,
                       secs=round(time.time() - t0, 1))
        emit(**verdict)
        if RANK == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"VERDICT_pad_ep{EP}.json"), "w") as f:
                json.dump(verdict, f, indent=1)
        return

    if args.finalize_skip:
        finalize_skip_section(comm)
        passed = not FAILS
        verdict = dict(what="verdict", section="finalize_skip", all_pass=everywhere(passed), fails=FAILS, ep=EP,
                       secs=round(time.time() - t0, 1))
        emit(**verdict)
        if RANK == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"VERDICT_fskip_ep{EP}.json"), "w") as f:
                json.dump(verdict, f, indent=1)
        return

    if args.bf16_rows:
        bf16_section(comm)
        passed = not FAILS
        verdict = dict(what="verdict", section="bf16_rows", all_pass=everywhere(passed), fails=FAILS, ep=EP,
                       secs=round(time.time() - t0, 1))
        emit(**verdict)
        if RANK == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"VERDICT_bf16_ep{EP}.json"), "w") as f:
                json.dump(verdict, f, indent=1)
        return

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
