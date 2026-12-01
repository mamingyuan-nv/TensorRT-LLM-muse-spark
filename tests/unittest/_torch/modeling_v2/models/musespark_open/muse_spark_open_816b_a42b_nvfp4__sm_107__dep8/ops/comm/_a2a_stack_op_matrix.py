# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank certification matrix of the a2a_stack entries against the v2 chain's kernels (lab-run: MNNVL, one
MPI rank per GPU).

    srun -N1 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR      (EP4, 128 experts)
    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR      (EP8, 256 experts)
    srun -N4 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR      (EP16, 256 experts; stack16)
    srun -N1 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR --pad [--nloc 16]
                                                                     (a2a_stack_pad_route; EP4, 128 or 64 experts)

Not collected by pytest (leading underscore): an MPI world of one rank per GPU over MNNVL. One real
``NVLinkOneSided`` workspace re-classed by the target's own installers (``a2a_decode``, ``a2a_context_combine``) on a
one-layer stand-in shell, the stack's regions (``kernels.a2a_stack.transport.StackState``) and protocol ahead of the
v2 one, 32 local experts per rank (EP4 runs 128 experts so that the routing metadata's 32-expert window holds), the
study's synthetic NVFP4 expert weights (per rank) and the Muse dep8 expert width 4,096. Inputs are a pure function of
(case, source rank), so every rank regenerates any source's tokens.

Per round, on the same inputs: the **stack round** through the communication object (the stack protocol's dispatch,
``prerouted_experts`` on its routing metadata, ``finalize_push``, the stack protocol's combine) and the **v2 round**
(the v2 protocol's dispatch, the catalog ``fp4_block_scale_moe_runner`` with the same tactic, ``finalize_bf16`` into
the combine region with the served kernel choice, the v2 combine). Checks (RESULT lines from rank 0, each the AND over
ranks; a VERDICT line and file at the end):

* cells: every ``CELLS`` entry of ``a2a_stack_dispatch``, ``prerouted_experts``, ``finalize_push`` and
  ``a2a_stack_combine`` at its rows per rank: the round takes the stack; the LX rows, ids and routing metadata equal
  the dispatch reference; every (token, local slot)'s FC2 row equals the v2 round's (each through its own index);
  the combine output equals the v2 round's bitwise; both regions are all-sentinel afterwards;
* sentinel words: rows with payload words equal to the sentinel: the stack's output vs the v2 round on the raw rows
  (differing elements reported: the value-exact class's observable effect) and on the canonical rows (must be 0);
* graph: two stack rounds captured, replayed on new inputs, bitwise the eager rounds;
* abandon: a stack dispatch without its round on every rank, ``reset_state`` (the transport's abandon), then rounds
  of the stack and of v2, all bitwise;
* abandon_replay (the review's G6 d2): at an even round boundary, two stack rounds captured, a third abandoned by
  ``reset_state`` (after its dispatch; again after its experts and finalize push), the graph replayed on new inputs:
  no parity trap, bitwise the eager stack rounds and the v2 rounds; the host counter and the device epochs realigned
  to the even boundary, regions clean, rounds after it bitwise;
* interleave: ``--rounds`` rounds of a random maximum 1..160 and random per-rank counts up to it, random routing (the
  stack's band, v2 below it, the stock kernels above 128), each round bitwise its v2 round; kernel pairs tallied;
* agreed load: every rank holds the same library digests; a build failure injected on one rank raises everywhere;
* stack16 (r24d 11-14): at EP16 every rank holds 16 local experts (256 experts) and the stack protocol dispatches on
  the token grid (``lxm_dispatch_tok_kernel<16, 16>``: the rmax x ep grid serves <= 8 ranks), the tactics are the
  16-local sm103 table; ``one_rank`` routing then sends up to 2,048 rows to one local expert (the hot-expert case);
* stamp (``--stamp``; r25a's decision (b)): the served token-grid dispatch's STAMP instantiation inside full stack
  rounds at 256 and 160 tokens per rank (uniform routing): ``rounds`` rounds per CUDA graph, each with its own
  ``rmax x 32`` stamp buffer, replayed ``replays`` times; per round and rank the median over CTAs of phase 3 -> 4
  (the receive section) and of 1 -> 6; the last arriver = the MIN over ranks of the per-rank median, per round;
* lean (``--lean``; r25a): the token-grid dispatch's LEAN instantiation (receive / histogram polls per group of
  sources) against the served token-grid dispatch on identical inputs, at EP8 (<8, 32>) and EP16 (<16, 16>): per case
  one stack round each way -- LX views, routing metadata, FC2 rows, combine output bitwise -- then graph-timed rounds
  served / lean / served / lean; with ``--stamp`` the stamp section also runs on the lean build (``stamp_lean``);
* timing (``--timing``; GEN r13g item (b)): at 152 and 256 tokens per rank (uniform counts, uniform routing), the stack
  round vs the v2 round on the same inputs -- each first compared (``compare_rounds``: output bitwise / class), then 8
  rounds of each captured in one CUDA graph and replayed 10 x: microseconds per round, every rank (max and median over
  ranks reported). ``--only-timing`` skips the certification sections.
* pad (``--pad``, only; gen lever ``a2a_stack_pad_route``): the stack round with the real-row word (``gen_pad_route``'s
  ``RealRowsWriter``, each rank its own count) against the same round without it, at the gen operating points of
  8 rows per request x {1, 20, 32} requests per rank. Rows at and past a rank's real rows are CUDA-graph padding:
  copies of one dummy row whose top-8 are the same hot experts on every rank. Per cell (real rows per rank unequal,
  ranks with no real row, a step without padding, an uneven step), per path (the served TRTLLM-Gen experts; the
  ``cute_fc1`` CuTe FC1 + TRTLLM-Gen FC2, without and with ``cute_fc1_early_release``) and dispatch grid (rmax x ep,
  token grid, its LEAN instantiation = the served one; the CuTe paths on LEAN): the received LX rows of every real
  row, the FC1 rows and their block scales (read in the output layout of the tile: R128c4 at tile 128, R8c4 below),
  the FC2 rows (each through its round's own permuted index), the
  finalized rows and the combine output are bitwise the lever-off round's; the padding rows' ids are -1, their
  finalized and combined rows 0; the routing metadata is the dispatch reference's with the real rows only; the round
  with the word gives the same output whatever the padding rows hold (hot copies, other rows, NaN scales); both
  regions clean. CUDA graph: two rounds captured once per path and rmax, replayed with the word rewritten in place
  before each replay (``RealRowsWriter.before_forward`` on that rank's requests) and new inputs: each replay is
  bitwise the eager rounds with the same word, its real rows the lever-off rounds', its padding rows 0. The stack
  takes every round of the section (its band's lower edge is lowered to 1 token per rank: at EP16 a step of one
  request per rank is a v2 round). ``--nloc 16`` runs the served DEP16 expert geometry (16 local experts, the
  16-local tactic table: tile 128 at every operating point) on 4 ranks.

The expert tactic of a round is the device's ``expert_tactics`` table (``EXPERT_TACTICS_BY_SM``: the sm107 table's
config indices are not sm103's).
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
HIDDEN, TOPK, INTER, MAX_TOKENS = 4096, 8, 4096, 8192
NLOC = 16 if EP > 8 else 32  # stack16: 256 experts over 16 ranks; EP4 / EP8 keep 32 local experts
EXPERTS = NLOC * EP
TIMEOUT = 50_000_000_000
EPS = 1e-5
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


def bits(t):
    return t.contiguous().view(torch.int16)


def ndiff(a, b):
    return int((bits(a) != bits(b)).sum()) if a.shape == b.shape else -1


def art_of(tokens):
    if tokens == "uneven":
        if EP == 16:
            return [32, 0, 7, 1, 19, 0, 5, 3, 32, 1, 0, 7, 2, 19, 4, 0]
        return ([32, 0, 7, 1, 19, 0, 5, 3] if EP == 8 else [32, 0, 7, 19])[:EP]
    return [int(tokens)] * EP


def source_inputs(case, src, tokens, routing, inject=False):
    """Rank ``src``'s four payloads: NVFP4 bytes, e4m3 block scales in [0.5, 1], top-8 ids, BF16 scales."""
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(f"{case}/{src}".encode()) & 0x7FFFFFFF)
    n = max(tokens, 1)
    x = torch.randint(0, 256, (n, 2048), generator=gen, device="cuda", dtype=torch.uint8)
    sf = (torch.rand(n, 256, generator=gen, device="cuda") * 0.5 + 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    pool = NLOC if routing == "one_rank" else EXPERTS
    ids = torch.rand(n, pool, generator=gen, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32)
    sc = (torch.rand(n, TOPK, generator=gen, device="cuda") + 0.05).to(torch.bfloat16)
    x, sf, ids, sc = (t[:tokens].contiguous() for t in (x, sf, ids, sc))
    if inject and tokens:
        x.view(torch.int32)[:, ::37] = torch.iinfo(torch.int32).min
        sf.view(torch.int32)[::3, 5] = torch.iinfo(torch.int32).min
    return [x, sf, ids, sc]


class Env:
    """The workspace, the two protocols, the stack's regions and buffers, this rank's experts."""

    def __init__(self):
        import importlib

        import tensorrt_llm  # noqa: F401
        from tensorrt_llm._mnnvl_utils import MnnvlMemory
        from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
        from tensorrt_llm.mapping import Mapping

        m = {n: importlib.import_module(f"{D8}.{n}") for n in (
            "dispatch", "comm", "gen_levers", "kernels.a2a_decode", "kernels.a2a_context_combine", "kernels.a2a_stack",
            "kernels.a2a_stack.transport", "kernels.a2a_stack.cute_fc1", "kernels.expert_tactics.table",
            "kernels.flat_moe", "ops.comm._a2a.library", "ops.moe._prerouted.library", "ops.comm.a2a_stack_dispatch",
            "ops.comm.a2a_stack_combine", "ops.moe.finalize_push", "ops.moe.prerouted_experts", "ops.moe.finalize_bf16",
            "ops.moe.cute_fc1_prerouted")}
        self.m = types.SimpleNamespace(**{k.replace(".", "_"): v for k, v in m.items()})
        MnnvlMemory.initialize()
        self.mapping = Mapping(world_size=EP, rank=RANK, tp_size=EP, moe_ep_size=EP, enable_attention_dp=True,
                               gpus_per_node=4)
        nos = NVLinkOneSided(self.mapping, EXPERTS, TOPK, MAX_TOKENS, hidden_size=HIDDEN, dtype=torch.bfloat16)
        shell = types.SimpleNamespace(
            llm=types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(
                feed_forward=types.SimpleNamespace(experts=types.SimpleNamespace(comm=nos)))])),
            model_config=types.SimpleNamespace(mapping=self.mapping))
        plan = self.m.dispatch.plan_of("a2a_context_combine")
        self.m.kernels_a2a_decode.install(shell, plan)
        self.m.kernels_a2a_context_combine.install(shell, plan)
        self.comm = nos
        self.v2 = nos._d8_protocols[0]
        lib = self.m.ops_comm__a2a_library
        self.stack_lib = lib.load_agreed(self.mapping, "a2a_stack")
        self.moe_lib = self.m.ops_moe__prerouted_library.load_agreed(self.mapping)
        g = torch.Generator(device="cuda").manual_seed(1000 + RANK)
        self.w1 = torch.randint(0, 256, (NLOC, 2 * INTER, HIDDEN // 2), dtype=torch.uint8, device="cuda", generator=g)
        self.s1 = (torch.rand(NLOC, 2 * INTER, HIDDEN // 16, device="cuda", generator=g) * 0.5 + 0.5).to(
            torch.float8_e4m3fn)
        self.w2 = torch.randint(0, 256, (NLOC, HIDDEN, INTER // 2), dtype=torch.uint8, device="cuda", generator=g)
        self.s2 = (torch.rand(NLOC, HIDDEN, INTER // 16, device="cuda", generator=g) * 0.5 + 0.5).to(torch.float8_e4m3fn)
        o = torch.full((NLOC,), 1e-3, device="cuda")
        self.args = dict(
            gemm1_weights=self.w1, gemm1_weights_scale=self.s1, gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None,
            gemm1_clamp_limit=None, gemm2_weights=self.w2, gemm2_weights_scale=self.s2, gemm2_bias=None,
            output1_scale_scalar=o, output1_scale_gate_scalar=o, output2_scale_scalar=o, num_experts=EXPERTS,
            intermediate_size=INTER, local_expert_offset=RANK * NLOC, local_num_experts=NLOC, routing_method_type=1,
            act_type=0, tune_max_num_tokens=8192, use_dp=True)
        self.nw = (torch.randn(HIDDEN, device="cuda", generator=torch.Generator(device="cuda").manual_seed(77))
                   * 0.1).to(torch.bfloat16)
        need = [0] * 10
        for rmax in range(1, self.m.kernels_a2a_stack_transport.MAX_TOKENS + 1):
            tile, config = self.tactic(rmax)
            sizes = self.moe_lib.sizes(tile, 0, EP * rmax, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config)
            need = [max(a, b) for a, b in zip(need, sizes)]
        self.buffers = self.m.kernels_a2a_stack._buffers(EP, need)
        tr = self.m.kernels_a2a_stack_transport
        self.state = nos._workspace_state[tr.STATE_KEY] = tr.StackState(nos, self.stack_lib, self.buffers)
        table = self.table()
        tactic = self.tactic
        self.tactics = types.SimpleNamespace(tactic=lambda rows: tactic(rows // EP), table=table)
        stand_in_moe = types.SimpleNamespace(_d8_tactics=self.tactics)
        self.stack = self.m.kernels_a2a_stack.StackProtocol(stand_in_moe, self.state, TIMEOUT, True)
        self.stack.token_grid = EP > 8  # stack16: only the token grid has the <16, 16> instantiation
        nos._d8_protocols = (self.stack, self.v2)

    def table(self):
        """The device's expert_tactics table of this lab's local-expert count (the 16-local one at EP16)."""
        tt = self.m.kernels_expert_tactics_table
        sm = tt.device_sm()
        local = tt.EXPERT_TACTICS_BY_SM_LOCAL.get((sm, NLOC))
        return local if local is not None else tt.expert_tactics_for(sm)

    def tactic(self, rmax):
        """expert_tactics' (tile, config) for a round of ``rmax`` tokens per rank; the runner's default config of that
        tile when the table's is not valid at this EP's row count (both rounds then run that one)."""
        table = self.table()
        tile, config = table[1 << (int(rmax).bit_length() - 1)]
        ok, default = self.moe_lib.valid(tile, 0, EP * rmax, 8, HIDDEN, INTER, NLOC, config)
        return tile, (config if ok else default)


def stack_round(env, payloads, art, pick_stack=True):
    """One round through the communication object; the stack protocol's experts + finalize when it took the round,
    else the chain's own steps (catalog op + finalize_bf16 into the combine region)."""
    comm = env.comm
    rmax = max(art)
    saved = comm._d8_protocols
    if not pick_stack:
        comm._d8_protocols = (env.v2,)
    comm._d8_flat_chain_round = True  # as the flat chain marks its rounds (moe.Dep8MoE._d8_chain)
    try:
        x, sf, ids, sc = comm.dispatch(payloads[0], payloads[1], payloads[2], payloads[3], list(art),
                                       use_dp_padding=False)
        proto = comm._dispatch_state.get("d8_protocol")
        rows = EP * rmax
        tile, config = env.tactic(rmax)
        info = {"protocol": None if proto is None else proto.name}
        if proto is env.stack:
            par, _ = comm._dispatch_state["d8_stack_round"]
            info["par"] = par
            sizes = env.moe_lib.sizes(tile, 0, rows, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config)
            meta = env.buffers
            metadata = (meta["e2p"], meta["p2t"], meta["cta_batch"], meta["cta_mnlim"], meta["num_nonexit"],
                        meta["perm_size"])
            g2 = env.m.ops_moe_prerouted_experts.prerouted_experts(
                x, sf.reshape(-1), ids, sc, metadata, env.args, tile, config, meta, max(sizes[1], sizes[2]), sizes[2])
            info["g2"], info["e2p"] = g2.clone(), meta["e2p"][: rows * 8].view(rows, 8).clone()
            info["lx"] = [t.clone() for t in (x, sf, ids, sc)]
            info["meta"] = [t.clone() for t in metadata]
            env.m.ops_moe_finalize_push.finalize_push(g2, sizes[2], meta["e2p"], sc, env.nw, EPS, None, env.state.lx,
                                                      env.state.hy, RANK, EP, rmax, par, True)
            payload = comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(rows, HIDDEN)
        else:
            from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
                fp4_block_scale_moe_runner,
            )

            a = env.args
            out = fp4_block_scale_moe_runner(
                None, None, x, sf.flatten().view(torch.float8_e4m3fn), a["gemm1_weights"], a["gemm1_weights_scale"],
                None, None, None, None, a["gemm2_weights"], a["gemm2_weights_scale"], None, a["output1_scale_scalar"],
                a["output1_scale_gate_scalar"], a["output2_scale_scalar"], EXPERTS, 8, None, None, INTER,
                RANK * NLOC, NLOC, None, 1, False, 0, topk_weights=sc, topk_ids=ids, output=None,
                tune_max_num_tokens=8192, use_dp=True, tactic=[tile, config])
            info["g2"], info["e2p"] = out[0].view(-1, HIDDEN).clone(), out[2].view(rows, 8).clone()
            info["lx"] = [t.clone() for t in (x, sf, ids, sc)]
            bf = env.m.ops_moe_finalize_bf16
            kernel, warps = bf.kernel_for(rows, True, False)
            payload = comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(rows, HIDDEN)
            bf.finalize_bf16(out[0], out[2], sc, env.nw, EPS, payload, kernel, warps, True)
            comm.payload_in_workspace = True
        result = comm.combine(payload, all_rank_max_num_tokens=rmax)
        comm.payload_in_workspace = False
        torch.cuda.synchronize()
        info["pair"] = list(comm._d8_last_round)
        return result.clone(), info
    finally:
        comm._d8_protocols = saved
        comm._d8_flat_chain_round = False


def v2_slot_of(case_inputs, art, rank):
    """For every source s and token c routed to ``rank``: its v2 receive slot (token order among s's tokens)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_v2_dispatch import (  # noqa: E501
        target_ranks,
    )

    slots = {}
    for s in range(EP):
        ids = case_inputs[s][2].cpu()
        if ids.shape[0] == 0:
            continue
        mine = (target_ranks(ids, EXPERTS, EP) == rank).any(dim=1)
        j = 0
        for c in range(ids.shape[0]):
            if mine[c]:
                slots[(s, c)] = j
                j += 1
    return slots


def compare_rounds(env, case, art, routing, inject=False):
    """The stack round and the v2 round on the same inputs; the checks of a cell."""
    rmax = max(art)
    inputs = [source_inputs(case, s, art[s], routing, inject) for s in range(EP)]
    mine = inputs[RANK]
    out_s, st = stack_round(env, mine, art)
    hyg = env.state.non_sentinel()
    canon = env.m.ops_comm_a2a_stack_dispatch.canonical
    out_v, v2 = stack_round(env, [canon(mine[0]), canon(mine[1]), mine[2], mine[3]], art, pick_stack=False)
    res = dict(stack_took=st["protocol"] == "a2a_stack", v2_took=v2["protocol"] == "a2a_v2",
               pairs=[st["pair"], v2["pair"]], hygiene=hyg)
    if not res["stack_took"]:
        res["out_eq_v2"] = ndiff(out_s, out_v) == 0
        return res, out_s, out_v
    # LX rows, ids and metadata vs the dispatch reference
    tile, _ = env.tactic(rmax)
    ref = env.m.ops_comm_a2a_stack_dispatch.a2a_stack_dispatch.reference(
        [i[2] for i in inputs], [i for i in inputs], EP, EXPERTS, rmax, tile)
    routed = ref["routed"][RANK]
    lx_ok = True
    for p in range(4):
        got = st["lx"][p].cpu().contiguous().view(torch.uint8).view(EP * rmax, -1)[routed]
        want = ref["rows"][RANK][p].contiguous().view(torch.uint8).view(EP * rmax, -1)[routed]
        lx_ok &= torch.equal(got, want)
    lx_ok &= torch.equal(st["lx"][2].cpu(), ref["ids"][RANK])
    meta = ref["meta"][RANK]
    n = int(meta["num_nonexit"])
    e2p, p2t, cta_b, cta_m, nne, perm = (t.cpu() for t in st["meta"])
    meta_ok = torch.equal(e2p[: EP * rmax * 8].view(-1, 8), meta["e2p"]) and int(nne) == n
    meta_ok &= int(perm) == meta["perm_size"] and torch.equal(cta_b[:n], meta["cta_batch"])
    meta_ok &= torch.equal(cta_m[:n], meta["cta_mnlim"]) and all(int(p2t[p]) == r for p, r in meta["p2t"].items())
    # FC2 rows: (s, c, k) through the stack's index vs (s, v2 slot, k) through v2's
    slots = v2_slot_of(inputs, art, RANK)
    g2_ok, compared = True, 0
    se, ve = st["e2p"].cpu(), v2["e2p"].cpu()
    for (s, c), j in slots.items():
        for k in range(8):
            a, b = int(se[s * rmax + c, k]), int(ve[s * rmax + j, k])
            if (a >= 0) != (0 <= b < v2["g2"].shape[0]):
                g2_ok = False
            elif a >= 0:
                g2_ok &= torch.equal(bits(st["g2"][a]), bits(v2["g2"][b]))
                compared += 1
    res.update(lx_exact=lx_ok, metadata_exact=meta_ok, fc2_rows_equal=g2_ok, fc2_rows_compared=compared,
               out_eq_v2=ndiff(out_s, out_v) == 0, clean=hyg == (0, 0))
    return res, out_s, out_v


def cell(env, entry, c):
    """A cell at its tokens per rank (``rows`` cells: EP8's dispatched rows / 8). The stack takes it when its
    dispatched rows at this EP are in the band (EP4: 40..128 tokens per rank)."""
    spec = c.spec
    tokens = spec["tokens"] if "tokens" in spec else max(1, spec["rows"] // 8)
    art = art_of(tokens)
    routing = "one_rank" if spec.get("routing") == "one_rank" else "uniform"
    case = f"{entry}/{c.why}"
    res, out_s, out_v = compare_rounds(env, case, art, routing, inject=spec.get("inject_sentinel", False))
    expect_stack = env.stack.min_tokens <= max(art) <= env.m.kernels_a2a_stack_transport.MAX_TOKENS
    row = dict(what="cell", entry=entry, cell=c.why, art=art,
               took=check(res["stack_took"] == expect_stack, f"{case}: stack took {res['stack_took']}"),
               out_eq_v2=check(res["out_eq_v2"], f"{case}: stack != v2"), **{
                   k: check(bool(res[k]), f"{case}: {k}") for k in ("lx_exact", "metadata_exact", "fc2_rows_equal",
                                                                    "clean") if k in res})
    row["fc2_rows_compared"] = COMM.allgather(res.get("fc2_rows_compared"))
    emit(**row)


def injection(env):
    """Sentinel words in the NVFP4 rows / scales: the stack vs v2 on the raw rows and on the canonical rows."""
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    case = "inject"
    inputs = [source_inputs(case, s, rows, "uniform", inject=True) for s in range(EP)]
    mine = inputs[RANK]
    out_s, st = stack_round(env, mine, art)
    canon = env.m.ops_comm_a2a_stack_dispatch.canonical
    out_c, _ = stack_round(env, [canon(mine[0]), canon(mine[1]), mine[2], mine[3]], art, pick_stack=False)
    out_r, _ = stack_round(env, mine, art, pick_stack=False)
    sent = int((mine[0].view(torch.int32) == torch.iinfo(torch.int32).min).sum()) + int(
        (mine[1].view(torch.int32) == torch.iinfo(torch.int32).min).sum())
    emit(what="sentinel_words", art=art, sentinel_words_sent_per_rank=COMM.allgather(sent),
         stack_eq_v2_on_canonical_rows=check(ndiff(out_s, out_c) == 0, "inject: stack != v2 on canonical rows"),
         diff_elems_stack_vs_v2_on_raw_rows=COMM.allgather(ndiff(out_s, out_r)),
         diff_elems_v2_raw_vs_v2_canonical=COMM.allgather(ndiff(out_r, out_c)))


def experts_and_push(env, x, sf, ids, sc):
    """The stack round's experts on its routing metadata and the finalize pushing into the sources' combine-in
    buffers (as ``StackProtocol.experts_and_finalize``); returns the combine payload placeholder."""
    comm = env.comm
    par, rmax = comm._dispatch_state["d8_stack_round"]
    tile, config = env.tactic(rmax)
    dispatched = EP * rmax
    sizes = env.moe_lib.sizes(tile, 0, dispatched, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config)
    meta = env.buffers
    metadata = (meta["e2p"], meta["p2t"], meta["cta_batch"], meta["cta_mnlim"], meta["num_nonexit"],
                meta["perm_size"])
    g2 = env.m.ops_moe_prerouted_experts.prerouted_experts(
        x, sf.reshape(-1), ids, sc, metadata, env.args, tile, config, meta, max(sizes[1], sizes[2]), sizes[2])
    env.m.ops_moe_finalize_push.finalize_push(g2, sizes[2], meta["e2p"], sc, env.nw, EPS, None, env.state.lx,
                                              env.state.hy, RANK, EP, rmax, par, True)
    return comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(dispatched, HIDDEN)


def capture_stack_rounds(env, static, art):
    """One CUDA graph of ``len(static)`` stack rounds through the communication object (an even count: the parity
    rule); returns the graph and its output tensors."""
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    COMM.Barrier()
    outs = []
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        for i in range(len(static)):
            comm = env.comm
            comm._d8_flat_chain_round = True
            x, sf, ids, sc = comm.dispatch(*static[i], list(art), use_dp_padding=False)
            comm._d8_flat_chain_round = False
            _par, rmax = comm._dispatch_state["d8_stack_round"]
            payload = experts_and_push(env, x, sf, ids, sc)
            outs.append(comm.combine(payload, all_rank_max_num_tokens=rmax))
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return g, outs


def epochs(env):
    """(E_d, E_c) of this rank's stack hop row, as the kernels' unsigned words (synchronises)."""
    st = env.state
    row = st.hy[st.me]
    return tuple(int(row[o:o + 4].view(torch.int32).item()) & 0xFFFFFFFF for o in (st.epoch_d, st.epoch_c))


def graph(env):
    """Two stack rounds captured (an even count: the parity rule), replayed on new inputs: == eager. 32 tokens per rank
    at EP8, 64 at EP4 (the band there starts at 40)."""
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    static = [source_inputs(f"graph/{i}", RANK, rows, "uniform") for i in range(2)]
    for i in range(2):
        stack_round(env, static[i], art)
    g, outs = capture_stack_rounds(env, static, art)
    ok = True
    diffs = []
    for salt in (1, 2, 3):
        fresh = [source_inputs(f"graph/{i}/{salt}", RANK, rows, "uniform") for i in range(2)]
        for i in range(2):
            for buf, val in zip(static[i], fresh[i]):
                buf.copy_(val)
        torch.cuda.synchronize()
        COMM.Barrier()
        g.replay()
        torch.cuda.synchronize()
        replayed = [o.clone() for o in outs]
        eager = [stack_round(env, fresh[i], art)[0] for i in range(2)]
        d = [ndiff(a, b) for a, b in zip(replayed, eager)]
        diffs.append(d)
        ok &= all(v == 0 for v in d)
    del g
    emit(what="graph", rows=rows, rounds_per_graph=2, replays=3, diffs_per_rank=COMM.allgather(diffs),
         replay_eq_eager=check(ok, "graph"), clean=check(env.state.non_sentinel() == (0, 0), "graph hygiene"))


def abandon(env):
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    comm = env.comm
    x, sf, ids, sc = source_inputs("abandon", RANK, rows, "uniform")
    comm._d8_flat_chain_round = True
    comm.dispatch(x, sf, ids, sc, art, use_dp_padding=False)
    comm._d8_flat_chain_round = False
    was_stack = comm._dispatch_state.get("d8_protocol") is env.stack
    comm.reset_state()
    torch.cuda.synchronize()
    COMM.Barrier()
    ok = was_stack and env.state.non_sentinel() == (0, 0)
    for i, rows in enumerate((32, 8, 20, 128, 64, 200, 32)):
        res, out_s, out_v = compare_rounds(env, f"after_abandon/{i}", [rows] * EP, "uniform")
        ok &= res["out_eq_v2"]
    emit(what="abandon", abandoned_round_was_stack=was_stack, rounds_after_ok=check(ok, "abandon"))


def abandon_replay(env):
    """The review's G6 d2 sequence through the communication object, twice: the abandoned round stops after its
    dispatch, then after its experts and finalize push. Each pass starts at an even round boundary (one eager stack
    round first when the parts before left the host counter odd: the target's steps hold 60 or 0 stack rounds, this
    matrix's parts single ones), runs two eager stack rounds, captures two, abandons the third with ``reset_state`` on
    every rank (host counter at an odd position, as in the review), checks that both counters were realigned (host
    up to even, ``E_c`` = ``E_d`` + 3, a multiple of 4) and the regions are clean, replays the graph on new inputs
    twice (each replay == the eager stack rounds == the v2 rounds, bitwise) and runs rounds of every kind after."""
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    comm = env.comm
    canon = env.m.ops_comm_a2a_stack_dispatch.canonical
    for abandoned in ("dispatch", "finalize"):
        tag = f"abandon_replay/{abandoned}"
        if env.state.rounds % 2:
            stack_round(env, source_inputs(f"{tag}/align", RANK, rows, "uniform"), art)
        boundary = env.state.rounds % 2 == 0 and epochs(env)[1] % 4 == 0
        static = [source_inputs(f"{tag}/static/{i}", RANK, rows, "uniform") for i in range(2)]
        for i in range(2):
            stack_round(env, static[i], art)
        g, outs = capture_stack_rounds(env, static, art)
        lost = source_inputs(f"{tag}/lost", RANK, rows, "one_rank" if abandoned == "finalize" else "uniform")
        comm._d8_flat_chain_round = True
        try:
            x, sf, ids, sc = comm.dispatch(*lost, list(art), use_dp_padding=False)
        finally:
            comm._d8_flat_chain_round = False
        was_stack = comm._dispatch_state.get("d8_protocol") is env.stack
        if abandoned == "finalize" and was_stack:
            experts_and_push(env, x, sf, ids, sc)
        torch.cuda.synchronize()
        COMM.Barrier()
        host_before, ed_before = env.state.rounds, epochs(env)[0]
        comm.reset_state()
        torch.cuda.synchronize()
        COMM.Barrier()
        ed, ec = epochs(env)
        host = env.state.rounds
        realigned = (host_before % 2 == 1 and host == host_before + 1 and ed == ed_before
                     and (ec - ed) & 0xFFFFFFFF == 3 and ec % 4 == 0)
        clean = env.state.non_sentinel() == (0, 0)
        ok, diffs = True, []
        for salt in (1, 2):
            fresh = [source_inputs(f"{tag}/fresh/{salt}/{i}", RANK, rows, "uniform") for i in range(2)]
            for i in range(2):
                for buf, val in zip(static[i], fresh[i]):
                    buf.copy_(val)
            torch.cuda.synchronize()
            COMM.Barrier()
            g.replay()
            torch.cuda.synchronize()
            replayed = [o.clone() for o in outs]
            eager = [stack_round(env, fresh[i], art)[0] for i in range(2)]
            v2 = [stack_round(env, [canon(f[0]), canon(f[1]), f[2], f[3]], art, pick_stack=False)[0] for f in fresh]
            d = [(ndiff(a, b), ndiff(a, c)) for a, b, c in zip(replayed, eager, v2)]
            diffs.append(d)
            ok &= all(v == (0, 0) for v in d)
        del g
        after = True
        for i, t in enumerate((rows, 8, 128, 200)):
            res, _o, _v = compare_rounds(env, f"{tag}/after/{i}", [t] * EP, "uniform")
            after &= res["out_eq_v2"] and res.get("clean", True)
        emit(what="abandon_replay", abandoned=abandoned, rows=rows, host_before_abandon=host_before,
             host_after=host, epochs_after=[ed, ec],
             at_boundary=check(boundary, f"{tag}: not at an even boundary before the capture"),
             abandoned_round_was_stack=check(was_stack, f"{tag}: the abandoned round was not the stack's"),
             realigned=check(realigned, f"{tag}: counters not realigned"),
             clean=check(clean, f"{tag}: regions not clean after the abandon"),
             diffs_per_rank=COMM.allgather(diffs), replay_eq_eager_eq_v2=check(ok, f"{tag}: replay"),
             rounds_after_ok=check(after, f"{tag}: rounds after"),
             clean_at_end=check(env.state.non_sentinel() == (0, 0), f"{tag}: regions at the end"))


def interleave(env, rounds):
    rng = torch.Generator().manual_seed(20261105)
    tally, ok = {}, True
    for i in range(rounds):
        top = int(torch.randint(1, 301, (1,), generator=rng))  # the round's maximum: v2 / the stack / stock (> 256)
        art = torch.randint(0, top + 1, (EP,), generator=rng).tolist()
        art[int(torch.randint(0, EP, (1,), generator=rng))] = top
        routing = "one_rank" if torch.rand(1, generator=rng).item() < 0.2 else "uniform"
        res, out_s, out_v = compare_rounds(env, f"interleave/{i}", art, routing)
        good = res["out_eq_v2"] and res.get("clean", True) and res.get("fc2_rows_equal", True) and res.get(
            "metadata_exact", True)
        if not everywhere(good):
            FAILS.append(f"interleave round {i} art {art}")
            ok = False
        key = "/".join(res["pairs"][0])
        tally[key] = tally.get(key, 0) + 1
    emit(what="interleave", rounds=rounds, stack_round_pairs=tally, all_bitwise=ok)


def capture_rounds(env, static, art, use_stack):
    """One CUDA graph of ``len(static)`` rounds (an even count: the stack's parity rule) of one protocol: the stack
    round as ``capture_stack_rounds``, or the v2 round (the v2 protocol's dispatch, the catalog runner with the round's
    tactic, ``finalize_bf16`` into the combine region, the v2 combine)."""
    if use_stack:
        return capture_stack_rounds(env, static, art)
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        fp4_block_scale_moe_runner,
    )

    comm, a, bf = env.comm, env.args, env.m.ops_moe_finalize_bf16
    rmax = max(art)
    rows = EP * rmax
    tile, config = env.tactic(rmax)
    kernel, warps = bf.kernel_for(rows, True, False)
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    COMM.Barrier()
    outs = []
    saved = comm._d8_protocols
    comm._d8_protocols = (env.v2,)
    try:
        with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
            for i in range(len(static)):
                comm._d8_flat_chain_round = True
                x, sf, ids, sc = comm.dispatch(*static[i], list(art), use_dp_padding=False)
                comm._d8_flat_chain_round = False
                out = fp4_block_scale_moe_runner(
                    None, None, x, sf.flatten().view(torch.float8_e4m3fn), a["gemm1_weights"],
                    a["gemm1_weights_scale"], None, None, None, None, a["gemm2_weights"], a["gemm2_weights_scale"], None,
                    a["output1_scale_scalar"], a["output1_scale_gate_scalar"], a["output2_scale_scalar"], EXPERTS, 8,
                    None, None, INTER, RANK * NLOC, NLOC, None, 1, False, 0, topk_weights=sc, topk_ids=ids, output=None,
                    tune_max_num_tokens=8192, use_dp=True, tactic=[tile, config])
                payload = comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(rows, HIDDEN)
                bf.finalize_bf16(out[0], out[2], sc, env.nw, EPS, payload, kernel, warps, True)
                comm.payload_in_workspace = True
                outs.append(comm.combine(payload, all_rank_max_num_tokens=rmax))
                comm.payload_in_workspace = False
    finally:
        comm._d8_protocols = saved
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return g, outs


def timing(env, rows_list=(152, 256), rounds=8, replays=10):
    """The stack round vs the v2 round at ``rows_list`` tokens per rank: exactness (``compare_rounds``) and
    microseconds per round from a graph of ``rounds`` rounds replayed ``replays`` times (median), every rank."""
    import statistics

    for rows in rows_list:
        art = [rows] * EP
        res, _, _ = compare_rounds(env, f"timing/cmp/{rows}", art, "uniform")
        exact = dict(stack_took=check(res["stack_took"], f"timing {rows}: the stack did not take the round"),
                     out_bitwise_v2=everywhere(res["out_eq_v2"]),
                     fc2_rows_equal=everywhere(res.get("fc2_rows_equal", False)),
                     metadata_exact=everywhere(res.get("metadata_exact", False)))
        us = {}
        for name, use_stack in (("stack", True), ("v2", False)):
            static = [source_inputs(f"timing/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)]
            for i in range(2):
                stack_round(env, static[i], art, pick_stack=use_stack)
            g, _outs = capture_rounds(env, static, art, use_stack)
            ts = []
            for _ in range(replays):
                torch.cuda.synchronize()
                COMM.Barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3 / rounds)
            del g
            us[name] = COMM.allgather(round(statistics.median(ts), 2))
        emit(what="timing", rows_per_rank=rows, rounds_per_graph=rounds, replays=replays, exact=exact,
             stack_us_per_rank=us["stack"], v2_us_per_rank=us["v2"],
             stack_us_max=max(us["stack"]), v2_us_max=max(us["v2"]),
             stack_us_median=statistics.median(us["stack"]), v2_us_median=statistics.median(us["v2"]),
             clean=check(env.state.non_sentinel() == (0, 0), f"timing {rows} hygiene"))


def g2a(env, cases=((20, "uniform"), (152, "uniform"), (256, "uniform"), (256, "one_rank"), ("uneven", "uniform")),
        rounds=8, replays=10):
    """G2a v1 (GEN r20g): the dispatch on the token grid (``StackProtocol.token_grid``) against the served grid on
    identical inputs: (1) per case, one stack round each way -- the received LX views (x, sf, ids, sc), the routing
    metadata (e2p, p2t, CTA tables, totals: the valid prefix), the FC2 rows and the combine output compared bitwise;
    (2) per row count 152 / 256, a CUDA graph of ``rounds`` stack rounds each way, replayed ``replays`` times (median
    us per round per rank, all ranks)."""
    import statistics

    if EP > 8:
        emit(what="g2a_skipped", ep=EP, why="stack16: EP > 8 has only the token-grid dispatch (no served grid to compare)")
        return
    stack = env.stack
    for tokens, routing in cases:
        art = art_of(tokens) if tokens == "uneven" else [int(tokens)] * EP
        pay = source_inputs(f"g2a/{tokens}/{routing}", RANK, art[RANK], routing)
        res = {}
        for tg in (False, True):
            stack.token_grid = tg
            out, info = stack_round(env, pay, art)
            res[tg] = (out, info)
        stack.token_grid = False
        (o0, i0), (o1, i1) = res[False], res[True]
        took = i0.get("protocol") == "a2a_stack" and i1.get("protocol") == "a2a_stack"
        lx_eq = took and all(torch.equal(bits(a), bits(b)) for a, b in zip(i0["lx"], i1["lx"]))
        meta_eq = False
        if took:
            n_nonexit = int(i0["meta"][4].item())
            perm = int(i0["meta"][5].item())
            meta_eq = (torch.equal(i0["meta"][0], i1["meta"][0]) and torch.equal(i0["meta"][2][:n_nonexit], i1["meta"][2][:n_nonexit])
                       and torch.equal(i0["meta"][3][:n_nonexit], i1["meta"][3][:n_nonexit])
                       and torch.equal(i0["meta"][4], i1["meta"][4]) and torch.equal(i0["meta"][5], i1["meta"][5]))
            valid = i0["meta"][0][i0["meta"][0] >= 0].long()
            meta_eq = meta_eq and torch.equal(i0["meta"][1][valid], i1["meta"][1][valid]) and perm == int(i1["meta"][5].item())
        g2_eq = took and torch.equal(bits(i0["g2"]), bits(i1["g2"]))
        out_eq = torch.equal(bits(o0), bits(o1))
        emit(what="g2a_exact", tokens=tokens, routing=routing, art=art, stack_took=check(took, f"g2a {tokens}: stack did not take"),
             lx_bitwise=check(lx_eq, f"g2a {tokens}/{routing}: LX views differ"),
             metadata_bitwise=check(meta_eq, f"g2a {tokens}/{routing}: routing metadata differs"),
             fc2_bitwise=check(g2_eq, f"g2a {tokens}/{routing}: FC2 rows differ"),
             out_bitwise=check(out_eq, f"g2a {tokens}/{routing}: combine output differs"),
             clean=check(env.state.non_sentinel() == (0, 0), f"g2a {tokens} hygiene"))
    for rows in (152, 256):
        art = [rows] * EP
        us = {}
        for name, tg in (("served", False), ("token", True), ("served2", False), ("token2", True)):
            stack.token_grid = tg
            static = [source_inputs(f"g2a_t/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)]
            for i in range(2):
                stack_round(env, static[i], art)
            g, _outs = capture_stack_rounds(env, static, art)
            ts = []
            for _ in range(replays):
                torch.cuda.synchronize()
                COMM.Barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3 / rounds)
            del g
            us[name] = COMM.allgather(round(statistics.median(ts), 2))
        stack.token_grid = False
        emit(what="g2a_timing", rows_per_rank=rows, rounds_per_graph=rounds, replays=replays,
             **{f"{k}_us_per_rank": v for k, v in us.items()},
             **{f"{k}_us_max": max(v) for k, v in us.items()},
             **{f"{k}_us_median": statistics.median(v) for k, v in us.items()},
             clean=check(env.state.non_sentinel() == (0, 0), f"g2a timing {rows} hygiene"))


def stamp(env, rows_list=(256, 160), rounds=8, replays=10, lean=False):
    """r25a's decision (b): the served token-grid dispatch's STAMP instantiation inside full stack rounds (uniform
    routing). Each of the ``rounds`` captured rounds has its own ``rmax x 32`` stamp buffer; after every replay each
    rank reads its buffers: per round, the median over CTAs of st[4] - st[3] (phase 3 -> 4, the receive section) and
    st[6] - st[1]; the last arriver per round = the MIN over ranks of the per-rank median of phase 3 -> 4."""
    import statistics

    stack = env.stack
    saved_grid, saved_lean = stack.token_grid, stack.lean
    stack.token_grid, stack.lean = True, lean
    for rows in rows_list:
        art = [rows] * EP
        bufs = [torch.zeros(rows * 32, dtype=torch.int64, device="cuda") for _ in range(rounds)]
        static = [source_inputs(f"stamp/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)]
        for i in range(2):
            stack_round(env, static[i], art)
        # capture_stack_rounds' capture, each round with its own stamp buffer (an even round count: the parity rule)
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        COMM.Barrier()
        with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
            for i in range(rounds):
                stack.stamps = bufs[i]
                comm = env.comm
                comm._d8_flat_chain_round = True
                x, sf, ids, sc = comm.dispatch(*static[i], list(art), use_dp_padding=False)
                comm._d8_flat_chain_round = False
                _par, rmax = comm._dispatch_state["d8_stack_round"]
                payload = experts_and_push(env, x, sf, ids, sc)
                comm.combine(payload, all_rank_max_num_tokens=rmax)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        stack.stamps = None
        recv, whole, pre, table, span, ticks = [], [], [], [], [], set()
        roles = []  # r25a: per round (data rx end, wr rx end, histogram end, CTA barrier, tables) relative to phase 3
        for _ in range(replays):
            torch.cuda.synchronize()
            COMM.Barrier()
            g.replay()
            torch.cuda.synchronize()
            for b in bufs:
                st = b.view(rows, 32).double().cpu()
                recv.append(statistics.median((st[:, 4] - st[:, 3]).tolist()) / 1e3)
                whole.append(statistics.median((st[:, 6] - st[:, 1]).tolist()) / 1e3)
                pre.append(statistics.median((st[:, 3] - st[:, 1]).tolist()) / 1e3)  # prologue + META + sends
                table.append(statistics.median((st[:, 6] - st[:, 4]).tolist()) / 1e3)  # warp 0's table build
                # r25a role stamps (slots 7 data tid 2 / 8 wr / 9 histogram tid 148 / 10 after the CTA barrier)
                roles.append([round(statistics.median((st[:, k] - st[:, 3]).tolist()) / 1e3, 3) for k in (7, 8, 9, 10)]
                             + [round(statistics.median((st[:, 6] - st[:, 10]).tolist()) / 1e3, 3)])
                # the dispatch kernel's span on this rank after its grid-dependency wait: last CTA end - first CTA start
                span.append((float(st[:, 6].max()) - float(st[:, 1].min())) / 1e3)
            # %globaltimer granularity check (r25a): distinct sub-us residues of one buffer's stamps
            ticks |= {int(v) % 1000 for v in bufs[0].view(rows, 32)[:, [1, 3, 4, 6]].flatten().tolist()}
        del g
        per_rank = COMM.allgather(recv)
        whole_all = COMM.allgather(whole)
        roles_all = COMM.allgather(roles)
        last = [min(per_rank[r][i] for r in range(EP)) for i in range(len(recv))]
        min_rank = [min(range(EP), key=lambda r: per_rank[r][i]) for i in range(len(recv))]
        emit(what="stamp_lean" if lean else "stamp", ep=EP, rows_per_rank=rows, rounds=rounds, replays=replays,
             last_arriver_phase34_us_median=round(statistics.median(last), 3),
             last_arriver_phase34_us_p10_p90=[round(sorted(last)[len(last) // 10], 3),
                                              round(sorted(last)[(9 * len(last)) // 10], 3)],
             rank_median_phase34_us=[round(statistics.median(v), 3) for v in per_rank],
             min_rank_phase16_us_median=round(statistics.median(
                 [whole_all[min_rank[i]][i] for i in range(len(recv))]), 3),
             phase13_us_median=round(statistics.median(pre), 3), phase46_us_median=round(statistics.median(table), 3),
             timer_distinct_residues_ns=len(ticks),
             # min (last-arriver) rank, median over rounds: [data rx end, wr rx end, histogram end, CTA barrier] - st[3],
             # then st[6] - barrier (warp 0's tables + trigger)
             min_rank_roles_us=[round(statistics.median([roles_all[min_rank[i]][i][k] for i in range(len(recv))]), 3)
                                for k in range(5)],
             dispatch_span_us_median=round(statistics.median(span), 3),
             dispatch_span_us_max_rank_median=round(max(statistics.median(v) for v in COMM.allgather(span)), 3),
             round_trip_us=round(statistics.median(last) / max(EP - 1, 1), 3),
             clean=check(env.state.non_sentinel() == (0, 0), f"stamp {rows} hygiene"))
    stack.token_grid, stack.lean = saved_grid, saved_lean


def lean_section(env, cases=((20, "uniform"), (152, "uniform"), (256, "uniform"), (256, "one_rank"), ("uneven", "uniform")),
                 rounds=8, replays=10):
    """r25a: the lean token-grid dispatch (``StackProtocol.lean``) against the served token-grid dispatch on identical
    inputs, at this EP's instantiation (<8, 32> at EP8, <16, 16> at EP16): (1) per case, one stack round each way -- the
    received LX views, the routing metadata (valid prefix), the FC2 rows and the combine output compared bitwise (the
    g2a comparison); (2) per row count 160 / 256, CUDA graphs of ``rounds`` stack rounds served / lean / served / lean,
    replayed ``replays`` times (median us per round per rank)."""
    import statistics

    stack = env.stack
    saved_grid, saved_lean = stack.token_grid, stack.lean
    stack.token_grid = True
    for tokens, routing in cases:
        art = art_of(tokens) if tokens == "uneven" else [int(tokens)] * EP
        pay = source_inputs(f"lean/{tokens}/{routing}", RANK, art[RANK], routing)
        res = {}
        for ln in (False, True):
            stack.lean = ln
            out, info = stack_round(env, pay, art)
            res[ln] = (out, info)
        stack.lean = False
        (o0, i0), (o1, i1) = res[False], res[True]
        took = i0.get("protocol") == "a2a_stack" and i1.get("protocol") == "a2a_stack"
        lx_eq = took and all(torch.equal(bits(a), bits(b)) for a, b in zip(i0["lx"], i1["lx"]))
        meta_eq = False
        if took:
            n_nonexit = int(i0["meta"][4].item())
            perm = int(i0["meta"][5].item())
            meta_eq = (torch.equal(i0["meta"][0], i1["meta"][0]) and torch.equal(i0["meta"][2][:n_nonexit], i1["meta"][2][:n_nonexit])
                       and torch.equal(i0["meta"][3][:n_nonexit], i1["meta"][3][:n_nonexit])
                       and torch.equal(i0["meta"][4], i1["meta"][4]) and torch.equal(i0["meta"][5], i1["meta"][5]))
            valid = i0["meta"][0][i0["meta"][0] >= 0].long()
            meta_eq = meta_eq and torch.equal(i0["meta"][1][valid], i1["meta"][1][valid]) and perm == int(i1["meta"][5].item())
        g2_eq = took and torch.equal(bits(i0["g2"]), bits(i1["g2"]))
        out_eq = torch.equal(bits(o0), bits(o1))
        emit(what="lean_exact", ep=EP, tokens=tokens, routing=routing, art=art,
             stack_took=check(took, f"lean {tokens}: stack did not take"),
             lx_bitwise=check(lx_eq, f"lean {tokens}/{routing}: LX views differ"),
             metadata_bitwise=check(meta_eq, f"lean {tokens}/{routing}: routing metadata differs"),
             fc2_bitwise=check(g2_eq, f"lean {tokens}/{routing}: FC2 rows differ"),
             out_bitwise=check(out_eq, f"lean {tokens}/{routing}: combine output differs"),
             clean=check(env.state.non_sentinel() == (0, 0), f"lean {tokens} hygiene"))
    for rows in (160, 256):
        art = [rows] * EP
        us = {}
        for name, ln in (("served", False), ("lean", True), ("served2", False), ("lean2", True)):
            stack.lean = ln
            static = [source_inputs(f"lean_t/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)]
            for i in range(2):
                stack_round(env, static[i], art)
            g, _outs = capture_stack_rounds(env, static, art)
            ts = []
            for _ in range(replays):
                torch.cuda.synchronize()
                COMM.Barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3 / rounds)
            del g
            us[name] = COMM.allgather(round(statistics.median(ts), 2))
        stack.lean = False
        emit(what="lean_timing", ep=EP, rows_per_rank=rows, rounds_per_graph=rounds, replays=replays,
             **{f"{k}_us_per_rank": v for k, v in us.items()},
             **{f"{k}_us_max": max(v) for k, v in us.items()},
             **{f"{k}_us_median": statistics.median(v) for k, v in us.items()},
             clean=check(env.state.non_sentinel() == (0, 0), f"lean timing {rows} hygiene"))
    stack.token_grid, stack.lean = saved_grid, saved_lean


# ----------------------------------------------------------------------------------------------- a2a_stack_pad_route

#: Rows per generation request (DFlash: the token and its 7 drafts) and the requests per rank of the gen operating
#: points: rmax 8, 160, 256.
ROWS_PER_REQUEST = 8
PAD_REQUESTS = (1, 20, 32)
#: (token_grid, lean): the rmax x ep grid kernel, the token-grid kernel, its LEAN instantiation (the served one).
PAD_GRIDS = ((False, False), (True, False), (True, True))
SERVED_GRID = (True, True)
#: The padding rows' contents: copies of one dummy row with the hot top-8 (CUDA-graph dummy requests), other rows
#: with their own routing, NaN block scales and routing weights with all-ones payload bytes.
PAD_KINDS = ("hot", "random", "nan")
#: The stage checks of an eager cell, in emission order.
PAD_CHECKS = ("word", "path_taken", "dispatch_real_rows", "dispatch_pad_ids_neg1", "dispatch_eq_reference",
              "metadata_eq_reference", "slots_same", "fc1_rows", "fc1_scales", "fc2_rows", "finalize_real_rows",
              "finalize_pad_rows_0", "combine_real_rows", "combine_pad_rows_0", "pad_values_independent", "clean")


def hot_experts():
    """The top-8 every padding row picks (identical hidden states route alike): four experts of rank 0 and four of
    rank 2 % EP, so that without the word those ranks' experts compute every rank's padding."""
    other = (2 % EP) * NLOC
    ids = [1, 4, 9, NLOC - 2, other + 3, other + 6, other + 10, other + NLOC - 1]
    assert len(set(ids)) == 8 and max(ids) < EXPERTS
    return torch.tensor(ids, dtype=torch.int32, device="cuda")


def pad_inputs(case, src, tokens, real, kind):
    """Rank ``src``'s payloads of a padded step: rows before ``real`` its real rows (uniform routing), the rest
    padding rows of ``kind`` (``PAD_KINDS``). The real rows are a pure function of (case, src, tokens)."""
    x, sf, ids, sc = source_inputs(f"{case}/real", src, tokens, "uniform")
    real = max(0, min(int(real), tokens))
    if real == tokens:
        return [x, sf, ids, sc]
    p = slice(real, tokens)
    n = tokens - real
    if kind == "hot":
        d = source_inputs("pad/dummy_row", 0, 1, "uniform")  # one dummy row, the same on every rank and step
        x[p], sf[p], sc[p] = d[0].expand(n, -1), d[1].expand(n, -1), d[3].expand(n, -1)
        ids[p] = hot_experts().expand(n, -1)
    elif kind == "random":
        r = source_inputs(f"{case}/pad_random", src, tokens, "uniform")
        x[p], sf[p], ids[p], sc[p] = r[0][p], r[1][p], r[2][p], r[3][p]
    elif kind == "nan":
        x[p] = 0xFF
        sf[p] = 0x7F  # e4m3fn NaN
        ids[p] = hot_experts().expand(n, -1)
        sc[p] = float("nan")
    else:
        raise ValueError(kind)
    return [x, sf, ids, sc]


def pad_cells(rmax):
    """(name, art, real rows per rank) at one operating point: L = rmax on every rank (a CUDA-graph step) with unequal
    real rows incl. ranks without any (skew, skew2); every rank full (no padding); no rank with a real row; and, above
    one request per rank, an uneven step (a rank of one ADP dummy request, ranks without padding)."""
    r = rmax // ROWS_PER_REQUEST
    w = ROWS_PER_REQUEST
    cyc = lambda vals: [vals[i % len(vals)] for i in range(EP)]  # noqa: E731
    cells = [("skew", [rmax] * EP, cyc([w * v for v in (r, 0, -(-r // 2), 1)])),
             ("skew2", [rmax] * EP, cyc([w * v for v in (0, r - 1, 1, r)])),
             ("full", [rmax] * EP, [rmax] * EP),
             ("none", [rmax] * EP, [0] * EP)]
    if r > 1:
        half = w * -(-r // 2)
        cells.append(("uneven", cyc([rmax, w, half, rmax]), cyc([rmax - w, 0, half, rmax])))
    return cells


class PadRequests:
    """A rank's scheduled requests of a gen step as ``RealRowsWriter.real_rows`` reads them: ``real`` rows of generation
    requests, then CUDA-graph dummies up to ``batch`` requests (an ADP dummy first on a rank without any);
    ``context``: a step with a context request (the word every row routes)."""

    def __init__(self, real, batch, context=False):
        req = lambda adp, cg: types.SimpleNamespace(is_attention_dp_dummy=adp, is_cuda_graph_dummy=cg)  # noqa: E731
        n = int(real) // ROWS_PER_REQUEST
        gen = [req(False, False) for _ in range(n)]
        if n == 0:
            gen.append(req(True, False))
        gen += [req(False, True) for _ in range(max(0, batch - len(gen)))]
        self.context_requests = [req(False, False)] if context else []
        self.generation_requests = gen


def pad_setup(env):
    """The section's objects: ``gen_pad_route``'s writer (its word is every lever-on round's ``real_rows``), the flat
    chain's MoE stand-in (the expert leaf ``StackProtocol.experts_and_finalize`` reads) and, when a round of the
    section has tile 128, the ``cute_fc1`` call on that leaf: the stack buffers grown and the kernel compiled outside
    any capture, as ``cute_fc1.install`` does."""
    from tensorrt_llm._torch.utils import ActivationType

    m = env.m
    writer = m.gen_levers.RealRowsWriter(ROWS_PER_REQUEST)
    backend = types.SimpleNamespace(
        activation_type=ActivationType.Swiglu, w3_w1_weight=env.w1, w3_w1_weight_scale=env.s1, bias=False,
        w3_w1_bias=None, act_alpha=None, act_beta=None, act_clamp=None, w2_weight=env.w2, w2_weight_scale=env.s2,
        fc31_scale_c=env.args["output1_scale_scalar"], fc31_alpha=env.args["output1_scale_gate_scalar"],
        fc2_alpha=env.args["output2_scale_scalar"], num_slots=EXPERTS, slot_start=RANK * NLOC,
        expert_size_per_partition=NLOC, routing_method=types.SimpleNamespace(routing_method_type=1),
        max_num_tokens=8192, use_dp=True, is_situ_activation=False)
    args = m.kernels_flat_moe.expert_arguments(backend)
    for k, v in env.args.items():  # the leaf's arguments are the harness's experts'
        same = (torch.is_tensor(args[k]) and args[k].data_ptr() == v.data_ptr() and args[k].dtype == v.dtype
                and args[k].shape == v.shape) if torch.is_tensor(v) else args[k] == v
        assert same, f"pad: the stand-in leaf's {k} is not the harness's"
    moe = types.SimpleNamespace(_d8_tactics=env.tactics, experts=types.SimpleNamespace(backend=backend),
                                post_expert_norm_weight=env.nw, post_expert_norm_eps=EPS, expert_hidden_size=HIDDEN,
                                top_k=TOPK)
    op = m.ops_moe_cute_fc1_prerouted
    pads = []
    for req in PAD_REQUESTS:
        rmax = req * ROWS_PER_REQUEST
        tile, config = env.tactic(rmax)
        if tile == op.TILE:
            pads.append(env.moe_lib.sizes(tile, 0, EP * rmax, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config)[0])
    cute = None
    if pads:
        dev = torch.device("cuda", torch.cuda.current_device())
        op.grow(env.buffers, max(pads))
        op.prepare(dev, NLOC)
        say = (lambda msg: print(f"INFO {msg}", flush=True)) if RANK == 0 else (lambda msg: None)
        cf = m.kernels_a2a_stack_cute_fc1
        cute = cf.CuteFc1Call(backend, 0, cf._Shared(say), dev, 0)
    return types.SimpleNamespace(writer=writer, moe=moe, cute=cute, refs={},
                                 all_rows=m.gen_levers.RealRowsWriter.ALL_ROWS)


def pad_round(env, ps, payloads, art, word, probe=False):
    """One stack round through the communication object and the protocol's own ``experts_and_finalize`` (the flat
    chain's call), the dispatch reading ``word`` (None: lever off). ``probe``: also the round's stages, cloned: the
    received LX rows (before the finalize resets them), the routing metadata, the FC1 rows and block scales, the FC2
    rows, and the finalized rows (``finalize_push`` in local mode on the same FC2 rows, after the combine). Returns
    (combine output, stages or None)."""
    comm, stack = env.comm, env.stack
    rmax = max(art)
    rows = EP * rmax
    stack.real_rows = word
    comm._d8_flat_chain_round = True
    try:
        x, sf, ids, sc = comm.dispatch(payloads[0], payloads[1], payloads[2], payloads[3], list(art),
                                       use_dp_padding=False)
    finally:
        comm._d8_flat_chain_round = False
    if comm._dispatch_state.get("d8_protocol") is not stack:
        raise RuntimeError(f"pad: the stack did not take a round of rmax {rmax} (art {art})")
    meta = env.buffers
    stages = None
    if probe:
        stages = dict(lx=[t.clone() for t in (x, sf, ids, sc)],
                      meta=[t.clone() for t in (meta["e2p"][: rows * 8], meta["p2t"], meta["cta_batch"],
                                                meta["cta_mnlim"], meta["num_nonexit"], meta["perm_size"])])
    payload = stack.experts_and_finalize(comm, ps.moe, x, sf, ids, sc)
    if probe:
        tile, config = env.tactic(rmax)
        sizes = env.moe_lib.sizes(tile, 0, rows, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config)
        stages.update(g1=meta["gemm1_output"].clone(), g1s=meta["gemm1_output_scale"].clone(),
                      g2=meta["gemm2_output"].view(torch.bfloat16)[: sizes[2] * HIDDEN].view(sizes[2], HIDDEN).clone(),
                      sizes=sizes, par=comm._dispatch_state["d8_stack_round"][0])
    out = comm.combine(payload, all_rank_max_num_tokens=rmax)
    if probe:
        fin = torch.full((rows, HIDDEN), 7.0, dtype=torch.bfloat16, device="cuda")
        env.m.ops_moe_finalize_push.finalize_push(
            stages["g2"], stages["sizes"][2], stages["meta"][0], stages["lx"][3], env.nw, EPS, fin, None, None, RANK,
            EP, rmax, stages["par"], False)
        stages["fin"] = fin
    return out, stages


#: TRTLLM-Gen's scale-factor layouts of a block-scaled GEMM output (``trtllm/gen/SfLayoutDecl.h``). The C layout of a
#: tile whose token dimension is not a multiple of 128 cannot be R128c4 (``GemmOptions``): R8c4 or Linear.
SF_LAYOUTS = ("r128c4", "r8c4", "linear")


def sf_layout_of(tile):
    """The FC1 output scale layout the check reads at an expert tile: R128c4 (TRTLLM-Gen at tile 128; the CuTe FC1
    writes it too), else R8c4."""
    return "r128c4" if int(tile) % 128 == 0 else "r8c4"


def _sf_index(r, k, layout, nk=INTER // 16):
    """Byte of scale block ``k`` of FC1 output row ``r`` in ``layout`` (``SF_LAYOUTS``)."""
    if layout == "r128c4":
        return ((r // 128) * (nk // 4) + k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4
    if layout == "r8c4":
        return ((r // 8) * (nk // 4) + k // 4) * 32 + (r % 8) * 4 + k % 4
    return r * nk + k


def pad_reference(env, ps, case, art, reals, tile):
    """The dispatch reference of the step with the real rows only (cached: every path and grid of a case shares it)."""
    key = (case, tuple(art), tuple(reals), tile)
    if key not in ps.refs:
        inputs = [pad_inputs(case, s, art[s], reals[s], "hot") for s in range(EP)]
        ps.refs[key] = env.m.ops_comm_a2a_stack_dispatch.a2a_stack_dispatch.reference(
            [i[2] for i in inputs], inputs, EP, EXPERTS, max(art), tile, per_rank_real_rows=list(reals))
    return ps.refs[key]


def pad_compare(art, reals, on, off, ref, tile):
    """This rank's stage checks of the lever-on round ``on`` against the lever-off round ``off`` on the same real rows
    (module docstring); every FC1 / FC2 row is compared through each round's own permuted index."""
    rmax = max(art)
    rows = EP * rmax
    real_row = torch.zeros(rows, dtype=torch.bool)
    pad_row = torch.zeros(rows, dtype=torch.bool)
    for s in range(EP):
        k = max(0, min(art[s], reals[s]))
        real_row[s * rmax:s * rmax + k] = True
        pad_row[s * rmax + k:s * rmax + art[s]] = True
    lx_on = [t.cpu().contiguous().view(torch.uint8).view(rows, -1) for t in on["lx"]]
    lx_off = [t.cpu().contiguous().view(torch.uint8).view(rows, -1) for t in off["lx"]]
    res = {}
    res["dispatch_real_rows"] = all(torch.equal(a[real_row], b[real_row]) for a, b in zip(lx_on, lx_off))
    ids_on = on["lx"][2].cpu()
    res["dispatch_pad_ids_neg1"] = bool((ids_on[pad_row] == -1).all())
    routed = ref["routed"][RANK]
    res["dispatch_eq_reference"] = torch.equal(ids_on, ref["ids"][RANK]) and all(
        torch.equal(lx_on[p][routed], ref["rows"][RANK][p].contiguous().view(torch.uint8).view(rows, -1)[routed])
        for p in range(4))
    meta = ref["meta"][RANK]
    e2p, p2t, cta_b, cta_m, nne, perm = (t.cpu() for t in on["meta"])
    n = int(meta["num_nonexit"])
    res["metadata_eq_reference"] = (torch.equal(e2p.view(rows, 8), meta["e2p"]) and int(nne) == n
                                    and int(perm) == meta["perm_size"] and torch.equal(cta_b[:n], meta["cta_batch"])
                                    and torch.equal(cta_m[:n], meta["cta_mnlim"])
                                    and all(int(p2t[p]) == r for p, r in meta["p2t"].items()))
    e_on = on["meta"][0].view(rows, 8).long()
    e_off = off["meta"][0].view(rows, 8).long()
    rr, pr = real_row.cuda(), pad_row.cuda()
    res["slots_same"] = torch.equal(e_on[rr] >= 0, e_off[rr] >= 0) and bool((e_on[pr] == -1).all())
    sel = rr[:, None] & (e_off >= 0) & (e_on >= 0)
    a, b = e_on[sel], e_off[sel]  # the same (row, slot)s, row-major, through each round's index
    w = INTER // 2
    g1_on, g1_off = on["g1"], off["g1"]
    g1_on = g1_on[: g1_on.numel() // w * w].view(-1, w)
    g1_off = g1_off[: g1_off.numel() // w * w].view(-1, w)
    res["fc1_rows"] = torch.equal(g1_on[a], g1_off[b])
    kk = torch.arange(INTER // 16, device="cuda")[None, :]
    scales = {lay: torch.equal(on["g1s"][_sf_index(a[:, None], kk, lay)], off["g1s"][_sf_index(b[:, None], kk, lay)])
              for lay in SF_LAYOUTS}
    res["fc1_scales"] = scales[sf_layout_of(tile)]
    res["fc1_scale_layouts_equal"] = [lay for lay in SF_LAYOUTS if scales[lay]]
    res["fc2_rows"] = torch.equal(bits(on["g2"][a]), bits(off["g2"][b]))
    res["finalize_real_rows"] = torch.equal(bits(on["fin"][rr]), bits(off["fin"][rr]))
    res["finalize_pad_rows_0"] = int((bits(on["fin"][pr]) != 0).sum()) == 0
    res["slots_compared"] = int(a.numel())
    # control: the (padding row, slot)s the lever-off round routed to this rank's experts (the hot experts' load)
    res["off_pad_slots"] = int(((e_off >= 0) & pr[:, None]).sum())
    return res


def pad_cell(env, ps, path, grid, rmax, name, art, reals):
    """One eager cell: the lever-off round (padding rows hot) and three lever-on rounds (padding rows hot / random /
    NaN) on the same real rows; every check of the module docstring."""
    stack = env.stack
    stack.token_grid, stack.lean = grid
    stack.cute_fc1 = ps.cute if path != "trtllm" else None
    case = f"pad/{rmax}/{name}"
    tile, config = env.tactic(rmax)
    takes_cute = stack.cute_fc1 is not None and stack.cute_fc1.takes(tile, EP * rmax)
    word = ps.writer.rows
    ps.writer.before_forward(PadRequests(reals[RANK], art[RANK] // ROWS_PER_REQUEST))
    word_ok = int(word.item()) == reals[RANK]
    calls = ps.cute.calls if ps.cute is not None else 0
    off_out, off = pad_round(env, ps, pad_inputs(case, RANK, art[RANK], reals[RANK], "hot"), art, None, probe=True)
    outs, ons = {}, {}
    for kind in PAD_KINDS:
        outs[kind], ons[kind] = pad_round(env, ps, pad_inputs(case, RANK, art[RANK], reals[RANK], kind), art, word,
                                          probe=kind == "hot")
    torch.cuda.synchronize()
    res = pad_compare(art, reals, ons["hot"], off, pad_reference(env, ps, case, art, reals, tile), tile)
    k = max(0, min(art[RANK], reals[RANK]))
    on = outs["hot"]
    res["combine_real_rows"] = ndiff(on[:k], off_out[:k]) == 0
    res["combine_pad_rows_0"] = int((bits(on[k:]) != 0).sum()) == 0
    res["off_pad_rows_nonzero"] = int((bits(off_out[k:]) != 0).any(dim=-1).sum())  # control: without the word
    res["pad_values_independent"] = all(ndiff(outs[kd], on) == 0 for kd in PAD_KINDS)
    res["word"] = word_ok
    res["path_taken"] = (ps.cute.calls - calls == 1 + len(PAD_KINDS)) if takes_cute else (
        ps.cute is None or ps.cute.calls == calls)
    res["clean"] = env.state.non_sentinel() == (0, 0)
    tag = f"pad {path} grid={grid} rmax {rmax} {name} art {art} real {reals}"
    row = dict(what="pad_cell", path=path, cute_fc1=takes_cute, token_grid=grid[0], lean=grid[1], rmax=rmax, cell=name,
               art=art, real=reals, tactic=[tile, config])
    for key in PAD_CHECKS:
        row[key] = check(bool(res[key]), f"{tag}: {key}")
    row["slots_compared_per_rank"] = COMM.allgather(res["slots_compared"])
    row["off_pad_slots_per_rank"] = COMM.allgather(res["off_pad_slots"])
    row["off_pad_rows_nonzero_per_rank"] = COMM.allgather(res["off_pad_rows_nonzero"])
    row["fc1_scale_layout"] = sf_layout_of(tile)
    row["fc1_scale_layouts_equal_per_rank"] = COMM.allgather(res["fc1_scale_layouts_equal"])
    emit(**row)


def pad_graph(env, ps, path, rmax):
    """Two lever-on rounds captured once (L = rmax on every rank, the served LEAN grid), replayed with the word
    rewritten in place before each replay (``RealRowsWriter.before_forward``) and new inputs (padding rows hot /
    random / NaN in turn): each replay bitwise the eager rounds with the same word, its real rows the lever-off
    rounds', its padding rows 0."""
    stack, writer = env.stack, ps.writer
    stack.token_grid, stack.lean = SERVED_GRID
    stack.cute_fc1 = ps.cute if path != "trtllm" else None
    takes_cute = stack.cute_fc1 is not None and stack.cute_fc1.takes(env.tactic(rmax)[0], EP * rmax)
    art = [rmax] * EP
    batch = rmax // ROWS_PER_REQUEST
    word = writer.rows
    tag = f"pad/graph/{path}/{rmax}"
    if env.state.rounds % 2:  # capture at an even round boundary (the parity rule)
        pad_round(env, ps, pad_inputs(f"{tag}/align", RANK, rmax, rmax, "hot"), art, word)
    warm = ROWS_PER_REQUEST * (batch // 2)
    static = [pad_inputs(f"{tag}/static/{i}", RANK, rmax, warm, "hot") for i in range(2)]
    writer.before_forward(PadRequests(warm, batch))
    for i in range(2):
        pad_round(env, ps, static[i], art, word)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    COMM.Barrier()
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        outs = [pad_round(env, ps, static[i], art, word)[0] for i in range(2)]
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    replays = [(reals, False) for name, cell_art, reals in pad_cells(rmax) if cell_art == art]
    replays += [([rmax] * EP, True), replays[0]]  # a context step's word (ALL_ROWS), then back to the first
    ok, diffs, words = True, [], []
    for j, (reals, context) in enumerate(replays):
        kind = PAD_KINDS[j % len(PAD_KINDS)]
        fresh = [pad_inputs(f"{tag}/replay/{j}/{i}", RANK, rmax, reals[RANK], kind) for i in range(2)]
        for i in range(2):
            for buf, val in zip(static[i], fresh[i]):
                buf.copy_(val)
        writer.before_forward(PadRequests(reals[RANK], batch, context=context))
        torch.cuda.synchronize()
        words.append(int(word.item()))
        COMM.Barrier()
        g.replay()
        torch.cuda.synchronize()
        replayed = [o.clone() for o in outs]
        eager_on = [pad_round(env, ps, fresh[i], art, word)[0] for i in range(2)]
        eager_off = [pad_round(env, ps, fresh[i], art, None)[0] for i in range(2)]
        k = max(0, min(rmax, reals[RANK]))
        d = [(ndiff(replayed[i], eager_on[i]), ndiff(replayed[i][:k], eager_off[i][:k]),
              int((bits(replayed[i][k:]) != 0).sum())) for i in range(2)]
        diffs.append(d)
        ok &= all(v == (0, 0, 0) for v in d) and words[-1] == (ps.all_rows if context else reals[RANK])
    del g
    stack.real_rows = None
    emit(what="pad_graph", path=path, cute_fc1=takes_cute, rmax=rmax, rounds_per_graph=2,
         replays=[("context" if c else r) for r, c in replays], words_per_rank=COMM.allgather(words),
         diffs_per_rank=COMM.allgather(diffs),
         replay_eq_eager_on_real_eq_off_pad_0=check(ok, f"{tag}: replay"),
         clean=check(env.state.non_sentinel() == (0, 0), f"{tag}: regions"))


def pad_section(env):
    """``--pad``: the eager cells and graphs of ``a2a_stack_pad_route`` (module docstring): the TRTLLM-Gen experts on
    every grid, then (rounds at tile 128) the CuTe FC1, then the CuTe FC1 with ``cute_fc1_early_release``."""
    stack = env.stack
    saved = (stack.min_tokens, stack.token_grid, stack.lean, stack.real_rows, stack.cute_fc1)
    stack.min_tokens = 1
    ps = pad_setup(env)
    rmaxes = [req * ROWS_PER_REQUEST for req in PAD_REQUESTS]
    emit(what="pad_setup", ep=EP, nloc=NLOC, experts=EXPERTS, hot_experts=hot_experts().tolist(),
         tactics={r: list(env.tactic(r)) for r in rmaxes}, cute_fc1=ps.cute is not None)
    for rmax in rmaxes:
        for grid in PAD_GRIDS:
            for name, art, reals in pad_cells(rmax):
                pad_cell(env, ps, "trtllm", grid, rmax, name, art, reals)
    for rmax in rmaxes:
        pad_graph(env, ps, "trtllm", rmax)
    if ps.cute is not None:
        cute_rmax = [r for r in rmaxes if ps.cute.takes(env.tactic(r)[0], EP * r)]
        for path in ("cute_fc1", "cute_fc1_early_release"):
            if path == "cute_fc1_early_release":
                installed = env.m.gen_levers.install_cute_fc1_early_release()
                env.m.ops_moe_cute_fc1_prerouted.prepare(torch.device("cuda", torch.cuda.current_device()), NLOC)
                emit(what="pad_early_release", installed=check(bool(installed), "cute_fc1_early_release not installed"))
            for rmax in cute_rmax:
                for name, art, reals in pad_cells(rmax):
                    pad_cell(env, ps, path, SERVED_GRID, rmax, name, art, reals)
            for rmax in cute_rmax:
                pad_graph(env, ps, path, rmax)
    stack.min_tokens, stack.token_grid, stack.lean, stack.real_rows, stack.cute_fc1 = saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--timing", action="store_true", help="also time the stack round vs the v2 round (152 / 256)")
    ap.add_argument("--only-timing", action="store_true", help="the setup and the timing section only")
    ap.add_argument("--g2a", action="store_true", help="G2a v1: token-grid dispatch vs served, bitwise + timing, only")
    ap.add_argument("--stamp", action="store_true", help="also r25a's phase 3 -> 4 measurement (stack16 lab)")
    ap.add_argument("--lean", action="store_true", help="r25a lean dispatch: bitwise + timing vs served (and, with "
                    "--stamp, the lean build's stamps), only")
    ap.add_argument("--pad", action="store_true", help="gen lever a2a_stack_pad_route: the round with the real-row "
                    "word vs without it, eager and CUDA graph, TRTLLM-Gen and CuTe FC1, only")
    ap.add_argument("--nloc", type=int, default=0, help="local experts per rank (default: 32 up to EP8, 16 above; 16 "
                    "at EP4 is the served DEP16 expert geometry)")
    args = ap.parse_args()
    global NLOC, EXPERTS
    if args.nloc:
        NLOC, EXPERTS = args.nloc, args.nloc * EP
    t0 = time.time()
    env = Env()
    digests = COMM.allgather((env.stack_lib.digest, env.moe_lib.digest))
    emit(what="setup", ep=EP, experts=EXPERTS, node=os.uname().nodename, protocols=[p.name for p in env.comm._d8_protocols],
         digests=digests[0], agreed_digests=check(len(set(digests)) == 1, "library digests differ across ranks"),
         lx_hop_bytes=[env.state.lx_bytes, env.state.hy_bytes],
         buffer_bytes=sum(t.numel() * t.element_size() for t in env.buffers.values()),
         clean_at_start=check(env.state.non_sentinel() == (0, 0), "regions not sentinel at start"),
         secs=round(time.time() - t0, 1))

    if args.pad:
        pad_section(env)
        verdict = dict(what="verdict", all_pass=everywhere(not FAILS), fails=FAILS, ep=EP, nloc=NLOC,
                       secs=round(time.time() - t0, 1))
        emit(**verdict)
        if RANK == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"VERDICT_pad_ep{EP}_nloc{NLOC}.json"), "w") as f:
                json.dump(verdict, f, indent=1)
        return
    if args.lean:
        lean_section(env)
        if args.stamp:
            stamp(env)
            stamp(env, lean=True)
        verdict = dict(what="verdict", all_pass=everywhere(not FAILS), fails=FAILS, ep=EP, secs=round(time.time() - t0, 1))
        emit(**verdict)
        if RANK == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"VERDICT_lean_ep{EP}.json"), "w") as f:
                json.dump(verdict, f, indent=1)
        return
    if args.g2a:
        g2a(env)
        verdict = dict(what="verdict", all_pass=everywhere(not FAILS), fails=FAILS, ep=EP, secs=round(time.time() - t0, 1))
        emit(**verdict)
        return
    if args.only_timing:
        timing(env)
        verdict = dict(what="verdict", all_pass=everywhere(not FAILS), fails=FAILS, ep=EP, secs=round(time.time() - t0, 1))
        emit(**verdict)
        return
    lib = env.m.ops_moe__prerouted_library
    real = lib.library
    lib.library = (lambda: (_ for _ in ()).throw(RuntimeError("injected build failure"))) if RANK == 1 else real
    try:
        lib.load_agreed(env.mapping)
        raised = False
    except RuntimeError as exc:
        raised = "failed to load on at least one rank" in str(exc)
    finally:
        lib.library = real
    emit(what="agreed_load_negative", injected_rank=1, raised_everywhere=check(raised, "agreed load: a rank went on"))

    for entry, op in (("a2a_stack_dispatch", env.m.ops_comm_a2a_stack_dispatch.a2a_stack_dispatch),
                      ("prerouted_experts", env.m.ops_moe_prerouted_experts.prerouted_experts),
                      ("finalize_push", env.m.ops_moe_finalize_push.finalize_push),
                      ("a2a_stack_combine", env.m.ops_comm_a2a_stack_combine.a2a_stack_combine)):
        for c in op.CELLS:
            cell(env, entry, c)
    injection(env)
    graph(env)
    abandon(env)
    abandon_replay(env)
    interleave(env, args.rounds)
    if args.timing:
        timing(env)
    if args.stamp:
        stamp(env)

    verdict = dict(what="verdict", all_pass=everywhere(not FAILS), fails=FAILS, ep=EP, secs=round(time.time() - t0, 1))
    emit(**verdict)
    if RANK == 0:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"VERDICT_stack_ep{EP}.json"), "w") as f:
            json.dump(verdict, f, indent=1)


if __name__ == "__main__":
    main()
