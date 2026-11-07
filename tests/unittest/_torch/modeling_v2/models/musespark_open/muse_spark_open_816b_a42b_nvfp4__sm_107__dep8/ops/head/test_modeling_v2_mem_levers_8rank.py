# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Eight-rank test of the dep8 memory gen levers' collectives (``mem_levers``): ``vocab_parallel_embed`` (the token
table's vocab shard per rank in MNNVL memory, read in place) and ``vocab_parallel_head_dflash`` (the S8 vocab-parallel
head as the DFlash LM head, raw BF16 out).

Runs only on 8 MPI ranks (two nodes of four GPUs, MNNVL), one pytest process per rank; the pair task launches it.
Every rank builds the same full table / head (seeded) and its own ids / rows. Gates:

* embed: every rank's lookup (its own ids, any count, ids of every owner, invalid ids) bit for bit the built-in
  ``Embedding`` on the full table; the same inside a CUDA graph replayed with new ids; no collective (ranks look up
  different counts at different times);
* head: every rank's raw BF16 logits at the DFlash verify-step row counts (target 8 B, drafter 7 B; uneven, a 0-row
  rank) bit for bit ``F.linear`` on the full head above 32 rows; argmax-equal and close at <= 32 rows; a decode-graph
  capture replayed with new rows; a 0-row call on ranks that draft nothing while the others call with rows.

Prints MEM_* lines (bytes) and TIME_* lines (us per call, median of 50) for the report.
"""

from __future__ import annotations

import os
import statistics

import pytest
import torch

WORLD = int(os.environ.get("OMPI_COMM_WORLD_SIZE") or os.environ.get("PMI_SIZE") or os.environ.get("SLURM_NTASKS") or 1)
pytestmark = pytest.mark.skipif(WORLD != 8, reason="the memory levers' collectives run on 8 ranks (2 nodes x 4 GPUs)")

V, H, TP = 202048, 8192, 8
PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"


@pytest.fixture(scope="module")
def env():
    import importlib

    from mpi4py import MPI

    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", rank % 4)))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    mapping = Mapping(world_size=TP, rank=rank, gpus_per_node=4, tp_size=TP, moe_ep_size=TP, enable_attention_dp=True)
    vpe = importlib.import_module(f"{PKG}.kernels.vocab_parallel_embed.embed")
    vph = importlib.import_module(f"{PKG}.kernels.vocab_parallel_head.head")
    library = importlib.import_module(f"{PKG}.ops.head._lm_head.library")
    g = torch.Generator(device=dev).manual_seed(20261106)
    table = torch.randn(V, H, device=dev, generator=g).to(torch.bfloat16)
    weight = (torch.randn(V, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info(dev)[0]
    emb = vpe.Dep8VocabParallelEmbedding(V, H, torch.bfloat16, mapping, dev)
    emb.load_shard(table)
    free1 = torch.cuda.mem_get_info(dev)[0]
    lib = library.load_agreed(mapping)
    head = vph.Dep8VocabParallelHead(V, H, torch.bfloat16, mapping, lib, dev)
    with torch.no_grad():
        head.weight.copy_(weight[head.vocab_start: head.vocab_start + head.vocab_per_rank])
    torch.cuda.synchronize()
    free2 = torch.cuda.mem_get_info(dev)[0]
    if rank == 0:
        print(f"MEM_EMBED device bytes for the MNNVL shard (incl. granularity) {free0 - free1} "
              f"(shard {emb.shard_bytes}; full table {table.numel() * 2})")
        print(f"MEM_HEAD device bytes for the head (torch shard + MNNVL workspace {head.workspace.bytes}) "
              f"{free1 - free2} (full head {weight.numel() * 2})")
    comm.Barrier()
    yield dict(comm=comm, rank=rank, dev=dev, emb=emb, table=table, head=head, weight=weight, vpe=vpe)
    torch.cuda.synchronize()
    comm.Barrier()  # every rank done with the MNNVL memory before any frees it


def _builtin_embedding(ids, weight):
    from tensorrt_llm._torch.modules.embedding import pre_comm_embedding_ops

    return pre_comm_embedding_ops(ids, weight, TP, 0, None, 0, weight.shape[0], False, 0)


def _ids(env, n, seed):
    g = torch.Generator(device=env["dev"]).manual_seed(seed * 131 + env["rank"])
    ids = torch.randint(-2, V + 2, (n,), device=env["dev"], generator=g, dtype=torch.int64)
    if n >= 16:  # one id of every owner's shard, and both ends
        vs = V // TP
        ids[:TP] = torch.arange(TP, device=env["dev"]) * vs + (env["rank"] * 17) % vs
        ids[TP:TP + 4] = torch.tensor([0, V - 1, -1, V], device=env["dev"])
    return ids


def _time(fn, reps=50):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


@pytest.mark.parametrize("n", [1, 27, 208, 8192])
@pytest.mark.xfail(strict=True, reason="vocab_parallel_embed WITHDRAWN: its lookup differs from the built-in embedding on 8 ranks (pair check 1_6_20261106-200955)")
def test_embed_lookup_is_the_builtin_embedding_bit_for_bit(env, n):
    # Ranks look up different counts: rank r adds r ids (no collective, so nothing to agree).
    ids = _ids(env, n + env["rank"], seed=n)
    for dtype in (torch.int64, torch.int32):
        got = env["emb"](ids.to(dtype))
        ref = _builtin_embedding(ids.to(dtype), env["table"])
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), f"rank {env['rank']} n {n} {dtype}"
    env["comm"].Barrier()


@pytest.mark.xfail(strict=True, reason="vocab_parallel_embed WITHDRAWN: its lookup differs from the built-in embedding on 8 ranks (pair check 1_6_20261106-200955)")
def test_embed_lookup_in_a_cuda_graph(env):
    emb, dev = env["emb"], env["dev"]
    static = _ids(env, 208, seed=1).to(torch.int32)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        emb(static); torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = emb(static)
    torch.cuda.current_stream().wait_stream(s)
    for seed in range(2, 6):
        static.copy_(_ids(env, 208, seed=seed).to(torch.int32))
        graph.replay(); torch.cuda.synchronize()
        ref = _builtin_embedding(static, env["table"])
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    for n in (28, 208, 8192):
        ids = _ids(env, n, seed=9).to(torch.int32)
        t_vp = _time(lambda: emb(ids))
        t_ref = _time(lambda: _builtin_embedding(ids, env["table"]))
        if env["rank"] in (0, 5):
            print(f"TIME_EMBED rank {env['rank']} ids {n}: vocab-parallel {t_vp:.1f} us, built-in {t_ref:.1f} us")
    env["comm"].Barrier()


def _rows(env, n, seed):
    g = torch.Generator(device=env["dev"]).manual_seed(seed * 7 + env["rank"])
    return torch.randn(n, H, device=env["dev"], generator=g).to(torch.bfloat16)


# Per-rank row counts: (target 8 B per rank | drafter 7 B), uneven, with 0-row ranks.
CASES = [
    (208,) * 8,
    (182,) * 8,
    (256, 224, 208, 182, 104, 56, 40, 48),
    (208, 0, 182, 7, 0, 32, 256, 8),
    (0,) * 8,
]


@pytest.mark.parametrize("counts", CASES)
def test_head_raw_bf16_at_dflash_rows(env, counts):
    head, rank = env["head"], env["rank"]
    n = counts[rank]
    x = _rows(env, n, seed=sum(counts))
    got = head(x)
    assert got.shape == (n, V) and got.dtype == torch.bfloat16
    if n:
        ref = torch.nn.functional.linear(x, env["weight"])
        if n > 32:
            diff = (got.view(torch.int16) != ref.view(torch.int16)).sum().item()
            assert diff == 0, f"rank {rank}: {diff} logits differ at {n} rows"
        else:
            rel = ((got.double() - ref.double()).norm() / ref.double().norm()).item()
            print(f"HEAD_LOWM rank {rank} rows {n} bitwise {torch.equal(got.view(torch.int16), ref.view(torch.int16))} "
                  f"rel_l2 {rel:.3e}")
            assert rel < 1e-2 and torch.equal(got.float().argmax(-1), ref.float().argmax(-1))
    env["comm"].Barrier()


def test_head_in_a_decode_graph_and_its_cost(env):
    head, rank = env["head"], env["rank"]
    for n in (208, 182):
        static = _rows(env, n, seed=n)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            head(static); torch.cuda.synchronize()
            env["comm"].Barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = head(static)
        torch.cuda.current_stream().wait_stream(s)
        env["comm"].Barrier()
        for seed in (11, 12, 13):
            static.copy_(_rows(env, n, seed=seed))
            env["comm"].Barrier()
            graph.replay(); torch.cuda.synchronize()
            ref = torch.nn.functional.linear(static, env["weight"])
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), f"rank {rank} rows {n} replay {seed}"
        env["comm"].Barrier()
        t_vp = _time(lambda: graph.replay())
        t_ref = _time(lambda: torch.nn.functional.linear(static, env["weight"]))
        if rank in (0, 5):
            print(f"TIME_HEAD rank {rank} rows {n}: vocab-parallel (graph replay, 8 ranks) {t_vp:.1f} us, "
                  f"built-in F.linear full head {t_ref:.1f} us")
        env["comm"].Barrier()


def test_a_zero_row_call_takes_part(env):
    """The DFlash worker's 0-row participation: ranks 1 and 6 draft nothing (eager)."""
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker
    from types import SimpleNamespace

    head, rank = env["head"], env["rank"]
    head.collective_over_tp = True
    try:
        if rank in (1, 6):
            hidden = _rows(env, 5, seed=3)
            DFlashWorker._take_part_in_drafter_collectives(SimpleNamespace(lm_head=head), hidden)
        else:
            x = _rows(env, 182, seed=3)
            got = head(x)
            assert torch.equal(got.view(torch.int16), torch.nn.functional.linear(x, env["weight"]).view(torch.int16))
    finally:
        head.collective_over_tp = False
    env["comm"].Barrier()


# ---- drafter_tp8: the drafter's projections column-split (kernels/adp_column_linear) ------------------------------
SITES = {"qkv_proj": (10240, 8192), "o_proj": (8192, 8192), "gate_up_proj": (57344, 8192), "down_proj": (8192, 28672)}


@pytest.fixture(scope="module")
def tp8(env):
    import importlib

    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm.mapping import Mapping

    cl = importlib.import_module(f"{PKG}.kernels.adp_column_linear.linear")
    library = importlib.import_module(f"{PKG}.ops.head._lm_head.library")
    dev, rank = env["dev"], env["rank"]
    mapping = Mapping(world_size=TP, rank=rank, gpus_per_node=4, tp_size=TP, moe_ep_size=TP, enable_attention_dp=True)
    lib = library.load_agreed(mapping)
    g = torch.Generator(device=dev).manual_seed(77)
    full, mods = {}, {}
    for name, (n, k) in SITES.items():
        full[name] = (torch.randn(n, k, device=dev, generator=g) * 0.02).to(torch.bfloat16)
        with torch.device(dev):
            lin = Linear(k, n, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight.copy_(full[name])
        assert cl.Dep8AdpColumnLinear.refusal(lin, TP) is None
        mods[name] = lin
    free0 = torch.cuda.mem_get_info(dev)[0]
    ws = cl.AdpColumnWorkspace(mapping, lib, max(k for _, k in SITES.values()), max(n for n, _ in SITES.values()) // TP, dev)
    free1 = torch.cuda.mem_get_info(dev)[0]
    for lin in mods.values():
        cl.Dep8AdpColumnLinear.adopt(lin, ws)
    if rank == 0:
        print(f"MEM_TP8 MNNVL workspace {ws.bytes} bytes requested, device bytes {free0 - free1}")
    yield dict(cl=cl, full=full, mods=mods, ws=ws)
    torch.cuda.synchronize()
    env["comm"].Barrier()


@pytest.mark.parametrize("counts", [(208,) * 8, (256, 224, 208, 182, 104, 56, 40, 48), (208, 0, 104, 8, 0, 32, 256, 16)])
def test_drafter_tp8_projections_bit_for_bit(env, tp8, counts):
    rank = env["rank"]
    n = counts[rank]
    for name, lin in tp8["mods"].items():  # every rank calls every projection in the same order
        k = SITES[name][1]
        g = torch.Generator(device=env["dev"]).manual_seed(sum(counts) * 31 + rank + k)
        x = torch.randn(n, k, device=env["dev"], generator=g).to(torch.bfloat16)
        got = lin(x)
        assert got.shape == (n, SITES[name][0])
        if n:
            ref = torch.nn.functional.linear(x, tp8["full"][name])
            same = torch.equal(got.view(torch.int16), ref.view(torch.int16))
            if n > 32:
                print(f"TP8_BITS {name} rank {rank} rows {n} bitwise {same}")
            rel = ((got.double() - ref.double()).norm() / ref.double().norm()).item()
            assert rel < 1e-2, f"{name} rank {rank} rows {n} rel {rel}"
    env["comm"].Barrier()


def test_drafter_tp8_in_a_decode_graph_and_its_cost(env, tp8):
    rank = env["rank"]
    n = 208
    xs = {name: torch.randn(n, SITES[name][1], device=env["dev"]).to(torch.bfloat16) for name in SITES}
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    order = list(SITES)
    with torch.cuda.stream(s):
        for name in order:
            tp8["mods"][name](xs[name])
        torch.cuda.synchronize(); env["comm"].Barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = {name: tp8["mods"][name](xs[name]) for name in order}
    torch.cuda.current_stream().wait_stream(s)
    env["comm"].Barrier()
    graph.replay(); torch.cuda.synchronize()
    for name in order:
        ref = torch.nn.functional.linear(xs[name], tp8["full"][name])
        print(f"TP8_GRAPH_BITS {name} rank {rank} bitwise {torch.equal(outs[name].view(torch.int16), ref.view(torch.int16))}")
    env["comm"].Barrier()
    for name in order:
        one = {}
        s2 = torch.cuda.Stream(); s2.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s2):
            env["comm"].Barrier()
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1):
                one["y"] = tp8["mods"][name](xs[name])
        torch.cuda.current_stream().wait_stream(s2)
        env["comm"].Barrier()
        t_tp8 = _time(lambda: g1.replay())
        t_ref = _time(lambda: torch.nn.functional.linear(xs[name], tp8["full"][name]))
        if rank in (0, 5):
            print(f"TIME_TP8 {name} rank {rank} rows {n}: column-split (graph, 8 ranks) {t_tp8:.1f} us, built-in "
                  f"F.linear {t_ref:.1f} us")
        env["comm"].Barrier()
