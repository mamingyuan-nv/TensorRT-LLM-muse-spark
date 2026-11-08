# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank test of the dep8 gen lever ``vocab_parallel_embed`` (the token table's vocab shard per rank in symmetric
MNNVL memory, read in place): 4 MPI ranks (one node, the lab gate) or 8 (two nodes), one pytest process per rank.

Every rank builds the same full table (seeded) and its own ids. Gates:

* every rank's lookup (its own ids, any count, ids of every owner's shard, invalid ids) is bit for bit the built-in
  ``Embedding`` under attention DP on the full table, for int32 and int64 ids; the module's table is BF16 (the image's
  DLPack packing types BF16 as float16: ``typed_segments``);
* the same inside a CUDA graph replayed with new ids;
* no collective in a lookup: ranks look up different counts at different times.

Prints MEM_EMBED (device bytes of the MNNVL shard) and TIME_EMBED (us per lookup, median of 50) lines.
"""

from __future__ import annotations

import os
import statistics

import pytest
import torch

WORLD = int(os.environ.get("OMPI_COMM_WORLD_SIZE") or os.environ.get("PMI_SIZE") or os.environ.get("SLURM_NTASKS") or 1)
pytestmark = pytest.mark.skipif(WORLD not in (4, 8), reason="vocab_parallel_embed's MNNVL table runs on 4 or 8 ranks")

V, H, TP = 202048, 8192, WORLD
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
    mapping = Mapping(world_size=TP, rank=rank, gpus_per_node=4, tp_size=TP, moe_ep_size=TP, enable_attention_dp=True)
    vpe = importlib.import_module(f"{PKG}.kernels.vocab_parallel_embed.embed")
    g = torch.Generator(device=dev).manual_seed(20261108)
    table = torch.randn(V, H, device=dev, generator=g).to(torch.bfloat16)
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info(dev)[0]
    emb = vpe.Dep8VocabParallelEmbedding(V, H, torch.bfloat16, mapping, dev)
    emb.load_shard(table)
    free1 = torch.cuda.mem_get_info(dev)[0]
    if rank == 0:
        print(f"MEM_EMBED device bytes for the MNNVL shard (incl. granularity) {free0 - free1} "
              f"(shard {emb.shard_bytes}; full table {table.numel() * 2}; {TP} ranks)")
    comm.Barrier()
    yield dict(comm=comm, rank=rank, dev=dev, emb=emb, table=table)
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
        a.record(); fn(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


def test_the_table_is_bf16(env):
    assert env["emb"].table.dtype == torch.bfloat16
    assert env["emb"].weight.dtype == torch.bfloat16
    me = env["rank"]; vs = V // TP
    assert torch.equal(env["emb"].weight.view(torch.int16), env["table"][me * vs:(me + 1) * vs].view(torch.int16))
    env["comm"].Barrier()


@pytest.mark.parametrize("n", [1, 27, 208, 8192])
def test_embed_lookup_is_the_builtin_embedding_bit_for_bit(env, n):
    # Ranks look up different counts: rank r adds r ids (no collective, so nothing to agree).
    ids = _ids(env, n + env["rank"], seed=n)
    for dtype in (torch.int64, torch.int32):
        got = env["emb"](ids.to(dtype))
        ref = _builtin_embedding(ids.to(dtype), env["table"])
        assert got.dtype == ref.dtype == torch.bfloat16
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), f"rank {env['rank']} n {n} {dtype}"
    env["comm"].Barrier()


def test_embed_lookup_in_a_cuda_graph(env):
    emb = env["emb"]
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
        if env["rank"] in (0, TP // 2 + 1):
            print(f"TIME_EMBED rank {env['rank']} ids {n}: vocab-parallel {t_vp:.1f} us, built-in {t_ref:.1f} us")
    env["comm"].Barrier()
