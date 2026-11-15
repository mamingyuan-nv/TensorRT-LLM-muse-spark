# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Eight-rank test of the dep8 memory gen levers' collectives (``mem_levers``): the S8 vocab-parallel head
under DFlash row counts (raw BF16 out) and the vocab-parallel embedding.

Runs only on 8 MPI ranks (two nodes of four GPUs, MNNVL), one pytest process per rank; the pair task launches it.
Every rank builds the same full head (seeded) and its own rows. Gates:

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
    vph = importlib.import_module(f"{PKG}.kernels.vocab_parallel_head.head")
    library = importlib.import_module(f"{PKG}.ops.head._lm_head.library")
    g = torch.Generator(device=dev).manual_seed(20261106)
    weight = (torch.randn(V, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    torch.cuda.synchronize()
    free1 = torch.cuda.mem_get_info(dev)[0]
    lib = library.load_agreed(mapping)
    head = vph.Dep8VocabParallelHead(V, H, torch.bfloat16, mapping, lib, dev)
    with torch.no_grad():
        head.weight.copy_(weight[head.vocab_start: head.vocab_start + head.vocab_per_rank])
    torch.cuda.synchronize()
    free2 = torch.cuda.mem_get_info(dev)[0]
    if rank == 0:
        print(f"MEM_HEAD device bytes for the head (torch shard + MNNVL workspace {head.workspace.bytes}) "
              f"{free1 - free2} (full head {weight.numel() * 2})")
    comm.Barrier()
    yield dict(comm=comm, rank=rank, dev=dev, head=head, weight=weight)
    torch.cuda.synchronize()
    comm.Barrier()  # every rank done with the MNNVL memory before any frees it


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
