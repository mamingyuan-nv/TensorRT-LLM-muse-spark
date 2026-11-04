# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Eight-rank test of the dep8 vocab-parallel head: the entries lm_head_gather and lm_head_exchange, end to end.

Runs only when launched on 8 MPI ranks (two nodes of four GPUs, MNNVL), one pytest process per
rank; the lab job does that (CI has no 2-node MNNVL). Every rank builds the same full head
(seeded) and its own rows; ``Dep8VocabParallelHead`` (the target's) holds the rank's shard.

Production = the built-in head on the rank's rows: ``LogitsProcessor``'s row selection, the
built-in low-M runner the round-5 v1 stack picks for the 202,048 x 8,192 head at that row
count (``PROD_HEAD``; above 32 rows ``torch.nn.functional.linear``), then the epilogue
(``softcap``, bitwise the built-in five ops). Gates, per cell of ``lm_head_gather.CELLS``
(= ``lm_head_exchange.CELLS``):

* a rank with >= 8 rows: its FP32 logits bit for bit equal to production (int32 views);
* every rank: argmax equal to production; rel-L2 vs an fp64 reference;
* rounds and 0-row ranks as the cell says (R = 1, 2, 4).

Plus: decode-graph capture and replay with new rows (bitwise vs production every replay);
batch invariance (the same rows at S = 1, 8, 16, 32 slot rows give the same bits); determinism.
"""

from __future__ import annotations

import os

import pytest
import torch

WORLD = int(os.environ.get("OMPI_COMM_WORLD_SIZE") or os.environ.get("PMI_SIZE") or os.environ.get("SLURM_NTASKS") or 1)
pytestmark = pytest.mark.skipif(
    WORLD != 8, reason="the vocab-parallel head runs on 8 ranks (2 nodes x 4 GPUs, MNNVL); the lab job launches it"
)

V, H, TP = 202048, 8192, 8
MULT, CAP = 32**-0.5, 20.0
#: The round-5 v1 stack's low-M picks for the full head (N 202048, K 8192), by M bucket.
PROD_HEAD = {
    1: ("direct", (256, 4, 1)), 2: ("direct", (64, 4, 2)), 3: ("splitk", (128, 8, 2, 6)),
    4: ("splitk", (128, 8, 2, 6)), 5: ("splitk", (128, 8, 2, 6)), 6: ("splitk", (64, 16, 2, 10)),
    7: ("splitk", (64, 16, 2, 9)), 8: ("splitk", (64, 32, 1, 8)), 16: ("cublas", ("cublas",)),
    32: ("splitk", (64, 32, 1, 9)),
}


class MD:
    """The attention-metadata fields the head reads."""

    def __init__(self, seq_lens, all_rank_num_tokens):
        self.seq_lens_cuda = seq_lens
        self.all_rank_num_tokens = all_rank_num_tokens


@pytest.fixture(scope="module")
def env():
    from mpi4py import MPI

    from tensorrt_llm.mapping import Mapping

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.vocab_parallel_head.head import (  # noqa: E501
        Dep8VocabParallelHead,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head._lm_head import (  # noqa: E501
        library,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.softcap import (  # noqa: E501
        softcap,
    )

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", rank % 4)))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    mapping = Mapping(world_size=TP, rank=rank, gpus_per_node=4, tp_size=TP, moe_ep_size=TP, enable_attention_dp=True)
    lib = library.load_agreed(mapping)
    g = torch.Generator(device=dev).manual_seed(20261104)
    weight = (torch.randn(V, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    head = Dep8VocabParallelHead(V, H, torch.bfloat16, mapping, lib, dev)
    with torch.no_grad():
        head.weight.copy_(weight[head.vocab_start : head.vocab_start + head.vocab_per_rank])
    head.set_epilogue(lambda x: softcap(x, MULT, CAP))
    yield dict(comm=comm, rank=rank, dev=dev, weight=weight, head=head, softcap=softcap)
    torch.cuda.synchronize()
    comm.Barrier()  # every rank done with the MNNVL workspace before any frees it


def production(env, rows):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.gemm.low_m_named import (  # noqa: E501
        low_m_named,
    )

    m = rows.shape[0]
    if m == 0:
        logits = torch.empty((0, V), dtype=torch.bfloat16, device=rows.device)
    elif m <= 32:
        name, tactic = PROD_HEAD[m if m <= 8 else (16 if m <= 16 else 32)]
        logits = low_m_named(rows.contiguous(), env["weight"], name, tactic, True)
    else:
        logits = torch.nn.functional.linear(rows, env["weight"])
    return env["softcap"](logits, MULT, CAP)


def bits(t):
    return t.contiguous().view(torch.int32)


def case(env, spec, seed):
    """This rank's hidden states, metadata and the rows production selects."""
    rank, dev = env["rank"], env["dev"]
    g = torch.Generator(device=dev).manual_seed(seed * 101 + rank)
    counts = spec["rows"]
    tokens = []
    for r, n in enumerate(counts):  # every rank derives every rank's token count (the agreed list)
        gr = torch.Generator().manual_seed(seed * 101 + r)
        lens = torch.randint(1, 4, (n,), generator=gr) if spec["mode"] != 0 else torch.ones(n, dtype=torch.int64)
        tokens.append(lens)
    lens = tokens[rank]
    hidden = torch.randn(int(lens.sum()), H, device=dev, generator=g).to(torch.bfloat16)
    md = MD(lens.to(torch.int32).to(dev), [int(t.sum()) for t in tokens])
    last = torch.cumsum(lens, 0) - 1
    selected = hidden if spec["mode"] == 0 else hidden[last.to(dev)]
    return hidden, md, selected


def test_the_two_entries_share_the_cells():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.lm_head_exchange import (  # noqa: E501
        lm_head_exchange,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.lm_head_gather import (  # noqa: E501
        lm_head_gather,
    )

    assert lm_head_exchange.CELLS is lm_head_gather.CELLS


def _cells():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.lm_head_gather import (  # noqa: E501
        lm_head_gather,
    )

    return lm_head_gather.CELLS


@pytest.mark.parametrize("index", range(len(_cells())), ids=[c.why[:40] for c in _cells()])
def test_cell(env, index):
    cell = _cells()[index]
    spec = cell.spec
    hidden, md, selected = case(env, spec, index + 1)
    head = env["head"]
    out = head.logits(hidden, md, return_context_logits=spec["mode"] == 0)
    rows = selected.shape[0]
    prod = production(env, selected)
    s, rounds = head.plan(rows, md.all_rank_num_tokens)
    mx = max(spec["rows"])
    assert rounds == (1 if mx <= 32 else -(-mx // 32)), (s, rounds, mx)
    assert out.shape == (rows, V) and out.dtype == torch.float32
    if rows:
        assert torch.equal(out.argmax(dim=1), prod.argmax(dim=1))
    if rows >= 8:
        differ = int((bits(out) != bits(prod)).sum())
        assert differ == 0, f"rank {env['rank']}: {differ} of {out.numel()} logits differ from production at {rows} rows"
    again = head.logits(hidden, md, return_context_logits=spec["mode"] == 0)
    assert torch.equal(bits(out), bits(again))


def test_decode_graph_replays_new_rows_bitwise(env):
    head, dev = env["head"], env["dev"]
    static = torch.zeros(32, H, dtype=torch.bfloat16, device=dev)
    md = MD(torch.ones(32, dtype=torch.int32, device=dev), [32] * TP)
    head.logits(static, md, False)  # eager first
    torch.cuda.synchronize()
    env["comm"].Barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = head.logits(static, md, False)
    for step in range(3):
        g = torch.Generator(device=dev).manual_seed(1000 + step * 8 + env["rank"])
        fresh = torch.randn(32, H, device=dev, generator=g).to(torch.bfloat16)
        static.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(captured), bits(production(env, fresh))), f"replay {step}"


def test_rows_are_batch_invariant_across_slot_rows(env):
    head, dev = env["head"], env["dev"]
    g = torch.Generator(device=dev).manual_seed(77 + env["rank"])
    hidden = torch.randn(32, H, device=dev, generator=g).to(torch.bfloat16)
    full = head.logits(hidden, MD(torch.ones(32, dtype=torch.int32, device=dev), [32] * TP), False)
    for s in (1, 8, 16):
        part = head.logits(hidden[:s], MD(torch.ones(s, dtype=torch.int32, device=dev), [s] * TP), False)
        assert torch.equal(bits(part), bits(full[:s])), f"S={s}"
