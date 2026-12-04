# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ctx lever ``ctx_tile_pick``: the pick rule, the dispatch, and tile 128 bitwise against tile 256 on GB300."""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (
    ctx_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (
    ctx_tile_pick as pick,
)


def _gb300():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def test_named_only():
    assert "ctx_tile_pick" in ctx_levers.LEVERS
    assert ctx_levers.requested({}) == ()
    assert "ctx_tile_pick" in ctx_levers.requested({ctx_levers.ENV: "ctx_cute_experts,ctx_tile_pick"})
    assert ctx_levers.LEVERS.index("ctx_tile_pick_gen") == ctx_levers.LEVERS.index("ctx_tile_pick") + 1
    assert "ctx_tile_pick_gen" not in ctx_levers.requested({ctx_levers.ENV: "ctx_cute_experts,ctx_tile_pick"})


def test_rule():
    assert pick.picks_small(pick.PICK_ROWS * 256 // 8)
    assert not pick.picks_small(pick.PICK_ROWS * 256 // 8 + 1)
    assert not pick.picks_small(None)
    assert pick.picks_tiny(pick.TINY_ROWS * 256 // 8)
    assert not pick.picks_tiny(pick.TINY_ROWS * 256 // 8 + 1)
    assert not pick.picks_tiny(None)


def test_dispatch():
    class Call:
        entry = "e"

        def __init__(self, tag):
            self.tag = tag

        def forms(self, rows):
            return "e"

        def __call__(self, *a):
            return self.tag

    p = pick.TilePick(Call("big"), Call("small"))
    assert p(None, None, None, None, "e") == "big"
    p.round_tokens = 4096
    assert p(None, None, None, None, "e") == "small"
    p.round_tokens = 30000
    assert p(None, None, None, None, "e") == "big"


def test_dispatch_tiny():
    class Call:
        entry = "e"

        def __init__(self, tag):
            self.tag = tag

        def forms(self, rows):
            return "e"

        def __call__(self, *a):
            return self.tag

    accepted = {64}
    p = pick.TilePick(Call("big"), Call("small"), Call("tiny"), lambda rows: rows in accepted)
    x = torch.empty(64, 1)
    p.round_tokens = 2048            # 64 rows per local expert
    assert p(x, None, None, None, "e") == "tiny"
    assert p(torch.empty(32, 1), None, None, None, "e") == "small"   # the runner does not take the config at 32 rows
    p.round_tokens = 3000            # 94 rows per local expert
    assert p(x, None, None, None, "e") == "small"
    p.round_tokens = 4096            # 128 rows per local expert
    assert p(x, None, None, None, "e") == "small"
    p.round_tokens = 30000
    assert p(x, None, None, None, "e") == "big"
    p.round_tokens = None
    assert p(x, None, None, None, "e") == "big"


def _e4m3(shape, gen):
    exp = torch.randint(4, 9, shape, generator=gen, device="cuda", dtype=torch.int32)
    man = torch.randint(0, 8, shape, generator=gen, device="cuda", dtype=torch.int32)
    return ((exp << 3) | man).to(torch.uint8)


@pytest.mark.skipif(not _gb300(), reason="GB300 (sm103) only")
@pytest.mark.parametrize("tokens_per_rank", [(2048, 0, 0, 0), (2048, 2048, 512, 900), (3000, 2500, 2000, 1500),
                                             (8192, 4000, 0, 0)])
def test_tile128_bitwise(tokens_per_rank):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.cute_experts_sm103 import (
        cute_experts_sm103,
    )

    e, offset, hidden, inter = 64, 64, 4096, 4096
    gen = torch.Generator(device="cuda").manual_seed(sum(tokens_per_rank))
    w1 = torch.randint(0, 256, (e, 2 * inter, hidden // 2), generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
    s1 = _e4m3((e, 2 * inter, hidden // 16), gen)
    w2 = torch.randint(0, 256, (e, hidden, inter // 2), generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
    s2 = _e4m3((e, hidden, inter // 16), gen)
    a1 = torch.full((2 * e,), 1e-3, device="cuda")
    a2 = torch.full((e,), 1e-3, device="cuda")
    rows = 4 * max(tokens_per_rank)
    real = sum(tokens_per_rank)
    x = torch.randint(0, 256, (rows, hidden // 2), generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
    xs = _e4m3((rows * hidden // 16,), gen)
    pop = torch.rand(256, generator=gen, device="cuda") + 0.1
    ids = torch.full((rows, 8), -1, dtype=torch.int32, device="cuda")
    ids[:real] = torch.multinomial(pop.expand(real, 256).contiguous(), 8, generator=gen).to(torch.int32)
    w = torch.full((rows, 8), 0.125, device="cuda")
    out256, idx256 = cute_experts_sm103(x, xs, ids, w, w1, s1, w2, s2, a1, a2, offset)
    m = idx256 >= 0
    r256 = out256[idx256[m].long()].view(torch.int16)
    assert int(m.sum()) > 0
    for op in (pick.cute_experts_sm103_tile128, pick.cute_experts_sm103_tile128_fc2_n192):
        out128, idx128 = op(x, xs, ids, w, w1, s1, w2, s2, a1, a2, offset)
        assert torch.equal(m, idx128 >= 0)
        assert torch.equal(r256, out128[idx128[m].long()].view(torch.int16))


@pytest.mark.skipif(not _gb300(), reason="GB300 (sm103) only")
@pytest.mark.parametrize("tokens_per_rank", [(2048, 0, 0, 0), (2300, 0, 0, 0), (2048, 200, 50, 0), (0, 0, 2100, 0)])
def test_tiny_bitwise(tokens_per_rank):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.cute_experts_sm103 import (
        cute_experts_sm103,
    )

    e, offset, hidden, inter = 64, 64, 4096, 4096
    gen = torch.Generator(device="cuda").manual_seed(sum(tokens_per_rank) + 7)
    w1 = torch.randint(0, 256, (e, 2 * inter, hidden // 2), generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
    s1 = _e4m3((e, 2 * inter, hidden // 16), gen)
    w2 = torch.randint(0, 256, (e, hidden, inter // 2), generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
    s2 = _e4m3((e, hidden, inter // 16), gen)
    a1 = torch.full((2 * e,), 1e-3, device="cuda")
    a2 = torch.full((e,), 1e-3, device="cuda")
    rows = 4 * max(tokens_per_rank)
    real = sum(tokens_per_rank)
    assert pick.picks_tiny(real)
    x = torch.randint(0, 256, (rows, hidden // 2), generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
    xs = _e4m3((rows * hidden // 16,), gen)
    pop = torch.rand(256, generator=gen, device="cuda") + 0.1
    ids = torch.full((rows, 8), -1, dtype=torch.int32, device="cuda")
    ids[:real] = torch.multinomial(pop.expand(real, 256).contiguous(), 8, generator=gen).to(torch.int32)
    w = torch.full((rows, 8), 0.125, device="cuda")
    assert pick.TinyConfigs(e, offset)(rows)
    out256, idx256 = cute_experts_sm103(x, xs, ids, w, w1, s1, w2, s2, a1, a2, offset)
    outg, idxg = pick.trtllm_gen_tiny(x, xs, ids, w, w1, s1, w2, s2, a1, a2, offset)
    m = idx256 >= 0
    assert int(m.sum()) > 0 and torch.equal(m, idxg >= 0)
    assert torch.equal(out256[idx256[m].long()].view(torch.int16), outg[idxg[m].long()].view(torch.int16))
