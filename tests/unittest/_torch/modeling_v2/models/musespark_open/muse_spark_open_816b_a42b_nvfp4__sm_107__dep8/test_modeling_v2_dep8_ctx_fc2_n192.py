# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ctx lever ``ctx_fc2_n192``: off unless named, installed before ``ctx_tile_pick``, and on GB300 the chain with FC2
at (256, 192) bitwise against the served chain per (token, slot) row."""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (
    ctx_levers,
)


def _gb300():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def test_named_only():
    assert "ctx_fc2_n192" in ctx_levers.LEVERS
    assert ctx_levers.requested({}) == ()
    assert ctx_levers.LEVERS.index("ctx_fc2_n192") < ctx_levers.LEVERS.index("ctx_tile_pick")
    names = ctx_levers.requested({ctx_levers.ENV: "ctx_tile_pick,ctx_cute_experts,ctx_fc2_n192"})
    assert names == ("ctx_cute_experts", "ctx_fc2_n192", "ctx_tile_pick")


def _e4m3(shape, gen):
    exp = torch.randint(4, 9, shape, generator=gen, device="cuda", dtype=torch.int32)
    man = torch.randint(0, 8, shape, generator=gen, device="cuda", dtype=torch.int32)
    return ((exp << 3) | man).to(torch.uint8)


@pytest.mark.skipif(not _gb300(), reason="GB300 (sm103) only")
@pytest.mark.parametrize("tokens_per_rank", [(2048, 0, 0, 0), (1612, 234, 3237, 6232), (0, 8192, 8186, 0),
                                             (7514, 7520, 7495, 7509), (8192, 8192, 8192, 8192)])
def test_fc2_n192_bitwise(tokens_per_rank):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.ctx_fc2_n192 import (
        cute_experts_sm103_fc2_n192,
    )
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
    out_s, idx_s = cute_experts_sm103(x, xs, ids, w, w1, s1, w2, s2, a1, a2, offset)
    out_n, idx_n = cute_experts_sm103_fc2_n192(x, xs, ids, w, w1, s1, w2, s2, a1, a2, offset)
    # moe_sort's order within an expert is not fixed from call to call: rows are compared through each call's own index
    m = idx_s >= 0
    assert torch.equal(m, idx_n >= 0)
    assert int(m.sum()) > 0
    assert torch.equal(out_s[idx_s[m].long()].view(torch.int16), out_n[idx_n[m].long()].view(torch.int16))
