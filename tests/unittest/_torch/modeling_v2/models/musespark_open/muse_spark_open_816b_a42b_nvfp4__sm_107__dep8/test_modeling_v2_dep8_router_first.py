# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gen lever ``router_first`` (``Dep8MoE._d8_prepare_overlapped`` with ``_d8_router_first``): the router + top-8 run
on the current stream and the pool + quant on the side stream, instead of the reverse; the same calls on the same
inputs, so the same bits.

One GPU: ``_d8_prepare_overlapped`` is called on a stand-in whose ``_d8_route`` / ``_d8_pool`` / ``_d8_expert_input``
run real kernels (a BF16 GEMM + an FP32 split-K-like reduction + top-8 for the router, a BF16 GEMM + an RMS norm for
the pool) and record the stream each ran on. Checked: each path runs on its stream (default: pool on the current
stream, router on the side stream; ``router_first``: the reverse); the outputs equal the one-stream chain's bit for
bit, eagerly and replayed from a CUDA graph on new inputs; the current stream holds the join (a kernel after the call
sees both results).
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.moe import (  # noqa: E501
    Dep8MoE,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN, POOLED, EXPERTS = 2048, 1024, 256


def _stand_in(side, router_first, seen, quantized=False):
    g = torch.Generator(device="cuda").manual_seed(7)
    w_router = (torch.randn(EXPERTS, HIDDEN, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    w_pool = (torch.randn(POOLED, HIDDEN, generator=g, device="cuda") * 0.02).to(torch.bfloat16)

    def route(h):
        seen["router"] = torch.cuda.current_stream().cuda_stream
        parts = torch.stack([torch.nn.functional.linear(c, w) for c, w in zip(h.float().chunk(4, dim=1),
                                                                               w_router.float().chunk(4, dim=1))])
        logits = parts.sum(0)
        scores, ids = torch.sigmoid(logits).topk(8, dim=1)
        return logits, ids.to(torch.int32), scores.to(torch.bfloat16)

    def pool(h):
        seen["pool"] = torch.cuda.current_stream().cuda_stream
        return torch.nn.functional.linear(h, w_pool)

    def expert_input(pooled, fused):
        assert fused
        seen["quant"] = torch.cuda.current_stream().cuda_stream
        v = pooled.float()
        normed = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        if quantized:
            # the served fused pre-expert quant returns an Fp4QuantizedTensor (no record_stream of its own)
            from tensorrt_llm._torch.utils import Fp4QuantizedTensor

            return Fp4QuantizedTensor(normed.view(torch.uint8)[:, : normed.shape[1]].contiguous(),
                                      normed.view(torch.uint8)[:, :16].contiguous())
        return normed

    return SimpleNamespace(_d8_overlap=side, _d8_router_first=router_first, nvtx=lambda name: contextlib.nullcontext(),
                           _d8_route=route, _d8_pool=pool, _d8_expert_input=expert_input)


def _one_stream(moe, h):
    _logits, ids, scales = moe._d8_route(h)
    return moe._d8_expert_input(moe._d8_pool(h), fused=True), ids, scales


def _bits(t):
    if not isinstance(t, torch.Tensor):  # an Fp4QuantizedTensor: both its tensors
        return torch.cat([t.fp4_tensor.flatten(), t.scaling_factor.flatten()])
    return t.contiguous().view(torch.int16) if t.dtype == torch.bfloat16 else t.contiguous()


@pytest.mark.parametrize("router_first", [False, True], ids=["pool_first", "router_first"])
def test_eager_placement_with_the_served_quantized_activation(router_first):
    """The served fused quant returns an Fp4QuantizedTensor: the eager path's record_stream must reach its tensors
    (job 2556102's arm b failed on 'Fp4QuantizedTensor' object has no attribute 'record_stream')."""
    side = torch.cuda.Stream()
    moe = _stand_in(side, router_first, {}, quantized=True)
    h = torch.randn(40, HIDDEN, device="cuda").to(torch.bfloat16)
    got = Dep8MoE._d8_prepare_overlapped(moe, h)
    want = _one_stream(moe, h)
    torch.cuda.synchronize()
    for a, b in zip(got, want):
        assert torch.equal(_bits(a), _bits(b))


@pytest.mark.parametrize("router_first", [False, True], ids=["pool_first", "router_first"])
@pytest.mark.parametrize("rows", [1, 8, 40, 128])
def test_placement_streams_and_bits(router_first, rows):
    side = torch.cuda.Stream()
    seen = {}
    moe = _stand_in(side, router_first, seen)
    h = torch.randn(rows, HIDDEN, device="cuda").to(torch.bfloat16)
    want = _one_stream(moe, h)
    main = torch.cuda.current_stream().cuda_stream
    got = Dep8MoE._d8_prepare_overlapped(moe, h)
    after = got[0].float().sum() + got[2].float().sum()  # on the current stream: must see both paths' results
    torch.cuda.synchronize()
    on_main = "router" if router_first else "pool"
    on_side = "pool" if router_first else "router"
    assert seen[on_main] == main and seen[on_side] == side.cuda_stream
    assert seen["quant"] == seen["pool"]
    for a, b in zip(got, want):
        assert torch.equal(_bits(a), _bits(b))
    assert float(after) == float(want[0].float().sum() + want[2].float().sum())


@pytest.mark.parametrize("router_first", [False, True], ids=["pool_first", "router_first"])
def test_placement_in_a_cuda_graph_replays_the_one_stream_bits(router_first):
    side = torch.cuda.Stream()
    moe = _stand_in(side, router_first, {})
    static = torch.randn(40, HIDDEN, device="cuda").to(torch.bfloat16)
    Dep8MoE._d8_prepare_overlapped(moe, static)  # warm
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out = Dep8MoE._d8_prepare_overlapped(moe, static)
    torch.cuda.current_stream().wait_stream(stream)
    for seed in range(3):
        static.copy_(torch.randn(40, HIDDEN, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
                     .to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        want = _one_stream(moe, static)
        for a, b in zip(out, want):
            assert torch.equal(_bits(a), _bits(b))
