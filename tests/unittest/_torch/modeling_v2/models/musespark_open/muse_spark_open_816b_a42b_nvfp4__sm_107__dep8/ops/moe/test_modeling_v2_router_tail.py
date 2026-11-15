# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry router_tail (split-K sum x scale + top-8 + BF16 scales in one launch).

Every cell of ``RouterTail.CELLS``, with and without PDL:

* bit for bit the served three-kernel tail on the same partials: the TEP ``_router_gemm_sum_kernel``
  (logits), then above 128 rows the built-in ``_full_routing_kernel`` (TORCH_ORDER, launched as
  ``MuseSparkOpenRoutingMethod.apply`` launches it) and the scheduler's cast to BF16, at 1..128 rows
  ``fast_route`` -- logits, ids and weights, ties included;
* against the entry's ``reference``: logits within the FP32 sum's error, ids equal on every row whose 8th
  and 9th biased scores are apart, weights within one BF16 ulp.
"""

from __future__ import annotations

import zlib

import pytest
import torch
import triton

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    router_tail as mod,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.fast_route import (  # noqa: E501
    fast_route,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "router_tail requires a CUDA device"

op = mod.router_tail
EPS = 1e-20
SCALE = 1.7


def make_inputs(spec, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    splits = sms // (2 * triton.cdiv(rows, 128))
    partials = torch.randn(splits, rows, 256, generator=gen, device="cuda") * 0.3
    bias = torch.randn(256, generator=gen, device="cuda") * 0.1
    if spec.get("ties"):
        # Equal partials sum to equal logits: eight experts with one biased score at the boundary.
        partials[:, :, 40:48] = partials[:, :, 10:11] + 0.2
        bias[40:48] = bias[10]
        partials[:, :, 100:104] = partials[:, :, 40:41]
        bias[100:104] = bias[10]
        # Rows whose scores underflow to +0 but for three experts: ranks are the bias alone.
        partials[:, ::4, 3:] = -10.0
        bias[3:] = 0.0
    return partials.contiguous(), bias.contiguous()


def served(partials, bias):
    import importlib

    from tensorrt_llm._torch.models.modeling_musespark_open import _full_routing_kernel

    tep = importlib.import_module(mod.TEP_ROUTER_GEMM)
    splits, rows, _ = partials.shape
    logits = torch.empty((rows, 256), device="cuda", dtype=torch.float32)
    p2 = triton.next_power_of_2(splits)
    block = tep.SUM_TILE // p2
    tep._router_gemm_sum_kernel[(triton.cdiv(rows * 256, block),)](
        partials, logits, SCALE, rows * 256, SPLITS=splits, SPLITS_POW2=p2, BLOCK=block, num_warps=4, launch_pdl=True
    )
    if rows <= mod.FAST_MAX_ROWS:
        ids, weights = fast_route(logits, bias, EPS, True)
        return ids, weights, logits
    selected = torch.empty((rows, 8), device="cuda", dtype=torch.int32)
    weights = torch.empty((rows, 8), device="cuda", dtype=torch.float32)
    _full_routing_kernel[(rows,)](
        logits, bias, selected, weights, EPS, EXPERTS=256, TORCH_ORDER=True, num_warps=1 if rows >= 512 else 4
    )
    return selected, weights.to(torch.bfloat16), logits


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
@pytest.mark.parametrize("pdl", [True, False])
def test_cell(cell, pdl, certifying):
    certifying(op)
    partials, bias = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    rows = partials.shape[1]
    ids, weights, logits = op(partials, SCALE, bias, EPS, rows > mod.FAST_MAX_ROWS, pdl)
    s_ids, s_weights, s_logits = served(partials, bias)
    assert torch.equal(logits.view(torch.int32), s_logits.view(torch.int32)), "logits differ from the served sum"
    assert torch.equal(ids, s_ids), f"{int((ids != s_ids).sum())} ids differ from the served routing"
    assert torch.equal(weights.view(torch.int16), s_weights.view(torch.int16)), "weights differ from the served cast"
    r_ids, r_weights, r_logits = op.reference(partials, SCALE, bias, EPS, rows > mod.FAST_MAX_ROWS, pdl)
    assert (logits - r_logits).abs().max().item() <= 1e-5 * max(1.0, r_logits.abs().max().item())
    ranked = torch.sort(torch.sigmoid(r_logits) + bias, dim=1, descending=True).values
    clear = (ranked[:, 7] - ranked[:, 8]).abs() > 1e-5
    if clear.any():
        assert torch.equal(ids[clear], r_ids[clear])
        rel = (weights.float() - r_weights.float()).abs() / r_weights.float().abs().clamp_min(1e-30)
        assert rel[clear].max().item() <= 2.0**-8


def test_graph_replay_follows_new_partials():
    partials, bias = make_inputs(dict(rows=192), 7)
    ids, weights, _ = op(partials, SCALE, bias, EPS, True, True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_ids, g_weights, _ = op(partials, SCALE, bias, EPS, True, True)
    fresh, _ = make_inputs(dict(rows=192), 8)
    partials.copy_(fresh)
    g.replay()
    s_ids, s_weights, _ = served(partials, bias)
    assert torch.equal(g_ids, s_ids) and torch.equal(g_weights.view(torch.int16), s_weights.view(torch.int16))
