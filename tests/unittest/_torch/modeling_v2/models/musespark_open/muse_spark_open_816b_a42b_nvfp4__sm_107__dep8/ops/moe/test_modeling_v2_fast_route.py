# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry fast_route (top-8 at 1..128 rows, BF16 scales).

Every cell of ``FastRoute.CELLS``:

* bit for bit the built-in path at the same rows: ``_full_routing_kernel`` (TORCH_ORDER off,
  launched as ``MuseSparkOpenRoutingMethod.apply`` launches it) for ids and FP32 weights, then
  the MoE scheduler's cast of the weights to BF16 -- ties at the top-8 boundary included;
* against the entry's ``reference`` (plain torch): ids equal on every row whose 8th and 9th
  biased scores are apart by more than the sigmoid's last-bit difference between Triton and
  torch, weights within one BF16 ulp.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.fast_route import (  # noqa: E501
    fast_route as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "fast_route requires a CUDA device"

EPS = 1e-20


def make_inputs(spec, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    logits = torch.randn(rows, 256, generator=gen, device="cuda") * 2.0
    bias = torch.randn(256, generator=gen, device="cuda") * 0.1
    if spec.get("ties"):
        # Eight experts with one biased score, straddling the top-8 boundary on every row.
        logits[:, 40:48] = logits[:, 10:11] + 3.0
        bias[40:48] = bias[10]
        logits[:, 100:104] = logits[:, 40:41]
        bias[100:104] = bias[10]
        # Rows whose scores underflow to +0 for all but two experts: ranks are the bias alone.
        logits[::4, 3:] = -200.0
        bias[3:] = 0.0
    return logits.contiguous(), bias.contiguous()


def builtin(logits, bias):
    from tensorrt_llm._torch.models.modeling_musespark_open import _full_routing_kernel

    rows = logits.shape[0]
    selected = torch.empty((rows, 8), device="cuda", dtype=torch.int32)
    weights = torch.empty((rows, 8), device="cuda", dtype=torch.float32)
    _full_routing_kernel[(rows,)](
        logits, bias, selected, weights, EPS, EXPERTS=256, TORCH_ORDER=False,
        num_warps=1 if rows >= 512 else 4,
    )
    return selected, weights.to(torch.bfloat16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
@pytest.mark.parametrize("pdl", [True, False])
def test_cell(cell, pdl, certifying):
    certifying(op)
    logits, bias = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    ids, weights = op(logits, bias, EPS, pdl)
    b_ids, b_weights = builtin(logits, bias)
    assert ids.dtype == torch.int32 and weights.dtype == torch.bfloat16
    assert torch.equal(ids, b_ids), f"{int((ids != b_ids).sum())} ids differ from the built-in"
    assert torch.equal(weights.view(torch.int16), b_weights.view(torch.int16))
    r_ids, r_weights = op.reference(logits, bias, EPS, pdl)
    ranked = torch.sort(torch.sigmoid(logits) + bias, dim=1, descending=True).values
    clear = (ranked[:, 7] - ranked[:, 8]).abs() > 1e-6
    assert torch.equal(ids[clear], r_ids[clear])
    rel = ((weights.float() - r_weights.float()).abs() / r_weights.float().abs().clamp_min(1e-30))
    assert rel[clear].max().item() <= 2.0**-8


def test_the_guard_refuses_the_band_above_and_other_layouts():
    logits, bias = make_inputs(dict(rows=129), 1)
    with pytest.raises(ValueError, match="band of 1..128"):
        op.is_valid(logits, bias, EPS, True)
    with pytest.raises(ValueError, match="FP32"):
        op.is_valid(logits[:8].double(), bias, EPS, True)
    with pytest.raises(ValueError, match="dense"):
        op.is_valid(logits[:8].t().contiguous().t(), bias, EPS, True)
