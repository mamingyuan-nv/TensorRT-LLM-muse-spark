# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 ctx lever router_tail_ctx (``ops/moe/router_tail_ctx``): bit for bit the served ctx chain.

Every cell of ``RouterTailCtx.CELLS`` (1,921 .. 8,192 rows, with and without exact top-8 ties and signed zeros): from the
served router GEMM's split-K partials, the op's ids, BF16 weights and FP32 logits equal the served chain's
(``splitk_reduce_triton``, ``* scale``, the image ``_full_routing_kernel`` in Torch order at its num_warps, the BF16 cast)
bit for bit, and repeated calls are equal. The router_tiles arms give the same partials as the served build. Other
split counts are refused.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    router_bf16x3_tiles as tiles,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_tail_ctx import (  # noqa: E501
    router_tail_ctx as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _router_cases import SCALE, make_inputs  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "router_tail_ctx requires a CUDA device"
EPS = 1e-20


def operands(rows, ties, seed):
    x, w = make_inputs(rows, seed)
    if ties:
        w = w.clone()
        w[17] = w[3]
        w[200] = w[3]  # identical experts: exact score ties at the top-8 boundary
        x = x.clone()
        x[0].zero_()  # an all-zero row: +0 / -0 logits
    bias = torch.randn(256, generator=torch.Generator().manual_seed(seed)).cuda() * 0.05
    if ties:
        bias[200] = bias[17] = bias[3]
    return x, w, bias


def bits(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell_is_the_served_chain_bit_for_bit(cell, certifying):
    certifying(op)
    rows, ties = cell.spec["rows"], cell.spec["ties"]
    x, w, bias = operands(rows, ties, zlib.crc32(cell.why.encode()))
    partials = tiles.router_bf16x3_tiles.partials(x, w, tiled=False)
    assert partials.shape[0] == 4
    op.is_valid(partials, SCALE, bias, EPS)
    got = op(partials, SCALE, bias, EPS)
    ref = op.reference(partials, SCALE, bias, EPS)
    for name, a, b in zip(("ids", "weights", "logits"), got, ref):
        assert a.dtype == b.dtype and torch.equal(bits(a), bits(b)), f"{name} differ"
    again = op(partials, SCALE, bias, EPS)
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(again, got))


@pytest.mark.parametrize("rows", [2048, 5120, 8192])
def test_the_router_tiles_arm_gives_the_served_partials(rows):
    x, w, _ = operands(rows, True, rows)
    a = tiles.router_bf16x3_tiles.partials(x, w, tiled=True)
    b = tiles.router_bf16x3_tiles.partials(x, w, tiled=False)
    assert torch.equal(bits(a), bits(b))


def test_other_split_counts_are_refused():
    with pytest.raises(ValueError, match=r"\[4, T, 256\]"):
        op(torch.zeros(5, 1920, 256, device="cuda"), SCALE, torch.zeros(256, device="cuda"), EPS)
