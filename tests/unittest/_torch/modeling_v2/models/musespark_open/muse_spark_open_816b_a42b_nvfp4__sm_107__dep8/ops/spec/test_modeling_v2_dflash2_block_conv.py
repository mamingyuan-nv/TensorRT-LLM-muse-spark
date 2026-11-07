# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry dflash2_block_conv (gen lever ``drafter_conv_fused``).

Every cell of ``Dflash2BlockConv.CELLS`` is driven through the op and compared bit for bit with the image
drafter's ``modeling_dflash.dflash2_grouped_conv`` (the torch chain the op replaces), with ``delta`` the
strided view of a ``[T, 2, taps, groups]`` projection the drafter passes, eagerly and as a CUDA-graph
replay; and within the stated band of the single-rounding ``reference``.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.dflash2_block_conv import (  # noqa: E501
    dflash2_block_conv as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "dflash2_block_conv requires a CUDA device"

HIDDEN, TAPS, GROUP, BLOCK = 8192, 2, 16, 8


def make_inputs(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    x = torch.randn(rows, HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    if spec.get("special"):
        x[3, 5] = float("nan")
        x[7, 9] = float("inf")
        x[11, 13] = float("-inf")
        x[17, :64] = -0.0
    projection = (torch.randn(rows, 2, TAPS, HIDDEN // GROUP, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    base = (torch.randn(2, TAPS, HIDDEN, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    return x, projection, base


def bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
@pytest.mark.parametrize("side", (0, 1))
def test_cell(cell, side, certifying):
    from tensorrt_llm._torch.models.modeling_dflash import dflash2_grouped_conv

    certifying(op)
    x, projection, base = make_inputs(cell.spec, zlib.crc32(cell.why.encode()) + side)
    delta, base_kernel = projection[:, side], base[side]
    op.is_valid(x, delta, base_kernel, BLOCK, GROUP)
    builtin = getattr(dflash2_grouped_conv, "_d8_original", dflash2_grouped_conv)(x, delta, base_kernel, BLOCK, GROUP)
    out = op(x, delta, base_kernel, BLOCK, GROUP)
    assert torch.equal(bits(out), bits(builtin)), f"{int((bits(out) != bits(builtin)).sum())} elements differ"
    ref = op.reference(x, delta, base_kernel, BLOCK, GROUP).float()
    if not cell.spec.get("special"):
        # The op rounds to BF16 after each of its ~5 steps (where the torch chain does); the single-rounding
        # reference differs by at most a few unit roundoffs (2^-8) of the summed term magnitudes.
        magnitude = op.reference(x.abs(), delta.abs(), base_kernel.abs(), BLOCK, GROUP).float()
        err = (out.float() - ref).abs()
        assert bool((err <= 2.0**-5 * magnitude + 2.0**-60).all()), float((err - 2.0**-5 * magnitude).max())
    # CUDA graph replay of the same call
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(x, delta, base_kernel, BLOCK, GROUP)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op(x, delta, base_kernel, BLOCK, GROUP)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(replay), bits(builtin))
