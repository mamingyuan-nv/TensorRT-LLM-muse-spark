# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 ctx lever router_tiles (``ops/moe/router_bf16x3_tiles``): bit for bit router_bf16x3_large.

Every cell of ``RouterBf16x3Tiles.CELLS`` (2,047 .. 8,192 context rows; the served large op below ``MIN_ROWS``): the op's
logits equal router_bf16x3_large's (the image CuTe BF16x3 GEMM at its 128-token tile, min_split_k 4, times the scale) bit
for bit, on random rows and on rows with special values (zero / huge / tiny rows, a -0 weight column, a denormal expert),
and repeated calls are equal. Every arm is also run at rows where the cost model does not pick it, against the served
build on the same operands. Below ``MIN_ROWS`` no tiled build runs. The FP64 bound is the large op's.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    router_bf16x3_tiles as mod,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
    router_bf16x3_large as large,
)

__extra_import_path__ = ["../../../../..", "."]
from _router_cases import SCALE, assert_within_bound, make_inputs  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "router_bf16x3_tiles requires a CUDA device"

op = mod.router_bf16x3_tiles


def special(x, w):
    x = x.clone()
    w = w.clone()
    x[0].zero_()
    x[1] = 3.0e4
    x[2] = 1.0e-30
    w[:, 0] = -0.0
    w[5] = 1.0e-38
    return x, w


def bits(t):
    return t.contiguous().view(torch.int32)


@pytest.mark.parametrize("variant", ["random", "special"])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell_is_router_bf16x3_large_bit_for_bit(cell, variant, certifying):
    certifying(op)
    x, w = make_inputs(cell.spec["rows"], zlib.crc32(f"{cell.why}{variant}".encode()))
    if variant == "special":
        x, w = special(x, w)
    op.is_valid(x, w, SCALE)
    out = op(x, w, SCALE)
    ref = large(x, w, SCALE)
    assert torch.equal(bits(out), bits(ref)), f"{int((bits(out) != bits(ref)).sum())} of {out.numel()} logits differ"
    assert torch.equal(bits(op(x, w, SCALE)), bits(out))
    fp64 = op.reference(x, w, SCALE)  # the entry's own reference (the claims framework requires the cell to drive it)
    assert fp64.shape == out.shape and fp64.dtype == out.dtype
    if variant == "random":
        assert_within_bound(out, x, w)


@pytest.mark.parametrize("rows", [2048, 3072, 4096, 6000, 8192])
@pytest.mark.parametrize("arm", mod.ARMS, ids=[f"bn{a[0]}_s{a[1]}" for a in mod.ARMS])
def test_every_arm_is_the_served_build_bit_for_bit(arm, rows):
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import splitk_reduce_triton

    x, w = special(*make_inputs(rows, rows + arm[0]))
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    split = mod.served_split(rows, sms)
    outs = []
    for build in (mod.compiled(*arm), mod.compiled(mod.SERVED_BN, 2)):
        partials = torch.full((split, rows, 256), float("nan"), device=x.device)
        build(x, w, partials, split)
        red = torch.empty(rows, 256, device=x.device)
        splitk_reduce_triton(partials, red)
        outs.append((partials, red))
    assert torch.equal(bits(outs[0][0]), bits(outs[1][0])) and torch.equal(bits(outs[0][1]), bits(outs[1][1]))


def test_the_served_split_is_bf16x3_router_gemms():
    """The image wrapper's split at its 128-row tile: min(K tiles, max(min_split_k, SMs // (2 x ceil(rows / 128))))."""
    for rows, sms, want in ((1024, 152, 9), (2048, 152, 4), (8192, 152, 4), (640, 152, 15), (129, 152, 38)):
        assert mod.served_split(rows, sms) == want


def test_the_cost_model_picks_the_lab_fastest_arm():
    measured_fastest = {1024: (128, 2), 2048: (112, 3), 3072: (96, 3), 4096: (112, 3), 5120: (96, 3), 6144: (112, 3),
                        7168: (96, 3), 8192: (112, 3)}  # labs OCI 1839895 / 1840235
    for rows, arm in measured_fastest.items():
        assert mod.pick(rows, 152) == arm


class _Forbidden:
    def __call__(self, *a, **k):
        raise AssertionError("a tiled build ran below MIN_ROWS")


def test_below_the_band_the_call_is_router_bf16x3_large(monkeypatch):
    x, w = make_inputs(mod.MIN_ROWS - 1, 7)
    monkeypatch.setattr(mod, "compiled", _Forbidden())
    assert torch.equal(bits(op(x, w, SCALE)), bits(large(x, w, SCALE)))
