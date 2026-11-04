# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry preexpert_quant (fused pre-expert RMSNorm + NVFP4 quant).

Every cell of ``PreexpertQuant.CELLS``:

* bit for bit flashinfer's ``rmsnorm_fp4quant`` with the same arguments (block 16, E4M3, linear
  scale factors) -- the kernel the built-in runs for a layer without MoE communication, and the
  one this kernel's loads were hoisted from: codes and scales, every byte;
* against the entry's ``reference`` (IEEE where the kernel uses approximate reciprocals): every
  scale within one E4M3 step, and at most 1 % of the codes on another grid point;
* rows independent of the step: a row's bytes at ``M`` rows equal the same row quantized alone.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.preexpert_quant import (  # noqa: E501
    preexpert_quant as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "preexpert_quant requires a CUDA device"

EPS = 1e-6
H = 4096


def make_inputs(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, H, generator=gen, device="cuda") * 3.0).to(torch.bfloat16)
    gain = (1.0 + 0.2 * torch.randn(H, generator=gen, device="cuda")).to(torch.bfloat16)
    # The checkpoint's FC1 input scale: the global scale is 448 * 6 / amax of the normed rows.
    scale = torch.tensor([448.0 * 6.0 / 12.0], device="cuda", dtype=torch.float32)
    return x, gain, scale


def flashinfer_fused(x, gain, scale):
    from flashinfer.norm import rmsnorm_fp4quant

    return rmsnorm_fp4quant(
        x, gain, eps=EPS, global_scale=scale, block_size=16, scale_format="e4m3",
        is_sf_swizzled_layout=False,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    x, gain, scale = make_inputs(cell.spec["rows"], zlib.crc32(cell.why.encode()))
    codes, scales = op(x, gain, EPS, scale, True)
    f_codes, f_scales = flashinfer_fused(x, gain, scale)
    assert torch.equal(codes.view(torch.uint8), f_codes.view(torch.uint8)), "codes differ from flashinfer"
    assert torch.equal(scales.view(torch.uint8), f_scales.view(torch.uint8)), "scales differ from flashinfer"
    ref_values, ref_scales = op.reference(x, gain, EPS, scale, True)
    got_scales = scales.float()
    step = ref_scales.abs() * 2.0**-3
    assert ((got_scales - ref_scales).abs() <= step + 2.0**-9).all(), "a block scale is off by more than one E4M3 step"
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    packed = codes.view(torch.uint8)
    lo, hi = (packed & 0xF).long(), (packed >> 4).long()
    values = torch.stack([table[lo], table[hi]], dim=-1).reshape(x.shape[0], H)
    values = values * got_scales.repeat_interleave(16, dim=1) / scale
    differ = (values != ref_values).float().mean().item()
    assert differ <= 0.01, f"{differ:.4f} of the codes are on another grid point than the reference"


def test_rows_do_not_depend_on_the_other_rows():
    x, gain, scale = make_inputs(256, 3)
    codes, scales = op(x, gain, EPS, scale, True)
    for row in (0, 1, 127, 255):
        c1, s1 = op(x[row : row + 1].contiguous(), gain, EPS, scale, True)
        assert torch.equal(c1.view(torch.uint8), codes[row : row + 1].view(torch.uint8))
        assert torch.equal(s1.view(torch.uint8), scales[row : row + 1].view(torch.uint8))


def test_the_guard_refuses_other_widths_and_layouts():
    x, gain, scale = make_inputs(4, 1)
    with pytest.raises(ValueError, match="BF16"):
        op.is_valid(x[:, :2048], gain, EPS, scale, True)
    with pytest.raises(ValueError, match="one FP32 global scale"):
        op.is_valid(x, gain, EPS, scale.repeat(2), True)
