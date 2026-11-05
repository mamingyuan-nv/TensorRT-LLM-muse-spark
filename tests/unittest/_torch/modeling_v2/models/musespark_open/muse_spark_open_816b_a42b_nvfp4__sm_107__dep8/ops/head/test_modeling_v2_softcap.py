# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry softcap (the logits epilogue in one kernel).

Every cell of ``Softcap.CELLS`` is compared bit for bit (int32 views of the FP32 outputs; NaN
where the reference is NaN, payloads not compared) with ``reference`` -- the built-in ``MuseSparkOpenLogitsProcessor`` chain
statement for statement -- at the checkpoint's constants (metap multiplier 32^-0.5, soft cap
20) and at a second pair: every BF16 value; FP32 specials, subnormals around the flush
threshold and 2^22 random bit patterns; a decode step's [32, 202048] logits; no rows.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.softcap import (  # noqa: E501
    softcap as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "softcap requires a CUDA device"

CONSTANTS = [(32**-0.5, 20.0), (0.75, 30.0)]


def _inputs(spec):
    dev = torch.device("cuda")
    kind = spec["kind"]
    if kind == "all_bf16":
        return torch.arange(-(2**15), 2**15, dtype=torch.int32, device=dev).to(torch.int16).view(torch.bfloat16)
    if kind == "fp32_sample":
        g = torch.Generator(device=dev).manual_seed(5)
        rand = torch.randint(-(2**31), 2**31 - 1, (2**22,), generator=g, device=dev, dtype=torch.int64)
        special = torch.tensor(
            [0, 1, 2, 0x007FFFFF, 0x00800000, 0x00800001, 0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x3F800000, 0x41A00000],
            dtype=torch.int64, device=dev)
        ints = torch.cat([rand, special, special | (1 << 31)])
        ints = torch.where(ints >= 2**31, ints - 2**32, ints)
        return ints.to(torch.int32).view(torch.float32)
    g = torch.Generator(device=dev).manual_seed(6)
    return (torch.randn(spec["rows"], 202048, generator=g, device=dev) * 8).to(torch.bfloat16)


def bits(t):
    return t.contiguous().view(torch.int32)


@pytest.mark.parametrize("multiplier, soft_cap", CONSTANTS)
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:40] for c in op.CELLS])
def test_cell(cell, multiplier, soft_cap, certifying):
    certifying(op)
    x = _inputs(cell.spec)
    out = op(x, multiplier, soft_cap)
    ref = op.reference(x, multiplier, soft_cap)
    assert out.dtype == torch.float32 and out.shape == x.shape
    nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(out), nan)
    differ = (bits(out) != bits(ref)) & ~nan
    assert not differ.any(), f"{int(differ.sum())} of {out.numel()} elements differ from the built-in chain"


def test_non_contiguous_input():
    x = _inputs(dict(kind="logits", rows=4))[:, ::2]
    assert torch.equal(bits(op(x, 32**-0.5, 20.0)), bits(op.reference(x, 32**-0.5, 20.0)))


def test_guard_refuses():
    with pytest.raises(ValueError, match="floating"):
        op.is_valid(torch.zeros(4, dtype=torch.int32, device="cuda"), 1.0, 20.0)
    with pytest.raises(ValueError, match="divides by zero"):
        op.is_valid(torch.zeros(4, device="cuda"), 1.0, 0.0)
