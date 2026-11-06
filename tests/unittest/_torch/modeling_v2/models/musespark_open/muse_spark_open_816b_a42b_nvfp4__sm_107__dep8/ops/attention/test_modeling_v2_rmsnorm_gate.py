# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry rmsnorm_gate.

Every cell of ``RmsnormGate.CELLS`` is driven through the op and compared:

* bit for bit (band 0) with the built-in model's composition above 128 rows -- the
  weightless ``RMSNorm`` module over 64-wide heads, then ``Attention.apply_output_gate``'s
  ``x * sigmoid(gate)`` -- on every finite element, and NaN where it is NaN;
* with the entry's ``reference`` within 2 ulp of the row scale and 1 ulp RMS.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.rmsnorm_gate import (  # noqa: E501
    rmsnorm_gate as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _norm_gate_cases import EPS, HEAD_DIM, HEADS, make_inputs  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "rmsnorm_gate requires a CUDA device"


def builtin_composition(x, gate):
    """The built-in ``apply_output_gate`` above 128 rows without the CuTe switch."""
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    norm = RMSNorm(
        hidden_size=HEAD_DIM, eps=EPS, dtype=torch.bfloat16, has_weights=False, device="cuda"
    )
    normed = norm(x.reshape(-1, HEAD_DIM)).reshape(x.shape)
    if gate.shape != normed.shape:
        gate = gate.reshape(normed.shape)
    return normed * torch.sigmoid(gate)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    x, gate = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    out = op(x, gate, EPS)
    builtin = builtin_composition(x, gate)
    nan = torch.isnan(builtin)
    assert torch.equal(torch.isnan(out), nan)
    same = torch.where(nan, torch.zeros_like(out), out).view(torch.int16) == torch.where(
        nan, torch.zeros_like(builtin), builtin
    ).view(torch.int16)
    assert bool(same.all()), f"{int((~same).sum())} of {out.numel()} differ from the built-in"
    ref = op.reference(x, gate, EPS)
    finite_rows = ~(torch.isnan(ref) | torch.isinf(ref) | torch.isinf(out)).any(dim=1)
    if finite_rows.any():
        assert_within_ulp(out[finite_rows], ref[finite_rows], element_ulp=2.0, rms_ulp=1.0)


def test_guard_refuses_the_small_band():
    x, gate = make_inputs(dict(rows=128), 2)
    with pytest.raises(ValueError, match="band above 128"):
        op.is_valid(x, gate, EPS)
    assert HEADS == 128
