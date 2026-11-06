# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry norm_gate_retiled.

Every cell of ``NormGateRetiled.CELLS`` is driven through the op and compared:

* bit for bit (band 0, NaN payloads included) with the built-in model's one-row kernel
  ``_attention_norm_gate_kernel``, launched exactly as the built-in ``apply_output_gate``
  launches it -- the kernel this op replaces at 1..128 rows;
* with the entry's ``reference`` (fp32 between the op's three BF16 roundings) within 2 ulp
  of the row scale and 1 ulp RMS, on the finite elements; NaN where the reference is NaN.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.norm_gate_retiled import (  # noqa: E501
    norm_gate_retiled as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _norm_gate_cases import EPS, HEAD_DIM, HEADS, make_inputs  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "norm_gate_retiled requires a CUDA device"

def builtin_one_row_kernel(x, gate):
    """The built-in ``apply_output_gate`` at 1..128 rows: its Triton kernel, its launch."""
    from tensorrt_llm._torch.models.modeling_musespark_open import _attention_norm_gate_kernel

    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _attention_norm_gate_kernel[(x.shape[0] * HEADS,)](
        out,
        x,
        gate,
        x.stride(0),
        gate.stride(0),
        gate.stride(1) if gate.ndim == 3 else HEAD_DIM,
        EPS,
        HEADS=HEADS,
        HEAD_DIM=HEAD_DIM,
        num_warps=4,
    )
    return out


def bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    x, gate = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    out = op(x, gate, EPS, HEADS)
    builtin = builtin_one_row_kernel(x, gate)
    assert torch.equal(bits(out), bits(builtin)), (
        f"{int((bits(out) != bits(builtin)).sum())} of {out.numel()} elements differ "
        "from the built-in one-row kernel"
    )
    ref = op.reference(x, gate, EPS, HEADS)
    nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(out), nan)
    finite_rows = ~(nan | torch.isinf(ref) | torch.isinf(out)).any(dim=1)
    if finite_rows.any():
        assert_within_ulp(out[finite_rows], ref[finite_rows], element_ulp=2.0, rms_ulp=1.0)


def test_guard_refuses_partial_programs_and_the_large_band():
    x, gate = make_inputs(dict(rows=129), 1)
    with pytest.raises(ValueError, match="band of 1..128"):
        op.is_valid(x, gate, EPS, HEADS)
    x, gate = make_inputs(dict(rows=3), 1)
    with pytest.raises(ValueError, match="partial program"):
        op.is_valid(x[:, : 3 * HEAD_DIM], gate[:, : 3 * HEAD_DIM], EPS, 3)
