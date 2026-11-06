# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry router_bf16x3 (3..32 rows).

Every cell of ``RouterBf16x3.CELLS``: the op against its FP64 ``reference`` within the bound of
``_router_cases`` (only FP32 sums round); the row results are invariant across the band (a row
is bitwise the same at every row count 3..32) and repeat calls are bitwise equal. The guard
refuses the other bands and other layouts.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3 import (  # noqa: E501
    router_bf16x3 as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _router_cases import SCALE, assert_within_bound, make_inputs  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "router_bf16x3 requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
@pytest.mark.parametrize("pdl", [True, False])
def test_cell(cell, pdl, certifying):
    certifying(op)
    x, w = make_inputs(cell.spec["rows"], zlib.crc32(cell.why.encode()))
    out = op(x, w, SCALE, pdl)
    ref = op.reference(x, w, SCALE, pdl)
    assert out.shape == ref.shape and out.dtype == torch.float32
    assert_within_bound(out, x, w)
    assert torch.equal(out.view(torch.int32), op(x, w, SCALE, pdl).view(torch.int32))


def test_a_rows_logits_do_not_depend_on_the_other_rows_of_the_band():
    x, w = make_inputs(32, 7)
    full = op(x, w, SCALE, True).view(torch.int32)
    for rows in range(3, 33):
        part = op(x[:rows].contiguous(), w, SCALE, True).view(torch.int32)
        assert torch.equal(part, full[:rows]), f"rows {rows}"


def test_the_guard_refuses_other_bands_and_layouts():
    x, w = make_inputs(33, 1)
    for rows in (1, 2, 33):
        with pytest.raises(ValueError, match="band of 3..32"):
            op.is_valid(x[:rows], w, SCALE, True)
    with pytest.raises(ValueError, match="FP32"):
        op.is_valid(x[:8], w.half(), SCALE, True)
    with pytest.raises(ValueError, match="dense"):
        op.is_valid(x[:8, ::1].t().contiguous().t(), w, SCALE, True)
