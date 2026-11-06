# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry router_bf16x3_large (above 128 rows).

Every cell of ``RouterBf16x3Large.CELLS``: bit for bit the built-in ``router_logits`` above 128
rows with ``MUSESPARK_OPEN_BF16X3_ROUTER`` (its expression, the CuTe kernel with
``min_split_k=4`` times the metap multiplier), and against the FP64 ``reference`` within the
bound of ``_router_cases``. The guard refuses the bands below.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
    router_bf16x3_large as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _router_cases import SCALE, assert_within_bound, make_inputs  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "router_bf16x3_large requires a CUDA device"


def builtin_large_router(x, w):
    """``MuseSparkOpenMoE.router_logits`` above 128 rows with the built-in BF16x3 switch on."""
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import bf16x3_router_gemm

    return bf16x3_router_gemm(x, w, min_split_k=4) * SCALE


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    x, w = make_inputs(cell.spec["rows"], zlib.crc32(cell.why.encode()))
    out = op(x, w, SCALE)
    assert torch.equal(out.view(torch.int32), builtin_large_router(x, w).view(torch.int32))
    assert out.shape == op.reference(x, w, SCALE).shape
    assert_within_bound(out, x, w)


def test_the_guard_refuses_the_bands_below():
    x, w = make_inputs(128, 1)
    with pytest.raises(ValueError, match="above 128"):
        op.is_valid(x, w, SCALE)
