# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry finalize_bf16 (post-expert finalize stored once as BF16).

Every cell of ``FinalizeBf16.CELLS``, with the kernel the target picks for its rows
(``kernel_for``, the built-in's band choice with ``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` as the
cell says):

* bit for bit the built-in path: ``post_expert_norm_combine`` (FP32, the built-in's kernel for
  those rows) followed by the scheduler's cast to BF16 -- written into a caller-owned buffer
  as into a fresh one, sanitized pad rows (every slot -1) written as zeros;
* the hoisted kernel bit for bit the sparse one at the same rows;
* against the FP64 ``reference`` within 2 BF16 ulp of the row scale, 1 ulp RMS.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
    finalize_bf16 as op,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
    kernel_for,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "finalize_bf16 requires a CUDA device"

EPS = 1e-6
H = 4096


def make_inputs(spec, seed):
    """Dispatched rows of an EP-8 rank: each slot local with probability 1/8 (index into a
    permuted gemm2 buffer), else -1; optional pad rows with every slot -1."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    local = torch.rand(rows, 8, generator=gen, device="cuda") < 0.125
    permuted = int(local.sum().item()) + 3
    index = torch.full((rows, 8), -1, dtype=torch.int32, device="cuda")
    index[local] = torch.randperm(permuted, generator=gen, device="cuda")[: int(local.sum())].to(torch.int32)
    if spec.get("pad_rows"):
        index[rows // 2 :] = -1
    gemm2 = torch.randn(permuted, H, generator=gen, device="cuda").to(torch.bfloat16)
    weights = torch.rand(rows, 8, generator=gen, device="cuda").to(torch.bfloat16)
    gain = (0.1 * torch.randn(H, generator=gen, device="cuda")).to(torch.bfloat16)
    return gemm2, index, weights, gain


def builtin(gemm2, index, weights, gain, rows, sparse):
    """The built-in finalize under a MoE communication, then the scheduler's cast."""
    from tensorrt_llm._torch.models.modeling_musespark_open import post_expert_norm_combine

    return post_expert_norm_combine(
        gemm2, index, weights, gain, EPS, num_tokens=rows, top_k=8, hidden_size=H,
        num_warps=8, sparse_slots=sparse and rows >= 160,
    ).to(torch.bfloat16)


def bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    rows = cell.spec["rows"]
    sparse = cell.spec.get("sparse", True)
    gemm2, index, weights, gain = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    kernel, warps = kernel_for(rows, sparse, False)
    out = op(gemm2, index, weights, gain, EPS, None, kernel, warps, True)
    ref_builtin = builtin(gemm2, index, weights, gain, rows, sparse)
    assert torch.equal(bits(out), bits(ref_builtin)), (
        f"{int((bits(out) != bits(ref_builtin)).sum())} elements differ from the built-in ({kernel})"
    )
    buffer = torch.full((rows, H), float("nan"), dtype=torch.bfloat16, device="cuda")
    written = op(gemm2, index, weights, gain, EPS, buffer, kernel, warps, True)
    assert written.data_ptr() == buffer.data_ptr() and torch.equal(bits(buffer), bits(out))
    if kernel == "hoisted":
        sparse_out = op(gemm2, index, weights, gain, EPS, None, "sparse", 4, True)
        assert torch.equal(bits(out), bits(sparse_out))
    if cell.spec.get("pad_rows"):
        assert torch.equal(out[rows // 2 :].float(), torch.zeros(rows - rows // 2, H, device="cuda"))
    ref = op.reference(gemm2, index, weights, gain, EPS, None, kernel, warps, True)
    nonzero = ref.float().abs().amax(dim=1) > 0
    assert_within_ulp(out[nonzero], ref[nonzero], element_ulp=2.0, rms_ulp=1.0)


def test_the_band_choice_is_the_builtins():
    assert kernel_for(8, True, False) == ("tile", 8)
    assert kernel_for(159, True, False) == ("tile", 8)
    assert kernel_for(160, True, False) == ("hoisted", 4)
    assert kernel_for(512, True, False) == ("hoisted", 4)
    assert kernel_for(513, True, False) == ("sparse", 4)
    assert kernel_for(65536, False, True) == ("tile", 4)
    assert kernel_for(256, False, False) == ("tile", 8)


def test_the_guard_refuses_a_wide_output_and_an_unknown_kernel():
    gemm2, index, weights, gain = make_inputs(dict(rows=8), 1)
    with pytest.raises(ValueError, match="16-bit"):
        op.is_valid(gemm2, index, weights, gain, EPS, torch.empty(8, H, device="cuda"), "tile", 8, True)
    with pytest.raises(ValueError, match="not one of"):
        op.is_valid(gemm2, index, weights, gain, EPS, None, "dense", 8, True)
