# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry fold_q8 (the owned context FMHA's query fold).

Every cell of ``FoldQ8.CELLS`` -- 1 to 8,192 rows of a fused BF16 operand, its own width and a
wider row stride, values of RMS 2 and values that leave the e4m3 range after the fold -- is gated
bitwise against the entry's ``reference`` (an f32 product, saturate to +-448, round to nearest
even), with the scale word read from the device ``[2]`` word as the context preprocess writes it,
in both library builds (the fold kernel is the same in both). Also: rows past the call's tokens
are not written, a NaN input stays NaN, the folded words are ``{s / c, 1}``, and the guard refuses
what the kernel would read wrongly.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    fold_q8 as module,
)

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._fuse_fmha import (  # noqa: E501
    library as fuse_library,
)

op = module.fold_q8
#: The largest MMA K this GPU builds (sm_107a 64, sm_103a 32): the build the single-K items run.
TOP_K = fuse_library.mma_ks_here()[-1]

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "fold_q8 requires a CUDA device"

LOG2E = 1.4426950408889634
WORDS = (0.125, 0.125 * LOG2E)
SENTINEL = 0x55


def operand(tokens: int, width: int, scale: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = torch.randn(max(tokens, 1) + 2, width, device="cuda", generator=g) * scale
    return rows.to(torch.bfloat16)


def run(qkv, tokens, mma_k, rows=None):
    q8 = torch.full(((rows or tokens) * 128 * 64,), SENTINEL, dtype=torch.uint8, device="cuda")
    q8 = q8.view(torch.float8_e4m3fn).view(-1, 128, 64)
    words = torch.tensor(WORDS, dtype=torch.float32, device="cuda")
    fold_words = torch.full((2,), float("nan"), dtype=torch.float32, device="cuda")
    op(qkv, tokens, words, q8, fold_words, mma_k)
    return q8, words, fold_words


@pytest.mark.parametrize("mma_k", [64, 32])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, mma_k, certifying):
    if mma_k not in fuse_library.mma_ks_here():
        pytest.skip(f"no MMA K {mma_k} build of the owned context FMHA library on this GPU")
    certifying(op)
    tokens, width, scale = cell.spec["tokens"], cell.spec["width"], cell.spec["scale"]
    qkv = operand(tokens, width, scale, tokens + width)
    q8, words, fold_words = run(qkv, tokens, mma_k)
    ref_q8, ref_words = op.reference(qkv, tokens, words, q8, fold_words, mma_k)
    assert torch.equal(q8[:tokens].view(torch.uint8), ref_q8.view(torch.uint8)), "the fold is not bitwise"
    assert torch.equal(fold_words, ref_words)
    assert float(fold_words[1]) == 1.0
    if scale > 100:
        assert float(q8.float().abs().max()) == 448.0


def test_rows_past_the_call_are_not_written():
    qkv = operand(40, 10240, 2.0, 3)
    q8, _, _ = run(qkv, 33, TOP_K, rows=40)
    assert (q8[33:].view(torch.uint8) == SENTINEL).all()
    assert not (q8[:33].view(torch.uint8) == SENTINEL).all()


def test_a_nan_input_stays_nan():
    qkv = operand(4, 10240, 2.0, 4)
    qkv[2, 777] = float("nan")
    q8, _, _ = run(qkv, 4, TOP_K)
    flat = q8.float().view(4, -1)
    assert torch.isnan(flat[2, 777])
    assert int(torch.isnan(flat).sum()) == 1


def test_guard():
    qkv = operand(16, 10240, 2.0, 5)
    q8 = torch.empty(16, 128, 64, dtype=torch.float8_e4m3fn, device="cuda")
    words = torch.tensor(WORDS, dtype=torch.float32, device="cuda")
    fold_words = torch.empty(2, dtype=torch.float32, device="cuda")
    op.is_valid(qkv, 16, words, q8, fold_words, 64)
    with pytest.raises(ValueError, match="rows"):
        op.is_valid(qkv, 1000, words, q8, fold_words, 64)
    with pytest.raises(ValueError, match="16-byte"):
        op.is_valid(qkv[:, 3:], 16, words, q8, fold_words, 64)
    with pytest.raises(ValueError, match="q8"):
        op.is_valid(qkv, 16, words, q8[:8], fold_words, 64)
    with pytest.raises(ValueError, match="fp32"):
        op.is_valid(qkv, 16, words.double(), q8, fold_words, 64)
    with pytest.raises(ValueError, match="MMA K"):
        op.is_valid(qkv, 16, words, q8, fold_words, 128)
    with pytest.raises(ValueError, match="BF16"):
        op.is_valid(qkv.float(), 16, words, q8, fold_words, 64)
