# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry decode_append_q8.

Every cell of ``DecodeAppendQ8.CELLS`` runs the op and its ``reference`` (the same writes in
torch) on copies of one pool and compares everything either wrote, bit for bit (band 0):
the whole cache, the e4m3 queries, and the zeroed output rows. With a synthetic FP8 KV
scale of 0.5 too (the checkpoint's is 1.0). The guard refuses a block-offset layout that is
not the shared page index and lengths past the request's pages.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.decode_append_q8 import (  # noqa: E501
    decode_append_q8 as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _decode_cases import FP8, HEAD_DIM, HEADS, KV_HEADS, PAGE, pool, qkv_rows  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "decode_append_q8 requires a CUDA device"


def _run(fn, halves, block_offsets, kv_lens, qkv, kv_scale, zero_out):
    batch = qkv.shape[0]
    cache = halves.clone()
    q_out = torch.empty(batch, HEADS, HEAD_DIM, dtype=FP8, device="cuda")
    out = torch.full((batch, HEADS * HEAD_DIM), 7.0, dtype=torch.bfloat16, device="cuda")
    fn(
        qkv,
        cache,
        block_offsets,
        kv_lens,
        q_out,
        out,
        kv_scale,
        HEADS,
        KV_HEADS,
        HEAD_DIM,
        PAGE,
        kv_scale is not None,
        zero_out,
    )
    return cache, q_out, out


@pytest.mark.parametrize("scale", (None, 0.5), ids=("no-kv-scale", "kv-scale-0.5"))
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, scale, certifying):
    certifying(op)
    batch, kv = cell.spec["batch"], cell.spec["kv"]
    seed = zlib.crc32(cell.why.encode())
    # The cell's length on every request but a shorter last one when there are several.
    lengths = [kv] * batch
    if batch > 1:
        lengths[-1] = max(1, kv - 37)
    halves, block_offsets, kv_lens = pool(batch, lengths, seed)
    qkv = qkv_rows(batch, 2.5, seed + 1)
    kv_scale = None if scale is None else torch.tensor([scale], dtype=torch.float32, device="cuda")
    for zero_out in (True, False):
        got = _run(op, halves, block_offsets, kv_lens, qkv, kv_scale, zero_out)
        want = _run(op.reference, halves, block_offsets, kv_lens, qkv, kv_scale, zero_out)
        for name, a, b in zip(("cache", "q", "out"), got, want):
            assert torch.equal(a.view(torch.uint8) if a.dtype == FP8 else a, b.view(torch.uint8) if b.dtype == FP8 else b), (
                f"{name} differs (zero_out {zero_out})"
            )
        changed = (got[0].view(torch.uint8) != halves.view(torch.uint8)).any(dim=(1, 2, 3))
        assert int(changed.sum()) <= 2 * batch  # only the K and V half page of each request


def test_guard_refuses_other_layouts_and_lengths():
    halves, block_offsets, kv_lens = pool(2, [100, 64], 3)
    qkv = qkv_rows(2, 1.0, 4)
    q_out = torch.empty(2, HEADS, HEAD_DIM, dtype=FP8, device="cuda")
    args = (None, None, HEADS, KV_HEADS, HEAD_DIM, PAGE, False, False)
    with pytest.raises(ValueError, match="shared page"):
        op.is_valid(qkv, halves, block_offsets[:, 0], kv_lens, q_out, *args)
    with pytest.raises(ValueError, match="outside the request"):
        op.is_valid(qkv, halves, block_offsets, kv_lens + 4096, q_out, *args)
    op.is_valid(qkv, halves, block_offsets, kv_lens, q_out, *args)
