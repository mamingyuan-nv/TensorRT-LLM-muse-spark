# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter's per-position top-k over the full vocabulary, as two launches.

Under attention DP every rank holds the drafter's full-vocabulary logits (``[8B - B, 202048]`` FP32 per
verify step: B requests x 7 drafted positions), and ``DFlashWorker._dflash2_global_top_k`` takes
``torch.topk(logits, 16, dim=-1)`` (largest, sorted). PyTorch runs that as its multi-block radix select
(four digit passes over every row, then a gather and a sort): ~0.5 ms per 182-row step on VR200 for 16 values
per row. Here a first launch reduces each 8,192-column chunk of a row to its 16 largest keys, a second merges
a row's chunks; both pick by exact max-reductions over unique 64-bit keys.

Bit-for-bit ``torch.topk(x, k, dim=-1, largest=True, sorted=True)``:
* The key of column ``i`` is ``(radix(x_i) << 32) | (2^32 - 1 - i)`` with ``radix`` PyTorch's own top-k
  transform (``TopKTypeConfig<float>``: the sign-flipped bits, so -0.0 sorts below +0.0, every NaN mapped to
  the largest key). The selected set is therefore PyTorch's (its radix select ranks by the same transform and
  fills ties at the k-th key in column order), and the output order -- key descending, column ascending -- is
  PyTorch's: it gathers the selection in column order and sorts it with a stable sort on the values.
* Values are gathered from the input at the selected columns (the original bits, NaN payloads included);
  indices are int64.
The one order that can differ: PyTorch's final sort compares values (``-0.0 == +0.0``) while the keys do not,
so a selection holding both a -0.0 and a +0.0 with the -0.0 at the lower column comes out +0.0 first here.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Columns per first-stage program and its warps.
CHUNK = 8192
CHUNK_WARPS = 8
#: The k the op serves (the DFlash 2 selector's top_k).
TOP_K = 16


@triton.jit
def _radix_keys(v, cols):
    bits = v.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
    ordered = ordered.to(tl.uint32)
    ordered = tl.where(v != v, ~tl.zeros_like(ordered), ordered)
    # Low word: 2^32 - 1 - column (the bitwise complement of the column as uint32).
    return (ordered.to(tl.uint64) << 32) | (~cols.to(tl.uint32)).to(tl.uint64)


@triton.jit
def _vocab_topk_chunk_kernel(x_ptr, scratch_ptr, vocab, row_stride, chunks, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    valid = cols < vocab
    v = tl.load(x_ptr + row.to(tl.int64) * row_stride + cols, mask=valid, other=0.0)
    keys = _radix_keys(v, cols)
    keys = tl.where(valid, keys, tl.zeros_like(keys))
    out = scratch_ptr + (row.to(tl.int64) * chunks + c) * K
    for j in tl.static_range(K):
        top = tl.max(keys, axis=0)
        tl.store(out + j, top)
        keys = tl.where(keys == top, tl.zeros_like(keys), keys)


@triton.jit
def _vocab_topk_merge_kernel(x_ptr, scratch_ptr, values_ptr, indices_ptr, row_stride, chunks,
                             K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    keys = tl.load(scratch_ptr + row.to(tl.int64) * chunks * K + j, mask=j < chunks * K, other=0)
    for t in tl.static_range(K):
        top = tl.max(keys, axis=0)
        col = (~top.to(tl.uint32)).to(tl.int64)
        tl.store(indices_ptr + row * K + t, col)
        tl.store(values_ptr + row * K + t, tl.load(x_ptr + row.to(tl.int64) * row_stride + col))
        keys = tl.where(keys == top, tl.zeros_like(keys), keys)


class VocabTopK(OpWrapper):
    """``torch.topk(logits, k, dim=-1)`` (largest, sorted) for FP32 ``logits [..., V]`` with unit last stride,
    ``k == TOP_K``: ``(values [..., k] FP32, indices [..., k] int64)``, fresh tensors.

    Fusion boundary: the drafter's LM head and logit transform produce ``logits``; the candidate selector
    consumes the result.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one request's 7 drafted positions", spec=dict(rows=7)),
        Cell(why="a verify step of 6 requests", spec=dict(rows=42)),
        Cell(why="a verify step of 26 requests", spec=dict(rows=182)),
        Cell(why="a CUDA-graph batch of 32 requests", spec=dict(rows=224)),
        Cell(why="ties at and above the k-th value (few distinct values)", spec=dict(rows=42, ties=True)),
        Cell(why="NaN, infinities and signed zeros in the rows", spec=dict(rows=42, special=True)),
        Cell(why="the softcapped range: many values saturated at +/-20", spec=dict(rows=42, saturated=True)),
    )

    note = """
    Bitwise ``torch.topk(x, 16, dim=-1)`` (its test: every cell, values and indices, eager and CUDA graph), but
    for the documented signed-zero order. Called by the dep8 gen lever ``drafter_topk_fused`` through the hook
    ``speculative/dflash.py`` ``set_draft_topk``: ``DFlashWorker._dflash2_global_top_k`` on full-vocabulary
    drafter logits (attention DP: every rank), once per verify step with ``7 x B`` rows. Scratch: rows x chunks x
    16 uint64 (182 rows: 0.6 MB). No PDL.
    """

    def __call__(self, logits: torch.Tensor, k: int):
        vocab = logits.shape[-1]
        x = logits.reshape(-1, vocab)
        rows = x.shape[0]
        values = torch.empty((rows, k), dtype=logits.dtype, device=logits.device)
        indices = torch.empty((rows, k), dtype=torch.int64, device=logits.device)
        if rows:
            chunks = triton.cdiv(vocab, CHUNK)
            scratch = torch.empty((rows, chunks, k), dtype=torch.uint64, device=logits.device)
            _vocab_topk_chunk_kernel[(rows, chunks)](
                x, scratch, vocab, x.stride(0), chunks, K=k, BLOCK=CHUNK, num_warps=CHUNK_WARPS
            )
            _vocab_topk_merge_kernel[(rows,)](
                x, scratch, values, indices, x.stride(0), chunks, K=k,
                BLOCK=triton.next_power_of_2(chunks * k), num_warps=4,
            )
        shape = (*logits.shape[:-1], k)
        return values.view(shape), indices.view(shape)

    def reference(self, logits: torch.Tensor, k: int):
        return torch.topk(logits, k, dim=-1)

    def is_valid(self, logits: torch.Tensor, k: int) -> None:
        if logits.dtype != torch.float32 or not logits.is_cuda or not logits.is_contiguous():
            raise ValueError("vocab_topk takes contiguous CUDA FP32 logits")
        if k != TOP_K:
            raise ValueError(f"vocab_topk serves k = {TOP_K}, got {k}")
        if not (k <= logits.shape[-1] < 2**31 - 1):
            raise ValueError(f"vocab_topk: vocab {logits.shape[-1]} out of range")


vocab_topk = VocabTopK()
