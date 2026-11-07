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
* Selection: the key of column ``i`` is ``(radix(x_i) << 32) | (2^32 - 1 - i)`` with ``radix`` PyTorch's own
  top-k transform (``TopKTypeConfig<float>``: the sign-flipped bits, so -0.0 ranks below +0.0, every NaN mapped
  to the largest key), so the selected set is PyTorch's (its radix select ranks by the same transform and fills
  ties at the k-th key in column order).
* Order: PyTorch gathers the selection in column order (radix key above the k-th first, then the k-th's ties)
  and sorts it with its small, NOT stable, 32-slot bitonic sort (``sortKeyValueInplace`` for k <= 32,
  ``GTOp<float, true>``); the merge kernel lays the selection out in that gather order and runs the same
  network, phase for phase, so ties come out in PyTorch's order.
* Values are gathered from the input at the selected columns (the original bits, NaN payloads included);
  indices are int64.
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
def _gt_nan(a, b):
    """PyTorch's ``GTOp<float, true>``: NaN is the largest value, else ``a > b``."""
    return ((a != a) & (b == b)) | (a > b)


@triton.jit
def _bitonic_phase(k, c, ok, N: tl.constexpr, S: tl.constexpr, SIZE: tl.constexpr):
    """One compare-swap phase of PyTorch's ``bitonicSort`` on N slots: thread ``t`` owns the pair
    ``(pos, pos + S)``, ``pos = 2t - (t & (S - 1))``, direction ``(t & SIZE / 2) != 0`` (``SIZE == 0``: the
    final merge, direction false); ``bitonicSwap`` swaps when ``((a > b and valid a) or not valid b) ==
    direction`` -- invalid slots sink to the end."""
    G: tl.constexpr = N // (2 * S)
    ka, kb = tl.split(tl.permute(tl.reshape(k, (G, 2, S)), (0, 2, 1)))
    ca, cb = tl.split(tl.permute(tl.reshape(c, (G, 2, S)), (0, 2, 1)))
    va, vb = tl.split(tl.permute(tl.reshape(ok, (G, 2, S)), (0, 2, 1)))
    t = tl.arange(0, G)[:, None] * S + tl.arange(0, S)[None, :]
    if SIZE == 0:
        direction = t < 0
    else:
        direction = (t & (SIZE // 2)) != 0
    swap = (_gt_nan(ka, kb) & (va != 0)) | (vb == 0)
    do = swap == direction
    k = tl.reshape(tl.permute(tl.join(tl.where(do, kb, ka), tl.where(do, ka, kb)), (0, 2, 1)), (N,))
    c = tl.reshape(tl.permute(tl.join(tl.where(do, cb, ca), tl.where(do, ca, cb)), (0, 2, 1)), (N,))
    ok = tl.reshape(tl.permute(tl.join(tl.where(do, vb, va), tl.where(do, va, vb)), (0, 2, 1)), (N,))
    return k, c, ok


@triton.jit
def _vocab_topk_merge_kernel(x_ptr, scratch_ptr, values_ptr, indices_ptr, row_stride, chunks,
                             K: tl.constexpr, BLOCK: tl.constexpr):
    """Merge a row's chunk candidates into its top K keys (selection = PyTorch's radix select), lay them out
    in PyTorch's gather order (radix key above the K-th: column order; equal to it: column order), then run
    PyTorch's 32-slot small bitonic sort (``sortKeyValueInplace``, K <= 16 valid slots) on the values."""
    tl.static_assert(K == 16)
    N: tl.constexpr = 32
    row = tl.program_id(0)
    xrow = x_ptr + row.to(tl.int64) * row_stride
    j = tl.arange(0, BLOCK)
    keys = tl.load(scratch_ptr + row.to(tl.int64) * chunks * K + j, mask=j < chunks * K, other=0)
    slot = tl.arange(0, K)
    picked = tl.zeros((K,), dtype=tl.uint64)
    for t in tl.static_range(K):
        top = tl.max(keys, axis=0)
        picked = tl.where(slot == t, top, picked)
        keys = tl.where(keys == top, tl.zeros_like(keys), keys)
    # gather order: (radix word == the K-th's, column)
    radix = (picked >> 32).to(tl.uint32)
    kth = tl.min(radix, axis=0)
    col = (~picked.to(tl.uint32)).to(tl.int64)
    tie = tl.full((K,), 1099511627776, tl.int64)  # 2^40: the k-th's ties after every larger key
    order = tl.where(radix == kth, tie, tl.zeros_like(tie)) + col
    rank = tl.sum((order[None, :] < order[:, None]).to(tl.int32), axis=1)
    onehot = rank[:, None] == slot[None, :]
    col_g = tl.sum(tl.where(onehot, col[:, None], 0), axis=0)
    # the 32 sort slots: K valid (gather order), K invalid
    n = tl.arange(0, N)
    first = n < K
    col32 = tl.sum(tl.where((n[:, None] == slot[None, :]) & first[:, None], col_g[None, :], 0), axis=1)
    k32 = tl.load(xrow + col32, mask=first, other=0.0)
    ok32 = first.to(tl.int32)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 2)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 4)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 4)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 4, 8)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 8)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 8)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 8, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 4, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 16)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 16, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 8, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 4, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 2, 0)
    k32, col32, ok32 = _bitonic_phase(k32, col32, ok32, N, 1, 0)
    out = row.to(tl.int64) * K + n
    tl.store(indices_ptr + out, col32, mask=first)
    tl.store(values_ptr + out, tl.load(xrow + col32, mask=first, other=0.0), mask=first)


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
        Cell(why="-0.0 and +0.0 among the top 16 (every other value negative)", spec=dict(rows=42, zeros_top=True)),
    )

    note = """
    Bitwise ``torch.topk(x, 16, dim=-1)`` (its test: every cell, values and indices, eager and CUDA graph). Called by the dep8 gen lever ``drafter_topk_fused`` through the hook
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
                BLOCK=triton.next_power_of_2(chunks * k), num_warps=1,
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
