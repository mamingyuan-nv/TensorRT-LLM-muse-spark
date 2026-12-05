# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A context call's pre-attention prep and the trtllm-gen context preprocess's writes, in one launch.

Between the QKV projection and the context FMHA a ctx layer runs ``preattn_prep_vec`` (per-head RMSNorm of Q and K,
the query pre-scale, RoPE on the sliding-window layers; the fused BF16 operand) and then the attention op's context
preprocess ``thop.trtllm_gen_context_preprocess``, whose kernels are the decoder-info kernel
(``computeSeqAndPaddingOffsets``: cumulative query / key lengths, the FMHA scale words) and
``applyBiasRopeUpdateKVCacheV2`` without rotation (every row's K and V into the paged FP8 cache, Q in E4M3 into the
workspace's query buffer). This op computes, per (row, head) item, the prep's values exactly as ``preattn_prep_vec``
does (its helpers, its order of additions and roundings) and stores:

* the fused BF16 operand (optional, ``write_operand``): ``preattn_prep_vec``'s bytes;
* Q in E4M3, ``e4m3_rn_satfinite(bf16(bf16_value * bf16(s)))``, ``[rows, H, 64]`` into ``q8``;
* K and V the same way into the cache: row ``r`` of sequence ``b`` (``q0[b] <= r < q0[b] + ctx_lens[b]``, ``q0`` the
  exclusive prefix sum of ``ctx_lens``, computed in every program from the call's lengths) sits at cache position
  ``p = seq_lens[b] - ctx_lens[b] + r - q0[b]``, block ``table[b][kv][p >> log2 P]``, slot ``p & (P - 1)``
  of the ``[blocks, kv heads, P, 64]`` pool -- the context preprocess's linear position (a sliding-window layer's
  cyclic placement is the context postprocess's, after the FMHA);
* program 0: the scale words ``bmm1 = [(s * s) * bmm1_host, that * log2(e)]``, ``bmm2 = o_scale * s`` (``s`` the
  cache's dequant scale) and the cumulative query / key lengths ``[0, ...]`` over ``ctx_lens`` / ``seq_lens``.

The gate is not written: the norm-gate reads it from the projection (``prep_gate_inplace``).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
    HEAD_DIM,
    _normalize,
    _rotate,
    _rsqrt_approx_ftz,
)

try:
    from triton.language.extra import libdevice
except ImportError:  # the pre-3.2 layout
    from triton.language.extra.cuda import libdevice

#: log2(e) as the built-in decoder-info kernel's float constant.
LOG2E = 1.4426950408889634
#: Sequences one call takes (the step's context requests on a rank).
MAX_SEQS = 64
#: The launch geometry. ``HEADS`` > 0: the head-group kernel, programs of ``ITEMS`` rows x ``HEADS`` heads, ``WARPS``
#: warps (GB300 sweep of 1 .. 16 heads x 16 .. 64 rows x 1 .. 4 warps on 8,192-row calls, device time: 4 x 16 x 2 is
#: 45.8 us NoPE / 57.7 us RoPE against 52.7 / 69.6 us for the item kernel at 32 x 1 and 131.1 / 140.7 us for
#: preattn_prep_vec + the context preprocess; every geometry stores the same bytes). ``HEADS`` 0: the item kernel, a
#: (row block, head) grid when ``GRID2D``.
GRID2D = True
ITEMS = 16
WARPS = 2
HEADS = 4


@triton.jit
def _to_cache_fp8(x, scale_bf16):
    """``store_8bits_vec``: a BF16 multiply by the BF16 scale, then E4M3 RN satfinite."""
    y = (x.to(tl.float32) * scale_bf16.to(tl.float32)).to(tl.bfloat16)
    return y.to(tl.float32).to(tl.float8e4nv)


@triton.jit
def _split8(v):
    v = tl.reshape(v, (v.shape[0], 2, 2, 2, 2, 2, 2))
    c0, c1 = tl.split(v)
    c0b0, c0b1 = tl.split(c0)
    c1b0, c1b1 = tl.split(c1)
    x0, x4 = tl.split(c0b0)
    x2, x6 = tl.split(c0b1)
    x1, x5 = tl.split(c1b0)
    x3, x7 = tl.split(c1b1)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit
def _join8(x0, x1, x2, x3, x4, x5, x6, x7):
    c0 = tl.join(tl.join(x0, x4), tl.join(x2, x6))
    c1 = tl.join(tl.join(x1, x5), tl.join(x3, x7))
    v = tl.join(c0, c1)
    return tl.reshape(v, (v.shape[0], 2, 2, 2, 8))


@triton.jit
def _row_sequence(row, ctx_len_ptr, num_seqs, SEQS_BLOCK: tl.constexpr):
    """Each row's sequence and that sequence's first row, from the call's per-sequence query lengths."""
    s_idx = tl.arange(0, SEQS_BLOCK)
    smask = s_idx < num_seqs
    lens = tl.load(ctx_len_ptr + s_idx, mask=smask, other=0)
    ends = tl.cumsum(lens, axis=0)
    starts = ends - lens
    ends = tl.where(smask, ends, 2147483647)
    seq = tl.sum((row[:, None] >= ends[None, :]).to(tl.int32), axis=1)
    start = tl.sum(tl.where(s_idx[None, :] == seq[:, None], starts[None, :], 0), axis=1)
    return seq, start


@triton.jit
def _inverse_rms_per_item(x0, x1, x2, x3, x4, x5, x6, x7, eps):
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    return _rsqrt_approx_ftz(total / 64.0 + eps)


@triton.jit
def _ctx_prep_fold_kernel(
    qkv_ptr, qkv_out_ptr, cos_sin_ptr, positions_ptr, q8_ptr, pool_ptr, bt_ptr, bt_stride_seq, bt_stride_kv,
    seq_len_ptr, ctx_len_ptr, quant_orig_ptr, orig_quant_ptr, bmm1_ptr, bmm2_ptr, cu_q_out_ptr, cu_kv_out_ptr,
    bmm1_host, o_scale, qkv_stride, qkv_out_stride, eps, q_scale, num_seqs, num_items, num_rows,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, APPLY_ROPE: tl.constexpr, WRITE_OPERAND: tl.constexpr,
    P: tl.constexpr, LOG2_P: tl.constexpr, SEQS_BLOCK: tl.constexpr, ITEMS_: tl.constexpr,
    GRID2D: tl.constexpr = False,
):
    D: tl.constexpr = 64
    HALF: tl.constexpr = 32
    HEADS: tl.constexpr = NUM_Q_HEADS + NUM_KV_HEADS
    PAGE: tl.constexpr = NUM_KV_HEADS * P * D
    if GRID2D:
        # program (row block, head): ITEMS_ consecutive rows of one head
        program = tl.program_id(0) + tl.program_id(1)
        row = tl.program_id(0) * ITEMS_ + tl.arange(0, ITEMS_)
        valid = row < num_rows
        row = tl.where(valid, row, 0)
        head = tl.zeros([ITEMS_], dtype=tl.int32) + tl.program_id(1)
    else:
        program = tl.program_id(0)
        item = program * ITEMS_ + tl.arange(0, ITEMS_)
        valid = item < num_items
        item = tl.where(valid, item, 0)
        row = item // HEADS
        head = item % HEADS
    is_q = head < NUM_Q_HEADS
    is_kv = head >= NUM_Q_HEADS
    kv_head = head - NUM_Q_HEADS
    row64 = row.to(tl.int64)
    scale_bf16 = tl.load(orig_quant_ptr).to(tl.bfloat16)

    # The row's sequence and cache position, addressed as KVBlockArray does.
    s_idx = tl.arange(0, SEQS_BLOCK)
    seq, start = _row_sequence(row, ctx_len_ptr, num_seqs, SEQS_BLOCK)
    past = tl.load(seq_len_ptr + seq) - tl.load(ctx_len_ptr + seq)
    token = (past + row - start).to(tl.int64)
    table = bt_ptr + seq.to(tl.int64) * bt_stride_seq + (token >> LOG2_P)
    slot = (kv_head.to(tl.int64) * P + (token & (P - 1))) * D

    # V: a key item also carries its value head (a pass-through: the operand and the cache's V page).
    d = tl.arange(0, D)[None, :]
    v_in = 2 * NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
    passed = tl.load(qkv_ptr + (row64 * qkv_stride + v_in)[:, None] + d, mask=(valid & is_kv)[:, None], other=0.0)
    kv_store = (valid & is_kv)[:, None]
    if WRITE_OPERAND:
        tl.store(qkv_out_ptr + (row64 * qkv_out_stride + (NUM_Q_HEADS + NUM_KV_HEADS) * D + kv_head * D)[:, None] + d,
                 passed, mask=kv_store)
    page_v = tl.load(table + bt_stride_kv, mask=valid & is_kv, other=0).to(tl.int64)
    tl.store(pool_ptr + (page_v * PAGE + slot)[:, None] + d, _to_cache_fp8(passed, scale_bf16), mask=kv_store)

    in_off = tl.where(is_q, head * 2 * D, 2 * NUM_Q_HEADS * D + kv_head * D)
    out_off = tl.where(is_q, head * D, NUM_Q_HEADS * D + kv_head * D)
    scale = tl.where(is_q, q_scale, 1.0)[:, None, None, None]
    lane8 = 8 * (4 * tl.arange(0, 2)[None, :, None, None] + 2 * tl.arange(0, 2)[None, None, :, None]
                 + tl.arange(0, 2)[None, None, None, :])
    in_lane = qkv_ptr + (row64 * qkv_stride + in_off)[:, None, None, None] + lane8
    x0, x1, x2, x3, x4, x5, x6, x7 = _split8(
        tl.load(in_lane[:, :, :, :, None] + tl.arange(0, 8)[None, None, None, None, :]).to(tl.float32))
    inverse_rms = _inverse_rms_per_item(x0, x1, x2, x3, x4, x5, x6, x7, eps)[:, None, None, None]
    y0 = _normalize(x0, inverse_rms, scale)
    y1 = _normalize(x1, inverse_rms, scale)
    y2 = _normalize(x2, inverse_rms, scale)
    y3 = _normalize(x3, inverse_rms, scale)
    y4 = _normalize(x4, inverse_rms, scale)
    y5 = _normalize(x5, inverse_rms, scale)
    y6 = _normalize(x6, inverse_rms, scale)
    y7 = _normalize(x7, inverse_rms, scale)
    if APPLY_ROPE:
        rope_position = tl.load(positions_ptr + row).to(tl.int64)
        rope = cos_sin_ptr + (rope_position * D)[:, None, None, None] + lane8 // 2
        y0, y1 = _rotate(y0, y1, tl.load(rope + 0), tl.load(rope + HALF + 0))
        y2, y3 = _rotate(y2, y3, tl.load(rope + 1), tl.load(rope + HALF + 1))
        y4, y5 = _rotate(y4, y5, tl.load(rope + 2), tl.load(rope + HALF + 2))
        y6, y7 = _rotate(y6, y7, tl.load(rope + 3), tl.load(rope + HALF + 3))
    b = _join8(y0.to(tl.bfloat16), y1.to(tl.bfloat16), y2.to(tl.bfloat16), y3.to(tl.bfloat16),
               y4.to(tl.bfloat16), y5.to(tl.bfloat16), y6.to(tl.bfloat16), y7.to(tl.bfloat16))
    e = tl.arange(0, 8)[None, None, None, None, :]
    if WRITE_OPERAND:
        out = qkv_out_ptr + (row64 * qkv_out_stride + out_off)[:, None, None, None] + lane8
        tl.store(out[:, :, :, :, None] + e, b, mask=valid[:, None, None, None, None])
    b8 = _to_cache_fp8(b, scale_bf16)
    q8 = q8_ptr + ((row64 * NUM_Q_HEADS + head) * D)[:, None, None, None] + lane8
    tl.store(q8[:, :, :, :, None] + e, b8, mask=(valid & is_q)[:, None, None, None, None])
    page_k = tl.load(table, mask=valid & is_kv, other=0).to(tl.int64)
    k8 = pool_ptr + (page_k * PAGE + slot)[:, None, None, None] + lane8
    tl.store(k8[:, :, :, :, None] + e, b8, mask=(valid & is_kv)[:, None, None, None, None])

    if program == 0:
        s = tl.load(quant_orig_ptr)
        bmm1 = s * s * bmm1_host
        tl.store(bmm1_ptr, bmm1)
        tl.store(bmm1_ptr + 1, bmm1 * 1.4426950408889634)
        tl.store(bmm2_ptr, o_scale * s)
        m = s_idx < num_seqs
        cq = tl.cumsum(tl.load(ctx_len_ptr + s_idx, mask=m, other=0), axis=0)
        ck = tl.cumsum(tl.load(seq_len_ptr + s_idx, mask=m, other=0), axis=0)
        tl.store(cu_q_out_ptr, 0)
        tl.store(cu_kv_out_ptr, 0)
        tl.store(cu_q_out_ptr + 1 + s_idx, cq, mask=m)
        tl.store(cu_kv_out_ptr + 1 + s_idx, ck, mask=m)


@triton.jit
def _prep_one_head(qkv_ptr, row64, qkv_stride, in_off, eps, scale, c0, c1, c2, c3, s0, s1, s2, s3,
                   APPLY_ROPE: tl.constexpr):
    """One head of ``ROWS`` rows: ``preattn_prep_vec``'s norm, pre-scale and rotation, as BF16 ``[ROWS, 2, 2, 2, 8]``."""
    lane8 = 8 * (4 * tl.arange(0, 2)[None, :, None, None] + 2 * tl.arange(0, 2)[None, None, :, None]
                 + tl.arange(0, 2)[None, None, None, :])
    in_lane = qkv_ptr + (row64 * qkv_stride + in_off)[:, None, None, None] + lane8
    x0, x1, x2, x3, x4, x5, x6, x7 = _split8(
        tl.load(in_lane[:, :, :, :, None] + tl.arange(0, 8)[None, None, None, None, :]).to(tl.float32))
    inverse_rms = _inverse_rms_per_item(x0, x1, x2, x3, x4, x5, x6, x7, eps)[:, None, None, None]
    y0 = _normalize(x0, inverse_rms, scale)
    y1 = _normalize(x1, inverse_rms, scale)
    y2 = _normalize(x2, inverse_rms, scale)
    y3 = _normalize(x3, inverse_rms, scale)
    y4 = _normalize(x4, inverse_rms, scale)
    y5 = _normalize(x5, inverse_rms, scale)
    y6 = _normalize(x6, inverse_rms, scale)
    y7 = _normalize(x7, inverse_rms, scale)
    if APPLY_ROPE:
        y0, y1 = _rotate(y0, y1, c0, s0)
        y2, y3 = _rotate(y2, y3, c1, s1)
        y4, y5 = _rotate(y4, y5, c2, s2)
        y6, y7 = _rotate(y6, y7, c3, s3)
    return _join8(y0.to(tl.bfloat16), y1.to(tl.bfloat16), y2.to(tl.bfloat16), y3.to(tl.bfloat16),
                  y4.to(tl.bfloat16), y5.to(tl.bfloat16), y6.to(tl.bfloat16), y7.to(tl.bfloat16))


@triton.jit
def _ctx_prep_fold_heads_kernel(
    qkv_ptr, qkv_out_ptr, cos_sin_ptr, positions_ptr, q8_ptr, pool_ptr, bt_ptr, bt_stride_seq, bt_stride_kv,
    seq_len_ptr, ctx_len_ptr, quant_orig_ptr, orig_quant_ptr, bmm1_ptr, bmm2_ptr, cu_q_out_ptr, cu_kv_out_ptr,
    bmm1_host, o_scale, qkv_stride, qkv_out_stride, eps, q_scale, num_seqs, num_rows,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, APPLY_ROPE: tl.constexpr, WRITE_OPERAND: tl.constexpr,
    P: tl.constexpr, LOG2_P: tl.constexpr, SEQS_BLOCK: tl.constexpr, ROWS: tl.constexpr, HEADS_: tl.constexpr,
):
    """Program (row block, head group): ``ROWS`` consecutive rows of ``HEADS_`` consecutive heads, all query heads or
    all key heads; the rows' cos / sin (and, on key programs, their cache slots) are loaded once for the group."""
    D: tl.constexpr = 64
    HALF: tl.constexpr = 32
    PAGE: tl.constexpr = NUM_KV_HEADS * P * D
    Q_GROUPS: tl.constexpr = NUM_Q_HEADS // HEADS_
    group = tl.program_id(1)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row < num_rows
    row = tl.where(valid, row, 0)
    row64 = row.to(tl.int64)
    scale_bf16 = tl.load(orig_quant_ptr).to(tl.bfloat16)
    lane8 = 8 * (4 * tl.arange(0, 2)[None, :, None, None] + 2 * tl.arange(0, 2)[None, None, :, None]
                 + tl.arange(0, 2)[None, None, None, :])
    e = tl.arange(0, 8)[None, None, None, None, :]
    d = tl.arange(0, D)[None, :]
    if APPLY_ROPE:
        rope = cos_sin_ptr + (tl.load(positions_ptr + row).to(tl.int64) * D)[:, None, None, None] + lane8 // 2
        c0 = tl.load(rope + 0)
        c1 = tl.load(rope + 1)
        c2 = tl.load(rope + 2)
        c3 = tl.load(rope + 3)
        s0 = tl.load(rope + HALF + 0)
        s1 = tl.load(rope + HALF + 1)
        s2 = tl.load(rope + HALF + 2)
        s3 = tl.load(rope + HALF + 3)
    else:
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
    store = valid[:, None, None, None, None]
    if group < Q_GROUPS:
        for i in tl.static_range(HEADS_):
            head = group * HEADS_ + i
            b = _prep_one_head(qkv_ptr, row64, qkv_stride, head * 2 * D, eps, q_scale, c0, c1, c2, c3, s0, s1, s2,
                               s3, APPLY_ROPE)
            if WRITE_OPERAND:
                out = qkv_out_ptr + (row64 * qkv_out_stride + head * D)[:, None, None, None] + lane8
                tl.store(out[:, :, :, :, None] + e, b, mask=store)
            q8 = q8_ptr + ((row64 * NUM_Q_HEADS + head) * D)[:, None, None, None] + lane8
            tl.store(q8[:, :, :, :, None] + e, _to_cache_fp8(b, scale_bf16), mask=store)
    else:
        # The rows' sequence and cache position, addressed as KVBlockArray does.
        seq, start = _row_sequence(row, ctx_len_ptr, num_seqs, SEQS_BLOCK)
        past = tl.load(seq_len_ptr + seq) - tl.load(ctx_len_ptr + seq)
        token = (past + row - start).to(tl.int64)
        table = bt_ptr + seq.to(tl.int64) * bt_stride_seq + (token >> LOG2_P)
        page_k = tl.load(table, mask=valid, other=0).to(tl.int64) * PAGE + (token & (P - 1)) * D
        page_v = tl.load(table + bt_stride_kv, mask=valid, other=0).to(tl.int64) * PAGE + (token & (P - 1)) * D
        for i in tl.static_range(HEADS_):
            kv_head = (group - Q_GROUPS) * HEADS_ + i
            # V: a pass-through (the operand and the cache's V page).
            v_in = 2 * NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
            passed = tl.load(qkv_ptr + (row64 * qkv_stride + v_in)[:, None] + d, mask=valid[:, None], other=0.0)
            if WRITE_OPERAND:
                tl.store(qkv_out_ptr + (row64 * qkv_out_stride + (NUM_Q_HEADS + NUM_KV_HEADS) * D
                                        + kv_head * D)[:, None] + d, passed, mask=valid[:, None])
            tl.store(pool_ptr + (page_v + kv_head * P * D)[:, None] + d, _to_cache_fp8(passed, scale_bf16),
                     mask=valid[:, None])
            b = _prep_one_head(qkv_ptr, row64, qkv_stride, 2 * NUM_Q_HEADS * D + kv_head * D, eps, 1.0, c0, c1, c2,
                               c3, s0, s1, s2, s3, APPLY_ROPE)
            if WRITE_OPERAND:
                out = qkv_out_ptr + (row64 * qkv_out_stride + NUM_Q_HEADS * D + kv_head * D)[:, None, None, None] + lane8
                tl.store(out[:, :, :, :, None] + e, b, mask=store)
            k8 = pool_ptr + (page_k + kv_head * P * D)[:, None, None, None] + lane8
            tl.store(k8[:, :, :, :, None] + e, _to_cache_fp8(b, scale_bf16), mask=store)

    if tl.program_id(0) + group == 0:
        s = tl.load(quant_orig_ptr)
        bmm1 = s * s * bmm1_host
        tl.store(bmm1_ptr, bmm1)
        tl.store(bmm1_ptr + 1, bmm1 * 1.4426950408889634)
        tl.store(bmm2_ptr, o_scale * s)
        m = tl.arange(0, SEQS_BLOCK) < num_seqs
        cq = tl.cumsum(tl.load(ctx_len_ptr + tl.arange(0, SEQS_BLOCK), mask=m, other=0), axis=0)
        ck = tl.cumsum(tl.load(seq_len_ptr + tl.arange(0, SEQS_BLOCK), mask=m, other=0), axis=0)
        tl.store(cu_q_out_ptr, 0)
        tl.store(cu_kv_out_ptr, 0)
        tl.store(cu_q_out_ptr + 1 + tl.arange(0, SEQS_BLOCK), cq, mask=m)
        tl.store(cu_kv_out_ptr + 1 + tl.arange(0, SEQS_BLOCK), ck, mask=m)


def ctx_prep_fold(
    qkv: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
    q8: torch.Tensor,
    pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    ctx_lens: torch.Tensor,
    kv_scale_orig_quant: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    bmm1: torch.Tensor,
    bmm2: torch.Tensor,
    cu_q_out: torch.Tensor,
    cu_kv_out: torch.Tensor,
    bmm1_host: float,
    tokens_per_block: int,
    qkv_out: Optional[torch.Tensor] = None,
    o_scale: float = 1.0,
    items: int = ITEMS,
    warps: int = WARPS,
    grid2d: bool = GRID2D,
    heads: int = HEADS,
) -> None:
    """See the module docstring. ``qkv`` BF16 ``[rows, 2 (H + G) 64]`` (head-interleaved query / gate, then K, V);
    ``pool`` E4M3 ``[blocks, G, P, 64]``; ``block_tables`` int32 ``[seqs, 2, width]``; ``seq_lens`` / ``ctx_lens`` int32
    ``[seqs]`` (read on the device; the rows are the sequences' ``ctx_lens`` new tokens in order). ``heads`` > 0 takes
    the head-group kernel (``items`` rows of ``heads`` heads per program; ``heads`` divides both head counts)."""
    rows = int(qkv.shape[0])
    seqs = int(seq_lens.shape[0])
    if seqs > MAX_SEQS:
        raise ValueError(f"ctx_prep_fold takes at most {MAX_SEQS} sequences, got {seqs}")
    rope = cos_sin is not None
    P = int(tokens_per_block)
    if heads:
        if num_q_heads % heads or num_kv_heads % heads:
            raise ValueError(f"ctx_prep_fold: {heads} heads per program must divide {num_q_heads} and {num_kv_heads}")
        _ctx_prep_fold_heads_kernel[(triton.cdiv(rows, items), (num_q_heads + num_kv_heads) // heads)](
            qkv, qkv_out if qkv_out is not None else qkv, cos_sin if rope else qkv,
            position_ids if rope else seq_lens, q8, pool, block_tables, block_tables.stride(0),
            block_tables.stride(1), seq_lens, ctx_lens, kv_scale_quant_orig, kv_scale_orig_quant, bmm1, bmm2,
            cu_q_out, cu_kv_out, float(bmm1_host), float(o_scale), qkv.stride(0),
            qkv_out.stride(0) if qkv_out is not None else 0, float(eps), float(q_scale), seqs, rows,
            NUM_Q_HEADS=num_q_heads, NUM_KV_HEADS=num_kv_heads, APPLY_ROPE=rope, WRITE_OPERAND=qkv_out is not None,
            P=P, LOG2_P=P.bit_length() - 1, SEQS_BLOCK=max(2, triton.next_power_of_2(seqs)), ROWS=items,
            HEADS_=heads, num_warps=warps,
        )
        return
    num_items = rows * (num_q_heads + num_kv_heads)
    grid = (triton.cdiv(rows, items), num_q_heads + num_kv_heads) if grid2d else (triton.cdiv(num_items, items),)
    _ctx_prep_fold_kernel[grid](
        qkv, qkv_out if qkv_out is not None else qkv, cos_sin if rope else qkv, position_ids if rope else seq_lens,
        q8, pool, block_tables, block_tables.stride(0), block_tables.stride(1), seq_lens, ctx_lens,
        kv_scale_quant_orig, kv_scale_orig_quant, bmm1, bmm2, cu_q_out, cu_kv_out,
        float(bmm1_host), float(o_scale), qkv.stride(0), qkv_out.stride(0) if qkv_out is not None else 0,
        float(eps), float(q_scale), seqs, num_items, rows,
        NUM_Q_HEADS=num_q_heads, NUM_KV_HEADS=num_kv_heads, APPLY_ROPE=rope, WRITE_OPERAND=qkv_out is not None,
        P=P, LOG2_P=P.bit_length() - 1, SEQS_BLOCK=max(2, triton.next_power_of_2(seqs)), ITEMS_=items, GRID2D=grid2d,
        num_warps=warps,
    )
