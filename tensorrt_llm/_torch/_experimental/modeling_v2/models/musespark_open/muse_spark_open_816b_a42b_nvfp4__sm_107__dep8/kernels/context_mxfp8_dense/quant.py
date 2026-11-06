# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 activation quantization for the Rubin MXFP8 GEMM, one Triton pass over the BF16 rows.

``mxfp8_quantize(x)`` returns what ``trtllm::mxfp8_quantize(x, True)`` returns for a 2-D BF16
``x`` whose K is a multiple of ``BLOCK_K``: E4M3 values ``[M, K]`` and one UE8M0 scale per 1x32
block in the 128x4-swizzled layout (``pad_up(M, 128) * K / 32`` bytes,
``get_sf_out_offset_128x4`` in ``cpp/tensorrt_llm/kernels/quantization.cuh``), the scale rows
past M zero. Rounding: scale = amax / 448 rounded up to a power of two, values ``x / scale``
rounded to the nearest E4M3. Each program reads a 32 x 256 tile once, so the pass runs at the
bandwidth of one BF16 read and one E4M3 write.

The kernel is the sm107 TEP target's ``context_fp8_dense`` quantization (the same algorithm and
the same bits), carried into this target so that it owns its copy; only the swizzled layout the
GEMM reads is kept. ``M`` is not a specialization key (``do_not_specialize``), so a row count
seen first inside a CUDA-graph capture never compiles there: one compile per K.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

#: Rows and columns of one program's tile; K must be a multiple of BLOCK_K.
BLOCK_M = 32
BLOCK_K = 256
#: Values per scale block.
BLOCK = 32


@triton.jit(do_not_specialize=["M"])
def _mxfp8_quantize_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    M,
    stride_xm,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    in_rows = rows < M
    x = tl.load(
        x_ptr + rows[:, None].to(tl.int64) * stride_xm + cols[None, :],
        mask=in_rows[:, None],
        other=0.0,
    ).to(tl.float32)
    GROUPS: tl.constexpr = BLOCK_K // 32
    xg = tl.reshape(x, (BLOCK_M, GROUPS, 32))
    amax = tl.max(tl.abs(xg), axis=2)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    # UE8M0 rounded towards +inf: the exponent, plus one when any mantissa bit is set.
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.minimum(exponent, 254)
    # 2^(127 - exponent), the reciprocal of the scale; 0 for an all-zero block.
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    inverse = tl.where(amax > 0.0, inverse, 0.0)
    q = tl.reshape((xg * inverse[:, :, None]).to(tl.float8e4nv), (BLOCK_M, BLOCK_K))
    tl.store(q_ptr + rows[:, None].to(tl.int64) * K + cols[None, :], q, mask=in_rows[:, None])
    blocks = pid_k * GROUPS + tl.arange(0, GROUPS)
    K_TILES: tl.constexpr = K // 128
    offsets = (
        (rows // 128).to(tl.int64)[:, None] * (K_TILES * 512)
        + (blocks // 4)[None, :] * 512
        + (rows % 32)[:, None] * 16
        + ((rows % 128) // 32)[:, None] * 4
        + (blocks % 4)[None, :]
    )
    tl.store(sf_ptr + offsets, exponent.to(tl.uint8))


def mxfp8_quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(E4M3 [M, K], 128x4-swizzled UE8M0 scales)`` of a 2-D BF16 ``x`` (last dim contiguous).

    Raises:
        ValueError: for another dtype or rank, a non-contiguous row, or K not a multiple of
            ``BLOCK_K``.
    """
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError(f"needs a 2-D BF16 tensor with contiguous rows, got {x.dtype} {tuple(x.shape)}")
    m, k = x.shape
    if k % BLOCK_K:
        raise ValueError(f"K={k} must be a multiple of {BLOCK_K}")
    padded_m = -(-m // 128) * 128
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty((padded_m * (k // BLOCK),), dtype=torch.uint8, device=x.device)
    grid = (padded_m // BLOCK_M, k // BLOCK_K)
    _mxfp8_quantize_kernel[grid](x, q, sf, m, x.stride(0), K=k, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, num_warps=4)
    return q, sf


def reference_quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The same quantization in plain PyTorch (any device), with row-major ``[M, K / 32]`` scales:
    the test oracle for ``mxfp8_quantize``'s values and, through ``swizzle_offset``, its scales."""
    x = x.float()
    m, k = x.shape
    blocks = x.view(m, k // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=2)
    bits = (amax / 448.0).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = torch.clamp(exponent, max=254)
    inverse = ((254 - exponent) << 23).view(torch.float32)
    inverse = torch.where(amax > 0, inverse, torch.zeros_like(inverse))
    values = (blocks * inverse[:, :, None]).to(torch.float8_e4m3fn).view(m, k)
    return values, exponent.to(torch.uint8)


def swizzle_offset(row: int, block: int, k: int) -> int:
    """The byte of the 128x4-swizzled scale buffer that holds the scale of ``(row, block)``."""
    return (row // 128) * (k // 128) * 512 + (block // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + block % 4


def dequantize(values: torch.Tensor, swizzled: torch.Tensor) -> torch.Tensor:
    """FP32 ``values * 2^(scale - 127)`` of an ``mxfp8_quantize`` result (the test oracle of the GEMM)."""
    m, k = values.shape
    rows = torch.arange(m, device=values.device)[:, None]
    blocks = torch.arange(k // BLOCK, device=values.device)[None, :]
    offsets = (
        (rows // 128) * (k // 128) * 512 + (blocks // 4) * 512 + (rows % 32) * 16 + ((rows % 128) // 32) * 4 + blocks % 4
    )
    exponent = swizzled.long()[offsets].float()
    scale = torch.exp2(exponent - 127.0)
    return (values.float().view(m, k // BLOCK, BLOCK) * scale[:, :, None]).view(m, k)
