# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A paged FP8 KV pool in the KV cache manager V2's layout, for the dep8 decode entries' cells.

The pool is ``[half pages, 16, 32, 64]`` e4m3, one layer's view of the manager's HND pool:
a request's K half page of block ``i`` is entry ``2 j`` and its V half page ``2 j + 1``
(``kv_offset`` 1), named by the request's ``[2, max_blocks]`` int32 block-offset row (row 0
K, row 1 V), as ``kv_cache_block_offsets[pool]`` names them. Every page a request uses is
its own; values are N(0, 1) cast to e4m3, keys of unit RMS per head like the model's.
"""

from __future__ import annotations

import torch

HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 32
FP8 = torch.float8_e4m3fn
#: The workload's KV length per request (139,008 prefix + 1,600 + 1,024 generated).
LONG = 141632


def pool(batch: int, lengths, seed: int = 0):
    """``(halves, block_offsets [batch, 2, max_blocks] int32, kv_lens [batch] int32)``.

    ``lengths`` are the requests' KV lengths including this step's token.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [-(-int(n) // PAGE) for n in lengths]
    max_blocks = max(pages)
    total = sum(pages)
    halves = torch.empty(2 * total, KV_HEADS, PAGE, HEAD_DIM, dtype=FP8, device="cuda")
    flat = halves.view(torch.uint8).reshape(-1)
    step = 1 << 28
    for start in range(0, flat.numel(), step):
        end = min(start + step, flat.numel())
        flat[start:end] = (
            torch.randn(end - start, generator=g, device="cuda", dtype=torch.bfloat16)
            .to(FP8)
            .view(torch.uint8)
        )
    block_offsets = torch.zeros(batch, 2, max_blocks, dtype=torch.int32, device="cuda")
    entry = 0
    for b, count in enumerate(pages):
        k = torch.arange(entry, entry + 2 * count, 2, dtype=torch.int32, device="cuda")
        block_offsets[b, 0, :count] = k
        block_offsets[b, 1, :count] = k + 1
        entry += 2 * count
    kv_lens = torch.tensor([int(n) for n in lengths], dtype=torch.int32, device="cuda")
    return halves, block_offsets, kv_lens


def views(halves: torch.Tensor, kv_offset: int = 1):
    """The K and V views the decode kernel reads: ``[N, page, G, D]``, V shifted by ``kv_offset``."""
    count = halves.shape[0]
    return halves[: count - kv_offset].transpose(1, 2), halves[kv_offset:].transpose(1, 2)


def qkv_rows(batch: int, q_std: float, seed: int) -> torch.Tensor:
    """The fused BF16 operand of a decode step: Q and K of unit RMS per head (Q times
    ``q_std``, the query pre-scale's role), V N(0, 1)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, HEADS, HEAD_DIM, device="cuda", generator=g)
    k = torch.randn(batch, KV_HEADS, HEAD_DIM, device="cuda", generator=g)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True)) * q_std
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True))
    v = torch.randn(batch, KV_HEADS, HEAD_DIM, device="cuda", generator=g)
    rows = torch.cat([q.reshape(batch, -1), k.reshape(batch, -1), v.reshape(batch, -1)], 1)
    return rows.to(torch.bfloat16).contiguous()


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))
