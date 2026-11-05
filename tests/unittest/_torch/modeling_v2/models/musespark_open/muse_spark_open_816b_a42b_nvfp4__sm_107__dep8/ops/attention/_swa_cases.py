# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the dep8 swa_persist entry's cells: a sliding-window layer's decode step on a paged FP8 pool.

The pool is one layer's ``[entries, 16, 32, 64]`` e4m3 view in the KV cache manager V2's HND layout,
named by ``[B, 2, max_blocks]`` int32 block-offset rows (row 0 the K entry of a page, row 1 its V
entry), indexed by absolute page ordinal. Only the pages a request's window touches (from the cell's
length up to ``extra`` tokens past it) get entries -- at random places, K and V entries of one page not
adjacent -- the others read 0 and are never touched. Values are N(0, 1) cast to e4m3 (no NaN pattern).
The projection is the checkpoint's [q|gate] x 128, k x 16, v x 16 BF16 layout with per-head magnitudes
over three decades and 1 % zero heads; the RoPE table is the GPT-J cos/sin table of the checkpoint's
theta in fp32.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, Sequence

import torch

HEADS, KV_HEADS, HEAD_DIM, PAGE, WINDOW = 128, 16, 64, 32, 2048
WIDTH = 2 * (HEADS + KV_HEADS) * HEAD_DIM
FP8 = torch.float8_e4m3fn
#: The checkpoint's attention constants (the catalog preattn_prep's CKPT_* values).
EPS = 1e-5
Q_SCALE = 43.7840518911 / HEAD_DIM**0.5
SM_SCALE = HEAD_DIM**-0.5
ROPE_THETA = 500000.0


def window_pages(length: int, window: int = WINDOW):
    lo = max(length - window, 0)
    return lo // PAGE, (length - 1) // PAGE


def rope_table(positions: int) -> torch.Tensor:
    """The GPT-J cos/sin table ``[positions, 2, 32]`` fp32 (computed in fp64)."""
    inv = ROPE_THETA ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float64, device="cuda") / HEAD_DIM)
    ang = torch.arange(positions, dtype=torch.float64, device="cuda")[:, None] * inv[None, :]
    return torch.stack([ang.cos(), ang.sin()], 1).float().contiguous()


def projection(batch: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(batch, WIDTH // HEAD_DIM, HEAD_DIM, generator=g, device="cuda")
    scale = torch.pow(10.0, torch.empty(batch, WIDTH // HEAD_DIM, device="cuda").uniform_(-1.5, 1.5, generator=g))
    scale = torch.where(torch.rand(scale.shape, generator=g, device="cuda") < 0.01, 0.0, scale)
    return (x * scale[..., None]).reshape(batch, WIDTH).to(torch.bfloat16).contiguous()


def step(lens: Sequence[int], seed: int, extra: int = 0) -> SimpleNamespace:
    """A decode step of requests with KV lengths ``lens`` (this step's token included): pool, block
    offsets, lengths, positions (``L - 1``), projection, RoPE table, output and a fresh workspace."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(lens)
    spans = [window_pages(int(n)) for n in lens]
    spans = [(first, window_pages(int(n) + extra)[1]) for (first, _), n in zip(spans, lens)]
    count = sum(last - first + 1 for first, last in spans)
    entries = 2 * count + 3
    cache = torch.empty(entries, KV_HEADS, PAGE, HEAD_DIM, dtype=torch.uint8, device="cuda")
    flat = cache.view(-1)
    chunk = 1 << 26
    for start in range(0, flat.numel(), chunk):
        end = min(start + chunk, flat.numel())
        flat[start:end] = torch.randn(end - start, generator=g, device="cuda", dtype=torch.bfloat16).to(FP8).view(torch.uint8)
    order = torch.randperm(entries, generator=g, device="cuda").to(torch.int32)
    max_blocks = max(last for _, last in spans) + 1
    block_offsets = torch.zeros(batch, 2, max_blocks, dtype=torch.int32, device="cuda")
    used = 0
    for b, (first, last) in enumerate(spans):
        n = last - first + 1
        block_offsets[b, 0, first : last + 1] = order[used : used + n]
        block_offsets[b, 1, first : last + 1] = order[used + n : used + 2 * n]
        used += 2 * n
    seq_lens = torch.tensor([int(n) for n in lens], dtype=torch.int32, device="cuda")
    max_pos = max(int(n) for n in lens) + extra + 8
    return SimpleNamespace(
        batch=batch,
        lens=[int(n) for n in lens],
        cache=cache,
        block_offsets=block_offsets,
        seq_lens=seq_lens,
        positions=(seq_lens - 1).contiguous(),
        qkv=projection(batch, seed + 1),
        cos_sin=rope_table(max_pos),
        out=torch.full((batch, HEADS * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"),
        ws=torch.zeros(batch * KV_HEADS * 2 * (8 * 64 + 16), dtype=torch.float32, device="cuda"),
        cnt=torch.zeros(batch * KV_HEADS, dtype=torch.int32, device="cuda"),
        launches=torch.zeros(1, dtype=torch.int64, device="cuda"),
    )


def args(s: SimpleNamespace, cache: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None, pdl: bool = False):
    """The entry's positional arguments for step ``s`` (on ``cache`` / ``out`` when given)."""
    return (
        s.qkv,
        s.cos_sin,
        s.positions,
        s.seq_lens,
        s.block_offsets,
        s.cache if cache is None else cache,
        s.out if out is None else out,
        s.ws,
        s.cnt,
        s.launches,
        s.batch,
        WINDOW,
        EPS,
        Q_SCALE,
        SM_SCALE,
        EPS,
        pdl,
    )


def slot_bytes(s: SimpleNamespace, cache: torch.Tensor) -> torch.Tensor:
    """The K and V bytes at every request's slot ``L - 1``: ``[B, 2, 16, 64]``."""
    rows = []
    for b, n in enumerate(s.lens):
        page, slot = (n - 1) // PAGE, (n - 1) % PAGE
        rows.append(torch.stack([cache[int(s.block_offsets[b, 0, page]), :, slot], cache[int(s.block_offsets[b, 1, page]), :, slot]]))
    return torch.stack(rows)


def poison_tails(s: SimpleNamespace, cache: torch.Tensor) -> None:
    """e4m3 NaN (0x7F) into every slot of a request's last page at or after L and of its first window page
    before L - W (K and V, every head)."""
    for b, n in enumerate(s.lens):
        lo = max(n - WINDOW, 0)
        first, last = lo // PAGE, (n - 1) // PAGE
        for kv in (0, 1):
            head, tail = int(s.block_offsets[b, kv, first]), int(s.block_offsets[b, kv, last])
            if lo - first * PAGE > 0:
                cache[head, :, : lo - first * PAGE] = 0x7F
            if n - last * PAGE < PAGE:
                cache[tail, :, n - last * PAGE :] = 0x7F


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def errors(x: torch.Tensor, ref: torch.Tensor):
    """(pooled rel-L2, worst request's rel-L2) of ``x`` vs ``ref`` ([B, ...])."""
    return rel_l2(x, ref), max(rel_l2(x[b], ref[b]) for b in range(x.shape[0]))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)
