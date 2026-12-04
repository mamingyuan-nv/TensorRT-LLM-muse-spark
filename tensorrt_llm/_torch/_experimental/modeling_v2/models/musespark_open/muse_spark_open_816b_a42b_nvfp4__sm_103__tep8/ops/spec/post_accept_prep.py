# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter inputs a forked decode step derives from its accepted counts, in one launch.

``ContextKvForkDFlashWorker._fork_prepare`` (``kernels/context_kv_fork/fork.py``) derives the
drafter's inputs from the acceptance with sixteen torch launches on the main stream, between the
acceptance and the drafter's first layer:

* the bonus token: ``(n - 1).clamp_min(0).long()``, ``accepted.gather(1, idx).squeeze(1).long()``;
* the query positions: ``ctx_len[slots]``, ``arange(block)``, ``n.long()``, the add, the
  ``clamp_(max=max_ctx)``, the broadcast add;
* the noise block: ``full((1,), mask)``, ``cat([bonus, mask])``, the embedding of those ids,
  ``embed_mask.expand(gens, block, -1).clone()`` and the row copy of the bonus rows into
  column 0.

This entry writes the same three tensors (``bonus`` ``[gens]`` int64, ``positions``
``[gens, block]`` int64, ``noise`` ``[gens, block, hidden]``) with one program per
(request, block position, column chunk). The noise rows come from the replicated embedding
table the built-in embedding call reads in that case (``ReplicatedEmbedding``,
``replicated_gather.py``): one row gather per id, ``-0.0`` written as ``+0.0``, a ``+0.0`` row
for an id outside the table. Integer arithmetic and copies only: bitwise the built-in.

Default off (``ENV``); any operand the launch does not take returns None and the caller keeps
the built-in statements.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

#: ``1`` derives the forked step's drafter inputs with ``post_accept_prep``.
ENV = "MUSESPARK_OPEN_TEP8_POST_ACCEPT_PREP"
ENABLED = os.environ.get(ENV, "0") == "1"
#: ``1`` also runs the built-in statements and counts, on the device, the steps whose outputs differ.
CHECK_ENV = "MUSESPARK_OPEN_TEP8_POST_ACCEPT_PREP_CHECK"
CHECK = os.environ.get(CHECK_ENV, "0") == "1"
#: Seconds between two reads of the check counters (logged when they change).
CHECK_LOG_S = 30.0

#: Columns per program: 8 bf16 values (16 bytes) per thread at 4 warps.
COLS = 1024


@triton.jit
def _post_accept_prep_kernel(
    num_accepted_ptr,
    accepted_ptr,
    accepted_row_stride,
    accepted_width,
    slots_ptr,
    num_slots,
    ctx_len_ptr,
    max_ctx,
    table_ptr,
    vocab,
    mask_token,
    bonus_ptr,
    positions_ptr,
    noise_ptr,
    BLOCK_SIZE: tl.constexpr,
    HIDDEN: tl.constexpr,
    COLS: tl.constexpr,
):
    request = tl.program_id(0)
    position = tl.program_id(1)
    chunk = tl.program_id(2)
    request64 = request.to(tl.int64)
    count = tl.load(num_accepted_ptr + request).to(tl.int64)
    # (n - 1).clamp_min(0), then the gather along the accepted row.
    index = tl.maximum(count - 1, 0)
    index = tl.minimum(index, accepted_width - 1)
    bonus = tl.load(accepted_ptr + request64 * accepted_row_stride + index).to(tl.int64)
    if chunk == 0:
        if position == 0:
            tl.store(bonus_ptr + request64, bonus)
        slot = tl.load(slots_ptr + request64).to(tl.int64)
        slot = tl.where(slot < 0, slot + num_slots, slot)
        length = tl.load(ctx_len_ptr + slot).to(tl.int64)
        now = tl.minimum(length + count, max_ctx)
        tl.store(positions_ptr + request64 * BLOCK_SIZE + position, now + position)
    token = tl.where(position == 0, bonus, mask_token)
    valid = (token >= 0) & (token < vocab)
    cols = chunk * COLS + tl.arange(0, COLS)
    in_row = cols < HIDDEN
    source = tl.where(valid, token, 0) * HIDDEN
    # bf16 moved as its 16 bits: an id outside the table reads nothing (+0.0), and a zero of
    # either sign is written as +0.0 (the replicated embedding gather's rows).
    bits = tl.load(table_ptr + source + cols, mask=in_row & valid, other=0)
    magnitude = bits.to(tl.int32) & 0x7FFF
    bits = tl.where(magnitude == 0, tl.zeros_like(bits), bits)
    row = request64 * BLOCK_SIZE + position
    tl.store(noise_ptr + row * HIDDEN + cols, bits, mask=in_row)


def launch(
    num_accepted: torch.Tensor,
    accepted: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    max_ctx: int,
    table: torch.Tensor,
    mask_token: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(bonus, positions, noise)`` of the requests of ``num_accepted`` (see the module docstring)."""
    gens = num_accepted.shape[0]
    vocab, hidden = table.shape
    device = table.device
    bonus = torch.empty(gens, dtype=torch.long, device=device)
    positions = torch.empty((gens, block_size), dtype=torch.long, device=device)
    noise = torch.empty((gens, block_size, hidden), dtype=table.dtype, device=device)
    if gens == 0:
        return bonus, positions, noise
    _post_accept_prep_kernel[(gens, block_size, triton.cdiv(hidden, COLS))](
        num_accepted,
        accepted,
        accepted.stride(0),
        accepted.shape[1],
        slots,
        ctx_len.shape[0],
        ctx_len,
        max_ctx,
        table.view(torch.int16),
        vocab,
        mask_token,
        bonus,
        positions,
        noise.view(torch.int16),
        BLOCK_SIZE=block_size,
        HIDDEN=hidden,
        COLS=COLS,
        num_warps=4,
    )
    return bonus, positions, noise


def unsupported_reason(
    num_accepted, accepted, slots, ctx_len, embed_tokens, block_size: int
) -> Optional[str]:
    """Why ``launch`` does not reproduce the built-in statements for these operands, or None."""
    from ...kernels.replicated_embedding.embedding import MAX_ROWS, table_of

    table = table_of(embed_tokens)
    if table is None:
        return "the drafter's embedding is not the replicated table"
    if table.dtype != torch.bfloat16 or table.dim() != 2 or not table.is_contiguous():
        return "the replicated table is not a contiguous bf16 [vocab, hidden]"
    gens = num_accepted.shape[0]
    if not 1 <= gens + 1 <= MAX_ROWS:
        return "the embedding call is not one the replicated table serves"
    integer = (torch.int32, torch.int64)
    if num_accepted.dim() != 1 or num_accepted.dtype not in integer or num_accepted.stride(0) != 1:
        return "the accepted counts are not a contiguous int32 / int64 vector"
    if accepted.dim() != 2 or accepted.dtype not in integer or accepted.stride(1) != 1:
        return "the accepted tokens are not int32 / int64 rows of unit stride"
    if accepted.shape[0] < gens or accepted.shape[1] < 1:
        return "the accepted tokens do not cover the requests"
    if slots.dtype != torch.int64 or slots.dim() != 1 or slots.stride(0) != 1:
        return "the batch slots are not a contiguous int64 vector"
    if ctx_len.dtype != torch.int64 or ctx_len.dim() != 1 or ctx_len.stride(0) != 1:
        return "the context lengths are not a contiguous int64 vector"
    if block_size < 1:
        return "no block"
    devices = {t.device for t in (num_accepted, accepted, slots, ctx_len, table)}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        return "the operands are not on one CUDA device"
    return None


def reference(num_accepted, accepted, slots, ctx_len, max_ctx, embed_tokens, mask_token, block_size):
    """The built-in statements of ``_fork_prepare`` (the commit between them left out)."""
    num_gens = num_accepted.shape[0]
    bonus_idx = (num_accepted - 1).clamp_min(0).long().unsqueeze(1)
    bonus = accepted[0:num_gens, :].gather(1, bonus_idx).squeeze(1).long()
    ctx_len_gen = ctx_len[slots]
    j_block = torch.arange(block_size, dtype=torch.long, device="cuda")
    ctx_len_now = (ctx_len_gen + num_accepted.long()).clamp_(max=max_ctx)
    query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
    mask_tok = torch.full((1,), int(mask_token), dtype=torch.long, device="cuda")
    combined_embed = embed_tokens(torch.cat([bonus, mask_tok], dim=0))
    embed_bonus = combined_embed[:num_gens]
    embed_mask = combined_embed[num_gens]
    noise_embed_2d = embed_mask.expand(num_gens, block_size, -1).clone()
    noise_embed_2d[:, 0, :] = embed_bonus
    return bonus, query_position_ids.long(), noise_embed_2d


class _Check:
    """CHECK: per-step comparison of the launch with the built-in statements, counted on the device."""

    def __init__(self, device: torch.device) -> None:
        #: [steps, differing steps]
        self.dev = torch.zeros(2, dtype=torch.int64, device=device)
        self.host = torch.zeros(2, dtype=torch.int64, pin_memory=True)
        threading.Thread(target=self._loop, name="post-accept-prep-check", daemon=True).start()

    def _loop(self) -> None:
        seen = None
        while True:
            time.sleep(CHECK_LOG_S)
            values = tuple(self.host.tolist())
            if values != seen:
                seen = values
                logger.info(
                    f"[musespark_open] post_accept_prep check: {values[1]} of {values[0]} steps differ from "
                    "the built-in statements"
                )

    def compare(self, ours, ref) -> None:
        bonus, positions, noise = ours
        ref_bonus, ref_positions, ref_noise = ref
        bad = (
            (bonus != ref_bonus).any()
            | (positions != ref_positions).any()
            | (noise.view(torch.int16) != ref_noise.view(torch.int16)).any()
        )
        self.dev[0] += 1
        self.dev[1] += bad.long()
        self.host.copy_(self.dev, non_blocking=True)


_CHECKER: Optional[_Check] = None
_LOGGED: set = set()


def prepare(
    num_accepted: torch.Tensor,
    accepted: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    max_ctx: int,
    embed_tokens,
    mask_token: int,
    block_size: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``(bonus, positions, noise)`` when ``ENV`` is on and the launch takes the operands, else None."""
    global _CHECKER
    if not ENABLED:
        return None
    reason = unsupported_reason(num_accepted, accepted, slots, ctx_len, embed_tokens, block_size)
    if reason is not None:
        if reason not in _LOGGED:
            _LOGGED.add(reason)
            logger.info(f"[musespark_open] post_accept_prep: built-in statements on this step: {reason}")
        return None
    from ...kernels.replicated_embedding.embedding import table_of

    table = table_of(embed_tokens)
    ours = launch(
        num_accepted, accepted, slots, ctx_len, int(max_ctx), table, int(mask_token), int(block_size)
    )
    if CHECK:
        if _CHECKER is None:
            _CHECKER = _Check(table.device)
        ref = reference(
            num_accepted, accepted, slots, ctx_len, max_ctx, embed_tokens, mask_token, block_size
        )
        _CHECKER.compare(ours, ref)
    if "on" not in _LOGGED:
        _LOGGED.add("on")
        logger.info(
            f"[musespark_open] post_accept_prep: the forked step's bonus token, query positions and noise "
            f"block in one launch{' (with the built-in comparison)' if CHECK else ''}"
        )
    return ours
