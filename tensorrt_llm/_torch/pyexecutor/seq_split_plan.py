# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-step plan of the context sequence split under attention DP ("row lending"; TLLM_CTX_SEQ_SPLIT, default off).

Under attention DP each rank runs the per-token work of its own requests (norms, the QKV / O projections, the MoE pool /
unpool and router): that part of a lockstep step lasts as long as the rank with the most tokens. Experts are spread by
expert parallelism and the global layers' attention by the head split (head_split_plan), so what one long prompt chunk
leaves unbalanced is its per-token work. With a sequence split, the rank with the most tokens (the owner) lends the
leading rows of its deepest chunk to the ranks below the mean (helpers): a helper runs the per-token work of the rows it
borrows next to its own and the owner keeps the attention of the whole chunk (its prefix KV and the chunk's KV pages stay
where they are; per layer the helper sends the borrowed rows' Q / K / V to the owner and gets their attention output back).
The owner keeps the chunk's tail, so the chunk's last token (logits, sampling) stays on it. This module decides whether a
step splits and which rows go where; the model's runtime does the lending inside the forward.

Inputs are decision-time quantities only: the head split's ``rank_row`` of every rank (the batch it is about to forward,
after the KV connector took out the chunks that wait on a prefix load), which the executor already all-gathers -- no new
collective. Every rank runs ``build_plan`` on the same gathered rows and gets the same plan (``digest``). A step whose
imbalance is below ``min_excess`` tokens, or whose predicted gain is below ``MIN_GAIN_MS``, gets no plan.

Rule: tokens t_r, mean m = sum(t) / R. Owners are the ranks with t_r - m >= min_excess, in descending excess (ties: lower
rank); each lends only rows of its deepest chunk (req_id, new_len, prefix_len of its row), at most min(t_r - m,
new_len - align) rounded down to align (the owner keeps at least one aligned tail, with the chunk's last token). Helpers are
the other ranks below the mean, in descending room m - t_h (ties: lower rank); each borrows at most its room rounded down to
align, from one owner or several. An owner's segments are consecutive from its chunk's start, in the order they are handed
out. Predicted gain = LOCAL_MS_PER_TOKEN x (max t - max planned t) - EXCHANGE_MS_PER_TOKEN x lent rows - EXCHANGE_MS_FIXED;
below MIN_GAIN_MS -> no plan. Several long chunks in one step (60 % of the capped steps of the served B16 c266 runs) need
several owners: one owner alone cannot shorten a step another long rank keeps. Causal: the plan reads only this step's rows.
"""

from __future__ import annotations

import os
import zlib
from dataclasses import dataclass
from typing import Optional, Sequence

from .head_split_plan import ROW_FIELDS

ENV = "TLLM_CTX_SEQ_SPLIT"
MIN_EXCESS_ENV = "TLLM_CTX_SEQ_SPLIT_MIN_EXCESS"
MIN_GAIN_ENV = "TLLM_CTX_SEQ_SPLIT_MIN_GAIN_MS"  # (default MIN_GAIN_MS; 0 lends on any positive excess: tests, gates)
REQ, NEW_LEN, PREFIX_LEN, TOKENS = (ROW_FIELDS.index(k) for k in ("req_id", "new_len", "prefix_len", "tokens"))
#: Rank-local per-token work of the 62 layers, ms a token (head_split_plan.LOCAL_MS_PER_TOKEN; opt README 20.1 fits 20).
LOCAL_MS_PER_TOKEN = 20.0e-3
#: The lent rows' exchange (Q / K / V up, attention output down, 62 layers), ms a lent row, and a fixed part a step
#: (opt README 21.5, NCCL send / recv: 14.1 ms at 3,072 lent rows, 22.0 ms at 5,376, 24.6 ms at 6,144).
EXCHANGE_MS_PER_TOKEN = 3.4e-3
EXCHANGE_MS_FIXED = 3.5
MIN_GAIN_MS = 10.0
DEFAULT_MIN_EXCESS = 2048
ALIGN = 32


def enabled(environ=None) -> bool:
    """TLLM_CTX_SEQ_SPLIT=1 arms the split (read identically on every rank); anything else: off."""
    environ = os.environ if environ is None else environ
    return (environ.get(ENV) or "0").strip() == "1"


def min_excess_from_env(environ=None) -> int:
    environ = os.environ if environ is None else environ
    raw = (environ.get(MIN_EXCESS_ENV) or str(DEFAULT_MIN_EXCESS)).strip()
    value = int(raw)
    if value < ALIGN:
        raise ValueError(f"{MIN_EXCESS_ENV} must be >= {ALIGN}, got {raw!r}")
    return value


def min_gain_from_env(environ=None) -> float:
    environ = os.environ if environ is None else environ
    raw = (environ.get(MIN_GAIN_ENV) or str(MIN_GAIN_MS)).strip()
    value = float(raw)
    if value < 0:
        raise ValueError(f"{MIN_GAIN_ENV} must be >= 0, got {raw!r}")
    return value


@dataclass(frozen=True)
class Segment:
    owner_rank: int
    req_id: int
    helper_rank: int
    offset: int      # first lent row, relative to the owner's chunk's first new token
    length: int


@dataclass(frozen=True)
class Lend:
    owner_rank: int
    req_id: int
    prefix_len: int  # position of the chunk's first new token (a lent row's position is prefix_len + offset + i)
    new_len: int
    lent: int        # the owner keeps [lent, new_len)


@dataclass(frozen=True)
class SeqSplitPlan:
    step: int
    lends: tuple     # tuple[Lend, ...], by owner rank
    segments: tuple  # tuple[Segment, ...], by (owner rank, offset)
    planned_tokens: tuple  # every rank's tokens after the lending
    gain_ms: float
    digest: int

    @property
    def lent(self) -> int:
        return sum(s.length for s in self.segments)

    def borrowed(self, rank: int) -> tuple:
        """The segments ``rank`` runs for owners, by (owner rank, offset)."""
        return tuple(s for s in self.segments if s.helper_rank == rank)

    def lend_of(self, rank: int) -> Optional[Lend]:
        return next((x for x in self.lends if x.owner_rank == rank), None)


def plan_digest(step: int, segments: Sequence[Segment]) -> int:
    key = (step, tuple((s.owner_rank, s.req_id, s.helper_rank, s.offset, s.length) for s in segments))
    return zlib.crc32(repr(key).encode()) & 0x7FFFFFFF


def build_plan(step: int, rows: Sequence[Sequence[int]], min_excess: int = DEFAULT_MIN_EXCESS,
               align: int = ALIGN, min_gain_ms: float = MIN_GAIN_MS) -> Optional[SeqSplitPlan]:
    """The step's sequence-split plan from the gathered head-split rows (one per rank, rank order), or None."""
    if len(rows) < 2 or any(len(r) <= TOKENS for r in rows):
        return None
    tokens = [int(r[TOKENS]) for r in rows]
    total = sum(tokens)
    if total <= 0:
        return None
    mean = total / len(rows)
    owners = sorted((r for r in range(len(rows)) if tokens[r] - mean >= min_excess and int(rows[r][REQ]) >= 0
                     and int(rows[r][NEW_LEN]) > align), key=lambda r: (-tokens[r], r))
    helpers = sorted((h for h in range(len(rows)) if tokens[h] < mean), key=lambda h: (tokens[h], h))
    room = {h: int(mean - tokens[h]) // align * align for h in helpers}
    planned = list(tokens)
    segments, lends = [], []
    for o in owners:
        new_len = int(rows[o][NEW_LEN])
        budget = min(int(tokens[o] - mean) // align * align, (new_len - align) // align * align)
        offset = 0
        for h in helpers:
            take = min(room[h], budget)
            if take <= 0:
                continue
            segments.append(Segment(o, int(rows[o][REQ]), h, offset, take))
            offset += take
            budget -= take
            room[h] -= take
            planned[h] += take
        if offset:
            planned[o] -= offset
            lends.append(Lend(o, int(rows[o][REQ]), int(rows[o][PREFIX_LEN]), new_len, offset))
    lent = sum(x.lent for x in lends)
    if lent <= 0:
        return None
    gain = LOCAL_MS_PER_TOKEN * (max(tokens) - max(planned)) - EXCHANGE_MS_PER_TOKEN * lent - EXCHANGE_MS_FIXED
    if gain < min_gain_ms or (min_gain_ms <= 0 and max(planned) >= max(tokens)):
        return None
    segments.sort(key=lambda s: (s.owner_rank, s.offset))
    lends.sort(key=lambda x: x.owner_rank)
    return SeqSplitPlan(step=step, lends=tuple(lends), segments=tuple(segments), planned_tokens=tuple(planned),
                        gain_ms=gain, digest=plan_digest(step, segments))
