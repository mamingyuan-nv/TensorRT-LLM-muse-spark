# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-step plan of the context head split on the global attention layers (runtime_hooks.HeadSplitSink).

Under attention DP one deep context chunk makes its rank the slowest of every lockstep layer. With a head split, a rank whose
global-layer attention work is above the step's mean (an owner) keeps some of its chunk's KV heads and ships 2-head shares to
ranks below the mean (helpers). The helpers run those heads on a copy of the K / V and return O. Whole heads move, so the
numerics are unchanged. This module decides WHICH chunk splits and to whom. It never computes a head itself: the model's sink
does that inside the forward.

Inputs are decision-time quantities only. Every rank contributes ``rank_row`` of the batch it is about to forward, i.e. after
the KV connector took out the chunks that wait on an asynchronous prefix load. The rows travel in the executor's existing
attention-DP batch-size all-gather, so there is no new collective. The rows also carry each rank's sink constants (KV heads,
receive cap, owner gather-staging cap, owner O-staging cap): the plan uses the gathered values (the smallest of each cap;
no plan unless every rank has the same head count), so it cannot depend on a rank-local setting. Every rank then runs ``build_plan`` on the same gathered
rows and gets the same plan (the digest lets the sink check that). A step whose rows are all empty, or that is already
balanced, or whose predicted gain is below ``MIN_GAIN_MS``, gets no plan and runs today's path.

Selection (HEAD_OFFLOAD.md section 9, A2): FA_r = sum over rank r's forwarded chunks of n (d + n / 2) query x key pairs, mean =
sum FA / R. The fused kernel runs per CALL (all of a rank's forwarded chunks), and a split chunk's owner must run it, so each
rank reports the kernel's verdict on its whole call (whether the call may run it) and the kernel's predicted time on that call
over the time of what the context route would otherwise run (the call's FUSE ratio). Owners are the ranks with FA above the mean
whose call the kernel may run and whose deepest chunk is worth splitting (more than MIN_SPLIT_NEW_TOKENS new tokens on a cached
prefix: a short or fresh chunk runs FUSE at a ratio of 1.16 or more, OCI 1758163), taken in descending FA order (ties: lower
rank). Only that one chunk per owner splits (the deepest; a multi-chunk owner's other chunks stay whole). One 2-head share
moves P_chunk / (H / 2) pairs.
An owner ships k = min(H / 2 - 1, round((FA - mean) / share)) shares, one per helper. Helpers are taken in descending room
(mean - FA, ties: lower rank), never the owner, and only while the helper's receive bytes stay within the smallest gathered
cap; an owner ships at most as many shares as its gather staging (share_kv_bytes each) and its O staging (o_bytes each) hold. A helper
runs a share at the 2-head efficiency, so its room drops by share / rel. The j-th share of an owner carries KV heads
H - 2 (j + 1) and H - 2 (j + 1) + 1, so the owner always keeps the contiguous heads 0 .. H - 2 * shares - 1.

Gain gate: the per-layer lockstep step model of the served ctx step (ROUND6 1.5; nsx 1742199 device constants, bias +0.5 / +0.2 %
on c6c 1747349's exact pairs): the 16 global layers cost 16 max_r(FA_r x B / 16 + local_r / 62). Only that term changes with a
split, and the plan must cut it by at least MIN_GAIN_MS (pushes and flag waits are not free). A split owner's remaining FA is
charged at max(1, the ratio of the kernel its kept heads run) over what the context route would run: by default FUSE on its
whole remaining call (the call's FUSE ratio); for the kept-head counts the sink reports another kernel for (``kept_ratio``:
the dep8 ``mi_head_split`` lever runs MI on certified kept counts), that kernel's ratio. The ratio is a COST INPUT keyed by
the candidate's kept count; the plan's search and decision rule are the same for every K. Where the charged kernel is
predicted slower than the context route, the owner's remaining work costs that much more; where faster, nothing is credited.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from tensorrt_llm.logger import logger

# rank_row fields, in the order they travel in the all-gather (after the batch size the executor puts first).
ROW_FIELDS = ("req_id", "new_len", "prefix_len", "fuse_ok", "fa_pairs", "tokens", "num_kv_heads", "rx_cap", "stg_cap",
              "o_cap", "fuse_ratio_milli", "kept_ratio_milli", "kept_mask")
RATIO_SCALE = 1000              # the FUSE ratio travels as an int64 in thousandths
REQ_ID_MASK = (1 << 63) - 1     # request ids travel as int64

# Per-layer step model constants (ROUND6 1.5, measured on the served ctx step, nsx 1742199).
FA_MS_PER_PAIR = 0.42e-6        # global attention, all 16 global layers, per query x key pair
LOCAL_MS_PER_TOKEN = 30.1e-3    # rank-local non-attention work per computed token, over the 62 layers
EXPERT_MS_PER_TOKEN = 13.3e-3   # expert work per instance token, spread evenly over the ranks
NUM_GLOBAL_LAYERS = 16
NUM_LAYERS = 62
MIN_GAIN_MS = 5.0
MIN_SPLIT_NEW_TOKENS = 1024     # an owner's split chunk: more new tokens than this, on a prefix > 0 (else FUSE ratio >= 1.16)
SMS = 152                       # GB300 SMs: the fused kernel's work units per wave


class HeadSplitPolicy(Protocol):
    """What the plan needs from the model's sink (runtime_hooks.HeadSplitSink provides these members)."""

    num_kv_heads: int
    rx_cap: int
    stg_cap: int
    o_cap: int

    def fuse_takes(self, q_lens: tuple, kv_lens: tuple, pure_context: bool) -> bool:
        """Whether the fused global-layer attention kernel may run this rank's whole context call (chunk new lengths and
        prefix + new lengths; pure_context: the forward carries no generation request or dummy), i.e. a split owner can
        run it; a call it may not run never splits."""

    def fuse_ratio(self, q_lens: tuple, kv_lens: tuple) -> float:
        """The fused kernel's predicted time on this whole call over the time of what the context route would run on it
        (1.0 where the kernel is measured faster outright); asked only for a call ``fuse_takes`` accepts. Optional: a
        policy without it reports 1.0."""

    def kept_ratio(self, q_lens: tuple, kv_lens: tuple) -> tuple:
        """``(ratio, mask)``: the kept-head counts K (bit K // 2 of ``mask``) whose split owner runs another kernel than
        FUSE on this call, and that kernel's ratio over the context route's; every other K is charged ``fuse_ratio``.
        Asked only for a call ``fuse_takes`` accepts. Optional: a policy without it reports (1.0, 0) (FUSE for every K)."""

    def rx_bytes(self, new_len: int, prefix_len: int) -> int:
        """A helper's receive-buffer bytes for one 2-head share of this chunk, per layer parity."""

    def share_kv_bytes(self, new_len: int, prefix_len: int) -> int:
        """The owner's local gather-staging bytes for one share of this chunk."""

    def o_bytes(self, new_len: int) -> int:
        """The owner's O-staging bytes for one share of this chunk (aligned as the sink lays it out)."""


@dataclass(frozen=True)
class Chunk:
    owner_rank: int
    req_id: int
    prefix_len: int
    new_len: int


@dataclass(frozen=True)
class Share:
    owner_rank: int
    req_id: int
    helper_rank: int
    first_kv_head: int
    num_kv_heads: int = 2


@dataclass(frozen=True)
class HeadSplitPlan:
    step: int
    chunks: tuple      # tuple[Chunk, ...], sorted by (owner_rank, req_id)
    shares: tuple      # tuple[Share, ...], sorted by (owner_rank, req_id, first_kv_head)
    digest: int


def plan_digest(step: int, chunks: Sequence[Chunk], shares: Sequence[Share]) -> int:
    """crc32 of the plan's fields; equal on every rank that built the plan from the same rows."""
    key = (step, tuple((c.owner_rank, c.req_id, c.prefix_len, c.new_len) for c in chunks),
           tuple((s.owner_rank, s.req_id, s.helper_rank, s.first_kv_head, s.num_kv_heads) for s in shares))
    return zlib.crc32(repr(key).encode())


def chunk_pairs(new_len: int, prefix_len: int) -> int:
    """Causal query x key pairs of a chunk of new_len tokens over prefix_len cached ones: n (d + n / 2), floored."""
    return new_len * (2 * prefix_len + new_len) // 2


def rank_row(context_requests: Sequence, policy: HeadSplitPolicy, pure_context: bool) -> tuple:
    """This rank's row for the all-gather, from the context chunks it is about to forward (dummies excluded): its deepest
    chunk (most pairs; ties: deeper prefix, then lower request id), the kernel's verdict on the rank's whole call
    (pure_context: the forward carries no generation request and no dummy), the rank's total pairs and tokens over all
    its chunks, the gathered constants, the call's FUSE ratio in thousandths (RATIO_SCALE; 1.0 for a call the kernel
    may not run), and the policy's ``kept_ratio`` (ratio in thousandths, kept-count mask; 1.0 / 0 without one, or for a call
    the kernel may not run)."""
    best, fa, tokens, q_lens, kv_lens = None, 0, 0, [], []
    for req in context_requests:
        if getattr(req, "is_dummy", False):
            continue
        d, n = int(req.context_current_position), int(req.context_chunk_size)
        if n <= 0:
            continue
        p = chunk_pairs(n, d)
        fa += p
        tokens += n
        q_lens.append(n)
        kv_lens.append(d + n)
        key = (p, d, -int(req.py_request_id))
        if best is None or key > best[0]:
            best = (key, int(req.py_request_id), n, d)
    consts = (int(policy.num_kv_heads), int(policy.rx_cap), int(policy.stg_cap), int(policy.o_cap))
    if best is None:
        return (-1, 0, 0, 0, 0, 0) + consts + (RATIO_SCALE, RATIO_SCALE, 0)
    _, rid, n, d = best
    ratio, kept, mask = 1.0, 1.0, 0
    try:
        # Runs before the all-gather: a local failure must not keep this rank out of the collective.
        ok = bool(policy.fuse_takes(tuple(q_lens), tuple(kv_lens), bool(pure_context)))
        fuse_ratio = getattr(policy, "fuse_ratio", None)
        if ok and fuse_ratio is not None:
            ratio = float(fuse_ratio(tuple(q_lens), tuple(kv_lens)))
            if not 0.0 < ratio < 1e3:   # also rejects NaN
                raise ValueError(f"FUSE ratio {ratio} out of range")
        kept_ratio = getattr(policy, "kept_ratio", None)
        if ok and kept_ratio is not None:
            kept, mask = kept_ratio(tuple(q_lens), tuple(kv_lens))
            kept, mask = float(kept), int(mask)
            if not 0.0 < kept < 1e3 or not 0 <= mask < (1 << 31):
                raise ValueError(f"kept ratio {kept} / mask {mask} out of range")
    except Exception as exc:  # noqa: BLE001
        logger.warning_once(f"context head split: the kernel verdict failed, this rank's call does not split: {exc}",
                            key="head_split_fuse_takes_failed")
        ok, ratio, kept, mask = False, 1.0, 1.0, 0
    return (rid & REQ_ID_MASK, n, d, int(ok), fa, tokens) + consts + (int(round(RATIO_SCALE * ratio)),
                                                                       int(round(RATIO_SCALE * kept)), mask)


def owner_ratio(row: Sequence[int], kept_heads: int) -> float:
    """The ratio a split owner's remaining work is charged at when it keeps ``kept_heads`` KV heads: its row's kept ratio
    where the row's mask has bit kept_heads // 2 (the sink runs another kernel than FUSE there), else its FUSE ratio. A cost
    input keyed by the candidate's kept count (``build_plan`` applies max(1, ratio))."""
    if (int(row[12]) >> (int(kept_heads) // 2)) & 1:
        return int(row[11]) / RATIO_SCALE
    return int(row[10]) / RATIO_SCALE


_ROW_WIDTH_LOGGED = False


def splittable(new_len: int, prefix_len: int) -> bool:
    """Whether a chunk is worth splitting: more than MIN_SPLIT_NEW_TOKENS new tokens on a cached prefix."""
    return int(new_len) > MIN_SPLIT_NEW_TOKENS and int(prefix_len) > 0


def kernel_efficiency(kv_heads: int, new_len: int) -> float:
    """Fused-kernel efficiency vs KV heads per call (GEN lab G): work units (heads x 32-token blocks) over the SMs."""
    return min(1.0, kv_heads * math.ceil(max(new_len, 1) / 32) / SMS) * 0.98


def global_layers_ms(fa_pairs: Sequence[float], tokens: Sequence[int]) -> float:
    """The global layers' share of the per-layer lockstep step model, in ms."""
    total = sum(tokens)
    expert = EXPERT_MS_PER_TOKEN * total / len(tokens)
    return NUM_GLOBAL_LAYERS * max(FA_MS_PER_PAIR * f / NUM_GLOBAL_LAYERS
                                   + (LOCAL_MS_PER_TOKEN * t + expert) / NUM_LAYERS
                                   for f, t in zip(fa_pairs, tokens))


def build_plan(step: int, rows: Sequence[Sequence[int]], policy: HeadSplitPolicy,
               min_gain_ms: float = MIN_GAIN_MS) -> Optional[HeadSplitPlan]:
    """The step's plan from the gathered rows (row i = rank i's ``rank_row``), or None when nothing should split.

    Every rank must run the same build: the row has ``len(ROW_FIELDS)`` fields (13 since the kept-count charge, r25c
    11-14; 11 before). Rows of any other width are refused loudly (one ERROR line, then no plan on every such step)
    instead of being read with the wrong layout."""
    global _ROW_WIDTH_LOGGED
    widths = sorted({len(r) for r in rows})
    if widths != [len(ROW_FIELDS)]:
        if not _ROW_WIDTH_LOGGED:
            _ROW_WIDTH_LOGGED = True
            logger.error(f"context head split: the gathered rows have {widths} fields, this build's rank_row sends "
                         f"{len(ROW_FIELDS)} {ROW_FIELDS}: every attention-DP rank must run the same build; no plan "
                         f"for such steps")
        return None
    ranks = len(rows)
    if ranks < 2 or len({int(r[6]) for r in rows}) != 1:
        return None
    heads = int(rows[0][6])
    rx_cap = min(int(r[7]) for r in rows)
    stg_cap = min(int(r[8]) for r in rows)
    o_cap = min(int(r[9]) for r in rows)
    max_shares = heads // 2 - 1
    fa = [int(r[4]) for r in rows]
    tokens = [int(r[5]) for r in rows]
    total = sum(fa)
    if total <= 0 or max_shares < 1:
        return None
    mean = total / ranks
    owners = sorted((r for r in range(ranks)
                     if ranks * fa[r] > total and rows[r][3] and splittable(rows[r][1], rows[r][2])),
                    key=lambda r: (-fa[r], r))
    if not owners:
        return None
    room = [mean - f for f in fa]
    after = [float(f) for f in fa]
    rx_used = [0] * ranks
    chunks, shares = [], []
    for o in owners:
        rid, n, d = int(rows[o][0]), int(rows[o][1]), int(rows[o][2])
        share = chunk_pairs(n, d) / (heads // 2)
        if share <= 0:
            continue
        rel = kernel_efficiency(2, n) / kernel_efficiency(heads, n)
        want = min(max_shares, int(math.floor((fa[o] - mean) / share + 0.5)),
                   stg_cap // max(1, int(policy.share_kv_bytes(n, d))), o_cap // max(1, int(policy.o_bytes(n))))
        if want < 1:
            continue
        rb = int(policy.rx_bytes(n, d))
        sent = 0
        for h in sorted((r for r in range(ranks) if r != o and room[r] > 0), key=lambda r: (-room[r], r)):
            if sent >= want:
                break
            if rx_used[h] + rb > rx_cap:
                continue
            shares.append(Share(o, rid, h, heads - 2 * (sent + 1), 2))
            room[h] -= share / rel
            after[h] += share / rel
            after[o] -= share
            rx_used[h] += rb
            sent += 1
        if sent:
            chunks.append(Chunk(o, rid, d, n))
            # the owner's remaining call, charged at the ratio of the kernel its kept heads run (owner_ratio: FUSE's unless
            # the sink reports another kernel for this kept count), never credited below 1
            after[o] *= max(1.0, owner_ratio(rows[o], heads - 2 * sent))
    if not shares:
        return None
    if global_layers_ms(fa, tokens) - global_layers_ms(after, tokens) < min_gain_ms:
        return None
    chunks.sort(key=lambda c: (c.owner_rank, c.req_id))
    shares.sort(key=lambda s: (s.owner_rank, s.req_id, s.first_kv_head))
    return HeadSplitPlan(step, tuple(chunks), tuple(shares), plan_digest(step, chunks, shares))
