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
no plan unless every rank has the same head count), so it cannot depend on a rank-local setting. The row ends with the
planner id (below), the sink's owner data-path word (``push_path``, an opaque int64: the dep8 sink sends its gather CTA count,
bit 16 = direct gather into the helpers; the plan does not read it, but rows that disagree give no plan, one ERROR line, so
ranks started with different settings never run a split step with mixed data paths) and the row-layout id (``ROW_LAYOUT_ID``,
crc32 of the field names: a build whose rows have the same width but other fields is refused, never misread; trailing fields
are read by name). Every rank then runs ``build_plan`` on the same gathered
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
H - 2 (j + 1) and H - 2 (j + 1) + 1, so the owner always keeps the contiguous heads 0 .. H - 2 * shares - 1. With
TLLM_HEAD_SPLIT_SHARE_HEADS=1 (planner id bit 3) a share is one KV head: the j-th carries head H - (j + 1), the owner keeps
0 .. H - shares - 1, and an owner's excess is rounded to half the pairs.

Planner v2 (``TLLM_HEAD_SPLIT_PLANNER=search``, default ``greedy`` = everything above, unchanged). The greedy rule rounds each owner's
excess to whole shares one owner at a time; the rounding error of one share (P_chunk / 8, up to +- half a share = tens of ms on a
deep chunk) is most of the attention imbalance A' leaves (K3, CTXLOCKSTEP_K3.md: emulated on the served rows 49 -> 21 ms of residual).
The search keeps every constraint of the greedy plan (owners, deepest chunk, <= 7 shares, one share per helper per owner, helpers by
room, receive / staging caps, owner ratio charge) and only chooses the per-owner share counts: it starts from the greedy counts and
accepts any single-owner change that lowers ``global_layers_ms`` of the planned step plus ``SEARCH_SHARE_COST_MS`` per share (a share is
not free: gather, push, flag waits), a few sweeps, deterministic (same rows -> same plan on every rank). The planner id travels in the
row (``planner``); rows that disagree give no plan, so a rank started with another setting cannot desynchronise the step.

Gain gate: the per-layer lockstep step model of the served ctx step (ROUND6 1.5; nsx 1742199 device constants, bias +0.5 / +0.2 %
on c6c 1747349's exact pairs): the 16 global layers cost 16 max_r(FA_r x B / 16 + local_r / 62). Only that term changes with a
split, and the plan must cut it by at least MIN_GAIN_MS (pushes and flag waits are not free). A split owner's remaining FA is
charged at max(1, the ratio of the kernel its kept heads run) over what the context route would run: by default FUSE on its
whole remaining call (the call's FUSE ratio); for the kept-head counts the sink reports another kernel for (``kept_ratio``:
the dep8 ``mi_head_split`` lever runs MI on certified kept counts), that kernel's ratio. The ratio is a COST INPUT keyed by
the candidate's kept count; the plan's search and decision rule are the same for every K. Where the charged kernel is
predicted slower than the context route, the owner's remaining work costs that much more; where faster, nothing is credited.

Owner wait (``TLLM_HEAD_SPLIT_PLANNER=search_path``: the search with planner bit ``PLANNER_PATH``; default off). The objective above
puts every rank's attention and its local work in one max, as if an owner's local work could trade against its helpers' attention.
An owner cannot go on before its helpers return the moved heads' O, so with the bit the search scores each global layer as
``path_layers_ms`` does: an owner pushes after the pre-attention part of its local work (``PATH_PRE_FRACTION``), runs its kept heads,
waits for the last of its helpers, then runs the rest of its local work; a helper runs its own attention and then its shares back
to back. The plan's constraints, moves and gain gate are the search's; only the score of a state changes. With one KV head a share
(bit 3) the score keeps the width: an owner keeps ``heads - w x shares`` KV heads.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from tensorrt_llm.logger import logger

# rank_row fields, in the order they travel in the all-gather (after the batch size the executor puts first).
ROW_FIELDS = ("req_id", "new_len", "prefix_len", "fuse_ok", "fa_pairs", "tokens", "num_kv_heads", "rx_cap", "stg_cap",
              "o_cap", "fuse_ratio_milli", "kept_ratio_milli", "kept_mask_k", "planner", "push_path", "row_layout")
# Trailing fields are read by NAME (two optional trailing fields of two branches must never be read at each other's index).
PLANNER = ROW_FIELDS.index("planner")
PUSH_PATH = ROW_FIELDS.index("push_path")
ROW_LAYOUT = ROW_FIELDS.index("row_layout")
#: The row-layout version every row ends with: crc32 of the field names. Rows of the same width but another layout (another build's
#: trailing fields) are refused like rows of another width.
ROW_LAYOUT_ID = zlib.crc32(",".join(ROW_FIELDS).encode()) & 0x7FFFFFFF
PLANNER_ENV = "TLLM_HEAD_SPLIT_PLANNER"
MULTI_ENV = "TLLM_HEAD_SPLIT_MULTI"
SHARE_HEADS_ENV = "TLLM_HEAD_SPLIT_SHARE_HEADS"
ONE_HEAD_OWN_CUTS_ENV = "TLLM_HEAD_SPLIT_ONE_HEAD_OWN_CUTS"
# The planner id is a bit set: bit 0 search, bit 1 several shares per helper, bit 2 the search scores the owners' wait for their
# helpers (``path_layers_ms``), bit 3 one KV head per share (else two).
PLANNER_GREEDY, PLANNER_SEARCH, PLANNER_MULTI, PLANNER_PATH, PLANNER_ONE_HEAD = 0, 1, 2, 4, 8
PLANNER_IDS = frozenset(range(16))
SEARCH_SHARE_COST_MS = 1.5      # critical-path cost charged per share by the search (gather + push + flag waits; K3 DES: 0.5-2 ms)
SEARCH_SWEEPS = 4               # coordinate sweeps over the owners' share counts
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
PATH_PRE_FRACTION = 0.33        # the pre-attention part of a rank's local layer work (QKV projection + prep; c570x trace 1.3 of 3.9 ms)


def planner_from_env(environ=None) -> int:
    """The planner id from ``TLLM_HEAD_SPLIT_PLANNER`` (greedy = today's plan | search | search_path: the search scoring the owners'
    wait for their helpers), ``TLLM_HEAD_SPLIT_MULTI`` (1: a helper may take several shares of one owner; the sink and the runtime
    must be armed the same way, ``multi_share_from_env``) and ``TLLM_HEAD_SPLIT_SHARE_HEADS``. Bit 0 search, bit 1 multi, bit 2 owner
    wait, bit 3 one head. Read on every rank; the value travels in the gathered rows, so a rank that read another one yields no plan."""
    import os
    env = os.environ if environ is None else environ
    raw = env.get(PLANNER_ENV, "") or "greedy"
    if raw not in ("greedy", "search", "search_path"):
        raise ValueError(f"{PLANNER_ENV} must be 'greedy', 'search' or 'search_path', got {raw!r}")
    planner = {"greedy": PLANNER_GREEDY, "search": PLANNER_SEARCH, "search_path": PLANNER_SEARCH | PLANNER_PATH}[raw]
    return (planner | (PLANNER_MULTI if multi_share_from_env(env) else 0)
            | (PLANNER_ONE_HEAD if share_heads_from_env(env) == 1 else 0))


def share_heads_from_env(environ=None) -> int:
    """``TLLM_HEAD_SPLIT_SHARE_HEADS`` (1 or 2, default 2): the KV heads of one share. 1 halves the plan's rounding of an owner's
    excess; the sink and the runtime must be armed the same way. The width travels in the planner id (bit 3)."""
    import os
    raw = (os.environ if environ is None else environ).get(SHARE_HEADS_ENV, "") or "2"
    if raw not in ("1", "2"):
        raise ValueError(f"{SHARE_HEADS_ENV} must be 1 or 2, got {raw!r}")
    return int(raw)


def one_head_own_cuts_from_env(environ=None) -> bool:
    """``TLLM_HEAD_SPLIT_ONE_HEAD_OWN_CUTS=1``: with ``TLLM_HEAD_SPLIT_SHARE_HEADS=1`` and MI's one-KV-head forms, a one-head
    helper share runs MI's (8, 1) build on its own split-KV plan (``plan_context_fmha`` with 8 query / 1 KV head) instead of
    the two-head helper plan's first head; the sink flags it in the kept-count mask (``OWN_CUTS_BIT``). Default off."""
    import os
    env = os.environ if environ is None else environ
    raw = env.get(ONE_HEAD_OWN_CUTS_ENV, "") or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{ONE_HEAD_OWN_CUTS_ENV} must be 0 or 1, got {raw!r}")
    if raw == "1" and share_heads_from_env(env) != 1:
        raise ValueError(f"{ONE_HEAD_OWN_CUTS_ENV}=1 needs {SHARE_HEADS_ENV}=1")
    return raw == "1"


def share_heads_of(planner: int) -> int:
    """The KV heads of one share under planner id ``planner``."""
    return 1 if int(planner) & PLANNER_ONE_HEAD else 2


def multi_share_from_env(environ=None) -> bool:
    """``TLLM_HEAD_SPLIT_MULTI=1``: plans may ship several shares of one owner to one helper (runtime: one data flag and one done
    flag per (owner, helper) pair, written after the last share). Default off."""
    import os
    raw = (os.environ if environ is None else environ).get(MULTI_ENV, "") or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{MULTI_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


class HeadSplitPolicy(Protocol):
    """What the plan needs from the model's sink (runtime_hooks.HeadSplitSink provides these members)."""

    num_kv_heads: int
    rx_cap: int
    stg_cap: int
    o_cap: int
    #: Optional (0 without it): the model runtime's owner data-path setting, an opaque int64 every rank must send alike.
    push_path: int

    def fuse_takes(self, q_lens: tuple, kv_lens: tuple, pure_context: bool) -> bool:
        """Whether the fused global-layer attention kernel may run this rank's whole context call (chunk new lengths and
        prefix + new lengths; pure_context: the forward carries no generation request or dummy), i.e. a split owner can
        run it; a call it may not run never splits."""

    def fuse_ratio(self, q_lens: tuple, kv_lens: tuple) -> float:
        """The fused kernel's predicted time on this whole call over the time of what the context route would run on it
        (1.0 where the kernel is measured faster outright); asked only for a call ``fuse_takes`` accepts. Optional: a
        policy without it reports 1.0."""

    def kept_ratio(self, q_lens: tuple, kv_lens: tuple) -> tuple:
        """``(ratio, mask)``: the kept-head counts K (bit K of ``mask``) whose split owner runs another kernel than
        FUSE on this call, and that kernel's ratio over the context route's; every other K is charged ``fuse_ratio``.
        Asked only for a call ``fuse_takes`` accepts. Optional: a policy without it reports (1.0, 0) (FUSE for every K)."""

    def rx_bytes(self, new_len: int, prefix_len: int, heads: int = 2) -> int:
        """A helper's receive-buffer bytes for one share (``heads`` KV heads) of this chunk, per layer parity."""

    def share_kv_bytes(self, new_len: int, prefix_len: int, heads: int = 2) -> int:
        """The owner's local gather-staging bytes for one share (``heads`` KV heads) of this chunk."""

    def o_bytes(self, new_len: int, heads: int = 2) -> int:
        """The owner's O-staging bytes for one share (``heads`` KV heads) of this chunk (aligned as the sink lays it out)."""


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


def rank_row(context_requests: Sequence, policy: HeadSplitPolicy, pure_context: bool, planner: int = PLANNER_GREEDY) -> tuple:
    """This rank's row for the all-gather, from the context chunks it is about to forward (dummies excluded): its deepest
    chunk (most pairs; ties: deeper prefix, then lower request id), the kernel's verdict on the rank's whole call
    (pure_context: the forward carries no generation request and no dummy), the rank's total pairs and tokens over all
    its chunks, the gathered constants, the call's FUSE ratio in thousandths (RATIO_SCALE; 1.0 for a call the kernel
    may not run), the policy's ``kept_ratio`` (ratio in thousandths, kept-count mask; 1.0 / 0 without one, or for a call
    the kernel may not run), the share-count planner id every rank must agree on (``planner_from_env``), the policy's ``push_path``
    (0 without one), and ROW_LAYOUT_ID."""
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
    tail = (int(planner), int(getattr(policy, "push_path", 0)), ROW_LAYOUT_ID)   # planner, push_path, row_layout
    if best is None:
        return (-1, 0, 0, 0, 0, 0) + consts + (RATIO_SCALE, RATIO_SCALE, 0) + tail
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
                                                                       int(round(RATIO_SCALE * kept)), mask) + tail


def owner_ratio(row: Sequence[int], kept_heads: int) -> float:
    """The ratio a split owner's remaining work is charged at when it keeps ``kept_heads`` KV heads: its row's kept ratio
    where the row's mask has bit kept_heads (the sink runs another kernel than FUSE there), else its FUSE ratio. A cost input
    keyed by the candidate's kept count (``build_plan`` applies max(1, ratio))."""
    if (int(row[12]) >> int(kept_heads)) & 1:
        return int(row[11]) / RATIO_SCALE
    return int(row[10]) / RATIO_SCALE


_ROW_WIDTH_LOGGED = False
_PLANNER_MISMATCH_LOGGED = [False]
_PUSH_PATH_MISMATCH_LOGGED = False
_ROW_LAYOUT_LOGGED = False


def splittable(new_len: int, prefix_len: int) -> bool:
    """Whether a chunk is worth splitting: more than MIN_SPLIT_NEW_TOKENS new tokens on a cached prefix."""
    return int(new_len) > MIN_SPLIT_NEW_TOKENS and int(prefix_len) > 0


def kernel_efficiency(kv_heads: int, new_len: int) -> float:
    """Fused-kernel efficiency vs KV heads per call (GEN lab G): work units (heads x 32-token blocks) over the SMs."""
    return min(1.0, kv_heads * math.ceil(max(new_len, 1) / 32) / SMS) * 0.98


#: The kept-count mask's odd bits: a sink that sets them runs MI's one-KV-head forms (an odd kept count on the K + 1
#: kept-head plan, a one-head helper share on the (16, 2) helper plan's first KV head, or FUSE per one_head_share_on_fuse).
ODD_KEPT_BITS = sum(1 << k for k in range(1, 63, 2))
#: The kept-count mask's bit 0 (no owner keeps 0 heads): the sink's one-head helper shares run on their own split-KV plan.
OWN_CUTS_BIT = 1
#: A one-head share on its own plan over a two-head MI share of the same chunk (opt README 23.11: 0.51-0.54 on 2k-12k new
#: tokens over 60k-150k keys, both builds).
ONE_HEAD_OWN_CUTS_RATIO = 0.52
#: A one-head share on the two-head plan's first-head units over a two-head MI share, by new tokens (spool build, 100k-300k
#: keys; opt README 23.8 / 23.11): one unit of the two-head plan caps it at or below 4,864 tokens, packing granularity above.
ONE_HEAD_MI_RATIOS = ((2048, 0.98), (4864, 0.99), (6144, 0.79), (8192, 0.605), (12288, 0.61), (16384, 0.575))
#: FUSE's time a query row and head over MI's on a filled grid (spool build; fits FUSE one-head shares at 2k-16k new tokens
#: within 2 %, opt README 23.11).
ONE_HEAD_FUSE_ROW_RATIO = 1.21
FUSE_UNIT_ROWS = 32    # a FUSE work unit: 32 query rows x one KV head's 8 query heads


def _interp(points, x: float) -> float:
    """Piecewise-linear ``points`` ((x, y) by ascending x) at ``x``, flat beyond the ends."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def one_head_share_ratios(new_len: int, own_cuts: bool = False) -> tuple:
    """A one-KV-head helper share's time over a two-head MI share's on the same chunk of ``new_len`` new tokens, as
    (MI one-head form, FUSE):

    - MI on its own split-KV plan (``own_cuts``): ONE_HEAD_OWN_CUTS_RATIO;
    - else MI runs the two-head plan's first-head units, packed onto the SMs again: ONE_HEAD_MI_RATIOS, linear between
      its points and flat beyond them;
    - FUSE runs ceil(new_len / 32) units in whole waves at ONE_HEAD_FUSE_ROW_RATIO times MI's time a row."""
    n = max(int(new_len), 1)
    mi = ONE_HEAD_OWN_CUTS_RATIO if own_cuts else _interp(ONE_HEAD_MI_RATIOS, n)
    fuse = (math.ceil(math.ceil(n / FUSE_UNIT_ROWS) / SMS) * FUSE_UNIT_ROWS * 8 * ONE_HEAD_FUSE_ROW_RATIO) / (16 * n / SMS)
    return mi, fuse


def one_head_share_on_fuse(new_len: int, own_cuts: bool = False) -> bool:
    """Whether a sink with the MI one-KV-head forms runs a one-head helper share of a ``new_len`` chunk on FUSE (the
    plan charges the same kernel)."""
    mi, fuse = one_head_share_ratios(new_len, own_cuts)
    return fuse < mi


def global_layers_ms(fa_pairs: Sequence[float], tokens: Sequence[int]) -> float:
    """The global layers' share of the per-layer lockstep step model, in ms."""
    total = sum(tokens)
    expert = EXPERT_MS_PER_TOKEN * total / len(tokens)
    return NUM_GLOBAL_LAYERS * max(FA_MS_PER_PAIR * f / NUM_GLOBAL_LAYERS
                                   + (LOCAL_MS_PER_TOKEN * t + expert) / NUM_LAYERS
                                   for f, t in zip(fa_pairs, tokens))


def path_layers_ms(helpers, info, fa: Sequence[float], tokens: Sequence[int], heads: int, rows, w: int = 2) -> float:
    """The global layers' share of the per-layer step with the owners waiting for their helpers (planner bit ``PLANNER_PATH``), in
    ms: ``helpers`` maps an owner to its helper ranks (one entry per share of ``w`` KV heads). Per layer, a helper runs its own
    attention and then every share it received, back to back; an owner pushes after the pre-attention part of its local work, runs
    its kept heads (``heads - w`` x shares, charged its kept-head ratio, as ``_planned``), waits for the last of its helpers (whose
    shares start no earlier than the push) and then runs the rest of its local work; every other rank runs its local work and its
    attention. Without shares this is ``global_layers_ms``."""
    ranks = len(fa)
    total = sum(tokens)
    rate = FA_MS_PER_PAIR / NUM_GLOBAL_LAYERS
    local = [(LOCAL_MS_PER_TOKEN * t + EXPERT_MS_PER_TOKEN * total / ranks) / NUM_LAYERS for t in tokens]
    own = [float(f) * rate for f in fa]
    received = [0.0] * ranks
    kept = list(own)
    for o, hs in helpers.items():
        if not hs:
            continue
        _, _, _, share, rel, _, _, _ = info[o]
        for h in hs:
            received[h] += share / rel * rate
        kept[o] = (float(fa[o]) - len(hs) * share) * rate * max(1.0, owner_ratio(rows[o], heads - w * len(hs)))
    layer = []
    for r in range(ranks):
        hs = helpers.get(r) or []
        if hs:
            pre = PATH_PRE_FRACTION * local[r]
            done = max([pre + kept[r]] + [max(PATH_PRE_FRACTION * local[h] + own[h], pre) + received[h] for h in set(hs)])
            layer.append(local[r] - pre + done)
        else:
            layer.append(local[r] + own[r] + received[r])
    return NUM_GLOBAL_LAYERS * max(layer)


def _planned(helpers, info, fa, heads, rows, w=2):
    """The planned pairs per rank for ``helpers`` (owner -> list of helper ranks, one share each; shares of an owner go to distinct
    helpers): the owner sheds one share per helper, a helper adds a share at the 2-head efficiency, the owner's remaining call is
    charged its kept-head ratio. Same arithmetic as the greedy plan's."""
    after = [float(f) for f in fa]
    for o, hs in helpers.items():
        if not hs:
            continue
        _, _, _, share, rel, _, _, _ = info[o]
        for h in hs:
            after[h] += share / rel
        after[o] -= len(hs) * share
        after[o] *= max(1.0, owner_ratio(rows[o], heads - w * len(hs)))
    return after


def _feasible(helpers, info, rx_cap, multi=False):
    owners = {o for o, hs in helpers.items() if hs}
    rx = {}
    for o in owners:
        hs = helpers[o]
        if len(hs) > info[o][5] or (not multi and len(set(hs)) != len(hs)) or o in hs or owners & set(hs):
            return False
        for h in hs:
            rx[h] = rx.get(h, 0) + info[o][7]
            if rx[h] > rx_cap:
                return False
    return True


def _improve_shares(helpers, info, fa, tokens, heads, rx_cap, rows, objective, multi=False, w=2, state_objective=None):
    """Planner v2: local search over the greedy plan's (owner -> helpers) assignment. Moves: ship one more share to the lightest
    legal helper, drop one share, move a share to another legal helper; first improvement, a few rounds, lexicographic on
    (objective, sum of squared deviations from the mean: breaks the plateaus a max-objective has). Every state it visits is legal
    (``_feasible``: the sink's rules); deterministic (candidates in rank order). ``state_objective`` (planner bit ``PLANNER_PATH``)
    scores a state from its (owner -> helpers) map in place of ``objective`` on the planned pairs."""
    ranks = len(fa)
    mean = sum(fa) / ranks

    def score(state):
        after = _planned(state, info, fa, heads, rows, w)
        nsh = sum(len(v) for v in state.values())
        value = state_objective(state) if state_objective is not None else objective(after, nsh)
        return (round(value, 6), sum((a - mean) ** 2 for a in after) / (mean * mean + 1.0)), after

    # helpers tried per move: the two lightest by planned pairs; with a state score every legal helper (a helper's own attention
    # delays its shares, which the pairs do not show)
    width = 2 if state_objective is None else ranks

    state = {o: list(hs) for o, hs in helpers.items()}
    best, after = score(state)
    for _ in range(SEARCH_SWEEPS * 3):
        improved = False
        for o in sorted(info, key=lambda r: (-fa[r], r)):
            hs = state.get(o, [])
            owners_now = {x for x, v in state.items() if v}
            cands = []
            if len(hs) < info[o][5]:      # one more share, to the lightest legal helper
                for h in sorted((r for r in range(ranks) if r != o and (multi or r not in hs) and r not in owners_now),
                                key=lambda r: (after[r], r))[:width]:
                    cands.append(hs + [h])
            for i in range(len(hs)):      # drop a share
                cands.append(hs[:i] + hs[i + 1:])
            if hs:                        # move the share on the heaviest helper to the lightest other legal one
                hi = max(range(len(hs)), key=lambda i: (after[hs[i]], -i))
                for h in sorted((r for r in range(ranks) if r != o and (multi or r not in hs) and r not in owners_now),
                                key=lambda r: (after[r], r))[:width]:
                    cands.append(hs[:hi] + [h] + hs[hi + 1:])
            for cand in cands:
                trial = dict(state)
                trial[o] = cand
                if not _feasible(trial, info, rx_cap, multi):
                    continue
                sc, af = score(trial)
                if sc < best:
                    state, best, after, improved = trial, sc, af, True
                    break
        if not improved:
            break
    return {o: v for o, v in state.items() if v}


def _materialise(helpers, info, fa, heads, rows, w=2):
    recs, srecs = [], []
    for o in sorted(helpers, key=lambda r: r):
        hs = helpers[o]
        rid, n, d = info[o][0], info[o][1], info[o][2]
        recs.append((o, rid, d, n))
        for j, h in enumerate(hs):
            srecs.append((o, rid, h, heads - w * (j + 1)))
    return recs, srecs, _planned(helpers, info, fa, heads, rows, w)



def build_plan(step: int, rows: Sequence[Sequence[int]], policy: HeadSplitPolicy,
               min_gain_ms: float = MIN_GAIN_MS, trace: Optional[dict] = None) -> Optional[HeadSplitPlan]:
    """The step's plan from the gathered rows (row i = rank i's ``rank_row``), or None when nothing should split.

    Every rank must run the same build: the row has ``len(ROW_FIELDS)`` fields and ends with ROW_LAYOUT_ID (16 since combo9-a
    11-15: planner id (K3), push_path (ap1) and the layout id; 13 since the kept-count charge, r25c 11-14; 11 before). Rows of any
    other width or layout are refused loudly (one ERROR line, then no plan on every such step) instead of being read with the
    wrong layout; so are rows whose ``push_path`` words or planner ids differ (every rank must run the same setting)."""
    global _ROW_WIDTH_LOGGED, _PUSH_PATH_MISMATCH_LOGGED, _ROW_LAYOUT_LOGGED
    widths = sorted({len(r) for r in rows})
    if widths != [len(ROW_FIELDS)]:
        if not _ROW_WIDTH_LOGGED:
            _ROW_WIDTH_LOGGED = True
            logger.error(f"context head split: the gathered rows have {widths} fields, this build's rank_row sends "
                         f"{len(ROW_FIELDS)} {ROW_FIELDS}: every attention-DP rank must run the same build; no plan "
                         f"for such steps")
        return None
    layouts = sorted({int(r[ROW_LAYOUT]) for r in rows})
    if layouts != [ROW_LAYOUT_ID]:
        if not _ROW_LAYOUT_LOGGED:
            _ROW_LAYOUT_LOGGED = True
            logger.error(f"context head split: the gathered rows carry layout ids {layouts}, this build's is {ROW_LAYOUT_ID} "
                         f"{ROW_FIELDS}: every attention-DP rank must run the same build; no plan for such steps")
        return None
    paths = sorted({int(r[PUSH_PATH]) for r in rows})
    if len(paths) != 1:
        if not _PUSH_PATH_MISMATCH_LOGGED:
            _PUSH_PATH_MISMATCH_LOGGED = True
            logger.error(f"context head split: the ranks gathered owner data-path words {paths} (push_path; the dep8 sink "
                         f"sends TLLM_HEAD_SPLIT_GATHER_CTAS + 65536 x TLLM_HEAD_SPLIT_DIRECT_GATHER): every attention-DP "
                         f"rank must run the same setting; no plan for such steps")
        return None
    ranks = len(rows)
    if ranks < 2 or len({int(r[6]) for r in rows}) != 1:
        return None
    planners = {int(r[PLANNER]) for r in rows}
    if len(planners) != 1 or not planners <= PLANNER_IDS:
        if not _PLANNER_MISMATCH_LOGGED[0]:
            _PLANNER_MISMATCH_LOGGED[0] = True
            logger.error(f"context head split: the ranks gathered planner ids {sorted(planners)} ({PLANNER_ENV} must be the same on "
                         f"every attention-DP rank); no plan for such steps")
        return None
    planner = planners.pop()
    multi = bool(planner & PLANNER_MULTI)
    path = bool(planner & PLANNER_PATH) and bool(planner & PLANNER_SEARCH)

    def _for_width(w):
        """The plan at share width ``w`` (KV heads a share): (chunks, shares, planned pairs, objective, fa, tokens, gated step), or
        None; the gated step is the plan's global-layer time the gain gate compares with today's (the owner-wait path with bit
        ``PLANNER_PATH``, else ``global_layers_ms`` of the planned pairs)."""
        heads = int(rows[0][6])
        rx_cap = min(int(r[7]) for r in rows)
        stg_cap = min(int(r[8]) for r in rows)
        o_cap = min(int(r[9]) for r in rows)
        max_shares = heads // w - 1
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
        # Per owner: its share size in pairs, the helper's efficiency ratio, the share counts it may ship (caps) and the greedy count.
        info = {}
        for o in owners:
            rid, n, d = int(rows[o][0]), int(rows[o][1]), int(rows[o][2])
            share = chunk_pairs(n, d) / (heads // w)
            if share <= 0:
                continue
            rel = kernel_efficiency(w, n) / kernel_efficiency(heads, n)
            if w == 1 and int(rows[o][12]) & ODD_KEPT_BITS:
                # MI one-KV-head forms: a one-head share runs the faster of MI's one-head form and FUSE
                # (one_head_share_on_fuse), charged its time over a two-head MI share's
                own = bool(int(rows[o][12]) & OWN_CUTS_BIT)
                rel = kernel_efficiency(2, n) / kernel_efficiency(heads, n) * 0.5 / min(one_head_share_ratios(n, own))
            elif w == 1 and int(rows[o][12]):
                # the sink runs another kernel than FUSE on this owner's split calls (kept mask set: mi_head_split), whose
                # helper form takes two-head shares only: a one-head share runs FUSE there, charged the owner's FUSE ratio
                rel /= max(1.0, int(rows[o][10]) / RATIO_SCALE)
            wk = {} if w == 2 else {"heads": w}   # policies without the width argument keep today's 2-head sizes
            cap = min(max_shares, stg_cap // max(1, int(policy.share_kv_bytes(n, d, **wk))),
                      o_cap // max(1, int(policy.o_bytes(n, **wk))))
            want = min(cap, int(math.floor((fa[o] - mean) / share + 0.5)))
            info[o] = (rid, n, d, share, rel, cap, want, int(policy.rx_bytes(n, d, **wk)))

        def assign(wants, rep=False):
            """The shares for per-owner share counts ``wants`` (owner -> count; owners in descending-FA order, helpers by room as
            before): ``(owner records, share records, planned pairs per rank)``."""
            room = [mean - f for f in fa]
            after = [float(f) for f in fa]
            rx_used = [0] * ranks
            recs, srecs = [], []
            for o in owners:
                if o not in info or wants.get(o, 0) < 1:
                    continue
                rid, n, d, share, rel, _, _, rb = info[o]
                want, sent = wants[o], 0
                if rep:   # several shares of one owner may go to one helper: each share to the helper of most room that still fits
                    while sent < want:
                        cand = [r for r in range(ranks) if r != o and room[r] > 0 and rx_used[r] + rb <= rx_cap]
                        if not cand:
                            break
                        h = max(cand, key=lambda r: (room[r], -r))
                        srecs.append((o, rid, h, heads - w * (sent + 1)))
                        room[h] -= share / rel
                        after[h] += share / rel
                        after[o] -= share
                        rx_used[h] += rb
                        sent += 1
                for h in ([] if rep else sorted((r for r in range(ranks) if r != o and room[r] > 0), key=lambda r: (-room[r], r))):
                    if sent >= want:
                        break
                    if rx_used[h] + rb > rx_cap:
                        continue
                    srecs.append((o, rid, h, heads - w * (sent + 1)))
                    room[h] -= share / rel
                    after[h] += share / rel
                    after[o] -= share
                    rx_used[h] += rb
                    sent += 1
                if sent:
                    recs.append((o, rid, d, n))
                    # the owner's remaining call, charged at the ratio of the kernel its kept heads run (owner_ratio: FUSE's unless
                    # the sink reports another kernel for this kept count), never credited below 1
                    after[o] *= max(1.0, owner_ratio(rows[o], heads - w * sent))
            return recs, srecs, after

        wants = {o: v[6] for o, v in info.items()}
        recs, srecs, after = assign(wants)

        def objective(after_, nshares):
            return global_layers_ms(after_, tokens) + SEARCH_SHARE_COST_MS * nshares

        def state_of(srecs_):
            state = {}
            for o_, _, h_, _ in srecs_:
                state.setdefault(o_, []).append(h_)
            return state

        def path_objective(state):
            return (path_layers_ms(state, info, fa, tokens, heads, rows, w)
                    + SEARCH_SHARE_COST_MS * sum(len(v) for v in state.values()))

        def score_of(after_, srecs_):
            return path_objective(state_of(srecs_)) if path else objective(after_, len(srecs_))
        if multi:   # repeats only where they help: the better of the one-per-helper and the repeating assignment of the same counts
            alt = assign(wants, True)
            if score_of(alt[2], alt[1]) < score_of(after, srecs) - 1e-9:
                recs, srecs, after = alt
        if trace is not None:  # tests / offline replay: the objective of the greedy plan and of the chosen plan
            trace["greedy_objective"] = trace["objective"] = objective(after, len(srecs))
        if planner & PLANNER_SEARCH and srecs:
            helpers = {}
            for o, _, h, _ in srecs:
                helpers.setdefault(o, []).append(h)
            helpers = _improve_shares(helpers, info, fa, tokens, heads, rx_cap, rows, objective, multi, w,
                                      path_objective if path else None)
            recs, srecs, after = _materialise(helpers, info, fa, heads, rows, w)
            if trace is not None:
                trace["objective"] = score_of(after, srecs)
        if trace is not None:
            trace["after"] = after
        chunks = [Chunk(*r) for r in recs]
        shares = [Share(o, rid, h, first, w) for o, rid, h, first in srecs]
        gated = (path_layers_ms(state_of(srecs), info, fa, tokens, heads, rows, w) if path
                 else global_layers_ms(after, tokens))
        return chunks, shares, after, score_of(after, srecs), fa, tokens, gated

    # One KV head a share (planner id bit 3) is a candidate next to two: the plan of lower objective wins (a one-head share of
    # a short chunk fills fewer SMs on its helper, kernel_efficiency, and every share pays SEARCH_SHARE_COST_MS).
    cands = [c for c in ([_for_width(2)] + ([_for_width(1)] if planner & PLANNER_ONE_HEAD else [])) if c is not None]
    if not cands:
        return None
    chunks, shares, after, obj, fa, tokens, gated = min(cands, key=lambda c: (c[3], -c[1][0].num_kv_heads if c[1] else 0))
    if trace is not None:
        trace["after"] = after
        trace["objective"] = obj
        trace["share_heads"] = shares[0].num_kv_heads if shares else 0
    if not shares:
        return None
    # the gain gate: today's step minus the plan's (the owner-wait path with bit PLANNER_PATH), without the share charge
    if global_layers_ms(fa, tokens) - gated < min_gain_ms:
        return None
    chunks.sort(key=lambda c: (c.owner_rank, c.req_id))
    shares.sort(key=lambda s: (s.owner_rank, s.req_id, s.first_kv_head))
    return HeadSplitPlan(step, tuple(chunks), tuple(shares), plan_digest(step, chunks, shares))
