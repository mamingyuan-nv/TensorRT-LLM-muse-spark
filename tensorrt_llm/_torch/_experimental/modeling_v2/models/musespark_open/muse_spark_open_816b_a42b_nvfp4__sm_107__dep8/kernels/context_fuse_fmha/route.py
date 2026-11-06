# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``context_fuse_fmha``: the owned FUSE kernel as the first kernel choice of the global layers'
context route, decided per call.

``context_gen_fmha`` (``kernels/context_gen_fmha``) gives every global layer a context route
(``route.LayerContextFmha``): on a pure context step it picks the trtllm-gen generation kernel where
its cost model predicts a gain, the built-in context kernel otherwise. This path re-classes that
route as ``LayerContextFmhaFuse``: on the same eligible calls (same ``eligible``: a pure context
step, the fused BF16 operand, FP8 KV, pages of 32, not inside a capture -- the BCG rules of the
context route are unchanged) it first asks this module's cost model; where FUSE is predicted
faster by at least ``MIN_GAIN`` than an optimistic estimate of whatever the context route would
otherwise run, the call runs FUSE (``kernel.BoundFuse``: the engine's context preprocess, the query
fold, the FUSE kernel, the engine's postprocess); otherwise the context route decides as before,
bitwise as without this path.

The cost model (all host arithmetic on the call's per-request lengths, cached per length tuple, so
the 16 global layers of a step pay it once):

* FUSE: the kernel's static schedule exactly -- units (request, KV head, 32 new tokens) in
  request-major order, CTA ``b`` runs units ``b, b + G, ...`` with ``G = min(SMs, units)``; a unit
  of ``n`` 128-key tiles costs ``TILE_CYCLES * n + UNIT_CYCLES``; the call costs its slowest CTA
  plus ``LAUNCH_CYCLES``, at ``CLOCK_MHZ``. The constants are fitted on the slowest CTA's measured
  cycle count (the kernel's own clock64 record) of seven shapes, 1 x 64 @ 256 to 5 x 1,600 @
  139,008: within +3.7 / -5.6 % of every one of them.
* The alternative: the context route's two kernels in the context route's own work units (key
  rows per query head: ``ctx_work`` / ``gen_work`` of ``kernels/context_gen_fmha``), per request the
  smaller of the two, at ``ALT_WORK_PER_US`` -- the best rate either kernel reached on the 33
  measured cases (10.67 / 10.63 key rows per microsecond per head-request, 5 x 3,000 @ 100,000 and
  5 x 1,440 @ 139,008), so the estimate is at most their measured time on every one of them.

So FUSE is chosen only where it beats the alternative's best case by ``MIN_GAIN``: with the
FUSE model's largest under-estimate (5.6 %) a chosen call is at most about 0.3 % slower than the
alternative actually runs. Calls with few, long units (a 16-token chunk on a long prefix: 80
units, no split of the KV over CTAs) stay on the generation kernel.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ..context_gen_fmha import route as _gen_route

#: FUSE cost per 128-key tile of a unit, per unit and per launch (cycles of the slowest CTA), and the
#: clock the cycles are converted at (the kernel's measured in-kernel clock, isolated).
TILE_CYCLES = {32: 1295.0, 64: 1305.0}
UNIT_CYCLES = 6250.0
LAUNCH_CYCLES = 3000.0
CLOCK_MHZ = 2364.0
#: Key rows per query head and request the context route's kernels process per microsecond at best.
ALT_WORK_PER_US = 10.7
#: Minimum predicted relative gain of FUSE over the alternative's estimate.
MIN_GAIN = 0.05
#: Query heads, KV heads, unit tokens and key tile of the kernel.
HEADS, KV_HEADS, UNIT_TOKENS, KEY_TILE = 128, 16, 32, 128
#: The MMA K of the served build: the K = 64 FP8 MMA (instruction-descriptor bit 29). Same accuracy as
#: K = 32 to about five digits and 0.6-0.9 % slower isolated, at 250-310 W less board power per GPU
#: (about 16 % less dynamic energy per (query, key) pair) in a prefill step that runs at the 2.3 kW cap;
#: the stage's in-step A/B decides it (NOTES, Stage S6d).
SERVED_MMA_K = 64


def unit_tiles(q_lens: Sequence[int], kv_lens: Sequence[int]) -> list:
    """The 128-key tile count of every unit, in the kernel's order (request, KV head, 32-token block)."""
    tiles = []
    for n, kv in zip(q_lens, kv_lens):
        prefix = int(kv) - int(n)
        per_head = [
            (prefix + min(t0 + UNIT_TOKENS - 1, int(n) - 1)) // KEY_TILE + 1 for t0 in range(0, int(n), UNIT_TOKENS)
        ]
        tiles.extend(per_head * KV_HEADS)
    return tiles


def fuse_us(q_lens: Sequence[int], kv_lens: Sequence[int], sms: int, mma_k: int = SERVED_MMA_K) -> float:
    """Predicted FUSE time of a call (microseconds): its slowest CTA under the static schedule."""
    tiles = unit_tiles(q_lens, kv_lens)
    if not tiles:
        return 0.0
    grid = min(int(sms), len(tiles))
    per_tile = TILE_CYCLES[mma_k]
    cost = [0.0] * grid
    for i, n in enumerate(tiles):
        cost[i % grid] += per_tile * n + UNIT_CYCLES
    return (max(cost) + LAUNCH_CYCLES) / CLOCK_MHZ


def alternative_us(q_lens: Sequence[int], kv_lens: Sequence[int]) -> float:
    """Optimistic time of the context route's own choice (microseconds): per request the cheaper of
    the context and generation kernels' work, at their best measured rate."""
    work = 0.0
    for n, kv in zip(q_lens, kv_lens):
        n, prefix = int(n), int(kv) - int(n)
        tiles = float((n + 255) // 256)
        ctx = 256.0 * (tiles * prefix + 256.0 * tiles * (tiles - 1.0) / 2.0 + n)
        if prefix > 0 and n > 0:
            gen = n * (prefix + (n + 1.0) / 2.0) * (1.045 + 0.25 * n / prefix)
            ctx = min(ctx, gen)
        work += ctx
    return work * HEADS / (ALT_WORK_PER_US * 1e6)


def prefers_fuse(q_lens: Sequence[int], kv_lens: Sequence[int], sms: int, mma_k: int = SERVED_MMA_K) -> bool:
    """Whether FUSE is predicted at least ``MIN_GAIN`` faster than the context route's best case."""
    if not q_lens or min(int(n) for n in q_lens) < 1:
        return False
    return fuse_us(q_lens, kv_lens, sms, mma_k) <= (1.0 - MIN_GAIN) * alternative_us(q_lens, kv_lens)


def fuse_refusal(attention: Any) -> Optional[str]:
    """Why FUSE cannot serve this layer's context steps (beyond the context route's own refusals),
    or None: the kernel is built for 128 query and 16 KV heads of width 64 per rank."""
    if attention.num_heads != HEADS or attention.num_key_value_heads != KV_HEADS or attention.head_dim != 64:
        return (
            f"{attention.num_heads} query / {attention.num_key_value_heads} KV heads of width "
            f"{attention.head_dim} per rank, not 128 / 16 of 64"
        )
    return None


class Engagement:
    """Context steps by the kernel that served them (counted on the lowest global layer, so once per
    step), with their tokens; one INFO line every ``every`` steps."""

    def __init__(self, every: int = 1024) -> None:
        self.every = every
        self.steps: Dict[str, int] = collections.Counter()
        self.tokens: Dict[str, int] = collections.Counter()

    def note(self, choice: str, tokens: int) -> None:
        self.steps[choice] += 1
        self.tokens[choice] += int(tokens)
        total = sum(self.steps.values())
        if total % self.every == 0:
            logger.info(f"{TAG} dep8 context_fuse_fmha engagement: {self.describe()}")

    def describe(self) -> str:
        total = sum(self.steps.values())
        parts = [f"{name} {self.steps[name]} steps / {self.tokens[name]} tokens" for name in sorted(self.steps)]
        return f"{total} pure context steps of the global layers: " + ", ".join(parts)


#: The process's tally (one rank per process).
ENGAGEMENT = Engagement()


def kv_scale_is_one(attention: Any) -> bool:
    """Whether the layer's FP8 KV dequantization scale (``kv_scale_quant_orig``) is exactly 1. FUSE reads the
    FP8 K/V pages without that scale (its fold applies the softmax scale only), so it may only take such layers; a
    layer without the attribute keeps unscaled K/V."""
    scale = getattr(getattr(attention, "attn", None), "kv_scale_quant_orig", None)
    return scale is None or float(scale.reshape(-1)[0]) == 1.0


class LayerContextFmhaFuse(_gen_route.LayerContextFmha):
    """A global layer's context route with FUSE as its first choice (``choose``). Made by
    re-classing the layer's ``LayerContextFmha`` in place (``adopt``); ``eligible`` and ``armed`` are the
    context route's."""

    #: ``kernel.FuseKernel`` (decision cache, tables, the op entries).
    fuse: Any = None
    #: Calls routed to FUSE (eager; tests read it).
    fused: int = 0
    #: Whether this layer counts the steps for ``ENGAGEMENT`` (the lowest global layer).
    reporter: bool = False
    #: ``kv_scale_is_one`` of the layer, read once on its first context call (the weights are loaded by then).
    kv_scale_one: Optional[bool] = None

    @classmethod
    def adopt(cls, route: "_gen_route.LayerContextFmha", fuse: Any, reporter: bool) -> "LayerContextFmhaFuse":
        if type(route) is not _gen_route.LayerContextFmha:
            raise TypeError(f"{TAG} dep8 context_fuse_fmha: unexpected context route {type(route).__name__}")
        route.__class__ = cls
        route.fuse, route.fused, route.reporter, route.kv_scale_one = fuse, 0, reporter, None
        return route

    def choose(self, attention: Any, q: Any, md: Any, output: Any):
        """FUSE where its cost model predicts a gain, else the context route's own choice."""
        if not self.eligible(attention, q, md, output):
            return None
        n = md.num_contexts
        q_lens = tuple(int(x) for x in md.prompt_lens_cpu_runtime[:n].tolist())
        kv_lens = tuple(int(x) for x in md.kv_lens_runtime[:n].tolist())
        if self.kv_scale_one is None:
            self.kv_scale_one = kv_scale_is_one(attention)
            if not self.kv_scale_one:
                logger.warning(
                    f"{TAG} dep8 context_fuse_fmha declined on layer {attention.layer_idx}: its FP8 KV scale is "
                    f"not 1 and FUSE reads K/V unscaled; the context route's own choice runs there"
                )
        bound = self.fuse.decide(q_lens, kv_lens, md.num_tokens) if self.kv_scale_one else None
        if bound is not None:
            self.fused += 1
            if self.reporter:
                ENGAGEMENT.note(bound.name, md.num_tokens)
            logger.info_once(
                f"{TAG} dep8 context_fuse_fmha in use: layer {attention.layer_idx}, {n} requests, "
                f"longest chunk {max(q_lens)}, longest KV {max(kv_lens)}, kernel {bound.name}",
                key="musespark_open.dep8.context_fuse_fmha.first_use",
            )
            return bound
        kernel = super().choose(attention, q, md, output)
        if self.reporter:
            ENGAGEMENT.note(kernel.name if kernel is not None else "builtin", md.num_tokens)
        return kernel
