# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""One per-rank, per-step host budget for the KV cache manager's work on a generation rank (shared by mainline and
an external KV pool).

Why (measured on a 16-rank generation instance): KVCacheManagerV2's admit (resize at gen-init) and close cost the
executor thread ~0.43 -> 0.51 and ~0.65 -> 0.85 us a block, growing over a run's first 20-30 minutes; one rank's
cohort of admits and closes (~170 ms) makes the other 15 ranks of a DEP16 instance wait at `can_queue`.

What it is: plain Python, no CUDA, no KV cache manager call, no collective (each rank its own object; every input
comes from its caller). PyExecutor owns one and calls `reset` at each iteration's start. Four kinds of work, each
charged to one of two allowances: `admit` to the pre-launch one (it lengthens the lockstep's critical path at
once, so it is small), `close`, `partial` and `post_hold` (the pool's partial and post-hold releases) to the post-launch
one (the GPU's step can hide them).
- Prediction: a kind's cost a block is the median of its last `window` measured charges' cost a block, never under
  its floor (close 0.85, admit 0.51, partial / post_hold 0.85 us until measured): early cheaper steps never loosen
  the budget.
- `allow(kind, blocks, gives=None, free_now=None)`: True for the first of a kind in a step (progress: nothing starves)
  or while the predicted cost fits what is left of its allowance; past it, a release that gives pages (`gives`
  {pool group: pages}, -1 any group) still goes when it covers a refusal of this step still short, or, with
  `free_now`, the recent need (`short_of_need`); which override fired is counted. Its charge with `gives` takes
  those pages off this step's shortfalls (any release does: two releasers never both go past the budget for one
  refusal); `take_deficit` checks and takes at once, for a releaser that charges without `gives`. An allowance of 0
  ms is unlimited.
- `charge(kind, seconds, blocks, measured=True)`: the work done (seconds None: its predicted cost); only measured
  charges feed the cost model (a close deferred past the launch is charged where it ran, at the flush).
- Deficits: `note_deficit(pg, pages, free)` (a gen-init refusal: mainline's on_deficit, the pool's report_deficit)
  sets this step's shortfall per pool group and the recent need (free + missing, the largest one halving every
  `need_half_life_s`). `reset` keeps what a step left uncovered as `last_step_deficit`.
- Deferred work: `note_deferred(kind, gives=None)` (an admit the scheduler kept in DISAGG_GENERATION_INIT for the
  budget -- it reports no deficit and counts as admit_deferred_budget, never in admission_deferred_* -- or a release
  left for later, with the pages it gives); `note_pending_close` / `note_closed` (the KV cache manager's deferred-close
  queue, per pool group: `returning_soon`). `pending()` (deferred work or pending closes) is OR'ed into the
  scheduler's page holder by its owner.
- Counted (`stats`): per kind and per allowance every step's ms (0.1 ms bins, steps without any included) with
  p50 / p99 / max, the deferred work, the overrides, admission_deferred_steps (a step that ended with a refusal
  uncovered while deferred releases would have covered it: 0 when the overrides work) and admission_deferred_first
  (a refusal that work deferred before it would have covered: the step a reactive override cannot save), and the
  post-launch host time against the previous device step (`reset`'s prev_device_step_ms).
"""

import math
from collections import deque
from typing import Deque, Dict, Mapping, Optional, Tuple

__all__ = ["StepHostBudget"]

KINDS = ("admit", "close", "partial", "post_hold")
PRE_LAUNCH = ("admit", )
#: us a block, until measured above: the measured plateaus for admit and close; the close's for the pool releases
#: (partial_us_per_page on the pool's stats line will tell).
FLOORS_US = {"admit": 0.51, "close": 0.85, "partial": 0.85, "post_hold": 0.85}
STEP_MS_BINS = 256  # bin 0 no work, bin k in 1..255 [(k - 1) / 10, k / 10) ms, bin 256 25.5 ms or more


def _bin(seconds: float) -> int:
    return 0 if seconds <= 0 else min(STEP_MS_BINS, 1 + int(seconds * 1e4))


def _pct(hist, q: float, top_ms: float) -> float:
    n = sum(hist)
    if not n:
        return 0.0
    want, acc = max(1, math.ceil(q * n)), 0
    for b, k in enumerate(hist):
        acc += k
        if acc >= want:
            return round(b / 10, 1) if b < STEP_MS_BINS else round(top_ms, 3)
    return round(top_ms, 3)


class StepHostBudget:
    """See the module doc. `pre_launch_ms` / `post_launch_ms`: the two allowances a step (0: unlimited);
    `floors_us_per_block`: per kind, over FLOORS_US; `window`: measured charges per kind the median covers;
    `need_half_life_s`: the recent need's; `clock`: monotonic seconds (the need's decay)."""

    KINDS = KINDS

    def __init__(self, pre_launch_ms: float, post_launch_ms: float,
                 floors_us_per_block: Optional[Mapping[str, float]] = None, window: int = 16,
                 need_half_life_s: float = 10.0, clock=None):
        import time

        self.allowance_s = {"pre": max(0.0, float(pre_launch_ms)) / 1e3, "post": max(0.0, float(post_launch_ms)) / 1e3}
        floors = dict(FLOORS_US)
        floors.update(floors_us_per_block or {})
        unknown = set(floors) - set(KINDS)
        if unknown:
            raise ValueError(f"unknown kinds {sorted(unknown)}: {KINDS}")
        self.floor_s = {k: max(1e-9, float(v) * 1e-6) for k, v in floors.items()}
        self.need_half_life_s = float(need_half_life_s)
        self._clock = clock or time.monotonic
        self._samples: Dict[str, Deque[float]] = {k: deque(maxlen=max(1, int(window))) for k in KINDS}
        self._per_block = dict(self.floor_s)
        self.step = -1
        self._spent = {"pre": 0.0, "post": 0.0}
        self._kind_s = {k: 0.0 for k in KINDS}
        self._done = {k: 0 for k in KINDS}
        self.deficit: Dict[int, int] = {}  # this step's refusals' shortfall per pool group, as releases cover it
        self.last_step_deficit: Dict[int, int] = {}  # what the step before left uncovered
        self._given: Dict[int, int] = {}  # what this step's releases gave back per pool group
        self._need: Dict[int, Tuple[float, float]] = {}  # pool group -> (free + missing, when)
        self._deferred_gives: Dict[int, int] = {}  # what releases deferred this step would give
        self._prev_deferred_gives: Dict[int, int] = {}
        self._deferred_step: Dict[str, int] = {k: 0 for k in KINDS}  # work left for later this step
        self._pending_close: Dict[int, int] = {}
        self._prev_device_ms: Optional[float] = None
        self.counts: Dict[str, int] = {}
        self._hist = {k: [0] * (STEP_MS_BINS + 1) for k in (*KINDS, "pre", "post")}
        self._max_ms = {k: 0.0 for k in (*KINDS, "pre", "post")}
        self._post_over_device = 0
        self._post_vs_device_max = 0.0

    # ---- the step ----

    def _count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    def reset(self, step: int, prev_device_step_ms: Optional[float] = None) -> None:
        """An iteration starts (before scheduling): the step that ended into the per-step histograms and counters;
        this step's allowances, shortfalls and deferrals start empty."""
        if self.step >= 0:
            for k in KINDS:
                self._record(k, self._kind_s[k])
            for a in ("pre", "post"):
                self._record(a, self._spent[a])
            if prev_device_step_ms is not None and prev_device_step_ms > 0 and self._spent["post"] > 0:
                ratio = self._spent["post"] * 1e3 / float(prev_device_step_ms)
                self._post_vs_device_max = max(self._post_vs_device_max, ratio)
                if ratio > 1.0:
                    self._post_over_device += 1
            left = {pg: n for pg, n in self.deficit.items() if n > 0}
            if left and self._covers(self._deferred_gives, left):
                self._count("admission_deferred_steps")  # a refusal left waiting while deferred pages would do
            self.last_step_deficit = left
        self._prev_deferred_gives = dict(self._deferred_gives)
        self.step = int(step)
        self._prev_device_ms = prev_device_step_ms
        self._spent = {"pre": 0.0, "post": 0.0}
        self._kind_s = {k: 0.0 for k in KINDS}
        self._done = {k: 0 for k in KINDS}
        self.deficit, self._given, self._deferred_gives = {}, {}, {}
        self._deferred_step = {k: 0 for k in KINDS}

    def _record(self, key: str, seconds: float) -> None:
        self._hist[key][_bin(seconds)] += 1
        self._max_ms[key] = max(self._max_ms[key], seconds * 1e3)

    @staticmethod
    def _allowance(kind: str) -> str:
        return "pre" if kind in PRE_LAUNCH else "post"

    # ---- costs ----

    def cost_s(self, kind: str, blocks: int) -> float:
        """The predicted seconds of `blocks` blocks of `kind`: max(floor, median measured cost a block) x blocks."""
        return self._per_block[kind] * max(0, int(blocks))

    def allow(self, kind: str, blocks: int, gives: Optional[Mapping[int, int]] = None,
              free_now: Optional[Mapping[int, int]] = None) -> bool:
        """Whether `blocks` blocks of `kind` may go now (see the module doc). An override consumes the shortfall
        (or need) it used: the caller does the work when True."""
        a = self._allowance(kind)
        limit = self.allowance_s[a]
        if limit <= 0 or not self._done[kind] or self._spent[a] + self.cost_s(kind, blocks) <= limit:
            return True
        if gives:
            if self._covers(gives, self.deficit):  # (its charge with `gives` takes the shortfall)
                self._count("admission_override")
                return True
            if free_now is not None:
                short = self.short_of_need(free_now)
                if self._covers(gives, short):
                    self._count("need_override")
                    return True
        return False

    def charge(self, kind: str, seconds: Optional[float], blocks: int, measured: bool = True,
               gives: Optional[Mapping[int, int]] = None) -> None:
        """Work of `kind` done: its seconds (None: its predicted cost) into its allowance; measured ones (and at
        least one block) into the cost model; `gives`: the pages it gave back per pool group (the need margin)."""
        sec = self.cost_s(kind, blocks) if seconds is None else max(0.0, float(seconds))
        self._spent[self._allowance(kind)] += sec
        self._kind_s[kind] += sec
        self._done[kind] += 1
        self._count(f"{kind}_charges")
        self._count(f"{kind}_blocks", max(0, int(blocks)))
        for pg, n in (gives or {}).items():
            self._given[int(pg)] = self._given.get(int(pg), 0) + int(n)
        if gives:
            self._consume(gives)  # whatever let it go: what it gave covers this step's shortfalls
        if measured and seconds is not None and blocks > 0:
            samples = self._samples[kind]
            samples.append(sec / blocks)
            ordered = sorted(samples)
            mid = len(ordered) // 2
            median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            self._per_block[kind] = max(self.floor_s[kind], median)

    # ---- shortfalls ----

    def _need_now(self, pg: int, now: float) -> float:
        pages, at = self._need.get(pg, (0.0, now))
        return pages * 0.5 ** (max(0.0, now - at) / self.need_half_life_s) if pages else 0.0

    def note_deficit(self, pg: int, pages: int, free: Optional[int] = None) -> None:
        """A gen-init refusal this step: `pages` missing in pool group `pg`, `free` free then."""
        pg, pages = int(pg), int(pages)
        if pages <= 0:
            return
        self._count("deficits")
        if self._covers(self._prev_deferred_gives, {pg: pages}):
            self._count("admission_deferred_first")  # pages deferred before it would have covered it
        self.deficit[pg] = max(self.deficit.get(pg, 0), pages)
        if free is not None:
            now = self._clock()
            need = float(int(free) + pages)
            if need >= self._need_now(pg, now):
                self._need[pg] = (need, now)

    @staticmethod
    def _covers(gives: Mapping[int, int], need: Mapping[int, int]) -> bool:
        return any(n > 0 and (need.get(pg, 0) > 0 or (int(pg) == -1 and any(v > 0 for v in need.values())))
                   for pg, n in gives.items())

    def take_deficit(self, gives: Mapping[int, int]) -> bool:
        """Whether `gives` helps a pool group still short this step; if so its pages come off those shortfalls (the
        first releaser uses them up). For a releaser that does not charge with `gives` (`allow` + `charge(...,
        gives=)` takes them at the charge)."""
        if not self._covers(gives, self.deficit):
            return False
        self._consume(gives)
        return True

    def _consume(self, gives: Mapping[int, int]) -> None:
        for pg, n in gives.items():
            keys = list(self.deficit) if int(pg) == -1 else [int(pg)]
            for k in keys:
                if k in self.deficit:
                    self.deficit[k] -= int(n)

    def short_of_need(self, free_now: Mapping[int, int]) -> Dict[int, int]:
        """Per pool group, the recent need over the caller's free pages now plus what this step gave back."""
        now = self._clock()
        out = {}
        for pg in self._need:
            v = self._need_now(pg, now)
            have = int(free_now.get(pg, 0)) + self._given.get(pg, 0) + self._given.get(-1, 0)
            if v >= 1.0 and v > have:
                out[pg] = int(math.ceil(v - have))
        return out

    # ---- deferred work ----

    def note_deferred(self, kind: str, gives: Optional[Mapping[int, int]] = None) -> None:
        """Work of `kind` left for a later step by the budget (an admit: no deficit is reported for it)."""
        self._deferred_step[kind] += 1
        self._count("admit_deferred_budget" if kind == "admit" else f"{kind}_deferred")
        for pg, n in (gives or {}).items():
            self._deferred_gives[int(pg)] = self._deferred_gives.get(int(pg), 0) + int(n)

    def note_pending_close(self, pages_by_pg: Mapping[int, int]) -> None:
        for pg, n in pages_by_pg.items():
            self._pending_close[int(pg)] = self._pending_close.get(int(pg), 0) + int(n)

    def note_closed(self, pages_by_pg: Mapping[int, int]) -> None:
        for pg, n in pages_by_pg.items():
            left = self._pending_close.get(int(pg), 0) - int(n)
            if left > 0:
                self._pending_close[int(pg)] = left
            else:
                self._pending_close.pop(int(pg), None)

    def returning_soon(self) -> Dict[int, int]:
        """The deferred-close queue's pages per pool group (returning_soon, with the pool's)."""
        return dict(self._pending_close)

    def pending(self) -> bool:
        """Work the budget left for later this step, or closes queued: pages come back by themselves (the scheduler's
        page holder; callers note deferred work again every step it stays deferred)."""
        return bool(self._pending_close) or any(self._deferred_step.values())

    def stats(self) -> dict:
        def block(key):
            return {"ms_p50": _pct(self._hist[key], 0.5, self._max_ms[key]),
                    "ms_p99": _pct(self._hist[key], 0.99, self._max_ms[key]),
                    "ms_max": round(self._max_ms[key], 3),
                    "ms_hist": [[i, n] for i, n in enumerate(self._hist[key]) if n]}

        return {"allowance_ms": {a: round(s * 1e3, 3) for a, s in self.allowance_s.items()},
                "us_per_block": {k: round(v * 1e6, 4) for k, v in self._per_block.items()},
                "kinds": {k: block(k) for k in KINDS}, "pre": block("pre"), "post": block("post"),
                "admission_deferred_steps": self.counts.get("admission_deferred_steps", 0),
                "admission_deferred_first": self.counts.get("admission_deferred_first", 0),
                "admission_override": self.counts.get("admission_override", 0),
                "need_override": self.counts.get("need_override", 0),
                "admit_deferred_budget": self.counts.get("admit_deferred_budget", 0),
                "pending_close_pages": dict(sorted(self._pending_close.items())),
                "post_over_device_steps": self._post_over_device,
                "post_vs_device_max": round(self._post_vs_device_max, 3),
                "counts": dict(sorted(self.counts.items()))}
