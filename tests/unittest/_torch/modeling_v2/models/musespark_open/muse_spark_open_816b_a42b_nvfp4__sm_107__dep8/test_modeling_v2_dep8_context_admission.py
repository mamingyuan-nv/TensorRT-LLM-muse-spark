# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``adp_context_admission``: the dep8 target's attention-DP context admission (``runtime``).

Ported from the policy tests of the v1 ``dep8_adp_ctx_batch`` executor overlay (its
``test/test_adp_ctx_wait.py`` and ``test/acw_harness.py``), now run against
``runtime.AdpContextAdmission`` through the engine's ``ContextAdmission`` protocol:

* part A, the pure decision (``runtime.decide``) on synthetic all-gather rows, and the
  limits (the v1 environment parser is gone: the limits are the target's constants,
  checked here equal to what the v1 recipe value parses to);
* part B, the real admission on 4 and 8 simulated attention-DP ranks in threads, with
  a barrier all-gather, per-rank clock skew, an emulated V2 chunking scheduler and
  persistent pad dummies: every rank decides the same every schedule, generation is
  never held, an idle hold runs no forward, holds are bounded, a staggered burst of five
  1,600-token requests per rank becomes one 8,000-token step per rank;
* the composition: the fast path, its installer and the two preconditions.

The step-time models fit two round-1 DEP8 context steps (B1-B9) or a single node (the
v4 checks); they only order events. Clocks are fake: nothing here sleeps. A wall-clock
watchdog (``WATCHDOG_S``) turns a harness hang into a failure.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    modeling,
    runtime,
)
from tensorrt_llm._torch.pyexecutor import py_executor, runtime_hooks
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

L = runtime.AdmissionLimits
#: The limits of the v1 unit tests (min_tokens 8,000; 150 ms stall and mixed bound).
CFG = L(8000, 1000, 2000.0, 150.0, 2.0, 150.0, None)
#: Wall-clock bound (s) on one simulated run and on one rank's wait at the all-gather
#: barrier: a harness that stops making progress fails instead of hanging the suite.
WATCHDOG_S = 120.0


# ==========================================================================
# Harness (ported from the overlay's acw_harness.py)
# ==========================================================================


class FakeClock:
    """A shared simulated clock; each rank reads it with its own skew. sleep only records."""

    def __init__(self):
        self.now = 1000.0
        self.skew = {}
        self.slept = {}

    def monotonic_of(self, rank):
        return lambda: self.now + self.skew.get(rank, 0.0)

    def sleep_of(self, rank):
        def sleep(seconds):
            self.slept[rank] = self.slept.get(rank, 0.0) + seconds

        return sleep


class CapLogger:
    def __init__(self):
        self.lines = []

    def warning(self, message):
        self.lines.append(("W", message))

    def info(self, message):
        self.lines.append(("I", message))

    def debug(self, message):
        pass

    def releases(self):
        return [m for _, m in self.lines if " release reason=" in m]


class FakeDist:
    """tp_allgather_int64 across simulated ranks running in threads."""

    def __init__(self, world, rank, shared):
        self.rank = self.tp_rank = rank
        self.tp_size = world
        self.pp_size = 1
        self.shared = shared
        self.calls = 0

    def tp_allgather_int64(self, values):
        self.calls += 1
        sh = self.shared
        sh["buf"][self.rank] = [int(v) for v in values]
        sh["barrier"].wait()
        out = [list(x) for x in sh["buf"]]
        sh["barrier"].wait()

        class _Rows(list):
            def tolist(self):
                return [list(x) for x in self]

        return _Rows(out)


class NoCollective(FakeDist):
    def tp_allgather_int64(self, values):
        raise AssertionError("the admission ran a collective")


class Sched:
    @staticmethod
    def is_request_in_schedulable_state(request):
        return True


class Req:
    """A request with the attributes the admission and _compute_scheduled_tokens read (V2
    cursor: context_current_position already sits at the reused prefix)."""

    _next = [0]

    def __init__(self, new_tokens=1600, prefix=139008, gen=False, dummy=False, osl=1):
        Req._next[0] += 1
        self.py_request_id = Req._next[0]
        self.is_attention_dp_dummy = dummy
        self.prefix, self.new_total, self.done = prefix, new_tokens, 0
        self.is_gen, self.osl, self.gen_done = gen, osl, 0
        self.context_chunk_size = 0
        self.num_draft_tokens = 0
        self.estimated_reusable_tokens = prefix
        self.grown = 0  # emulated V2 generation growth not yet committed by a forward
        self.state = None
        self._cached, self._cached_set = 0, False

    @property
    def cached_tokens(self):  # latched once, like LlmRequest.cached_tokens
        return self._cached

    @cached_tokens.setter
    def cached_tokens(self, value):
        if not self._cached_set:
            self._cached, self._cached_set = value, True

    @property
    def is_context_init_state(self):
        return not self.is_gen

    @property
    def is_first_context_chunk(self):
        return self.done == 0

    @property
    def context_current_position(self):
        return self.prefix + self.done

    @property
    def context_remaining_length(self):
        return self.new_total - self.done


class SchedOut:
    def __init__(self, gen, paused=()):
        self.generation_requests = list(gen)
        self.paused_requests = list(paused)
        self.recompute_paused_requests = []


class StubExecutor:
    """The executor surface the admission reads; the token count is the engine's own."""

    _compute_scheduled_tokens = staticmethod(PyExecutor._compute_scheduled_tokens)

    def __init__(self, dist):
        self.dist = dist
        self.is_warmup = False
        self.num_fetch_requests = 0
        self.active_requests = []
        self.scheduler = Sched()
        self.enable_attention_dp = True
        self.is_encoder_decoder = False
        self.kv_cache_transceiver = None
        self._pending_adp_dummy_request = None
        self._is_kv_manager_v2 = True
        self.max_num_active_requests = 32  # the cap _pad_empty_attention_dp_batch checks
        self.kv_room = True  # what _has_adp_dummy_kv_capacity(None) returns
        self.freed = []
        self.resource_manager = SimpleNamespace(get_resource_manager=lambda kind: None)
        self.kv_cache_manager = SimpleNamespace(free_resources=self._free)

    def _free(self, request):
        self.freed.append(request)
        request.grown = 0

    def _has_adp_dummy_kv_capacity(self, token_nums):
        return self.kv_room

    def _terminate_request(self, request):
        self.freed.append(request)

    def _revert_gen_alloc(self, scheduled):
        for request in scheduled.generation_requests:
            request.grown -= 1


def make_admission(limits, clock, rank, log):
    return runtime.AdpContextAdmission(
        limits, clock=clock.monotonic_of(rank), sleep=clock.sleep_of(rank), log=log
    )


def schedule_rank(ex, max_num_tokens=8192, chunk_unit=32, max_batch=32):
    """The V2 capacity + chunking scheduler: generation first (1 token each), then FCFS
    context with chunking."""
    gen = [r for r in ex.active_requests if r.is_gen]
    for r in gen:
        r.grown += 1  # V2 try_allocate_generation during scheduling
    ctx_all = [r for r in ex.active_requests if not r.is_gen]
    budget = max_num_tokens - len(gen)
    ctx = []
    for r in ctx_all:
        if len(gen) + len(ctx) >= max_batch or budget <= 0:
            break
        chunk = min(r.context_remaining_length, budget)
        if chunk < r.context_remaining_length:
            chunk = (chunk // chunk_unit) * chunk_unit
        if chunk <= 0:
            break
        r.context_chunk_size = chunk
        budget -= chunk
        ctx.append(r)
    return ctx, gen


class Sim:
    """Lock-step multi-rank executor loop around the real admission (one per rank)."""

    def __init__(
        self,
        limits,
        log,
        world=4,
        max_num_tokens=8192,
        skew_ms=(0.0, 1.7, -2.3, 0.9),
        step_ms=lambda toks: 5.0 + 0.06 * max(toks),
        idle_overhead_ms=0.5,
    ):
        self.clock = FakeClock()
        self.world, self.limits = world, limits
        self.shared = {"buf": [None] * world, "barrier": threading.Barrier(world, timeout=WATCHDOG_S)}
        self.ex = [StubExecutor(FakeDist(world, r, self.shared)) for r in range(world)]
        self.adm = (
            None
            if limits is None
            else [make_admission(limits, self.clock, r, log) for r in range(world)]
        )
        for r in range(world):
            self.clock.skew[r] = skew_ms[r % len(skew_ms)] * 1e-3
        self.max_num_tokens = max_num_tokens
        self.step_ms, self.idle_overhead_ms = step_ms, idle_overhead_ms
        self.n_fetched = 0
        self.forwards = []  # per forward: t, ctx_tokens / ctx_reqs / gen / dummies per rank
        self.iters = 0
        self.decisions = []  # per schedule: per rank (len(returned ctx), idle)
        self.finished = []  # (request, rank, t_finish)
        self.held_unlatched = 0  # held first chunks whose cached_tokens is still unlatched
        self.max_grown = 0  # largest uncommitted, unreverted V2 growth on an active request
        self.batches = []  # per schedule: (batch sizes, idle hold, real ctx and a dummy on a rank)
        self.pad_refused = 0
        self.gen_vetoed = 0  # schedules where real generation existed but no forward ran

    def hold(self, rank=0):
        return self.adm[rank].hold_state(self.ex[rank])

    def arrive(self, rank, req):
        self.ex[rank].active_requests.append(req)
        req.t_arrive = self.clock.now
        self.n_fetched += 1

    def step(self):
        """One loop iteration on every rank. Returns True if a forward ran."""
        for ex in self.ex:
            ex.num_fetch_requests = self.n_fetched
        any_live = any(r for ex in self.ex for r in ex.active_requests if not r.is_attention_dp_dummy)
        for ex in self.ex:  # pre-schedule pad: a rank with no active request gets a persisting dummy
            if any_live and not ex.active_requests:
                ex.active_requests.append(Req(new_tokens=0, prefix=0, gen=True, dummy=True))
        sched = [schedule_rank(ex, self.max_num_tokens) for ex in self.ex]
        out = [None] * self.world
        idle = [False] * self.world

        def run(r):
            ctx, gen = sched[r]
            if self.adm is not None:
                so = SchedOut(gen)
                ctx = self.adm[r].admit(self.ex[r], ctx, so)
                gen = so.generation_requests
                idle[r] = self.adm[r].idle_hold(self.ex[r])
            out[r] = (ctx, gen)

        threads = [threading.Thread(target=run, args=(r,)) for r in range(self.world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.decisions.append(tuple((len(out[r][0]), idle[r]) for r in range(self.world)))
        for r in range(self.world):
            kept = {id(q) for q in out[r][0]}
            self.held_unlatched += sum(
                1
                for q in sched[r][0]
                if not q.is_attention_dp_dummy
                and id(q) not in kept
                and q.is_first_context_chunk
                and not q._cached_set
            )
        # the post-schedule pad (_pad_empty_attention_dp_batch) unless an idle hold suppresses it;
        # like the engine's it is skipped at the active-request cap or without KV room
        batches = []
        for r in range(self.world):
            ctx, gen = out[r]
            gen = list(gen)
            ex = self.ex[r]
            if not ctx and not gen and not idle[r] and ex.active_requests:
                if (
                    not any(q.is_attention_dp_dummy for q in ex.active_requests)
                    and len(ex.active_requests) < ex.max_num_active_requests
                    and ex.kv_room
                ):
                    gen.append(Req(new_tokens=0, prefix=0, gen=True, dummy=True))
                else:
                    self.pad_refused += 1
            batches.append((ctx, gen))
        can_queue = all(len(c) + len(g) > 0 for c, g in batches)
        if not can_queue and any(q for c, g in batches for q in g if not q.is_attention_dp_dummy):
            self.gen_vetoed += 1
        self.batches.append(
            (
                [len(c) + len(g) for c, g in batches],
                idle[0],
                [
                    any(not q.is_attention_dp_dummy for q in c)
                    and any(q.is_attention_dp_dummy for q in c + g)
                    for c, g in batches
                ],
            )
        )
        self.iters += 1
        if not can_queue:
            for c, g in batches:  # the engine's _revert_gen_alloc(scheduled_batch)
                for q in g:
                    q.grown -= 1
            self.max_grown = max(
                [self.max_grown] + [abs(q.grown) for ex in self.ex for q in ex.active_requests]
            )
            slept = max([self.clock.slept.get(r, 0.0) for r in range(self.world)] + [0.0])
            self.clock.slept.clear()
            self.clock.now += slept + self.idle_overhead_ms * 1e-3
            return False
        self.clock.slept.clear()
        toks = [sum(q.context_chunk_size for q in c if not q.is_attention_dp_dummy) for c, g in batches]
        self.forwards.append(
            dict(
                t=self.clock.now,
                ctx_tokens=toks,
                ctx_reqs=[sum(1 for q in c if not q.is_attention_dp_dummy) for c, g in batches],
                gen=[sum(1 for q in g if not q.is_attention_dp_dummy) for c, g in batches],
                dummies=[sum(1 for q in c + g if q.is_attention_dp_dummy) for c, g in batches],
            )
        )
        self.clock.now += self.step_ms(toks) * 1e-3
        for r, (c, g) in enumerate(batches):
            ex = self.ex[r]
            for q in g:
                q.grown = 0  # committed by the forward
            for q in c:
                if q.is_attention_dp_dummy:
                    continue
                if getattr(q, "t_first_fwd", None) is None:
                    q.t_first_fwd = self.forwards[-1]["t"]
                q.cached_tokens = q.context_current_position  # no-op if already latched
                q.done += q.context_chunk_size
                if q.done >= q.new_total:
                    q.is_gen = True
                    q.gen_done = 1  # the context step samples the first token
            for q in g:
                if not q.is_attention_dp_dummy:
                    q.gen_done += 1
            keep = []
            for q in ex.active_requests:
                if q.is_attention_dp_dummy:
                    continue  # dummies are torn down after a forward
                if q.is_gen and q.gen_done >= q.osl:
                    self.finished.append((q, r, self.clock.now))
                    continue
                keep.append(q)
            ex.active_requests = keep
        self.max_grown = max(
            [self.max_grown] + [abs(q.grown) for ex in self.ex for q in ex.active_requests]
        )
        return True

    def live(self):
        return sum(1 for ex in self.ex for r in ex.active_requests if not r.is_attention_dp_dummy)


def same_decision_every_iter(sim):
    return all(len({idle for _, idle in d}) == 1 for d in sim.decisions)


def run_until_done(sim, arrivals, max_iters=20000, wall_s=WATCHDOG_S):
    """arrivals: (t_offset_s, rank, Req); each is fed when the simulated clock passes it.

    An idle server jumps the clock to the next arrival and feeds every arrival due by
    then directly: ``(t0 + x) - t0 >= x`` is false for most ``x`` at ``t0 = 1000.0``
    (float rounding), so re-testing the clock after the jump never fed it and the loop
    spun without a step. Raises AssertionError when the loop runs longer than ``wall_s``
    seconds of wall clock (the watchdog), whatever the cause.
    """
    t0 = sim.clock.now
    pending = sorted(arrivals, key=lambda a: a[0])
    deadline = time.monotonic() + wall_s
    i = 0
    while (pending or sim.live()) and i < max_iters:
        if time.monotonic() > deadline:
            raise AssertionError(
                f"run_until_done: no end after {wall_s:.0f} s of wall clock (watchdog): {i} steps, "
                f"{len(pending)} arrivals pending, {sim.live()} live, simulated "
                f"{(sim.clock.now - t0) * 1e3:.3f} ms"
            )
        while pending and sim.clock.now - t0 >= pending[0][0]:
            _, r, q = pending.pop(0)
            sim.arrive(r, q)
        if not sim.live():
            due = pending[0][0]  # idle server: jump to the next arrival and feed it
            sim.clock.now = max(sim.clock.now, t0 + due)
            while pending and pending[0][0] <= due:
                _, r, q = pending.pop(0)
                sim.arrive(r, q)
            continue
        sim.step()
        i += 1
    return i < max_iters


def ctx_forwards(sim):
    return [f for f in sim.forwards if any(f["ctx_tokens"])]


# ==========================================================================
# Part A: the decision and the limits
# ==========================================================================


def row(n_ctx=0, tok=0, gen=0, sat=0, kv=0, waited=0, since=0, padb=0, cont=0):
    return [n_ctx, tok, gen, sat, kv, waited, since, padb, cont]


FULL = row(5, 8000)

DECISIONS = [
    ("no ctx anywhere (gen only)", [row(gen=32)] * 8, 0, (False, "no_ctx")),
    ("no ctx anywhere (idle)", [row()] * 8, 0, (False, "no_ctx")),
    ("all ranks full (8,000 each)", [FULL] * 8, 0, (False, "full")),
    ("all ranks full, gen present", [row(5, 8000, gen=3)] * 8, 3, (False, "full")),
    ("ctx-only, 1 req on 1 rank", [row(1, 1600)] + [row()] * 7, 0, (True, "hold")),
    ("ctx-only, 3/rank (4,800), first iter", [row(3, 4800)] * 8, 0, (True, "hold")),
    ("uneven: 7 ranks full, 1 rank empty", [FULL] * 7 + [row()], 5, (True, "hold")),
    ("uneven: 7 full, 1 at 6,400", [FULL] * 7 + [row(4, 6400)], 5, (True, "hold")),
    ("rank saturated by chunking counts full", [FULL] * 7 + [row(1, 8192, sat=1)], 1, (False, "full")),
    ("rank saturated by unscheduled pending", [row(2, 3200, sat=1)] + [FULL] * 7, 1, (False, "full")),
    ("timeout: iterations", [row(1, 1600)] + [row()] * 7, 1000, (False, "max_iters")),
    (
        "timeout: ms (max over ranks)",
        [row(1, 1600, waited=1990)] + [row(waited=2001)] + [row()] * 6,
        10,
        (False, "max_ms"),
    ),
    ("stall: no arrivals for 150 ms", [row(3, 4800, since=151)] * 8, 40, (False, "stall")),
    ("no stall yet at 149 ms", [row(3, 4800, since=149)] * 8, 40, (True, "hold")),
    (
        "stall uses max over ranks (skew)",
        [row(3, 4800, since=149)] * 7 + [row(3, 4800, since=150)],
        40,
        (False, "stall"),
    ),
    (
        "kv pressure on one rank releases",
        [row(1, 1600)] + [row(kv=1)] + [row()] * 6,
        3,
        (False, "kv_pressure"),
    ),
    ("mixed: gen on all ranks, ctx on one", [row(1, 1600, gen=32)] + [row(gen=32)] * 7, 0, (True, "hold")),
    ("dummy-only ranks count as not full", [row(5, 8000)] * 2 + [row()] * 2, 0, (True, "hold")),
    (
        "mixed: held 149 ms < max_wait_ms_mixed",
        [row(1, 1600, gen=4, waited=149)] + [row(gen=4)] * 7,
        30,
        (True, "hold"),
    ),
    (
        "mixed: held 150 ms -> max_ms_mixed",
        [row(1, 1600, gen=4, waited=150)] + [row(gen=4)] * 7,
        30,
        (False, "max_ms_mixed"),
    ),
    (
        "mixed bound uses max over ranks",
        [row(1, 1600, waited=10)] + [row(gen=1, waited=151)] + [row()] * 6,
        9,
        (False, "max_ms_mixed"),
    ),
    (
        "idle hold (no gen) is not cut by the mixed bound",
        [row(1, 1600, waited=500)] + [row()] * 7,
        90,
        (True, "hold"),
    ),
    (
        "pad_blocked + gen elsewhere -> release",
        [row(1, 1600, padb=1)] + [row(gen=8)] * 7,
        0,
        (False, "pad_blocked"),
    ),
    (
        "pad_blocked without gen anywhere -> idle hold continues",
        [row(1, 1600, padb=1)] + [row()] * 7,
        0,
        (True, "hold"),
    ),
    (
        "continuation chunk on one rank -> release",
        [row(1, 7424, cont=1)] + [row(1, 1600)] + [row()] * 6,
        0,
        (False, "continuation"),
    ),
]


@pytest.mark.parametrize("name, rows, wait_iters, want", DECISIONS, ids=[d[0] for d in DECISIONS])
def test_decide(name, rows, wait_iters, want):
    assert runtime.decide(rows, CFG, wait_iters) == want


def test_decide_with_the_mixed_bound_zero_never_holds_while_decoding():
    limits = dataclasses.replace(CFG, max_wait_ms_mixed=0.0)
    assert runtime.decide([row(1, 1600, gen=4)] + [row(gen=4)] * 7, limits, 0) == (
        False,
        "max_ms_mixed",
    )
    assert runtime.decide([row(1, 1600)] + [row()] * 7, limits, 0) == (True, "hold")


def test_decide_empty_rank_ms():
    rows7 = [row(5, 8000, since=40)] * 7 + [row(since=40)]
    assert runtime.decide(rows7, CFG, 5) == (True, "hold")  # off: an empty rank is not full
    assert runtime.decide(rows7, dataclasses.replace(CFG, empty_rank_ms=0.0), 5) == (
        False,
        "full_skip_empty",
    )
    assert runtime.decide(rows7, dataclasses.replace(CFG, empty_rank_ms=50.0), 5) == (True, "hold")
    rows50 = [row(5, 8000, since=50)] * 7 + [row(since=50)]
    assert runtime.decide(rows50, dataclasses.replace(CFG, empty_rank_ms=50.0), 5) == (
        False,
        "full_skip_empty",
    )
    below = [row(5, 8000)] * 2 + [row(1, 1600)] + [row()]
    assert runtime.decide(below, dataclasses.replace(CFG, empty_rank_ms=0.0), 5) == (True, "hold")


def test_decide_with_the_ms_limits_off_keeps_the_iteration_cap():
    limits = L(8000, 1000, 0.0, 0.0, 2.0, 0.0, None)
    assert runtime.decide([row(1, 1600, waited=10**6, since=10**6)] + [row()] * 7, limits, 999) == (
        True,
        "hold",
    )
    assert runtime.decide([row(1, 1600)] + [row()] * 7, limits, 1000) == (False, "max_iters")


def test_decide_is_pure():
    rows = [row(3, 4800, since=120, waited=300)] * 8
    assert len({runtime.decide(rows, CFG, 7) for _ in range(5)}) == 1


@pytest.mark.parametrize(
    "fields",
    [
        dict(min_tokens=0),
        dict(max_wait_iters=0),
        dict(max_wait_ms=-1.0),
        dict(stall_ms=-1.0),
        dict(idle_sleep_ms=-1.0),
        dict(max_wait_ms_mixed=-1.0),
        dict(empty_rank_ms=-1.0),
    ],
    ids=lambda f: next(iter(f)),
)
def test_limits_refuse_values_the_v1_parser_refused(fields):
    with pytest.raises(ValueError, match="admission limits"):
        dataclasses.replace(CFG, **fields)


def _v1_parse(spec):
    """The v1 overlay's MUSESPARK_DEP_ADP_CTX_WAIT parser (dep8_adp_ctx_batch v4,
    _dep8_adp_ctx_wait_parse), copied verbatim in its arithmetic: the reference the
    target's constants are checked against."""
    parts = [p.strip() for p in spec.strip().split(":")]
    vals = [float(p) if p else None for p in parts] + [None] * (7 - len(parts))
    for i, d in ((2, 1000.0), (3, 300.0), (4, 2.0), (5, vals[3] if vals[3] is not None else 300.0)):
        vals[i] = d if vals[i] is None else vals[i]
    empty_given = vals[6] is not None
    return (
        int(vals[0]),
        int(vals[1]),
        vals[2],
        vals[3],
        vals[4],
        vals[5],
        vals[6] if empty_given else -1.0,
    )


def test_the_dep8_limits_are_the_v1_r4c_recipe_value():
    """dep8v1s<k>_* arms set MUSESPARK_DEP_ADP_CTX_WAIT=7800:2000:1500:300:2:0 on the v1
    overlay; the v2 arms run these constants. Same policy on both sides of the A/B."""
    v1 = _v1_parse("7800:2000:1500:300:2:0")
    d = runtime.DEP8_ADMISSION
    empty = -1.0 if d.empty_rank_ms is None else d.empty_rank_ms
    assert v1 == (
        d.min_tokens,
        d.max_wait_iters,
        d.max_wait_ms,
        d.stall_ms,
        d.idle_sleep_ms,
        d.max_wait_ms_mixed,
        empty,
    )


def test_the_row_layout_is_the_v1_allgather_vector():
    assert runtime.ROW_FIELDS == (
        "n_ctx",
        "ctx_tokens",
        "n_gen",
        "saturated",
        "kv_pressure",
        "waited_ms",
        "since_arrival_ms",
        "pad_blocked",
        "continuation",
    )


# ==========================================================================
# Part B: the admission on simulated ranks
# ==========================================================================

WORLDS = pytest.mark.parametrize("world", [4, 8])


def _round1_step(toks):  # ms; fit to two round-1 Muse DEP8 context steps (138 / 568 ms)
    return 30.3 + 0.0672 * max(toks)


def _single_node_step(toks):  # ms; single-node-like (1,600 tokens 12 ms, 8,000 38 ms)
    return 6.0 + 0.004 * max(toks)


def _burst(world, gap_s=0.025, per=5):
    return [(i * gap_s, i % world, Req(1600)) for i in range(per * world)]


@WORLDS
def test_b1_staggered_burst_becomes_one_full_step_per_rank(world):
    log = CapLogger()
    on = Sim(CFG, log, world=world, step_ms=_round1_step)
    off = Sim(None, log, world=world, step_ms=_round1_step)
    n = 5 * world
    assert run_until_done(on, _burst(world)) and run_until_done(off, _burst(world))
    assert len(on.finished) == n == len(off.finished)
    f_on, f_off = ctx_forwards(on), ctx_forwards(off)
    assert len(f_on) == 1 and f_on[0]["ctx_tokens"] == [8000] * world, [f["ctx_tokens"] for f in f_on]
    assert len(f_off) > 1  # the engine's own behaviour: several ragged steps
    assert same_decision_every_iter(on)
    assert not [f for f in on.forwards if not any(f["ctx_tokens"]) and not any(f["gen"])]
    assert any("reason=full" in m for m in log.releases())
    # B9: the pad-dummy lifecycle and the router-parity latch
    assert not any(idle and any(sizes) for sizes, idle, _ in on.batches)
    assert not any(all(sizes) and any(both) for sizes, idle, both in on.batches)
    assert on.max_grown == 0
    assert on.held_unlatched == 0
    assert all(q.cached_tokens == q.prefix for q, _, _ in on.finished)
    assert not any(all(sizes) and any(both) for sizes, idle, both in off.batches)
    assert on.hold().held_iters > 0


@WORLDS
def test_b2_uneven_split_releases_after_the_last_arrival(world):
    log = CapLogger()
    n = 5 * world
    order = (
        [0] * 6 + [1] * 5 + [2] * 5 + [3] * 4
        if world == 4
        else [i % world for i in range(n - 1)] + [0]
    )
    order = [order[i] for i in sorted(range(len(order)), key=lambda i: (i % 6, i))]
    s = Sim(CFG, log, world=world, step_ms=_round1_step)
    arrivals = [(i * 0.025, r, Req(1600)) for i, r in enumerate(order)]
    run_until_done(s, arrivals)
    f = ctx_forwards(s)
    rel = log.releases()[-3:]
    assert f and f[0]["t"] - 1000.0 >= arrivals[-1][0] - 1e-9
    assert any(("reason=stall" in m) or ("reason=full" in m) for m in rel)
    assert len(s.finished) == len(arrivals) and same_decision_every_iter(s)
    assert not any(idle and any(sz) for sz, idle, _ in s.batches)
    assert not any(all(sz) and any(b) for sz, idle, b in s.batches)
    assert s.max_grown == 0
    if len(f) > 1:  # the leftover chunk runs without a new stall wait
        gap = (f[1]["t"] - (f[0]["t"] + _round1_step(f[0]["ctx_tokens"]) * 1e-3)) * 1e3
        assert gap < 5.0, gap


@WORLDS
def test_b3_generation_is_never_held(world):
    log = CapLogger()
    s = Sim(CFG, log, world=world, step_ms=_round1_step)
    for r in range(world):
        for _ in range(8):
            q = Req(1, gen=True, osl=60)
            q.gen_done = 1
            s.arrive(r, q)
    run_until_done(s, [(0.010, 1, Req(1600))])
    assert len(s.forwards) == s.iters  # every schedule ran a forward
    assert len(ctx_forwards(s)) == 1
    assert any(k in log.releases()[-1] for k in ("reason=max_ms_mixed", "reason=stall"))
    assert len(s.finished) == world * 8 + 1


@WORLDS
def test_b4_empty_ranks_run_with_pad_dummies(world):
    s = Sim(CFG, CapLogger(), world=world, step_ms=_round1_step)
    run_until_done(s, [(0.0, 0, Req(1600)), (0.02, 1, Req(1600))])
    f = ctx_forwards(s)
    assert len(f) == 1 and f[0]["ctx_tokens"][:2] == [1600, 1600]
    assert all(f[0]["dummies"][r] >= 1 for r in range(2, world))


@WORLDS
def test_b5_iteration_and_ms_caps(world):
    log = CapLogger()
    s = Sim(L(8000, 25, 0.0, 0.0, 2.0, 0.0, None), log, world=world, step_ms=_round1_step)
    run_until_done(s, [(0.0, 0, Req(1600))])
    rel = log.releases()[-1]
    assert "reason=max_iters" in rel and "held_iters=25" in rel, rel
    s = Sim(L(8000, 10**6, 100.0, 0.0, 2.0, 0.0, None), log, world=world, step_ms=_round1_step)
    run_until_done(s, [(0.0, 0, Req(1600))])
    rel = log.releases()[-1]
    held_ms = int(rel.split("held_ms=")[1].split()[0])
    assert "reason=max_ms" in rel and 100 <= held_ms <= 106, rel


@WORLDS
def test_b6_a_chunked_prefill_runs_back_to_back(world):
    s = Sim(CFG, CapLogger(), world=world, step_ms=_round1_step)
    arrivals = [(0.0, 0, Req(20000, prefix=0))] + [
        (0.01 * (i + 1), 1 + i % (world - 1), Req(1600)) for i in range(3 * (world - 1))
    ]
    run_until_done(s, arrivals)
    f = ctx_forwards(s)
    assert len(s.finished) == len(arrivals) and f[0]["ctx_tokens"][0] == 8192
    assert same_decision_every_iter(s)
    gaps = [(b["t"] - (a["t"] + _round1_step(a["ctx_tokens"]) * 1e-3)) * 1e3 for a, b in zip(f, f[1:])]
    assert gaps and max(gaps) < 5.0, gaps


def _one_schedule(world, limits, log, ctx_of, paused_on=(), v2=True):
    """One admit on every rank, in threads; returns each rank's admitted context and the
    executors."""
    clock = FakeClock()
    shared = {"buf": [None] * world, "barrier": threading.Barrier(world, timeout=WATCHDOG_S)}
    exs = [StubExecutor(FakeDist(world, r, shared)) for r in range(world)]
    adms = [make_admission(limits, clock, r, log) for r in range(world)]
    for ex in exs:
        ex._is_kv_manager_v2 = v2
    out = [None] * world

    def run(r):
        so = SchedOut([], paused=[object()] if r in paused_on else [])
        out[r] = adms[r].admit(exs[r], ctx_of(r, exs[r]), so)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out, exs, adms


@WORLDS
def test_b7_kv_pressure_on_one_rank_releases(world):
    q0 = Req(1600)
    q0.context_chunk_size = 1600

    def ctx_of(r, ex):
        if r == 0:
            ex.active_requests = [q0]
            return [q0]
        return []

    out, _, _ = _one_schedule(world, CFG, CapLogger(), ctx_of, paused_on=(2,))
    assert out[0] == [q0]


@pytest.mark.parametrize(
    "attribute, value, why",
    [
        ("enable_attention_dp", False, "attention DP is off"),
        ("is_encoder_decoder", True, "encoder-decoder"),
        ("kv_cache_transceiver", object(), "disaggregated serving"),
        ("pp_size", 2, "pp_size > 1"),
    ],
)
def test_b8_inactive_executors_pass_through_without_a_collective(attribute, value, why):
    log = CapLogger()
    ex = StubExecutor(NoCollective(8, 0, None))
    if attribute == "pp_size":
        ex.dist.pp_size = value
    else:
        setattr(ex, attribute, value)
    adm = runtime.AdpContextAdmission(CFG, clock=lambda: 0.0, sleep=lambda s: None, log=log)
    q = Req(1600)
    assert adm.admit(ex, [q], SchedOut([])) == [q]
    assert adm.admit(ex, [q], SchedOut([])) == [q]
    assert not adm.idle_hold(ex)
    lines = [m for lvl, m in log.lines if lvl == "W" and "inactive on this executor" in m]
    assert len(lines) == 1 and why in lines[0], log.lines


def test_b8_warmup_passes_through_without_a_collective():
    log = CapLogger()
    ex = StubExecutor(NoCollective(8, 0, None))
    ex.is_warmup = True
    adm = runtime.AdpContextAdmission(CFG, clock=lambda: 0.0, sleep=lambda s: None, log=log)
    q = Req(1600)
    assert adm.admit(ex, [q], SchedOut([])) == [q]


def test_b8_armed_is_logged_once_per_executor():
    """The KV-estimation executor and the serving executor share one model, hence one
    admission: each executor gets its own hold state and its own "armed" line."""
    log = CapLogger()
    adm = runtime.AdpContextAdmission(
        runtime.DEP8_ADMISSION, clock=lambda: 0.0, sleep=lambda s: None, log=log
    )
    first, second = StubExecutor(NoCollective(8, 0, None)), StubExecutor(NoCollective(8, 0, None))
    for ex in (first, second):
        ex.is_warmup = True
        for _ in range(3):
            adm.admit(ex, [], SchedOut([]))
    armed = [m for lvl, m in log.lines if "armed on this executor" in m]
    assert len(armed) == 2
    assert "min_tokens=7800 max_wait_iters=2000 max_wait_ms=1500 stall_ms=300" in armed[0]
    assert "max_wait_ms_mixed=0 empty_rank_ms=off" in armed[0]
    assert adm.hold_state(first) is not adm.hold_state(second)


@WORLDS
def test_b10_a_pad_refusal_during_a_mixed_hold_releases(world):
    log = CapLogger()
    # mixed bound 1,500 ms: only pad_blocked can end the hold early
    s = Sim(L(8000, 2000, 1500.0, 150.0, 2.0, 1500.0, None), log, world=world, step_ms=_single_node_step)
    q = Req(1, gen=True, osl=200)
    q.gen_done = 1
    s.arrive(0, q)
    for ex in s.ex[1:]:
        ex.max_num_active_requests = 2
    first = [(0.010, r, Req(1600)) for r in range(1, world)]
    second = [(0.100, r, Req(1600)) for r in range(1, world)]
    run_until_done(s, first + second)
    assert s.gen_vetoed == 0 and len(s.forwards) == s.iters
    assert any("reason=pad_blocked" in m for m in log.releases())
    w1 = [(q.t_first_fwd - q.t_arrive) * 1e3 for _, _, q in first]
    w2 = [(q.t_first_fwd - q.t_arrive) * 1e3 for _, _, q in second]
    assert max(w1) < 100.0 and max(w2) < 15.0, (w1, w2)


@WORLDS
@pytest.mark.parametrize("mixed", [150.0, 0.0])
def test_b11_context_trickling_in_during_decode_waits_at_most_the_mixed_bound(world, mixed):
    log = CapLogger()
    s = Sim(L(8000, 2000, 1500.0, 150.0, 2.0, mixed, None), log, world=world, step_ms=_single_node_step)
    for r in range(world):
        for _ in range(16 // world if world <= 16 else 1):
            q = Req(1, gen=True, osl=400)
            q.gen_done = 1
            s.arrive(r, q)
    arrivals = [(1.0 + 0.06 * i, i % world, Req(1600, prefix=0, osl=4)) for i in range(24)]
    run_until_done(s, arrivals)
    waits = sorted((q.t_first_fwd - q.t_arrive) * 1e3 for q, _, _ in s.finished if q.osl == 4)
    bound = mixed + 2 * _single_node_step([8000])
    assert len(waits) == 24 and waits[-1] <= bound, (waits, bound)
    assert s.gen_vetoed == 0


@pytest.mark.parametrize("v2", [True, False], ids=["kv-v2", "kv-v1"])
def test_b12_the_cached_tokens_latch_is_v2_only(v2):
    world = 4
    q0 = Req(1600)
    q0.context_chunk_size = 1600

    def ctx_of(r, ex):
        if r == 0:
            ex.active_requests = [q0]
            return [q0]
        return []

    out, _, _ = _one_schedule(world, CFG, CapLogger(), ctx_of, v2=v2)
    assert out[0] == []  # held
    if v2:
        assert q0._cached_set and q0.cached_tokens == q0.context_current_position
    else:
        assert not q0._cached_set


@WORLDS
@pytest.mark.parametrize(
    "empty_ms, reason, lo, hi",
    [(None, "stall", 400, 410), (0.0, "full_skip_empty", 0, 5), (100.0, "full_skip_empty", 100, 105)],
    ids=["off", "0", "100"],
)
def test_b13_ranks_without_context(world, empty_ms, reason, lo, hi):
    log = CapLogger()
    s = Sim(L(8000, 10**6, 5000.0, 400.0, 2.0, 400.0, empty_ms), log, world=world, step_ms=_single_node_step)
    n = 5 * (world - 1)
    arrivals = [(i * 0.025, i % (world - 1), Req(1600)) for i in range(n)]
    run_until_done(s, arrivals)
    f = ctx_forwards(s)
    rel = log.releases()[-1]
    dt = (f[0]["t"] - 1000.0) * 1e3 - arrivals[-1][0] * 1e3
    assert f"reason={reason}" in rel and lo <= dt <= hi, (dt, rel)
    assert f[0]["ctx_tokens"][: world - 1] == [8000] * (world - 1)


@WORLDS
def test_b14_the_release_line_reports_the_arrival_gaps(world):
    log = CapLogger()
    s = Sim(L(8000, 10**6, 5000.0, 300.0, 2.0, 300.0, None), log, world=world, step_ms=_single_node_step)
    t, arrivals = 0.0, []
    for i, g in enumerate([0.0, 0.010, 0.030, 0.050, 0.120, 0.020]):
        t += g
        arrivals.append((t, i % world, Req(1600)))
    run_until_done(s, arrivals)
    rel = log.releases()[-1]
    kv = dict(x.split("=", 1) for x in rel.split() if "=" in x and "[" not in x)
    assert kv["arrival_gaps_in_hold"] == "5", rel
    assert 118 <= int(kv["max_arrival_gap_ms"]) <= 123, rel
    assert 27 <= int(kv["arrival_gap_ms_p50"]) <= 33, rel
    assert 118 <= int(kv["arrival_gap_ms_p90"]) <= 123, rel


@WORLDS
def test_b15_the_last_chunk_of_a_chunked_prefill_is_not_held(world):
    s = Sim(L(8000, 2000, 2000.0, 150.0, 2.0, 150.0, None), CapLogger(), world=world, step_ms=_single_node_step)
    arrivals = [(0.0, 0, Req(32000, prefix=0))] + [
        (0.0, r, Req(1600)) for r in range(1, world) for _ in range(5)
    ]
    arrivals += [(0.03 * (i + 1), 1 + i % (world - 1), Req(1600)) for i in range(12)]
    run_until_done(s, arrivals)
    f0 = [x for x in s.forwards if x["ctx_tokens"][0] > 0]
    gaps = [(b["t"] - (a["t"] + _single_node_step(a["ctx_tokens"]) * 1e-3)) * 1e3 for a, b in zip(f0, f0[1:])]
    assert [x["ctx_tokens"][0] for x in f0] == [8192, 8192, 8192, 7424] and max(gaps) < 5.0, gaps


def test_the_dep8_limits_run_an_r4c_burst_as_one_full_step():
    """The served limits on the burst the r4c arms send (5 x 1,600 per rank, 8 ranks)."""
    log = CapLogger()
    s = Sim(runtime.DEP8_ADMISSION, log, world=8, step_ms=_round1_step)
    assert run_until_done(s, _burst(8))
    f = ctx_forwards(s)
    assert len(f) == 1 and f[0]["ctx_tokens"] == [8000] * 8
    assert any("reason=full" in m for m in log.releases())


#: First-arrival offsets (s) on an idle server: the first three do not survive
#: ``(t0 + x) - t0`` at t0 = 1000.0 (the harness spun on them before the fix), the last
#: two do.
IDLE_JUMP_OFFSETS = ((0.010, True), (0.025, True), (0.3, True), (0.1, False), (1.7, False))


@pytest.mark.parametrize("offset_s, rounds_below", IDLE_JUMP_OFFSETS)
def test_the_harness_feeds_an_arrival_an_idle_jump_rounds_below(offset_s, rounds_below):
    """The harness itself: a first arrival on an idle server is fed at its offset and
    served, whether or not the offset survives ``(t0 + x) - t0``."""
    s = Sim(CFG, CapLogger(), world=4, step_ms=_single_node_step)
    t0 = s.clock.now
    assert ((t0 + offset_s) - t0 < offset_s) is rounds_below
    q = Req(1600)
    assert run_until_done(s, [(offset_s, 1, q)], wall_s=30.0)
    assert [(x is q, rank) for x, rank, _ in s.finished] == [(True, 1)]
    assert q.t_arrive == t0 + offset_s and q.t_first_fwd >= q.t_arrive


def test_the_watchdog_fails_a_harness_that_makes_no_progress():
    class Stuck(Sim):
        def live(self):  # never empties, and step never runs out of iterations
            return 1

        def step(self):
            time.sleep(0.01)
            return False

    s = Stuck(CFG, CapLogger(), world=4)
    with pytest.raises(AssertionError, match="watchdog"):
        run_until_done(s, [], max_iters=10**9, wall_s=0.2)


# ==========================================================================
# The composition: fast path, installer, preconditions
# ==========================================================================


def test_the_composition_serves_the_admission_as_an_executor_hook():
    assert "adp_context_admission" in modeling.DEP8_PATHS
    assert dispatch._BY_NAME["adp_context_admission"].hook == "executor"
    hooks = runtime.make_runtime_hooks(object(), dispatch.plan_of("adp_context_admission"))
    assert isinstance(hooks, runtime_hooks.RuntimeHooks)
    assert isinstance(hooks.context_admission, runtime.AdpContextAdmission)
    assert hooks.context_admission.limits is runtime.DEP8_ADMISSION
    assert hooks.step_input_stager is None and hooks.sampler_store_writer is None
    assert runtime.make_runtime_hooks(object(), dispatch.NO_PATHS) is None


def test_the_admission_implements_the_engine_protocol():
    protocol = {
        name
        for name, value in vars(runtime_hooks.ContextAdmission).items()
        if callable(value) and not name.startswith("_")
    }
    for name in protocol:
        assert callable(getattr(runtime.AdpContextAdmission, name, None)), name


def test_the_admission_preconditions():
    needed = [p for p in dispatch.PRECONDITIONS if "adp_context_admission" in p.needed_by]
    assert set(needed) == {dispatch.KV_CACHE_MANAGER_V2, dispatch.CONTEXT_ADMISSION_HOOK}
    assert dispatch.KV_CACHE_MANAGER_V2.holds(None, SimpleNamespace())
    assert dispatch.CONTEXT_ADMISSION_HOOK.holds(None, SimpleNamespace())


class _EightRanks:
    def tp_allgather(self, obj, small_payload=False):
        return [obj] * 8


def _served(monkeypatch):
    monkeypatch.setattr(dispatch.Distributed, "get", staticmethod(lambda mapping: _EightRanks()))
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    monkeypatch.setenv("MUSESPARK_OPEN_SM107_FUSED_KERNELS", "1")
    monkeypatch.delenv("MUSESPARK_OPEN_FUSED_RESIDUAL", raising=False)
    monkeypatch.delenv("MUSESPARK_OPEN_FUSED_PREATTN", raising=False)
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.trtllm_nvfp4 import TrtllmTrtllmGenNvfp4Impl

    layer = SimpleNamespace(
        feed_forward=SimpleNamespace(
            experts=SimpleNamespace(
                comm=object.__new__(NVLinkOneSided),
                backend=object.__new__(TrtllmTrtllmGenNvfp4Impl),
                layer_load_balancer=None,
            )
        )
    )
    config = SimpleNamespace(
        mapping=Mapping(
            world_size=8,
            tp_size=8,
            moe_ep_size=8,
            moe_tp_size=1,
            enable_attention_dp=True,
            gpus_per_node=4,
        ),
        spec_config=None,
        quant_config=SimpleNamespace(quant_algo=QuantAlgo.NVFP4, kv_cache_quant_algo="FP8"),
        attn_backend="TRTLLM",
        pretrained_config=SimpleNamespace(vocab_size=202048, tie_word_embeddings=False),
    )
    # The preconditions of the composition's other fast paths that ask the device's
    # libraries hold here (they are tested in the dispatch test).
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        attention,
        comm,
        head,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
        route as ctx_route,
    )

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        global_decode_dielocal,
        kv_slot_colocate,
    )

    monkeypatch.setattr(head, "jit_toolchain_available", lambda: True)
    monkeypatch.setattr(head, "mnnvl_available", lambda: True)
    monkeypatch.setattr(comm, "jit_toolchain_available", lambda: True)
    monkeypatch.setattr(comm, "mnnvl_available", lambda: True)
    monkeypatch.setattr(attention, "builtin_prep_kernel_mismatch", lambda: None)
    monkeypatch.setattr(attention, "cute_dsl_available", lambda: True)
    monkeypatch.setattr(ctx_route, "engine_entries_missing", lambda: None)
    monkeypatch.setattr(kv_slot_colocate, "engine_reads_k_page_offset", lambda: True)
    monkeypatch.setattr(global_decode_dielocal, "jit_toolchain_available", lambda: True)
    return SimpleNamespace(layers=[layer] * 62), config


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_an_engine_without_the_hook_is_refused_under_every_mode(monkeypatch, mode):
    """Without the delivered engine files (an image RuntimeHooks without the field), the
    composition is refused naming the hook, instead of failing at RuntimeHooks(**fields)."""
    text_model, config = _served(monkeypatch)
    plan = dispatch.compose(text_model, config, mode, modeling.TARGET_PATHS, (10, 7), 32)
    assert plan.paths == modeling.DEP8_PATHS

    @dataclasses.dataclass(frozen=True)
    class ImageRuntimeHooks:
        step_input_stager: object = None
        sampler_store_writer: object = None

    monkeypatch.setattr(runtime_hooks, "RuntimeHooks", ImageRuntimeHooks)
    with pytest.raises(ValueError, match="context-admission hook"):
        dispatch.compose(text_model, config, mode, modeling.TARGET_PATHS, (10, 7), 32)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_an_executor_that_does_not_read_the_hooks_is_refused_under_every_mode(monkeypatch, mode):
    """The delivered runtime_hooks.py with the image's py_executor.py (which never imports
    runtime_hooks_of, so no executor would call the admission): refused, naming the hook."""
    text_model, config = _served(monkeypatch)
    assert dispatch.CONTEXT_ADMISSION_HOOK.holds(None, config)
    monkeypatch.delattr(py_executor, "runtime_hooks_of")
    assert not dispatch.CONTEXT_ADMISSION_HOOK.holds(None, config)
    with pytest.raises(ValueError, match="context-admission hook"):
        dispatch.compose(text_model, config, mode, modeling.TARGET_PATHS, (10, 7), 32)


@pytest.mark.parametrize(
    "method, call", dispatch._EXECUTOR_HOOK_SITES, ids=[m for m, _ in dispatch._EXECUTOR_HOOK_SITES]
)
def test_an_executor_without_a_hook_site_is_refused(monkeypatch, method, call):
    """Each executor method that reads or calls the admission, replaced by one that does not."""
    assert dispatch.CONTEXT_ADMISSION_HOOK.holds(None, None)
    assert call in inspect.getsource(getattr(PyExecutor, method))

    def stand_in(self, *args, **kwargs):  # the method without the admission
        return None

    monkeypatch.setattr(PyExecutor, method, stand_in)
    assert not dispatch.CONTEXT_ADMISSION_HOOK.holds(None, None)


def _executor_admission(model_engine, enable_attention_dp=True):
    """``PyExecutor.__init__``'s own expression for ``self._context_admission`` (parsed out
    of its source, not a copy), evaluated in the executor module on ``model_engine``."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(PyExecutor.__init__)))
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Attribute)
            and t.attr == "_context_admission"
            and isinstance(t.value, ast.Name)
            and t.value.id == "self"
            for t in node.targets
        )
    ]
    assert len(values) == 1, "PyExecutor.__init__ assigns self._context_admission once"
    code = compile(ast.Expression(values[0]), "<PyExecutor.__init__>", "eval")
    me = SimpleNamespace(enable_attention_dp=enable_attention_dp)
    return eval(code, vars(py_executor), {"self": me, "model_engine": model_engine})


def test_the_executor_reads_the_admission_off_the_shell_it_runs():
    """The shell's ``runtime_hooks`` property -> ``runtime_hooks_of`` -> the executor's read
    (CPU; jobs/smoke_s0b.py builds the real tiny model with a composed plan)."""
    shell = object.__new__(modeling.ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8)
    assert shell.runtime_hooks is None  # the class default: no executor hook
    assert _executor_admission(SimpleNamespace(model=shell)) is None
    hooks = runtime.make_runtime_hooks(shell, dispatch.plan_of("adp_context_admission"))
    shell.__dict__["_runtime_hooks"] = hooks
    assert runtime_hooks.runtime_hooks_of(shell) is hooks
    admission = _executor_admission(SimpleNamespace(model=shell))
    assert isinstance(admission, runtime.AdpContextAdmission) and admission is hooks.context_admission
    assert _executor_admission(SimpleNamespace(model=shell), enable_attention_dp=False) is None
    assert _executor_admission(SimpleNamespace()) is None  # an engine without a model
