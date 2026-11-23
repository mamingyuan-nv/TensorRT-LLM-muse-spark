# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host phase timing of the overlap executor loop (diagnostic, default off).

Why: under attention DP every MoE layer is a lockstep barrier, so one rank that launches its decode CUDA graph after its
GPU went idle delays all ranks (trace C8f 1996540 gen rank 0: 1.1 ms/step of layer-0 dispatch wait plus 0.8 ms/step of
own step-start idle; one host iteration took 63 ms against a 52 ms GPU step). The torch profiler sees 16 steps of one
rank; this module measures every iteration of every rank for the whole run at a few microseconds per iteration.

What it measures, per rank and iteration ``i``:

* the host time of each loop phase (``PHASES``), from ``mark`` calls the loop makes;
* ``crit``: the host critical window, from the moment the wait for the previous GPU step returned (``note_wait_done``)
  to the return of the next forward launch (``note_launch``). In the overlap loop the GPU runs step ``i`` while the host
  works through this window, so a window longer than the GPU step makes the GPU idle;
* ``gap``: the GPU time between the end of one step's sampling and the start of the next step's input preparation,
  from two CUDA events (``GpuGapProbe``); read lazily, never synchronizing. Non-zero gap = the GPU waited for this host;
* whether the scheduled generation batch changed (requests joined or left), and the host collectives' count and time
  per phase when ``CollectiveTimer`` wraps the executor's ``dist`` (``TLLM_HOST_COLLECTIVE_TIMING=1``).

Output (INFO, rank-local, no collective): one summary line every ``window`` iterations and one detail line for every
iteration whose critical window exceeds ``slow_ms`` (rate limited). Iteration ids are the executor's ``iter_counter``,
the same on every rank of an attention-DP group, so the 16 ranks' lines join on ``it=``.

Environment (read once at executor construction):

* ``TLLM_HOST_PHASE_TIMING=<window>``: iterations per summary line (0 or unset: off; this module costs nothing then).
* ``TLLM_HOST_PHASE_SLOW_MS=<ms>``: detail threshold for the critical window (default 30).
* ``TLLM_HOST_PHASE_SLOW_MAX=<n>``: detail lines per summary window at most (default 20); each summary line
  says how many it logged and dropped, and the worst critical window among the dropped.
* ``TLLM_HOST_PHASE_GPU_GAP=0``: skip the CUDA events (default on when the timer is on).

Sub-timers and thread CPU (also only with the timer on): the loop wraps named pieces of its phases in ``sub(name)``
(one executor hook each: the KV connector's and the unified KV pool's per-step work), and the summary line adds each
one's mean / max ms per step and calls per step; and, read once per summary window from ``/proc/self/task``, the CPU
this process's threads used over the window by thread name (trailing numbers dropped: one group per kind of thread),
in ms per wall second -- the threads that compete with the executor's thread for the GIL show up there.

No numeric or scheduling change: the loop's statements and their order are unchanged; the timer only reads clocks,
records two CUDA events per iteration on the current stream (outside graph capture) and, before ``_update_requests``,
waits on the previous step's sampler event that ``_update_requests`` waits on anyway.
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

ENV_WINDOW = "TLLM_HOST_PHASE_TIMING"
ENV_SLOW_MS = "TLLM_HOST_PHASE_SLOW_MS"
ENV_SLOW_MAX = "TLLM_HOST_PHASE_SLOW_MAX"
ENV_GPU_GAP = "TLLM_HOST_PHASE_GPU_GAP"
ENV_COLLECTIVES = "TLLM_HOST_COLLECTIVE_TIMING"

DEFAULT_SLOW_MS = 30.0
DEFAULT_SLOW_MAX = 20

#: Loop phases in loop order. ``mark(p)`` charges the time since the previous mark (or ``begin``) to ``p``.
PHASES: Tuple[str, ...] = (
    "head",  # loop top: governor, pool rebalance, error vote, L1 presave, parked loads, input-copy wait
    "schedule",  # _prepare_and_schedule_batch: fetch + ADP placement, transfers, scheduler
    "can_queue",  # forward verdict (ADP allgather)
    "resources",  # prepare_resources, KV connector, second verdict, dummy finalize
    "pre_forward",  # first-token responses, speculative-decoding prep
    "forward",  # _forward_step: input preparation + CUDA graph launch
    "wait",  # waiting for the previous GPU step's sampler event
    "update",  # _update_requests of the previous batch + KV sends
    "mid",  # first-token emission, transfer-response flush, draft cleanup, pause
    "sample",  # _sample_async + request state update
    "process_prev",  # _process_previous_batch (responses, terminations)
    "tail",  # timeouts, iter stats flush, batch state, connector termination
)
_PHASE_INDEX = {p: i for i, p in enumerate(PHASES)}
#: Phases of the critical window: those after the wait in iteration i, then those up to the launch in iteration i + 1.
CRIT_TAIL_PHASES: Tuple[str, ...] = ("update", "mid", "sample", "process_prev", "tail")
CRIT_HEAD_PHASES: Tuple[str, ...] = ("head", "schedule", "can_queue", "resources", "pre_forward", "forward")


def _env_int(environ, name: str, default: int) -> int:
    raw = (environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(environ, name: str, default: float) -> float:
    raw = (environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _pct(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list (0 for an empty one)."""
    if not sorted_values:
        return 0.0
    k = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[k]


@dataclass
class IterRecord:
    """One iteration's host timing (seconds) and facts."""

    it: int
    phases: List[float] = field(default_factory=lambda: [0.0] * len(PHASES))
    coll_calls: List[int] = field(default_factory=lambda: [0] * len(PHASES))
    coll_time: List[float] = field(default_factory=lambda: [0.0] * len(PHASES))
    crit: Optional[float] = None  # critical window ending at this iteration's launch
    launched: bool = False
    batch: int = -1
    joined: int = 0
    left: int = 0
    gap: Optional[float] = None  # GPU gap before this iteration's step (filled lazily)
    stall: Optional[str] = None  # stack samples of the critical window (host_stall_sampler), if any


class GpuGapProbe:
    """GPU idle time at each step start, from two events per iteration, read without synchronizing.

    ``record_end(it)`` after the step's sampling launch, ``record_start(it)`` right before the next step's
    ``_forward_step``; the gap of step ``it`` = elapsed(end of the previous step, start of ``it``). Pairs are read with
    ``query`` only (``poll``); an unread pair is dropped after ``depth`` iterations. ``event_factory`` makes a
    timing-enabled event with ``record()``, ``query()`` and ``elapsed_time(other)`` (ms): ``torch.cuda.Event`` in
    serving, a fake in the unit tests.
    """

    def __init__(self, event_factory: Callable[[], Any], depth: int = 8,
                 capturing: Optional[Callable[[], bool]] = None) -> None:
        self._factory = event_factory
        self._depth = max(int(depth), 2)
        self._capturing = capturing
        self._last_end: Optional[Any] = None
        self._pending: Deque[Tuple[int, Any, Any]] = deque()
        self._free: List[Any] = []

    def _event(self) -> Any:
        return self._free.pop() if self._free else self._factory()

    def _is_capturing(self) -> bool:
        return bool(self._capturing()) if self._capturing is not None else False

    def record_start(self, it: int) -> None:
        if self._is_capturing():
            return
        start = self._event()
        start.record()
        if self._last_end is not None:
            self._pending.append((it, self._last_end, start))
            self._last_end = None
            while len(self._pending) > self._depth:
                _, e, s = self._pending.popleft()
                self._free.extend((e, s))
        else:
            self._free.append(start)

    def record_end(self) -> None:
        if self._is_capturing():
            return
        if self._last_end is not None:
            self._free.append(self._last_end)
        end = self._event()
        end.record()
        self._last_end = end

    def poll(self) -> List[Tuple[int, float]]:
        """``(iteration, gap seconds)`` of every pair whose events both completed, oldest first."""
        out: List[Tuple[int, float]] = []
        while self._pending:
            it, end, start = self._pending[0]
            if not (end.query() and start.query()):
                break
            self._pending.popleft()
            out.append((it, max(float(end.elapsed_time(start)), 0.0) / 1e3))
            self._free.extend((end, start))
        return out


class HostPhaseTimer:
    """Per-iteration phase timing, critical window, GPU gap and summaries (see the module docstring)."""

    def __init__(self, window: int, slow_ms: float = DEFAULT_SLOW_MS, slow_max: int = DEFAULT_SLOW_MAX,
                 rank: int = 0, clock: Callable[[], float] = time.perf_counter,
                 log: Optional[Callable[[str], None]] = None, gap_probe: Optional[GpuGapProbe] = None) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = int(window)
        self.slow_s = float(slow_ms) / 1e3
        self.slow_max = int(slow_max)
        self.rank = int(rank)
        self._clock = clock
        self._log = log if log is not None else _default_log
        self.gap_probe = gap_probe
        #: Optional ``host_stall_sampler.StallSampler`` (TLLM_HOST_STALL_SAMPLE_MS): armed over the critical window.
        self.stall_sampler: Any = None
        self.format_stall: Optional[Callable[..., str]] = None
        self._cur: Optional[IterRecord] = None
        self._prev: Optional[IterRecord] = None
        self._last_mark = 0.0
        self._phase_for_coll = 0
        self._wait_done_at: Optional[float] = None
        self._prev_batch_ids: Optional[frozenset] = None
        self._records: Dict[int, IterRecord] = {}
        self._window_records: List[IterRecord] = []
        self._slow_logged = 0
        #: Detail lines the per-window cap (slow_max) held back, and the worst critical window among them: a
        #: readout knows from the summary line whether a window it judges could have gone unlogged.
        self._slow_dropped = 0
        self._slow_dropped_max = 0.0
        self._late_gaps: List[float] = []
        #: ``sub`` timings of the current window: name -> [seconds, calls, max seconds of one call].
        self._subs: Dict[str, List[float]] = {}
        #: Thread CPU at the start of the window (``_thread_cpu_line``): (wall time, {tid: (name, CPU seconds)}).
        self._cpu0: Optional[Tuple[float, Dict[int, Tuple[str, float]]]] = None

    def sub(self, name: str) -> "_SubTimer":
        """Time a named piece of a phase: ``with timer.sub("start_batch"): ...``; summed per summary window."""
        return _SubTimer(self, name)

    def note_sub(self, name: str, seconds: float) -> None:
        if self._cur is None:
            return  # outside an iteration (warm-up forwards, between end and the next begin): not a phase's
        entry = self._subs.get(name)
        if entry is None:
            self._subs[name] = [seconds, 1, seconds]
        else:
            entry[0] += seconds
            entry[1] += 1
            if seconds > entry[2]:
                entry[2] = seconds

    # ------------------------------------------------------------------ loop hooks
    def begin(self, it: int) -> None:
        self._cur = IterRecord(it=int(it))
        self._last_mark = self._clock()
        self._phase_for_coll = 0

    def mark(self, phase: str) -> None:
        """Charge the time since the previous mark to ``phase``; later collectives count to the next phase."""
        cur = self._cur
        if cur is None:
            return
        now = self._clock()
        idx = _PHASE_INDEX[phase]
        cur.phases[idx] += now - self._last_mark
        self._last_mark = now
        self._phase_for_coll = min(idx + 1, len(PHASES) - 1)

    def note_collective(self, seconds: float) -> None:
        cur = self._cur
        if cur is None:
            return
        cur.coll_calls[self._phase_for_coll] += 1
        cur.coll_time[self._phase_for_coll] += seconds

    def note_batch(self, request_ids) -> None:
        """The scheduled generation batch of this iteration (request ids); joined / left vs the previous one."""
        cur = self._cur
        if cur is None:
            return
        ids = frozenset(request_ids)
        cur.batch = len(ids)
        if self._prev_batch_ids is not None:
            cur.joined = len(ids - self._prev_batch_ids)
            cur.left = len(self._prev_batch_ids - ids)
        self._prev_batch_ids = ids

    def note_launch(self) -> None:
        """Right after ``_forward_step`` returned: closes the critical window opened by the previous wait."""
        cur = self._cur
        if cur is None:
            return
        cur.launched = True
        if self._wait_done_at is not None:
            cur.crit = self._clock() - self._wait_done_at
            self._wait_done_at = None
        sampler = self.stall_sampler
        if sampler is not None:
            samples, open_s = sampler.disarm()
            if samples and self.format_stall is not None:
                cur.stall = self.format_stall(samples, open_s, sampler.interval_s, sampler.threshold_s)

    def note_wait_done(self) -> None:
        self._wait_done_at = self._clock()
        if self.stall_sampler is not None:
            self.stall_sampler.arm()

    def end(self) -> None:
        cur = self._cur
        if cur is None:
            return
        self._cur = None
        self._records[cur.it] = cur
        if self.gap_probe is not None:
            for it, gap in self.gap_probe.poll():
                rec = self._records.get(it)
                if rec is not None:
                    rec.gap = gap
        if cur.crit is not None and cur.crit > self.slow_s:
            if self._slow_logged < self.slow_max:
                self._slow_logged += 1
                self._log(self.slow_line(cur, self._prev))
            else:
                self._slow_dropped += 1
                self._slow_dropped_max = max(self._slow_dropped_max, cur.crit)
        self._window_records.append(cur)
        self._prev = cur
        if len(self._window_records) >= self.window:
            # Keep the last few records for the lazily read gaps of the newest iterations.
            done = self._window_records
            self._window_records = []
            self._log(self.summary_line(done))
            self._slow_logged = 0
            self._slow_dropped = 0
            self._slow_dropped_max = 0.0
            keep = {r.it for r in done[-16:]}
            self._records = {k: v for k, v in self._records.items() if k in keep}

    # ------------------------------------------------------------------ output
    def slow_line(self, cur: IterRecord, prev: Optional[IterRecord]) -> str:
        def fmt(rec: Optional[IterRecord], names: Sequence[str]) -> str:
            if rec is None:
                return "-"
            parts = []
            for name in names:
                i = _PHASE_INDEX[name]
                s = f"{name} {rec.phases[i] * 1e3:.1f}"
                if rec.coll_calls[i]:
                    s += f" (coll {rec.coll_calls[i]}x {rec.coll_time[i] * 1e3:.1f})"
                parts.append(s)
            return ", ".join(parts)

        return (f"host-phase slow it={cur.it} rank={self.rank}: crit {cur.crit * 1e3:.1f} ms (> {self.slow_s * 1e3:.0f}); "
                f"prev tail [{fmt(prev, CRIT_TAIL_PHASES)}]; head [{fmt(cur, CRIT_HEAD_PHASES)}]; "
                f"batch {cur.batch} joined {cur.joined} left {cur.left}"
                + (f"; stacks: {cur.stall}" if cur.stall else ""))

    def summary_line(self, recs: List[IterRecord]) -> str:
        n = len(recs)
        crits = sorted(r.crit for r in recs if r.crit is not None)
        gaps = sorted(r.gap for r in recs if r.gap is not None)
        changed = [r.crit for r in recs if r.crit is not None and (r.joined or r.left)]
        steady = [r.crit for r in recs if r.crit is not None and not (r.joined or r.left)]
        late = sum(1 for g in gaps if g > 1e-4)
        parts = [f"host-phase rank={self.rank} it={recs[0].it}..{recs[-1].it} n={n}"]
        if crits:
            parts.append(f"crit ms p50 {_pct(crits, .5) * 1e3:.1f} p90 {_pct(crits, .9) * 1e3:.1f} "
                         f"p99 {_pct(crits, .99) * 1e3:.1f} max {crits[-1] * 1e3:.1f}")
        if gaps:
            parts.append(f"gpu gap ms/step mean {sum(gaps) / len(gaps) * 1e3:.3f} max {gaps[-1] * 1e3:.2f} "
                         f"late {late}/{len(gaps)}")
        if changed or steady:
            mean = lambda xs: (sum(xs) / len(xs) * 1e3) if xs else 0.0  # noqa: E731
            parts.append(f"batch-change iters {len(changed)} crit mean {mean(changed):.1f} vs steady {mean(steady):.1f}")
        # Before the phase part (readouts take that one to the end of the line): the window's detail lines.
        parts.append(f"detail lines {self._slow_logged} logged, {self._slow_dropped} dropped"
                     + (f" (dropped crit max {self._slow_dropped_max * 1e3:.1f} ms)" if self._slow_dropped else ""))
        phase_parts = []
        for i, name in enumerate(PHASES):
            vals = sorted(r.phases[i] for r in recs)
            calls = sum(r.coll_calls[i] for r in recs)
            ctime = sum(r.coll_time[i] for r in recs)
            s = f"{name} {sum(vals) / n * 1e3:.2f}/{_pct(vals, .9) * 1e3:.2f}/{vals[-1] * 1e3:.1f}"
            if calls:
                s += f" coll {calls / n:.1f}x {ctime / n * 1e3:.2f}"
            phase_parts.append(s)
        # Sub-timers and thread CPU go before the phase part too (readouts take that one to the end of the line).
        if self._subs:
            subs, self._subs = self._subs, {}
            parts.append("subs ms/step mean/max (calls/step): " + ", ".join(
                f"{name} {v[0] / n * 1e3:.2f}/{v[2] * 1e3:.1f} ({v[1] / n:.1f})" for name, v in sorted(subs.items())))
        cpu = self._thread_cpu_line()
        if cpu:
            parts.append(cpu)
        parts.append("phase mean/p90/max ms: " + ", ".join(phase_parts))
        return "; ".join(parts)

    def _thread_cpu_line(self) -> str:
        """CPU ms per wall second of this process's threads over the window, by thread name with its trailing numbers
        dropped, busiest first ("" on the first window, or without /proc)."""
        now, snap = self._clock(), _thread_cpu()
        if not snap:
            return ""
        prev, self._cpu0 = self._cpu0, (now, snap)
        if prev is None or now <= prev[0]:
            return ""
        wall = now - prev[0]
        groups: Dict[str, float] = {}
        for tid, (name, cpu) in snap.items():
            before = prev[1].get(tid)
            used = cpu - (before[1] if before is not None else 0.0)
            if used > 0:
                key = _thread_group(name)
                groups[key] = groups.get(key, 0.0) + used
        top = sorted(groups.items(), key=lambda kv: -kv[1])[:10]
        return "threads cpu ms/s: " + ", ".join(f"{k} {v / wall * 1e3:.0f}" for k, v in top)


class _SubTimer:
    __slots__ = ("_timer", "_name", "_t0")

    def __init__(self, timer: HostPhaseTimer, name: str) -> None:
        self._timer, self._name, self._t0 = timer, name, 0.0

    def __enter__(self) -> "_SubTimer":
        self._t0 = self._timer._clock()
        return self

    def __exit__(self, *exc) -> bool:
        self._timer.note_sub(self._name, self._timer._clock() - self._t0)
        return False


def _thread_group(name: str) -> str:
    """A thread's kind: its name without trailing numbers and separators ("kvpool-ctx-save-3" -> "kvpool-ctx-save")."""
    stripped = name.rstrip("0123456789-_ ")
    return stripped or name


def _thread_cpu() -> Dict[int, Tuple[str, float]]:
    """{native thread id: (Python thread name or the kernel's comm, CPU seconds)} of this process, from /proc."""
    import threading

    try:
        tick = os.sysconf("SC_CLK_TCK")
        names = {t.native_id: t.name for t in threading.enumerate() if t.native_id is not None}
        out = {}
        for entry in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{entry}/stat") as f:
                    stat = f.read()
            except OSError:
                continue
            tid = int(entry)
            comm = stat[stat.index("(") + 1:stat.rindex(")")]
            fields = stat[stat.rindex(")") + 2:].split()
            out[tid] = (names.get(tid, comm), (int(fields[11]) + int(fields[12])) / tick)
        return out
    except (OSError, ValueError):
        return {}


def _default_log(msg: str) -> None:
    from tensorrt_llm.logger import logger
    logger.info(msg)


class CollectiveTimer:
    """Wraps the host collectives of one ``Distributed`` instance to charge their wall time to the timer's phase.

    Instance attributes shadow the class's methods, so only this object's calls are timed (the model engine's
    ``dist`` is timed only if it is the same object). ``uninstall`` restores the class methods.
    """

    NAMES: Tuple[str, ...] = ("tp_allgather", "tp_allgather_int64", "tp_cp_allgather", "tp_cp_allgather_int64",
                              "allgather", "tp_gather", "tp_broadcast", "broadcast", "broadcast_int64",
                              "tp_cp_broadcast", "tp_cp_broadcast_int64", "tp_allreduce", "allreduce", "barrier",
                              "tp_barrier")

    def __init__(self, dist: Any, timer: HostPhaseTimer, clock: Callable[[], float] = time.perf_counter) -> None:
        self.dist = dist
        self.timer = timer
        self._clock = clock
        self.installed: List[str] = []

    def install(self) -> List[str]:
        for name in self.NAMES:
            orig = getattr(self.dist, name, None)
            if orig is None or not callable(orig) or name in self.installed:
                continue
            setattr(self.dist, name, self._wrap(orig))
            self.installed.append(name)
        return list(self.installed)

    def uninstall(self) -> None:
        for name in self.installed:
            try:
                delattr(self.dist, name)
            except AttributeError:
                pass
        self.installed = []

    def _wrap(self, orig: Callable[..., Any]) -> Callable[..., Any]:
        timer, clock = self.timer, self._clock

        def timed(*args, **kwargs):
            t0 = clock()
            try:
                return orig(*args, **kwargs)
            finally:
                timer.note_collective(clock() - t0)

        timed.__wrapped__ = orig  # type: ignore[attr-defined]
        return timed


def from_env(rank: int, dist: Any = None, environ=os.environ) -> Optional[HostPhaseTimer]:
    """The timer the environment asks for (None when ``TLLM_HOST_PHASE_TIMING`` is unset or 0).

    With CUDA available and ``TLLM_HOST_PHASE_GPU_GAP`` not 0, the timer gets a ``GpuGapProbe`` on timing events;
    with ``TLLM_HOST_COLLECTIVE_TIMING=1`` and a ``dist``, the dist's host collectives are wrapped.
    """
    window = _env_int(environ, ENV_WINDOW, 0)
    if window <= 0:
        return None
    slow_ms = _env_float(environ, ENV_SLOW_MS, DEFAULT_SLOW_MS)
    slow_max = _env_int(environ, ENV_SLOW_MAX, DEFAULT_SLOW_MAX)
    probe = None
    if (environ.get(ENV_GPU_GAP, "1") or "1").strip() != "0":
        try:
            import torch
            if torch.cuda.is_available():
                probe = GpuGapProbe(lambda: torch.cuda.Event(enable_timing=True),
                                    capturing=torch.cuda.is_current_stream_capturing)
        except Exception:  # diagnostic only: run without the probe
            probe = None
    timer = HostPhaseTimer(window, slow_ms=slow_ms, slow_max=slow_max, rank=rank, gap_probe=probe)
    wrapped: List[str] = []
    if dist is not None and (environ.get(ENV_COLLECTIVES, "0") or "0").strip() == "1":
        wrapped = CollectiveTimer(dist, timer).install()
    timer._log(f"host-phase timing on: window {window} iterations, slow window > {slow_ms:g} ms (at most {slow_max} "
               f"lines per window), gpu gap probe {'on' if probe is not None else 'off'}, collectives timed "
               f"{','.join(wrapped) if wrapped else 'none'}")
    return timer
