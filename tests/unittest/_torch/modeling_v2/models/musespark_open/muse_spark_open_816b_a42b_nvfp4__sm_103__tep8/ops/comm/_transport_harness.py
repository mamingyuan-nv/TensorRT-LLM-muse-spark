# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Byte-for-byte comparison and timing of TP transport segments, one MPI rank per GPU (lab-run library).

Not collected by pytest (leading underscore). Used by ``_transport_matrix.py`` and by the scheme-A team kernels'
own harness modules (gen_tep8 README section 5.10, milestones M1..M5).

A *segment* is a collective sequence of kernels on every rank of a TP group (one exchange, or a chain such as S2:
finalize all-reduce -> unpool GEMM -> unpool boundary). A segment object (``_transport_matrix``'s classes take
``(h, rows, inputs=None)``; a candidate module's ``harness_build(h, segment, rows, ref)`` returns one reading
``ref.inputs``, or None):

* ``inputs``: dict name -> CUDA tensor, the static input buffers of this rank (a candidate built with the
  reference object's ``inputs`` reads the very same tensors);
* ``set_inputs(variant)``: fill ``inputs`` in place with variant ``variant`` (0, 1, ...), a pure function of
  (case seed, rank, rows, variant) -- ``Harness.generator`` gives the generator;
* ``__call__()``: issue the segment once on the current stream (collective: every rank calls it in the same
  order); returns dict name -> CUDA tensor of the outputs to compare (same names in reference and candidate);
* ``clean()`` (optional): dict name -> bool, whether each transport workspace is back in its idle state
  (sentinel words) after a call, checked after synchronizing;
* ``align()`` (optional): called (collectively) before every capture and every batch of replays; a segment whose
  workspace takes a host-chosen buffer that must alternate call by call (``Alternating``) issues one more call
  there when its count of calls is odd, so that every captured sequence (always an even number of calls) starts
  on buffer 0 and replays keep the alternation;
* ``describe()`` (optional): a short string of what runs (kernels, tactic, layout);
* ``resources()`` (optional): dict kernel -> dict (local memory bytes, spill stores/loads, registers), reported
  with the comparison (the 0 B local memory / no spill gate is the candidate's to state).

Outputs are replicated over the group (every rank computes every row) unless the reference names them in
``per_rank_outputs``; ``compare`` checks that too (the reference's outputs of input A, SHA-256 over the ranks).

``Harness.compare(ref, cand)`` checks, on every rank, every output tensor byte for byte (``uint8`` views) on
inputs A, B, A (eager), then after capturing two calls of each segment in its own CUDA graph, on inputs B, A, B
copied into the static buffers and replayed (the outputs of the second call); it also checks the reference
against itself (two eager calls on the same input) and both objects' ``clean()``. Mismatches report the first differing (rank, tensor, row, column) and the SHA-256 of
each tensor. ``Harness.time(obj)`` replays ``reps`` back-to-back calls captured in one graph ``replays`` times and
reports the median microseconds per call, the maximum over ranks; ``skew_rank`` / ``gap_cycles`` put a
``torch.cuda._sleep`` before every call on one rank (arrival skew) or on all (a predecessor's compute), whose own
time is measured alone and subtracted. Rank 0 prints ``RESULT {json}`` lines; ``Harness.verdict(path)`` writes
``VERDICT.json``.

``Alternating`` is the bookkeeping of a host-chosen buffer index (the direct transports' parity: consecutive
calls on one workspace must use different buffers, identically on every rank).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import statistics
import time
import zlib
from typing import Callable, Dict, List, Optional

import torch
from mpi4py import MPI


def _local_index() -> int:
    n = max(1, torch.cuda.device_count())
    return int(os.environ.get("SLURM_LOCALID", MPI.COMM_WORLD.Get_rank() % n)) % n


class Harness:
    """The MPI world as one TP group: mapping, device, MNNVL initialization, comparison and timing."""

    def __init__(self, seed: int = 0, tag: str = ""):
        self.comm = MPI.COMM_WORLD
        self.rank, self.world = self.comm.Get_rank(), self.comm.Get_size()
        torch.cuda.set_device(_local_index())
        self.device = torch.device("cuda", torch.cuda.current_device())
        from tensorrt_llm._mnnvl_utils import MnnvlMemory
        from tensorrt_llm.mapping import Mapping

        MnnvlMemory.initialize()
        # GB300: 4 GPUs per node (one tray); a world of 8 spans two trays (fabric handles, ``is_multi_node``).
        gpus_per_node = int(os.environ.get("G8S_GPUS_PER_NODE", torch.cuda.device_count()))
        self.mapping = Mapping(
            world_size=self.world, rank=self.rank, tp_size=self.world, gpus_per_node=gpus_per_node
        )
        self.seed = int(seed)
        self.tag = tag
        self.results: List[dict] = []
        self.failures: List[dict] = []

    # ------------------------------------------------------------------ helpers
    def barrier(self) -> None:
        torch.cuda.synchronize()
        self.comm.Barrier()

    def allgather(self, obj):
        return self.comm.allgather(obj)

    def generator(
        self, case: str, rows: int, variant: int, rank: Optional[int] = None
    ) -> torch.Generator:
        """A device generator seeded by (harness seed, case, rank, rows, variant)."""
        rank = self.rank if rank is None else rank
        key = f"{self.seed}|{case}|{rank}|{rows}|{variant}".encode()
        return torch.Generator(device=self.device).manual_seed(
            zlib.crc32(key) * 2654435761 % (1 << 62)
        )

    def emit(self, row: dict) -> None:
        if self.rank == 0:
            print(f"RESULT {json.dumps(row, default=str)}", flush=True)
        self.results.append(row)

    # ------------------------------------------------------------------ comparison
    @staticmethod
    def _bytes(t: torch.Tensor) -> torch.Tensor:
        return t.detach().contiguous().view(torch.uint8).view(-1)

    @staticmethod
    def sha(t: torch.Tensor) -> str:
        return hashlib.sha256(Harness._bytes(t).cpu().numpy().tobytes()).hexdigest()[:16]

    @staticmethod
    def first_diff(a: torch.Tensor, b: torch.Tensor):
        """(row, column) of the first differing element of two same-shape tensors (2-D view), or None."""
        if a.shape != b.shape or a.dtype != b.dtype:
            return ("shape/dtype", tuple(a.shape), tuple(b.shape), str(a.dtype), str(b.dtype))
        x = a.detach().contiguous()
        y = b.detach().contiguous()
        word = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
        xv, yv = x.view(word), y.view(word)
        diff = (xv != yv).view(-1).nonzero()
        if diff.numel() == 0:
            return None
        i = int(diff[0])
        cols = x.shape[-1] if x.dim() >= 1 else 1
        return (i // cols, i % cols, int((xv != yv).sum()))

    def _check(
        self, label: str, outs_a: Dict[str, torch.Tensor], outs_b: Dict[str, torch.Tensor]
    ) -> List[dict]:
        torch.cuda.synchronize()
        bad = []
        if set(outs_a) != set(outs_b):
            bad.append(
                dict(
                    check=label, error=f"output names differ: {sorted(outs_a)} vs {sorted(outs_b)}"
                )
            )
            return bad
        for name in sorted(outs_a):
            a, b = outs_a[name], outs_b[name]
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or not torch.equal(self._bytes(a), self._bytes(b))
            ):
                bad.append(
                    dict(
                        check=label,
                        tensor=name,
                        rank=self.rank,
                        first=self.first_diff(a, b),
                        sha_ref=self.sha(a),
                        sha_cand=self.sha(b),
                    )
                )
        return bad

    def compare(
        self,
        case: str,
        rows: int,
        ref,
        cand,
        variants=(0, 1, 0),
        graph_variants=(1, 0, 1),
        graph: bool = True,
        extra: Optional[dict] = None,
    ) -> bool:
        """Reference vs candidate on this rank, every output byte for byte (see the module docstring)."""
        bad: List[dict] = []
        shas = {}
        try:
            # the reference against itself
            ref.set_inputs(variants[0])
            r1 = {k: v.clone() for k, v in ref().items()}
            r2 = {k: v.clone() for k, v in ref().items()}
            bad += self._check("ref_vs_ref", r1, r2)
            for i, v in enumerate(variants):
                ref.set_inputs(v)
                if cand.inputs is not ref.inputs:
                    cand.set_inputs(v)
                ro = {k: t.clone() for k, t in ref().items()}
                co = {k: t.clone() for k, t in cand().items()}
                bad += self._check(f"eager[{i}:{'AB'[v % 2]}]", ro, co)
                if i == 0:
                    shas = {k: self.sha(t) for k, t in ro.items()}
            for name, obj in (("ref", ref), ("cand", cand)):
                clean = getattr(obj, "clean", None)
                if clean is not None:
                    torch.cuda.synchronize()
                    for k, ok in clean().items():
                        if not ok:
                            bad.append(dict(check=f"clean[{name}]", workspace=k, rank=self.rank))
            if graph:
                self.barrier()
                gr, rout = self.capture(ref, 2)
                gc, cout = self.capture(cand, 2)
                for i, v in enumerate(graph_variants):
                    ref.set_inputs(v)
                    if cand.inputs is not ref.inputs:
                        cand.set_inputs(v)
                    _align(ref)
                    _align(cand)
                    torch.cuda.synchronize()
                    self.comm.Barrier()
                    gr.replay()
                    gc.replay()
                    bad += self._check(f"graph[{i}:{'AB'[v % 2]}]", rout, cout)
                del gr, gc
        except Exception as exc:  # noqa: BLE001 - a failing segment is a result, not a crash of the matrix
            bad.append(dict(check="exception", rank=self.rank, error=repr(exc)[:600]))
        everyone = self.allgather((bad, shas))
        flat = [x for per, _ in everyone for x in per]
        # Replicated outputs (every name but the reference's ``per_rank_outputs``): the same bytes on every rank.
        per_rank = set(getattr(ref, "per_rank_outputs", ()))
        for name in sorted(shas):
            seen = {theirs.get(name) for _, theirs in everyone}
            if name not in per_rank and len(seen) > 1:
                flat.append(
                    dict(check="replicated", tensor=name, shas=[t.get(name) for _, t in everyone])
                )
        ok = not flat
        row = dict(
            what="compare",
            case=case,
            rows=rows,
            world=self.world,
            ok=ok,
            ref=_describe(ref),
            cand=_describe(cand),
            resources=getattr(cand, "resources", lambda: None)(),
            sha_rank0=shas if self.rank == 0 else None,
            failures=flat[:8],
            n_failures=len(flat),
            **(extra or {}),
        )
        self.emit(row)
        if not ok:
            self.failures.append(row)
        return ok

    # ------------------------------------------------------------------ graphs and timing
    def capture(self, obj, calls: int = 2, before: Optional[Callable[[], None]] = None):
        """(graph, outputs of its last call) of ``calls`` (even) back-to-back calls of ``obj`` captured once;
        ``before`` is issued before each call in the graph."""
        if calls % 2:
            raise ValueError("a captured sequence holds an even number of calls (Alternating)")
        for _ in range(2):
            obj()
        _align(obj)
        self.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = None
            for _ in range(calls):
                if before is not None:
                    before()
                out = obj()
        self.barrier()
        return g, out

    def _replay_us(self, g, calls: int, replays: int, repeats: int, obj=None) -> float:
        if obj is not None:
            _align(obj)
        g.replay()
        self.barrier()
        times = []
        for _ in range(repeats):
            self.comm.Barrier()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(replays):
                g.replay()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1000.0 / (replays * calls))
        return statistics.median(times)

    def time(
        self,
        case: str,
        rows: int,
        name: str,
        obj,
        reps: int = 20,
        replays: int = 50,
        repeats: int = 5,
        skew_rank: Optional[int] = None,
        gap_cycles: int = 0,
        extra: Optional[dict] = None,
    ) -> float:
        """Median microseconds per call of ``obj`` (``reps`` calls per graph), the maximum over ranks.

        ``gap_cycles`` > 0: a ``torch.cuda._sleep(gap_cycles)`` before every call, on rank ``skew_rank`` only when
        it is given (arrival skew), else on every rank (a predecessor); the sleep's own time per call (measured in
        a graph of sleeps alone) is subtracted, so the figure is what the segment adds after it."""
        sleeper = None
        sleep_us = 0.0
        if gap_cycles > 0 and (skew_rank is None or skew_rank == self.rank):
            sleeper = functools.partial(torch.cuda._sleep, int(gap_cycles))
        if gap_cycles > 0:
            gs = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gs):
                for _ in range(reps):
                    torch.cuda._sleep(int(gap_cycles))
            sleep_us = max(self.allgather(self._replay_us(gs, reps, replays, repeats)))
            del gs
        g, _ = self.capture(obj, reps, before=sleeper)
        mine = self._replay_us(g, reps, replays, repeats, obj)
        del g
        everyone = self.allgather(mine)
        us = max(everyone) - sleep_us
        self.emit(
            dict(
                what="time",
                case=case,
                rows=rows,
                world=self.world,
                name=name,
                us_per_call=round(us, 3),
                us_by_rank=[round(x, 3) for x in everyone],
                sleep_us=round(sleep_us, 3) or None,
                skew_rank=skew_rank if gap_cycles else None,
                describe=_describe(obj),
                **(extra or {}),
            )
        )
        return us

    def verdict(self, out_dir: str) -> bool:
        everyone = self.allgather(len(self.failures))
        ok = all(n == 0 for n in everyone)
        if self.rank == 0:
            os.makedirs(out_dir, exist_ok=True)
            compares = [r for r in self.results if r.get("what") == "compare"]
            json.dump(
                dict(
                    all_pass=ok,
                    world=self.world,
                    compares=len(compares),
                    failed=[
                        dict(case=r["case"], rows=r["rows"], failures=r["failures"][:3])
                        for r in compares
                        if not r["ok"]
                    ],
                    times=[r for r in self.results if r.get("what") == "time"],
                    finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                ),
                open(os.path.join(out_dir, "VERDICT.json"), "w"),
                indent=1,
            )
            print(
                f"RESULT {json.dumps(dict(what='verdict', all_pass=ok, compares=len(compares)))}",
                flush=True,
            )
        return ok


def _align(obj) -> None:
    align = getattr(obj, "align", None)
    if align is not None:
        align()


def _describe(obj) -> str:
    return getattr(obj, "describe", lambda: type(obj).__name__)()


class Alternating:
    """The host-chosen buffer of a workspace whose consecutive calls must alternate buffers 0 and 1.

    The count of calls lives on the workspace (``_g8s_calls``), so every segment object on one workspace (one per
    row count) shares it. ``parity()`` is the buffer of the call being issued (eager or captured); ``align(call)``
    issues one more call when the count is odd. Captured sequences hold an even number of calls, so a graph starts
    on buffer 0 and its replays leave the count's parity as it was.
    """

    def __init__(self, workspace):
        self.workspace = workspace

    def parity(self) -> int:
        n = getattr(self.workspace, "_g8s_calls", 0)
        self.workspace._g8s_calls = n + 1
        return n % 2

    def align(self, call: Callable[[], object]) -> None:
        if getattr(self.workspace, "_g8s_calls", 0) % 2:
            call()


def load_candidate(spec: str):
    """``path/to/module.py:function`` -> the function (a candidate's ``harness_build`` or ``build``)."""
    import importlib.util

    path, _, func = spec.partition(":")
    sp = importlib.util.spec_from_file_location(f"_cand_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return getattr(mod, func or "harness_build")
