# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Twin lockstep (``TRTLLM_TWIN_LOCKSTEP=1``, default off): two TP instances forward their decode steps together.

Two instances of the same deployment -- two MPI worlds, e.g. two trtllm-serve generation servers of TP8 -- are
paired rank by rank: local rank ``i`` of instance 0 with local rank ``i`` of instance 1 (``rank16 = instance *
local_size + i``). A model may then exchange rows between the two instances inside a forward (the tep8x2_ep16
layout: attention TP8 in each instance, the MoE's experts over all 16 ranks), which needs the two instances to run
those forwards together, at the same padded batch size, in the same order.

Each executor iteration, after the batch is scheduled, every rank sends its counterpart this iteration's batch
row (``exchange``) and both sides decide alike (``decide``):

* a **lockstep step**: both batches are pure generation (or empty), at least one is not empty, and the larger is
  inside the lockstep band (``TRTLLM_TWIN_BATCH_BAND=lo:hi``, batch sizes). Both forward; an empty side pads its
  batch with one generation dummy, and both pad to the CUDA graph of the larger batch (``Step.pad_batch``).
* otherwise each instance runs on its own. When the model's band graphs exchange rows between the instances
  (``set_lockstep_graphs``), a pure-generation batch inside the band then runs eagerly (``Step.force_eager``): those
  graphs are lockstep forwards and must not replay alone.

Both sides see the same pair of rows, so the verdict is the same on both, and every lockstep forward carries the
same sequence number on both sides (checked at every exchange).

Rendezvous: ``TRTLLM_TWIN_RENDEZVOUS`` is a directory both instances see (a fresh one per launch);
``TRTLLM_TWIN_INSTANCE`` is 0, 1, or ``auto`` (the first instance to claim the
rendezvous is 0: one environment for both servers of a pair), or ``auto_pairs`` (any even number of instances share
one rendezvous directory and pair up in arrival order: the k-th claimant is instance ``k % 2`` of pair ``k // 2``, whose
rendezvous is ``<dir>/pair<k // 2>``; one environment for every server of a deployment with several pairs).
Instance 0's rank 0 opens a TCP store and writes its address to ``<dir>/twin.addr`` (the address first, then the
store: the clients wait for the file); every process joins it.
The per-iteration exchange runs on a TCP socket per rank pair (``TRTLLM_TWIN_CHANNEL=socket``, the default) or a
two-process gloo group (``gloo``). ``group16()`` is the 16-process gloo process group a model builds its
cross-instance fabric buffers over (``McastGPUBuffer``'s ``process_group`` path).

Unset, nothing here is imported by the executor's hot path and the executor is unchanged.
"""

from __future__ import annotations

import atexit
import dataclasses
import os
import random
import socket
import statistics
import struct
import time
from datetime import timedelta
from typing import List, Optional

from tensorrt_llm.logger import logger

ENABLE_ENV = "TRTLLM_TWIN_LOCKSTEP"
RENDEZVOUS_ENV = "TRTLLM_TWIN_RENDEZVOUS"
INSTANCE_ENV = "TRTLLM_TWIN_INSTANCE"
CHANNEL_ENV = "TRTLLM_TWIN_CHANNEL"
BAND_ENV = "TRTLLM_TWIN_BATCH_BAND"
IDLE_POLL_ENV = "TRTLLM_TWIN_IDLE_POLL_MS"
TIMEOUT_ENV = "TRTLLM_TWIN_TIMEOUT_S"
REPORT_ENV = "TRTLLM_TWIN_REPORT_ITERS"
TRACE_ENV = "TRTLLM_TWIN_TRACE"

#: The row each side sends: batch size, context requests, lockstep sequence number, iteration, can pad, spare.
ROW_FIELDS = ("batch", "context", "seq", "iter", "can_pad", "spare0", "spare1", "spare2")
_ROW = struct.Struct("<8q")


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "0") == "1"


def batch_band() -> tuple:
    raw = os.environ.get(BAND_ENV, "8:1024").strip()
    lo, hi = (int(x) for x in raw.split(":"))
    if not 1 <= lo <= hi:
        raise ValueError(f"{BAND_ENV}={raw!r}: want lo:hi with 1 <= lo <= hi")
    return lo, hi


def idle_poll_s() -> float:
    return float(os.environ.get(IDLE_POLL_ENV, "1")) / 1000.0


@dataclasses.dataclass(frozen=True)
class Step:
    """The verdict of one iteration, the same on both instances."""

    #: Both instances forward this iteration together.
    lockstep: bool
    #: Lockstep steps: the batch size both pad their graphs to (the larger of the two batches).
    pad_batch: int
    #: This instance must pad an empty batch with a generation dummy.
    pad_dummy: bool
    #: This instance forwards alone a pure-generation batch inside the band: eagerly, not on the band's graphs.
    force_eager: bool
    #: Lockstep forwards so far, this one included (the same on both sides).
    seq: int


#: The verdict of the iteration whose forward is being launched (``set_step`` / ``current_step``).
_STEP: Optional[Step] = None
#: Whether the model's band graphs carry cross-instance exchanges (a model path that exchanges rows inside its lockstep
#: forwards sets it at load, ``set_lockstep_graphs``): only then must a band batch forwarding alone run eagerly.
_LOCKSTEP_GRAPHS = False


def set_lockstep_graphs(on: bool = True) -> None:
    global _LOCKSTEP_GRAPHS
    _LOCKSTEP_GRAPHS = bool(on)


def lockstep_graphs() -> bool:
    return _LOCKSTEP_GRAPHS
_TWIN: Optional["Twin"] = None


def current_step() -> Optional[Step]:
    return _STEP


def set_step(step: Optional[Step]) -> None:
    global _STEP
    _STEP = step


def _gloo_process_group(store, rank: int, size: int, timeout: timedelta):
    """A c10d ProcessGroup with a gloo backend over ``store`` without touching torch.distributed's default group (the
    executor's own collectives run over MPI; a default group here could be taken by code that assumes it is the TP
    world)."""
    import torch
    import torch.distributed as dist

    pg = dist.ProcessGroup(store, rank, size)
    backend = dist.ProcessGroupGloo(store, rank, size, timeout)
    pg._set_default_backend(dist.ProcessGroup.BackendType.GLOO)
    pg._register_backend(torch.device("cpu"), dist.ProcessGroup.BackendType.GLOO, backend)
    return pg


def _claim_instance(rdv: str, local_rank: int) -> int:
    """``TRTLLM_TWIN_INSTANCE=auto``: the instance whose rank 0 creates ``<rdv>/instance0.claim`` first (an exclusive
    create, atomic on a shared file system) is 0, the other 1; rank 0 tells its own instance's ranks (MPI broadcast).
    The rendezvous directory must be fresh for every launch of the pair; a third claimant raises."""
    from tensorrt_llm._utils import mpi_comm

    inst = None
    if local_rank == 0:
        for k in (0, 1):
            try:
                fd = os.open(os.path.join(rdv, f"instance{k}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                continue
            os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
            os.close(fd)
            inst = k
            break
        if inst is None:
            inst = -1  # both claims taken: a third instance on this rendezvous
    return int(mpi_comm().bcast(inst, root=0))


def _claim_pair_slot(rdv: str, local_rank: int) -> tuple:
    """``TRTLLM_TWIN_INSTANCE=auto_pairs``: rank 0 takes the lowest free ``<rdv>/slot<k>.claim`` (exclusive creates,
    atomic on a shared file system) and tells its own instance's ranks (MPI broadcast). Returns (instance ``k % 2``, pair
    ``k // 2``). The directory must be fresh for every launch, and the number of claimants even: the last of an odd
    number waits for a partner until the store timeout."""
    from tensorrt_llm._utils import mpi_comm

    slot = None
    if local_rank == 0:
        k = 0
        while slot is None:
            try:
                fd = os.open(os.path.join(rdv, f"slot{k}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                k += 1
                continue
            os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
            os.close(fd)
            slot = k
    slot = int(mpi_comm().bcast(slot, root=0))
    return slot % 2, slot // 2


class Twin:
    """The pairing of this process with its counterpart in the other instance (one per process, ``get``)."""

    def __init__(self, local_rank: int, local_size: int) -> None:
        import torch.distributed as dist

        rdv = os.environ.get(RENDEZVOUS_ENV, "")
        if not rdv:
            raise ValueError(f"{RENDEZVOUS_ENV} (a directory both instances see) is required under {ENABLE_ENV}=1")
        os.makedirs(rdv, exist_ok=True)
        raw = os.environ.get(INSTANCE_ENV, "").strip().lower()
        #: The pair index under ``auto_pairs`` (its rendezvous is ``<dir>/pair<k>``), else None.
        self.pair = None
        if raw == "auto_pairs":
            self.instance, self.pair = _claim_pair_slot(rdv, local_rank)
            rdv = os.path.join(rdv, f"pair{self.pair}")
            os.makedirs(rdv, exist_ok=True)
        else:
            self.instance = _claim_instance(rdv, local_rank) if raw == "auto" else int(raw or "-1")
        if self.instance not in (0, 1):
            raise ValueError(f"{INSTANCE_ENV} must be 0, 1, auto or auto_pairs under {ENABLE_ENV}=1, got {raw!r}")
        self.local_rank, self.local_size = local_rank, local_size
        self.world = 2 * local_size
        self.rank16 = self.instance * local_size + local_rank
        self.channel = os.environ.get(CHANNEL_ENV, "socket")
        if self.channel not in ("socket", "gloo"):
            raise ValueError(f"{CHANNEL_ENV}={self.channel!r}: socket or gloo")
        self.timeout = timedelta(seconds=float(os.environ.get(TIMEOUT_ENV, "1800")))
        self.band = batch_band()
        t0 = time.time()
        os.makedirs(rdv, exist_ok=True)
        addr_file = os.path.join(rdv, "twin.addr")
        if self.rank16 == 0:
            host = socket.gethostname()
            for attempt in range(20):
                port = random.randint(30000, 39000)
                with open(addr_file + ".tmp", "w") as f:
                    f.write(f"{host}:{port}")
                os.replace(addr_file + ".tmp", addr_file)
                try:
                    store = dist.TCPStore(host, port, self.world, True, timeout=self.timeout,
                                          wait_for_workers=False)
                    break
                except (RuntimeError, OSError):
                    if attempt == 19:
                        raise
        else:
            while not os.path.exists(addr_file):
                if time.time() - t0 > self.timeout.total_seconds():
                    raise TimeoutError(f"twin lockstep: no {addr_file} after {self.timeout}")
                time.sleep(0.2)
            host, port = open(addr_file).read().split(":")
            store = dist.TCPStore(host, int(port), self.world, False, timeout=self.timeout)
        self.store = store
        self.peer16 = (1 - self.instance) * local_size + local_rank
        self._group16 = None
        self._barrier_calls = {}
        self._pair_pg = None
        self._sock = None
        if self.channel == "gloo":
            self._pair_pg = _gloo_process_group(dist.PrefixStore(f"twin_pair{local_rank}", store),
                                                self.instance, 2, self.timeout)
        else:
            self._sock = self._connect_pair(store)
        # Every process of both instances is here: the first barrier of the pair (and of the store).
        self.barrier("join")
        self.exchange_us: List[float] = []
        self.gone = False
        self.seq = 0
        self.iterations = 0
        self.lockstep_steps = 0
        self.pads = 0
        self.eager_steps = 0
        self.both_idle = 0
        self._report_every = int(os.environ.get(REPORT_ENV, "2000"))
        #: TRTLLM_TWIN_TRACE=1: rank 0 records every lockstep step (seq, iteration, own batch, other batch, padded batch)
        #: and appends them to <rendezvous>/trace_<instance>.txt at each report.
        self._trace = [] if os.environ.get(TRACE_ENV, "0") == "1" and local_rank == 0 else None
        self._trace_path = os.path.join(rdv, f"trace_{self.instance}.txt")
        atexit.register(self.report)
        logger.info(f"[twin] instance {self.instance}{'' if self.pair is None else f' of pair {self.pair}'} rank "
                    f"{local_rank}/{local_size} (rank16 {self.rank16}) joined "
                    f"over {self.channel} in {time.time() - t0:.2f} s; lockstep band b{self.band[0]}..b{self.band[1]}")

    # ---- channels
    def _connect_pair(self, store) -> socket.socket:
        key = f"twin_sock{self.local_rank}"
        if self.instance == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("", 0))
            srv.listen(1)
            store.set(key, f"{socket.gethostname()}:{srv.getsockname()[1]}")
            srv.settimeout(self.timeout.total_seconds())
            conn, _ = srv.accept()
            srv.close()
        else:
            store.wait([key], self.timeout)
            host, port = store.get(key).decode().split(":")
            conn = socket.create_connection((host, int(port)), timeout=self.timeout.total_seconds())
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(self.timeout.total_seconds())
        return conn

    def _swap(self, row: List[int]) -> List[int]:
        """Send this side's row, return the counterpart's (both sides call it once per iteration)."""
        if self._sock is not None:
            self._sock.sendall(_ROW.pack(*row))
            buf = b""
            while len(buf) < _ROW.size:
                chunk = self._sock.recv(_ROW.size - len(buf))
                if not chunk:
                    raise RuntimeError("twin lockstep: the other instance closed the pair channel")
                buf += chunk
            return list(_ROW.unpack(buf))
        import torch

        mine = torch.tensor(row, dtype=torch.int64)
        both = [torch.zeros(len(row), dtype=torch.int64) for _ in range(2)]
        self._pair_pg.allgather([both], [mine]).wait()
        return both[1 - self.instance].tolist()

    def group16(self):
        """The 16-process gloo group of both instances (rank16 order), built once on first use (collective)."""
        if self._group16 is None:
            import torch.distributed as dist

            self._group16 = _gloo_process_group(dist.PrefixStore("twin_g16", self.store), self.rank16, self.world,
                                                self.timeout)
        return self._group16

    def barrier(self, tag: str) -> None:
        """Every process of both instances reaches ``tag`` (startup alignment: before warmups and graph captures)."""
        t0 = time.time()
        k = self._barrier_calls.get(tag, 0) + 1  # the k-th barrier of this tag on this process
        self._barrier_calls[tag] = k
        key = f"twin_barrier_{tag}_{k}"
        if self.store.add(key, 1) == self.world:
            self.store.set(key + "_done", "1")
        self.store.wait([key + "_done"], self.timeout)
        if self.local_rank == 0:
            logger.info(f"[twin] instance {self.instance}: barrier {tag!r} #{k} passed in {time.time() - t0:.2f} s")

    # ---- the per-iteration verdict
    def decide(self, batch: int, context: int, can_pad: bool) -> Step:
        """Exchange this iteration's batch with the counterpart and return the common verdict (``Step``)."""
        lo, hi = self.band
        if self.gone:
            # The other instance left (shut down): this one runs alone from here on.
            eager = _LOCKSTEP_GRAPHS and batch > 0 and context == 0 and lo <= batch <= hi
            return Step(False, batch, False, eager, self.seq)
        t0 = time.perf_counter()
        try:
            peer = self._swap([batch, context, self.seq, self.iterations, int(can_pad), 0, 0, 0])
        except (ConnectionError, OSError) as exc:
            # The other instance's process is gone without a farewell (killed): run alone rather than fail here; a
            # model exchange armed in the same step would time out on its own.
            logger.warning(f"[twin] instance {self.instance} rank {self.local_rank}: the pair channel failed ({exc!r}); "
                           "running alone")
            self.gone = True
            return self.decide(batch, context, can_pad)
        self.exchange_us.append((time.perf_counter() - t0) * 1e6)
        self.iterations += 1
        pb, pc, pseq, _, pcan, *_ = peer
        if pb < 0:
            self.gone = True
            logger.info(f"[twin] instance {self.instance} rank {self.local_rank}: the other instance left; alone now")
            return self.decide(batch, context, can_pad)
        if pseq != self.seq:
            raise RuntimeError(f"twin lockstep: lockstep forwards diverged (this side {self.seq}, the other {pseq})")
        big = max(batch, pb)
        pure = context == 0 and pc == 0
        lockstep = pure and big > 0 and lo <= big <= hi and (batch > 0 or can_pad) and (pb > 0 or pcan)
        if lockstep:
            self.seq += 1
            self.lockstep_steps += 1
            step = Step(True, big, batch == 0, False, self.seq)
            if batch == 0:
                self.pads += 1
            if self._trace is not None:
                self._trace.append(f"{self.seq} {self.iterations} {batch} {pb} {big}")
        else:
            eager = _LOCKSTEP_GRAPHS and batch > 0 and context == 0 and lo <= batch <= hi
            self.eager_steps += int(eager)
            self.both_idle += int(big == 0)
            step = Step(False, batch, False, eager, self.seq)
        if self._report_every and self.iterations % self._report_every == 0:
            self.report()
        return step

    def begin_loop(self) -> None:
        """An executor loop starts (the KV-estimation run's, then the serving one's): both instances start it together,
        from a clean pairing (each loop's farewell ends it)."""
        set_step(None)
        self.barrier("loop")
        self.gone = False
        self.seq = 0
        self.iterations = 0

    def leave(self) -> None:
        """Tell the other instance this one stops iterating (its executor loop ends): it goes on alone."""
        set_step(None)
        if self.gone:
            return
        self.gone = True
        try:
            self._swap([-1, 0, self.seq, self.iterations, 0, 0, 0, 0])
        except Exception as exc:  # noqa: BLE001  (the other side may be gone already)
            logger.warning(f"[twin] leave: {exc!r}")
        self.report()

    def report(self) -> None:
        if self._trace:
            with open(self._trace_path, "a") as f:
                f.write("\n".join(self._trace) + "\n")
            self._trace.clear()
        if not self.exchange_us or self.local_rank != 0:
            return
        xs = sorted(self.exchange_us)
        logger.info(
            f"[twin] instance {self.instance}: {self.iterations} iterations, {self.lockstep_steps} lockstep forwards "
            f"({self.pads} padded here), {self.eager_steps} eager alone, {self.both_idle} both idle; exchange "
            f"p50 {statistics.median(xs):.0f} us p90 {xs[int(0.9 * (len(xs) - 1))]:.0f} us p99 "
            f"{xs[int(0.99 * (len(xs) - 1))]:.0f} us ({self.channel})")
        self.exchange_us.clear()


def get(local_rank: Optional[int] = None, local_size: Optional[int] = None) -> Optional[Twin]:
    """This process's ``Twin`` (built on the first call, which every process of both instances makes), or None when
    ``TRTLLM_TWIN_LOCKSTEP`` is off."""
    global _TWIN
    if not enabled():
        return None
    if _TWIN is None:
        if local_rank is None or local_size is None:
            from tensorrt_llm._utils import mpi_comm

            comm = mpi_comm()
            local_rank, local_size = comm.Get_rank(), comm.Get_size()
        _TWIN = Twin(local_rank, local_size)
    return _TWIN
