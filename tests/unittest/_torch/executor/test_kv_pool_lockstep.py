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
"""The KV pool lockstep channel (``TRTLLM_KV_POOL_LOCKSTEP=1``) on the per-iteration request-count broadcast.

Two ranks of an attention-TP server, through the real ``RequestBroadcaster``:

- every rank's ``apply_lockstep`` gets rank 0's ``lockstep_payload`` bytes (None when it had none) at the same
  iteration, and the broadcast still delivers the same requests to both ranks;
- the payload length rides the count probe (two int64 values, no extra collective); the payload itself is broadcast
  only when it is non-empty;
- with the channel off the probe is today's single int64 and nothing else crosses the ranks.

``test_round_trip_two_mpi_ranks`` runs the same schedule over real MPI (``MPIDist``: ``Bcast`` for the probe,
``safe_broadcast`` for the payload, chunked past 4 MiB). It needs two MPI ranks
(``mpirun -n 2 python -m pytest <this file>`` or ``srun -n 2 --mpi=pmix ...``) and is skipped otherwise. The other
tests replay rank 0's messages on rank 1 in one process.

Also: the executor wires the channel only when the switch declared it (``kv_hooks.lockstep_declared``), on an
attention-TP server without pipeline parallelism, with hooks that implement both methods; ``OPTIONAL_METHODS`` names
the two methods only with the switch on.
"""

from __future__ import annotations

import contextlib
import importlib
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import kv_hooks
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
from tensorrt_llm.bindings import executor as trtllm

pytestmark = pytest.mark.cpu_only

# (requests rank 0 takes in, rank 0's lockstep payload) per iteration; b"" counts as no payload
_BIG = bytes(np.random.default_rng(7).integers(0, 256, size=(5 << 20) + 13, dtype=np.uint8))
SCHEDULE = [
    (0, None),
    (0, b"\x01claim r7 slots 3,4"),
    (3, None),
    (2, b"\x00" * 1000),
    (0, _BIG),
    (1, b""),
    (0, b"\xff"),
]


class _HangDetector:
    def pause(self):
        return contextlib.nullcontext()


class _Bus:
    def __init__(self):
        self.messages = []


class _ReplayDist:
    """One rank of a 2-rank attention-TP group over a ``_Bus``: rank 0 runs first and only sends, rank 1 replays what
    it sent in the same order; what crosses ranks is pickled, the root keeps its own objects."""

    has_pp = False

    def __init__(self, bus, rank):
        self.bus, self.rank, self.tp_rank, self.tp_size, self.world_size = bus, rank, rank, 2, 2
        self.cursor = 0
        self.calls = []

    def _recv(self, kind):
        got, payload = self.bus.messages[self.cursor]
        self.cursor += 1
        assert got == kind, f"rank {self.rank} entered {kind}, rank 0 sent {got}"
        return payload

    def broadcast_int64(self, values, root=0):
        values = np.asarray(values, dtype=np.int64).reshape(-1)
        self.calls.append(("broadcast_int64", len(values)))
        if self.rank == root:
            self.bus.messages.append(("int64", values.copy()))
            return values
        got = self._recv("int64")
        assert len(got) == len(values), "the ranks disagree on the probe's length"
        return got.copy()

    def broadcast(self, obj, root=0):
        self.calls.append(("broadcast", None))
        if self.rank == root:
            self.bus.messages.append(("obj", pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)))
            return obj
        return pickle.loads(self._recv("obj"))


def _items(it, n):
    out = []
    for k in range(n):
        req = trtllm.Request(input_token_ids=[11 + it, 12, 13 + k], max_tokens=4)
        req.py_conversation_params = None
        out.append(RequestQueueItem(100 * it + k, req))
    return out


def _drive(broadcaster, rank, schedule, on):
    """Run ``schedule`` through ``broadcaster``: [(iteration, request ids received, payload applied)]."""
    seen = []
    state = {"it": 0}

    def payload_fn():
        assert rank == 0, "lockstep_payload is rank 0's"
        return schedule[state["it"]][1]

    def apply_fn(payload):
        seen.append(("apply", state["it"], payload))

    broadcaster.lockstep = (payload_fn, apply_fn) if on else None
    out = []
    for it, (n, _) in enumerate(schedule):
        state["it"] = it
        new, _py = broadcaster.broadcast(_items(it, n) if rank == 0 else [])
        out.append((it, [item.id for item in new]))
    return out, seen


def _expected_applied(schedule):
    return [("apply", it, p if p else None) for it, (_, p) in enumerate(schedule)]


@pytest.mark.parametrize("on", [True, False])
def test_round_trip_two_ranks(on):
    bus = _Bus()
    dists = [_ReplayDist(bus, r) for r in range(2)]
    results = [_drive(RequestBroadcaster(d, _HangDetector()), r, SCHEDULE, on) for r, d in enumerate(dists)]
    (got0, seen0), (got1, seen1) = results
    assert got0 == got1 == [(it, [100 * it + k for k in range(n)]) for it, (n, _) in enumerate(SCHEDULE)]
    if on:
        assert seen0 == seen1 == _expected_applied(SCHEDULE)
    else:
        assert seen0 == seen1 == []
    # the probe: two values with the channel, one without; a payload broadcast only for non-empty payloads; then
    # the requests' own broadcast when there are any
    expected = []
    for n, p in SCHEDULE:
        expected.append(("broadcast_int64", 2 if on else 1))
        if on and p:
            expected.append(("broadcast", None))
        if n:
            expected.append(("broadcast", None))
    assert dists[0].calls == dists[1].calls == expected
    assert dists[1].cursor == len(bus.messages)


def test_rank0_payload_reaches_every_rank_unchanged():
    """Rank 1's own lockstep_payload is never asked; it applies rank 0's bytes, equal byte for byte."""
    bus = _Bus()
    applied = {0: [], 1: []}
    for r in range(2):
        br = RequestBroadcaster(_ReplayDist(bus, r), _HangDetector())
        br.lockstep = ((lambda: _BIG) if r == 0 else (lambda: pytest.fail("rank 1 built a payload")),
                       applied[r].append)
        br.broadcast([])
    assert applied[0] == applied[1] == [_BIG]
    assert applied[1][0] is not _BIG  # rank 1's came over the wire


def _executor_stub(*, hooks, adp=False, tp=8, pp=False):
    ex = SimpleNamespace(_kv_hooks=hooks, enable_attention_dp=adp,
                         dist=SimpleNamespace(tp_size=tp, has_pp=pp),
                         request_broadcaster=RequestBroadcaster(SimpleNamespace(), _HangDetector()))
    return ex


class _Hooks:
    def __init__(self):
        self.calls = []

    def lockstep_payload(self):
        self.calls.append("payload")
        return b"p"

    def apply_lockstep(self, payload):
        self.calls.append(("apply", payload))


@pytest.fixture
def declared(monkeypatch):
    monkeypatch.setattr(kv_hooks, "OPTIONAL_METHODS", kv_hooks.OPTIONAL_METHODS + kv_hooks.LOCKSTEP_METHODS)


def test_wired_only_when_declared_on_attention_tp(declared):
    hooks = _Hooks()
    ex = _executor_stub(hooks=hooks)
    PyExecutor._wire_kv_pool_lockstep(ex)
    payload_fn, apply_fn = ex.request_broadcaster.lockstep
    assert payload_fn() == b"p"
    apply_fn(b"q")
    assert hooks.calls == ["payload", ("apply", b"q")]
    assert ex.request_broadcaster.lockstep_sub is not None


@pytest.mark.parametrize("shape", [dict(adp=True), dict(tp=1), dict(pp=True), dict(no_hooks=True),
                                   dict(partial_hooks=True)])
def test_not_wired_where_it_cannot_run(declared, shape):
    hooks = None if shape.get("no_hooks") else (SimpleNamespace(lockstep_payload=lambda: None)
                                                if shape.get("partial_hooks") else _Hooks())
    ex = _executor_stub(hooks=hooks, adp=shape.get("adp", False), tp=shape.get("tp", 8), pp=shape.get("pp", False))
    PyExecutor._wire_kv_pool_lockstep(ex)
    assert ex.request_broadcaster.lockstep is None


def test_not_wired_when_off():
    if kv_hooks.lockstep_declared():
        pytest.skip(f"{kv_hooks.LOCKSTEP_ENV}=1 in this environment")
    ex = _executor_stub(hooks=_Hooks())
    PyExecutor._wire_kv_pool_lockstep(ex)
    assert ex.request_broadcaster.lockstep is None


def test_declaration_follows_the_switch(monkeypatch):
    base = ("reclaimable_pages", "on_kv_deficit", "held_prompt_tokens", "on_ctx_pass", "ctx_parked")
    try:
        monkeypatch.delenv(kv_hooks.LOCKSTEP_ENV, raising=False)
        assert importlib.reload(kv_hooks).OPTIONAL_METHODS == base  # off: exactly today's tuple
        assert not kv_hooks.lockstep_declared()
        monkeypatch.setenv(kv_hooks.LOCKSTEP_ENV, "1")
        assert importlib.reload(kv_hooks).OPTIONAL_METHODS == base + ("lockstep_payload", "apply_lockstep")
        assert kv_hooks.lockstep_declared()
    finally:
        monkeypatch.undo()
        importlib.reload(kv_hooks)


def _two_mpi_ranks() -> bool:
    try:
        from mpi4py import MPI
    except ImportError:
        return False
    return MPI.COMM_WORLD.Get_size() == 2


@pytest.mark.skipif(not _two_mpi_ranks(), reason="needs two MPI ranks (mpirun -n 2 / srun -n 2 --mpi=pmix)")
def test_round_trip_two_mpi_ranks():
    """The same schedule over real MPI, channel on then off. Each rank records what it saw; the ranks compare only
    after the last collective (allgather), so a failing check cannot leave the other rank waiting."""
    from mpi4py import MPI

    from tensorrt_llm._torch.distributed.communicator import MPIDist
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    dist = MPIDist(Mapping(world_size=2, rank=rank, tp_size=2))
    br = RequestBroadcaster(dist, _HangDetector())
    on_got, on_seen = _drive(br, rank, SCHEDULE, on=True)
    off_got, off_seen = _drive(br, rank, SCHEDULE, on=False)
    everyone = comm.allgather((on_got, on_seen, off_got, off_seen))
    want_got = [(it, [100 * it + k for k in range(n)]) for it, (n, _) in enumerate(SCHEDULE)]
    for r, (g_on, s_on, g_off, s_off) in enumerate(everyone):
        assert g_on == want_got and g_off == want_got, f"rank {r}: requests"
        assert s_on == _expected_applied(SCHEDULE), f"rank {r}: applied payloads"
        assert s_off == [], f"rank {r}: applied with the channel off"
