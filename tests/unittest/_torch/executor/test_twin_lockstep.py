# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""twin_lockstep's per-iteration verdict (``Twin.decide``) on two sides joined by a socket pair (no store, no GPU)."""

import socket
import threading

import pytest

from tensorrt_llm._torch.pyexecutor import twin_lockstep as tl


def _pair(band=(8, 31), lockstep_graphs=True):
    tl.set_lockstep_graphs(lockstep_graphs)
    a_sock, b_sock = socket.socketpair()
    sides = []
    for inst, sock in ((0, a_sock), (1, b_sock)):
        t = object.__new__(tl.Twin)
        t.instance, t.local_rank, t.local_size = inst, 0, 8
        t.channel, t._sock, t._pair_pg = "socket", sock, None
        t.band = band
        t.exchange_us, t.gone, t.seq, t.iterations = [], False, 0, 0
        t.lockstep_steps = t.pads = t.eager_steps = t.both_idle = 0
        t._report_every, t._trace = 0, None
        sides.append(t)
    return sides


def _decide_both(a, b, row_a, row_b):
    out = {}

    def run(side, key, row):
        out[key] = side.decide(*row)

    th = threading.Thread(target=run, args=(b, "b", row_b))
    th.start()
    run(a, "a", row_a)
    th.join(5)
    return out["a"], out["b"]


@pytest.mark.parametrize(
    "row_a,row_b,lockstep,pad_a,pad_b,eager_a,eager_b,pad_batch",
    [
        ((0, 0, True), (0, 0, True), False, False, False, False, False, 0),  # both idle: no forward
        ((0, 0, True), (12, 0, True), True, True, False, False, False, 12),  # idle side pads
        ((10, 0, True), (20, 0, True), True, False, False, False, False, 20),  # both pad to the larger
        ((10, 0, True), (20, 2, True), False, False, False, True, False, 10),  # context on one side: alone
        ((4, 0, True), (6, 0, True), False, False, False, False, False, 4),  # below the band: alone, graphs
        ((0, 0, False), (12, 0, True), False, False, False, False, True, 0),  # cannot pad: the other runs alone
    ],
)
def test_verdicts(row_a, row_b, lockstep, pad_a, pad_b, eager_a, eager_b, pad_batch):
    a, b = _pair()
    sa, sb = _decide_both(a, b, row_a, row_b)
    assert sa.lockstep == sb.lockstep == lockstep
    assert (sa.pad_dummy, sb.pad_dummy) == (pad_a, pad_b)
    assert (sa.force_eager, sb.force_eager) == (eager_a, eager_b)
    if lockstep:
        assert sa.pad_batch == sb.pad_batch == pad_batch and sa.seq == sb.seq == 1
    else:
        assert sa.pad_batch == pad_batch


def test_divergence_raises():
    a, b = _pair()
    b.seq = 3
    with pytest.raises(RuntimeError, match="diverged"):
        _decide_both(a, b, (10, 0, True), (10, 0, True))


def test_farewell():
    a, b = _pair()
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("b", b.decide(10, 0, True)))
    th.start()
    a.leave()
    th.join(5)
    assert a.gone and b.gone
    assert not out["b"].lockstep and out["b"].force_eager
    # alone from here on: no exchange
    assert not b.decide(12, 0, True).lockstep


def test_no_forced_eager_without_lockstep_graphs():
    a, b = _pair(lockstep_graphs=False)
    sa, sb = _decide_both(a, b, (10, 0, True), (20, 2, True))
    assert not sa.lockstep and not sa.force_eager and not sb.force_eager
