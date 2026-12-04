# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor's context land wait (TRTLLM_SCHED_CTX_LAND_WAIT_MS=<W>, default off).

Drives the real ``_init_ctx_land_wait`` / ``_ctx_land_wait`` on an executor built without ``__init__``, with
``is_parked_context`` and the CUDA event replaced by fakes driven by a fake clock. Covered: off (and during warm-up)
nothing waits; a parked request that lands while the step in flight runs ends the wait ("ready"); the GPU draining
first ends it ("drain"); a request parked for W ms since a wait first saw it is not waited for any more ("deadline",
and no wait at all once every parked request is past W); requests that stop being parked leave the first-seen table;
a bad value raises.
"""

from types import SimpleNamespace

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as pe

pytestmark = pytest.mark.cpu_only

KNOB = "TRTLLM_SCHED_CTX_LAND_WAIT_MS"


class _Clock:
    """time.monotonic / time.sleep of the module under test: sleep advances the clock and runs the scheduled
    callbacks (a landing finishes, the GPU drains) whose time has come."""

    def __init__(self):
        self.t = 100.0
        self.at = []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s
        for when, fn in list(self.at):
            if when <= self.t:
                fn()
                self.at.remove((when, fn))


class _Event:
    done = False
    recorded = 0

    def record(self):
        type(self).recorded += 1

    def query(self):
        return type(self).done


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(pe, "time", SimpleNamespace(monotonic=c.monotonic, sleep=c.sleep, time=c.monotonic))
    _Event.done = False
    _Event.recorded = 0
    monkeypatch.setattr(pe.torch.cuda, "Event", _Event)
    monkeypatch.setattr(pe, "is_parked_context", lambda req: req.parked)
    monkeypatch.delenv(KNOB, raising=False)
    return c


def _executor(monkeypatch, ms, requests):
    if ms is not None:
        monkeypatch.setenv(KNOB, str(ms))
    ex = object.__new__(pe.PyExecutor)
    ex._is_warmup = False  # the property setter reaches the model engine (absent on this stub)
    ex.active_requests = requests
    ex._init_ctx_land_wait()
    return ex


def _req(rid, parked=True):
    return SimpleNamespace(py_request_id=rid, parked=parked)


def test_off_and_warmup_do_not_wait(clock, monkeypatch):
    r = _req(1)
    ex = _executor(monkeypatch, None, [r])
    ex._ctx_land_wait()
    assert clock.t == 100.0 and _Event.recorded == 0
    ex = _executor(monkeypatch, 400, [r])
    ex._is_warmup = True
    ex._ctx_land_wait()
    assert clock.t == 100.0 and _Event.recorded == 0


def test_waits_until_the_parked_request_lands(clock, monkeypatch):
    r, other = _req(1), _req(2, parked=False)
    ex = _executor(monkeypatch, 400, [r, other])
    clock.at.append((100.12, lambda: setattr(r, "parked", False)))
    ex._ctx_land_wait()
    assert 0.119 < clock.t - 100.0 < 0.122
    st = ex._ctx_land_wait_stats
    assert (st["waits"], st["by_ready"], st["requests"], st["readied"]) == (1, 1, 1, 1)
    ex._ctx_land_wait()  # the next pass: it is no longer parked, so it leaves the first-seen table; no wait
    assert ex._ctx_land_wait_seen == {} and ex._ctx_land_wait_stats["waits"] == 1


def test_gpu_drain_ends_the_wait(clock, monkeypatch):
    r = _req(1)
    ex = _executor(monkeypatch, 400, [r])
    clock.at.append((100.05, lambda: setattr(_Event, "done", True)))
    ex._ctx_land_wait()
    assert 0.049 < clock.t - 100.0 < 0.052
    st = ex._ctx_land_wait_stats
    assert (st["by_drain"], st["readied"]) == (1, 0)
    assert ex._ctx_land_wait_seen == {1: 100.0}  # still parked: first seen at the wait's start


def test_per_request_limit_counts_from_first_seen(clock, monkeypatch):
    r = _req(1)
    ex = _executor(monkeypatch, 400, [r])
    clock.at.append((100.3, lambda: setattr(_Event, "done", True)))
    ex._ctx_land_wait()  # waited 0.3 s, the GPU drained
    _Event.done = False
    ex._ctx_land_wait()  # 0.1 s left for this request
    assert 0.399 < clock.t - 100.0 < 0.402
    assert ex._ctx_land_wait_stats["by_deadline"] == 1
    t = clock.t
    ex._ctx_land_wait()  # past its limit: not waited for, no event
    assert clock.t == t and ex._ctx_land_wait_stats["waits"] == 2


def test_new_parked_request_is_waited_for_while_an_old_one_is_not(clock, monkeypatch):
    old, new = _req(1), _req(2)
    ex = _executor(monkeypatch, 400, [old])
    ex._ctx_land_wait_seen = {1: 99.0}  # parked for 1 s already
    ex.active_requests = [old, new]
    clock.at.append((100.08, lambda: setattr(new, "parked", False)))
    ex._ctx_land_wait()
    assert 0.079 < clock.t - 100.0 < 0.082
    st = ex._ctx_land_wait_stats
    assert (st["requests"], st["readied"], st["by_ready"]) == (1, 1, 1)


def test_bad_value_raises(clock, monkeypatch):
    for bad in ("x", "-1"):
        monkeypatch.setenv(KNOB, bad)
        ex = object.__new__(pe.PyExecutor)
        with pytest.raises(ValueError):
            ex._init_ctx_land_wait()
