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
"""Long prefills (kv_pool/directory.py, I52; gap audit #1: GL16-11 2116487, 1,937 of 112,172 requests prefilled for
over 30 s, p99 59.5 s, the longest 701 s; 993 scored requests resumed on their ends). A context rank's window and FA
writes have no wall-clock deadline while their request has not handed off (`write_cap_s`, 30 min, at most: counted
write_cap_timeouts); its hand-off makes them due win_timeout_s later. A request that has not handed off is not
expired while its writer lives and it has grants, its window or tasks in flight; one expired has its planned writes'
grains quarantined to its writer, never freed under its writes -- and a late hand-off of it frees them. A window
write that times out is counted by how long after its bind (failed_win_timeout_bind_<le30s|le120s|le600s|gt600s)."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only


def bound(p: Pool, rid: str = "r1", n: int = 8):
    c = chain(rid, n)
    p.lookup(rid, c)
    b, _ = p.bind(rid, 0)
    assert b["write"], b
    return c, b


def wait(p: Pool, seconds: float, step: float = 10.0) -> None:
    left = seconds
    while left > 0:
        p.tick(min(step, left))
        left -= step


@pytest.mark.parametrize("prefill_s", [130.0, 200.0, 701.0])
def test_a_long_prefill_registers_its_end(prefill_s):
    p = Pool()
    c, b = bound(p)
    wait(p, prefill_s)
    assert "r1" in p.d.reqs and p.d.tasks.get(b["write"]["task"]) is not None
    p.sign("r1", c, 0, 8)
    p.win("r1", b["write"])
    p.handoff("r1", c, 0)
    assert p.unit(c, 8) is not None and not p.d.counts.get("lost_req_expired")


def test_with_the_old_deadlines_it_registers_none():
    """I52 ablated: the window write timed out 30 s after its bind, the request expired at 120 s, its grains free."""
    p = Pool(ablate=("I52", ))
    c, b = bound(p)
    wait(p, 130.0)
    assert p.d.counts.get("failed_win_timeout") == 1 and p.d.counts.get("lost_req_expired") == 1
    assert "r1" not in p.d.reqs
    p.sign("r1", c, 0, 8)
    p.win("r1", b["write"])
    p.handoff("r1", c, 0)
    assert p.unit(c, 8) is None


def test_the_hand_off_makes_the_writes_due():
    p = Pool()
    c, b = bound(p)
    wait(p, 200.0)
    p.sign("r1", c, 0, 8)
    p.handoff("r1", c, 0)  # its window never reported
    wait(p, p.d.win_timeout_s + 1.0, step=1.0)
    assert p.d.counts.get("failed_win_timeout") == 1 and p.d.counts.get("failed_win_timeout_bind_le600s") == 1
    assert p.unit(c, 8) is None and not p.d.counts.get("write_cap_timeouts")


def test_a_request_that_writes_nothing_expires_as_before():
    p = Pool()
    p.lookup("r1", chain("r1", 8))
    wait(p, p.d.lookup_ttl_s + 10.0)
    assert "r1" not in p.d.reqs and p.d.counts.get("lost_req_expired") == 1


def test_a_writer_that_never_says_is_given_up_at_the_cap_quarantined_to_it():
    """Nothing for write_cap_s: its window write times out (write_cap_timeouts) and the request, writing nothing now,
    expires -- the grains quarantined to the writer, not freed; its late hand-off frees them."""
    p = Pool(write_cap_s=600.0)
    c, b = bound(p)
    wait(p, 610.0)
    assert p.d.counts.get("write_cap_timeouts") == 1 and p.d.counts.get("lost_req_expired") == 1
    assert p.d.counts.get("failed_win_timeout_bind_le600s") == 1  # (600 s after its bind)
    q = [h for h in p.d.quarantine.get("ctx0", ()) if h.qrid == "r1"]
    assert q and all(h.state == kp.G_QUARANTINED for h in q)
    p.handoff("r1", c, 0)
    assert p.d.counts.get("expired_handoff_unquarantined") == len(q) and not p.d.quarantine.get("ctx0")


def test_quarantined_grains_are_counted_by_why_and_held_now_apart_from_since_the_start():
    """A window write that never reports after its hand-off times out (win_timeout): its grains are quarantined to
    the writer -- quarantined_now names them by why -- until the writer drains the task; quarantined_grains counts
    since the start (GL16 2159715: its 12,936 were 22 such windows of 588 grains, never more than 2 held at once)."""
    p = Pool()
    c, b = bound(p)
    p.sign("r1", c, 0, 8)
    p.handoff("r1", c, 0)
    wait(p, p.d.win_timeout_s + 1.0, step=1.0)
    grains = 2 * p.d.win_grains
    now = p.d.stats()["quarantined_now"]
    assert now == {"grains": grains, "bytes": grains * kp.GRAIN_BYTES, "by_cause": {"win_timeout": grains}}, now
    assert p.d.counts.get("quarantined_grains_win_timeout") == grains
    p.send({"op": "copied", "peer": "ctx0", "rid": "r1", "drained": [b["write"]["task"]]})
    assert p.d.stats()["quarantined_now"] == {"grains": 0, "bytes": 0, "by_cause": {}}
    assert p.d.counts.get("quarantined_grains") == grains  # (since the start)
