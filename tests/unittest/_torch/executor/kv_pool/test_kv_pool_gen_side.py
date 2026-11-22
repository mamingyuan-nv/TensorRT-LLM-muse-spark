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
"""The generation side of the unified KV pool (kv_pool/gen_side.py) on CPU, against the real in-process Directory
and a mover that checks every landing with the real Mover over the arenas' bytes (gen_fakes.GenWorld):
- end to end: hand-off, the pre-copy plan when due, copy-engine D2H straight into the planned grains (this machine
  and the context machine), `copied`, the movers' checks, `landed`, the pages freed; a refused landing retried on new
  grains while the pages are kept (I2); an exit that bypasses the hold caught by the audit;
- stream order, each wait with the ablation that must fail: `copied` only after the batch's copies ran, a page freed
  only after its landing;
- holds end only by `landed`: never on a timer; a row about an earlier plan's task (a stale version) changes nothing
  (I1);
- the per-step quota: the same on every rank of an instance whatever its load, holds or deficits (I9), and the
  executor's work per step bounded, counted by calls;
- the schedule: a long decode's pre-copy starts at its finish less its bytes over the quota less the lead, re-checked
  as the measured rate moves; a short decode (spec 2.2 rule 5's case) starts at once;
- admission: a refused admission's deficit reorders the held tails (earliest landing first), drops none, changes no
  quota;
- the free-path audit, every exit: finished, cancelled, error (pre-copied through the hold), transfer timeout and
  not-received (`lost`, nothing copied), a free that bypasses the hold (caught, `lost`, counted; strict raises),
  dummies (never registered), speculative rollback (pages past the prompt's full blocks are never read), shutdown
  (what did not land is `lost`)."""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, xxh3  # noqa: E402
from gen_fakes import PAGE, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def landed_all(w, rid):
    """Every block of `rid` is host-owned and its arena bytes are what the request's pages held at hand-off."""
    got = w.landed_bytes(rid)
    return sorted(got) == list(range(len(w.data[rid]))) and all(got[b] == d for b, d in enumerate(w.data[rid]))


# ---------------------------------------------------------------------------------------------------------------
# end to end


def test_end_to_end_hand_off_plan_copied_landed_release_with_a_retry_and_a_bypassing_exit(world):
    w = world(pages_per_step=4, lead_s=0.1)
    req = w.request(7, blocks=10, max_new=40)  # a 2 s decode: its pre-copy is due 1.6 s after the hand-off
    w.receive(req)
    w.movers["m1"].corrupt = 1  # the first check on this machine finds a page one bit off: refused, retried
    w.movers["m0"].corrupt = 1  # ... and on the context machine
    w.step(20)
    assert not w.clients[0].ops("precopy_plan")  # not due yet: no grain is reserved before it is
    w.until(lambda: landed_all(w, 7))
    plans = w.clients[0].ops("precopy_plan")
    assert plans and all(set(p) == {"rid", "gen", "pages"} for p in plans) and plans[0]["gen"] == ["g", 0, 7]
    machines = {t[4] for _, m in w.router.log if m.get("op") == "precopy_plan" for t in m.get("tasks", ())}
    assert machines == {"m0", "m1"}  # global placement: this machine's arena and the context machine's
    assert w.pool.counts.get("landed_retry", 0) >= 1 and w.d.counts.get("refused_mismatch", 0) >= 1
    assert w.violations() == [] and w.kvms[0].early == []
    assert w.terminate(req) and w.kvms[0].freed  # everything landed: freed at its end, no hold
    w.pool.pump()  # the pool thread tells the directory
    assert w.clients[0].ops("gen_end")[-1] == {"rid": "7", "gen": ["g", 0, 7]}
    assert w.pool.counts.get("held", 0) == 0 and "7" in w.d.tombs

    # A second request leaves through a path that bypasses the hold: the audit finds it, it reports `lost`.
    req2 = w.request(8, blocks=6, max_new=400)
    w.receive(req2)
    w.step(2)
    w.kvms[0].free(8)  # e.g. a direct free_resources
    w.step(int(gs.AUDIT_PERIOD_S / 0.05) + 1)
    assert w.pool.counts["freed_untaken"] == 1 and w.pool.counts["audit_violations"] == 1
    lost = w.clients[0].ops("lost")
    assert lost == [{"rid": "8", "why": "freed_untaken", "side": "gen", "drained": True}]
    assert "8" in w.d.tombs and not w.pool.take(req2, w.kvms[0])  # its end later: as usual, nothing twice
    w.pool.pump()
    assert len(w.clients[0].ops("lost")) == 1


def test_a_request_ending_before_its_copies_landed_is_held_until_landed_then_released(world):
    w = world(pages_per_step=2, lead_s=0.0)
    req = w.request(9, blocks=8, max_new=2)  # a short decode: due at once, 4 steps of copies
    w.receive(req)
    w.step(1)
    assert w.pool.counts["short"] == 1 and w.clients[0].ops("precopy_plan")
    assert not w.terminate(req)  # it ends now: held
    assert w.pool.holds_pages() and w.pool.counts["held"] == 1
    freed = []
    w.until(lambda: freed.extend(w.step()) or freed)
    assert freed == [9] and landed_all(w, 9) and w.kvms[0].early == []
    assert w.pool.counts["released"] == 1 and not w.pool.holds_pages()
