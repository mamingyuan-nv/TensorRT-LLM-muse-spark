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
"""kv_pool/directory.py's caps on what pool-full (keep_on_gen in pull_lazy) keeps on a generation rank, whatever its
room (A02 S1 2221403: 7 ranks 90-95 % kept, oldest holds 1,264-1,581 s, nothing demoted for minutes):
- the age cap (item 11c, keep_max_age_s, 300 s): a chain kept that long after its decode ended is taken -- demoted
  when the host can take it, else dropped by the keep's age rule -- and a younger one stays kept."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only

PAGE = 1 << 20  # a FA page (block) here: 2 grains
GIB = float(1 << 30)


def pool(pullers=("m0", ), **options) -> Pool:
    """pull_lazy with keep_on_gen, FA low water 2 pages and no band (a report with 50 of 100 free is never short),
    no quiet windows; `pullers`: the machines landing pulls (m1's arena holds no end: no host LRU tail there)."""
    options.setdefault("quiet_s", 0.0)
    options.setdefault("keep_on_gen", True)
    options.setdefault("demote_small_tokens", 0)
    options.setdefault("keep_low_water_gib", 2 * PAGE / GIB)
    options.setdefault("keep_early_band_gib", 0.0)
    return Pool(gen_writeback="pull_lazy", pullers=pullers, **options)


def finished(p: Pool, rid: str, n: int = 8, gen: int = 0, first_page: int = 0) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen, generation=1, pages={"1": list(range(first_page, first_page + n))})
    return c


def room(p: Pool, gen: int = 0, *, total=100, free=50, held=0, held_pages=0):
    p.send({"op": "room", "peer": f"gen{gen}", "total_pages": total, "free_pages": free, "need_pages": 0,
            "held_finished_pages": held_pages, "win_total_pages": 0, "win_free_pages": 0, "win_need_pages": 0,
            "win_held_finished_pages": 0, "held_finished": held})


def pulled(p: Pool, rid: str) -> list:
    return [m for d, m, _ in p.box if d.startswith("mv:") and m["op"] == "pull" and m["rid"] == rid]


def released(p: Pool, rid: str, gen: int = 0) -> list:
    return [r for d, m, _ in p.box if d == f"gen{gen}" and m["op"] == "landed" and m.get("rid") == rid
            for r in m["tasks"]]


# ---- 11c: the age cap


@pytest.mark.parametrize("cap", [300.0, 0.0])
def test_a_chain_kept_past_the_age_cap_is_demoted_and_a_younger_one_stays(cap):
    """"old" ended at t, "new" 200 s later; the room is never short. 301 s after "old" ended it is demoted (pulled)
    and "new" (101 s) stays kept; with no cap both stay."""
    p = pool(keep_max_age_s=cap)
    finished(p, "old")
    p.t += 200.0
    finished(p, "new", first_page=10)
    room(p, held=2, held_pages=16)
    p.tick(99.0)
    assert not pulled(p, "old") and p.d.keep_mark("old") == "held"  # (299 s: not yet)
    p.tick(2.0)
    if cap == 0.0:
        assert p.d.keep_mark("old") == p.d.keep_mark("new") == "held" and not p.d.counts.get("keep_age_chains")
        return
    assert p.d.keep_mark("old") == "demoting" and pulled(p, "old") and p.d.counts["keep_age_chains"] == 1
    assert p.d.counts["keep_demoted_chains"] == 1 and not p.d.counts.get("keep_dropped_chains")
    assert p.d.keep_mark("new") == "held" and not pulled(p, "new")
    assert p.d.keep_stats()["age_chains"] == 1 and p.d.keep_stats()["max_age_s"] == cap


def test_a_chain_past_the_age_cap_the_host_cannot_take_is_dropped():
    """The only puller m1 has no end to give way and its arena is smaller than "big" (72 pages): past the cap "big" is
    dropped -- its rank told to release every block (lost) -- and "small" stays kept."""
    p = pool(pullers=("m1", ))
    c = finished(p, "big", n=72)
    finished(p, "small", n=4, first_page=100)
    room(p, held=2, held_pages=76, total=200, free=100)
    p.tick(301.0)
    assert p.d.counts["keep_age_chains"] == 2  # (both ended at t: both past the cap)
    p2 = pool(pullers=("m1", ))
    c = finished(p2, "big", n=72)
    p2.t += 100.0
    finished(p2, "small", n=4, first_page=100)
    room(p2, held=2, held_pages=76, total=200, free=100)
    p2.tick(201.0)
    assert p2.d.counts["keep_age_chains"] == 1 and p2.d.counts["keep_dropped_chains"] == 1
    assert not pulled(p2, "big") and p2.d.keep_mark("big") is None and p2.seg(c, 0) is None
    assert sum(r[2] for r in released(p2, "big") if r[-1] == "lost") == 72
    assert p2.d.keep_mark("small") == "held"

