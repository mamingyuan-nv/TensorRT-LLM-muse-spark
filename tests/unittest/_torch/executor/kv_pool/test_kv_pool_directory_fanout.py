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
"""kv_pool on CPU: the directory's start-up fan-out of the gen sources.

A generation rank's hello carries its NIXL agent description, 1.27 MB for a 188.9 GiB pool (2216763 / 2212629's
recordings). The directory pushed each to every mover, packed once per mover, and answered every hello -- context
and generation ranks' too -- with every gen source so far, which only the movers read: 2216763 (11 nodes, 16 gen
ranks, 11 movers) sent 617 MB at its start, a generation rank's answer up to 20.8 MB, and each partial send copied
the rest of its frame. Now only a mover's answer carries the sources."""

__extra_import_path__ = ["."]

import ast
import os

import pytest
from directory_fakes import FP, GEN_SOURCE, Pool, kd

pytestmark = pytest.mark.cpu_only

#: The modules of the context and generation ranks' side (and what they share): none may read the sources.
RANK_SIDE = ("ctx_side.py", "gen_side.py", "victim_lender.py", "client.py", "remote.py", "fastpass.py",
             "keep_check.py", "layout.py", "arena.py", "__init__.py")


def test_only_a_movers_hello_answer_carries_the_gen_and_victim_sources():
    p = Pool(victim=True)
    a, _ = p.ask({"op": "hello", "peer": "ctx9", "role": "ctx", "machine": "m0", "numa": 0, "fingerprint": FP})
    assert a["status"] == "ok" and "gen_sources" not in a and "victim_sources" not in a and a["exports"]
    a, _ = p.ask({"op": "hello", "peer": "gen7", "role": "gen", "machine": "m1", "instance": "g", "rank": 7,
                  "numa": 0, "fingerprint": FP, "gen_source": dict(GEN_SOURCE, name="gen7")})
    assert a["status"] == "ok" and "gen_sources" not in a and "victim_sources" not in a and "gen_writeback" in a
    a, _ = p.ask({"op": "hello", "peer": "mv:m9", "role": "mover", "machine": "m9", "fingerprint": FP})
    assert set(a["gen_sources"]) == {"g/0", "g/1", "g/7"} and a["victim_sources"] == {}


def test_no_context_or_generation_rank_reads_the_sources():
    """The answers above dropped them; nothing on the ranks' side may want them: no module of it names the fields."""
    here = os.path.dirname(os.path.abspath(kd.__file__))
    named = {}
    for name in RANK_SIDE:
        path = os.path.join(here, name)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path).read(), path)
        hits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and n.value in ("gen_sources", "victim_sources")]
        if hits:
            named[name] = hits
    assert named == {}, f"the ranks' side names the movers' sources: {named}"
