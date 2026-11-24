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
"""kv_pool on CPU: a stats line in parts while the directory serves (2220914).

2220914's directory died at its start: "RuntimeError: dictionary changed size during iteration" in _stats_gen -- the
sliced line's loop over the live `self.arenas` dict yielded between arenas, and a rank's pool registration added one
in between. Now the line walks a snapshot (its free / total read with each arena's row: the line adds up), and no
generator of kv_pool yields inside a loop over a live container (an AST rule)."""

__extra_import_path__ = ["."]

import ast
import json
import os

import pytest
from directory_fakes import FP, Pool, chain, device_export, export, kd

pytestmark = pytest.mark.cpu_only

PREFIX = "[kv-pool directory] "


def parts_until_line(d, between=None):
    """The line in parts, a part a step; `between(i)` after part i (inputs the server handles meanwhile)."""
    assert d.stats_begin()
    i, text = 0, None
    while text is None:
        text = d.stats_step(0.0)
        if text is None and between is not None:
            between(i)
        i += 1
    return json.loads(text[len(PREFIX):])


def test_arenas_that_join_and_leave_between_a_lines_parts_never_break_it_and_it_adds_up():
    """2220914 in small: after the line's first arena a mover's arena joins, after its second a rank's device arena
    leaves. The line is the arenas it started with, its grains_free / grains_total the sums of their rows; the next
    line has the new arena and not the gone one. (On 426ad8678f the join raised "RuntimeError: dictionary changed
    size during iteration" at directory.py:7039, 2220914's line, and took the directory down.)"""
    p = Pool(debug=False, stats_sliced=True)
    p.ask({"op": "hello", "peer": "lend0", "role": "ctx", "machine": "m0", "numa": 0, "fingerprint": FP,
           "export": device_export("m0", 3)})
    p.turn("r1", chain("r1", 8))
    before = {a.arena_id if a.owner is not None else f"{a.machine}/{a.numa}" for a in p.d.arenas.values()}

    def between(i):
        if i == 0:  # (the dict grows mid-walk: 2220914's RuntimeError before the fix)
            p.ask({"op": "hello", "peer": "mv:m7", "role": "mover", "machine": "m7", "fingerprint": FP,
                   "export": export("m7", 2, 64)})
            assert ("m7", 0) in p.d.arenas
        elif i == 1:  # (and shrinks)
            p.d.peer_gone("lend0")
            assert ("m0", 65539) not in p.d.arenas

    st = parts_until_line(p.d, between)
    assert set(st["arenas"]) == before and "m0/gpu3" in before and "m7/0" not in before
    assert st["grains_free"] == sum(r["free"] for r in st["arenas"].values())
    assert st["grains_total"] == sum(r["total"] for r in st["arenas"].values())
    assert "stats_errors" not in st["counts"]
    nxt = parts_until_line(p.d)
    assert "m7/0" in nxt["arenas"] and "m0/gpu3" not in nxt["arenas"]
    assert nxt["grains_total"] == sum(r["total"] for r in nxt["arenas"].values())


#: What a loop holding a yield may iterate: a snapshot made there, or a local name (bound to one).
SNAPSHOT_CALLS = {"list", "tuple", "sorted", "range"}


def _own(fn):
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        yield n
        stack.extend(c for c in ast.iter_child_nodes(n)
                     if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)))


def _snapshot(it) -> bool:
    if isinstance(it, ast.Name):
        return True
    if isinstance(it, (ast.List, ast.Tuple, ast.ListComp)):
        return True
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
        if it.func.id in SNAPSHOT_CALLS:
            return True
        if it.func.id in ("enumerate", "zip"):
            return all(_snapshot(a) for a in it.args)
    return False


def live_loops_with_a_yield(src: str, name: str = "<src>"):
    """(line, function, iterable) of every loop of a generator in `src` that yields inside it and iterates anything
    but a snapshot (list / tuple / sorted / range of it, a literal, a local name)."""
    tree = ast.parse(src, name)
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(_own(fn))
        if not any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in nodes):
            continue
        for n in nodes:
            if isinstance(n, (ast.For, ast.AsyncFor)) and not _snapshot(n.iter):
                body = [x for b in n.body for x in _own(ast.Module(body=[b], type_ignores=[]))]
                if any(isinstance(x, (ast.Yield, ast.YieldFrom)) for x in body):
                    out.append((n.lineno, fn.name, ast.unparse(n.iter)))
    return out


def test_no_kv_pool_generator_yields_inside_a_loop_over_a_live_container():
    here = os.path.dirname(os.path.abspath(kd.__file__))
    found = {}
    for name in sorted(os.listdir(here)):
        if name.endswith(".py"):
            with open(os.path.join(here, name)) as f:
                hits = live_loops_with_a_yield(f.read(), name)
            if hits:
                found[name] = hits
    assert found == {}, f"a generator yields while it iterates a live container: {found}"


def test_the_rule_catches_2220914s_loop():
    src = ("def gen(self):\n"
           "    for a in self.arenas.values():\n"
           "        yield\n"
           "    for a in list(self.arenas.values()):\n"
           "        yield\n"
           "    for k, v in st.items():\n"
           "        x = 1\n")
    assert live_loops_with_a_yield(src) == [(2, "gen", "self.arenas.values()")]
