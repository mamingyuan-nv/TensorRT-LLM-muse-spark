# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The BF16-expert layers' finalize fallback on CPU (dep8 finalize_fallback.py, loaded from its file; moe.py's
workspace_round_why taken from its source: the CPU harness stubs the dep8 package): every fallback counted -- eager
and inside a capture apart -- with its reason, the first one warned about once, the stats line at the first
LINE_FIRST fallbacks and then at most every LINE_EVERY_S seconds, in the form the readouts parse; and the reason is
the first failed condition of workspace_round, which it reproduces (0 exactly when the old conjunction was false)."""

import ast
import importlib.util
import itertools
import os
import re
import sys
from types import SimpleNamespace
from typing import Any, Tuple

import pytest

_DEP8 = os.path.join(os.path.dirname(__file__), *([".."] * 7), "tensorrt_llm", "_torch", "_experimental",
                     "modeling_v2", "models", "musespark_open", "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8")
_spec = importlib.util.spec_from_file_location("_finalize_fallback_under_test",
                                               os.path.abspath(os.path.join(_DEP8, "finalize_fallback.py")))
ff = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ff
_spec.loader.exec_module(ff)

#: The readouts' parse of the stats line (m1x3_readout / fr_readout).
LINE = re.compile(r"dep8 finalize_in_workspace fallback: (\d+) calls since start \((\d+) eager, (\d+) in captures\); "
                  r"by reason (\{.*\})")


class Log:

    def __init__(self):
        self.warnings, self.infos, self._keys = [], [], set()

    def warning_once(self, text, key):
        if key not in self._keys:
            self._keys.add(key)
            self.warnings.append(text)

    def info(self, text):
        self.infos.append(text)


def test_every_fallback_is_counted_and_the_first_warned_about_once():
    clock = [0.0]
    rec, log = ff.FallbackRecord(clock=lambda: clock[0]), Log()
    rec.note("CFT combine", 96, 0, False, log=log, tag="[T]")
    rec.note("CFT combine", 96, 61, True, log=log, tag="[T]")
    rec.note("low-precision combine", 8, 0, False, log=log, tag="[T]")
    assert (rec.total, rec.eager, rec.captured) == (3, 2, 1)
    assert rec.reasons == {"CFT combine": 2, "low-precision combine": 1}
    assert len(log.warnings) == 1 and "layer 0's finalize fell back" in log.warnings[0]
    assert "CFT combine, 96 rows, eager" in log.warnings[0]
    m = LINE.search(log.infos[-1])
    assert m and m.groups()[:3] == ("3", "2", "1") and '"CFT combine": 2' in m.group(4)


def test_the_stats_line_goes_out_at_the_first_fallbacks_then_at_most_every_minute():
    clock = [0.0]
    rec, log = ff.FallbackRecord(clock=lambda: clock[0]), Log()
    for _ in range(ff.LINE_FIRST):
        rec.note("CFT combine", 1, 0, False, log=log)
    assert len(log.infos) == ff.LINE_FIRST
    clock[0] = ff.LINE_EVERY_S - 1
    assert rec.note("CFT combine", 1, 0, False, log=log) is None  # within the minute: counted, no line
    clock[0] = 10 * ff.LINE_EVERY_S
    line = rec.note("CFT combine", 1, 0, False, log=log)
    assert line is not None and LINE.search(line).group(1) == str(ff.LINE_FIRST + 2)  # cumulative
    assert rec.note("CFT combine", 1, 0, False, log=log) is None and rec.total == ff.LINE_FIRST + 3


def test_no_fallback_no_line():
    rec = ff.FallbackRecord()
    assert (rec.total, rec.eager, rec.captured, rec.reasons) == (0, 0, 0, {})


def _workspace_round_why():
    """moe.py's workspace_round_why, compiled from its source alone (the module itself imports the model)."""
    tree = ast.parse(open(os.path.join(_DEP8, "moe.py")).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "workspace_round_why")
    ns = {"Any": Any, "Tuple": Tuple}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "moe.py", "exec"), ns)
    return ns["workspace_round_why"]


def _old_workspace_round(comm, rows):
    """workspace_round before the reasons (the conjunction it was)."""
    runtime_max = rows // comm.ep_size
    if (runtime_max > 0 and rows == comm.ep_size * runtime_max
            and runtime_max == comm._dispatch_state.get("runtime_max_tokens_per_rank")
            and not comm.use_low_precision_combine and not comm.use_cft_for_combine(runtime_max)):
        return runtime_max
    return 0


def test_the_reason_is_the_first_failed_condition_and_the_round_is_unchanged():
    why = _workspace_round_why()
    seen = set()
    for ep, rows, recorded, low, cft in itertools.product((4, 16), (0, 3, 16, 17, 64, 96, 128), (None, 1, 4, 6, 8),
                                                          (False, True), (False, True)):
        comm = SimpleNamespace(ep_size=ep, _dispatch_state={"runtime_max_tokens_per_rank": recorded},
                               use_low_precision_combine=low, use_cft_for_combine=lambda n, cft=cft: cft)
        runtime_max, reason = why(comm, rows)
        assert runtime_max == _old_workspace_round(comm, rows), (ep, rows, recorded, low, cft)
        assert (reason == "") == (runtime_max > 0)
        seen.add(reason)
    assert seen == {"", "fewer rows than ep_size", "rows not a multiple of ep_size",
                    "rows not ep_size x the dispatch's round maximum", "low-precision combine", "CFT combine"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
