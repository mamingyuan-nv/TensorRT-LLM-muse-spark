# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two-shot expert finalize (``ops/moe/finalize_two_shot``) as a candidate of the TEP8 transport matrix (lab use;
``--candidate`` of ``tests/.../sm_103__tep8/ops/comm/_transport_matrix.py``).

* segment ``finalize`` (17..512 rows at TP8): ``FinalizeTwoShotWorkspace.launch`` on the reference's inputs, output
  ``out``; compared with the built-in fused finalize (and, through the reference, with the F11 finalize transport,
  the matrix's counterpart).
* segment ``s2`` (17..32 rows at TP8): the matrix's F11 S2 chain (``S2Direct``) with its finalize replaced by the
  two-shot kernel: unpool split-K into the direct slot and the direct boundary unchanged.

``G8A_TWO_SHOT_MAX_ROWS`` (default 512) sets the workspace's layout.
"""

from __future__ import annotations

import importlib
import os

import torch

_two = importlib.import_module(
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.moe.finalize_two_shot"
)
EPS = 1e-5
_WS = {}


def _workspace(h):
    if "ws" not in _WS:
        max_rows = int(os.environ.get("G8A_TWO_SHOT_MAX_ROWS", str(_two.MAX_ROWS)))
        _WS["ws"] = _two.FinalizeTwoShotWorkspace(None, h.mapping, max_rows=max_rows)
    return _WS["ws"]


def _clean(ws) -> bool:
    """Every scatter and gather word holds the sentinel (no slot is left written after a call)."""
    torch.cuda.synchronize()
    return bool((ws._uc[ws.rank] == -(2**31)).all())


class TwoShotFinalize:
    def __init__(self, h, rows, ref):
        self.h, self.rows, self.inputs = h, rows, ref.inputs
        self.ws = _workspace(h)

    def set_inputs(self, variant):
        pass

    def __call__(self):
        i = self.inputs
        return dict(out=self.ws.launch(i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows))

    def clean(self):
        return dict(two_shot=_clean(self.ws))

    def describe(self):
        return f"FinalizeTwoShotWorkspace.launch (owner per row, layout {self.ws.max_rows})"


def _s2_class():
    import _transport_matrix as tm  # the matrix's own module (its directory is on sys.path)

    class TwoShotS2(tm.S2Direct):
        def __init__(self, h, rows, inputs):
            super().__init__(h, rows, inputs)
            self.two = _workspace(h)

        def finalize(self):
            i = self.inputs
            return self.two.launch(i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows)

        def clean(self):
            d = dict(unpool=self.ws.is_clean(), two_shot=_clean(self.two))
            return d

        def describe(self):
            return "FinalizeTwoShot -> " + super().describe().split(" -> ", 1)[1]

    return TwoShotS2


def harness_build(h, segment, rows, ref):
    if h.world not in _two.RANK_COUNTS or rows < _two.MIN_ROWS_BY_RANKS[h.world]:
        return None
    if segment == "finalize" and rows <= int(os.environ.get("G8A_TWO_SHOT_MAX_ROWS", str(_two.MAX_ROWS))):
        return TwoShotFinalize(h, rows, ref)
    if segment == "s2" and rows <= 32:
        return _s2_class()(h, rows, ref.inputs)
    return None
