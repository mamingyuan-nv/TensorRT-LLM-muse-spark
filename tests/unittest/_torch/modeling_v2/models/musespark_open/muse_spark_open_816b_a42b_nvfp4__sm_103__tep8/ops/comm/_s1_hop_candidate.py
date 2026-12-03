# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S1 H1-C as a candidate of the M0 transport matrix (lab-run): the direct hop with the one-wave two-rows-per-thread
consumer (``ops/team/s1_hop``) on segment ``hop_wide`` at 129..256 even rows.

    srun ... python3 _transport_matrix.py --segments hop_wide --rows 136,160,192,248,256 \\
        --candidate _s1_hop_candidate.py:harness_build

The candidate reads the reference's inputs, stores the partial into the owners' slots of the F11 direct workspace
(``WideDirectWorkspace.scatter_copy``, the same workspace object the matrix's ``HopWideDirect`` uses) and runs the
H1-C consumer; outputs ``updated`` / ``normalized`` are compared byte for byte with the reference's.
"""

from __future__ import annotations

import importlib
import sys

F11 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
EPS = 1e-5
NORM_FP32 = False


class TwoRowHop:
    def __init__(self, h, rows, ref, matrix):
        self.h, self.rows = h, rows
        self.inputs = ref.inputs
        self.s1 = importlib.import_module(F11 + ".ops.team.s1_hop")
        self.hop = importlib.import_module(F11 + ".ops.allreduce.post_attn_hop")
        self.ws = matrix.wide_direct(h)
        self.alt = matrix.Alternating(self.ws)

    def set_inputs(self, variant):
        pass

    def __call__(self):
        i = self.inputs
        parity = self.alt.parity()
        self.ws.scatter_copy(i["partial"], parity)
        updated, normalized = self.s1.launch(
            self.ws, i["residual"], i["alpha"], i["beta"], i["weight"], EPS, EPS, NORM_FP32, parity
        )
        return dict(updated=updated, normalized=normalized)

    def align(self):
        self.alt.align(self)

    def clean(self):
        return dict(direct=bool((self.ws._uc[self.ws.rank][: self.ws.scatter_bytes // 4]
                                 == self.hop._DIRECT_SENTINEL_I32).all()))

    def describe(self):
        return "WideDirectWorkspace + scatter_copy + S1 H1-C two-rows-per-thread consumer"


def harness_build(h, segment, rows, ref):
    matrix = sys.modules["__main__"]
    if segment != "hop_wide" or h.world != 8:
        return None
    s1 = importlib.import_module(F11 + ".ops.team.s1_hop")
    ws = matrix.wide_direct(h)
    if not s1.takes(rows, ws):
        return None
    return TwoRowHop(h, rows, ref, matrix)
