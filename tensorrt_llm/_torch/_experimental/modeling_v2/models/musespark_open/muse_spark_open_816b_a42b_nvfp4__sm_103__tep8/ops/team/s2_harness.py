# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The S2 team kernel as a candidate segment of the TEP8 transport matrix (lab use; ``--candidate`` of
``tests/.../sm_103__tep8/ops/comm/_transport_matrix.py``).

``harness_build(h, segment, rows, ref)`` returns, for segment ``s2`` at a row count the kernel serves, an object
that reads the reference's own input tensors and returns the reference's output names: ``fin_x`` (the
all-reduced finalize output, this kernel's x buffer), ``updated`` (FP32 residual), ``normalized`` (BF16 next
attention input) and ``capture`` (BF16). ``G8A_S2_PHASES`` (default 7) and ``G8A_S2_TRIGGER`` (default ``exit``)
select a debug build and the dependents' trigger.
"""

from __future__ import annotations

import importlib
import os

import torch

# Absolute import: the harness loads this file by path (no package context).
_s2 = importlib.import_module(
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.team.s2"
)

EPS = 1e-5
NORM_FP32 = False
_WORKSPACE = {}


def _workspace(h):
    if "ws" not in _WORKSPACE:
        _WORKSPACE["ws"] = _s2.TeamS2Workspace(h.mapping)
    return _WORKSPACE["ws"]


class TeamS2:
    def __init__(self, h, rows, ref):
        self.h, self.rows = h, rows
        self.inputs = ref.inputs
        self.ws = _workspace(h)
        self.phases = int(os.environ.get("G8A_S2_PHASES", "7"))
        self.trigger = os.environ.get("G8A_S2_TRIGGER", "exit")
        dev = h.device
        self.updated = torch.empty(rows, _s2.OUT_HIDDEN, dtype=torch.float32, device=dev)
        self.normalized = torch.empty(rows, _s2.OUT_HIDDEN, dtype=torch.bfloat16, device=dev)
        self.capture = torch.empty(rows, _s2.OUT_HIDDEN, dtype=torch.bfloat16, device=dev)
        # Load the module outside any capture.
        self._call(dry=True)
        torch.cuda.synchronize()

    def set_inputs(self, variant):  # the reference fills the shared inputs
        pass

    def _call(self, dry=False):
        i = self.inputs
        self.ws.run(
            i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, i["unpool_weight"], i["residual"], i["gain"],
            i["alpha"], i["beta"], i["weight"], EPS, EPS, NORM_FP32, capture=self.capture, trigger=self.trigger,
            phases=self.phases, out=self.updated, next_out=self.normalized, dry=dry,
        )

    def __call__(self):
        self._call()
        # Every name in every debug build (a phase that did not run leaves its outputs stale: they mismatch).
        return dict(fin_x=self.ws.xbuf[: self.rows], updated=self.updated, normalized=self.normalized,
                    capture=self.capture)

    def clean(self):
        return self.ws.is_clean()

    def describe(self):
        return (f"team S2 (one launch: finalize AR + unpool split-K 64,{_s2.mma_n_for(self.rows)},4 + direct "
                f"boundary), phases {self.phases}, trigger {self.trigger}")


def harness_build(h, segment, rows, ref):
    if segment != "s2" or rows not in _s2.ROWS or h.world != _s2.RANKS:
        return None
    return TeamS2(h, rows, ref)
