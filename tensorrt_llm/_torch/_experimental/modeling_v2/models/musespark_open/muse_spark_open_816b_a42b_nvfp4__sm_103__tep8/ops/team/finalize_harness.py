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
    """Every scatter and gather word holds the sentinel (no slot is left written after a call). With the
    multicast gather (``MCAST_GATHER_ENV``) the gather slots of the tokens this rank owns hold its own copies
    and are never read: they are left out."""
    torch.cuda.synchronize()
    words = ws._uc[ws.rank]
    if not getattr(ws, "mcast_gather", False):
        return bool((words == -(2**31)).all())
    base = _two.BUFFERS * ws.ranks * (ws.max_rows // ws.ranks) * _two.ROW_BYTES // 4
    scatter_ok = bool((words[:base] == -(2**31)).all())
    gather = words[base:].view(_two.BUFFERS, ws.max_rows, _two.ROW_BYTES // 4)
    peers = torch.arange(ws.max_rows, device=words.device) % ws.ranks != ws.rank
    return scatter_ok and bool((gather[:, peers] == -(2**31)).all())


class TwoShotFinalize:
    def __init__(self, h, rows, ref):
        self.h, self.rows, self.inputs = h, rows, ref.inputs
        self.ws = _workspace(h)
        #: Lab: ``G8A_FIN_MODE=mcast`` runs the multicast-gather variant (``two_shot_mcast``).
        self.mc = None
        if os.environ.get("G8A_FIN_MODE", "two_shot") == "mcast":
            self.mc = importlib.import_module(
                "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
                "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.team.two_shot_mcast"
            )

    def set_inputs(self, variant):
        pass

    def __call__(self):
        i = self.inputs
        if self.mc is not None:
            return dict(out=self.mc.launch(self.ws, i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows))
        return dict(out=self.ws.launch(i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows))

    def clean(self):
        if self.mc is not None:
            return {}  # the owners' own gather slots hold their multicast copies (never read)
        return dict(two_shot=_clean(self.ws))

    def describe(self):
        gather = "multicast" if getattr(self.ws, "mcast_gather", False) else "unicast"
        return f"FinalizeTwoShotWorkspace.launch (owner per row, {gather} gather, layout {self.ws.max_rows})"


_SERVED = {}


def _served_allreduce(h):
    """F11's MoE all-reduce of 129..1024-row decode steps (``kernels/wide_moe_allreduce``): the MNNVL two-shot."""
    if "ar" not in _SERVED:
        from tensorrt_llm._torch.distributed.ops import (
            MNNVLAllReduce,
            get_or_scale_allreduce_mnnvl_workspace,
        )

        get_or_scale_allreduce_mnnvl_workspace(
            h.mapping,
            torch.bfloat16,
            buffer_size_bytes=MNNVLAllReduce.get_required_workspace_size(1024, 4096, h.mapping.tp_size, torch.bfloat16),
        )
        _SERVED["ar"] = MNNVLAllReduce(h.mapping, torch.bfloat16)
    return _SERVED["ar"]


class ServedWideFinalize:
    """F11 as served at 129..256 rows: ``post_expert_norm_combine`` (sparse slots from 160 tokens, BF16 out:
    ``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` + ``MUSESPARK_OPEN_FINALIZE_BF16_OUT``) then the MNNVL two-shot."""

    def __init__(self, h, rows, ref):
        from tensorrt_llm._torch.models import modeling_musespark_open as _m

        self.h, self.rows, self.inputs = h, rows, ref.inputs
        self.m = _m
        self.ar = _served_allreduce(h)

    def set_inputs(self, variant):
        pass

    def __call__(self):
        from tensorrt_llm._torch.distributed.ops import AllReduceParams

        i = self.inputs
        combined = self.m.post_expert_norm_combine(
            i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, num_tokens=self.rows, top_k=8, hidden_size=4096,
            num_warps=self.m._FINALIZE_NUM_WARPS, sparse_slots=self.rows >= self.m._SPARSE_FINALIZE_MIN_TOKENS,
            out_dtype=torch.bfloat16,
        )
        out = self.ar(combined, AllReduceParams())
        return dict(out=out)

    def describe(self):
        return ("served: post_expert_norm_combine(sparse>=160, bf16) + MNNVLAllReduce two-shot")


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


class TwoShotThenGemm(TwoShotFinalize):
    """Lab: the two-shot finalize then the unpool split-K GEMM of a tactic (``G8A_GEMM_TACTIC``, default the F11
    publish-wide unpool tactic ``splitk:64,64,4,5``) into a plain tensor, both PDL launches: the GEMM's exposed time
    after the finalize is this segment's time minus the finalize segment's."""

    def __init__(self, h, rows, ref):
        super().__init__(h, rows, ref)
        self.dg = importlib.import_module(
            "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
            "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.gemm.dense_gemm"
        )
        self.kernel = os.environ.get("G8A_GEMM_TACTIC", "splitk:64,64,4,5")
        g = h.generator("fingemm|w", 0, 0)
        self.weight = (torch.randn(1024, 4096, generator=g, device=h.device) * 4096**-0.5).to(torch.bfloat16)
        self.out = torch.empty(rows, 1024, dtype=torch.bfloat16, device=h.device)

    def __call__(self):
        x = super().__call__()["out"]
        self.dg.dense_gemm(x, self.weight, self.kernel, True, self.out)
        return dict(out=x)

    def describe(self):
        return f"FinalizeTwoShot -> dense_gemm({self.kernel})"


def harness_build(h, segment, rows, ref):
    if h.world not in _two.RANK_COUNTS or rows < _two.MIN_ROWS_BY_RANKS[h.world]:
        return None
    if segment == "finalize" and os.environ.get("G8A_FIN_MODE", "two_shot") == "served":
        return ServedWideFinalize(h, rows, ref) if rows > 128 else None
    if segment == "finalize" and os.environ.get("G8A_FIN_MODE", "two_shot") == "gemm":
        return TwoShotThenGemm(h, rows, ref)
    if segment == "finalize" and rows <= int(os.environ.get("G8A_TWO_SHOT_MAX_ROWS", str(_two.MAX_ROWS))):
        return TwoShotFinalize(h, rows, ref)
    if segment == "s2" and rows <= 32:
        return _s2_class()(h, rows, ref.inputs)
    return None
