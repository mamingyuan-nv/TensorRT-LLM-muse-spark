# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry ``cute_experts`` (a prefill round's NVFP4 expert call on the Rubin CuTe DSL
grouped GEMMs, unfinalized).

* Every cell of ``CuteExperts.CELLS`` on realistic NVFP4 data, with the K forms the target names for the
  cell's bucket (``kernels.cute_experts.BUCKET_K_FORMS``): every local (token, slot) row of
  ``gemm2_output`` bit for bit the TRTLLM-Gen runner's with the bucket's named tactic (each through its
  own index; the local slot sets equal), and the served finalize of both bit for bit.
* Per bucket of the band, on wide-range block scales: the table's K forms bit for bit the named tactic,
  and the other K forms not (so the table is the tactic's instruction grouping, not luck of the data).
* A CUDA-graph replay of the call equals an eager call (bucket-shaped capture).
* The guard refuses what the kernels would answer wrongly.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    cute_experts as ce,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics.table import (  # noqa: E501
    EXPERT_TACTICS,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    finalize_bf16 as fb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.cute_experts import (  # noqa: E501
    cute_experts as op,
)

__extra_import_path__ = ["../../../../..", "."]
from _cute_cases import TOPK, Experts, by_slot, case  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_experts requires a CUDA device"
pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 7), reason="sm107 kernels")

_EXPERTS = {}


def _experts(wide):
    if wide not in _EXPERTS:
        _EXPERTS[wide] = Experts(4096 + int(wide), wide=wide)
    return _EXPERTS[wide]


def _call(ex, c, forms):
    return op(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2, c["fc1_alpha"], c["fc2_alpha"],
              c["off"], forms[0], forms[1])


def _ref(ex, c, tactic):
    return op.reference(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2, c["fc1_alpha"],
                        c["fc2_alpha"], c["off"], tactic=tactic)


def _finalize(g2, idx, wts, rows, gain):
    kernel, warps = fb.kernel_for(rows, True, False)
    return fb.finalize_bf16(g2, idx.reshape(rows, TOPK).contiguous(), wts, gain, 1e-6, None, kernel, warps, False)


def _equal_by_slot(a, b, rows):
    la, ra = by_slot(a[0], a[1], rows)
    lb, rb = by_slot(b[0], b[1], rows)
    return bool(torch.equal(la, lb)) and bool(torch.equal(ra, rb)), int((ra != rb).any(1).sum()) if torch.equal(la, lb) else -1


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    spec = dict(cell.spec)
    tpr = spec.pop("tpr")
    off = spec.pop("local_expert_offset", 96)
    ex = _experts(False)
    c = case(ex, tpr, off=off, seed=tpr + 7 * off, **spec)
    bucket = ce.bucket_of(tpr)
    forms = ce.BUCKET_K_FORMS[bucket]
    ref = _ref(ex, c, EXPERT_TACTICS[bucket])
    out = _call(ex, c, forms)
    torch.cuda.synchronize()
    same, rows_differing = _equal_by_slot(ref, out, c["rows"])
    assert same, f"{rows_differing} local rows differ from the named tactic {EXPERT_TACTICS[bucket]}"
    assert torch.isfinite(by_slot(out[0], out[1], c["rows"])[1].float()).all()
    gain = (0.1 * torch.randn(4096, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))).to(
        torch.bfloat16
    )
    assert torch.equal(_finalize(*ref, c["wts"], c["rows"], gain), _finalize(*out, c["wts"], c["rows"], gain))


@pytest.mark.parametrize("tpr", [640, 1024, 2048, 4096, 8192])
def test_the_k_forms_are_the_named_tactics_on_wide_scales(tpr):
    ex = _experts(True)
    c = case(ex, tpr, seed=900 + tpr)
    bucket = ce.bucket_of(tpr)
    ref = _ref(ex, c, EXPERT_TACTICS[bucket])
    table = ce.BUCKET_K_FORMS[bucket]
    for forms in ((128, 128), (128, 64), (64, 128), (64, 64)):
        same, rows_differing = _equal_by_slot(ref, _call(ex, c, forms), c["rows"])
        torch.cuda.synchronize()
        if forms == table:
            assert same, f"bucket {bucket}: the table's forms {forms} differ in {rows_differing} rows"
        else:
            assert not same, f"bucket {bucket}: forms {forms} also match; the data does not tell forms apart"


@pytest.mark.parametrize("tpr", [1792, 8000])
def test_graph_replay_equals_eager(tpr):
    ex = _experts(False)
    c = case(ex, tpr, seed=31)
    forms = ce.BUCKET_K_FORMS[ce.bucket_of(tpr)]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _call(ex, c, forms)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _call(ex, c, forms)
    graph.replay()
    torch.cuda.synchronize()
    eager = _call(ex, c, forms)
    torch.cuda.synchronize()
    same, rows_differing = _equal_by_slot(eager, captured, c["rows"])
    assert same, rows_differing


def test_the_guard_refuses():
    ex = _experts(False)
    c = case(ex, 640, seed=5)
    args = [c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2, c["fc1_alpha"], c["fc2_alpha"], 96]
    op.is_valid(*args, 128, 128)
    with pytest.raises(ValueError, match="K forms"):
        op.is_valid(*args, 32, 128)
    bad = list(args)
    bad[2] = c["ids"].to(torch.int64)
    with pytest.raises(ValueError, match="int32"):
        op.is_valid(*bad)
    bad = list(args)
    bad[10] = 17
    with pytest.raises(ValueError, match="window"):
        op.is_valid(*bad)
    bad = list(args)
    bad[8] = c["fc1_alpha"][:32]
    with pytest.raises(ValueError, match="fc31"):
        op.is_valid(*bad)
