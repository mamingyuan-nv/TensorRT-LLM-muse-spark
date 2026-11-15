# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (GB300, sm103) for the dep8 entry ``cute_experts_sm103`` (the ctx lever ``ctx_cute_experts``'s chain: a
prefill round's NVFP4 expert call on the SM100-family CuTe DSL grouped GEMMs, unfinalized).

* Every cell of ``CuteExpertsSm103.CELLS`` (EP8: 32 local experts; EP4 / DEP4: 64) on realistic NVFP4 data: every
  local (token, slot) row of ``gemm2_output`` bit for bit the TRTLLM-Gen runner's with the served ctx tactic
  [256, 0] (each through its own index), the same local slots (index -1 on both sides elsewhere), so the same
  ``finalize_c14.unrouted_rows``; and the served finalize of both bit for bit.
* A CUDA-graph replay of the call equals an eager call.
* The guard refuses what the kernels would answer wrongly (16 local experts, a misaligned window, int64 ids, short
  alphas).

The downstream contract through ``finalize_c14`` / ``finalize_skip`` and the lever's construction under
``MetaInitMode`` are test_modeling_v2_dep8_ctx_cute_experts.py.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    finalize_bf16 as fb,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.cute_experts_sm103 import (  # noqa: E501
    cute_experts_sm103 as op,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_c14 import (  # noqa: E501
    unrouted_rows,
)

__extra_import_path__ = ["../../../../..", "."]
import _cute_cases as cc  # noqa: E402
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_experts_sm103 requires a CUDA device"
pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 3), reason="the sm103 (GB300) chain")

_EXPERTS = {}


@pytest.fixture(autouse=True)
def _restore_geometry():
    """Leave ``_cute_cases`` at its EP8 constants for the other entries' tests in the session."""
    saved = (cc.PER, cc.EP)
    yield
    cc.PER, cc.EP = saved


def geometry(ep):
    """Point the case builders at EP ``ep`` (``_cute_cases`` reads its module constants at call time)."""
    cc.PER, cc.EP = 256 // ep, ep


def experts(ep):
    geometry(ep)
    if ep not in _EXPERTS:
        _EXPERTS[ep] = cc.Experts(4096 + ep)
    return _EXPERTS[ep]


def make_case(ep, tpr, off=None, **spec):
    ex = experts(ep)
    off = (96 if ep == 8 else 64) if off is None else off
    return ex, cc.case(ex, tpr, off=off, seed=tpr + 7 * off + ep, **spec)


def call(ex, c):
    return op(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2, c["fc1_alpha"], c["fc2_alpha"], c["off"])


def ref(ex, c):
    return op.reference(c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2, c["fc1_alpha"],
                        c["fc2_alpha"], c["off"])


def compare(a, b, rows):
    """(same local slots, same rows, rows differing, same unrouted rows) of two unfinalized calls."""
    la, ra = cc.by_slot(a[0], a[1], rows)
    lb, rb = cc.by_slot(b[0], b[1], rows)
    same_local = bool(torch.equal(la, lb))
    same_rows = same_local and bool(torch.equal(ra.view(torch.int16), rb.view(torch.int16)))
    differing = int((ra != rb).any(1).sum()) if same_local else -1
    same_unrouted = bool(torch.equal(unrouted_rows(a[1], a[0].shape[0]), unrouted_rows(b[1], b[0].shape[0])))
    return same_local, same_rows, differing, same_unrouted


def finalize(g2, idx, wts, rows, gain):
    kernel, warps = fb.kernel_for(rows, True, False)
    return fb.finalize_bf16(g2, idx.reshape(rows, cc.TOPK).contiguous(), wts, gain, 1e-6, None, kernel, warps, False)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    spec = dict(cell.spec)
    tpr, ep = spec.pop("tpr"), spec.pop("ep", 8)
    ex, c = make_case(ep, tpr, off=spec.pop("local_expert_offset", None), **spec)
    expected = ref(ex, c)
    out = call(ex, c)
    torch.cuda.synchronize()
    same_local, same_rows, differing, same_unrouted = compare(expected, out, c["rows"])
    assert same_local, "the CuTe chain's local slots differ from the TRTLLM-Gen runner's"
    assert same_unrouted, "finalize_c14.unrouted_rows differs between the two calls"
    assert same_rows, f"{differing} local rows differ from TRTLLM-Gen [256, 0]"
    assert torch.isfinite(cc.by_slot(out[0], out[1], c["rows"])[1].float()).all()
    gain = (0.1 * torch.randn(4096, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))).to(
        torch.bfloat16
    )
    assert torch.equal(finalize(*expected, c["wts"], c["rows"], gain), finalize(*out, c["wts"], c["rows"], gain))


@pytest.mark.parametrize("ep,tpr", [(8, 1792), (8, 8000), (4, 8000)])
def test_graph_replay_equals_eager(ep, tpr):
    ex, c = make_case(ep, tpr)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call(ex, c)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(ex, c)
    graph.replay()
    torch.cuda.synchronize()
    eager = call(ex, c)
    torch.cuda.synchronize()
    same_local, same_rows, differing, _ = compare(eager, captured, c["rows"])
    assert same_local and same_rows, differing


def test_the_guard_refuses():
    ex, c = make_case(8, 1024)
    args = [c["x"], c["x_sf"], c["ids"], c["wts"], ex.w1, ex.s1, ex.w2, ex.s2, c["fc1_alpha"], c["fc2_alpha"], 96]
    op.is_valid(*args)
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
    bad = list(args)
    bad[4], bad[6] = ex.w1[:16], ex.w2[:16]
    with pytest.raises(ValueError, match="local experts"):
        op.is_valid(*bad)
