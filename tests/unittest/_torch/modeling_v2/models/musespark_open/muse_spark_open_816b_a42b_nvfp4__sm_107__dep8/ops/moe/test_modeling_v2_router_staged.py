# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 gen lever router_staged (``ops/moe/router_gemm_staged`` through ``router_tail.router_route``).

* The staged GEMM's partials equal the served TEP ``router_gemm`` GEMM's bit for bit (same split count) at the band's
  row counts, so ``router_route(staged=True)`` returns the served ids, weights and logits.
* Outside the band ``staged=True`` runs the served GEMM.
* Under CUDA graph replay the staged route follows new inputs.
* The router_tail guard's slot count is the kernel's.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    router_tail as mod,
)

assert torch.cuda.is_available(), "router_staged requires a CUDA device"

EPS = 1e-20
SCALE = 1.7
tep = importlib.import_module(mod.TEP_ROUTER_GEMM)


def make_inputs(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, tep.HIDDEN, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(mod.EXPERTS, tep.HIDDEN, generator=gen, device="cuda") * 0.02).float()
    bias = (torch.randn(mod.EXPERTS, generator=gen, device="cuda") * 0.01).float()
    return x, w, bias


def _splits(rows):
    return tep.splits(rows, tep._sms_of(torch.cuda.current_device()))


def test_slot_count_is_the_kernels():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        router_gemm_staged,
    )

    assert mod.STAGED_MAX_K_TILES == router_gemm_staged.W_SLOTS


@pytest.mark.parametrize("rows", [129, 160, 192, 200, 248, 255, 256])
@pytest.mark.parametrize("seed", [0, 1])
def test_partials_and_route_are_the_served_bits(rows, seed):
    if not mod.staged_takes(rows, _splits(rows)):
        pytest.skip(f"{rows} rows at {_splits(rows)} splits is outside the staged band on this device")
    x, w, bias = make_inputs(rows, 100 * rows + seed)
    splits = _splits(rows)
    served = torch.empty(splits, rows, mod.EXPERTS, device="cuda", dtype=torch.float32)
    staged = torch.full_like(served, float("nan"))
    tep._gemm(tep.row_tile(rows))(x, w, served, splits)
    mod._staged_gemm(tep.row_tile(rows))(x, w, staged, splits)
    torch.cuda.synchronize()
    assert torch.equal(staged.view(torch.int32), served.view(torch.int32)), "staged partials differ from the served GEMM's"
    for pdl in (True, False):
        s_ids, s_weights, s_logits = mod.router_route(x, w, SCALE, bias, EPS, pdl)
        ids, weights, logits = mod.router_route(x, w, SCALE, bias, EPS, pdl, staged=True)
        assert torch.equal(logits.view(torch.int32), s_logits.view(torch.int32))
        assert torch.equal(ids, s_ids)
        assert torch.equal(weights.view(torch.int16), s_weights.view(torch.int16))


@pytest.mark.parametrize("rows", [64, 128, 320])
def test_outside_the_band_is_the_served_route(rows):
    assert not mod.staged_takes(rows, _splits(rows))
    x, w, bias = make_inputs(rows, rows)
    s_ids, s_weights, s_logits = mod.router_route(x, w, SCALE, bias, EPS, True)
    ids, weights, logits = mod.router_route(x, w, SCALE, bias, EPS, True, staged=True)
    assert torch.equal(ids, s_ids) and torch.equal(weights.view(torch.int16), s_weights.view(torch.int16))
    assert torch.equal(logits.view(torch.int32), s_logits.view(torch.int32))


def test_graph_replay_follows_new_inputs():
    rows = 256
    x, w, bias = make_inputs(rows, 7)
    mod.router_route(x, w, SCALE, bias, EPS, True, staged=True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_ids, g_weights, g_logits = mod.router_route(x, w, SCALE, bias, EPS, True, staged=True)
    for seed in (8, 9, 10):
        fresh, _, _ = make_inputs(rows, seed)
        x.copy_(fresh)
        g.replay()
        torch.cuda.synchronize()
        s_ids, s_weights, s_logits = mod.router_route(x, w, SCALE, bias, EPS, True)
        assert torch.equal(g_logits.view(torch.int32), s_logits.view(torch.int32))
        assert torch.equal(g_ids, s_ids) and torch.equal(g_weights.view(torch.int16), s_weights.view(torch.int16))


def test_d8_route_engages_the_staged_gemm_with_its_line(monkeypatch):
    """``Dep8MoE._d8_route`` with router_tail + router_staged installed: the served bits, and the engagement line."""
    from types import MethodType, SimpleNamespace

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        moe,
    )
    from tensorrt_llm.logger import logger

    lines = []
    monkeypatch.setattr(logger, "info_once", lambda msg, *a, **k: lines.append(str(msg)))
    rows = 256
    x, w, bias = make_inputs(rows, 11)
    m = SimpleNamespace(
        _d8_router_tail=mod, _d8_router_staged=True, _d8_router_large_above=32, _d8_fast_route=object(), _d8_pdl=True,
        router=SimpleNamespace(weight=w), metap_multiplier=SCALE,
        experts=SimpleNamespace(routing_method=SimpleNamespace(e_score_correction_bias=bias, renorm_eps=EPS)),
    )
    m.router_tail_rows = MethodType(moe.Dep8MoE.router_tail_rows, m)
    logits, ids, scales = moe.Dep8MoE._d8_route(m, x)
    s_ids, s_weights, s_logits = mod.router_route(x, w, SCALE, bias, EPS, True)
    assert torch.equal(logits.view(torch.int32), s_logits.view(torch.int32))
    assert torch.equal(ids, s_ids) and torch.equal(scales.view(torch.int16), s_weights.view(torch.int16))
    assert any("router_staged: first staged router GEMM call (256 rows, " in line for line in lines)
