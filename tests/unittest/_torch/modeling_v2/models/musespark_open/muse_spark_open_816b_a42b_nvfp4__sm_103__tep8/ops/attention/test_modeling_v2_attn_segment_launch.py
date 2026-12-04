# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch-only knobs of the TEP8 attention segment: the same bits, another launch.

* MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS: a TEP8 multi-request CL8 / CL4 call of at least N requests is
  launched without the programmatic-serialization attribute (its kernel keeps its wait and its early trigger).
  Its output and every K/V byte equal the PDL launch's, eagerly and replayed from a CUDA graph behind a predecessor
  GEMM that writes the projection (a late writer: the block must read it after the GEMM).
* MUSESPARK_OPEN_TEP8_NORM_GATE_WIDE_PDL: above 128 rows the norm-gate of a decode step runs the PDL copy of the
  CuTe rmsnorm_gate; its bits equal the built-in kernel's, and it declines (None) where the built-in would not
  launch that kernel.
Unset, both are off.
"""

import importlib
import os

import pytest
import torch

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
)
HQ, HKV, D, PAGE, WINDOW, M, HIDDEN = 16, 2, 64, 32, 2048, 8, 8192
CONTEXT = 2048 + 40

SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CL8 / CL4 are built for sm_103",
)


def _sb():
    return importlib.import_module(f"{TARGET}.ops.attention.swa_block")


def test_defaults_off():
    if os.environ.get("MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS") is None:
        assert _sb()._CL8_TEP8_LATE_MIN_REQUESTS == 0
    if os.environ.get("MUSESPARK_OPEN_TEP8_NORM_GATE_WIDE_PDL") is None:
        trig = importlib.import_module(f"{TARGET}.kernels.boundary_early_release.triggers")
        assert trig._WIDE_PDL is False


def _step(reqs: int, seed: int):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(seed)
    pages = -(-(CONTEXT + M) // PAGE)
    pool = (torch.randn(reqs * 2 * pages, HKV, PAGE, D, generator=g, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    table = (
        torch.arange(reqs * 2 * pages, dtype=torch.int32, device=dev)
        .view(reqs, 2, pages)
        .contiguous()
    )
    lens = torch.randint(CONTEXT - 300, CONTEXT, (reqs,), generator=g, device=dev).to(torch.int32) + M
    positions = (
        (lens.view(reqs, 1) - M + torch.arange(M, device=dev, dtype=torch.int32)).reshape(-1).contiguous()
    )
    x = torch.randn(reqs * M, HIDDEN, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(2 * (HQ + HKV) * D, HIDDEN, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    angles = torch.rand(CONTEXT + 64, D // 2, generator=g, device=dev) * 6.28
    cos_sin = torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()
    qkv = torch.empty(reqs * M, 2 * (HQ + HKV) * D, dtype=torch.bfloat16, device=dev)
    return dict(pool=pool, table=table, lens=lens, positions=positions, x=x, w=w, qkv=qkv, cos_sin=cos_sin)


def _block(sb, s, pool):
    """The served call: the raw projection with the gate where the projection put it (not permuted)."""
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    rows = s["qkv"].shape[0]
    gate = s["qkv"][:, : 2 * HQ * D].view(rows, HQ, 2 * D)[..., D:]
    return sb.swa_block_multi_attention(
        s["qkv"], pool, s["table"], s["lens"], torch.ones(1, dtype=torch.float32, device=pool.device),
        HQ, HKV, WINDOW, pda.window_splits(WINDOW), True, fused_prep=True, cos_sin=s["cos_sin"],
        position_ids=s["positions"], prep_eps=1e-6, q_scale=0.125, qkv_permuted=False, gate=gate,
        gate_eps=1e-6, enable_pdl=True,
    )


def _run(sb, s, graph: bool):
    """QKV GEMM (writes the projection) then the block; returns (output, pool) of one step on a fresh pool copy."""
    pool = s["pool"].clone()
    if not graph:
        torch.matmul(s["x"], s["w"].t(), out=s["qkv"])
        out = _block(sb, s, pool)
        torch.cuda.synchronize()
        return out.clone(), pool
    torch.matmul(s["x"], s["w"].t(), out=s["qkv"])
    _block(sb, s, s["pool"].clone())  # compile outside the capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    work = pool.clone()
    with torch.cuda.graph(g):
        torch.matmul(s["x"], s["w"].t(), out=s["qkv"])
        out = _block(sb, s, work)
    s["qkv"].zero_()
    work.copy_(pool)
    g.replay()
    torch.cuda.synchronize()
    return out.clone(), work


@SM103
@pytest.mark.parametrize("path,reqs", [("cl8", 12), ("cl8", 16), ("cl4", 20), ("cl4", 31)])
@pytest.mark.parametrize("graph", [False, True])
def test_late_launch_same_bits(monkeypatch, path, reqs, graph):
    sb = _sb()
    for name, value in dict(_TEP8_SWA_CL8="1", _SWA_ONE2=True, _CL8_2CTA=True, _CL8_TEP8_MIN_REQUESTS=2).items():
        monkeypatch.setattr(sb, name, value)
    if path == "cl8":
        monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 16)
    else:
        monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 8)
        monkeypatch.setattr(sb, "_CL4_TEP8_MAX_REQUESTS", 31)
    s = _step(reqs, seed=11 + reqs)
    monkeypatch.setattr(sb, "_CL8_TEP8_LATE_MIN_REQUESTS", 0)
    out_a, pool_a = _run(sb, s, graph)
    monkeypatch.setattr(sb, "_CL8_TEP8_LATE_MIN_REQUESTS", 9)
    out_b, pool_b = _run(sb, s, graph)
    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    assert torch.equal(pool_a.view(torch.uint8), pool_b.view(torch.uint8))
    assert not torch.equal(pool_a.view(torch.uint8), s["pool"].view(torch.uint8))  # the step's K/V were appended


class _Gate:
    """The bits of the norm-gate mixin's wide branch on a stand-in attention module."""

    def __init__(self, large: bool):
        trig = importlib.import_module(f"{TARGET}.kernels.boundary_early_release.triggers")
        self.head_dim = 64
        self._large_norm_gate_enabled = large
        self.o_head_norm = type("N", (), {"variance_epsilon": 1e-6})()
        self.call = lambda x, g: trig._NormGatePdl._wide_norm_gate_pdl(self, x, g, "after_wait")


@SM103
@pytest.mark.parametrize("rows", [136, 192, 248])
def test_wide_norm_gate_pdl_bits(rows):
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.rmsnorm_gate import rmsnorm_gate

    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(rows)
    x = (torch.randn(rows, HQ * D, generator=g, device=dev) * 3).to(torch.bfloat16)
    raw = torch.randn(rows, 2 * (HQ + HKV) * D, generator=g, device=dev).to(torch.bfloat16)
    gate = raw[:, : 2 * HQ * D].view(rows, HQ, 2 * D)[..., D:]
    out = _Gate(True).call(x, gate)
    ref = rmsnorm_gate(x, gate, 1e-6)
    torch.cuda.synchronize()
    assert out is not None
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@SM103
def test_wide_norm_gate_pdl_declines():
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn(128, HQ * D, device=dev).to(torch.bfloat16)
    gate = torch.randn(128, HQ * D, device=dev).to(torch.bfloat16)
    assert _Gate(True).call(x, gate) is None  # <= 128 rows: the Triton kernel's band
    x2 = torch.randn(200, HQ * D, device=dev).to(torch.bfloat16)
    gate2 = torch.randn(200, HQ * D, device=dev).to(torch.bfloat16)
    assert _Gate(False).call(x2, gate2) is None  # the built-in would not launch the CuTe kernel


#: MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS=18: the wide steps of 17 / 18 requests run CL8 (36 two-CTA clusters at most,
#: the device's co-resident count, one wave when launched late). The scored configuration's calls the requests of a
#: wide step are compared with: groups of 2..8 requests.
SPLITS_18 = {17: (8, 5, 4), 18: (8, 8, 2)}


def _scored(sb, monkeypatch):
    for name, value in dict(_TEP8_SWA_CL8="1", _SWA_ONE2=True, _CL8_2CTA=True, _CL8_TEP8_MIN_REQUESTS=2).items():
        monkeypatch.setattr(sb, name, value)


@SM103
@pytest.mark.parametrize("reqs", sorted(SPLITS_18))
def test_cl8_to_18_requests_equals_the_scored_configuration(monkeypatch, reqs):
    """CL8 口径逐位 at 17 / 18 requests: with the knob at 18 (late launch from 16) every request's output and every K/V
    byte equal the scored configuration's calls (cap 8) on groups of the same requests; the layer-level gates take
    the step (wide step, fused norm-gate up to 18 x 8 rows)."""
    sb = _sb()
    _scored(sb, monkeypatch)
    s = _step(reqs, seed=31 + reqs)
    torch.matmul(s["x"], s["w"].t(), out=s["qkv"])
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 18)
    monkeypatch.setattr(sb, "_CL8_TEP8_LATE_MIN_REQUESTS", 16)
    assert sb.multi_max_requests(2) == 18 and sb.wide_step(2, reqs)
    pool = s["pool"].clone()
    out = _block(sb, s, pool)
    torch.cuda.synchronize()
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 8)
    monkeypatch.setattr(sb, "_CL8_TEP8_LATE_MIN_REQUESTS", 0)
    pool_ref = s["pool"].clone()
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    first = 0
    for n in SPLITS_18[reqs]:
        rs = slice(first * M, (first + n) * M)
        q = s["qkv"][rs].contiguous()
        gate = q[:, : 2 * HQ * D].view(n * M, HQ, 2 * D)[..., D:]
        o = sb.swa_block_multi_attention(
            q, pool_ref, s["table"][first:first + n].contiguous(), s["lens"][first:first + n].contiguous(),
            torch.ones(1, dtype=torch.float32, device=pool.device), HQ, HKV, WINDOW, pda.window_splits(WINDOW), True,
            fused_prep=True, cos_sin=s["cos_sin"], position_ids=s["positions"][rs].contiguous(), prep_eps=1e-6,
            q_scale=0.125, qkv_permuted=False, gate=gate, gate_eps=1e-6, enable_pdl=True)
        torch.cuda.synchronize()
        assert torch.equal(out[rs].view(torch.int16), o.view(torch.int16)), f"requests {first}..{first + n - 1}"
        first += n
    assert torch.equal(pool.view(torch.uint8), pool_ref.view(torch.uint8))

