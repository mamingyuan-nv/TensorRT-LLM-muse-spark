# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE: swa_cl8's partitions on 4-CTA clusters (swa_cl8w), the same bits.

* Every request's output and every K/V byte of a swa_cl8w step equal swa_cl8's on the same step (2..16 requests,
  eagerly and replayed from a CUDA graph behind the projection GEMM), and the scored configuration's calls (cap 8) on
  groups of the same requests.
* At 16 requests x 2 KV heads the build keeps its 32 4-CTA clusters co-resident on an idle device.
Unset, the knob is off.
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
    reason="CL8 is built for sm_103",
)


def _sb():
    return importlib.import_module(f"{TARGET}.ops.attention.swa_block")


def test_defaults_off():
    if os.environ.get("MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE") is None:
        assert _sb()._CL8W_RANGE is None


def test_range():
    sb = _sb()
    assert sb._cl8w_range("0") is None and sb._cl8w_range("") is None
    assert sb._cl8w_range("1") == (9, 16)
    assert sb._cl8w_range("10:14") == (10, 14)
    for bad in ("2", "1:16", "9:17", "12:10", "a:b", "9-16"):
        with pytest.raises(ValueError):
            sb._cl8w_range(bad)


def _step(reqs: int, seed: int):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(seed)
    pages = -(-(CONTEXT + M) // PAGE)
    pool = (torch.randn(reqs * 2 * pages, HKV, PAGE, D, generator=g, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    # each request's pages scattered over the pool (K and V tables distinct)
    perm = torch.randperm(reqs * 2 * pages, generator=g, device=dev).to(torch.int32)
    table = perm.view(reqs, 2, pages).contiguous()
    lens = torch.randint(CONTEXT - 300, CONTEXT, (reqs,), generator=g, device=dev).to(torch.int32) + M
    lens[0] = 40 + M  # one short request: most of its partitions hold no cached key
    positions = (
        (lens.view(reqs, 1) - M + torch.arange(M, device=dev, dtype=torch.int32)).reshape(-1).contiguous()
    )
    x = torch.randn(reqs * M, HIDDEN, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(2 * (HQ + HKV) * D, HIDDEN, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    angles = torch.rand(CONTEXT + 64, D // 2, generator=g, device=dev) * 6.28
    cos_sin = torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()
    qkv = torch.empty(reqs * M, 2 * (HQ + HKV) * D, dtype=torch.bfloat16, device=dev)
    return dict(pool=pool, table=table, lens=lens, positions=positions, x=x, w=w, qkv=qkv, cos_sin=cos_sin)


def _call(sb, qkv, pool, table, lens, positions, cos_sin):
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    rows = qkv.shape[0]
    gate = qkv[:, : 2 * HQ * D].view(rows, HQ, 2 * D)[..., D:]
    return sb.swa_block_multi_attention(
        qkv, pool, table, lens, torch.ones(1, dtype=torch.float32, device=pool.device), HQ, HKV, WINDOW,
        pda.window_splits(WINDOW), True, fused_prep=True, cos_sin=cos_sin, position_ids=positions, prep_eps=1e-6,
        q_scale=0.125, qkv_permuted=False, gate=gate, gate_eps=1e-6, enable_pdl=True,
    )


def _block(sb, s, pool):
    return _call(sb, s["qkv"], pool, s["table"], s["lens"], s["positions"], s["cos_sin"])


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


def _scored(sb, monkeypatch, max_requests: int = 16, late: int = 0):
    for name, value in dict(
        _TEP8_SWA_CL8="1", _SWA_ONE2=True, _CL8_2CTA=True, _CL8_TEP8_MIN_REQUESTS=2,
        _CL8_TEP8_MAX_REQUESTS=max_requests, _CL8_TEP8_LATE_MIN_REQUESTS=late,
    ).items():
        monkeypatch.setattr(sb, name, value)


@SM103
@pytest.mark.parametrize("reqs", [2, 5, 8, 9, 12, 15, 16])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("late", [0, 9])
def test_onewave_same_bits(monkeypatch, reqs, graph, late):
    sb = _sb()
    _scored(sb, monkeypatch, late=late)
    s = _step(reqs, seed=101 + reqs)
    monkeypatch.setattr(sb, "_CL8W_RANGE", None)
    out_a, pool_a = _run(sb, s, graph)
    monkeypatch.setattr(sb, "_CL8W_RANGE", (2, 16))
    calls = []
    real = sb._cl8w_function
    monkeypatch.setattr(sb, "_cl8w_function", lambda *a: calls.append(a) or real(*a))
    out_b, pool_b = _run(sb, s, graph)
    assert calls, "the one-wave build did not take the step"
    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    assert torch.equal(pool_a.view(torch.uint8), pool_b.view(torch.uint8))
    assert not torch.equal(pool_a.view(torch.uint8), s["pool"].view(torch.uint8))  # the step's K/V were appended


SPLITS = {9: (5, 4), 12: (8, 4), 16: (8, 8)}  # the multi op takes 2.. requests


@SM103
@pytest.mark.parametrize("reqs", sorted(SPLITS))
def test_onewave_equals_the_scored_configuration(monkeypatch, reqs):
    """Every request's output and K/V bytes of a one-wave step equal the cap-8 CL8 calls on groups of its requests."""
    sb = _sb()
    _scored(sb, monkeypatch)
    monkeypatch.setattr(sb, "_CL8W_RANGE", (9, 16))
    s = _step(reqs, seed=7 + reqs)
    torch.matmul(s["x"], s["w"].t(), out=s["qkv"])
    pool = s["pool"].clone()
    out = _block(sb, s, pool)
    torch.cuda.synchronize()
    _scored(sb, monkeypatch, max_requests=8)
    monkeypatch.setattr(sb, "_CL8W_RANGE", None)
    pool_ref = s["pool"].clone()
    first = 0
    for n in SPLITS[reqs]:
        rs = slice(first * M, (first + n) * M)
        o = _call(sb, s["qkv"][rs].contiguous(), pool_ref, s["table"][first:first + n].contiguous(),
                  s["lens"][first:first + n].contiguous(), s["positions"][rs].contiguous(), s["cos_sin"])
        torch.cuda.synchronize()
        assert torch.equal(out[rs].view(torch.int16), o.view(torch.int16)), f"requests {first}..{first + n - 1}"
        first += n
    assert torch.equal(pool.view(torch.uint8), pool_ref.view(torch.uint8))


@SM103
def test_onewave_clusters_fit_one_wave():
    sb = _sb()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.zeros(1, device=dev)  # a context for the driver calls
    fn = sb._cl8w_function(dev, False, HKV)
    assert fn[3] >= 16 * HKV, f"{fn[3]} co-resident 4-CTA clusters"
