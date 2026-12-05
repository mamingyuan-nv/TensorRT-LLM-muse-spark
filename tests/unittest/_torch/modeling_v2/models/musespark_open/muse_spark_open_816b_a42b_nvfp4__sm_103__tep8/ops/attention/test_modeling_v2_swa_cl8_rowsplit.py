# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT: swa_cl8's rows on two clusters per (request, KV head) (swa_cl8r), the
same bits.

* Every request's output and every K/V byte of a swa_cl8r step equal swa_cl8's on the same step (2..9 requests: the
  one-CTA build up to 3 requests, the two-CTA build above), eagerly and replayed from a CUDA graph behind the projection
  GEMM, with the PDL and the late launch.
* The one-CTA build keeps 2 x 3 x 2 KV heads clusters co-resident on an idle device, the two-CTA build 2 x 9 x 2;
  the one-CTA build spills at most one 8-byte slot.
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
    if os.environ.get("MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT") is None:
        assert _sb()._CL8R_REQUESTS == frozenset()


def test_maskinit_default_off():
    if os.environ.get("MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_MASKINIT") is None:
        assert _sb()._CL8_MASKINIT is False


def test_requests():
    sb = _sb()
    assert sb._cl8r_requests("") == frozenset() and sb._cl8r_requests("0") == frozenset()
    assert sb._cl8r_requests("2-3,8") == frozenset({2, 3, 8})
    assert sb._cl8r_requests("9") == frozenset({9})
    for bad in ("1", "2-10", "3-2", "a", "2:3", "2,"):
        with pytest.raises(ValueError):
            sb._cl8r_requests(bad)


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
    # the KV scale is read before the kernels' dependency wait: like the model's, a tensor no kernel of the step writes
    # (made outside any capture; one built inside the graph right before the launch could still be in flight)
    kv_scale = torch.ones(1, dtype=torch.float32, device=dev)
    return dict(pool=pool, table=table, lens=lens, positions=positions, x=x, w=w, qkv=qkv, cos_sin=cos_sin,
                kv_scale=kv_scale)


def _call(sb, qkv, pool, table, lens, positions, cos_sin, kv_scale):
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    rows = qkv.shape[0]
    gate = qkv[:, : 2 * HQ * D].view(rows, HQ, 2 * D)[..., D:]
    return sb.swa_block_multi_attention(
        qkv, pool, table, lens, kv_scale, HQ, HKV, WINDOW,
        pda.window_splits(WINDOW), True, fused_prep=True, cos_sin=cos_sin, position_ids=positions, prep_eps=1e-6,
        q_scale=0.125, qkv_permuted=False, gate=gate, gate_eps=1e-6, enable_pdl=True,
    )


def _block(sb, s, pool):
    return _call(sb, s["qkv"], pool, s["table"], s["lens"], s["positions"], s["cos_sin"], s["kv_scale"])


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
@pytest.mark.parametrize("reqs", [2, 3, 4, 6, 9])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("late", [0, 3])
def test_rowsplit_same_bits(monkeypatch, reqs, graph, late):
    sb = _sb()
    _scored(sb, monkeypatch, late=late)
    s = _step(reqs, seed=301 + reqs)
    monkeypatch.setattr(sb, "_CL8R_REQUESTS", frozenset())
    out_a, pool_a = _run(sb, s, graph)
    monkeypatch.setattr(sb, "_CL8R_REQUESTS", frozenset(range(2, sb.CL8R_REQUEST_LIMIT + 1)))
    chosen = []
    real = sb._cl8r_tep8_function
    monkeypatch.setattr(sb, "_cl8r_tep8_function", lambda *a: chosen.append(real(*a)) or chosen[-1])
    out_b, pool_b = _run(sb, s, graph)
    assert chosen and all(c is not None for c in chosen), "the row-split build did not take the step"
    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    assert torch.equal(pool_a.view(torch.uint8), pool_b.view(torch.uint8))
    assert not torch.equal(pool_a.view(torch.uint8), s["pool"].view(torch.uint8))  # the step's K/V were appended


@SM103
@pytest.mark.parametrize("reqs", [2, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("graph", [False, True])
def test_cl8_maskinit_same_bits(monkeypatch, reqs, graph):
    """MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_MASKINIT: swa_cl8's one-CTA build (up to 7 requests) with the mask as the QK
    initial value gives swa_cl8's bits; the two-CTA build (8+) is untouched."""
    sb = _sb()
    _scored(sb, monkeypatch)
    monkeypatch.setattr(sb, "_CL8R_REQUESTS", frozenset())
    s = _step(reqs, seed=401 + reqs)
    out_a, pool_a = _run(sb, s, graph)
    monkeypatch.setattr(sb, "_CL8_MASKINIT", True)
    out_b, pool_b = _run(sb, s, graph)
    if reqs <= 7:
        assert any(k[-1] == "maskinit" for k in sb._CL8_FN), "the MASKINIT build did not run"
    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    assert torch.equal(pool_a.view(torch.uint8), pool_b.view(torch.uint8))


@SM103
def test_rowsplit_one_cta_local_memory():
    from cuda.bindings import driver as cu

    sb = _sb()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.zeros(1, device=dev)
    err, lmem = cu.cuFuncGetAttribute(
        cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, sb._cl8r_function(dev, False, HKV)[0]
    )
    # the QK accumulators live across the dependency wait (the mask as their initial value): one 8-byte spill slot
    assert int(err) == 0 and lmem <= 8


@SM103
def test_rowsplit_clusters_fit_one_wave():
    sb = _sb()
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.zeros(1, device=dev)  # a context for the driver calls
    assert sb._cl8r_function(dev, False, HKV)[3] >= 2 * 3 * HKV
    assert sb._cl8r_function(dev, False, HKV, 2)[3] >= 2 * 9 * HKV
