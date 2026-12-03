# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS: the TEP8 one-cluster sliding-window block on steps of 9..N requests.

Unset, nothing changes (the caps are the image's). Set (here: the module attributes it sets, on a TEP8 rank's shapes),
a step of up to N requests runs CL8's two-CTA build, every request's output and K/V bytes are the ones it gets in an
8-request step (each (request, KV head) is its own cluster), the K/V bytes equal the reference's, and the output is
within the band CL8 holds against the float reference at 5..8 requests; a step CL8 cannot take raises.
"""

import importlib
import os

import pytest
import torch

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
)
HQ, HKV, D, PAGE, WINDOW, M = 16, 2, 64, 32, 2048, 8
CONTEXT = 2048 + 40


def _sb():
    return importlib.import_module(f"{TARGET}.ops.attention.swa_block")


def test_default_caps_unchanged():
    if os.environ.get("MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS") is not None:
        pytest.skip("the knob is set in this environment")
    sb = _sb()
    assert sb._CL8_TEP8_MAX_REQUESTS == 8
    assert sb.multi_max_requests(4) == sb.MULTI_MAX_REQUESTS
    assert sb.multi_max_requests(2) == (8 if sb._SWA_ONE2 else sb.MULTI_MAX_REQUESTS)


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
    lens = (
        torch.randint(CONTEXT - 300, CONTEXT, (reqs,), generator=g, device=dev).to(torch.int32) + M
    )
    positions = (
        (lens.view(reqs, 1) - M + torch.arange(M, device=dev, dtype=torch.int32))
        .reshape(-1)
        .contiguous()
    )
    qkv = torch.randn(reqs * M, 2 * (HQ + HKV) * D, generator=g, device=dev).to(torch.bfloat16)
    gate = torch.randn(reqs * M, HQ * D, generator=g, device=dev).to(torch.bfloat16)
    angles = torch.rand(CONTEXT + 64, D // 2, generator=g, device=dev) * 6.28
    cos_sin = torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()
    return dict(
        pool=pool, table=table, lens=lens, positions=positions, qkv=qkv, gate=gate, cos_sin=cos_sin
    )


def _call(fn, s, pool, sl=slice(None), reqs_sl=slice(None)):
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    return fn(
        s["qkv"][sl].contiguous(),
        pool,
        s["table"][reqs_sl].contiguous(),
        s["lens"][reqs_sl].contiguous(),
        torch.ones(1, dtype=torch.float32, device=pool.device),
        HQ,
        HKV,
        WINDOW,
        pda.window_splits(WINDOW),
        True,
        fused_prep=True,
        cos_sin=s["cos_sin"],
        position_ids=s["positions"][sl].contiguous(),
        prep_eps=1e-6,
        q_scale=0.125,
        qkv_permuted=False,
        gate=s["gate"][sl].contiguous(),
        gate_eps=1e-6,
        enable_pdl=True,
    )


#: The F11 scored configuration of the TEP8 CL8 gate (MUSESPARK_OPEN_TEP8_SWA_CL8=1, ..._CL8_2CTA=1,
#: ..._CL8_MIN_REQUESTS=2, ONE2 on): 2..8-request steps on CL8, the two-CTA build where the one-CTA build's clusters do
#: not all fit one wave (8 requests), the one-CTA build below. The bits the precision gate passed.
SCORED = dict(_TEP8_SWA_CL8="1", _SWA_ONE2=True, _CL8_2CTA=True, _CL8_TEP8_MIN_REQUESTS=2)
#: Each wide step and the scored-configuration calls its requests are compared with (every group of 2..8 requests:
#: a 1-request step is not CL8's).
SPLITS = {9: (5, 4), 10: (8, 2), 12: (8, 4), 13: (8, 5), 15: (8, 7), 16: (8, 8)}


@pytest.fixture
def wide(monkeypatch):
    sb = _sb()
    for name, value in SCORED.items():
        monkeypatch.setattr(sb, name, value)
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 16)
    return sb


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CL8 is built for sm_103",
)
@pytest.mark.parametrize("reqs", sorted(SPLITS))
def test_cl8_wide_equals_the_scored_configuration(wide, monkeypatch, reqs):
    """Every request's output and every K/V byte of a ``reqs``-request step with the knob at 16 equal the scored
    configuration's calls on groups of at most 8 of the same requests (the knob unset: cap 8); the K/V bytes equal
    the op's reference, and the output is within CL8's band against it."""
    sb = wide
    assert sb.multi_max_requests(2) == 16
    op = sb.swa_block_multi_attention
    s = _step(reqs, seed=reqs)
    pool_wide, pool_scored, pool_ref = s["pool"].clone(), s["pool"].clone(), s["pool"].clone()
    out = _call(op, s, pool_wide)
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 8)
    assert sb.multi_max_requests(2) == 8
    parts, first = [], 0
    for size in SPLITS[reqs]:
        parts.append(
            _call(
                op,
                s,
                pool_scored,
                sl=slice(first * M, (first + size) * M),
                reqs_sl=slice(first, first + size),
            )
        )
        first += size
    scored = torch.cat(parts)
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    ref = op.reference(
        s["qkv"],
        pool_ref,
        s["table"],
        s["lens"],
        torch.ones(1, dtype=torch.float32, device=pool_ref.device),
        HQ,
        HKV,
        WINDOW,
        pda.window_splits(WINDOW),
        True,
        fused_prep=True,
        cos_sin=s["cos_sin"],
        position_ids=s["positions"],
        prep_eps=1e-6,
        q_scale=0.125,
        qkv_permuted=False,
        gate=s["gate"],
        gate_eps=1e-6,
    )
    torch.cuda.synchronize()
    differ = (out.view(torch.int16) != scored.view(torch.int16)).nonzero()
    assert differ.numel() == 0, (
        f"{differ.shape[0]} output elements differ, first at row {differ[0, 0].item()}"
    )
    assert torch.equal(pool_wide.view(torch.uint8), pool_scored.view(torch.uint8))
    assert torch.equal(pool_wide.view(torch.uint8), pool_ref.view(torch.uint8))
    err = (out.float() - ref.float()).abs()
    assert float(err.max()) <= 0.0625 and float(err.mean()) <= 5e-4, (
        float(err.max()),
        float(err.mean()),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CL8 is built for sm_103",
)
def test_cl8_wide_refuses_loudly(wide, monkeypatch):
    """A step of more than 8 requests that CL8 does not take raises instead of running a kernel outside its range."""
    sb = wide
    monkeypatch.setattr(sb, "_cl8_tep8_function", lambda *args, **kwargs: None)
    s = _step(9, seed=3)
    with pytest.raises(RuntimeError, match="not taken by CL8"):
        _call(sb.swa_block_multi_attention, s, s["pool"].clone())


def _attention_module():
    return importlib.import_module(f"{TARGET}.kernels.swa_block.attention")


@pytest.mark.parametrize("knob", [8, 16])
def test_step_routing_beyond_the_knob_is_the_image_path(monkeypatch, knob):
    """With N = knob: the layer takes 2..N-request steps on the block and hands every larger step (17..31 at N = 16)
    to the base class, as with the knob unset; ``multi_request_prep_append`` keeps folding exactly those larger
    steps. So a 17..31-request step runs the same kernels with the knob at 16 as without it."""
    from types import SimpleNamespace

    sb = _sb()
    att = _attention_module()
    monkeypatch.setattr(sb, "_TEP8_SWA_CL8", "1")
    monkeypatch.setattr(sb, "_SWA_ONE2", True)
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", knob)
    layer = SimpleNamespace(_swa_multi=True, num_key_value_heads=2)
    for n in range(2, 32):
        md = SimpleNamespace(
            num_seqs=n, num_tokens=8 * n, num_generations=n, seq_lens=torch.full((n,), 8)
        )
        assert att._SwaBlock._step_requests(layer, md) == (n if n <= knob else 1), n

    class FakeSlidingAttention(att._SwaBlock):
        is_sliding = True
        num_key_value_heads = 2
        _mr_append_min_seqs = 2

    attention = FakeSlidingAttention()
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention, layer_idx=0)])
    assert att.install_multi(model) == 1
    assert attention._swa_multi is True
    assert attention._mr_append_min_seqs == knob + 1
