# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``drafter_window_attention`` (``kernels/drafter_window_attention``).

CPU: the install (DFlash 7 only, both load stages, idempotent, refusals) and the per-call choice (shapes only; the
built-in gets every argument back). GPU (sm103 / sm107): the wrapped call on the in-place arena's one-column-stride view
against FlashAttention-2 under the colleague's gate (vs float64: max error within one ulp of the row scale above FA2's,
mean within 10 %), eager and under CUDA-graph replay, at 1 / 4 / 5 / 24 / 32 requests.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    drafter_window_attention as dwa,
)

ENV = gen_levers.ENV
WINDOW = (2047, 2047)


def _dflash_config(draft_len=7):
    mode = SimpleNamespace(name="DFLASH")
    return SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=mode, max_draft_len=draft_len))


def _shell(draft, config=None):
    return SimpleNamespace(llm=SimpleNamespace(model_config=config or _dflash_config(), draft_model=draft))


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return "builtin"


def _fake_ops(monkeypatch, wide_ok=True, one_ok=True):
    one = SimpleNamespace(unsupported_reason=lambda *a: None if one_ok else "no",
                          dflash_window_attention=lambda *a: "one")
    wide = SimpleNamespace(wide_unsupported_reason=lambda *a: None if wide_ok else "no",
                           dflash_window_attention_wide=lambda *a: "wide")
    monkeypatch.setattr(dwa, "ops", lambda: (one, wide))


def test_the_lever_is_named_in_install_order():
    assert "drafter_window_attention" in gen_levers.LEVERS
    assert gen_levers.requested({ENV: "drafter_window_attention,drafter_conv_fused"}) == (
        "drafter_conv_fused", "drafter_window_attention")


def test_install_needs_dflash7_and_a_vanilla_drafter(monkeypatch):
    _fake_ops(monkeypatch)
    draft = SimpleNamespace(dflash_attention_backend="VANILLA", _dflash_flash_attention=_Recorder())
    for config in (SimpleNamespace(spec_config=None), _dflash_config(3)):
        with pytest.raises(ValueError, match="needs DFlash with 7 drafts"):
            gen_levers.install_drafter_window_attention(_shell(draft, config), "post")
    with pytest.raises(ValueError, match="not VANILLA"):
        gen_levers.install_drafter_window_attention(
            _shell(SimpleNamespace(dflash_attention_backend="TRTLLM", _dflash_flash_attention=None)), "post")
    with pytest.raises(ValueError, match="no VANILLA block attention"):
        gen_levers.install_drafter_window_attention(
            _shell(SimpleNamespace(dflash_attention_backend="VANILLA", _dflash_flash_attention=None)), "post")


def test_install_waits_for_the_drafter_at_load_and_is_idempotent(monkeypatch):
    _fake_ops(monkeypatch)
    assert gen_levers.install_drafter_window_attention(_shell(None), "load") is False
    with pytest.raises(ValueError, match="no drafter after the load"):
        gen_levers.install_drafter_window_attention(_shell(None), "post")
    builtin = _Recorder()
    draft = SimpleNamespace(dflash_attention_backend="VANILLA", _dflash_flash_attention=builtin)
    assert gen_levers.install_drafter_window_attention(_shell(draft), "load") is True
    wrapped = draft._dflash_flash_attention
    assert isinstance(wrapped, dwa.DrafterWindowAttention) and wrapped.builtin is builtin
    assert gen_levers.install_drafter_window_attention(_shell(draft), "post") is False
    assert draft._dflash_flash_attention is wrapped


def test_load_gen_levers_installs_it_only_when_named(monkeypatch):
    _fake_ops(monkeypatch)
    draft = SimpleNamespace(dflash_attention_backend="VANILLA", _dflash_flash_attention=_Recorder())
    assert gen_levers.load_gen_levers(_shell(draft), {ENV: "drafter_conv_fused"}, stage="post") == ()
    assert not isinstance(draft._dflash_flash_attention, dwa.DrafterWindowAttention)
    assert gen_levers.load_gen_levers(_shell(draft), {ENV: "drafter_window_attention"}, stage="post") == (
        "drafter_window_attention",)


@pytest.mark.parametrize("batch, block, expect", [(24, 8, "wide"), (5, 8, "wide"), (128, 8, "wide"), (4, 8, "one"),
                                                  (1, 8, "one"), (129, 8, "one")])
def test_the_choice_reads_the_block_rows(monkeypatch, batch, block, expect):
    _fake_ops(monkeypatch)
    attn = dwa.DrafterWindowAttention(_Recorder(), True)
    q = torch.empty(batch, block, 64, 128, dtype=torch.bfloat16)
    k = torch.empty(4, 16, 8, 128, dtype=torch.bfloat16)
    s = torch.empty(batch, dtype=torch.int32)
    assert attn.choice(q, k, k, s, s, False, WINDOW, {}) == expect
    assert attn(q, k, k, s, s, False, WINDOW) == expect


def test_every_other_call_goes_to_the_builtin_with_its_arguments(monkeypatch):
    _fake_ops(monkeypatch, wide_ok=False, one_ok=False)
    builtin = _Recorder()
    attn = dwa.DrafterWindowAttention(builtin, True)
    q = torch.empty(24, 8, 64, 128, dtype=torch.bfloat16)
    k = torch.empty(4, 16, 8, 128, dtype=torch.bfloat16)
    s = torch.empty(24, dtype=torch.int32)
    assert attn(q=q, k_cache=k, v_cache=k, cache_seqlens=s, cache_batch_idx=s, causal=False, window_size=WINDOW) == "builtin"
    assert builtin.calls[-1]["q"] is q and builtin.calls[-1]["window_size"] == WINDOW
    _fake_ops(monkeypatch)
    attn = dwa.DrafterWindowAttention(builtin, True)
    for kwargs in (dict(causal=True), dict(cache_seqlens=None), dict(softmax_scale=0.1)):
        args = dict(q=q, k_cache=k, v_cache=k, cache_seqlens=s, cache_batch_idx=s, causal=False, window_size=WINDOW)
        args.update(kwargs)
        assert attn(**args) == "builtin"
        assert all(builtin.calls[-1][key] is value or builtin.calls[-1][key] == value for key, value in kwargs.items())


# --- GPU: the wrapped call vs FlashAttention-2 on the in-place arena view ------------------------------------------

def _gpu_ok():
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return 10 * major + minor in (103, 107)


def _arena(batch, layers=5, nkv=8, hd=128, cols=2064, runway=256, seed=0):
    """The in-place arena's one-column-stride view and each request's virtual row (``dflash.py`` layout)."""
    region, col, slots = cols + runway, nkv * hd, batch + 8
    g = torch.Generator(device="cpu").manual_seed(seed)
    kbuf = (torch.randn(slots * layers * region * col, generator=g) * 0.5).to("cuda", torch.bfloat16)
    vbuf = (torch.randn(slots * layers * region * col, generator=g) * 0.5).to("cuda", torch.bfloat16)
    rows = slots * layers * region - (layers - 1) * region - cols + 1
    size, stride = (rows, layers, cols, nkv, hd), (col, region * col, col, hd, 1)
    slot_ids = torch.randperm(slots, generator=g)[:batch]
    off = torch.randint(0, runway, (batch,), generator=g)
    vrow = (slot_ids * layers * region + off).to(torch.int32).cuda()
    return kbuf.as_strided(size, stride), vbuf.as_strided(size, stride), vrow


@pytest.mark.skipif(not _gpu_ok(), reason="needs an sm103 / sm107 GPU")
@pytest.mark.parametrize("batch", [1, 4, 5, 24, 32])
@pytest.mark.parametrize("graph", [False, True])
def test_the_wrapped_call_meets_the_colleagues_gate_against_fa2(batch, graph):
    from flash_attn import flash_attn_with_kvcache

    cols, block, hq, nkv, hd = 2064, 8, 64, 8, 128
    k_view, v_view, vrow = _arena(batch, cols=cols)
    seqlens = torch.full((batch,), cols, dtype=torch.int32, device="cuda")
    g = torch.Generator(device="cpu").manual_seed(batch)
    q = (torch.randn(batch, block, hq, hd, generator=g)).to("cuda", torch.bfloat16)
    attn = dwa.DrafterWindowAttention(flash_attn_with_kvcache, True)
    args = dict(q=q, k_cache=k_view[:, 2], v_cache=v_view[:, 2], cache_seqlens=seqlens, cache_batch_idx=vrow,
                causal=False, window_size=WINDOW)
    assert attn.choice(q, args["k_cache"], args["v_cache"], seqlens, vrow, False, WINDOW, {}) == (
        "wide" if batch >= 5 else "one")
    ref_fa2 = flash_attn_with_kvcache(**args)
    if graph:
        out = torch.empty_like(ref_fa2)
        attn(**args)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out.copy_(attn(**args))
        cg.replay()
        torch.cuda.synchronize()
    else:
        out = attn(**args)
    # float64 reference over each request's window (the same BF16 inputs)
    k = torch.stack([k_view[int(vrow[b]), 2, :cols] for b in range(batch)]).double()
    v = torch.stack([v_view[int(vrow[b]), 2, :cols] for b in range(batch)]).double()
    qq = q.double().view(batch, block, nkv, hq // nkv, hd)
    s = torch.einsum("bmkgd,bnkd->bkgmn", qq, k) / hd ** 0.5
    qpos = torch.arange(cols - block, cols, device="cuda").view(block, 1)
    kpos = torch.arange(cols, device="cuda").view(1, cols)
    s = s.masked_fill((kpos < qpos - WINDOW[0]) | (kpos > qpos + WINDOW[1]), float("-inf"))
    ref = torch.einsum("bkgmn,bnkd->bmkgd", torch.softmax(s, -1), v).reshape(batch, block, hq, hd)
    err, err_fa2 = (out.double() - ref).abs(), (ref_fa2.double() - ref).abs()
    ulp = torch.finfo(torch.bfloat16).eps * ref.abs().amax(dim=-1, keepdim=True)
    assert bool((err <= err_fa2.amax() + ulp).all())
    assert float(err.mean()) <= 1.10 * float(err_fa2.mean())
    assert torch.isfinite(out).all()
