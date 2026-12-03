# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS: the TEP8 sliding-window block as 4-CTA clusters (CL4) on wide steps.

Unset, nothing changes (caps, routing, the fused-gate row limit). Set (here: the module attributes it sets, on a TEP8
rank's shapes), a step above the layer's other paths' range runs CL4: every request's output and K/V bytes do not
depend on the other requests of the call (split calls are byte-identical), the K/V bytes equal the reference's, the
output is within the band CL8 holds against the float reference on the same inputs, CUDA-graph replays equal eager
calls, and a step in CL4's range that CL4 cannot take raises. CL4 is a tolerance item: not bit-identical to CL8.
"""

import importlib
import json
import os

import pytest
import torch

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
)
HQ, HKV, D, PAGE, WINDOW, M = 16, 2, 64, 32, 2048, 8
CONTEXT = 2048 + 40

GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="CL4 is built for sm_103",
)


def _sb():
    return importlib.import_module(f"{TARGET}.ops.attention.swa_block")


def _attention_module():
    return importlib.import_module(f"{TARGET}.kernels.swa_block.attention")


def test_default_off_unchanged():
    """Unset: CL4 serves nothing, the caps are the ones without it and no step is a wide step at the default CL8 cap
    (the fused-gate row limit is the image's)."""
    if os.environ.get("MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS") is not None:
        pytest.skip("the knob is set in this environment")
    sb = _sb()
    assert sb._CL4_TEP8_MAX_REQUESTS == 0
    for hkv in (2, 4):
        assert sb.multi_max_requests(hkv) == sb._cl4_floor(hkv)
        assert not any(sb._cl4_serves(hkv, n) for n in range(1, 64))
    assert sb.multi_max_requests(4) == sb.MULTI_MAX_REQUESTS
    if os.environ.get("MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS") is None:
        assert not any(sb.wide_step(2, n) for n in range(1, 64))


@pytest.mark.parametrize("cl8_cap", [8, 16])
def test_routing_with_cl4(monkeypatch, cl8_cap):
    """M = 31 over a CL8 cap N: CL4 serves N+1..31 on 2-KV-head layers only; the layer takes 2..31-request steps,
    multi_request_prep_append folds only steps above 31, and a wide step's gate is fused up to 31 x 8 rows."""
    from types import SimpleNamespace

    sb = _sb()
    att = _attention_module()
    monkeypatch.setattr(sb, "_TEP8_SWA_CL8", "1")
    monkeypatch.setattr(sb, "_SWA_ONE2", True)
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", cl8_cap)
    monkeypatch.setattr(sb, "_CL4_TEP8_MAX_REQUESTS", 31)
    assert sb.multi_max_requests(2) == 31
    assert sb.multi_max_requests(4) == sb.MULTI_MAX_REQUESTS
    for n in range(1, 40):
        assert sb._cl4_serves(2, n) == (cl8_cap < n <= 31), n
        assert not sb._cl4_serves(4, n)
        assert sb.wide_step(2, n) == (8 < n <= 31), n
        assert not sb.wide_step(4, n)
    layer = SimpleNamespace(_swa_multi=True, num_key_value_heads=2)
    for n in range(2, 34):
        md = SimpleNamespace(
            num_seqs=n, num_tokens=8 * n, num_generations=n, seq_lens=torch.full((n,), 8)
        )
        assert att._SwaBlock._step_requests(layer, md) == (n if n <= 31 else 1), n

    class FakeSlidingAttention(att._SwaBlock):
        is_sliding = True
        num_key_value_heads = 2
        num_heads = HQ
        head_dim = D
        _mr_append_min_seqs = 2

    attention = FakeSlidingAttention()
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention, layer_idx=0)])
    assert att.install_multi(model) == 1
    assert attention._mr_append_min_seqs == 32
    if torch.cuda.is_available():
        for n in (1, 16, 17, 31):
            q = torch.empty(8 * n, 2 * (HQ + HKV) * D, dtype=torch.bfloat16, device="cuda")
            attention._swa_gate = torch.empty(8 * n, HQ, D, dtype=torch.bfloat16, device="cuda")
            assert attention._fits_fused_gate(q, n), n
        # without the knobs a step of more than 16 requests is not fused (the image's row limit)
        monkeypatch.setattr(sb, "_CL4_TEP8_MAX_REQUESTS", 0)
        monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 8)
        q = torch.empty(8 * 17, 2 * (HQ + HKV) * D, dtype=torch.bfloat16, device="cuda")
        attention._swa_gate = torch.empty(8 * 17, HQ, D, dtype=torch.bfloat16, device="cuda")
        assert not attention._fits_fused_gate(q, 17)
        attention._swa_gate = None


def _step(reqs: int, seed: int, context: int = CONTEXT):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(seed)
    pages = -(-(context + M) // PAGE)
    pool = (torch.randn(reqs * 2 * pages, HKV, PAGE, D, generator=g, device=dev) * 0.5).to(
        torch.float8_e4m3fn
    )
    table = (
        torch.arange(reqs * 2 * pages, dtype=torch.int32, device=dev)
        .view(reqs, 2, pages)
        .contiguous()
    )
    # contexts from a few keys (the window not full) to a full window behind the step
    lens = torch.randint(context - 300, context, (reqs,), generator=g, device=dev).to(torch.int32)
    lens[: max(1, reqs // 8)] = torch.randint(
        40, 600, (max(1, reqs // 8),), generator=g, device=dev
    ).to(torch.int32)
    lens = (lens + M).contiguous()
    positions = (
        (lens.view(reqs, 1) - M + torch.arange(M, device=dev, dtype=torch.int32))
        .reshape(-1)
        .contiguous()
    )
    qkv = torch.randn(reqs * M, 2 * (HQ + HKV) * D, generator=g, device=dev).to(torch.bfloat16)
    gate = torch.randn(reqs * M, HQ * D, generator=g, device=dev).to(torch.bfloat16)
    angles = torch.rand(context + 64, D // 2, generator=g, device=dev) * 6.28
    cos_sin = torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()
    return dict(
        pool=pool, table=table, lens=lens, positions=positions, qkv=qkv, gate=gate, cos_sin=cos_sin
    )


def _args(s, pool, sl=slice(None), reqs_sl=slice(None)):
    pda = importlib.import_module(f"{TARGET}.ops.attention.paged_decode_attention")
    return (
        (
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
        ),
        dict(
            fused_prep=True,
            cos_sin=s["cos_sin"],
            position_ids=s["positions"][sl].contiguous(),
            prep_eps=1e-6,
            q_scale=0.125,
            qkv_permuted=False,
            gate=s["gate"][sl].contiguous(),
            gate_eps=1e-6,
        ),
    )


def _call(fn, s, pool, sl=slice(None), reqs_sl=slice(None)):
    a, kw = _args(s, pool, sl, reqs_sl)
    return fn(*a, enable_pdl=True, **kw)


def _reference(op, s, pool):
    a, kw = _args(s, pool)
    return op.reference(*a, **kw)


#: The F11 scored configuration of the TEP8 gates plus CL4 at 31: ONE2 / CL8 up to 8 requests, CL4 9..31.
SCORED = dict(_TEP8_SWA_CL8="1", _SWA_ONE2=True, _CL8_2CTA=True, _CL8_TEP8_MIN_REQUESTS=2)


@pytest.fixture
def cl4(monkeypatch):
    sb = _sb()
    for name, value in SCORED.items():
        monkeypatch.setattr(sb, name, value)
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 8)
    monkeypatch.setattr(sb, "_CL4_TEP8_MAX_REQUESTS", 31)
    return sb


def _bf16_ulps(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """|a - ref| in BF16 ulps of ref (2**(e - 8) for ref = m 2**e, m in [0.5, 1))."""
    r = ref.float()
    _, e = torch.frexp(r.abs().clamp_min(2.0**-126))
    return (a.float() - r).abs() / torch.ldexp(torch.ones_like(r), e - 8)


def _errors(out, ref):
    err = (out.float() - ref.float()).abs()
    u = _bf16_ulps(out, ref)
    n = u.numel()
    return dict(
        max_abs=float(err.max()),
        mean_abs=float(err.mean()),
        ulp_max=float(u.max()),
        ulp0=float((u < 0.5).sum()) / n,
        ulp_le2=float((u < 2.5).sum()) / n,
        ulp_gt16=float((u > 16.5).sum()) / n,
    )


def _cl8_two_cta(sb, s, pool):
    """CL8's two-CTA build on the whole step (the kernel v1 runs above 8 requests), called directly."""
    fn = sb._cl8_function(pool.device, False, HKV, 2)
    total = s["qkv"].shape[0]
    out = torch.empty((total, HQ * D), dtype=torch.bfloat16, device=pool.device)
    return sb._cl8_launch(
        fn,
        s["qkv"],
        pool,
        s["table"],
        s["lens"],
        torch.ones(1, dtype=torch.float32, device=pool.device),
        s["cos_sin"],
        s["positions"],
        1e-6,
        0.125,
        s["gate"],
        1e-6,
        out,
        False,
        True,
        True,
    )


#: Each step and the groups its requests are re-run in (every group is in CL4's range once its floor is lowered).
SPLITS = {17: (2, 7, 8), 20: (5, 15), 24: (3, 9, 12), 28: (2, 26), 31: (16, 15)}


@GPU
@pytest.mark.parametrize("reqs", sorted(SPLITS))
def test_cl4_requests_independent(cl4, monkeypatch, reqs):
    """Every request's output and K/V bytes of a ``reqs``-request CL4 call equal CL4 calls on groups of the same
    requests (each (request, KV head) is its own cluster): byte for byte."""
    sb = cl4
    op = sb.swa_block_multi_attention
    s = _step(reqs, seed=100 + reqs)
    pool_all, pool_parts = s["pool"].clone(), s["pool"].clone()
    out = _call(op, s, pool_all)
    # CL4 also takes the 2..8-request groups (the CL8 gate off: its branch would take them first)
    monkeypatch.setattr(sb, "_cl4_floor", lambda num_kv_heads: 1)
    monkeypatch.setattr(sb, "_TEP8_SWA_CL8", "0")
    parts, first = [], 0
    for size in SPLITS[reqs]:
        assert sb._cl4_serves(2, size)
        parts.append(
            _call(
                op,
                s,
                pool_parts,
                sl=slice(first * M, (first + size) * M),
                reqs_sl=slice(first, first + size),
            )
        )
        first += size
    torch.cuda.synchronize()
    split = torch.cat(parts)
    differ = (out.view(torch.int16) != split.view(torch.int16)).nonzero()
    assert differ.numel() == 0, f"{differ.shape[0]} differ, first at row {differ[0, 0].item()}"
    assert torch.equal(pool_all.view(torch.uint8), pool_parts.view(torch.uint8))


#: CL4's band against the op's float reference (each request alone, FP32): CL8's (the v1 band, 5..8-request steps
#: passed the precision gate with it). Both kernels share every rounding but the softmax partition: FP8 Q and K/V,
#: P in f16 per segment, f32 P.V / P.1, BF16 output and norm-gate; CL4's segments are 272 keys (CL8: 144) and a row
#: merges 4 partials (CL8: 8). So CL4 must also stay within CL8's own error on the same inputs, with a small margin:
#: mean |error| <= 1.1 x CL8's, the share of outputs within 2 BF16 ulps >= CL8's - 0.5 points.
BAND_MAX_ABS, BAND_MEAN_ABS = 0.0625, 5e-4


#: The CL4 variants: the default (S as chained f16 k16 MMAs, two passes), CL8's FP8 MMA for S (A/B), one pass (A/B).
VARIANTS = {"default": (True, False), "fp8_mma": (False, False), "one_pass": (True, True)}


@GPU
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("reqs", [17, 24, 31])
@pytest.mark.parametrize("seed", [1, 2])
def test_cl4_band_against_reference_and_cl8(cl4, monkeypatch, record_property, reqs, seed, variant):
    """CL4 (each variant) on a ``reqs``-request step: K/V bytes equal the op's reference (and CL8's), output within the
    band; CL8's two-CTA build on the same inputs is the comparison (both printed as one JSON line, with the share of
    outputs that differ from CL8 and from the default variant)."""
    sb = cl4
    op = sb.swa_block_multi_attention
    s = _step(reqs, seed=1000 * seed + reqs)
    pool4, pool8, poolr, poold = (s["pool"].clone() for _ in range(4))
    assert sb._cl4_serves(2, reqs)
    out_default = _call(op, s, poold)
    monkeypatch.setattr(sb, "_CL4_QK16", VARIANTS[variant][0])
    monkeypatch.setattr(sb, "_CL4_ONLINE", VARIANTS[variant][1])
    out4 = _call(op, s, pool4)
    out8 = _cl8_two_cta(sb, s, pool8)
    ref = _reference(op, s, poolr)
    torch.cuda.synchronize()
    assert torch.equal(pool4.view(torch.uint8), poolr.view(torch.uint8))
    assert torch.equal(pool4.view(torch.uint8), pool8.view(torch.uint8))
    e4, e8 = _errors(out4, ref), _errors(out8, ref)

    def ne(a, b):
        return float((a.view(torch.int16) != b.view(torch.int16)).float().mean())

    row = dict(reqs=reqs, seed=seed, variant=variant, cl4=e4, cl8=e8, cl4_ne_cl8=ne(out4, out8))
    row["cl4_ne_default"] = ne(out4, out_default)
    print("CL4_BAND " + json.dumps(row))
    record_property("cl4_band", json.dumps(row))
    assert e4["max_abs"] <= BAND_MAX_ABS and e4["mean_abs"] <= BAND_MEAN_ABS, e4
    assert e4["mean_abs"] <= 1.1 * e8["mean_abs"], (e4, e8)
    assert e4["ulp_le2"] >= e8["ulp_le2"] - 0.005, (e4, e8)


@GPU
@pytest.mark.parametrize("reqs", [17, 31])
def test_cl4_v_fp8_same_bits(cl4, reqs):
    """The A/B build that keeps V as FP8 in SMEM (widened at each P.V MMA) gives the f16 build's bits."""
    sb = cl4
    s = _step(reqs, seed=7 + reqs)
    outs, pools = [], []
    for vfp8 in (False, True):
        fn = sb._cl4_function(s["pool"].device, False, vfp8)
        pool = s["pool"].clone()
        out = torch.empty((reqs * M, HQ * D), dtype=torch.bfloat16, device=pool.device)
        sb._cl8_launch(
            fn,
            s["qkv"],
            pool,
            s["table"],
            s["lens"],
            torch.ones(1, dtype=torch.float32, device=pool.device),
            s["cos_sin"],
            s["positions"],
            1e-6,
            0.125,
            s["gate"],
            1e-6,
            out,
            False,
            True,
            True,
            cluster=4,
        )
        outs.append(out)
        pools.append(pool)
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    assert torch.equal(pools[0].view(torch.uint8), pools[1].view(torch.uint8))


@GPU
@pytest.mark.parametrize("vfp8", [False, True])
def test_cl4_build_fits_one_wave(cl4, record_property, vfp8):
    """Both CL4 builds keep the 62 clusters of a 31-request step co-resident (two CTAs per SM)."""
    sb = cl4
    fn = sb._cl4_function(torch.device("cuda", torch.cuda.current_device()), False, vfp8)
    row = dict(vfp8=vfp8, smem=fn[2], clusters=fn[3], regs=fn[4], local=fn[5])
    print("CL4_BUILD " + json.dumps(row))
    record_property("cl4_build", json.dumps(row))
    assert fn[3] >= 31 * HKV and fn[4] <= 96


@GPU
def test_cl4_refuses_loudly(cl4, monkeypatch):
    """A step in CL4's range that CL4 does not take (not compiled inside a capture, or a call that does not fit it:
    here no fused gate) raises instead of running a kernel outside its range."""
    sb = cl4
    s = _step(20, seed=3)
    monkeypatch.setattr(sb, "_cl4_function", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="not taken by CL4"):
        _call(sb.swa_block_multi_attention, s, s["pool"].clone())
    monkeypatch.undo()
    for name, value in SCORED.items():
        monkeypatch.setattr(sb, name, value)
    monkeypatch.setattr(sb, "_CL4_TEP8_MAX_REQUESTS", 31)
    a, kw = _args(s, s["pool"].clone())
    kw["gate"] = None
    with pytest.raises(RuntimeError, match="not taken by CL4"):
        sb.swa_block_multi_attention(*a, enable_pdl=True, **kw)


@GPU
@pytest.mark.parametrize("reqs", [17, 31])
def test_cl4_cuda_graph_replays_equal_eager(cl4, reqs):
    """A captured CL4 call replayed on new inputs (other projections, gates, contexts and pool bytes) writes the
    output and K/V bytes an eager call on those inputs writes."""
    sb = cl4
    op = sb.swa_block_multi_attention
    steps = [_step(reqs, seed=s) for s in (11, 12, 13)]
    static = {k: v.clone() for k, v in steps[0].items()}
    _call(op, steps[0], steps[0]["pool"].clone())  # eager: compiles CL4
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static = _call(op, static, static["pool"])
    for s in steps[1:] + steps[:1]:
        for k in ("pool", "table", "lens", "positions", "qkv", "gate", "cos_sin"):
            static[k].copy_(s[k])
        graph.replay()
        pool_eager = s["pool"].clone()
        out_eager = _call(op, s, pool_eager)
        torch.cuda.synchronize()
        assert torch.equal(out_static.view(torch.int16), out_eager.view(torch.int16))
        assert torch.equal(static["pool"].view(torch.uint8), pool_eager.view(torch.uint8))


# ---------------------------------------------------------------------------------------------------------------------
# Through the layer: the sliding-window attention's own decision chain, not the op alone.
#
# ``_Layer`` is the target's ``_SwaBlock`` mixin (kernels/swa_block/attention.py, unchanged) over a stand-in for the
# built-in attention that records what reaches it, with the target's own ``_paged_decode_decline`` and
# ``_fits_preattn_prep`` (attention.py). The calls run the layer's real ``preprocess_qkv`` -> ``_attn_impl``
# (``_step_requests``, the decline checks, the split-count check, ``_fits_fused_gate``) -> ``_swa_block_call`` -> op ->
# ``apply_output_gate``; stubbed are only the built-in attention / prep / norm-gate (recorded) and
# ``thop.build_trtllm_gen_kv_cache_metadata`` (it returns the test's pool and block table: it needs a live KV cache
# manager). ``forward`` (the QKV projection around this) is not run.
# ---------------------------------------------------------------------------------------------------------------------


def _layer(s, reqs):
    from types import SimpleNamespace

    att = _attention_module()
    tep = importlib.import_module(f"{TARGET}.attention")

    class _Builtin:
        """The built-in attention under ``_SwaBlock``: records every call the layer hands it."""

        _paged_decode_decline = tep.MuseSparkOpenTepDecodeAttention._paged_decode_decline
        _fits_preattn_prep = tep.MuseSparkOpenTepAttention._fits_preattn_prep

        def preprocess_qkv(self, qkv, position_ids):
            self.calls.append("builtin_prep")
            return qkv, None, None, None

        def _attn_impl(self, q, k, v, md, *args, **kwargs):
            self.calls.append("builtin_attention")
            return None, None

        def apply_output_gate(self, attention_output, gate):
            self.calls.append("builtin_norm_gate")
            return attention_output

        def _use_quantize_output(self):
            return False

        def _total_num_blocks_fmha(self):
            return SimpleNamespace(_get_total_num_blocks=lambda md: 1 << 20)

    class _Layer(att._SwaBlock, _Builtin):
        is_sliding = True
        num_heads, num_key_value_heads, head_dim = HQ, HKV, D
        q_size, kv_size = HQ * D, HKV * D
        skip_rope = False
        layer_idx = 0
        scale_query_by = 0.125
        _qkv_layout_inverse = None
        _preattn_prep = object()
        _mr_append_min_seqs = 2

        def _prep_now(self, qkv, trigger_at_entry=False):
            self.calls.append("builtin_prep_now")
            self._swa_raw = False
            return qkv

    layer = _Layer()
    layer.calls = []
    dev = s["qkv"].device
    layer.attn = SimpleNamespace(
        is_mla_enable=False,
        sparse_params=None,
        q_scaling=1.0,
        attention_chunk_size=None,
        has_fp8_kv_cache=True,
        quant_mode=0,
        kv_scale_orig_quant=torch.ones(1, dtype=torch.float32, device=dev),
        get_local_layer_idx=lambda md: 0,
    )
    layer.mapping = SimpleNamespace(has_cp_helix=lambda: False)
    layer.rotary_emb = SimpleNamespace(rotary_cos_sin=s["cos_sin"])
    layer.q_norm = SimpleNamespace(variance_epsilon=1e-6)
    layer.o_head_norm = SimpleNamespace(variance_epsilon=1e-6)
    md = SimpleNamespace(
        num_tokens=reqs * M,
        num_seqs=reqs,
        num_generations=reqs,
        seq_lens=torch.full((reqs,), M),
        kv_cache_manager=object(),
        kv_cache_block_offsets=object(),
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        is_cross=False,
        beam_width=1,
        is_spec_decoding_enabled=False,
        is_spec_dec_tree=False,
        spec_decoding_bl_tree_mask=None,
        tokens_per_block=PAGE,
        kv_lens_cuda_runtime=s["lens"],
    )
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=layer, layer_idx=0)])
    assert att.install_multi(model) == 1
    return att, tep, layer, md


def _layer_step(monkeypatch, s, reqs, pool):
    """One decode step through the layer: ``preprocess_qkv``, ``_attn_impl``, ``apply_output_gate``."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask

    att, tep, layer, md = _layer(s, reqs)
    metadata = []

    def build(*args):
        metadata.append(args[11])  # the requests the cache view is built for
        return pool, s["table"], None

    monkeypatch.setattr(att, "thop", SimpleNamespace(build_trtllm_gen_kv_cache_metadata=build))
    layer._swa_block = att.SwaBlockPlan(fused_prep=True, fused_gate=True)
    layer._decode_attention = tep.DecodeAttentionPlan(sliding_window=True, q_fp8=True)
    layer._swa_raw, layer._swa_gate, layer._swa_gated = False, None, False
    q, _, _, gate = layer.preprocess_qkv(s["qkv"], s["positions"])
    out, _ = layer._attn_impl(
        q, None, None, md, PredefinedAttentionMask.CAUSAL, None, None, WINDOW, None
    )
    fused = layer._swa_gated
    if out is not None:
        out = layer.apply_output_gate(out, gate)
    return layer, md, q, out, fused, metadata


@GPU
@pytest.mark.parametrize("reqs", [17, 24, 31])
def test_layer_runs_cl4_on_wide_steps(cl4, monkeypatch, reqs):
    """Knob at 31 (CL8 cap 8, F11 gates): a 17 / 24 / 31-request step (136 / 192 / 248 rows) goes through the layer
    to CL4 with the norm-gate fused: the layer takes all ``reqs`` sequences, prep-append stands down below 32, the gate
    is fused, the cache view is built for ``reqs`` requests, CL4 (4-CTA clusters) runs, nothing reaches the built-in
    attention or norm-gate, and the output and K/V bytes are the op's on the same inputs."""
    sb = cl4
    clusters = []
    launch = sb._cl8_launch

    def spy(*args, **kwargs):
        clusters.append(kwargs.get("cluster", 8))
        return launch(*args, **kwargs)

    monkeypatch.setattr(sb, "_cl8_launch", spy)
    s = _step(reqs, seed=500 + reqs)
    pool_layer, pool_op = s["pool"].clone(), s["pool"].clone()
    layer, md, q, out, fused, metadata = _layer_step(monkeypatch, s, reqs, pool_layer)
    assert layer._swa_multi and layer._mr_append_min_seqs == 32
    assert layer._step_requests(md) == reqs
    assert q.shape[0] == reqs * M and layer._fits_fused_gate(q, reqs)
    assert fused and metadata == [reqs] and clusters == [4]
    assert layer.calls == [], layer.calls
    a, kw = _args(s, pool_op)
    kw["gate"] = layer._raw_gate(s["qkv"])  # the gate view the layer hands on
    ref = sb.swa_block_multi_attention(*a, enable_pdl=True, **kw)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(pool_layer.view(torch.uint8), pool_op.view(torch.uint8))


@GPU
@pytest.mark.parametrize("reqs", [17, 24, 31])
def test_layer_without_the_knobs_is_unchanged(monkeypatch, reqs):
    """Both request knobs off (F11 gates, CL8 cap 8, CL4 0): the same steps go to the built-in attention as before --
    the layer takes one sequence, prep-append folds from 9 requests, the gate is not fused above 128 rows, and the
    built-in prep, attention and norm-gate run."""
    sb = _sb()
    for name, value in SCORED.items():
        monkeypatch.setattr(sb, name, value)
    monkeypatch.setattr(sb, "_CL8_TEP8_MAX_REQUESTS", 8)
    monkeypatch.setattr(sb, "_CL4_TEP8_MAX_REQUESTS", 0)
    s = _step(reqs, seed=600 + reqs)
    pool = s["pool"].clone()
    layer, md, q, out, fused, metadata = _layer_step(monkeypatch, s, reqs, pool)
    assert layer._swa_multi and layer._mr_append_min_seqs == 9
    assert layer._step_requests(md) == 1
    assert not layer._fits_fused_gate(q, 1) and not layer._fits_fused_gate(q, reqs)
    assert not fused and metadata == [] and out is None
    assert layer.calls == ["builtin_prep_now", "builtin_attention"], layer.calls
    torch.cuda.synchronize()
    assert torch.equal(pool.view(torch.uint8), s["pool"].view(torch.uint8))
