# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 lossy lever context_mxfp8_dense and the lever switch (``levers``).

CPU part: the knobs (names, role, MIN_ROWS, sites; every malformed value raises); the refusal
rule (a gen server, or a server whose decode step can reach MIN_ROWS without the ctx role); no
lever named runs nothing (not even an attribute read of the shell); the lever is no fast path
and in no composition; the quantization oracle against an independent per-block float64
re-statement of the TEP lever's rule (scale = amax * fp32(1/448) rounded up to a power of two,
values RTNE to E4M3); the 128x4 scale swizzle against the C++ ``get_sf_out_offset_128x4``
formula, a bijection onto the padded buffer; the tactic table (ascending from 0, unswapped,
split-K 1, every site's shape listed); the refusal census of stand-in models.

GPU part (sm107 with the Rubin CuTe DSL): the Triton quantization bit for bit against
``trtllm::mxfp8_quantize(x, True)`` and against the oracle (edge blocks included); the copy's
GEMM against the dequantized FP32 product and against BF16 (the TEP lever's cos-diff gate) at
every listed tactic of this target's four shapes, every tactic of a shape the same bits; the
quant method by rows (BF16 bit for bit below MIN_ROWS, the copy's bits at or above, the same
under a CUDA-graph replay), composed with ``dense_gemm_table``'s re-class; the installer on a
two-layer stand-in of real ``Linear`` modules (agreed refusal before any swap, idempotent).
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    levers,
    modeling,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mxfp8_dense import (  # noqa: E501
    install as cmx,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mxfp8_dense import (  # noqa: E501
    quant,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.dense_gemm_table import (  # noqa: E501
    table as dgt_table,
)
from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

# --------------------------------------------------------------------------
# CPU: the knobs and the refusal rule
# --------------------------------------------------------------------------


def test_no_lever_by_default_and_names_are_checked():
    assert levers.requested({}) == ()
    assert levers.requested({levers.ENV: " "}) == ()
    assert levers.requested({levers.ENV: "Context_MXFP8_Dense, context_mxfp8_dense"}) == ("context_mxfp8_dense",)
    with pytest.raises(ValueError, match="not lossy levers"):
        levers.requested({levers.ENV: "context_mxfp8_dense,nvfp4_active_kv"})


def test_role_and_parameters_are_checked():
    assert levers.role({}) is None and levers.role({levers.ROLE_ENV: "CTX"}) == "ctx"
    with pytest.raises(ValueError, match="not one of"):
        levers.role({levers.ROLE_ENV: "prefill"})
    assert levers.context_mxfp8_params({}) == {"min_rows": 1024, "sites": cmx.SITES}
    got = levers.context_mxfp8_params(
        {levers.CONTEXT_MXFP8_MIN_ROWS_ENV: "2048", levers.CONTEXT_MXFP8_SITES_ENV: "unpool, qkv"}
    )
    assert got == {"min_rows": 2048, "sites": ("qkv", "unpool")}  # SITES order
    for bad in ("x", "0", "-5", "1e3"):
        with pytest.raises(ValueError):
            levers.context_mxfp8_params({levers.CONTEXT_MXFP8_MIN_ROWS_ENV: bad})
    with pytest.raises(ValueError, match="not sites"):
        levers.context_mxfp8_params({levers.CONTEXT_MXFP8_SITES_ENV: "qkv,lm_head"})


def test_the_refusal_rule():
    spec = SimpleNamespace(max_draft_len=7)
    assert levers.decode_rows(None, spec) is None
    assert levers.decode_rows(64, None) == 64 and levers.decode_rows(64, spec) == 512
    assert levers.context_mxfp8_refusal("ctx", 1024, 4096) is None  # a context server: decode reach is moot
    assert "gen" in levers.context_mxfp8_refusal("gen", 1024, 8)
    assert levers.context_mxfp8_refusal(None, 1024, 512) is None  # decode cannot reach MIN_ROWS
    assert levers.context_mxfp8_refusal("agg", 1024, 1023) is None
    assert "1024" in levers.context_mxfp8_refusal("agg", 1024, 1024)
    assert "unknown" in levers.context_mxfp8_refusal(None, 1024, None)


class _NoTouch:
    def __getattr__(self, name):
        raise AssertionError(f"the lever switch read shell.{name} with no lever named")


def test_no_lever_named_runs_nothing():
    assert levers.install_loaded_levers(_NoTouch(), dispatch.NO_PATHS, {}) == {}


def test_a_refused_lever_raises_before_any_install():
    shell = SimpleNamespace(
        model_config=SimpleNamespace(mapping=None, spec_config=SimpleNamespace(max_draft_len=7)),
        llm=SimpleNamespace(model=_NoTouch()),
    )
    with pytest.raises(ValueError, match="refused: a context-server lever"):
        levers.install_loaded_levers(shell, dispatch.NO_PATHS, {levers.ENV: "context_mxfp8_dense", levers.ROLE_ENV: "gen"})
    with pytest.raises(ValueError, match="set MUSESPARK_OPEN_DEP8_SERVER_ROLE=ctx"):
        levers.install_loaded_levers(shell, dispatch.NO_PATHS, {levers.ENV: "context_mxfp8_dense"})


def test_a_lever_is_no_fast_path_and_in_no_composition():
    for name in levers.LEVERS:
        assert name not in dispatch.FAST_PATH_NAMES
        for served in modeling.TARGET_PATHS.values():
            assert name not in served.served
    assert "context_fp8" not in " ".join(dispatch.FAST_PATH_NAMES)


# --------------------------------------------------------------------------
# CPU: the quantization oracle and the swizzle
# --------------------------------------------------------------------------

_RECIPROCAL_448 = struct.unpack("<f", struct.pack("<f", 1.0 / 448.0))[0]  # the fp32 constant of the kernel


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _e4m3_rtne(v: float) -> float:
    """The E4M3 (fn) value nearest to ``v`` (|v| <= 448), ties to even, by enumeration."""
    if v == 0:
        return 0.0
    sign = -1.0 if v < 0 else 1.0
    a = abs(v)
    best, best_code = None, None
    for code in range(0x7F):  # every finite non-negative E4M3 value, ascending
        e, m = code >> 3, code & 7
        value = (m / 8) * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        if best is None or abs(value - a) < abs(best - a) or (abs(value - a) == abs(best - a) and code % 2 == 0):
            best, best_code = value, code
    del best_code
    return sign * best


def _oracle_block(block):
    """``(exponent, E4M3 values)`` of one block of 32 floats by the TEP lever's rule, in float64."""
    amax = max(abs(v) for v in block)
    ratio = _f32(_f32(amax) * _RECIPROCAL_448)  # fp32 multiply, as the kernel
    if ratio == 0:
        exponent = 0
    else:
        mantissa, exp2 = math.frexp(ratio)  # ratio = mantissa * 2^exp2, mantissa in [0.5, 1)
        biased = exp2 - 1 + 127  # floor(log2 ratio) + bias
        exponent = biased + (1 if mantissa != 0.5 else 0)
        exponent = min(exponent, 254)
    inverse = 0.0 if amax == 0 else 2.0 ** (127 - exponent)
    return exponent, [_e4m3_rtne(v * inverse) for v in block]


def _sample(m, k, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g) * (1 + 7 * torch.rand(m, 1, generator=g))
    x[0, :32] = 0  # an all-zero block
    x[1, :32] = 448.0 * 2.0**-3  # amax exactly 448 * 2^-3
    x[1, 5] = -448.0 * 2.0**-3
    x[2, 32:64] = torch.randn(32, generator=g) * 1e-30  # tiny values
    x[3, 64:96] = torch.randn(32, generator=g) * 3e4  # large values
    return x.to(torch.bfloat16)


def test_reference_quantize_matches_the_float64_oracle():
    x = _sample(5, 256, 1)
    values, exponents = quant.reference_quantize(x)
    assert values.dtype == torch.float8_e4m3fn and exponents.dtype == torch.uint8
    assert tuple(values.shape) == (5, 256) and tuple(exponents.shape) == (5, 8)
    xf = x.float()
    for r in range(5):
        for b in range(8):
            exponent, expected = _oracle_block([float(v) for v in xf[r, 32 * b : 32 * b + 32]])
            assert int(exponents[r, b]) == exponent, (r, b)
            assert [float(v) for v in values[r, 32 * b : 32 * b + 32].float()] == expected, (r, b)
    assert int(exponents[0, 0]) == 0 and torch.all(values[0, :32].float() == 0)
    assert int(exponents[1, 0]) == 127 - 3  # amax * fp32(1/448) lands just off 2^-3: the exact power or one above


def _cpp_offset(m_idx, k_idx, num_cols):
    """``get_sf_out_offset_128x4`` (cpp/tensorrt_llm/kernels/quantization.cuh), re-stated."""
    inner_k, inner_m = k_idx % 4, (m_idx % (32 * 4)) // 32
    outer_m = m_idx % 32
    k_tile, num_k_tiles = k_idx // 4, (num_cols + 3) // 4
    m_tile = m_idx // 128
    return m_tile * num_k_tiles * 512 + k_tile * 512 + outer_m * 16 + inner_m * 4 + inner_k


@pytest.mark.parametrize("m, k", [(1, 256), (130, 512), (257, 4096)])
def test_the_swizzle_is_the_cpp_layout_and_a_bijection(m, k):
    padded = -(-m // 128) * 128
    seen = set()
    for r in range(padded):
        for b in range(k // 32):
            offset = quant.swizzle_offset(r, b, k)
            assert offset == _cpp_offset(r, b, k // 32)
            seen.add(offset)
    assert seen == set(range(padded * k // 32))


def test_the_tactic_table():
    assert set(dgt_table.SITE_SHAPES.values()) <= set(cmx.TACTICS)
    for shape, entries in cmx.TACTICS.items():
        rows = [fewest for fewest, _ in entries]
        assert rows == sorted(set(rows)) and rows[0] == 0, shape
        for _, tactic in entries:
            assert tactic in cmx.CANDIDATES.values(), (shape, tactic)
            swap = tactic[4] if tactic[0] == "base" else tactic[5]
            assert swap is False, (shape, tactic)
            assert tactic[0] == "mixed_clusters" or tactic[-1] == 1, (shape, tactic)  # split-K 1
    entries = cmx.TACTICS[(8192, 4096)]
    assert cmx.choose(entries, 1) is entries[0][1] and cmx.choose(entries, 1536) is entries[0][1]
    assert cmx.choose(entries, 1537) is entries[1][1] and cmx.choose(entries, 10**6) is entries[-1][1]


def _stand_in(shapes, quant_method=UnquantizedLinearMethod, bias=False):
    def lin(n, k):
        m = object.__new__(Linear)
        torch.nn.Module.__init__(m)
        m.out_features, m.in_features = n, k
        m.quant_method = quant_method.__new__(quant_method)
        m.register_parameter("weight", torch.nn.Parameter(torch.empty(n, k, dtype=torch.bfloat16, device="meta"), False))
        m.register_parameter("bias", torch.nn.Parameter(torch.empty(n, device="meta"), False) if bias else None)
        return m

    layers = []
    for _ in range(2):
        attention = SimpleNamespace(qkv_proj=lin(*shapes["qkv"]), o_proj=lin(*shapes["o_proj"]))
        moe = SimpleNamespace(pooler=lin(*shapes["pool"]), unpooler=lin(*shapes["unpool"]))
        layers.append(SimpleNamespace(self_attn=attention, feed_forward=moe))
    return SimpleNamespace(layers=layers)


def test_the_refusal_census():
    assert cmx.refusals(_stand_in(dgt_table.SITE_SHAPES), cmx.SITES) == []
    odd = _stand_in(dict(dgt_table.SITE_SHAPES, unpool=(8192, 4000)))
    assert cmx.refusals(odd, cmx.SITES) == [
        "layer 0 unpool: K=4000 is not a multiple of 256",
        "layer 1 unpool: K=4000 is not a multiple of 256",
    ]
    assert cmx.refusals(odd, ("qkv", "o_proj", "pool")) == []
    assert all("carries a bias" in why for why in cmx.refusals(_stand_in(dgt_table.SITE_SHAPES, bias=True), ("qkv",)))

    class Other(UnquantizedLinearMethod):
        pass

    assert all("quant method Other" in why for why in cmx.refusals(_stand_in(dgt_table.SITE_SHAPES, Other), ("pool",)))
    assert not cmx.installed(_stand_in(dgt_table.SITE_SHAPES), {(0, "qkv"): ((1024, cmx.UNBOUNDED),)})


# --------------------------------------------------------------------------
# GPU: sm107 with the Rubin CuTe DSL
# --------------------------------------------------------------------------


def _on_rubin() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    return bool(IS_CUTLASS_DSL_RUBIN_AVAILABLE)


needs_rubin = pytest.mark.skipif(not _on_rubin(), reason="needs sm107 with the Rubin CuTe DSL")


def _cos_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


def _bits(t):
    return t.contiguous().view(torch.uint8 if t.element_size() == 1 else torch.int16)


def _fp32_matmul(a, b):
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return a @ b
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@needs_rubin
@pytest.mark.parametrize("m", [1, 100, 128, 1025, 4100, 8192])
@pytest.mark.parametrize("k", [4096, 8192])
def test_quant_matches_the_builtin_op(m, k):
    torch.manual_seed(m + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x *= 1 + 7 * torch.rand(m, 1, device="cuda", dtype=torch.bfloat16)
    x[0, :64] = 0
    values, scale = quant.mxfp8_quantize(x)
    ref_values, ref_scale = torch.ops.trtllm.mxfp8_quantize(x, True)
    assert torch.equal(_bits(values), _bits(ref_values))
    assert scale.numel() == ref_scale.numel() == -(-m // 128) * 128 * (k // 32)
    assert torch.equal(scale.view(torch.uint8), ref_scale.view(torch.uint8))


@needs_rubin
def test_quant_matches_the_oracle_on_edge_blocks():
    x = _sample(300, 4096, 2).cuda()
    values, scale = quant.mxfp8_quantize(x)
    ref_values, exponents = quant.reference_quantize(x)
    assert torch.equal(_bits(values), _bits(ref_values))
    rows = torch.arange(300, device="cuda")[:, None]
    blocks = torch.arange(128, device="cuda")[None, :]
    offsets = (rows // 128) * 32 * 512 + (blocks // 4) * 512 + (rows % 32) * 16 + ((rows % 128) // 32) * 4 + blocks % 4
    assert torch.equal(scale[offsets], exponents)
    padded = torch.ones(scale.numel(), dtype=torch.bool, device="cuda")
    padded[offsets.flatten()] = False
    assert torch.all(scale[padded] == 0)  # the scale rows past M
    with pytest.raises(ValueError):
        quant.mxfp8_quantize(x[:, :1000])
    with pytest.raises(ValueError):
        quant.mxfp8_quantize(x.float())


@needs_rubin
def test_quant_matches_the_builtin_op_on_edge_blocks():
    """The oracle's edge blocks (zero, amax exactly 448 * 2^-3, tiny, large) through the built-in op."""
    x = _sample(300, 4096, 3).cuda()
    values, scale = quant.mxfp8_quantize(x)
    ref_values, ref_scale = torch.ops.trtllm.mxfp8_quantize(x, True)
    assert torch.equal(_bits(values), _bits(ref_values))
    assert torch.equal(scale.view(torch.uint8), ref_scale.view(torch.uint8))


@needs_rubin
@pytest.mark.parametrize("site", dgt_table.SITES)
@pytest.mark.parametrize("m", [1024, 1537, 4100, 8192])
def test_the_copy_matches_the_dequantized_product_and_bf16(site, m):
    n, k = dgt_table.SITE_SHAPES[site]
    torch.manual_seed(n + m)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    copy = cmx.Mxfp8Projection(weight, min_rows=1024)
    assert copy.tactics is cmx.TACTICS[(n, k)]
    assert copy.nbytes() == n * k + n * k // 32
    xq, xs = quant.mxfp8_quantize(x)
    exact = _fp32_matmul(quant.dequantize(xq, xs), quant.dequantize(copy.weight, copy.scale).t())
    reference = torch.nn.functional.linear(x, weight)
    outputs = {repr(tactic): copy(x, tactic) for _, tactic in copy.tactics}
    first = next(iter(outputs.values()))
    for name, out in outputs.items():
        assert out.shape == (m, n) and out.dtype == torch.bfloat16
        assert torch.equal(_bits(out), _bits(first)), name  # every listed tactic: the same bits
    chosen = copy(x)
    assert torch.equal(_bits(chosen), _bits(first))
    err = (chosen.float() - exact).abs().max().item()
    assert err <= 2 ** -7 * exact.abs().max().item(), err  # BF16 output rounding of an FP32 accumulation
    assert _cos_diff(chosen, reference) < 2e-3


@needs_rubin
def test_the_method_by_rows_with_the_dense_table_and_under_capture():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.dense_gemm_table import (  # noqa: E501
        linear as dgt,
    )

    torch.manual_seed(0)
    n, k = dgt_table.SITE_SHAPES["o_proj"]
    plain = Linear(k, n, bias=False, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        plain.weight.copy_(torch.randn_like(plain.weight) / k**0.5)
    module = Linear(k, n, bias=False, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        module.weight.copy_(plain.weight)
    dgt.Dep8DenseLinear.adopt(module, "o_proj", True)
    reference = Linear(k, n, bias=False, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        reference.weight.copy_(plain.weight)
    dgt.Dep8DenseLinear.adopt(reference, "o_proj", True)
    copy = cmx.Mxfp8Projection(module.weight.data, min_rows=1024)
    method = cmx.ContextMxfp8LinearMethod.__new__(cmx.ContextMxfp8LinearMethod)
    method.__dict__.update(module.quant_method.__dict__)
    module.quant_method = method
    module.__dict__[cmx.ATTRIBUTE] = copy
    assert isinstance(module.quant_method, UnquantizedLinearMethod)
    with torch.inference_mode():
        for rows in (8, 32, 33, 512, 1023):  # the table's kernel, then the built-in BF16 GEMM: bit for bit
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
            assert torch.equal(_bits(module(x)), _bits(reference(x))), rows
        x = torch.randn(1023, k, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(_bits(module(x)), _bits(plain(x)))
        large = torch.randn(4096, k, device="cuda", dtype=torch.bfloat16)
        eager = module(large)
        assert torch.equal(_bits(eager), _bits(copy(large)))
        assert not torch.equal(_bits(eager), _bits(plain(large)))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(large)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(captured), _bits(eager))


def _real_stand_in(layers=2, bias_at=None):
    from tensorrt_llm.mapping import Mapping

    def lin(n, k, bias=False):
        m = Linear(k, n, bias=bias, dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            m.weight.copy_(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5)
        return m

    shapes = dgt_table.SITE_SHAPES
    out = []
    for i in range(layers):
        attention = SimpleNamespace(qkv_proj=lin(*shapes["qkv"]), o_proj=lin(*shapes["o_proj"]))
        moe = SimpleNamespace(pooler=lin(*shapes["pool"]), unpooler=lin(*shapes["unpool"], bias=(i == bias_at)))
        out.append(SimpleNamespace(self_attn=attention, feed_forward=moe))
    return SimpleNamespace(layers=out), Mapping(world_size=1, tp_size=1, rank=0)


@needs_rubin
def test_the_installer_refuses_before_any_swap():
    torch.manual_seed(1)
    model, mapping = _real_stand_in(bias_at=1)
    with pytest.raises(ValueError, match="layer 1 unpool: carries a bias"):
        cmx.install(model, mapping, (10, 7))
    for _, _, linear in cmx.sites_of(model):
        assert type(linear.quant_method) is UnquantizedLinearMethod and cmx.ATTRIBUTE not in linear.__dict__
    with pytest.raises(ValueError, match="written for sm107"):
        cmx.install(model, mapping, (10, 3), sites=("qkv",))


@needs_rubin
def test_the_installer_installs_once_and_the_switch_drives_it():
    torch.manual_seed(2)
    model, mapping = _real_stand_in()
    shell = SimpleNamespace(model_config=SimpleNamespace(mapping=mapping, spec_config=None), llm=SimpleNamespace(model=model))
    env = {levers.ENV: "context_mxfp8_dense", levers.ROLE_ENV: "ctx", levers.CONTEXT_MXFP8_SITES_ENV: "o_proj,pool"}
    done = levers.install_loaded_levers(shell, dispatch.NO_PATHS, env)["context_mxfp8_dense"]
    assert done["sites"] == ["o_proj", "pool"] and done["layers"] == 2
    assert abs(done["gib"] - 2 * (8192 * 8192 + 4096 * 8192) * 33 / 32 / 2**30) < 1e-9
    copies = {}
    for index, site, linear in cmx.sites_of(model):
        if site in ("o_proj", "pool"):
            assert type(linear.quant_method) is cmx.ContextMxfp8LinearMethod
            copies[(index, site)] = linear.__dict__[cmx.ATTRIBUTE]
        else:
            assert type(linear.quant_method) is UnquantizedLinearMethod and cmx.ATTRIBUTE not in linear.__dict__
    again = levers.install_loaded_levers(shell, dispatch.NO_PATHS, env)["context_mxfp8_dense"]
    assert again["gib"] is None  # idempotent: nothing rebuilt
    assert all(linear.__dict__[cmx.ATTRIBUTE] is copies[(i, s)] for i, s, linear in cmx.sites_of(model) if (i, s) in copies)
    with torch.inference_mode():
        x = torch.randn(2048, 8192, device="cuda", dtype=torch.bfloat16)
        layer = model.layers[0]
        assert torch.equal(_bits(layer.self_attn.o_proj(x)), _bits(copies[(0, "o_proj")](x)))
        assert torch.equal(_bits(layer.self_attn.qkv_proj(x)), _bits(torch.nn.functional.linear(x, layer.self_attn.qkv_proj.weight)))


# --------------------------------------------------------------------------
# decode_qkv_mxfp8: a second row window on the QKV copy
# --------------------------------------------------------------------------

U = cmx.UNBOUNDED


def test_row_windows():
    assert cmx.normalize_windows([(1024, U), (33, 448)]) == ((33, 448), (1024, U))
    assert cmx.normalize_windows([(33, 448), (449, 600), (500, 700)]) == ((33, 700),)
    for bad in ([], [(0, 5)], [(10, 9)]):
        with pytest.raises(ValueError):
            cmx.normalize_windows(bad)
    qkv = cmx.TACTICS[dgt_table.SITE_SHAPES["qkv"]]
    reached = cmx.probe_rows(qkv, ((33, 448), (1024, U)))
    assert [rows for rows, _ in reached] == [33, 320, 1024, 1280, 1792, 2048]
    assert [rows for rows, _ in cmx.probe_rows(qkv, ((1024, U),))] == [1024, 1280, 1792, 2048]
    assert [rows for rows, _ in cmx.probe_rows(qkv, ((33, 448),))] == [33, 320]
    assert levers.DECODE_QKV_ROWS == (33, 448)


def test_the_decode_lever_rule():
    assert levers.decode_qkv_refusal(None) is None and levers.decode_qkv_refusal("gen") is None
    assert levers.decode_qkv_refusal("agg") is None
    assert "ctx" in levers.decode_qkv_refusal("ctx")
    shell = SimpleNamespace(model_config=SimpleNamespace(mapping=None, spec_config=None), llm=SimpleNamespace(model=_NoTouch()))
    with pytest.raises(ValueError, match="decode_qkv_mxfp8 refused: a decode lever"):
        levers.install_loaded_levers(shell, dispatch.NO_PATHS, {levers.ENV: "decode_qkv_mxfp8", levers.ROLE_ENV: "ctx"})


@needs_rubin
@pytest.mark.parametrize("m", [33, 128, 256, 320, 448])
def test_the_qkv_copy_at_decode_rows(m):
    n, k = dgt_table.SITE_SHAPES["qkv"]
    torch.manual_seed(m)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    copy = cmx.Mxfp8Projection(weight, windows=((33, 448),))
    xq, xs = quant.mxfp8_quantize(x)
    exact = _fp32_matmul(quant.dequantize(xq, xs), quant.dequantize(copy.weight, copy.scale).t())
    out = copy(x)
    for _, tactic in cmx.probe_rows(copy.tactics, copy.windows):
        assert torch.equal(_bits(copy(x, tactic)), _bits(out))
    assert (out.float() - exact).abs().max().item() <= 2 ** -7 * exact.abs().max().item()
    assert _cos_diff(out, torch.nn.functional.linear(x, weight)) < 2e-3


@needs_rubin
def test_the_decode_lever_installs_layers_1_on_and_widens_an_existing_copy():
    torch.manual_seed(3)
    model, mapping = _real_stand_in()
    shell = SimpleNamespace(model_config=SimpleNamespace(mapping=mapping, spec_config=None), llm=SimpleNamespace(model=model))
    env = {levers.ENV: "decode_qkv_mxfp8", levers.ROLE_ENV: "gen"}
    done = levers.install_loaded_levers(shell, dispatch.NO_PATHS, env)["decode_qkv_mxfp8"]
    assert done["sites"] == ["qkv"] and done["layers"] == 1
    assert abs(done["gib"] - 18432 * 8192 * 33 / 32 / 2**30) < 1e-9
    first, second = model.layers[0].self_attn.qkv_proj, model.layers[1].self_attn.qkv_proj
    assert type(first.quant_method) is UnquantizedLinearMethod and cmx.ATTRIBUTE not in first.__dict__
    copy = second.__dict__[cmx.ATTRIBUTE]
    assert copy.windows == ((33, 448),)
    for _, _, linear in cmx.sites_of(model):
        if linear is not second:
            assert cmx.ATTRIBUTE not in linear.__dict__
    with torch.inference_mode():
        for rows in (32, 33, 448, 449, 1024):
            x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
            expect = copy(x) if 33 <= rows <= 448 else torch.nn.functional.linear(x, second.weight)
            assert torch.equal(_bits(second(x)), _bits(expect)), rows
            if rows > 32:  # layer 0: BF16 at every row count above the dense table's
                assert torch.equal(_bits(first(x)), _bits(torch.nn.functional.linear(x, first.weight))), rows
    # The context window on top: the same copy, widened, nothing rebuilt.
    widened = cmx.install(model, mapping, (10, 7), windows={(1, "qkv"): [(33, 448), (1024, U)]})
    assert widened["gib"] == 0.0 and second.__dict__[cmx.ATTRIBUTE] is copy
    assert copy.windows == ((33, 448), (1024, U))
    with torch.inference_mode():
        x = torch.randn(1024, 8192, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(_bits(second(x)), _bits(copy(x)))


# --------------------------------------------------------------------------
# gen_qkv_mxfp8_only: every QKV call of every layer on the MXFP8 copy, the BF16 weight released
# --------------------------------------------------------------------------


def test_the_gen_only_lever_rule():
    assert levers.LEVERS[-1] == "gen_qkv_mxfp8_only"
    assert levers.gen_qkv_only_refusal("gen") is None
    for other in (None, "ctx", "agg"):
        assert "needs" in levers.gen_qkv_only_refusal(other)
    shell = SimpleNamespace(model_config=SimpleNamespace(mapping=None, spec_config=None), llm=SimpleNamespace(model=_NoTouch()))
    with pytest.raises(ValueError, match="gen_qkv_mxfp8_only refused"):
        levers.install_loaded_levers(shell, dispatch.NO_PATHS, {levers.ENV: "gen_qkv_mxfp8_only", levers.ROLE_ENV: "agg"})


@needs_rubin
def test_the_gen_only_lever_runs_every_qkv_call_on_the_copy_and_releases_the_bf16_weight():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.dense_gemm_table import (  # noqa: E501
        linear as dgt,
    )

    torch.manual_seed(4)
    model, mapping = _real_stand_in()
    for layer in model.layers:  # as served: the dense table owns the projections at <= 32 rows
        dgt.Dep8DenseLinear.adopt(layer.self_attn.qkv_proj, "qkv", True)
    # The decode lever's copy on an identical weight: the same bits at 33..448 rows.
    reference, _ = _real_stand_in(layers=1)
    with torch.no_grad():
        reference.layers[0].self_attn.qkv_proj.weight.copy_(model.layers[1].self_attn.qkv_proj.weight)
    ref_copy = cmx.Mxfp8Projection(reference.layers[0].self_attn.qkv_proj.weight.data, windows=((33, 448),))
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    shell = SimpleNamespace(model_config=SimpleNamespace(mapping=mapping, spec_config=None), llm=SimpleNamespace(model=model))
    env = {levers.ENV: "gen_qkv_mxfp8_only", levers.ROLE_ENV: "gen"}
    done = levers.install_loaded_levers(shell, dispatch.NO_PATHS, env)["gen_qkv_mxfp8_only"]
    assert done["sites"] == ["qkv"] and done["layers"] == 2
    assert done["released"]["projections"] == 2
    assert abs(done["released"]["gib"] - 2 * 18432 * 8192 * 2 / 2**30) < 1e-9
    torch.cuda.synchronize()
    # +2 MXFP8 copies (1.03 B/weight), -2 BF16 weights (2 B/weight)
    assert torch.cuda.memory_allocated() - before < -0.9 * 2 * 18432 * 8192
    for layer in model.layers:
        qkv = layer.self_attn.qkv_proj
        assert qkv.__dict__.get(cmx.RELEASED) and not qkv.weight.is_contiguous() and tuple(qkv.weight.shape) == (18432, 8192)
        assert qkv.__dict__[cmx.ATTRIBUTE].windows == ((1, U),)
    again = levers.install_loaded_levers(shell, dispatch.NO_PATHS, env)["gen_qkv_mxfp8_only"]
    assert again["released"]["projections"] == 0  # idempotent
    with torch.inference_mode():
        for rows in (1, 8, 32, 33, 208, 448, 449, 2048):
            x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
            for layer in model.layers:
                qkv = layer.self_attn.qkv_proj
                assert torch.equal(_bits(qkv(x)), _bits(qkv.__dict__[cmx.ATTRIBUTE](x))), rows
            if 33 <= rows <= 448:  # the decode lever's bits at its own rows
                assert torch.equal(_bits(model.layers[1].self_attn.qkv_proj(x)), _bits(ref_copy(x))), rows
        x = torch.randn(208, 8192, device="cuda", dtype=torch.bfloat16)
        eager = model.layers[0].self_attn.qkv_proj(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model.layers[0].self_attn.qkv_proj(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(captured), _bits(eager))
        with pytest.raises(RuntimeError, match="released"):
            model.layers[0].self_attn.qkv_proj(x.float())  # a call the copy refuses never runs BF16 on zeros
