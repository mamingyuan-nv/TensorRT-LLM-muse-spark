# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gen lever ``residual_join_hoist`` (``kernels/residual_join``): the hoisted / PDL copy of the built-in gated residual
join kernel is the built-in's bit for bit, and the hook takes exactly the calls it may.

One GPU. The reference is the built-in Triton kernel itself (``modeling_musespark_open._gated_residual_after_rmsnorm_
kernel``) launched as the built-in launches it (16 warps), on every variant: gain or not, the next prenorm fused or not,
its FP32-residual ordering or not, with and without PDL; at 1..256 rows; on normal values, a wide dynamic range
(2^-60..2^60 row scales), zero rows and rows with NaN / inf; in eager mode and replayed from a CUDA graph.
"""

from types import SimpleNamespace

import pytest
import torch
import triton

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    residual_join as rj,
)
from tensorrt_llm._torch.models import modeling_musespark_open as mso

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

H = 8192


def _inputs(rows, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residual = torch.randn(rows, H, device="cuda", generator=g) * 3.0
    branch = torch.randn(rows, H, device="cuda", generator=g)
    if kind == "wide":
        scale = torch.exp2(torch.randint(-60, 61, (rows, 1), device="cuda", generator=g).float())
        branch = branch * scale
        residual = residual * torch.exp2(torch.randint(-30, 31, (rows, 1), device="cuda", generator=g).float())
    elif kind == "special":
        branch[0::4] = 0.0
        if rows > 1:
            branch[1, ::97] = float("nan")
        if rows > 2:
            branch[2, ::89] = float("inf")
            residual[2, ::83] = float("-inf")
    branch = branch.to(torch.bfloat16).contiguous()
    gain = (1.0 + torch.randn(H, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    alpha = (1.0 + torch.randn(H, device="cuda", generator=g) * 0.01).float()
    beta = (torch.rand(H, device="cuda", generator=g) * 0.5).float()
    nw = (torch.randn(H, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    return residual.contiguous(), branch, gain, alpha, beta, nw


def _builtin(residual, branch, gain, alpha, beta, eps, nw, next_eps, fuse, norm_fp32):
    updated = torch.empty_like(residual)
    nxt = torch.empty_like(branch) if fuse else updated
    mso._gated_residual_after_rmsnorm_kernel[(residual.shape[0],)](
        updated, residual, branch, gain if gain is not None else alpha, alpha, beta, eps,
        nxt, nw if fuse else alpha, next_eps if fuse else eps,
        HIDDEN=H, BLOCK_H=triton.next_power_of_2(H), HAS_GAIN=gain is not None, FUSE_NEXT_NORM=fuse,
        NORM_FP32_RESIDUAL=norm_fp32 if fuse else False, num_warps=mso._RESIDUAL_NUM_WARPS)
    return updated, (nxt if fuse else None)


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return torch.equal(a.view(torch.int32) if a.dtype == torch.float32 else a.view(torch.int16),
                       b.view(torch.int32) if b.dtype == torch.float32 else b.view(torch.int16))


def test_the_layout_matches_the_builtin():
    assert rj.NUM_WARPS == mso._RESIDUAL_NUM_WARPS == 16


@pytest.mark.parametrize("pdl", [False, True], ids=["plain", "pdl"])
@pytest.mark.parametrize("norm_fp32", [False, True], ids=["bf16_next", "fp32_next"])
@pytest.mark.parametrize("fuse", [False, True], ids=["join", "join_next_norm"])
@pytest.mark.parametrize("has_gain", [False, True], ids=["attn", "ffn_gain"])
@pytest.mark.parametrize("rows", [1, 8, 33, 40, 64, 128, 256])
def test_bitwise_the_builtin_kernel(rows, has_gain, fuse, norm_fp32, pdl):
    if norm_fp32 and not fuse:
        pytest.skip("the FP32-residual ordering is only the fused next prenorm's")
    for kind, seed in (("normal", 1), ("wide", 2), ("special", 3)):
        residual, branch, gain, alpha, beta, nw = _inputs(rows, kind, seed + rows)
        g = gain if has_gain else None
        want = _builtin(residual, branch, g, alpha, beta, 1e-6, nw, 1e-5, fuse, norm_fp32)
        got = rj.gated_residual_join(residual, branch, g, alpha, beta, 1e-6, nw if fuse else None, 1e-5, norm_fp32, pdl)
        torch.cuda.synchronize()
        assert _same(got[0], want[0]), f"residual differs ({kind})"
        assert _same(got[1], want[1]), f"next-norm input differs ({kind})"


def test_bitwise_replayed_from_a_cuda_graph():
    rows = 48
    residual, branch, gain, alpha, beta, nw = _inputs(rows, "normal", 9)
    rj.gated_residual_join(residual, branch, gain, alpha, beta, 1e-6, nw, 1e-5, False, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out = rj.gated_residual_join(residual, branch, gain, alpha, beta, 1e-6, nw, 1e-5, False, True)
    torch.cuda.current_stream().wait_stream(stream)
    for seed in (11, 12, 13):
        r2, b2, *_ = _inputs(rows, "wide", seed)
        residual.copy_(r2)
        branch.copy_(b2)
        graph.replay()
        torch.cuda.synchronize()
        want = _builtin(residual, branch, gain, alpha, beta, 1e-6, nw, 1e-5, True, False)
        assert _same(out[0], want[0]) and _same(out[1], want[1])


class _Norm:
    def __init__(self, weight, cache=True):
        self.weight, self.variance_epsilon, self.use_gemma = weight, 1e-5, True
        self._weight_plus_one = None
        self._cache_enabled = cache


def _join(alpha, beta, cached=True):
    calls = {"norm": 0, "add": 0}

    def orig_norm(residual, branch, eps, next_norm, gain=None):
        calls["norm"] += 1
        return "orig_norm"

    def orig_add(residual, branch, eps, gain=None):
        calls["add"] += 1
        return "orig_add"

    j = SimpleNamespace(_fused_enabled=True, _cache_enabled=cached, _alpha=alpha if cached else None,
                        _preqkv_norm_fp32=False, coefficients=lambda: (alpha, beta),
                        _add_after_rmsnorm_and_norm=orig_norm, add_after_rmsnorm=orig_add)
    return j, calls


def test_the_hook_takes_only_its_calls_and_installs_idempotently():
    residual, branch, gain, alpha, beta, nw = _inputs(64, "normal", 5)
    post_ffn = _Norm(nw)
    post_ffn._weight_plus_one = gain
    next_norm = _Norm(nw)
    add_attn, attn_calls = _join(alpha, beta)
    add_ffn, ffn_calls = _join(alpha, beta)
    layer = SimpleNamespace(add_attn=add_attn, add_ffn=add_ffn, post_ffn_norm=post_ffn)
    model = SimpleNamespace(layers=[layer, SimpleNamespace()])
    assert rj.install(model) == 2
    assert rj.install(model) == 2  # idempotent: the hooks are not stacked
    # taken: 64 rows, cached coefficients, the cached gain -> the kernel, bitwise the built-in
    got = add_ffn._add_after_rmsnorm_and_norm(residual, branch, 1e-6, next_norm, gain)
    want = _builtin(residual, branch, gain, alpha, beta, 1e-6, nw, 1e-5, True, False)
    assert _same(got[0], want[0]) and _same(got[1], want[1])
    got = add_attn.add_after_rmsnorm(residual, branch, 1e-6)
    assert _same(got, _builtin(residual, branch, None, alpha, beta, 1e-6, nw, 1e-5, False, False)[0])
    assert ffn_calls == {"norm": 0, "add": 0} and attn_calls == {"norm": 0, "add": 0}
    # not taken: <= 32 rows (the cluster boundary's band), a recomputed gain, uncached coefficients
    assert add_ffn._add_after_rmsnorm_and_norm(residual[:32], branch[:32], 1e-6, next_norm, gain) == "orig_norm"
    assert add_ffn._add_after_rmsnorm_and_norm(residual, branch, 1e-6, next_norm, gain.clone()) == "orig_norm"
    post_ffn._cache_enabled = False
    assert add_ffn.add_after_rmsnorm(residual, branch, 1e-6, gain) == "orig_add"
    uncached, calls = _join(alpha, beta, cached=False)
    rj.install(SimpleNamespace(layers=[SimpleNamespace(add_attn=uncached)]))
    assert uncached._add_after_rmsnorm_and_norm(residual, branch, 1e-6, next_norm) == "orig_norm"
    with pytest.raises(ValueError, match="no decoder layer"):
        rj.install(SimpleNamespace(layers=[SimpleNamespace()]))
