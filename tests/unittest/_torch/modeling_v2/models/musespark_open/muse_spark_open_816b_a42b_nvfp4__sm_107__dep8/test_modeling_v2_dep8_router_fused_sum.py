# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``router_fused_sum``: the flat chain's large router op on the TEP ``router_gemm``.

CPU: the install (every flat MoE layer, idempotent, refusal without router ops) and the row band (9..512 -> TEP op,
otherwise the served op). GPU (sm103 / sm107): the lever's logits at 33 / 64 / 192 / 256 / 512 rows vs float64 within
the served op's own error (x 1.5) and every row's top-8 set equal to the served op's, eager and under graph replay.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
)

ENV = gen_levers.ENV


def _tep():
    return importlib.import_module(gen_levers.TEP_PACKAGE + ".ops.moe.router_gemm")


def _model(n=3, with_ops=True):
    served = lambda x, w, s: ("served", x.shape[0])  # noqa: E731
    small = object()
    layers = [SimpleNamespace(feed_forward=SimpleNamespace(_d8_router_ops=(small, served) if with_ops else None))
              for _ in range(n)]
    return SimpleNamespace(layers=layers), small


def test_install_wraps_every_router_once_and_routes_the_band(monkeypatch):
    tep = _tep()
    monkeypatch.setattr(tep, "router_gemm", lambda x, w, s: ("tep", x.shape[0]))
    model, small = _model()
    assert gen_levers.install_router_fused_sum(model) == 3
    first = model.layers[0].feed_forward._d8_router_ops
    assert first[0] is small and first[1]._d8_fused_sum
    assert gen_levers.install_router_fused_sum(model) == 3  # idempotent: not wrapped twice
    assert model.layers[0].feed_forward._d8_router_ops[1] is first[1]
    large = first[1]
    for rows, who in ((33, "tep"), (192, "tep"), (512, "tep"), (9, "tep"), (513, "served"), (8000, "served")):
        assert large(torch.empty(rows, 8), None, 1.0) == (who, rows)


def test_install_refuses_without_router_ops():
    model, _ = _model(with_ops=False)
    with pytest.raises(ValueError, match="no flat MoE layer runs router_bf16x3"):
        gen_levers.install_router_fused_sum(model)


def test_construct_installs_it_when_named(monkeypatch):
    calls = []
    monkeypatch.setattr(gen_levers, "install_router_fused_sum", lambda m: calls.append(m) or 1)
    model, _ = _model()
    assert gen_levers.construct_gen_levers(model, SimpleNamespace(spec_config=None), dispatch.NO_PATHS,
                                           {ENV: "router_fused_sum"}) == ("router_fused_sum",)
    assert calls == [model]


def _gpu_ok():
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return 10 * major + minor in (103, 107)


@pytest.mark.skipif(not _gpu_ok(), reason="needs an sm103 / sm107 GPU")
@pytest.mark.parametrize("rows", [33, 64, 192, 256, 512])
@pytest.mark.parametrize("graph", [False, True])
def test_the_lever_is_as_accurate_as_the_served_op(rows, graph):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
        router_bf16x3_large,
    )

    g = torch.Generator(device="cpu").manual_seed(rows)
    x = torch.randn(rows, 8192, generator=g).to("cuda", torch.bfloat16)
    w = (torch.randn(256, 8192, generator=g) * 0.02).cuda()
    scale = 1.7
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=SimpleNamespace(
        _d8_router_ops=(None, router_bf16x3_large)))])
    gen_levers.install_router_fused_sum(model)
    fused = model.layers[0].feed_forward._d8_router_ops[1]
    if graph:
        out = torch.empty(rows, 256, device="cuda")
        fused(x, w, scale)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out.copy_(fused(x, w, scale))
        cg.replay()
        torch.cuda.synchronize()
    else:
        out = fused(x, w, scale)
    served = router_bf16x3_large(x, w, scale)
    ref = x.double() @ w.double().t() * scale
    err, err_served = (out.double() - ref).abs().max(), (served.double() - ref).abs().max()
    assert float(err) <= 1.5 * float(err_served) + 1e-12
    assert torch.equal(out.topk(8, -1).indices.sort(-1).values, served.topk(8, -1).indices.sort(-1).values)
