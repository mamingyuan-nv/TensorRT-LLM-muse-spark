# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen levers ``router_tail`` (the flat chain's router band on ``ops/moe/router_tail``) and ``router_staged``.

router_tail, CPU: the install (every flat MoE layer, idempotent, the three refusals), the construct path, and
``Dep8MoE._d8_route``'s band: above ``_d8_router_large_above`` up to 512 rows (<= 128 rows only with ``fast_route``),
BF16 contiguous -> ``router_route``; otherwise the served ``_d8_router`` + ``_d8_routing``. (``router_route`` is bitwise
the served three-kernel chain: the op's own test, ``ops/moe/test_modeling_v2_router_tail.py``.)

router_staged, CPU: the install (every router_tail layer, idempotent, the refusals), the construct path after
router_tail, and ``_d8_route`` handing the flag to ``router_route``. (The staged GEMM's partials are bitwise the served
GEMM's: ``ops/moe/test_modeling_v2_router_staged.py``.)
"""

from types import MethodType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    moe,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    router_tail,
)

ENV = gen_levers.ENV


def _fused_sum():
    f = lambda x, w, s: None  # noqa: E731
    f._d8_fused_sum = True
    return f


def _layer(fused=True, torch_order=True, dtype=torch.bfloat16):
    routing = SimpleNamespace(_full_routing_all_batches=torch_order, _full_routing_torch_order=torch_order)
    experts = SimpleNamespace(routing_method=routing,
                              backend=SimpleNamespace(input_requirement=SimpleNamespace(routing_scales_dtype=dtype)))
    ops = (object(), _fused_sum() if fused else (lambda x, w, s: None))
    return SimpleNamespace(feed_forward=SimpleNamespace(_d8_router_ops=ops, experts=experts))


def _model(n=3, **kw):
    return SimpleNamespace(layers=[_layer(**kw) for _ in range(n)] + [SimpleNamespace(feed_forward=None)])


def test_install_sets_every_flat_layer():
    model = _model()
    assert gen_levers.install_router_tail(model) == 3
    for layer in model.layers[:3]:
        assert layer.feed_forward._d8_router_tail is router_tail
    assert gen_levers.install_router_tail(model) == 3


@pytest.mark.parametrize("kw, match", [({"fused": False}, "router_fused_sum"), ({"torch_order": False}, "route_fused"),
                                       ({"dtype": torch.float32}, "BF16")])
def test_install_refuses(kw, match):
    with pytest.raises(ValueError, match=match):
        gen_levers.install_router_tail(_model(**kw))


def test_install_refuses_a_model_without_flat_layers():
    with pytest.raises(ValueError, match="no flat MoE layer"):
        gen_levers.install_router_tail(SimpleNamespace(layers=[]))


def test_construct_installs_router_tail(monkeypatch):
    calls = []
    monkeypatch.setattr(gen_levers, "install_router_tail", lambda m: calls.append(m) or 1)
    model = _model()
    assert gen_levers.construct_gen_levers(model, SimpleNamespace(spec_config=None), dispatch.NO_PATHS,
                                           {ENV: "router_tail"}) == ("router_tail",)
    assert calls == [model]


def _fake_moe(fast_route=True, large_above=32, staged=False):
    calls = []
    tail = SimpleNamespace(MAX_ROWS=router_tail.MAX_ROWS,
                           router_route=lambda *a, **k: (calls.append(("tail", a[0].shape[0], k)) or
                                                         ("ids", "scales", "logits")))
    m = SimpleNamespace(
        _d8_router_tail=tail, _d8_router_staged=staged, _d8_router_large_above=large_above,
        _d8_fast_route=object() if fast_route else None, _d8_pdl=True,
        router=SimpleNamespace(weight="w"), metap_multiplier=1.7,
        experts=SimpleNamespace(routing_method=SimpleNamespace(e_score_correction_bias="b", renorm_eps=1e-20)),
        _d8_router=lambda x: calls.append(("router", x.shape[0])) or "served_logits",
        _d8_routing=lambda lg: ("served_ids", "served_scales"),
    )
    m.router_tail_rows = MethodType(moe.Dep8MoE.router_tail_rows, m)
    m._d8_route = MethodType(moe.Dep8MoE._d8_route, m)
    return m, calls


@pytest.mark.parametrize("rows, fast, who", [(33, True, "tail"), (128, True, "tail"), (128, False, "router"),
                                             (129, False, "tail"), (248, True, "tail"), (512, True, "tail"),
                                             (513, True, "router"), (32, True, "router"), (8, True, "router")])
def test_route_band(rows, fast, who):
    m, calls = _fake_moe(fast_route=fast)
    out = m._d8_route(torch.empty(rows, 8, dtype=torch.bfloat16))
    assert calls[0][0] == who
    if who == "tail":
        assert out == ("logits", "ids", "scales")
    else:
        assert out == ("served_logits", "served_ids", "served_scales")


def test_route_band_needs_bf16_contiguous():
    m, calls = _fake_moe()
    m._d8_route(torch.empty(192, 8, dtype=torch.float32))
    m._d8_route(torch.empty(8, 192, dtype=torch.bfloat16).t())
    assert [c[0] for c in calls] == ["router", "router"]


def _tail_model(n=3):
    model = _model(n)
    gen_levers.install_router_tail(model)
    return model


def test_router_staged_install_sets_every_router_tail_layer():
    model = _tail_model()
    assert gen_levers.install_router_staged(model) == 3
    for layer in model.layers[:3]:
        assert layer.feed_forward._d8_router_staged is True
    assert gen_levers.install_router_staged(model) == 3


def test_router_staged_refuses_without_router_tail():
    with pytest.raises(ValueError, match="name router_tail"):
        gen_levers.install_router_staged(_model())
    with pytest.raises(ValueError, match="no flat MoE layer"):
        gen_levers.install_router_staged(SimpleNamespace(layers=[]))


def test_construct_installs_router_staged_after_router_tail(monkeypatch):
    calls = []
    monkeypatch.setattr(gen_levers, "install_router_tail", lambda m: calls.append("router_tail") or 1)
    monkeypatch.setattr(gen_levers, "install_router_staged", lambda m: calls.append("router_staged") or 1)
    assert gen_levers.construct_gen_levers(_model(), SimpleNamespace(spec_config=None), dispatch.NO_PATHS,
                                           {ENV: "router_staged,router_tail"}) == ("router_tail", "router_staged")
    assert calls == ["router_tail", "router_staged"]
    assert gen_levers.LEVERS.index("router_staged") == gen_levers.LEVERS.index("router_tail") + 1


@pytest.mark.parametrize("staged", [False, True])
def test_route_hands_the_staged_flag_to_router_route(staged):
    m, calls = _fake_moe(staged=staged)
    m._d8_route(torch.empty(256, 8, dtype=torch.bfloat16))
    assert calls == [("tail", 256, {"staged": staged})]


@pytest.mark.parametrize("rows, splits, takes", [(128, 38, False), (129, 38, True), (256, 38, True), (257, 25, False),
                                                 (256, 31, False), (256, 32, True)])
def test_staged_band(rows, splits, takes):
    # 128 K tiles of 64: at most STAGED_MAX_K_TILES (4) per CTA, i.e. at least 32 splits.
    assert router_tail.staged_takes(rows, splits) is takes


def test_router_staged_on_the_served_construction(monkeypatch):
    """The served gen-lever string's router levers through the real installers (route_fused / router_fused_sum
    already shaped the layers): router_tail then router_staged on every flat layer, one INFO line each."""
    from tensorrt_llm.logger import logger

    info = []
    monkeypatch.setattr(logger, "info", lambda msg, *a, **k: info.append(str(msg)))
    model = _model(60)
    names = gen_levers.construct_gen_levers(model, SimpleNamespace(spec_config=None), dispatch.NO_PATHS,
                                            {ENV: "router_tail,router_staged"})
    assert names == ("router_tail", "router_staged")
    assert all(layer.feed_forward._d8_router_tail is router_tail and layer.feed_forward._d8_router_staged is True
               for layer in model.layers[:60])
    staged = [m for m in info if "gen lever router_staged" in m]
    assert len(staged) == 1 and "60 MoE layers" in staged[0] and "129..256 rows" in staged[0]
    assert "bulk + weight prologue" in staged[0] and "bitwise the served GEMM" in staged[0]
