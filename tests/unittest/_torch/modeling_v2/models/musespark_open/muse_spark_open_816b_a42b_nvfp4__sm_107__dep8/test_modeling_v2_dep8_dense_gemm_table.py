# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path dense_gemm_table: the table, the Linear re-class, its declines, the census.

CPU part: the table covers every (site, bucket) once with a known family; the bucket rule is the
built-in dispatcher's (``low_m_gemm._map_m_to_tuning_bucket`` for M <= 8, the next tuning bucket
above); the installer refuses a projection off the table's shapes before re-classing any.

GPU part (real built-in ``Linear`` modules of the checkpoint's projection shapes, BF16 weights):
every row count 1..32 of every site runs the table's kernel (bit for bit the entry called
directly) and the built-in ``Linear.apply_linear`` above 32 rows, with a bias, or on a
non-contiguous input; the census lists the Linears left to the built-in low-M dispatch.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.dense_gemm_table import (  # noqa: E501
    linear as dgt,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.dense_gemm_table import (  # noqa: E501
    table,
)
from tensorrt_llm._torch.modules import low_m_gemm
from tensorrt_llm._torch.modules.linear import Linear

FAMILIES = {"cublas": 1, "splitk": 4, "direct": 3, "rowk": 3}


def test_the_table_covers_every_site_and_bucket_once():
    assert set(table.DENSE_GEMM_TABLE) == {(s, b) for s in table.SITES for b in table.BUCKETS}
    for (site, bucket), (family, tactic) in table.DENSE_GEMM_TABLE.items():
        assert family in FAMILIES and len(tactic) == FAMILIES[family], (site, bucket)
        assert family != "rowk" or (site == "qkv" and bucket in (8, 16, 32)), (site, bucket)


def test_the_bucket_rule_is_the_dispatchers():
    for m in range(1, 33):
        assert table.bucket(m) == low_m_gemm._map_m_to_tuning_bucket(m), m
    for bad in (0, 33):
        with pytest.raises(ValueError):
            table.bucket(bad)


def test_describe_names_every_site():
    text = table.describe()
    assert text.startswith("qkv=direct@1-2,splitk@3-7,rowk@8-32;"), text
    assert all(f"{s}=" in text for s in table.SITES)


def _stand_in_model(shapes=None):
    def lin(n, k):  # the construction facts of a built-in Linear, no weight (skip_create_weights_in_init)
        m = object.__new__(Linear)
        torch.nn.Module.__init__(m)
        m.out_features, m.in_features, m.dtype = n, k, torch.bfloat16
        m.quant_config, m.use_custom_cublas_mm = None, False
        m.register_parameter("bias", None)
        return m

    shapes = shapes or table.SITE_SHAPES
    layers = []
    for _ in range(3):
        attention = SimpleNamespace(qkv_proj=lin(*shapes["qkv"]), o_proj=lin(*shapes["o_proj"]))
        moe = SimpleNamespace(pooler=lin(*shapes["pool"]), unpooler=lin(*shapes["unpool"]))
        layers.append(SimpleNamespace(self_attn=attention, feed_forward=moe))
    return SimpleNamespace(layers=layers)


def test_the_installer_checks_every_projection_before_re_classing_any():
    model = _stand_in_model(dict(table.SITE_SHAPES, unpool=(1024, 512)))
    with pytest.raises(ValueError, match=r"layer 0 unpool: \(N, K\) \(1024, 512\)"):
        dgt.install(model, True)
    assert all(type(layer.self_attn.qkv_proj) is Linear for layer in model.layers)


def test_the_installer_re_classes_the_four_projections_of_every_layer():
    model = _stand_in_model()
    assert dgt.install(model, True) == 12
    for layer in model.layers:
        for module, site in ((layer.self_attn.qkv_proj, "qkv"), (layer.self_attn.o_proj, "o_proj"),
                             (layer.feed_forward.pooler, "pool"), (layer.feed_forward.unpooler, "unpool")):
            assert type(module) is dgt.Dep8DenseLinear and module._d8_site == site and module._d8_pdl
    assert dgt.install(model, False) == 12  # idempotent re-install
    assert dgt.census(SimpleNamespace(named_modules=lambda: iter(()))) == {}


# --------------------------------------------------------------------------
# GPU: real Linear modules
# --------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an sm107 GPU")


def _linear(site, seed):
    n, k = table.SITE_SHAPES[site]
    module = Linear(k, n, bias=False, dtype=torch.bfloat16).cuda()
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        module.weight.copy_((torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16))
    return module


def bits(t):
    return t.contiguous().view(torch.int16)


@needs_gpu
@pytest.mark.parametrize("site", table.SITES)
def test_every_row_count_runs_the_table_kernel(site):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.gemm.low_m_named import (  # noqa: E501
        low_m_named,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.gemm.rowk_gemm import (  # noqa: E501
        rowk_gemm,
    )

    module = _linear(site, 3)
    dgt.Dep8DenseLinear.adopt(module, site, True)
    g = torch.Generator(device="cuda").manual_seed(4)
    with torch.inference_mode():
        for m in range(1, 33):
            x = torch.randn(m, module.in_features, generator=g, device="cuda").to(torch.bfloat16)
            out = module(x)
            family, tactic = table.entry(site, m)
            if family == "rowk":
                direct = rowk_gemm(x, module.weight, tactic, True)
            else:
                direct = low_m_named(x, module.weight, family, tactic, True)
            assert torch.equal(bits(out), bits(direct)), (site, m, family)


@needs_gpu
def test_declined_calls_run_the_builtin_linear():
    module = _linear("o_proj", 5)
    reference = _linear("o_proj", 5)
    dgt.Dep8DenseLinear.adopt(module, "o_proj", True)
    g = torch.Generator(device="cuda").manual_seed(6)
    with torch.inference_mode():
        x = torch.randn(48, 8192, generator=g, device="cuda").to(torch.bfloat16)  # above 32 rows
        assert torch.equal(bits(module(x)), bits(reference(x)))
        wide = torch.randn(8, 2 * 8192, generator=g, device="cuda").to(torch.bfloat16)[:, ::2]  # non-contiguous
        assert torch.equal(bits(module(wide)), bits(reference(wide)))


@needs_gpu
def test_the_census_lists_linears_outside_the_table():
    owned = _linear("pool", 7)
    dgt.Dep8DenseLinear.adopt(owned, "pool", True)
    other = Linear(8192, 1024, bias=False, dtype=torch.bfloat16)
    fp32 = Linear(8192, 256, bias=False, dtype=torch.float32)
    holder = torch.nn.ModuleDict(dict(owned=owned, other=other, router=fp32, plain=torch.nn.Linear(256, 256)))
    assert dgt.census(holder) == {(1024, 8192): ["other"]}
    assert dgt.describe_census({}) == "none"
