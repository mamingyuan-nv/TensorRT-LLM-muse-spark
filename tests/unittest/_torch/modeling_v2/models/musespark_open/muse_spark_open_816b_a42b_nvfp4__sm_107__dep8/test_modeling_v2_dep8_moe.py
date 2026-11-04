# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 flat MoE chain (``moe.Dep8MoE``), driven on the CPU with stand-in steps and a
recording communication object.

What is proven here, without a GPU:

* the chain's call sequence and what each call receives: the router and the top-8 on the
  rank's rows, the pool and the pre-expert norm, the scheduler's hooks, the post-quant
  dispatch with the step's token counts, the expert call on the dispatched rows, the finalize
  on the dispatched row count, the combine with ``max(all_rank_num_tokens)``, the trim and the
  unpool;
* the scheduler's zero-token fix: when one rank has no tokens every rank pads its logits and
  its normed rows with zero rows to the maximum and dispatches ``[max] * ep`` with DP padding,
  and the combine's output is trimmed back to the rank's rows;
* the combine's ``payload_in_workspace`` flag is the step's choice for that combine only and
  is restored before ``forward`` returns, also when the combine raises;
* the decline is decided from agreed facts only (the chunk count over every rank's tokens, all
  ranks empty, missing metadata, the sequence-parallel argument) and runs the built-in forward;
* the installer re-classes exactly the NVFP4 layers and refuses before re-classing any.

The kernels the chain calls are the built-in module's and are compared bit for bit against the
v1 oracle on real weights and the real communication in the lab (DESIGN 6.3), not here.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    layers,
    moe,
)
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE

pytestmark = pytest.mark.cpu_only

H, E_H, TOPK = 8, 4, 8


class _Comm:
    """A recording stand-in for the one-sided communication: ``dispatch`` returns its payloads
    as the dispatched rows (one rank's view), ``combine`` the first ``max`` rows."""

    def __init__(self, ep_size=8, raise_in_combine=False):
        self.ep_size = ep_size
        self.payload_in_workspace = False
        self.calls = []
        self.raise_in_combine = raise_in_combine

    def dispatch(self, **kwargs):
        self.calls.append(("dispatch", kwargs))
        return (
            kwargs["hidden_states"],
            kwargs["hidden_states_sf"],
            kwargs["token_selected_slots"],
            kwargs["token_final_scales"],
        )

    def combine(self, payload, all_rank_max_num_tokens):
        self.calls.append(("combine", payload, all_rank_max_num_tokens, self.payload_in_workspace))
        if self.raise_in_combine:
            raise RuntimeError("combine failed")
        return payload[:all_rank_max_num_tokens]


def _stand_in(art, rank=0, chunks=1, comm=None):
    """A ``Dep8MoE`` whose steps are recording torch stand-ins on the CPU."""
    calls = []
    comm = comm or _Comm(ep_size=len(art))

    class _Routing:
        def apply(self, logits):
            calls.append(("route", logits.shape[0], logits.clone()))
            ids = torch.arange(TOPK, dtype=torch.int64).repeat(logits.shape[0], 1)
            return ids, torch.full((logits.shape[0], TOPK), 0.125)

        def clear_routing_memo(self):
            calls.append(("clear_memo",))

    def quantize_input(x):
        calls.append(("quantize", x.shape[0], x.clone()))
        return x.to(torch.uint8), torch.zeros(x.shape[0], 1)

    backend = SimpleNamespace(
        quantize_input=quantize_input,
        input_requirement=SimpleNamespace(
            routing_scales_dtype=torch.bfloat16, requires_sanitized_expert_ids=True
        ),
    )
    experts = SimpleNamespace(
        backend=backend,
        comm=comm,
        routing_method=_Routing(),
        num_slots=256,
        mapping=SimpleNamespace(tp_rank=rank),
        enable_dummy_allreduce=False,
        moe_max_num_tokens=8192,
        calculate_num_chunks=lambda counts: chunks,
    )
    m = object.__new__(moe.Dep8MoE)
    m.__dict__.update(
        experts=experts,
        layer_idx=7,
        nvtx=lambda name: nullcontext(),
        pooler="pooler",
        unpooler="unpooler",
        _pool_gather_workspace=None,
        _unpool_gather_workspace=None,
    )

    def router_logits(h):
        calls.append(("router", h.shape[0]))
        return h[:, :1].float().repeat(1, 256) + 1.0

    def replicated_projection(module, h, workspace):
        calls.append((module, h.shape[0]))
        return h[:, :E_H] if module == "pooler" else h.repeat(1, H // E_H)

    def pre_expert_norm(pooled):
        calls.append(("norm", pooled.shape[0]))
        return pooled + 1.0

    def experts_call(x_fp4, x_sf, ids, scales):
        calls.append(("experts", x_fp4.shape[0], ids.dtype, scales.dtype))
        return [x_fp4.float(), None, torch.zeros(ids.shape, dtype=torch.int32)]

    def finalize(gemm2, index, weights, num_tokens, slots=None):
        calls.append(("finalize", num_tokens))
        return gemm2[:, :E_H] * 2.0

    m.__dict__.update(
        router_logits=router_logits,
        _replicated_projection=replicated_projection,
        pre_expert_norm=pre_expert_norm,
        _d8_experts=experts_call,
        finalize=finalize,
    )
    return m, calls, comm


def _hidden(rows, value=3.0):
    return torch.full((rows, H), value, dtype=torch.bfloat16)


def _md(art):
    return SimpleNamespace(all_rank_num_tokens=list(art))


def test_the_chain_calls_each_step_once_in_order():
    art = [4, 4, 4, 4, 4, 4, 4, 4]
    m, calls, comm = _stand_in(art)
    out = m.forward(_hidden(4), _md(art))
    names = [c[0] for c in calls]
    assert names == [
        "router",
        "route",
        "pooler",
        "norm",
        "quantize",
        "experts",
        "finalize",
        "clear_memo",
        "unpooler",
    ]
    (kind, kwargs), (kind2, payload, max_tokens, in_workspace) = comm.calls
    assert (kind, kind2) == ("dispatch", "combine")
    assert kwargs["all_rank_num_tokens"] == art and kwargs["use_dp_padding"] is False
    assert kwargs["enable_sanitize_expert_ids"] is True
    assert kwargs["token_selected_slots"].dtype == torch.int32
    assert kwargs["token_final_scales"].dtype == torch.bfloat16
    assert max_tokens == 4 and in_workspace is False
    # the finalize ran on the dispatched rows and its output was cast to the activation dtype
    assert payload.dtype == torch.bfloat16
    assert out.shape == (4, H) and out.dtype == torch.bfloat16


def test_a_zero_token_rank_pads_every_rank_to_the_maximum_and_trims_back():
    art = [3, 0, 5, 1, 1, 1, 1, 1]
    m, calls, comm = _stand_in(art, rank=0)
    out = m.forward(_hidden(3), _md(art))
    route = next(c for c in calls if c[0] == "route")
    assert route[1] == 5 and torch.equal(route[2][3:], torch.zeros(2, 256)), "logits padded with zeros"
    quantize = next(c for c in calls if c[0] == "quantize")
    assert quantize[1] == 5 and torch.equal(quantize[2][3:], torch.zeros(2, E_H, dtype=torch.bfloat16))
    kwargs = comm.calls[0][1]
    assert kwargs["all_rank_num_tokens"] == [5] * 8 and kwargs["use_dp_padding"] is True
    assert comm.calls[1][2] == 5
    assert out.shape[0] == 3


def test_the_empty_rank_dispatches_max_zero_rows():
    art = [3, 0, 5, 1, 1, 1, 1, 1]
    m, calls, comm = _stand_in(art, rank=1)
    out = m.forward(_hidden(0), _md(art))
    assert next(c for c in calls if c[0] == "quantize")[1] == 5
    assert out.shape[0] == 0


def test_the_payload_flag_is_restored_even_when_the_combine_raises():
    art = [2] * 8
    m, _, comm = _stand_in(art, comm=_Comm(raise_in_combine=True))
    comm.payload_in_workspace = "before"
    with pytest.raises(RuntimeError, match="combine failed"):
        m.forward(_hidden(2), _md(art))
    assert comm.payload_in_workspace == "before"


def test_a_row_count_that_disagrees_with_the_metadata_raises():
    art = [2] * 8
    m, _, _ = _stand_in(art)
    with pytest.raises(RuntimeError, match="holds 3 rows"):
        m.forward(_hidden(3), _md(art))


@pytest.mark.parametrize(
    "art, chunks, sp, md, reason",
    [
        ([4] * 8, 2, None, True, "2 MoE chunks"),
        ([0] * 8, 1, None, True, "every rank has 0 tokens"),
        ([4] * 8, 1, 4, True, "sequence-parallel"),
        ([4] * 8, 1, None, False, "no all_rank_num_tokens"),
        ([4] * 4, 1, None, True, "4 rank token counts for EP 8"),
    ],
)
def test_the_decline_runs_the_builtin_forward_on_agreed_facts(monkeypatch, art, chunks, sp, md, reason):
    m, calls, comm = _stand_in([4] * 8, chunks=chunks)
    seen = []
    monkeypatch.setattr(
        MuseSparkOpenMoE, "forward", lambda self, h, a, sp_num_tokens=None: seen.append(a) or "builtin"
    )
    assert m._d8_decline_reason(art if md else None, sp) is not None
    assert reason in m._d8_decline_reason(art if md else None, sp)
    metadata = _md(art) if md else None
    assert m.forward(_hidden(art[0] if art else 0), metadata, sp_num_tokens=sp) == "builtin"
    assert seen == [metadata] and calls == [] and comm.calls == []


def test_adopt_takes_only_the_builtin_moe():
    with pytest.raises(TypeError):
        moe.Dep8MoE.adopt(SimpleNamespace())


def test_the_installer_refuses_before_reclassing_any_layer(monkeypatch):
    """One refused NVFP4 layer leaves every layer the built-in class (agreed over the ranks)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install: install())
    moes = [object.__new__(MuseSparkOpenMoE) for _ in range(4)]
    model = SimpleNamespace(
        layers=[SimpleNamespace(feed_forward=m) for m in moes],
        model_config=SimpleNamespace(quant_config=None, mapping=None),
    )
    monkeypatch.setattr(flat_moe, "refusal", lambda m: "no" if m is moes[2] else None)
    with pytest.raises(ValueError, match="layer 2: no"):
        layers.install_flat_moe(model, dispatch.plan_of("flat_moe"))
    assert all(type(m) is MuseSparkOpenMoE for m in moes)
    monkeypatch.setattr(flat_moe, "refusal", lambda m: None)
    assert layers.install_flat_moe(model, dispatch.plan_of("flat_moe")) == (0, 1, 2, 3)
    assert all(type(m) is moe.Dep8MoE for m in moes)


@pytest.mark.parametrize("rows, band", [(0, "builtin"), (1, "builtin"), (2, "builtin"), (3, "small"),
                                        (32, "small"), (33, "builtin"), (128, "builtin"), (129, "large"),
                                        (8000, "large")])
def test_router_bf16x3_bands_follow_the_rows_of_the_call(rows, band):
    m, calls, _ = _stand_in([rows] * 8)
    seen = []
    m.__dict__.update(
        _d8_router_ops=(
            lambda h, w, scale, pdl: seen.append(("small", h.shape[0], pdl)) or torch.zeros(h.shape[0], 256),
            lambda h, w, scale: seen.append(("large", h.shape[0])) or torch.zeros(h.shape[0], 256),
        ),
        _d8_pdl=True,
        router=SimpleNamespace(weight="w"),
        metap_multiplier=2.0,
    )
    m._d8_router(_hidden(rows))
    if band == "builtin":
        assert seen == [] and calls == [("router", rows)]
    else:
        assert seen[0][:2] == (band, rows) and calls == []


@pytest.mark.parametrize("rows, fast", [(1, True), (128, True), (129, False), (0, False)])
def test_fast_route_band_follows_the_rows_of_the_call(rows, fast):
    m, calls, _ = _stand_in([max(rows, 1)] * 8)
    seen = []
    routing = m.experts.routing_method
    routing.e_score_correction_bias = "bias"
    routing.renorm_eps = 1e-20
    m.__dict__.update(
        _d8_fast_route=lambda logits, bias, eps, pdl: seen.append((logits.shape[0], bias, eps, pdl))
        or (torch.zeros(logits.shape[0], 8, dtype=torch.int32), torch.zeros(logits.shape[0], 8, dtype=torch.bfloat16)),
        _d8_pdl=True,
    )
    ids, scales = m._d8_routing(torch.zeros(rows, 256))
    assert ids.dtype == torch.int32 and scales.dtype == torch.bfloat16
    if fast:
        assert seen == [(rows, "bias", 1e-20, True)] and not [c for c in calls if c[0] == "route"]
    else:
        assert seen == [] and [c[0] for c in calls] == ["route"]


def test_preexpert_quant_runs_on_steps_without_a_zero_token_rank():
    """The fused quant's rows reach the leaf's quantize_input as an Fp4QuantizedTensor; a step
    with a zero-token rank keeps the BF16 norm (padded) and the leaf's quant."""
    from tensorrt_llm._torch.utils import Fp4QuantizedTensor

    seen = []

    def quant(x, gain, eps, scale, pdl):
        seen.append((x.shape[0], gain.dtype, eps, float(scale), pdl))
        return torch.zeros(x.shape[0], 2, dtype=torch.uint8), torch.zeros(x.shape[0], 1, dtype=torch.uint8)

    for art, fused in (([4] * 8, True), ([4, 0, 4, 4, 4, 4, 4, 4], False)):
        m, calls, comm = _stand_in(art)
        seen.clear()
        m.__dict__.update(
            _d8_quant=quant,
            _d8_quant_gain=None,
            _d8_pdl=True,
            pre_expert_norm=SimpleNamespace(weight=torch.zeros(E_H), variance_epsilon=1e-6),
        )
        m.experts.backend.w3_w1_weight = torch.zeros(1, 1, E_H // 2)
        m.experts.backend.fc31_input_scale = torch.tensor(2.0)
        inputs = []
        m.experts.backend.quantize_input = lambda x: inputs.append(x) or (torch.zeros(4, 1), torch.zeros(4, 1))
        if not fused:
            m.pre_expert_norm = lambda pooled: pooled + 1.0
        m.forward(_hidden(4), _md(art))
        if fused:
            assert seen == [(4, torch.bfloat16, 1e-6, 2.0, True)]
            assert isinstance(inputs[0], Fp4QuantizedTensor) and not inputs[0].is_sf_swizzled
            assert m._d8_quant_gain is not None
        else:
            assert seen == [] and not isinstance(inputs[0], Fp4QuantizedTensor)
