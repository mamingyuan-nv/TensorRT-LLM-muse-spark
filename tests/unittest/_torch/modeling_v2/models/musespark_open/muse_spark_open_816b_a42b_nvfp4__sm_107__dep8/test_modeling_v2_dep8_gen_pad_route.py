# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``gen_pad_route``: the real-row word, its writer and the dispatch reference.

CPU only. The kernels' side (padded rows routed nowhere, real rows bitwise, CUDA-graph replay following the word) is
certified by the EP8 op matrix's ``--pad-rows`` section (``ops/comm/_a2a_op_matrix.py``, a lab run).
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    modeling,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    a2a_decode,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_v2_dispatch import (  # noqa: E501
    a2a_v2_dispatch,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS, RuntimeHooks


def _req(dp_dummy=False, graph_dummy=False):
    return SimpleNamespace(is_attention_dp_dummy=dp_dummy, is_cuda_graph_dummy=graph_dummy)


def _batch(gen, ctx=()):
    return SimpleNamespace(generation_requests=list(gen), context_requests=list(ctx))


def _config(dp=True, draft=7):
    spec = None if draft is None else SimpleNamespace(max_draft_len=draft)
    return SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=dp), spec_config=spec)


@pytest.fixture(autouse=True)
def _reset_word():
    yield
    a2a_decode.set_real_rows(None)


def test_the_lever_is_named_last_and_the_hook_field_defaults_off():
    assert gen_levers.LEVERS[-1] == "gen_pad_route"
    assert DEFAULT_RUNTIME_HOOKS.forward_rows is None


def test_real_rows_counts_per_request_and_skips_dummies():
    w = gen_levers.RealRowsWriter(8, device="cpu")
    assert int(w.rows) == gen_levers.RealRowsWriter.ALL_ROWS  # before the first forward: every row routes
    assert w.real_rows(_batch([_req()] * 24)) == 192
    assert w.real_rows(_batch([_req()] * 3 + [_req(graph_dummy=True)] * 2)) == 24
    assert w.real_rows(_batch([_req(dp_dummy=True)])) == 0
    assert w.real_rows(_batch([_req()] * 2, ctx=[_req()])) == gen_levers.RealRowsWriter.ALL_ROWS
    assert w.real_rows(_batch([_req()] * 2, ctx=[_req(dp_dummy=True)])) == 16


def test_before_forward_writes_the_word_only_when_it_changes(monkeypatch):
    w = gen_levers.RealRowsWriter(8, device="cpu")
    fills = []
    real_fill = w.rows.fill_
    monkeypatch.setattr(w, "rows", SimpleNamespace(fill_=lambda v: fills.append(v) or real_fill(v)))
    for n in (24, 24, 20, 20, 24):
        w.before_forward(_batch([_req()] * n))
    assert fills == [192, 160, 192] and w.steps == 5


def test_install_needs_attention_dp_and_sets_the_word_and_writer():
    text = SimpleNamespace()
    with pytest.raises(ValueError, match="needs attention DP"):
        gen_levers.install_gen_pad_route(text, _config(dp=False))
    if not torch.cuda.is_available():
        pytest.skip("the word is a CUDA tensor")
    assert gen_levers.install_gen_pad_route(text, _config(draft=7)) == 8
    assert a2a_decode._REAL_ROWS[0] is text._d8_forward_rows.rows
    assert gen_levers.install_gen_pad_route(SimpleNamespace(), _config(draft=None)) == 1


def test_construct_installs_it_when_named(monkeypatch):
    calls = []
    monkeypatch.setattr(gen_levers, "install_gen_pad_route", lambda t, c: calls.append((t, c)) or 8)
    model = SimpleNamespace(layers=[])
    got = gen_levers.construct_gen_levers(model, _config(), dispatch.NO_PATHS, environ={gen_levers.ENV: "gen_pad_route"})
    assert got == ("gen_pad_route",) and calls and calls[0][0] is model


def test_the_model_exposes_the_writer_as_forward_rows():
    shell = object.__new__(modeling.ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8)
    writer = object()
    shell.llm = SimpleNamespace(model=SimpleNamespace())
    shell._runtime_hooks = None
    assert shell.runtime_hooks is None
    shell.llm.model._d8_forward_rows = writer
    assert shell.runtime_hooks == RuntimeHooks(forward_rows=writer)
    admission = object()
    shell._runtime_hooks = RuntimeHooks(context_admission=admission)
    assert shell.runtime_hooks == dataclasses.replace(RuntimeHooks(context_admission=admission), forward_rows=writer)


def test_the_dispatch_reference_routes_only_the_real_rows():
    ep, experts, L = 4, 32, 6
    slots = [torch.tensor([[(8 * t + k + 3 * s) % experts for k in range(8)] for t in range(L)], dtype=torch.int32)
             for s in range(ep)]
    payloads = [[torch.arange(L * 16, dtype=torch.uint8).view(L, 16) + s, slots[s]] for s in range(ep)]
    full = a2a_v2_dispatch.reference(slots, payloads, ep, experts, L, 1, -1)
    part = a2a_v2_dispatch.reference(slots, payloads, ep, experts, L, 1, -1, per_rank_real_rows=[L, 2, 0, L + 5])
    assert torch.equal(part["topk_target"][0], full["topk_target"][0])
    assert torch.equal(part["topk_target"][1][:2], full["topk_target"][1][:2])
    assert bool((part["topk_target"][1][2:] == -1).all()) and bool((part["topk_send"][2] == -1).all())
    for r in range(ep):  # rank 2 sends nothing; rank 1 only its first two rows
        assert not bool(part["valid"][r][2].any())
        assert int(part["valid"][r][1].sum()) <= int(full["valid"][r][1].sum())
