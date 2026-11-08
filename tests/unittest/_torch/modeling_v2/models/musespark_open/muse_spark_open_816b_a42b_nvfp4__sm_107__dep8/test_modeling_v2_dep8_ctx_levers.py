# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 ctx levers (``ctx_levers``): parsing, the BF16 expert tactic table and its scoped AutoTuner answer.

GPU-free: FlashInfer's AutoTuner is replaced by a recorder; the bitwise cell of the named tactic against the
autotuner fallback is the lab G0 of V/ctxkern/PREREG_s8ck.md (real FlashInfer kernels on a VR GPU).
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    ctx_levers,
    dispatch,
    layers,
    modeling,
)

ENV = ctx_levers.ENV


def test_unset_or_empty_names_no_lever():
    assert ctx_levers.requested({}) == ()
    assert ctx_levers.requested({ENV: ""}) == ()
    assert ctx_levers.requested({ENV: " , "}) == ()


def test_an_unknown_lever_raises():
    with pytest.raises(ValueError, match="not ctx levers"):
        ctx_levers.requested({ENV: "bf16_expert_tactics,route_fused"})
    with pytest.raises(ValueError, match="does not exist"):
        ctx_levers.enabled("route_fused", {})


def test_the_ctx_levers_are_no_fast_path_and_in_no_composition():
    for name in ctx_levers.LEVERS:
        assert name not in dispatch.FAST_PATH_NAMES
        for paths in modeling.TARGET_PATHS.values():
            assert name not in paths.served
    assert not {name for name, _ in layers.CONSTRUCT_INSTALLERS} & set(ctx_levers.LEVERS)


def test_construct_with_no_lever_installs_nothing(monkeypatch):
    called = []
    monkeypatch.setattr(ctx_levers, "install_bf16_expert_tactics", lambda *a, **k: called.append(a) or (0, 61))
    assert ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), object(), {}) == ()
    assert called == []


def test_the_table_names_tile_128_from_16384_rows_only():
    assert ctx_levers.bf16_tactic_for(16383) is None
    assert ctx_levers.bf16_tactic_for(16384) == (128, 1)
    assert ctx_levers.bf16_tactic_for(64000) == (128, 1)
    table = ((256, (64, 2)), (16384, (128, 1)))
    assert ctx_levers.bf16_tactic_for(255, table) is None
    assert ctx_levers.bf16_tactic_for(300, table) == (64, 2)
    assert ctx_levers.bf16_tactic_for(70000, table) == (128, 1)


class _Tuner:
    """A stand-in for flashinfer.autotuner.AutoTuner: choose_one answers (runner, 'autotuned')."""

    instance = None

    def __init__(self):
        self.calls = []

    @classmethod
    def get(cls):
        if cls.instance is None:
            cls.instance = cls()
        return cls.instance

    def choose_one(self, custom_op, runners, tuning_config, inputs, **kw):
        self.calls.append(custom_op)
        return runners[0], "autotuned"


class _Runner:
    def __init__(self, listed=((64, 0), (64, 1), (128, 0), (128, 1))):
        self.listed = [list(t) for t in listed]

    def get_valid_tactics(self, inputs, profile):
        return self.listed


@pytest.fixture
def fake_flashinfer(monkeypatch):
    _Tuner.instance = None
    mod = types.ModuleType("flashinfer.autotuner")
    mod.AutoTuner = _Tuner
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", mod)
    return _Tuner


def _leaf(rows, runner, op=ctx_levers.BF16_MOE_OP):
    """A leaf whose run_moe makes the call the FlashInfer BF16 op makes: choose_one(op, [runner], cfg, inputs)."""
    from flashinfer.autotuner import AutoTuner

    leaf = SimpleNamespace()

    def run_moe(ctx, workspace=None):
        inputs = [None, torch.empty(rows, 4096, dtype=torch.bfloat16), torch.empty(rows, 8, dtype=torch.int32)]
        return AutoTuner.get().choose_one(op, [runner], None, inputs)[1]

    leaf.run_moe = run_moe
    return leaf


def test_the_named_tactic_is_answered_inside_the_layer_only(fake_flashinfer):
    runner = _Runner()
    leaf = _leaf(64000, runner)
    wrapped = ctx_levers.Bf16ExpertTactics(leaf)
    assert wrapped("ctx", workspace=None) == [128, 1]
    # outside the wrapped call the tuner is the class's own again
    assert "choose_one" not in fake_flashinfer.get().__dict__
    assert fake_flashinfer.get().choose_one(ctx_levers.BF16_MOE_OP, [runner], None, []) == (runner, "autotuned")


def test_below_the_table_and_other_ops_keep_the_autotuner(fake_flashinfer):
    runner = _Runner()
    assert ctx_levers.Bf16ExpertTactics(_leaf(8000, runner))("ctx") == "autotuned"
    assert ctx_levers.Bf16ExpertTactics(_leaf(64000, runner, op="flashinfer::other"))("ctx") == "autotuned"


def test_a_tactic_the_runner_does_not_list_raises(fake_flashinfer):
    runner = _Runner(listed=((64, 0),))
    with pytest.raises(RuntimeError, match="does not list tactic"):
        ctx_levers.Bf16ExpertTactics(_leaf(64000, runner))("ctx")
    assert "choose_one" not in fake_flashinfer.get().__dict__  # restored on the error path too


def test_install_refuses_without_bf16_layers_or_with_a_foreign_leaf(monkeypatch, fake_flashinfer):
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    quant = SimpleNamespace(exclude_modules=["model.layers.0"], is_module_excluded_from_quantization=lambda n: n == "model.layers.0")
    foreign = SimpleNamespace(layers=[SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(backend=object())))])
    with pytest.raises(ValueError, match="not FlashinferTrtllmGenBf16Impl"):
        ctx_levers.install_bf16_expert_tactics(foreign, quant)
    with pytest.raises(ValueError, match="no BF16-expert layer"):
        ctx_levers.install_bf16_expert_tactics(SimpleNamespace(layers=[]), quant)


def test_install_wraps_the_bf16_layers_leaf_once(monkeypatch, fake_flashinfer):
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    FlashinferTrtllmGenBf16Impl = type("FlashinferTrtllmGenBf16Impl", (), {"run_moe": lambda self, ctx, workspace=None: "built-in"})
    leaves = [FlashinferTrtllmGenBf16Impl(), FlashinferTrtllmGenBf16Impl()]
    model = SimpleNamespace(
        layers=[SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(backend=leaf))) for leaf in leaves]
    )
    quant = SimpleNamespace(exclude_modules=["x"], is_module_excluded_from_quantization=lambda n: n == "model.layers.1")
    assert ctx_levers.install_bf16_expert_tactics(model, quant) == (1,)
    assert isinstance(leaves[1].__dict__["run_moe"], ctx_levers.Bf16ExpertTactics)
    assert "run_moe" not in leaves[0].__dict__
    first = leaves[1].run_moe
    ctx_levers.install_bf16_expert_tactics(model, quant)
    assert leaves[1].run_moe is first  # idempotent
