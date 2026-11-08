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


def test_the_table_names_tile_128_config_0_from_16384_rows_only():
    assert ctx_levers.bf16_tactic_for(16383) is None
    assert ctx_levers.bf16_tactic_for(16384) == (128, 0)
    assert ctx_levers.bf16_tactic_for(64000) == (128, 0)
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
    assert wrapped("ctx", workspace=None) == [128, 0]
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


# ----------------------------------------------------------------------------------------------------- fuse_regbal

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._fuse_fmha import (  # noqa: E501,E402
    library as fuse_library,
)


def test_regbal_flags_are_k64_only_and_change_the_digest():
    assert fuse_library._flags(64) == fuse_library.NVCC_FLAGS + (fuse_library.K64_DEFINE,)
    assert fuse_library._flags(64, True)[-3:] == fuse_library.REGBAL_DEFINES
    with pytest.raises(ValueError, match="MMA K 64 only"):
        fuse_library._flags(32, True)
    assert fuse_library.source_digest(64) != fuse_library.source_digest(64, True)


def test_the_k64_library_carries_regbal_exactly_when_named(monkeypatch):
    built = []
    monkeypatch.setattr(fuse_library, "build", lambda mma_k, verbose=False, regbal=False: built.append((mma_k, regbal)) or f"lib{mma_k}{regbal}")
    monkeypatch.setattr(fuse_library, "_bind", lambda path, mma_k: SimpleNamespace(path=path, mma_k=mma_k))
    monkeypatch.setattr(fuse_library, "_LOADED", {})
    monkeypatch.delenv(ENV, raising=False)
    assert fuse_library.library(64).regbal is False
    monkeypatch.setenv(ENV, "fuse_regbal")
    assert fuse_library.library(64).regbal is True
    assert fuse_library.library(32).regbal is False
    assert built == [(64, False), (64, True), (32, False)]


def test_check_kernel_pins_the_regbal_build_at_168_registers_24_bytes():
    def lib(regs, local, regbal):
        return SimpleNamespace(mma_k=64, regbal=regbal,
                               kernel_info=lambda: (regs, local, 0, fuse_library.KERNEL_DYNAMIC_SMEM, 384, 64, 212))
    assert fuse_library.check_kernel(lib(168, 24, True)) is None
    assert fuse_library.check_kernel(lib(161, 0, False)) is None
    assert "REGBAL" in fuse_library.check_kernel(lib(161, 0, True))


def test_fuse_regbal_needs_context_fuse_fmha():
    with pytest.raises(ValueError, match="needs the context_fuse_fmha"):
        ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=("flat_moe",)), {ENV: "fuse_regbal"})
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=("context_fuse_fmha",)), {ENV: "fuse_regbal"})
    assert done == ("fuse_regbal",)


# ----------------------------------------------------------------------------------------------------- finalize_c14


def test_finalize_c14_replaces_finalize_bf16_where_it_is_installed_only(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.moe import (  # noqa: E501
        WorkspaceFinalize,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe._finalize_c14 import (  # noqa: E501
        library as c14lib,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
        finalize_bf16,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_c14 import (  # noqa: E501
        finalize_c14,
    )

    measured = SimpleNamespace(kernel_info=lambda: (128, 0, 4, 6, 3, 49664, 8))
    monkeypatch.setattr(c14lib, "load_agreed", lambda mapping: measured)
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    with pytest.raises(ValueError, match="no layer runs finalize_bf16"):
        ctx_levers.install_finalize_c14(SimpleNamespace(layers=[]))
    flat = SimpleNamespace(_d8_finalize=finalize_bf16)
    other = SimpleNamespace(_d8_finalize=None)
    hook = WorkspaceFinalize(None, finalize_bf16, False)
    bf16 = SimpleNamespace(experts=SimpleNamespace(unfinalized_combine_fn=hook))
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=m) for m in (flat, other, bf16)])
    assert ctx_levers.install_finalize_c14(model) == 2
    assert flat._d8_finalize is finalize_c14 and hook.op is finalize_c14 and other._d8_finalize is None
    monkeypatch.setattr(c14lib, "load_agreed", lambda mapping: SimpleNamespace(kernel_info=lambda: (160, 64, 3, 6, 3, 0, 8)))
    flat._d8_finalize = finalize_bf16
    with pytest.raises(ValueError, match="measured build"):
        ctx_levers.install_finalize_c14(SimpleNamespace(layers=[SimpleNamespace(feed_forward=flat)]))
    assert flat._d8_finalize is finalize_bf16  # refused: nothing changed


# --------------------------------------------------------------------------------------------------------- prep_vec


def test_prep_vec_replaces_the_catalog_prep_where_it_is_installed_only(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.preattn_prep_vec import (  # noqa: E501
        preattn_prep_vec,
    )

    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    with pytest.raises(ValueError, match="no attention module runs the catalog"):
        ctx_levers.install_prep_vec(SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(_d8_prep=None))]))
    runs, other, runs_too = (SimpleNamespace(_d8_prep=preattn_prep), SimpleNamespace(_d8_prep=None),
                             SimpleNamespace(_d8_prep=preattn_prep, _d8_prep_min_rows=32))
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=a) for a in (runs, other, runs_too)])
    assert ctx_levers.install_prep_vec(model) == 2
    assert runs._d8_prep is preattn_prep_vec and runs_too._d8_prep is preattn_prep_vec and other._d8_prep is None
    assert runs_too._d8_prep_min_rows == 32  # the gen lever prep_rows' switch is the op's argument, kept


def test_prep_vec_is_a_ctx_lever_constructed_by_name(monkeypatch):
    assert ctx_levers.requested({ENV: "prep_vec,finalize_c14"}) == ("finalize_c14", "prep_vec")
    monkeypatch.setattr(ctx_levers, "install_prep_vec", lambda model: 62)
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=()), {ENV: "prep_vec"})
    assert done == ("prep_vec",)
