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


def test_context_mi_fmha_coexists_with_ctx_head_split_and_needs_the_fuse_fast_path(monkeypatch):
    """``context_mi_fmha`` (the one census-certified, non-bitwise ctx lever) installs next to ``ctx_head_split``, after it
    (a split owner's call and the helpers' shares stay on FUSE: route.split_owner_call / head_split.runtime.helper_run),
    and refuses without the ``context_fuse_fmha`` fast path whose route it extends."""
    called = []
    monkeypatch.setattr(ctx_levers, "install_ctx_head_split", lambda *a, **k: called.append("ctx_head_split"))
    monkeypatch.setattr(ctx_levers, "install_context_mi_fmha", lambda *a, **k: called.append("context_mi_fmha") or "ok")
    plan = SimpleNamespace(paths=("context_fuse_fmha",))
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(), plan, {ENV: "context_mi_fmha,ctx_head_split"})
    assert called == ["ctx_head_split", "context_mi_fmha"] and done == ("ctx_head_split", "context_mi_fmha")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="needs the context_fuse_fmha fast path"):
        ctx_levers.install_context_mi_fmha(object(), SimpleNamespace(paths=("preattn_prep",)))
    assert "context_mi_fmha" in ctx_levers.LEVERS and "census-certified" in ctx_levers.__doc__



def test_mi_head_split_needs_both_context_mi_fmha_and_ctx_head_split_and_installs_after_them(monkeypatch):
    """``mi_head_split`` (A+, r25c) runs MI on ``ctx_head_split``'s owner and helper calls: named without both levers it
    refuses before anything installs; named with both it installs last; its installer refuses a model where they are not
    installed."""
    called = []
    monkeypatch.setattr(ctx_levers, "install_ctx_head_split", lambda *a, **k: called.append("ctx_head_split"))
    monkeypatch.setattr(ctx_levers, "install_context_mi_fmha", lambda *a, **k: called.append("context_mi_fmha") or "ok")
    monkeypatch.setattr(ctx_levers, "install_mi_head_split", lambda *a, **k: called.append("mi_head_split") or "ok")
    plan = SimpleNamespace(paths=("context_fuse_fmha",))
    for named in ("mi_head_split", "mi_head_split,context_mi_fmha", "mi_head_split,ctx_head_split"):
        with pytest.raises(ValueError, match="needs both context_mi_fmha and ctx_head_split"):
            ctx_levers.construct_ctx_levers(object(), SimpleNamespace(), plan, {ENV: named})
    assert called == []
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(), plan,
                                           {ENV: "mi_head_split,context_mi_fmha,ctx_head_split"})
    assert called == ["ctx_head_split", "context_mi_fmha", "mi_head_split"] and done == tuple(called)
    monkeypatch.undo()
    monkeypatch.setattr(layers, "_attentions", lambda model: [SimpleNamespace(is_sliding=False, _d8_ctx_fmha=None)])
    with pytest.raises(ValueError, match="context_mi_fmha / ctx_head_split are not installed"):
        ctx_levers.install_mi_head_split(SimpleNamespace(_d8_head_split=None))
    assert ctx_levers.LEVERS[-1] == "mi_head_split" and "mi_head_split" in ctx_levers.__doc__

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


def test_install_refuses_on_a_gpu_the_table_was_not_measured_on(monkeypatch, fake_flashinfer):
    import torch

    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 0))
    FlashinferTrtllmGenBf16Impl = type("FlashinferTrtllmGenBf16Impl", (), {"run_moe": lambda self, ctx, workspace=None: "built-in"})
    leaf = FlashinferTrtllmGenBf16Impl()
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(backend=leaf)))])
    quant = SimpleNamespace(exclude_modules=["x"], is_module_excluded_from_quantization=lambda n: n == "model.layers.0")
    with pytest.raises(ValueError, match="measured on \\['sm107', 'sm103'\\], not sm100"):
        ctx_levers.install_bf16_expert_tactics(model, quant)
    assert "run_moe" not in leaf.__dict__


@pytest.mark.parametrize("capability", [(10, 7), (10, 3)])
def test_install_wraps_the_bf16_layers_leaf_once(monkeypatch, fake_flashinfer, capability):
    import torch

    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    # A GPU the table was measured on (VR, GB300), whatever this host has (on another GPU the install refuses).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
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
    monkeypatch.setattr(fuse_library, "arch_target", lambda mma_k: "107a")
    monkeypatch.delenv(ENV, raising=False)
    assert fuse_library.library(64).regbal is False
    monkeypatch.setenv(ENV, "fuse_regbal")
    assert fuse_library.library(64).regbal is True
    assert fuse_library.library(32).regbal is False
    assert built == [(64, False), (64, True), (32, False)]


def test_check_kernel_pins_the_regbal_build_at_168_registers_24_bytes():
    def lib(regs, local, regbal):
        return SimpleNamespace(mma_k=64, regbal=regbal, target="107a",
                               kernel_info=lambda: (regs, local, 0, fuse_library.KERNEL_DYNAMIC_SMEM, 384, 64, 212))
    assert fuse_library.check_kernel(lib(168, 24, True)) is None
    assert fuse_library.check_kernel(lib(161, 0, False)) is None
    assert "REGBAL" in fuse_library.check_kernel(lib(161, 0, True))


def test_the_gb300_schedule_is_an_sm103a_build_define_only():
    """sm_103a builds add the GB300 schedule define (and record its own resources); sm_107a builds keep the flags
    (and so the digest and the machine code) they had."""
    define = "-DDEP8_FUSE_GB300_SCHEDULE=1"
    assert fuse_library._flags(32, target="103a")[-1] == define
    for k in (32, 64):
        assert fuse_library._flags(k, target="107a") == fuse_library._flags(k)
        assert define not in fuse_library._flags(k, target="107a")
        assert fuse_library.source_digest(k, target="107a") == fuse_library.source_digest(k)
    assert fuse_library.source_digest(32, target="103a") != fuse_library.source_digest(32, target="107a")

    def lib(target, regs, dyn, local=0):
        return SimpleNamespace(mma_k=32, regbal=False, target=target,
                               kernel_info=lambda: (regs, local, 0, dyn, 384, 32, 152))
    gb300_smem = fuse_library.KERNEL_DYNAMIC_SMEM_BY_TARGET["103a"]
    assert gb300_smem == 99328  # 4 Q tiles of 8 KiB + 4 K/V stages of 16 KiB + 1 KiB
    (regs_103a, local_103a), (regs_107a, local_107a) = (fuse_library.KERNEL_RESOURCES[t] for t in ("103a", "107a"))
    assert (regs_103a, local_103a) == (168, 40)  # r13c: the GB300 build carries REGBAL 56 / 224 (+ RSUM2)
    assert fuse_library.check_kernel(lib("103a", regs_103a, gb300_smem, local_103a)) is None
    assert fuse_library.check_kernel(lib("103a", regs_103a, gb300_smem, 0)) is not None
    assert fuse_library.check_kernel(lib("103a", regs_103a, fuse_library.KERNEL_DYNAMIC_SMEM, local_103a)) is not None
    assert fuse_library.check_kernel(lib("107a", regs_107a, fuse_library.KERNEL_DYNAMIC_SMEM, local_107a)) is None


def test_fuse_regbal_needs_context_fuse_fmha(monkeypatch):
    monkeypatch.setattr(ctx_levers, "_device_sm", lambda: 107)
    with pytest.raises(ValueError, match="needs the context_fuse_fmha"):
        ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=("flat_moe",)), {ENV: "fuse_regbal"})
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=("context_fuse_fmha",)), {ENV: "fuse_regbal"})
    assert done == ("fuse_regbal",)


def test_fuse_regbal_is_refused_where_mma_k_64_is_not_served(monkeypatch):
    monkeypatch.setattr(ctx_levers, "_device_sm", lambda: 103)
    with pytest.raises(ValueError, match="MMA K 64 build; sm103 serves MMA K 32"):
        ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=("context_fuse_fmha",)), {ENV: "fuse_regbal"})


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


# ------------------------------------------------------------------------------------------------ prep_gate_inplace


def test_prep_gate_inplace_marks_the_prep_vec_modules_only(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.preattn_prep_vec import (  # noqa: E501
        preattn_prep_vec,
    )

    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    with pytest.raises(ValueError, match="no attention module runs preattn_prep_vec"):
        ctx_levers.install_prep_gate_inplace(
            SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(_d8_prep=preattn_prep))]))
    vec, cat, none = (SimpleNamespace(_d8_prep=preattn_prep_vec), SimpleNamespace(_d8_prep=preattn_prep),
                      SimpleNamespace(_d8_prep=None))
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=a) for a in (vec, cat, none)])
    assert ctx_levers.install_prep_gate_inplace(model) == 1
    assert vec._d8_prep_gate_inplace is True
    assert not hasattr(cat, "_d8_prep_gate_inplace") and not hasattr(none, "_d8_prep_gate_inplace")


def test_prep_gate_inplace_needs_prep_vec_and_is_constructed_after_it(monkeypatch):
    assert ctx_levers.requested({ENV: "prep_gate_inplace,prep_vec"}) == ("prep_vec", "prep_gate_inplace")
    order = []
    monkeypatch.setattr(ctx_levers, "install_prep_vec", lambda model: order.append("prep_vec") or 62)
    monkeypatch.setattr(ctx_levers, "install_prep_gate_inplace", lambda model: order.append("inplace") or 62)
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=()),
                                           {ENV: "prep_gate_inplace,prep_vec"})
    assert done == ("prep_vec", "prep_gate_inplace") and order == ["prep_vec", "inplace"]
    with pytest.raises(ValueError, match="needs the ctx lever prep_vec"):
        ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=()),
                                        {ENV: "prep_gate_inplace"})


def test_the_attention_asks_for_the_gate_in_place_only_when_marked():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.attention import (  # noqa: E501
        Dep8Attention,
    )

    calls = []

    def op(*a, **kw):
        calls.append(kw)
        return "qkv", "gate"

    def module(marked):
        m = object.__new__(Dep8Attention)
        m.__dict__.update(_d8_prep=op, skip_rope=True, num_heads=128, num_key_value_heads=16,
                          q_norm=SimpleNamespace(variance_epsilon=1e-5), scale_query_by=1.0)
        if marked:
            m.__dict__["_d8_prep_gate_inplace"] = True
        return m

    assert Dep8Attention._d8_prep_call(module(False), "x", None) == ("qkv", None, None, "gate")
    assert Dep8Attention._d8_prep_call(module(True), "x", None) == ("qkv", None, None, "gate")
    assert "gate_inplace" not in calls[0] and calls[1].get("gate_inplace") is True


# ----------------------------------------------------------------------------------------------------- router_tiles


def test_router_tiles_replaces_the_large_router_where_it_runs_only(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        router_bf16x3_tiles as tiles,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
        router_bf16x3_large,
    )

    compiled = []
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    monkeypatch.setattr(tiles, "compiled", lambda bn, s: compiled.append((bn, s)))
    monkeypatch.setattr(ctx_levers, "_device_sm", lambda: 103)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=152))
    monkeypatch.setattr(tiles, "SMS", None)
    small, other = object(), object()
    flat, fused, none = (SimpleNamespace(_d8_router_ops=(small, router_bf16x3_large)),
                         SimpleNamespace(_d8_router_ops=(small, other)), SimpleNamespace(_d8_router_ops=None))
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=m) for m in (flat, fused, none)])
    assert ctx_levers.install_router_tiles(model) == 1
    assert flat._d8_router_ops == (small, tiles.router_bf16x3_tiles)
    assert fused._d8_router_ops == (small, other) and none._d8_router_ops is None
    assert compiled == list(tiles.ARMS)  # every arm compiled at install
    assert tiles.SMS == 152  # the SM count is read once, at install
    with pytest.raises(ValueError, match="no flat MoE layer runs router_bf16x3_large"):
        ctx_levers.install_router_tiles(SimpleNamespace(layers=[SimpleNamespace(feed_forward=fused)]))
    monkeypatch.setattr(ctx_levers, "_device_sm", lambda: 107)
    with pytest.raises(ValueError, match="costs are GB300's"):
        ctx_levers.install_router_tiles(SimpleNamespace(layers=[SimpleNamespace(
            feed_forward=SimpleNamespace(_d8_router_ops=(small, router_bf16x3_large)))]))


def test_router_tiles_is_a_ctx_lever_constructed_by_name(monkeypatch):
    assert ctx_levers.requested({ENV: "router_tiles,prep_vec"}) == ("prep_vec", "router_tiles")
    monkeypatch.setattr(ctx_levers, "install_router_tiles", lambda model: 60)
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=()),
                                           {ENV: "router_tiles"})
    assert done == ("router_tiles",)


def test_router_tiles_cost_model_reproduces_the_lab_cells():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        router_bf16x3_tiles as tiles,
    )

    measured = {(8192, (128, 2)): 143.9, (8192, (112, 3)): 106.8, (8192, (96, 3)): 123.2, (5120, (96, 3)): 75.5,
                (4096, (112, 3)): 54.6, (1024, (128, 2)): 22.8}  # labs OCI 1839895 / 1840235, us
    for (rows, arm), us in measured.items():
        assert abs(tiles.predicted_us(arm, rows, 152) / us - 1) < 0.06
    assert tiles.pick(8192, 152) == (112, 3) and tiles.pick(1024, 152) == (128, 2)


# -------------------------------------------------------------------------------------------------- router_tail_ctx


def _tail_moe(large, all_batches=True, torch_order=True, scales=torch.bfloat16):
    routing = SimpleNamespace(_full_routing_all_batches=all_batches, _full_routing_torch_order=torch_order)
    experts = SimpleNamespace(routing_method=routing,
                              backend=SimpleNamespace(input_requirement=SimpleNamespace(routing_scales_dtype=scales)))
    return SimpleNamespace(_d8_router_ops=(object(), large), _d8_router_large_above=32, experts=experts)


def test_router_tail_ctx_installs_on_the_large_router_layers_and_reads_the_sm_count_once(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        router_bf16x3_tiles as tiles,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
        router_bf16x3_large,
    )

    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)
    monkeypatch.setattr(ctx_levers, "_device_sm", lambda: 103)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=152))
    monkeypatch.setattr(tiles, "SMS", None)
    large, tiled, other = _tail_moe(router_bf16x3_large), _tail_moe(tiles.router_bf16x3_tiles), _tail_moe(object())
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=m) for m in (large, tiled, other)])
    assert ctx_levers.install_router_tail_ctx(model) == 2
    assert isinstance(large._d8_router_tail_ctx, ctx_levers.RouterTailCtxRoute)
    assert tiled._d8_router_tail_ctx is large._d8_router_tail_ctx and not hasattr(other, "_d8_router_tail_ctx")
    assert tiles.SMS == 152
    with pytest.raises(ValueError, match="no flat MoE layer runs the large router op"):
        ctx_levers.install_router_tail_ctx(SimpleNamespace(layers=[SimpleNamespace(feed_forward=other)]))
    monkeypatch.setattr(ctx_levers, "_device_sm", lambda: 107)
    with pytest.raises(ValueError, match="measured on sm103"):
        ctx_levers.install_router_tail_ctx(SimpleNamespace(layers=[SimpleNamespace(feed_forward=_tail_moe(router_bf16x3_large))]))


def test_router_tail_ctx_takes_exactly_the_served_split_4_domain(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        router_bf16x3_tiles as tiles,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
        router_bf16x3_large,
    )

    monkeypatch.setattr(tiles, "SMS", 152)
    route = ctx_levers.RouterTailCtxRoute()

    def rows(n, dtype=torch.bfloat16):
        return torch.empty(n, 1, dtype=dtype)  # takes() reads the row count, dtype and layout only

    moe = _tail_moe(router_bf16x3_large)
    assert not route.takes(moe, rows(1920)) and route.takes(moe, rows(1921))  # served split 5 vs 4
    assert route.takes(moe, rows(8192)) and not route.takes(moe, rows(513))  # split 4 vs 15
    assert route.takes(_tail_moe(tiles.router_bf16x3_tiles), rows(4096))
    assert not route.takes(_tail_moe(object()), rows(4096))  # another router op (e.g. router_fused_sum)
    assert not route.takes(_tail_moe(router_bf16x3_large, torch_order=False), rows(4096))
    assert not route.takes(_tail_moe(router_bf16x3_large, all_batches=False), rows(4096))
    assert not route.takes(_tail_moe(router_bf16x3_large, scales=None), rows(4096))  # FP32 scales: not the BF16 cast
    assert not route.takes(moe, rows(4096, torch.float32))
    assert route.route(_tail_moe(router_bf16x3_large, torch_order=False), rows(4096)) is None


def test_router_tail_ctx_names_why_the_served_chain_runs_and_reports_engagement(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        router_bf16x3_tiles as tiles,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3_large import (  # noqa: E501
        router_bf16x3_large,
    )

    monkeypatch.setattr(tiles, "SMS", 152)
    lines = []
    monkeypatch.setattr(ctx_levers.logger, "info", lambda msg, *a, **k: lines.append(msg))
    now = [100.0]
    route = ctx_levers.RouterTailCtxRoute()
    route._clock = lambda: now[0]
    route._t0 = now[0]

    def rows(n, dtype=torch.bfloat16):
        return torch.empty(n, 1, dtype=dtype)

    good = _tail_moe(router_bf16x3_large)
    good.layer_idx = 7
    assert route.reason(good, rows(4096)) is None
    assert route.reason(good, rows(1920)) == "split_5" and route.reason(good, rows(513)) == "split_15"
    assert route.reason(good, rows(100)) == "rows_below_band"
    assert route.reason(_tail_moe(object()), rows(4096)) == "router_op"
    assert route.reason(good, rows(4096, torch.float32)) == "operand_layout"
    assert route.reason(_tail_moe(router_bf16x3_large, torch_order=False), rows(4096)) == "routing_not_torch_order_fused"
    assert route.reason(_tail_moe(router_bf16x3_large, scales=torch.float32), rows(4096)) == "scales_not_bf16"
    # engagement: first-use lines per (layer, outcome) and the 60-s counter with in-domain fallbacks
    route._record(good, 4096, None)
    route._record(good, 4096, None)
    route._record(good, 1920, "split_5")
    route._record(good, 4096, "scales_not_bf16")
    assert sum("layer 7 first fused call (4096 rows)" in m for m in lines) == 1
    assert sum("layer 7 first served-chain call, reason=split_5" in m for m in lines) == 1
    assert not any("last" in m for m in lines)
    now[0] += 61.0
    route._record(good, 8192, None)
    report = [m for m in lines if "last 61 s" in m]
    assert len(report) == 1 and "fused 3" in report[0] and "served-chain 2" in report[0]
    assert "served-chain at >= 1921 rows 1" in report[0]  # the scales_not_bf16 call at 4,096 rows


def test_router_tail_ctx_is_a_ctx_lever_constructed_by_name(monkeypatch):
    assert ctx_levers.requested({ENV: "router_tail_ctx,router_tiles"}) == ("router_tiles", "router_tail_ctx")
    monkeypatch.setattr(ctx_levers, "install_router_tail_ctx", lambda model: 60)
    done = ctx_levers.construct_ctx_levers(object(), SimpleNamespace(quant_config=None), SimpleNamespace(paths=()),
                                           {ENV: "router_tail_ctx"})
    assert done == ("router_tail_ctx",)


