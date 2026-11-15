# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 target's composition machinery, driven with synthetic configs and a stand-in model.

What is proven here, without a GPU or a checkpoint:

* every fast path has exactly one installer, under the hook it names, and every
  composition and plan is closed under ``depends_on`` (the registries the shell walks);
* ``composition`` serves exactly the structural deployments it names -- sm103 or sm107, the
  DEP8 layout on two nodes of four, an NVFP4 checkpoint, no speculation or DFlash 7 -- and
  nothing else;
* ``require`` raises before construction without a composition, ``auto`` runs the
  built-in modules through the target (``NO_PATHS``);
* a missing precondition raises under every mode, agreed over the eight ranks, and the
  message names the ranks that miss it.

The eight ranks are a stand-in ``Distributed`` whose all-gather hands back what each
rank would contribute, so the agreement logic runs exactly as it does on eight ranks.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    attention,
    dispatch,
    layers,
    modeling,
    runtime,
    toolchain,
    weights,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
    route as ctx_route,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SM107 = (10, 7)
_SM103 = (10, 3)
_SM100 = (10, 0)
_DEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1, enable_attention_dp=True)
_INSTALLERS = {
    "construct": layers.CONSTRUCT_INSTALLERS + layers.HEAD_INSTALLERS,
    "load": weights.LOAD_INSTALLERS,
    "executor": runtime.EXECUTOR_INSTALLERS,
}


def _model_config(
    spec_config=None,
    quant_algo=QuantAlgo.NVFP4,
    gpus_per_node=4,
    attn_backend="TRTLLM",
    kv_cache_quant_algo="FP8",
    **layout,
):
    mapping = Mapping(gpus_per_node=gpus_per_node, **(layout or _DEP8))
    return SimpleNamespace(
        mapping=mapping,
        spec_config=spec_config,
        quant_config=SimpleNamespace(quant_algo=quant_algo, kv_cache_quant_algo=kv_cache_quant_algo),
        attn_backend=attn_backend,
        pretrained_config=SimpleNamespace(vocab_size=202048, tie_word_embeddings=False),
    )


# --------------------------------------------------------------------------
# Registries: fast paths, installers, compositions
# --------------------------------------------------------------------------


def test_every_fast_path_has_exactly_one_installer_under_its_hook():
    for hook, installers in _INSTALLERS.items():
        names = [name for name, _ in installers]
        assert len(names) == len(set(names)), f"{hook}: an installer is listed twice"
        for name in names:
            assert name in dispatch.FAST_PATH_NAMES, f"{hook} installer {name!r} is not a fast path"
            assert dispatch._BY_NAME[name].hook == hook, f"{name} is installed under {hook}"
    for path in dispatch.FAST_PATHS:
        assert path.name in {name for name, _ in _INSTALLERS[path.hook]}, (
            f"fast path {path.name!r} has no {path.hook} installer"
        )


def test_the_served_composition_is_exactly_this_stages_paths():
    """The stage's DEP8_PATHS, pinned exactly (S0 pinned {adp_context_admission}, S1 added the
    three attention paths, S4 context_gen_fmha, S2b / S6a / S23 their paths, S7a swa_persist, S7c
    a2a_stack, S6d context_fuse_fmha, S7d cute_experts; S8 merged them); a later stage that adds a
    fast path changes this set in the same commit."""
    assert modeling.DEP8_PATHS == frozenset(
        {
            "adp_context_admission",
            "preattn_prep",
            "attention_norm_gate",
            "global_decode_splitkv",
            "swa_persist",
            "flat_moe",
            "router_bf16x3",
            "fast_route",
            "preexpert_quant",
            "router_pool_overlap",
            "expert_tactics",
            "cute_experts",
            "finalize_in_workspace",
            "static_expert_placement",
            "dense_gemm_table",
            "fused_softcap",
            "vocab_parallel_head",
            "a2a_decode",
            "a2a_context_combine",
            "a2a_stack",
            "context_gen_fmha",
            "kv_slot_colocate",
            "global_decode_dielocal",
            "context_fuse_fmha",
        }
    )


def test_every_served_path_is_a_fast_path_and_every_composition_is_closed():
    assert modeling.DEP8_PATHS <= dispatch.FAST_PATH_NAMES
    for key, served in modeling.TARGET_PATHS.items():
        assert dispatch.closure(served.served) == served.served, key
        for name in served.served:
            assert not dispatch.uninstallable(
                {name}, dispatch._BY_NAME[name].hook, _INSTALLERS[dispatch._BY_NAME[name].hook]
            )


def test_the_compositions_are_sm103_and_sm107_without_speculation_and_with_dflash7():
    assert set(modeling.TARGET_PATHS) == {
        (103, dispatch.NO_SPECULATION),
        (103, modeling.DFLASH7),
        (107, dispatch.NO_SPECULATION),
        (107, modeling.DFLASH7),
    }
    dflash = modeling.TARGET_PATHS[107, modeling.DFLASH7]
    assert modeling.DFLASH_EXCLUDED_PATHS == {
        "kv_slot_colocate",
        "global_decode_splitkv",
        "global_decode_dielocal",
        "swa_persist",
        "fused_softcap",
        "vocab_parallel_head",
    }
    assert dflash.served == modeling.DEP8_PATHS - modeling.DFLASH_EXCLUDED_PATHS
    assert modeling.DFLASH_EXCLUDED_PATHS <= modeling.DEP8_PATHS
    none = modeling.TARGET_PATHS[107, dispatch.NO_SPECULATION]
    assert dflash.topology is none.topology
    assert dflash.preconditions == none.preconditions


def test_the_composition_without_speculation_is_this_stages_paths_on_two_trays():
    served = modeling.TARGET_PATHS[107, dispatch.NO_SPECULATION]
    assert served.served == modeling.DEP8_PATHS
    assert served.topology is dispatch.TWO_TRAYS_OF_4
    assert set(served.preconditions) == {
        dispatch.SM107_FUSED_KERNELS,
        dispatch.FUSED_RESIDUAL,
        dispatch.UNFUSED_PREATTENTION,
        dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER,
    }


def test_the_sm103_compositions_are_the_dep8_paths_without_the_sm107_only_ones():
    """sm103 serves DEP8_PATHS less the paths SM103_EXCLUDED_PATHS names (sm107 ISA, VR facts or tables, and
    the DFlash exclusions, none ported), with and without DFlash; the built-in fused kernels are on by
    default there, so SM107_FUSED_KERNELS is not a precondition."""
    assert set(modeling.SM103_EXCLUDED_PATHS) <= modeling.DEP8_PATHS
    assert modeling.DFLASH_EXCLUDED_PATHS <= set(modeling.SM103_EXCLUDED_PATHS)
    assert modeling.SM103_PATHS == {
        "adp_context_admission",
        "preattn_prep",
        "attention_norm_gate",
        "flat_moe",
        "router_bf16x3",
        "fast_route",
        "preexpert_quant",
        "router_pool_overlap",
        "finalize_in_workspace",
        "static_expert_placement",
        "a2a_decode",
        "a2a_context_combine",
        "context_gen_fmha",
        "context_fuse_fmha",
    }
    none = modeling.TARGET_PATHS[103, dispatch.NO_SPECULATION]
    dflash = modeling.TARGET_PATHS[103, modeling.DFLASH7]
    for served in (none, dflash):
        assert served.served == modeling.SM103_PATHS
        assert served.topology is dispatch.TWO_TRAYS_OF_4
        assert set(served.preconditions) == {
            dispatch.FUSED_RESIDUAL,
            dispatch.UNFUSED_PREATTENTION,
            dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER,
        }


def test_every_precondition_names_only_fast_paths():
    for precondition in dispatch.PRECONDITIONS:
        assert set(precondition.needed_by) <= dispatch.FAST_PATH_NAMES, precondition.requirement


def test_compositions_and_plans_refuse_names_that_are_not_fast_paths():
    with pytest.raises(ValueError, match="not fast paths"):
        dispatch.TargetPaths(served=frozenset({"no_such_path"}), topology=dispatch.TWO_TRAYS_OF_4)
    with pytest.raises(ValueError, match="not fast paths"):
        dispatch.Plan(frozenset({"no_such_path"}))
    with pytest.raises(KeyError):
        dispatch.NO_PATHS.enabled("no_such_path")
    with pytest.raises(ValueError, match="hook"):
        dispatch.FastPath("x", "a path with no hook", "nowhere")


def test_the_installers_refuse_a_plan_path_they_cannot_install(monkeypatch):
    """A plan path without an installer raises instead of silently running the built-in."""
    path = dispatch.FastPath("probe_path", "a construct path with no installer", "construct")
    monkeypatch.setattr(dispatch, "FAST_PATHS", (path,))
    monkeypatch.setattr(dispatch, "FAST_PATH_NAMES", frozenset({"probe_path"}))
    monkeypatch.setattr(dispatch, "_BY_NAME", {"probe_path": path})
    plan = dispatch.Plan(frozenset({"probe_path"}))
    assert dispatch.uninstallable(plan.paths, "construct", layers.CONSTRUCT_INSTALLERS) == [
        "probe_path"
    ]
    assert dispatch.uninstallable(plan.paths, "load", weights.LOAD_INSTALLERS) == []


# --------------------------------------------------------------------------
# composition / require_served
# --------------------------------------------------------------------------


@pytest.mark.parametrize("capability, sm", [(_SM103, 103), (_SM107, 107)], ids=["sm103", "sm107"])
def test_the_served_deployment_has_its_composition(capability, sm):
    served = dispatch.composition(_model_config(), modeling.TARGET_PATHS, capability)
    assert served is modeling.TARGET_PATHS[sm, "none"]


_SPEC = SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=7)
#: A speculative mode without a composition (another draft length).
_SPEC6 = SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=6)
_EAGLE3 = SimpleNamespace(spec_dec_mode=SimpleNamespace(name="EAGLE3_ONE_MODEL"), max_draft_len=3)


@pytest.mark.parametrize(
    "config, capability",
    [
        (_model_config(), _SM100),
        (_model_config(), None),
        (_model_config(spec_config=_SPEC6), _SM107),
        (_model_config(spec_config=_EAGLE3), _SM107),
        (_model_config(spec_config=_SPEC), _SM100),
        (_model_config(quant_algo=None), _SM107),
        (_model_config(gpus_per_node=8), _SM107),
        (
            _model_config(
                world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1, enable_attention_dp=True
            ),
            _SM107,
        ),
        (_model_config(**dict(_DEP8, enable_attention_dp=False)), _SM107),
    ],
    ids=[
        "sm100", "no-device", "dflash6", "eagle3", "dflash7-sm100", "bf16-checkpoint", "one-node-of-8",
        "dep4", "tep8",
    ],
)
def test_every_other_deployment_has_no_composition(config, capability):
    assert dispatch.composition(config, modeling.TARGET_PATHS, capability) is None
    dispatch.require_served(config, ModelingV2Mode.AUTO, modeling.TARGET_PATHS, capability)
    with pytest.raises(ValueError, match="has no composition"):
        dispatch.require_served(config, ModelingV2Mode.REQUIRE, modeling.TARGET_PATHS, capability)


def test_the_speculation_key():
    assert dispatch.speculation_of(None) == "none"
    assert dispatch.speculation_of(_SPEC) == "dflash7"
    assert dispatch.speculation_of(_SPEC6) == "dflash6"


@pytest.mark.parametrize("capability, sm", [(_SM103, 103), (_SM107, 107)], ids=["sm103", "sm107"])
def test_the_dflash7_deployment_has_its_composition(capability, sm):
    served = dispatch.composition(_model_config(spec_config=_SPEC), modeling.TARGET_PATHS, capability)
    assert served is modeling.TARGET_PATHS[sm, modeling.DFLASH7]


# --------------------------------------------------------------------------
# compose: preconditions agreed over eight ranks
# --------------------------------------------------------------------------


class _EightRanks:
    """A stand-in ``Distributed``: rank r contributes ``contributions[r]`` (None: this rank's)."""

    def __init__(self, contributions=None):
        self.contributions = contributions

    def tp_allgather(self, obj, small_payload=False):
        assert small_payload
        if self.contributions is None:
            return [obj] * 8
        return [obj if c is None else c for c in self.contributions]


def _text_model(comm_class=None):
    """A stand-in text model: 62 layers whose MoE carries ``comm_class`` (NVLinkOneSided default),
    the TRTLLM-Gen NVFP4 leaf (the stand-in config quantizes every layer) and no load balancer."""
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.trtllm_nvfp4 import TrtllmTrtllmGenNvfp4Impl

    comm_class = comm_class or NVLinkOneSided

    def layer():
        experts = SimpleNamespace(
            comm=object.__new__(comm_class),
            backend=object.__new__(TrtllmTrtllmGenNvfp4Impl),
            layer_load_balancer=None,
        )
        return SimpleNamespace(feed_forward=SimpleNamespace(experts=experts))

    return SimpleNamespace(layers=[layer() for _ in range(62)])


def _served_env(monkeypatch):
    """The environment the composition's switch preconditions hold in: PDL and the sm107
    fused kernels on, the fused residual join and the unfused pre-attention prep at their
    defaults (whatever the calling shell has set)."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    monkeypatch.setenv("MUSESPARK_OPEN_SM107_FUSED_KERNELS", "1")
    monkeypatch.delenv("MUSESPARK_OPEN_FUSED_RESIDUAL", raising=False)
    monkeypatch.delenv("MUSESPARK_OPEN_FUSED_PREATTN", raising=False)
    _device_preconditions_hold(monkeypatch)


def _device_preconditions_hold(monkeypatch):
    """The preconditions read off the device's libraries, made to hold on a CPU stand-in:
    the built-in prep runs flashinfer's CuTe-DSL norm (``attention.builtin_prep_kernel_mismatch``,
    which asks the GPU); the loaded libth_common.so is engine edit E2's
    (``kv_slot_colocate.engine_reads_k_page_offset``). Their own refusals are tested by setting
    them back."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        kv_slot_colocate,
    )

    monkeypatch.setattr(attention, "builtin_prep_kernel_mismatch", lambda: None)
    monkeypatch.setattr(attention, "cute_dsl_available", lambda: True)
    monkeypatch.setattr(toolchain, "jit_toolchain_available", lambda: True)
    monkeypatch.setattr(toolchain, "mnnvl_available", lambda: True)
    monkeypatch.setattr(ctx_route, "engine_entries_missing", lambda: None)
    monkeypatch.setattr(kv_slot_colocate, "engine_reads_k_page_offset", lambda: True)


@pytest.fixture
def eight_ranks(monkeypatch):
    ranks = _EightRanks()
    monkeypatch.setattr(dispatch.Distributed, "get", staticmethod(lambda mapping: ranks))
    _served_env(monkeypatch)
    return ranks


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_the_served_composition_composes_its_paths(eight_ranks, mode):
    plan = dispatch.compose(
        _text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107, 32
    )
    assert plan.paths == modeling.DEP8_PATHS


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_the_dflash7_composition_composes_its_paths(eight_ranks, mode):
    plan = dispatch.compose(
        _text_model(), _model_config(spec_config=_SPEC), mode, modeling.TARGET_PATHS, _SM107, 32
    )
    assert plan.paths == modeling.DFLASH_PATHS


@pytest.mark.parametrize("spec_config", [None, _SPEC], ids=["none", "dflash7"])
@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_the_sm103_compositions_compose_without_the_sm107_switch(eight_ranks, monkeypatch, mode, spec_config):
    monkeypatch.setenv("MUSESPARK_OPEN_SM107_FUSED_KERNELS", "0")
    plan = dispatch.compose(
        _text_model(), _model_config(spec_config=spec_config), mode, modeling.TARGET_PATHS, _SM103, 32
    )
    assert plan.paths == modeling.SM103_PATHS


def test_no_composition_is_the_builtin_modules_under_auto_and_an_error_under_require(eight_ranks):
    config = _model_config(spec_config=_SPEC6)
    plan = dispatch.compose(
        _text_model(), config, ModelingV2Mode.AUTO, modeling.TARGET_PATHS, _SM107
    )
    assert plan is dispatch.NO_PATHS
    with pytest.raises(ValueError, match="has no composition"):
        dispatch.compose(
            _text_model(), config, ModelingV2Mode.REQUIRE, modeling.TARGET_PATHS, _SM107
        )


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
@pytest.mark.parametrize(
    "env, value, missing",
    [
        ("TRTLLM_ENABLE_PDL", "0", "programmatic dependent launch"),
        ("MUSESPARK_OPEN_SM107_FUSED_KERNELS", "0", "fused kernels on sm107"),
        ("MUSESPARK_OPEN_FUSED_RESIDUAL", "0", "MUSESPARK_OPEN_FUSED_RESIDUAL on"),
        ("MUSESPARK_OPEN_FUSED_PREATTN", "1", "MUSESPARK_OPEN_FUSED_PREATTN off"),
    ],
)
def test_a_missing_precondition_raises_under_every_mode(
    eight_ranks, monkeypatch, mode, env, value, missing
):
    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError, match=missing):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_another_attention_backend_raises_under_every_mode(eight_ranks, mode):
    with pytest.raises(ValueError, match="TRTLLM attention backend"):
        dispatch.compose(
            _text_model(),
            _model_config(attn_backend="FLASHINFER"),
            mode,
            modeling.TARGET_PATHS,
            _SM107,
        )


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_a_builtin_prep_off_the_reproduced_kernels_raises_under_every_mode(
    eight_ranks, monkeypatch, mode
):
    monkeypatch.setattr(attention, "builtin_prep_kernel_mismatch", lambda: "the CUDA-JIT norm")
    with pytest.raises(ValueError, match="CuTe-DSL RMSNorm"):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
@pytest.mark.parametrize("kv", ["NVFP4", None])
def test_a_kv_cache_other_than_fp8_raises_under_every_mode(eight_ranks, mode, kv):
    with pytest.raises(ValueError, match="FP8 KV cache"):
        dispatch.compose(
            _text_model(), _model_config(kv_cache_quant_algo=kv), mode, modeling.TARGET_PATHS, _SM107
        )


def test_the_fp8_kv_cache_precondition_reads_the_enum_and_its_value():
    from tensorrt_llm.quantization.mode import QuantAlgo as Algo

    for algo in (Algo.FP8, Algo.FP8.value):
        assert dispatch.FP8_KV_CACHE.holds(None, _model_config(kv_cache_quant_algo=algo))


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_no_cute_dsl_raises_under_every_mode(eight_ranks, monkeypatch, mode):
    monkeypatch.setattr(attention, "cute_dsl_available", lambda: False)
    with pytest.raises(ValueError, match="CuTe DSL"):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_missing_context_route_entries_raise_under_every_mode(eight_ranks, monkeypatch, mode):
    monkeypatch.setattr(ctx_route, "engine_entries_missing", lambda: "the thop binding lacks x")
    with pytest.raises(ValueError, match="trtllm-gen context route"):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


def test_the_context_route_precondition_is_needed_by_context_gen_fmha_only():
    assert dispatch.TRTLLM_GEN_CONTEXT_ROUTE.needed_by == ("context_gen_fmha",)
    assert "context_gen_fmha" in dispatch.FP8_KV_CACHE.needed_by
    assert "context_gen_fmha" in dispatch.TRTLLM_ATTENTION_BACKEND.needed_by
    assert dispatch._BY_NAME["context_gen_fmha"].hook == "construct"
    assert dispatch._BY_NAME["context_gen_fmha"].depends_on == ()


def test_context_fuse_fmha_builds_on_the_context_route():
    """FUSE is a kernel choice of context_gen_fmha's route: installed after it (depends_on, and its
    installer after context_gen_fmha's), on the same preconditions plus the one JIT toolchain."""
    path = dispatch._BY_NAME["context_fuse_fmha"]
    assert path.hook == "construct" and path.depends_on == ("context_gen_fmha",)
    assert "context_fuse_fmha" in dispatch.JIT_TOOLCHAIN.needed_by
    assert "context_fuse_fmha" in dispatch.FP8_KV_CACHE.needed_by
    assert "context_fuse_fmha" in dispatch.TRTLLM_ATTENTION_BACKEND.needed_by
    assert dispatch.TRTLLM_GEN_CONTEXT_ROUTE.needed(dispatch.plan_of("context_fuse_fmha").paths)
    order = [name for name, _ in layers.CONSTRUCT_INSTALLERS]
    assert order.index("context_fuse_fmha") == order.index("context_gen_fmha") + 1


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_the_low_latency_qkv_layout_raises_under_every_mode(eight_ranks, mode):
    text_model = _text_model()
    text_model.layers[7].self_attn = SimpleNamespace(_qkv_weight_layout=True)
    with pytest.raises(ValueError, match="QKV weight layout"):
        dispatch.compose(text_model, _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_a_layer_off_nvlink_one_sided_raises_under_every_mode(eight_ranks, mode):
    class OtherComm:
        pass

    model = _text_model()
    model.layers[61].feed_forward.experts.comm = OtherComm()
    with pytest.raises(ValueError, match="NVLinkOneSided"):
        dispatch.compose(model, _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_an_nvfp4_layer_off_the_trtllm_gen_leaf_raises_under_every_mode(eight_ranks, mode):
    model = _text_model()
    model.layers[30].feed_forward.experts.backend = SimpleNamespace()
    with pytest.raises(ValueError, match="TRTLLM-Gen NVFP4 MoE leaf"):
        dispatch.compose(model, _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_a_moe_load_balancer_raises_under_every_mode(eight_ranks, mode):
    model = _text_model()
    model.layers[5].feed_forward.experts.layer_load_balancer = object()
    with pytest.raises(ValueError, match="no MoE load balancer"):
        dispatch.compose(model, _model_config(), mode, modeling.TARGET_PATHS, _SM107)


def test_the_bf16_expert_layers_are_the_quant_config_exclusions():
    """The NVFP4-leaf precondition skips exactly the layers the built-in constructor builds BF16:
    the checkpoint's exclusions, through ``is_module_excluded_from_quantization``."""
    from tensorrt_llm._torch.models.modeling_musespark_open import normalize_exclude_modules
    from tensorrt_llm.models.modeling_utils import QuantConfig

    quant_config = QuantConfig(
        quant_algo=QuantAlgo.NVFP4,
        exclude_modules=normalize_exclude_modules(["self_attn", "lm_head", "layers.0.", "layers.61."]),
    )
    config = SimpleNamespace(quant_config=quant_config)
    assert dispatch._bf16_expert_layers(_text_model(), config) == [0, 61]
    model = _text_model()
    for index in (0, 61):
        model.layers[index].feed_forward.experts.backend = SimpleNamespace()
    assert dispatch._nvfp4_leaf_on_every_nvfp4_layer(model, config)
    model.layers[1].feed_forward.experts.backend = SimpleNamespace()
    assert not dispatch._nvfp4_leaf_on_every_nvfp4_layer(model, config)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_the_image_th_common_library_raises_under_every_mode(eight_ranks, monkeypatch, mode):
    """Without engine edit E2's libth_common.so (the image's), kv_slot_colocate is refused."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        kv_slot_colocate,
    )

    monkeypatch.setattr(kv_slot_colocate, "engine_reads_k_page_offset", lambda: False)
    with pytest.raises(ValueError, match="rebuilt TensorRT-LLM libraries of engine edits E1/E2"):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_an_engine_without_the_manager_class_hook_raises_under_every_mode(eight_ranks, monkeypatch, mode):
    """The image's _util.py (no call of the hook): kv_slot_colocate is refused, naming the hook."""
    import types

    from tensorrt_llm._torch.pyexecutor import _util

    def image_method(self, model_engine, kv_cache_config_override=None):
        return None

    fake = types.SimpleNamespace(_get_model_kv_cache_manager_cls=image_method)
    monkeypatch.setattr(_util, "KvCacheCreator", fake)
    assert not dispatch.KV_MANAGER_CLASS_HOOK.holds(None, None)
    with pytest.raises(ValueError, match="KV-cache-manager-class hook"):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


def test_the_die_local_path_builds_on_the_split_kv_path_and_the_slot_order():
    assert dispatch.closure({"global_decode_dielocal"}) == {
        "global_decode_dielocal", "global_decode_splitkv", "kv_slot_colocate"
    }
    names = [name for name, _ in layers.CONSTRUCT_INSTALLERS]
    assert names.index("global_decode_splitkv") < names.index("global_decode_dielocal")


def test_the_delivered_engine_files_carry_the_manager_class_hook():
    assert dispatch.KV_MANAGER_CLASS_HOOK.holds(None, None)


def test_a_precondition_one_rank_misses_is_raised_on_every_rank_naming_it(monkeypatch):
    """Rank 3's model lacks NVLinkOneSided; every rank (here: rank 0) raises, naming rank 3."""
    requirement = dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER.requirement
    ranks = _EightRanks([None, None, None, [requirement], None, None, None, None])
    monkeypatch.setattr(dispatch.Distributed, "get", staticmethod(lambda mapping: ranks))
    _served_env(monkeypatch)
    with pytest.raises(ValueError, match=r"on TP ranks \[3\] of 8"):
        dispatch.compose(
            _text_model(), _model_config(), ModelingV2Mode.AUTO, modeling.TARGET_PATHS, _SM107
        )


def test_agreed_refusal_and_install(monkeypatch):
    mapping = _model_config().mapping
    ranks = _EightRanks()
    monkeypatch.setattr(dispatch.Distributed, "get", staticmethod(lambda mapping: ranks))
    assert dispatch.agreed_refusal(mapping, None) is None
    assert dispatch.agreed_refusal(mapping, "why") == "why"
    ranks.contributions = [None, "why", None, None, None, None, None, None]
    assert dispatch.agreed_refusal(mapping, None) == "why (on TP ranks [1] of 8)"
    with pytest.raises(ValueError, match=r"why \(on TP ranks \[1\] of 8\)"):
        dispatch.agreed_install(mapping, lambda: "installed")
    ranks.contributions = None
    assert dispatch.agreed_install(mapping, lambda: "installed") == "installed"


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
@pytest.mark.parametrize(
    "helper, missing",
    [("jit_toolchain_available", "ninja and nvcc"), ("mnnvl_available", "MNNVL fabric memory")],
)
def test_a_missing_toolchain_or_fabric_raises_under_every_mode(eight_ranks, monkeypatch, mode, helper, missing):
    """One helper per fact (``toolchain``), read by one precondition each for every path that builds a
    JIT library or uses the fabric (the A2A paths, the vocab-parallel head, the die-local attention, the
    sliding-window kernel, the owned context FMHA)."""
    monkeypatch.setattr(toolchain, helper, lambda: False)
    with pytest.raises(ValueError, match=missing):
        dispatch.compose(_text_model(), _model_config(), mode, modeling.TARGET_PATHS, _SM107)


def test_one_toolchain_and_one_fabric_precondition_serve_every_path_that_needs_them():
    """No two preconditions share a requirement (a re-bound duplicate name would silently drop one
    stage's needed_by), and the shared two name every path that builds a JIT library or uses MNNVL."""
    requirements = [p.requirement for p in dispatch.PRECONDITIONS]
    assert len(requirements) == len(set(requirements))
    names = [name for name in vars(dispatch) if name.endswith("JIT_TOOLCHAIN")]
    assert names == ["JIT_TOOLCHAIN"]
    assert set(dispatch.JIT_TOOLCHAIN.needed_by) == {
        "a2a_decode", "a2a_context_combine", "a2a_stack", "vocab_parallel_head", "global_decode_dielocal",
        "swa_persist", "context_fuse_fmha",
    }
    assert set(dispatch.MNNVL_FABRIC.needed_by) == {"a2a_decode", "a2a_context_combine", "a2a_stack",
                                                    "vocab_parallel_head"}
    assert sum(p is dispatch.JIT_TOOLCHAIN for p in dispatch.PRECONDITIONS) == 1
    assert sum(p is dispatch.MNNVL_FABRIC for p in dispatch.PRECONDITIONS) == 1


@pytest.mark.parametrize("mode", [ModelingV2Mode.AUTO, ModelingV2Mode.REQUIRE])
def test_a_tied_or_odd_vocabulary_raises_under_every_mode(eight_ranks, mode):
    for pretrained in (
        SimpleNamespace(vocab_size=202048, tie_word_embeddings=True),
        SimpleNamespace(vocab_size=202050, tie_word_embeddings=False),
    ):
        config = _model_config()
        config.pretrained_config = pretrained
        with pytest.raises(ValueError, match="multiple of 64"):
            dispatch.compose(_text_model(), config, mode, modeling.TARGET_PATHS, _SM107)


def test_vocab_parallel_head_builds_on_fused_softcap():
    assert dispatch.closure({"vocab_parallel_head"}) == {"vocab_parallel_head", "fused_softcap"}
    assert dispatch._BY_NAME["vocab_parallel_head"].hook == "load"
    assert [name for name, _ in layers.HEAD_INSTALLERS] == ["fused_softcap"]
def test_a2a_decode_is_a_load_path_on_the_flat_chain():
    """The v2 protocol needs real device memory (its sync region) and an agreed library load, so it
    installs after the weights load; it builds on flat_moe (DESIGN 3.1 #14: the finalize-in-workspace
    and BF16-payload contract of the chain)."""
    assert dispatch._BY_NAME["a2a_decode"].hook == "load"
    assert dispatch.closure({"a2a_decode"}) == {"a2a_decode", "flat_moe"}
    needed = {p.requirement for p in dispatch.PRECONDITIONS if "a2a_decode" in p.needed_by}
    assert needed == {dispatch.JIT_TOOLCHAIN.requirement, dispatch.MNNVL_FABRIC.requirement}


def test_a2a_context_combine_installs_after_the_reclass_it_extends():
    assert dispatch._BY_NAME["a2a_context_combine"].hook == "load"
    assert dispatch.closure({"a2a_context_combine"}) == {"a2a_context_combine", "a2a_decode", "flat_moe"}
    names = [name for name, _ in weights.LOAD_INSTALLERS]
    assert names[-3:-1] == ["a2a_decode", "a2a_context_combine"]
    needed = {p.requirement for p in dispatch.PRECONDITIONS if "a2a_context_combine" in p.needed_by}
    assert needed == {dispatch.JIT_TOOLCHAIN.requirement, dispatch.MNNVL_FABRIC.requirement}


def test_a2a_stack_installs_last_on_the_v2_protocol_and_the_tactic_tables():
    """The stack protocol is put ahead of the v2 one in the re-classed communication objects (a2a_decode) and
    reads the expert tactic of each round's bucket (expert_tactics), so it installs after both, last."""
    assert dispatch._BY_NAME["a2a_stack"].hook == "load"
    assert dispatch.closure({"a2a_stack"}) == {"a2a_stack", "a2a_decode", "expert_tactics", "flat_moe"}
    names = [name for name, _ in weights.LOAD_INSTALLERS]
    assert names[-1] == "a2a_stack" and names.index("expert_tactics") < names.index("a2a_stack")
    needed = {p.requirement for p in dispatch.PRECONDITIONS if "a2a_stack" in p.needed_by}
    assert needed == {dispatch.JIT_TOOLCHAIN.requirement, dispatch.MNNVL_FABRIC.requirement}
