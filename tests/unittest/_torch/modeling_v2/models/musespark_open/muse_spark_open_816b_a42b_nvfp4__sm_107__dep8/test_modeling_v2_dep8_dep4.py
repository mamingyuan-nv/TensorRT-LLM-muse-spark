# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP4 in the dep8 target (user ruling 11-13: DEP4 first-class beside DEP8), GPU-free.

* ``dispatch.dep_size`` names the two layouts the target serves (attention DP over 8 or 4 ranks, the experts EP over
  the same ranks) and nothing else; ``dep8_layout`` is its size-8 case.
* The DEP4 compositions (``modeling.TARGET_PATHS_DEP4``): sm103 without speculation and with DFlash 7, the allow-list
  ``DEP4_PATHS`` (a subset of ``SM103_PATHS``, closed, every path installable), on ``ONE_TRAY_OF_4``, EP size 4, the sm103
  preconditions. ``composition`` serves a DEP4 deployment only from a table entry of size 4 on one node of four, and a
  DEP8 deployment only from an entry of size 8: the DEP8 compositions are the ones they were, and every DEP8 entry
  states size 8. ``compositions_for`` picks the table by the deployment's size.
* The EP4 placements: ``PLACEMENT_FILES[4]`` and ``GEN_PLACEMENTS['ep4_corpusrefit_gen.json']`` are valid placements over
  the shipped file's 62 layers with 64 experts per rank; ``placement_file`` serves them by EP size (DEP8 unchanged), and
  an EP4 placement is refused where EP8 experts would be relabelled by it.
* ``bf16_expert_tactics`` refuses at an EP size its table was not measured at (DEP4 until its bring-up cell).
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    ctx_levers,
    dispatch,
    layers,
    modeling,
    runtime,
    weights,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SM103 = (10, 3)
_SM107 = (10, 7)
_DEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1, enable_attention_dp=True)
_DEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1, enable_attention_dp=True)
_SPEC = SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=7)
_INSTALLERS = {
    "construct": layers.CONSTRUCT_INSTALLERS + layers.HEAD_INSTALLERS,
    "load": weights.LOAD_INSTALLERS,
    "executor": runtime.EXECUTOR_INSTALLERS,
}


def _model_config(layout=_DEP4, gpus_per_node=4, spec_config=None, quant_algo=QuantAlgo.NVFP4):
    return SimpleNamespace(
        mapping=Mapping(gpus_per_node=gpus_per_node, **layout),
        spec_config=spec_config,
        quant_config=SimpleNamespace(quant_algo=quant_algo, kv_cache_quant_algo="FP8"),
        attn_backend="TRTLLM",
        pretrained_config=SimpleNamespace(vocab_size=202048, tie_word_embeddings=False),
    )


# ---- layouts -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "layout, size",
    [
        (_DEP8, 8),
        (_DEP4, 4),
        (dict(world_size=2, tp_size=2, moe_ep_size=2, moe_tp_size=1, enable_attention_dp=True), None),
        (dict(_DEP4, enable_attention_dp=False), None),
        (dict(world_size=8, tp_size=8, moe_ep_size=4, moe_tp_size=2, enable_attention_dp=True), None),
        (dict(world_size=8, tp_size=4, pp_size=2, moe_ep_size=4, moe_tp_size=1, enable_attention_dp=True), None),
    ],
    ids=["dep8", "dep4", "dep2", "tep4", "dep8-moe-tp2", "adp-ep4-pp2"],
)
def test_dep_size_names_the_two_served_layouts_only(layout, size):
    mapping = Mapping(gpus_per_node=4, **layout)
    assert dispatch.dep_size(mapping) == size
    assert dispatch.dep8_layout(mapping) == (size == 8)
    assert dispatch.dep_size(None) is None


def test_one_tray_of_4_holds_a_dep4_group_on_one_node_only():
    assert dispatch.ONE_TRAY_OF_4.holds(Mapping(gpus_per_node=4, **_DEP4))
    assert not dispatch.ONE_TRAY_OF_4.holds(Mapping(gpus_per_node=2, **_DEP4))  # two nodes of two
    assert not dispatch.TWO_TRAYS_OF_4.holds(Mapping(gpus_per_node=4, **_DEP4))
    assert dispatch.TWO_TRAYS_OF_4.holds(Mapping(gpus_per_node=4, **_DEP8))


def test_a_composition_states_a_served_size():
    with pytest.raises(ValueError, match="attention DP over 6 ranks"):
        dispatch.TargetPaths(served=frozenset(), topology=dispatch.ONE_TRAY_OF_4, ep_size=6)
    for served in modeling.TARGET_PATHS.values():
        assert served.ep_size == 8 and served.topology is dispatch.TWO_TRAYS_OF_4
    assert dispatch.DEP_SIZES == (8, 4, 16)  # DEP16: test_modeling_v2_dep8_dep16.py


# ---- the DEP4 compositions -----------------------------------------------------------------------------------------


def test_the_dep4_allow_list_is_pinned_and_inside_the_sm103_paths():
    """A later commit that adds or drops a DEP4 path changes this set (with its EP4 gate)."""
    assert modeling.DEP4_PATHS == frozenset(
        {
            "adp_context_admission",
            "preattn_prep",
            "attention_norm_gate",
            "context_gen_fmha",
            "context_fuse_fmha",
            "flat_moe",
            "router_bf16x3",
            "fast_route",
            "preexpert_quant",
            "router_pool_overlap",
            "finalize_in_workspace",
            "static_expert_placement",
            "a2a_decode",
            "a2a_context_combine",
        }
    )
    assert modeling.DEP4_PATHS <= modeling.SM103_PATHS
    assert dispatch.closure(modeling.DEP4_PATHS) == modeling.DEP4_PATHS
    for name in modeling.DEP4_PATHS:
        hook = dispatch._BY_NAME[name].hook
        assert not dispatch.uninstallable({name}, hook, _INSTALLERS[hook]), name


def test_the_dep4_compositions_are_sm103_on_one_tray_at_ep4():
    assert set(modeling.TARGET_PATHS_DEP4) == {(103, dispatch.NO_SPECULATION), (103, modeling.DFLASH7)}
    for served in modeling.TARGET_PATHS_DEP4.values():
        assert served.served == modeling.DEP4_PATHS
        assert served.topology is dispatch.ONE_TRAY_OF_4
        assert served.ep_size == 4
        assert served.preconditions == modeling.TARGET_PATHS[103, dispatch.NO_SPECULATION].preconditions


@pytest.mark.parametrize("spec, key", [(None, "none"), (_SPEC, "dflash7")], ids=["none", "dflash7"])
def test_a_dep4_deployment_on_sm103_has_its_composition(spec, key):
    config = _model_config(spec_config=spec)
    assert modeling.compositions_for(config.mapping) is modeling.TARGET_PATHS_DEP4
    served = dispatch.composition(config, modeling.compositions_for(config.mapping), _SM103)
    assert served is modeling.TARGET_PATHS_DEP4[103, key]


@pytest.mark.parametrize(
    "config, capability, table",
    [
        (_model_config(), _SM107, "dep4"),  # no sm107 DEP4 composition yet
        (_model_config(gpus_per_node=2), _SM103, "dep4"),  # four ranks over two nodes
        (_model_config(quant_algo=None), _SM103, "dep4"),  # not an NVFP4 checkpoint
        (_model_config(), _SM103, "dep8"),  # a DEP4 deployment never takes a DEP8 entry
        (_model_config(layout=_DEP8), _SM103, "dep4"),  # nor a DEP8 deployment a DEP4 entry
    ],
    ids=["dep4-sm107", "dep4-two-nodes", "dep4-bf16", "dep4-on-dep8-table", "dep8-on-dep4-table"],
)
def test_every_other_dep4_deployment_has_no_composition(config, capability, table):
    compositions = modeling.TARGET_PATHS_DEP4 if table == "dep4" else modeling.TARGET_PATHS
    assert dispatch.composition(config, compositions, capability) is None
    dispatch.require_served(config, ModelingV2Mode.AUTO, compositions, capability)
    with pytest.raises(ValueError, match="has no composition"):
        dispatch.require_served(config, ModelingV2Mode.REQUIRE, compositions, capability)


def test_the_dep8_deployment_keeps_its_table_and_composition():
    config = _model_config(layout=_DEP8)
    assert modeling.compositions_for(config.mapping) is modeling.TARGET_PATHS
    assert modeling.compositions_for(None) is modeling.TARGET_PATHS
    for sm in (103, 107):
        served = dispatch.composition(config, modeling.TARGET_PATHS, (sm // 10, sm % 10))
        assert served is modeling.TARGET_PATHS[sm, "none"]


def test_the_unserved_reason_names_the_table_size():
    dep8 = dispatch.served_compositions(modeling.TARGET_PATHS)
    assert dep8.endswith(
        "each with an NVFP4 checkpoint and attention data-parallel over 8 ranks with "
        "the experts expert-parallel over the same 8 (moe_tp 1, pp 1, cp 1)"
    )
    dep4 = dispatch.served_compositions(modeling.TARGET_PATHS_DEP4)
    assert "on one node of 4 in one NVLink domain" in dep4 and "over 4 ranks" in dep4 and "same 4 " in dep4


# ---- the EP4 placements --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, sha",
    [
        (weights.PLACEMENT_FILES[4], None),
        (weights.PLACEMENT_FILE.parent / "ep4_corpusrefit_gen.json", weights.GEN_PLACEMENTS["ep4_corpusrefit_gen.json"]),
    ],
    ids=["ep4-nogen", "ep4-gen"],
)
def test_the_ep4_placements_are_placements_over_four_ranks(path, sha):
    shipped8 = weights.read_placement()
    placement = weights.read_placement(path, sha)
    assert (placement.ep_size, placement.num_experts) == (4, 256)
    assert sorted(placement.new_to_old) == sorted(shipped8.new_to_old)
    for layer, n2o in placement.new_to_old.items():
        assert sorted(n2o.tolist()) == list(range(256)), layer
    assert any(not torch.equal(n2o, torch.arange(256)) for n2o in placement.new_to_old.values())


def test_the_placement_file_by_ep_size():
    assert weights.placement_file({}) == (weights.PLACEMENT_FILE, None)
    assert weights.placement_file({}, ep_size=8) == (weights.PLACEMENT_FILE, None)
    assert weights.placement_file({}, ep_size=4) == (weights.PLACEMENT_FILES[4], None)
    env = {weights.GEN_PLACEMENT_ENV: "ep4_corpusrefit_gen.json", weights.ROLE_ENV: "gen"}
    assert weights.placement_file(env, ep_size=4) == (
        weights.PLACEMENT_FILE.parent / "ep4_corpusrefit_gen.json",
        weights.GEN_PLACEMENTS["ep4_corpusrefit_gen.json"],
    )
    with pytest.raises(ValueError, match="no shipped placement for EP 2"):
        weights.placement_file({}, ep_size=2)


def test_an_ep4_placement_is_refused_on_ep8_experts():
    placement = weights.read_placement(weights.PLACEMENT_FILES[4])
    experts = SimpleNamespace(
        ep_size=8, slot_start=0, slot_end=32, initial_local_expert_ids=list(range(32)), num_slots=256,
        layer_load_balancer=None,
    )
    assert "moe ep_size 8 != placement ep_size 4" in weights.placement_refusal(SimpleNamespace(experts=experts), 256,
                                                                               placement)
    experts4 = SimpleNamespace(
        ep_size=4, slot_start=0, slot_end=64, initial_local_expert_ids=list(range(64)), num_slots=256,
        layer_load_balancer=None,
    )
    assert weights.placement_refusal(SimpleNamespace(experts=experts4), 256, placement) is None


# ---- bf16_expert_tactics at EP4 ------------------------------------------------------------------------------------


def test_bf16_expert_tactics_refuses_at_an_unmeasured_ep_size(monkeypatch):
    """Measured at EP8 and (r24d3 EP4 cell 1858599) EP4: both install the same way; EP16 (unmeasured) refuses untouched."""
    mod = types.ModuleType("flashinfer.autotuner")
    mod.AutoTuner = type("AutoTuner", (), {})
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", mod)
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    leaf_cls = type("FlashinferTrtllmGenBf16Impl", (), {"run_moe": lambda self, ctx, workspace=None: "built-in"})
    quant = SimpleNamespace(exclude_modules=["x"], is_module_excluded_from_quantization=lambda n: n == "model.layers.0")

    def model_with_leaf():
        leaf = leaf_cls()
        return leaf, SimpleNamespace(layers=[SimpleNamespace(feed_forward=SimpleNamespace(experts=SimpleNamespace(backend=leaf)))])

    assert ctx_levers.BF16_EXPERT_TACTICS_MEASURED_EP == (8, 4)
    leaf, model = model_with_leaf()
    monkeypatch.setattr(layers, "_mapping", lambda model: SimpleNamespace(moe_ep_size=16))
    with pytest.raises(ValueError, match="measured at EP \\[8, 4\\], not EP 16"):
        ctx_levers.install_bf16_expert_tactics(model, quant)
    assert "run_moe" not in leaf.__dict__
    for ep in (8, 4):
        leaf, model = model_with_leaf()
        monkeypatch.setattr(layers, "_mapping", lambda model, ep=ep: SimpleNamespace(moe_ep_size=ep))
        assert ctx_levers.install_bf16_expert_tactics(model, quant) == (0,), ep
