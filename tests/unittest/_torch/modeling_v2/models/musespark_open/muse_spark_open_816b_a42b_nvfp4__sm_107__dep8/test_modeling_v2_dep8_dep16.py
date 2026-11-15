# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP16 in the dep8 target (user ruling 11-13 evening: DEP16 generation first-class, GLM's VR layout DEP4 ctx + DEP16
gen), GPU-free.

* ``dispatch.dep_size`` serves sixteen ranks (attention DP over 16, the experts EP16) beside 8 and 4; 2 and 32 stay
  unserved. ``FOUR_TRAYS_OF_4`` holds a TP group over exactly four nodes of four GPUs.
* The DEP16 compositions (``modeling.TARGET_PATHS_DEP16``): sm103 without speculation and with DFlash 7, the pinned
  allow-list ``DEP16_PATHS`` (inside ``SM103_PATHS``, closed, every path installable), on ``FOUR_TRAYS_OF_4``, EP size 16,
  the sm103 preconditions. ``composition`` serves a DEP16 deployment only from a size-16 entry on four nodes of four; the
  DEP8 and DEP4 tables are the ones they were.
* The EP16 placements: ``PLACEMENT_FILES[16]`` and ``GEN_PLACEMENTS['ep16_corpusrefit_gen.json']`` are placements over the
  62 layers with 16 experts per rank; ``placement_file`` serves them by EP size; an EP16 placement is refused on EP8
  experts and an EP8 one on EP16 experts.
* The served gen levers that need the one-hop stack refuse at EP16 (a2a_stack's layer refusal: <= 8 ranks).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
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
_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, enable_attention_dp=True)
_SPEC = SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=7)
_INSTALLERS = {
    "construct": layers.CONSTRUCT_INSTALLERS + layers.HEAD_INSTALLERS,
    "load": weights.LOAD_INSTALLERS,
    "executor": runtime.EXECUTOR_INSTALLERS,
}


def _model_config(layout=_DEP16, gpus_per_node=4, spec_config=None, quant_algo=QuantAlgo.NVFP4):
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
        (_DEP16, 16),
        (_DEP8, 8),
        (_DEP4, 4),
        (dict(world_size=32, tp_size=32, moe_ep_size=32, moe_tp_size=1, enable_attention_dp=True), None),
        (dict(_DEP16, enable_attention_dp=False), None),
        (dict(world_size=16, tp_size=16, moe_ep_size=8, moe_tp_size=2, enable_attention_dp=True), None),
        (dict(world_size=16, tp_size=8, pp_size=2, moe_ep_size=8, moe_tp_size=1, enable_attention_dp=True), None),
    ],
    ids=["dep16", "dep8", "dep4", "dep32", "tep16", "dep16-moe-tp2", "adp-ep8-pp2"],
)
def test_dep_size_serves_sixteen_ranks(layout, size):
    mapping = Mapping(gpus_per_node=4, **layout)
    assert dispatch.dep_size(mapping) == size
    assert dispatch.dep8_layout(mapping) == (size == 8)


def test_four_trays_of_4_holds_a_dep16_group_on_four_nodes_only():
    assert dispatch.FOUR_TRAYS_OF_4.holds(Mapping(gpus_per_node=4, **_DEP16))
    assert not dispatch.FOUR_TRAYS_OF_4.holds(Mapping(gpus_per_node=8, **_DEP16))  # two nodes of eight
    assert not dispatch.FOUR_TRAYS_OF_4.holds(Mapping(gpus_per_node=4, **_DEP8))
    assert not dispatch.TWO_TRAYS_OF_4.holds(Mapping(gpus_per_node=4, **_DEP16))
    assert not dispatch.ONE_TRAY_OF_4.holds(Mapping(gpus_per_node=4, **_DEP16))


def test_sixteen_is_a_served_size():
    assert 16 in dispatch.DEP_SIZES
    dispatch.TargetPaths(served=frozenset(), topology=dispatch.FOUR_TRAYS_OF_4, ep_size=16)
    with pytest.raises(ValueError, match="attention DP over 32 ranks"):
        dispatch.TargetPaths(served=frozenset(), topology=dispatch.FOUR_TRAYS_OF_4, ep_size=32)


# ---- the DEP16 compositions ----------------------------------------------------------------------------------------


def test_the_dep16_allow_list_is_pinned_and_inside_the_sm103_paths():
    """A later commit that adds or drops a DEP16 path changes this set (with its EP16 gate)."""
    assert modeling.DEP16_PATHS == frozenset(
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
    assert modeling.DEP16_PATHS <= modeling.SM103_PATHS
    assert dispatch.closure(modeling.DEP16_PATHS) == modeling.DEP16_PATHS
    for name in modeling.DEP16_PATHS:
        hook = dispatch._BY_NAME[name].hook
        assert not dispatch.uninstallable({name}, hook, _INSTALLERS[hook]), name


def test_the_dep16_compositions_are_sm103_on_four_trays_at_ep16():
    assert set(modeling.TARGET_PATHS_DEP16) == {(103, dispatch.NO_SPECULATION), (103, modeling.DFLASH7)}
    for served in modeling.TARGET_PATHS_DEP16.values():
        assert served.served == modeling.DEP16_PATHS
        assert served.topology is dispatch.FOUR_TRAYS_OF_4
        assert served.ep_size == 16
        assert served.preconditions == modeling.TARGET_PATHS[103, dispatch.NO_SPECULATION].preconditions


@pytest.mark.parametrize("spec, key", [(None, "none"), (_SPEC, "dflash7")], ids=["none", "dflash7"])
def test_a_dep16_deployment_on_sm103_has_its_composition(spec, key):
    config = _model_config(spec_config=spec)
    assert modeling.compositions_for(config.mapping) is modeling.TARGET_PATHS_DEP16
    served = dispatch.composition(config, modeling.compositions_for(config.mapping), _SM103)
    assert served is modeling.TARGET_PATHS_DEP16[103, key]


@pytest.mark.parametrize(
    "config, capability, table",
    [
        (_model_config(), _SM107, "dep16"),  # no sm107 DEP16 composition yet
        (_model_config(gpus_per_node=8), _SM103, "dep16"),  # sixteen ranks over two nodes of eight
        (_model_config(quant_algo=None), _SM103, "dep16"),  # not an NVFP4 checkpoint
        (_model_config(), _SM103, "dep8"),  # a DEP16 deployment never takes a DEP8 entry
        (_model_config(), _SM103, "dep4"),  # nor a DEP4 entry
        (_model_config(layout=_DEP8), _SM103, "dep16"),  # nor a DEP8 deployment a DEP16 entry
        (_model_config(layout=_DEP4), _SM103, "dep16"),  # nor a DEP4 deployment
    ],
    ids=["dep16-sm107", "dep16-two-nodes", "dep16-bf16", "dep16-on-dep8-table", "dep16-on-dep4-table",
         "dep8-on-dep16-table", "dep4-on-dep16-table"],
)
def test_every_other_dep16_deployment_has_no_composition(config, capability, table):
    compositions = {"dep16": modeling.TARGET_PATHS_DEP16, "dep8": modeling.TARGET_PATHS, "dep4": modeling.TARGET_PATHS_DEP4}[table]
    assert dispatch.composition(config, compositions, capability) is None
    dispatch.require_served(config, ModelingV2Mode.AUTO, compositions, capability)
    with pytest.raises(ValueError, match="has no composition"):
        dispatch.require_served(config, ModelingV2Mode.REQUIRE, compositions, capability)


def test_the_dep8_and_dep4_tables_are_unchanged_by_dep16():
    assert modeling.compositions_for(_model_config(layout=_DEP8).mapping) is modeling.TARGET_PATHS
    assert modeling.compositions_for(_model_config(layout=_DEP4).mapping) is modeling.TARGET_PATHS_DEP4
    assert modeling.compositions_for(None) is modeling.TARGET_PATHS
    for served in modeling.TARGET_PATHS.values():
        assert served.ep_size == 8 and served.topology is dispatch.TWO_TRAYS_OF_4
    for served in modeling.TARGET_PATHS_DEP4.values():
        assert served.ep_size == 4 and served.topology is dispatch.ONE_TRAY_OF_4


def test_the_unserved_reason_names_the_dep16_table():
    dep16 = dispatch.served_compositions(modeling.TARGET_PATHS_DEP16)
    assert "on four nodes of 4 in one NVLink domain" in dep16 and "over 16 ranks" in dep16 and "same 16 " in dep16


# ---- the EP16 placements -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, sha",
    [
        (weights.PLACEMENT_FILES[16], None),
        (weights.PLACEMENT_FILE.parent / "ep16_corpusrefit_gen.json",
         weights.GEN_PLACEMENTS["ep16_corpusrefit_gen.json"]),
    ],
    ids=["ep16-nogen", "ep16-gen"],
)
def test_the_ep16_placements_are_placements_over_sixteen_ranks(path, sha):
    shipped8 = weights.read_placement()
    placement = weights.read_placement(path, sha)
    assert (placement.ep_size, placement.num_experts) == (16, 256)
    assert sorted(placement.new_to_old) == sorted(shipped8.new_to_old)
    for layer, n2o in placement.new_to_old.items():
        assert sorted(n2o.tolist()) == list(range(256)), layer
    assert any(not torch.equal(n2o, torch.arange(256)) for n2o in placement.new_to_old.values())


def test_the_placement_file_by_ep_size_serves_sixteen():
    assert weights.placement_file({}, ep_size=16) == (weights.PLACEMENT_FILES[16], None)
    env = {weights.GEN_PLACEMENT_ENV: "ep16_corpusrefit_gen.json", weights.ROLE_ENV: "gen"}
    assert weights.placement_file(env, ep_size=16) == (
        weights.PLACEMENT_FILE.parent / "ep16_corpusrefit_gen.json",
        weights.GEN_PLACEMENTS["ep16_corpusrefit_gen.json"],
    )
    assert weights.placement_file({}, ep_size=8) == (weights.PLACEMENT_FILE, None)
    assert weights.placement_file({}, ep_size=4) == (weights.PLACEMENT_FILES[4], None)


def _experts(ep):
    per = 256 // ep
    return SimpleNamespace(ep_size=ep, slot_start=0, slot_end=per, initial_local_expert_ids=list(range(per)),
                           num_slots=256, layer_load_balancer=None)


def test_ep16_and_ep8_placements_are_refused_on_each_others_experts():
    p16 = weights.read_placement(weights.PLACEMENT_FILES[16])
    p8 = weights.read_placement()
    assert "moe ep_size 8 != placement ep_size 16" in weights.placement_refusal(
        SimpleNamespace(experts=_experts(8)), 256, p16)
    assert "moe ep_size 16 != placement ep_size 8" in weights.placement_refusal(
        SimpleNamespace(experts=_experts(16)), 256, p8)
    assert weights.placement_refusal(SimpleNamespace(experts=_experts(16)), 256, p16) is None


# ---- the one-hop stack at EP16 -------------------------------------------------------------------------------------


def test_the_one_hop_stack_takes_sixteen_ranks_since_stack16():
    """sm103_expert_stack / a2a_dispatch_tok install the a2a_stack protocol. Since stack16 (d4485e4) the token-grid
    dispatch has a <16, 16> instantiation besides <8, 32>, so the layer refusal takes 256 experts over 16 ranks
    (16 local) as over 8 (32 local); it still names the rank count where the routing metadata does not fit: EP4
    (64 local experts), EP32 (more than 16 sources) and an uneven split (EP12)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        a2a_stack,
    )

    for ep, refused in ((16, False), (8, False), (4, True), (12, True), (32, True)):
        comm = SimpleNamespace(ep_size=ep, num_experts=256, top_k=8)
        reason = a2a_stack.layer_refusal(SimpleNamespace(), comm)
        assert ("256 experts over %d ranks" % ep in reason) == refused, (ep, reason)
