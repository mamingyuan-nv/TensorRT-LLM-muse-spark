# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a Muse Spark Open deployment lands: the TEP target, the DEP8 target, or neither.

Driven through ``modeling_v2_resolve`` with synthetic configs, as in
``test_modeling_v2_routing.py``: no checkpoint, no weights, and the compute
capability monkeypatched so the decision logic runs on any device.

The two targets are told apart by the parallel layout alone. TEP shards the
attention heads over its ranks; the DEP target keeps every head on every rank (attention
data parallelism) and splits only the experts, over eight ranks (DEP8), four (DEP4) or sixteen (DEP16), on
sm_103 or sm_107. A layout that is neither raises ``NoTarget``, which ``require`` turns
into an error naming the facts and ``auto`` turns into the built-in model.
"""

from __future__ import annotations

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch._experimental.modeling_v2._router_index import (
    modeling_v2_resolve,
    resolved_max_batch_size,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_SM103 = (10, 3)
_SM107 = (10, 7)
_SM100 = (10, 0)
_DUMMY_MODEL = "/tmp/dummy_model"
_FAMILY = "models.musespark_open."
_TEP_TARGET = (
    _FAMILY + "muse_spark_open_816b_a42b_nvfp4__sm_103__tep.modeling."
    "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep"
)
_DEP8_TARGET = (
    _FAMILY + "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.modeling."
    "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8"
)

# The parallel layouts, as the mapping states them.
_TEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1)
_TEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)
_DEP8 = dict(_TEP8, enable_attention_dp=True, gpus_per_node=4)
_DEP4 = dict(_TEP4, enable_attention_dp=True, gpus_per_node=4)
_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, enable_attention_dp=True, gpus_per_node=4)
_DEP32 = dict(world_size=32, tp_size=32, moe_ep_size=32, moe_tp_size=1, enable_attention_dp=True, gpus_per_node=4)
_DEP2 = dict(world_size=2, tp_size=2, moe_ep_size=2, moe_tp_size=1, enable_attention_dp=True, gpus_per_node=4)
# Attention DP with the experts over four ranks: four-way TP x two pipeline stages.
_ADP_EP4 = dict(
    world_size=8, tp_size=4, pp_size=2, moe_ep_size=4, moe_tp_size=1, enable_attention_dp=True
)
# Attention DP over eight ranks with the experts split 4-way EP x 2-way TP.
_DEP8_MOE_TP2 = dict(
    world_size=8, tp_size=8, moe_ep_size=4, moe_tp_size=2, enable_attention_dp=True
)


def _qualified(target) -> str:
    """``models.<family>.<dir>.modeling.<Class>`` for a resolved target class."""
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


def _on(monkeypatch, capability):
    """Route as if the device had ``capability``, wherever the test actually runs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)


def _muse_config(**overrides):
    """The flat config shape Muse-Spark-Open-816B-A42B's config loader writes."""
    fields = dict(
        architectures=["MuseSparkOpenOmniForCausalLM"],
        num_hidden_layers=62,
        hidden_size=8192,
        num_attention_heads=128,
        num_key_value_heads=16,
        head_dim=64,
        num_experts=256,
        moe_topk=8,
        expert_hidden_size=4096,
        intermediate_size=4096,
        vocab_size=202048,
        sliding_window=2048,
        every_n_layers_nope=4,
    )
    fields.update(overrides)
    return PretrainedConfig(**fields)


def _llm_args(mode="auto", **kwargs) -> TorchLlmArgs:
    return TorchLlmArgs(model=_DUMMY_MODEL, modeling_v2=mode, **kwargs)


def _model_config(**mapping_kwargs):
    return ModelConfig(
        pretrained_config=_muse_config(), mapping=Mapping(**mapping_kwargs), spec_config=None
    )


# 1. TEP is unchanged by the DEP8 branch.
@pytest.mark.parametrize(
    "capability, layout",
    [(_SM103, _TEP8), (_SM107, _TEP8), (_SM103, _TEP4), (_SM107, _TEP4)],
    ids=["tep8-sm103", "tep8-sm107", "tep4-sm103", "tep4-sm107"],
)
def test_tep_layouts_still_reach_the_tep_target(monkeypatch, capability, layout):
    _on(monkeypatch, capability)
    target = modeling_v2_resolve(_model_config(**layout), _llm_args("require"))
    assert _qualified(target) == _TEP_TARGET


# 2. DEP8 on sm103 or sm107 reaches the DEP8 target, in both modes that resolve.
@pytest.mark.parametrize("capability", [_SM103, _SM107], ids=["sm103", "sm107"])
@pytest.mark.parametrize("mode", ["auto", "require"])
def test_dep8_reaches_the_dep8_target(monkeypatch, mode, capability):
    _on(monkeypatch, capability)
    target = modeling_v2_resolve(_model_config(**_DEP8), _llm_args(mode))
    assert _qualified(target) == _DEP8_TARGET


# 2b. DEP4 (attention DP over four ranks, the experts EP4) reaches the same target, which decides its
# compositions per size (modeling.TARGET_PATHS_DEP4; user ruling 11-13).
@pytest.mark.parametrize("capability", [_SM103, _SM107], ids=["sm103", "sm107"])
@pytest.mark.parametrize("mode", ["auto", "require"])
def test_dep4_reaches_the_dep8_target(monkeypatch, mode, capability):
    _on(monkeypatch, capability)
    target = modeling_v2_resolve(_model_config(**_DEP4), _llm_args(mode))
    assert _qualified(target) == _DEP8_TARGET


# 2c. DEP16 (attention DP over sixteen ranks, the experts EP16; GLM's VR generation layout) reaches the same target
# (modeling.TARGET_PATHS_DEP16; user ruling 11-13 evening).
@pytest.mark.parametrize("capability", [_SM103, _SM107], ids=["sm103", "sm107"])
@pytest.mark.parametrize("mode", ["auto", "require"])
def test_dep16_reaches_the_dep8_target(monkeypatch, mode, capability):
    _on(monkeypatch, capability)
    target = modeling_v2_resolve(_model_config(**_DEP16), _llm_args(mode))
    assert _qualified(target) == _DEP8_TARGET


# 3-6. Near misses of the DEP layouts: no target.
@pytest.mark.parametrize(
    "capability, layout",
    [
        (_SM100, _DEP8),  # 3. the DEP8 layout on a GPU the target has no compositions for
        (_SM107, _DEP2),  # 4. attention DP over two ranks (no DEP size)
        (_SM107, _DEP32),  # 4b. attention DP over thirty-two ranks (no DEP size)
        (_SM107, _ADP_EP4),  # 5. attention DP with the experts over four ranks
        (_SM107, _DEP8_MOE_TP2),  # 6. eight-rank attention DP, experts tensor-parallel 2
    ],
    ids=["dep8-sm100", "dep2-sm107", "dep32-sm107", "adp-ep4-sm107", "dep8-moe-tp2-sm107"],
)
def test_dep8_near_misses_have_no_target(monkeypatch, capability, layout):
    _on(monkeypatch, capability)
    config = _model_config(**layout)
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match="no target fits 'MuseSparkOpenOmniForCausalLM'"):
        modeling_v2_resolve(config, _llm_args("require"))


# 7. require names the facts that missed.
def test_require_on_sm100_names_attention_dp_and_the_capability(monkeypatch):
    _on(monkeypatch, _SM100)
    with pytest.raises(ValueError) as excinfo:
        modeling_v2_resolve(_model_config(**_DEP8), _llm_args("require"))
    message = str(excinfo.value)
    assert "attention_dp=True" in message
    assert "compute capability (10, 0)" in message
    # The message also names what each target serves.
    assert "TEP" in message and "DEP8" in message


# 8. auto falls back to the built-in model.
def test_auto_on_sm100_falls_back_to_the_builtin_model(monkeypatch):
    _on(monkeypatch, _SM100)
    assert modeling_v2_resolve(_model_config(**_DEP8), _llm_args("auto")) is None


# 9. The resolver records max_batch_size for the DEP8 target, which reads it at construction.
def test_the_resolver_records_the_dep8_max_batch_size(monkeypatch):
    _on(monkeypatch, _SM107)
    target = modeling_v2_resolve(_model_config(**_DEP8), _llm_args("require", max_batch_size=32))
    assert _qualified(target) == _DEP8_TARGET
    assert resolved_max_batch_size(target) == 32
