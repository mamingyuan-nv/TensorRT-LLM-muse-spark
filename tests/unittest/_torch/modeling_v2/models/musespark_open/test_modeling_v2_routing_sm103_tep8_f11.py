# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""musespark_open routing of sm103 TEP: the GB300 TEP8 F11 target is opt-in.

* ``MUSESPARK_OPEN_SM103_TEP8_F11`` unset (or anything but ``1``): sm103 TEP of any size
  routes to ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep`` as before.
* ``MUSESPARK_OPEN_SM103_TEP8_F11=1``: sm103 TEP8 routes to
  ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep8``; other TP sizes, sm107 TEP and the DEP
  layouts are unaffected.

No target is imported: each target's ``modeling`` module (and its package) is replaced by a
stub in ``sys.modules``, so this runs without a GPU.
"""

from __future__ import annotations

import sys
import types

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open import routing

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open"
_TARGETS = {
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep": "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep",
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8": "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8",
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8": "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8",
}


@pytest.fixture
def stub_targets(monkeypatch):
    """Each target's package and ``modeling`` module as stubs; its class is a fresh type named as the real one."""
    classes = {}
    for target, cls_name in _TARGETS.items():
        pkg = types.ModuleType(f"{_FAMILY}.{target}")
        pkg.__path__ = []
        mod = types.ModuleType(f"{_FAMILY}.{target}.modeling")
        cls = type(cls_name, (), {})
        setattr(mod, cls_name, cls)
        pkg.modeling = mod
        monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        classes[target] = cls
    return classes


def _config():
    return types.SimpleNamespace(**dict(zip(routing._SHAPE_FIELDS, routing._SHAPE)))


def _tep_mapping(tp):
    return types.SimpleNamespace(
        world_size=tp, tp_size=tp, moe_ep_size=tp, moe_tp_size=1, pp_size=1, cp_size=1, enable_attention_dp=False
    )


def _dep_mapping(n):
    return types.SimpleNamespace(
        world_size=n, tp_size=n, moe_ep_size=n, moe_tp_size=1, pp_size=1, cp_size=1, enable_attention_dp=True
    )


@pytest.mark.parametrize("value", [None, "", "0", "true", "on"])
@pytest.mark.parametrize("tp", [4, 8])
def test_sm103_tep_without_the_switch_routes_as_before(monkeypatch, stub_targets, value, tp):
    if value is None:
        monkeypatch.delenv(routing._SM103_TEP8_F11_ENV, raising=False)
    else:
        monkeypatch.setenv(routing._SM103_TEP8_F11_ENV, value)
    cls = routing.route(_config(), _tep_mapping(tp), (10, 3), None)
    assert cls is stub_targets["muse_spark_open_816b_a42b_nvfp4__sm_103__tep"]


def test_sm103_tep8_with_the_switch_routes_to_the_f11_target(monkeypatch, stub_targets):
    monkeypatch.setenv(routing._SM103_TEP8_F11_ENV, "1")
    cls = routing.route(_config(), _tep_mapping(8), (10, 3), None)
    assert cls is stub_targets["muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"]


@pytest.mark.parametrize("tp", [1, 2, 4, 16])
def test_the_switch_leaves_other_tp_sizes_alone(monkeypatch, stub_targets, tp):
    monkeypatch.setenv(routing._SM103_TEP8_F11_ENV, "1")
    cls = routing.route(_config(), _tep_mapping(tp), (10, 3), None)
    assert cls is stub_targets["muse_spark_open_816b_a42b_nvfp4__sm_103__tep"]


@pytest.mark.parametrize("n", [4, 8, 16])
def test_the_switch_leaves_dep_alone(monkeypatch, stub_targets, n):
    monkeypatch.setenv(routing._SM103_TEP8_F11_ENV, "1")
    cls = routing.route(_config(), _dep_mapping(n), (10, 3), None)
    assert cls is stub_targets["muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"]


def test_the_switch_needs_the_model_shape(monkeypatch, stub_targets):
    monkeypatch.setenv(routing._SM103_TEP8_F11_ENV, "1")
    config = _config()
    config.num_hidden_layers = 61
    with pytest.raises(routing.NoTarget):
        routing.route(config, _tep_mapping(8), (10, 3), None)
