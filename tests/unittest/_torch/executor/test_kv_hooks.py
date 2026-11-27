# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The KV pool hooks loader (pyexecutor/kv_hooks.py): off by default, presets, <module>:<factory>, checks."""
import importlib.util
import os
import sys
import types

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "tensorrt_llm", "_torch",
                    "pyexecutor", "kv_hooks.py")


@pytest.fixture
def kv_hooks(monkeypatch):
    """The module loaded on its own (it imports nothing of tensorrt_llm), with a clean environment."""
    for k in ("TRTLLM_KV_HOOKS", "TRTLLM_ATRIUM"):
        monkeypatch.delenv(k, raising=False)
    spec = importlib.util.spec_from_file_location("kv_hooks_under_test", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _factory_module(monkeypatch, hooks_obj, name="fake_kv_pool"):
    mod = types.ModuleType(name)
    mod.calls = []

    def make(executor):
        mod.calls.append(executor)
        return hooks_obj

    mod.make = make
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_off_by_default(kv_hooks):
    assert kv_hooks.load(object()) is None and kv_hooks.active() is None


def test_module_factory_and_shutdown(kv_hooks, monkeypatch):
    class Hooks(kv_hooks.KvPoolHooks):
        down = 0

        def shutdown(self):
            Hooks.down += 1

    h = Hooks()
    mod = _factory_module(monkeypatch, h)
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "fake_kv_pool:make")
    ex = object()
    assert kv_hooks.load(ex) is h and kv_hooks.active() is h and mod.calls == [ex]
    assert h.filter_schedulable([1, 2], kv_cache_manager=None, context_init_state=0, wait=True) == [1, 2]
    assert h.take_over(None, None, kv_cache_manager=None) is False
    # a second executor's hooks replace the first's
    h2 = Hooks()
    _factory_module(monkeypatch, h2)
    assert kv_hooks.load(object()) is h2 and Hooks.down == 1
    kv_hooks.shutdown()
    assert kv_hooks.active() is None and Hooks.down == 2


def test_factory_may_decline(kv_hooks, monkeypatch):
    _factory_module(monkeypatch, None)
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "fake_kv_pool:make")
    assert kv_hooks.load(object()) is None and kv_hooks.active() is None


def test_incomplete_hooks_are_refused(kv_hooks, monkeypatch):
    _factory_module(monkeypatch, types.SimpleNamespace(on_enqueue=lambda r: None))
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "fake_kv_pool:make")
    with pytest.raises(TypeError, match="missing"):
        kv_hooks.load(object())


def test_atrium_preset_and_alias(kv_hooks, monkeypatch):
    pkg = types.ModuleType("atrium")
    ad = types.ModuleType("atrium.adapters")
    tr = types.ModuleType("atrium.adapters.trtllm")
    h = kv_hooks.KvPoolHooks()
    tr.make_hooks = lambda executor: h
    for name, m in (("atrium", pkg), ("atrium.adapters", ad), ("atrium.adapters.trtllm", tr)):
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setenv("TRTLLM_ATRIUM", "1")
    assert kv_hooks.load(object()) is h
    monkeypatch.delenv("TRTLLM_ATRIUM")
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "atrium")
    assert kv_hooks.load(object()) is h
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "nonsense")
    with pytest.raises(ValueError):
        kv_hooks.load(object())
