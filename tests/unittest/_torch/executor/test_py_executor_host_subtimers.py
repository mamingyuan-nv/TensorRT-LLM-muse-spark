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
"""The executor's hook sub-timers (TLLM_HOST_PHASE_TIMING), on CPU: inert without the host phase timer (a shared
no-op context, the connector's per-layer hooks untimed and unchanged); with it, each hook a named sub-timer of the
current iteration, the per-layer hooks under "layer_hooks"."""

from types import SimpleNamespace

import tensorrt_llm._torch.pyexecutor.py_executor as pe
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager


class Timer:
    def __init__(self):
        self.subs = []

    def sub(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                timer.subs.append(name)

            def __exit__(self, *exc):
                return False

        return _Ctx()


def test_without_the_timer_a_hook_runs_in_the_shared_no_op_context():
    assert pe._host_sub(SimpleNamespace(_ht_cur=None), "start_batch") is pe._NO_SUB
    assert pe._host_sub(SimpleNamespace(), "start_batch") is pe._NO_SUB  # an executor stand-in: no timer
    timer = Timer()
    with pe._host_sub(SimpleNamespace(_ht_cur=timer), "start_batch"):
        pass
    assert timer.subs == ["start_batch"]


def test_the_connector_s_per_layer_hooks_are_timed_only_with_the_timer(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)  # the hooks only pass the stream on
    calls = []
    worker = SimpleNamespace(wait_for_layer_load=lambda idx, stream: calls.append(("load", idx)),
                             save_kv_layer=lambda idx, stream: calls.append(("save", idx)))
    manager = SimpleNamespace(worker=worker, _landing_open=None, host_timer=None)
    manager._layer_pre_hook = lambda module: KvCacheConnectorManager._layer_pre_hook(manager, module)
    module = SimpleNamespace(layer_idx=7)
    KvCacheConnectorManager.layer_pre_hook(manager, module)
    KvCacheConnectorManager.layer_post_hook(manager, module)
    assert calls == [("load", 7), ("save", 7)]
    manager.host_timer = Timer()
    KvCacheConnectorManager.layer_pre_hook(manager, module)
    KvCacheConnectorManager.layer_post_hook(manager, module)
    assert calls[2:] == [("load", 7), ("save", 7)] and manager.host_timer.subs == ["layer_hooks", "layer_hooks"]
