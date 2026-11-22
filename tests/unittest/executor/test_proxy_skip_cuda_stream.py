# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spawned proxy's leader skips its CUDA stream only with the switch on and only when it is the spawned proxy."""
import pytest

from tensorrt_llm.executor import proxy
from tensorrt_llm.executor.utils import LlmLauncherEnvs


@pytest.mark.parametrize("spawned,switch,needs", [
    (None, None, True),   # not spawned, switch unset: unchanged
    ("1", None, True),    # spawned, switch unset: unchanged (default off)
    (None, "1", True),    # switch set but not the spawned proxy: unchanged
    ("1", "0", True),
    ("1", "1", False),    # spawned proxy with the switch: no stream, no CUDA context
])
def test_leader_needs_cuda_stream(monkeypatch, spawned, switch, needs):
    for env, value in ((LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS.value, spawned),
                       (proxy.SPAWN_PROXY_SKIP_CUDA_STREAM_ENV, switch)):
        if value is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, value)
    assert proxy._leader_needs_cuda_stream() is needs
