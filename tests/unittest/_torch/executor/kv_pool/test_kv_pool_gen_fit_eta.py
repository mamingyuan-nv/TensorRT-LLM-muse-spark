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
"""py_executor's fit check with the dirty-byte budget (TRTLLM_KV_POOL_KEEP_BUDGET=1; design 94 section 11): a rank's
room for fit-aware late binding (TLLM_ADP_GEN_FIT_BIND, `_gen_fit_room`) counts the pages that come back there within
TRTLLM_KV_POOL_FIT_ETA_S -- held requests ready to close, pulls in flight the directory expects to land by then
(gen_side `fit_reclaim_pages`) --, never held pages whose pull has not gone; and TRTLLM_KV_POOL_GEN_FIT_NEED reports an
unbound request's need in pull mode too.

Here: a pull rank of 64 full-attention pages over the real Directory and movers (GenWorld), a request of 8 prompt
blocks held at its end, its pulls in flight (the mover holds them); the rank's real gen-init gate over its free pages."""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import pytest

pytest.importorskip("xxhash")
from gen_fakes import FA_PG, GEN_MACHINE, STEP_S, WIN_PG, GenWorld, gs  # noqa: E402

from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2  # noqa: E402
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import gen_fit_room_of_gate  # noqa: E402

pytestmark = pytest.mark.cpu_only

TPB = 4  # the test layout's tokens per block
CAP = 8  # the gate's growth cap (tokens)


def gate_of(w):
    stats = w.kvms[0].stats()
    return sv2._GenInitHeadroom({FA_PG: (stats[FA_PG][1], [None]), WIN_PG: (stats[WIN_PG][1], [TPB])}, TPB, CAP)


def room(w) -> int:
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    ex = SimpleNamespace(_kv_pool_gen=w.pool,
                         scheduler=SimpleNamespace(_gen_init_headroom=lambda active: gate_of(w)),
                         kv_cache_manager=SimpleNamespace(_kv_alloc_extra_tokens=0), max_draft_len=0)
    return py_executor.PyExecutor._gen_fit_room(ex, [])[0]


@pytest.mark.parametrize("budget", [False, True])
def test_the_fit_room_counts_the_pulls_expected_to_land_within_the_horizon(monkeypatch, budget):
    """Its 8 pages held, their pulls in flight and due (expected within a step of going): with the budget the rank's
    room is the gate's plus those 8 within the 1 s horizon; a pull expected 5 s from now counts only within a horizon
    of 5 s or more. Without the budget, the gate's alone."""
    monkeypatch.delenv(gs.FIT_ETA_S_ENV, raising=False)
    w = GenWorld(writeback="pull", slots=64, win_slots=256, win_pages=2, keep_budget=budget)
    try:
        w.movers[GEN_MACHINE].hold = True
        req = w.request(1, 8)
        w.receive(req)
        w.step()
        assert not w.terminate(req)
        w.step(int(1.2 / STEP_S))
        assert gs.fit_eta_s() == 1.0  # (the default horizon)
        base = gen_fit_room_of_gate(gate_of(w), CAP)[0]
        assert room(w) == base + (8 if budget else 0)
        w.pool._eta = [(8, w.pool._clock() + 5.0)]  # (as a room's answer would say it)
        assert room(w) == base
        monkeypatch.setenv(gs.FIT_ETA_S_ENV, "10")
        assert room(w) == base + (8 if budget else 0)
    finally:
        w.close()


def test_the_horizon_is_seconds_at_least_0(monkeypatch):
    monkeypatch.setenv(gs.FIT_ETA_S_ENV, "2.5")
    assert gs.fit_eta_s() == 2.5
    monkeypatch.setenv(gs.FIT_ETA_S_ENV, "-1")
    with pytest.raises(ValueError):
        gs.fit_eta_s()
