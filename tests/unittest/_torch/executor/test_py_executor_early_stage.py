# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_HOOKS_EARLY_STAGE: an attention-DP context server hands each newly queued request to the KV pool hooks'
``ctx_stage`` on the rank late binding is predicted to bind it to, and ``ctx_unstage`` releases it there when the
placement binds it elsewhere. Every rank computes the same prediction; only the predicted rank calls the hooks."""
import contextlib
import types
from collections import Counter, OrderedDict

import pytest

from tensorrt_llm._torch.pyexecutor import kv_hooks
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import LightExecutorRequest

pytestmark = pytest.mark.cpu_only


class _Hooks:
    def __init__(self):
        self.calls = []

    def ctx_stage(self, requests):
        self.calls.append(("stage", [r.name for r in requests]))

    def ctx_unstage(self, requests):
        self.calls.append(("unstage", [r.name for r in requests]))


def _executor(rank, size=4):
    ex = PyExecutor.__new__(PyExecutor)
    ex.dist = types.SimpleNamespace(tp_rank=rank, tp_size=size)
    ex._kv_hooks = _Hooks()
    ex._adp_light_broadcast = False
    ex._stage_owner = OrderedDict()
    ex._early_stage_counts = Counter()
    return ex


def _items(n):
    return [types.SimpleNamespace(id=10 + i, request=types.SimpleNamespace(name=f"r{i}", num_input_tokens=1000 + i,
                                                                          input_token_ids=[1] * (1000 + i)))
            for i in range(n)]


def _states(loads):
    return [types.SimpleNamespace(rank=r, num_active_tokens=t, num_active_requests=0) for r, t in enumerate(loads)]


def test_the_predicted_rank_stages_and_releases_a_misbound_request():
    items = _items(3)
    states = _states([5000, 0, 9000, 9000])   # rank 1 is the lightest, then rank 0
    seen = {}
    for rank in range(4):
        ex = _executor(rank)
        ex._issue_early_stages(items, states, [5, 5, 5, 5])
        seen[rank] = list(ex._kv_hooks.calls)
        owners = {item_id: owner for item_id, (owner, _) in ex._stage_owner.items()}
        if rank == 1:
            # the placement binds item 10 as predicted (rank 1) and item 11 elsewhere (rank 3)
            predicted_11 = owners[11]
            placement = {r: [] for r in range(4)}
            placement[owners[10]].append(items[0])
            placement[3 if predicted_11 != 3 else 2].append(items[1])
            ex._settle_early_stages(placement)
            stage_calls = [c for c in ex._kv_hooks.calls if c[0] == "stage"]
            unstage_calls = [c for c in ex._kv_hooks.calls if c[0] == "unstage"]
            assert stage_calls and all(n in stage_calls[0][1] for n in [f"r{i}" for i, it in enumerate(items)
                                                                       if owners[it.id] == 1])
            assert unstage_calls == ([("unstage", ["r1"])] if predicted_11 == 1 else [])
            assert ex._early_stage_counts["bound_as_predicted"] == 1 and ex._early_stage_counts["misbound"] == 1
    # every rank predicts alike: each item is staged on exactly one rank
    staged = [n for calls in seen.values() for kind, names in calls if kind == "stage" for n in names]
    assert sorted(staged) == ["r0", "r1", "r2"]


class _Scatter:
    """tp_scatter across the executors of one test: rank 0's call leaves each rank its payload."""

    def __init__(self):
        self.payloads = None

    def dist(self, rank, size):
        def tp_scatter(payloads, root=0):
            if rank == root:
                self.payloads = list(payloads)
                return payloads[root]
            return self.payloads[rank]
        return types.SimpleNamespace(tp_rank=rank, tp_size=size, tp_scatter=tp_scatter)


def _full_items(n):
    return [types.SimpleNamespace(id=20 + i, request=types.SimpleNamespace(
        name=f"f{i}", client_id=None, priority=0.5, request_type=None, num_input_tokens=3000 * (i + 1),
        input_token_ids=[1] * (3000 * (i + 1)), py_conversation_params=None)) for i in range(n)]


def test_light_views_predict_like_the_full_requests_and_get_them_delivered():
    full = _full_items(5)
    light = [types.SimpleNamespace(id=it.id, request=LightExecutorRequest(it.request)) for it in full]
    states = _states([0, 2000, 4000, 100000])   # with token-blind keys every request would go to rank 0
    scatter = _Scatter()
    staged = {}
    for rank in range(4):   # rank 0 first: its scatter call is the collective's root
        ex = _executor(rank)
        ex._adp_light_broadcast = True
        ex.dist = scatter.dist(rank, 4)
        ex.request_broadcaster = types.SimpleNamespace(
            hang_detector=types.SimpleNamespace(pause=contextlib.nullcontext))
        ex._issue_early_stages(full if rank == 0 else light, states, [5, 5, 5, 5])
        staged[rank] = [n for kind, names in ex._kv_hooks.calls if kind == "stage" for n in names]
    # the prediction keys on num_input_tokens, which the light view carries: every rank predicts as rank 0, and each
    # non-zero rank stages the full requests rank 0 delivered to it
    assert sorted(n for names in staged.values() for n in names) == [f"f{i}" for i in range(5)]
    assert any(staged[r] for r in (1, 2, 3))


def test_the_switch_and_capability_are_declared():
    assert kv_hooks.EARLY_STAGE_ENV == "TRTLLM_KV_HOOKS_EARLY_STAGE"
    assert "ctx_early_stage" in kv_hooks.CAPABILITIES
    assert {"ctx_stage", "ctx_unstage"} <= set(kv_hooks.OPTIONAL_METHODS)
