# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ``expert_tactics`` table and its bucket rule.

* The bucket rule the table is keyed by is the engine's own (``FP4BlockScaleMoERunner``'s
  ``map_to_tuning_buckets`` for the dep8 call: EP 8, ``tune_max_num_tokens`` 8192, attention DP),
  pinned against a verbatim copy of that rule for every dispatched row count 1..65,536.
* The table covers every bucket those rows reach (1..8192), so no dep8 step needs the agreed
  autotuner tactic; bucket 32 is ``[32, 236]``.
* Every entry is a valid configuration of the runner for the dep8 geometry at the row count the
  autotuner profiled its bucket with (the check the load installer agrees over the ranks).
* The flat chain hands the expert call the tactic of its bucket, and asks for the agreed one
  outside the table.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    moe,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
    table,
)

_DEP8_CALL = dict(
    num_experts=256,
    local_num_experts=32,
    local_expert_offset=0,
    intermediate_size=4096,
    tune_max_num_tokens=8192,
    use_dp=True,
    routing_method_type=0,
    act_type=0,
)


def _verbatim_rule(x: int, ep_size: int = 8, tune_max_num_tokens: int = 8192, use_dp: bool = True) -> int:
    """``round_rule`` of ``FP4BlockScaleMoERunner.get_dynamic_tensor_specs``, written out."""
    deflated = x // ep_size if use_dp else x
    if deflated > 8192 and tune_max_num_tokens > 8192:
        return tune_max_num_tokens
    value = 1 << (deflated.bit_length() - 1) if deflated > 0 else 0
    return min(max(1, value), 8192)


def test_the_bucket_rule_is_the_engines_for_every_dispatched_row_count():
    rule = table.bucket_rule(8, 8192, True)
    for x in range(1, 65537):
        assert rule(x) == _verbatim_rule(x), x


def test_the_table_covers_every_bucket_of_the_dep8_rows():
    rule = table.bucket_rule(8, 8192, True)
    reached = {rule(x) for x in range(8, 65537)}
    assert reached == set(table.EXPERT_TACTICS) == {1 << i for i in range(14)}
    assert table.EXPERT_TACTICS[32] == (32, 236)
    tactics = table.ExpertTactics.for_call(_DEP8_CALL)
    assert tactics.tactic(256) == (32, 236) and tactics.tactic(511) == (32, 236)
    assert tactics.tactic(64000) == (256, 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the runner's configuration table needs the GPU build")
def test_every_entry_is_a_valid_configuration_of_the_runner():
    tactics = table.ExpertTactics.for_call(_DEP8_CALL)
    bad = table.check_table(_DEP8_CALL, 4096, 8, tactics)
    assert bad == [], "\n".join(bad)
    wrong = table.ExpertTactics(rule=tactics.rule, table={32: (32, 99999)})
    assert table.check_table(_DEP8_CALL, 4096, 8, wrong)


def test_the_chain_names_the_tactic_of_its_bucket(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    seen = []
    monkeypatch.setattr(flat_moe, "expert_arguments", lambda backend: dict(_DEP8_CALL))
    monkeypatch.setattr(moe, "run_experts", lambda op, args, x, sf, ids, s, *, tactic: seen.append(tactic))
    monkeypatch.setattr(table, "agreed_tactic", lambda args, inputs, top_k: [-1, -1])
    monkeypatch.setattr(moe, "runner_inputs", lambda args, x, sf, ids, scales: [])
    m = object.__new__(moe.Dep8MoE)
    m.__dict__.update(
        experts=SimpleNamespace(backend=None),
        _d8_tactics=table.ExpertTactics(rule=lambda rows: rows // 8, table={32: (32, 236)}),
    )
    ids = torch.zeros(256, 8, dtype=torch.int32)
    m._d8_experts(torch.zeros(256, 1), torch.zeros(256, 1), ids, torch.zeros(256, 8))
    m._d8_experts(torch.zeros(8, 1), torch.zeros(8, 1), ids[:8], torch.zeros(8, 8))
    m.__dict__["_d8_tactics"] = None
    m._d8_experts(torch.zeros(8, 1), torch.zeros(8, 1), ids[:8], torch.zeros(8, 8))
    assert seen == [(32, 236), [-1, -1], None]
