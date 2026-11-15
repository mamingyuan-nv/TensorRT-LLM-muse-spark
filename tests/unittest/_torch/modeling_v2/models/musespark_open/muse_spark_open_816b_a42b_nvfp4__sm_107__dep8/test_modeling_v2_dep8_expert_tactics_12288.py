# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ``expert_tactics`` bucket above 8192 tokens per rank (``max_num_tokens`` 12288 on the ctx role).

* At ``tune_max_num_tokens`` 8192 (and below) a layer's table is ``EXPERT_TACTICS`` unchanged, entry for entry,
  pinned here as literals: the S8-certified buckets do not move.
* At 12288 the engine's rule (pinned against a verbatim copy for every dispatched row count up to 2 x 8 x 12288)
  returns the buckets 1..8192 exactly as at 8192 for rows up to 8 x 8192 + 7, and 12288 above; the table adds only
  ``EXPERT_TACTICS_ABOVE_8192[12288]`` and holds every bucket the rule returns; 16384 still has none, so the load
  check still refuses ``max_num_tokens`` 16384.
* GPU (sm107 only): the load check passes at 12288; every served dispatched row count 65544..98304 (multiples of 8) names the
  12288 entry, which the catalog entry's guard admits and the runner lists there; rows 8..65536 name the same
  tactic at 12288 as at 8192; the entry's output is bitwise the runner's own choice ``[-1, -1]`` at 65544 and
  98304 dispatched rows.
* ``cute_experts`` does not engage above 8192 tokens per rank: those rounds take the runner with the named tactic.

Every table here is the sm107 one (``for_call(..., sm=107)``): ``for_call`` defaults to the device's SM since the
sm103 table (GEN r13g), and sm103 has no entry above 8192 (its ctx role keeps its own tactics: the composition
excludes ``expert_tactics`` there).
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    cute_experts,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
    table,
)

_S8_CERTIFIED = {
    1: (8, 284),
    2: (8, 312),
    4: (8, 187),
    8: (8, 317),
    16: (8, 145),
    32: (32, 236),
    64: (16, 136),
    128: (128, 23),
    256: (128, 20),
    512: (128, 22),
    1024: (128, 11),
    2048: (128, 11),
    4096: (256, 7),
    8192: (256, 5),
}


def _call(tune_max_num_tokens: int) -> dict:
    return dict(
        num_experts=256,
        local_num_experts=32,
        local_expert_offset=0,
        intermediate_size=4096,
        tune_max_num_tokens=tune_max_num_tokens,
        use_dp=True,
        routing_method_type=0,
        act_type=0,
    )


def _verbatim_rule(x: int, tune_max_num_tokens: int, ep_size: int = 8) -> int:
    deflated = x // ep_size
    if deflated > 8192 and tune_max_num_tokens > 8192:
        return tune_max_num_tokens
    value = 1 << (deflated.bit_length() - 1) if deflated > 0 else 0
    return min(max(1, value), 8192)


def test_the_s8_table_is_unchanged():
    assert table.EXPERT_TACTICS == _S8_CERTIFIED
    assert set(table.EXPERT_TACTICS_ABOVE_8192) == {12288}
    for tm in (8192, 4096):
        assert table.ExpertTactics.for_call(_call(tm), sm=107).table == _S8_CERTIFIED


def test_the_rule_at_12288_is_the_engines():
    rule = table.bucket_rule(8, 12288, True)
    for x in range(1, 2 * 8 * 12288 + 1):
        assert rule(x) == _verbatim_rule(x, 12288), x
    rule8 = table.bucket_rule(8, 8192, True)
    for x in range(1, 8 * 8192 + 8):
        assert rule(x) == rule8(x), x
    assert rule(8 * 8192 + 8) == 12288 and rule(8 * 12288) == 12288 and rule(8 << 40) == 12288


def test_the_12288_table_adds_only_its_entry_and_holds_every_bucket():
    tactics = table.ExpertTactics.for_call(_call(12288), sm=107)
    assert tactics.table == {**_S8_CERTIFIED, 12288: table.EXPERT_TACTICS_ABOVE_8192[12288]}
    assert table.missing_buckets(tactics.rule, tactics.table, 8) == []
    for rows in (8 * 8193, 8 * 10000, 8 * 12288):
        assert tactics.tactic(rows) == table.EXPERT_TACTICS_ABOVE_8192[12288]
    assert tactics.tactic(8 * 8192) == _S8_CERTIFIED[8192]


def test_16384_is_still_refused():
    tactics = table.ExpertTactics.for_call(_call(16384), sm=107)
    assert tactics.table == _S8_CERTIFIED
    assert table.missing_buckets(tactics.rule, tactics.table, 8) == [16384]


def test_cute_experts_does_not_engage_above_8192_tokens_per_rank():
    assert cute_experts.MAX_TOKENS_PER_RANK == 8192
    assert cute_experts.k_forms(8192) is not None
    for tpr in (8193, 10000, 12287, 12288):
        assert cute_experts.k_forms(tpr) is None, tpr
    call = object.__new__(cute_experts.CuteExpertCall)
    call.ep_size = 8
    assert call.forms(8 * 8192) is not None
    for rows in (8 * 8193, 8 * 12288):
        assert call.forms(rows) is None, rows


# The sm107 table's config indices are the sm107 runner's: on another SM they index that runner's list, which the
# TRTLLM-Gen glue does not range-check (GB300 gates_r14g_a 1775045: two failures, then SIGSEGV in base and cand alike).
_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the sm107 table against the sm107 runner (sm103 has no entry above 8192)",
)


@_GPU
def test_the_load_check_passes_at_12288():
    tactics = table.ExpertTactics.for_call(_call(12288), sm=107)
    bad = table.check_table(_call(12288), 4096, 8, tactics)
    assert bad == [], "\n".join(bad)


@_GPU
def test_every_served_row_count_above_8192_per_rank_is_admitted(monkeypatch):
    from test_modeling_v2_dep8_expert_tactics import _DEP8_CALL, _is_valid_at

    pick = table.EXPERT_TACTICS_ABOVE_8192[12288]
    tactics = table.ExpertTactics.for_call(_call(12288), sm=107)
    runner = table._runner(_call(12288), 8).get_runner()
    monkeypatch.setitem(_DEP8_CALL, "tune_max_num_tokens", 12288)  # the guard's call at max_num_tokens 12288
    for rows in range(8 * 8193, 8 * 12288 + 1, 8):
        assert tactics.tactic(rows) == pick, rows
        _is_valid_at(rows, pick)  # raises outside the entry's domain
        assert list(pick) in [list(t) for t in runner.get_valid_configs(8, 4096, 4096, 32, rows)], rows
    t8 = table.ExpertTactics.for_call(_call(8192), sm=107)
    for rows in range(8, 8 * 8192 + 1, 8):
        assert tactics.tactic(rows) == t8.tactic(rows), rows


@_GPU
@pytest.mark.parametrize("rows", [8 * 8193, 8 * 12288])
def test_the_entry_is_bitwise_the_runners_own_choice(rows):
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        fp4_block_scale_moe_runner,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(rows)

    def fp8(*s):
        return torch.empty(*s, device=dev).uniform_(0.25, 1.0, generator=g).to(torch.float8_e4m3fn)

    def u8(*s):
        return torch.randint(0, 256, s, dtype=torch.uint8, device=dev, generator=g)

    w1, s1, w2, s2 = u8(32, 8192, 2048), fp8(32, 8192, 256), u8(32, 4096, 2048), fp8(32, 4096, 256)
    o1, o1g, o2 = (torch.full((32,), 0.01, device=dev) for _ in range(3))
    h, hs = u8(rows, 2048), fp8(rows * 256)
    ids = torch.multinomial(torch.full((rows, 256), 1 / 256, device=dev), 8, replacement=False, generator=g).to(torch.int32)
    w = torch.softmax(torch.randn(rows, 8, device=dev, generator=g), -1).to(torch.bfloat16)

    def run(tactic):
        out = fp4_block_scale_moe_runner(
            None, None, h, hs, w1, s1, None, None, None, None, w2, s2, None, o1, o1g, o2,
            256, 8, None, None, 4096, 0, 32, None, 0, False, 0,
            topk_weights=w, topk_ids=ids, output=None, tune_max_num_tokens=12288, use_dp=True, tactic=list(tactic),
        )
        g2, idx = out[0], out[2].to(torch.int64).flatten()
        gathered = torch.zeros(idx.numel(), g2.shape[-1], dtype=g2.dtype, device=dev)
        m = idx >= 0
        gathered[m] = g2[idx[m]]
        return gathered.view(torch.int16)

    assert torch.equal(run(table.EXPERT_TACTICS_ABOVE_8192[12288]), run((-1, -1)))
