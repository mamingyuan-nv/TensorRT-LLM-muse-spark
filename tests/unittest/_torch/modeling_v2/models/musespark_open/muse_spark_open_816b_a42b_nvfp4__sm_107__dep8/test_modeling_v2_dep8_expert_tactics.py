# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ``expert_tactics`` table and its bucket rule.

* The bucket rule the table is keyed by is the engine's own (``FP4BlockScaleMoERunner``'s
  ``map_to_tuning_buckets`` for the dep8 call: EP 8, ``tune_max_num_tokens`` 8192, attention DP),
  pinned against a verbatim copy of that rule for every dispatched row count 1..65,536.
* The table covers every bucket those rows reach (1..8192), so no dep8 step needs the agreed
  autotuner tactic; bucket 32 is ``[32, 236]``.
* Every entry is a valid configuration of the runner for the dep8 geometry at the row count the
  autotuner profiled its bucket with, and inside the catalog entry's declared domain at the first
  and last dispatched row count of its bucket (the check the load installer agrees over the ranks).
* Every dispatched row count a dep8 step can produce (multiples of 8 up to 8 x 8192) calls the
  catalog entry with a tactic its guard (``is_valid``) admits: listed by the runner at that count,
  or -- on exactly 7 / 16 / 31 / 64 counts of buckets 8 / 16 / 32 / 64 -- a pair of the entry's
  certified Muse dep8 attention-DP domain, the same pairs the table names.
* The table holds every bucket the rule can return (``missing_buckets``); at a
  ``tune_max_num_tokens`` above 8192 the rule's top bucket is missing, so the load check refuses.
* The flat chain hands the expert call the tactic of its bucket; a bucket outside the table raises.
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


def test_the_dispatched_row_ends_of_every_bucket():
    rule = table.bucket_rule(8, 8192, True)
    for bucket in table.EXPERT_TACTICS:
        first, last = table.dispatched_row_ends(bucket, 8, 8192)
        assert rule(first) == rule(last) == bucket, bucket
        assert first == 8 or rule(first - 8) != bucket
        assert bucket == 8192 or rule(last + 8) != bucket
    assert table.dispatched_row_ends(8, 8, 8192) == (64, 120)
    assert table.dispatched_row_ends(8192, 8, 8192) == (65536, 65536)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the runner's configuration table needs the GPU build")
def test_every_entry_is_inside_the_catalog_entrys_domain():
    tactics = table.ExpertTactics.for_call(_DEP8_CALL)
    bad = table.check_table(_DEP8_CALL, 4096, 8, tactics)
    assert bad == [], "\n".join(bad)
    wrong = table.ExpertTactics(rule=tactics.rule, table={32: (32, 99999)})
    assert table.check_table(_DEP8_CALL, 4096, 8, wrong)
    # Bucket 16's pair at bucket 8: listed at 8 rows or not, at 120 dispatched rows the runner does
    # not list it and the entry certifies only (8, 317) there.
    swapped = table.ExpertTactics(rule=tactics.rule, table={8: (8, 145)})
    assert any("120 dispatched rows is outside" in b for b in table.check_table(_DEP8_CALL, 4096, 8, swapped))


def _is_valid_at(rows: int, tactic) -> None:
    """The catalog entry's guard on the dep8 expert call of ``rows`` dispatched rows, as the
    chain makes it (``moe.run_experts``: pre-routed, unfinalized, the leaf's sizes). The guard
    reads shapes, contiguity and the scalar arguments only, so the tensors are meta tensors."""
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        fp4_block_scale_moe_runner,
    )

    meta = torch.device("meta")
    fp4_block_scale_moe_runner.is_valid(
        None,
        None,
        torch.empty(rows, 2048, dtype=torch.uint8, device=meta),
        torch.empty(rows * 256, dtype=torch.float8_e4m3fn, device=meta),
        torch.empty(32, 8192, 2048, dtype=torch.uint8, device=meta),
        torch.empty(32, 8192, 256, dtype=torch.float8_e4m3fn, device=meta),
        None,
        None,
        None,
        None,
        torch.empty(32, 4096, 2048, dtype=torch.uint8, device=meta),
        torch.empty(32, 4096, 256, dtype=torch.float8_e4m3fn, device=meta),
        None,
        torch.empty(32, device=meta),
        torch.empty(32, device=meta),
        torch.empty(32, device=meta),
        _DEP8_CALL["num_experts"],
        8,
        None,
        None,
        _DEP8_CALL["intermediate_size"],
        _DEP8_CALL["local_expert_offset"],
        _DEP8_CALL["local_num_experts"],
        None,
        _DEP8_CALL["routing_method_type"],
        False,
        _DEP8_CALL["act_type"],
        topk_weights=torch.empty(rows, 8, dtype=torch.bfloat16, device=meta),
        topk_ids=torch.empty(rows, 8, dtype=torch.int32, device=meta),
        output=None,
        tune_max_num_tokens=_DEP8_CALL["tune_max_num_tokens"],
        use_dp=_DEP8_CALL["use_dp"],
        tactic=tactic,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the runner's configuration table needs the GPU build")
def test_every_served_row_count_is_inside_the_catalog_entrys_domain():
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        MUSE_DEP8_DP_UNLISTED,
    )

    tactics = table.ExpertTactics.for_call(_DEP8_CALL)
    runner = table._runner(_DEP8_CALL, 8).get_runner()
    excepted = {}
    for rows in range(8, 8 * 8192 + 1, 8):
        tactic = tactics.tactic(rows)
        _is_valid_at(rows, tactic)  # raises outside the entry's domain
        listed = runner.get_valid_configs(8, 4096, 4096, 32, rows)
        if list(tactic) not in [list(t) for t in listed]:
            excepted.setdefault(tactics.rule(rows), []).append(rows)
    spans = {bucket: (first, last) for bucket, _, first, last in MUSE_DEP8_DP_UNLISTED}
    assert {b: len(r) for b, r in excepted.items()} == {8: 7, 16: 16, 32: 31, 64: 64}
    assert {b: (r[0], r[-1]) for b, r in excepted.items()} == spans
    assert {b: table.EXPERT_TACTICS[b] for b in spans} == {b: p for b, p, _, _ in MUSE_DEP8_DP_UNLISTED}


def test_the_chain_names_the_tactic_of_its_bucket(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        flat_moe,
    )

    seen = []
    monkeypatch.setattr(flat_moe, "expert_arguments", lambda backend: dict(_DEP8_CALL))
    monkeypatch.setattr(moe, "run_experts", lambda op, args, x, sf, ids, s, *, tactic: seen.append(tactic))
    m = object.__new__(moe.Dep8MoE)
    m.__dict__.update(
        experts=SimpleNamespace(backend=None),
        _d8_tactics=table.ExpertTactics(rule=lambda rows: rows // 8, table={32: (32, 236)}),
    )
    ids = torch.zeros(256, 8, dtype=torch.int32)
    m._d8_experts(torch.zeros(256, 1), torch.zeros(256, 1), ids, torch.zeros(256, 8))
    with pytest.raises(KeyError, match="no tactic for bucket 1"):
        m._d8_experts(torch.zeros(8, 1), torch.zeros(8, 1), ids[:8], torch.zeros(8, 8))
    m.__dict__["_d8_tactics"] = None
    m._d8_experts(torch.zeros(8, 1), torch.zeros(8, 1), ids[:8], torch.zeros(8, 8))
    assert seen == [(32, 236), None]


@pytest.mark.parametrize("tune_max_num_tokens, missing", [(8192, []), (4096, []), (16384, [16384])])
def test_a_table_without_a_bucket_the_rule_returns_is_refused(tune_max_num_tokens, missing):
    """N5: above 8192 tokens per rank the engine's rule returns ``tune_max_num_tokens`` itself, which
    the table does not hold: the load check lists it (and the installer refuses, agreed)."""
    rule = table.bucket_rule(8, tune_max_num_tokens, True)
    assert table.missing_buckets(rule, table.EXPERT_TACTICS, 8) == missing
    reached = {rule(x) for x in range(1, 8 * max(tune_max_num_tokens, 8192) * 2 + 1, 7)}
    assert sorted(reached - set(table.EXPERT_TACTICS)) == missing
    assert table.missing_buckets(rule, {b: t for b, t in table.EXPERT_TACTICS.items() if b != 64}, 8) == sorted(
        set(missing) | {64}
    )
