# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``expert_tactics``: the expert runner's kernel configuration named per tuning bucket.

The built-in leaf calls the autotuned ``trtllm::fp4_block_scale_moe_runner`` custom op, whose
tactic is whatever the autotuner's cache holds for the call's bucket on that rank -- and the
ranks' caches disagree (each tuned alone). The flat MoE chain instead names the tactic: the
catalog ``fp4_block_scale_moe_runner`` with ``tactic=`` calls the same C++ runner with exactly
that configuration, the same on every rank.

* ``EXPERT_TACTICS`` maps the autotuner's own bucket of the call (``bucket_rule``: the engine's
  ``map_to_tuning_buckets`` for this call -- under attention DP the dispatched rows divided by
  the EP size, then the largest power of two, capped at 8192) to the tactic rank 0 picked in the
  campaign's tuned cache for this geometry, every bucket 1..8192 (bucket 32 is ``[32, 236]``,
  pinned on every rank there by a 928-tactic sweep on real skewed routing).
* ``agreed_tactic`` (``tactic_agreement``) serves a bucket outside the table (none is reachable
  with ``max_num_tokens`` 8192 per rank): the autotuner's ``choose_one`` under this target's
  own op key with the stock ``DistributedTuningStrategy.BROADCAST``, so in the engine's tuning
  warm-up rank 0 profiles and broadcasts, and outside it every rank reads the same shared cache
  entry or the same fallback.

The table is checked against the catalog entry's declared domain once, at load
(``check_table``: listed by the runner at each bucket's profiled row count, and admitted by the
entry's guard at the bucket's first and last dispatched row count), on every rank, and the
refusal is agreed.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

#: (tuning bucket -> (tile, config)) of the Muse dep8 expert call (top-8, intermediate 4096,
#: 32 local experts, SwiGLU): rank 0's picks in the campaign's tuned autotuner cache.
EXPERT_TACTICS: Dict[int, Tuple[int, int]] = {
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

#: The autotuner op key of the agreed tactics: apart from the built-in custom op's per-rank
#: (INDEPENDENT) entries, in the cache's shared section.
AGREEMENT_OP = "musespark_dep8::fp4_expert_runner"


def bucket_rule(ep_size: int, tune_max_num_tokens: int, use_dp: bool) -> Callable[[int], int]:
    """The autotuner's bucket of a call's row count, read off the engine's own tuning spec for the
    expert runner (never re-derived here)."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    spec = FP4BlockScaleMoERunner.get_dynamic_tensor_specs(ep_size, tune_max_num_tokens, use_dp)[0]
    return spec.map_to_tuning_buckets


@dataclasses.dataclass(frozen=True)
class ExpertTactics:
    """One layer's table: its call's bucket rule and the tactic per bucket."""

    rule: Callable[[int], int]
    table: Dict[int, Tuple[int, int]]

    @classmethod
    def for_call(cls, arguments: Dict[str, Any]) -> "ExpertTactics":
        """The table for a layer whose expert call takes ``arguments`` (``flat_moe.expert_arguments``)."""
        ep_size = arguments["num_experts"] // arguments["local_num_experts"]
        rule = bucket_rule(ep_size, arguments["tune_max_num_tokens"], arguments["use_dp"])
        return cls(rule=rule, table=dict(EXPERT_TACTICS))

    def tactic(self, rows: int) -> Optional[Tuple[int, int]]:
        """The named tactic of a call with ``rows`` dispatched rows, or None outside the table."""
        return self.table.get(self.rule(rows))


def _runner(arguments: Dict[str, Any], top_k: int):
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    a = arguments
    return FP4BlockScaleMoERunner(
        a["num_experts"],
        top_k,
        None,
        None,
        a["intermediate_size"],
        a["local_expert_offset"],
        a["local_num_experts"],
        None,
        a["routing_method_type"],
        False,
        a["act_type"],
        tune_max_num_tokens=a["tune_max_num_tokens"],
        use_dp=a["use_dp"],
    )


def dispatched_row_ends(bucket: int, ep_size: int, top_bucket: int) -> Tuple[int, int]:
    """The first and the last dispatched row count of a tuning bucket under attention DP:
    ``ep_size x bucket`` .. ``ep_size x (2 bucket - 1)`` (the rule deflates the rows by the EP
    size, then takes the largest power of two). The rule's top bucket (``top_bucket``, 8192)
    takes every larger call too; a dep8 step's rows end at ``ep_size x`` 8192 (the per-rank
    ``max_num_tokens``), so its range is that one count."""
    last = ep_size * bucket if bucket == top_bucket else ep_size * (2 * bucket - 1)
    return ep_size * bucket, last


def check_table(arguments: Dict[str, Any], hidden_size: int, top_k: int, tactics: ExpertTactics) -> List[str]:
    """The table entries outside the catalog ``fp4_block_scale_moe_runner``'s declared domain for
    this layer's geometry, and buckets the rule does not produce (empty: every entry is inside).

    Each entry must be a configuration the runner lists at the row count the autotuner profiled
    its bucket with (the bucket value itself: the entry is the autotuner's pick there), and at
    the first and the last dispatched row count of its bucket (``dispatched_row_ends``) the
    entry's guard must admit it: listed by the runner at that count, or a pair of the entry's
    certified Muse dep8 attention-DP domain (``muse_dep8_dp_admits``). Under attention DP the
    runner's tile-selection heuristic leaves the pairs of buckets 8, 16, 32 and 64 out of its list
    at the upper rows of those buckets; the v1 serving ran them there through the autotuner
    cache, as this target does, and the entry certifies them on exactly those spans. The row
    counts between the two ends are checked by the target's test (one runner query each), not
    at load.
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        muse_dep8_dp_admits,
    )

    a = arguments
    runner = _runner(arguments, top_k).get_runner()
    ep_size = a["num_experts"] // a["local_num_experts"]
    top_bucket = tactics.rule(ep_size << 40)  # the bucket every larger call falls into

    def listed(tactic, rows: int) -> bool:
        valid = runner.get_valid_configs(top_k, hidden_size, a["intermediate_size"], a["local_num_experts"], rows)
        return list(tactic) in [list(v) for v in valid]

    bad = []
    for bucket, tactic in sorted(tactics.table.items()):
        if tactics.rule(ep_size * bucket) != bucket:
            bad.append(f"bucket {bucket}: {ep_size * bucket} rows map to bucket {tactics.rule(ep_size * bucket)}")
        if not listed(tactic, bucket):
            bad.append(f"bucket {bucket}: {list(tactic)} is not valid at {bucket} rows")
        for rows in sorted(set(dispatched_row_ends(bucket, ep_size, top_bucket))):
            if not (
                listed(tactic, rows)
                or muse_dep8_dp_admits(
                    tactic,
                    rows,
                    hidden=hidden_size,
                    num_experts=a["num_experts"],
                    top_k=top_k,
                    intermediate_size=a["intermediate_size"],
                    local_expert_offset=a["local_expert_offset"],
                    local_num_experts=a["local_num_experts"],
                    do_finalize=False,
                    act_type=a["act_type"],
                    use_dp=a["use_dp"],
                    pre_routed=True,
                )
            ):
                bad.append(
                    f"bucket {bucket}: {list(tactic)} at {rows} dispatched rows is outside the catalog "
                    "entry's domain (not listed by the runner, not a certified Muse dep8 pair)"
                )
    return bad


def agreed_tactic(arguments: Dict[str, Any], inputs: Sequence[Any], top_k: int) -> List[int]:
    """``tactic_agreement``: the tactic of a bucket outside the table, from the autotuner under this
    target's op key with the BROADCAST strategy.

    ``inputs`` are the runner's 18 tensors in its order (``FP4BlockScaleMoEInputs``), with the
    call's ``topk_weights`` / ``topk_ids``. As the custom op does, the tuner sees dummy top-k
    tensors it can regenerate per profiled shape (``prepare_dummy_topk_and_hook``).
    """
    from tensorrt_llm._torch.autotuner import AutoTuner, DistributedTuningStrategy
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import prepare_dummy_topk_and_hook

    a = arguments
    runner = _runner(arguments, top_k)
    routing_logits, topk_weights, topk_ids, config = prepare_dummy_topk_and_hook(
        routing_method_type=a["routing_method_type"],
        topk_weights=inputs[16],
        topk_ids=inputs[17],
        hidden_states=inputs[2],
        routing_logits=inputs[0],
        base_tuning_config=runner.tuning_config,
        top_k=top_k,
        num_experts=a["num_experts"],
        local_num_experts=a["local_num_experts"],
        n_group=None,
        topk_group=None,
        routed_scaling_factor=None,
        hidden_states_index=2,
        local_expert_offset=a["local_expert_offset"],
        use_dp=a["use_dp"],
    )
    config = dataclasses.replace(config, distributed_tuning_strategy=DistributedTuningStrategy.BROADCAST)
    tuner_inputs = [routing_logits] + list(inputs[1:16]) + [topk_weights, topk_ids]
    _, tactic = AutoTuner.get().choose_one(AGREEMENT_OP, [runner], config, tuner_inputs)
    return [-1, -1] if tactic == -1 else list(tactic)
