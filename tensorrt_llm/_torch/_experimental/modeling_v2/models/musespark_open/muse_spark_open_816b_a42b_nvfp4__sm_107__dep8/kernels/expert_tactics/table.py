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
  the EP size, then the largest power of two, capped at 8192) to the tactic rank 0 picked in a
  tuned autotuner cache for this geometry, every bucket 1..8192 (bucket 32 is ``[32, 236]``,
  pinned on every rank there by a 928-tactic sweep on real skewed routing).
* ``EXPERT_TACTICS_ABOVE_8192`` holds the bucket the rule returns above 8192 tokens per rank: the
  call's ``tune_max_num_tokens`` itself, when that exceeds 8192 (``max_num_tokens`` 12288 on the ctx
  role). A layer's table takes such an entry only when its rule's top bucket is that value, so at a
  ``max_num_tokens`` of at most 8192 the table is ``EXPERT_TACTICS`` unchanged.

The table is checked once, at load (``check_table``), on every rank, and the refusal is agreed:
it must hold every bucket the layer's rule can return (``missing_buckets``: 1, 2, 4, .. up to the
rule's top bucket, which is the call's ``tune_max_num_tokens`` when that exceeds 8192), and each
entry must be inside the catalog entry's declared domain (listed by the runner at the bucket's
profiled row count, and admitted by the entry's guard at the bucket's first and last dispatched
row count). So a served call always finds its bucket's tactic; there is no per-rank or agreed
autotuner fallback to fall into.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Tuple

#: (tuning bucket -> (tile, config)) of the Muse dep8 expert call (top-8, intermediate 4096,
#: 32 local experts, SwiGLU): rank 0's picks in a tuned autotuner cache of this geometry.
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

#: (top tuning bucket above 8192 -> (tile, config)): the bucket the rule returns for a call of more
#: than 8192 rows per rank when its ``tune_max_num_tokens`` exceeds 8192 (dispatched rows
#: 8 x 8193 .. 8 x 12288 at ``max_num_tokens`` 12288). The entry is the pair with the lowest mean
#: time over the bucket's served ends (65544 and 98304 dispatched rows, uniform / moderately /
#: strongly skewed routing) among the pairs the runner lists at 12288, 65544 and 98304 rows and that
#: are bitwise the runner's own choice ``[-1, -1]`` there: (256, 7), 2.6 % below the runner's own
#: choice (all 32 listed pairs are bitwise it). The autotuner's profile point (12288 rows) is a
#: bucket-1024 call under this rule; its fastest pair (128, 11) is 15.9 % slower at the served rows
#: (jobs/s8mnt/tune_12288.py; CTX_TAIL.md T-2, T-3).
EXPERT_TACTICS_ABOVE_8192: Dict[int, Tuple[int, int]] = {
    12288: (256, 7),
}


def bucket_rule(ep_size: int, tune_max_num_tokens: int, use_dp: bool) -> Callable[[int], int]:
    """The autotuner's bucket of a call's row count, read off the engine's own tuning spec for the
    expert runner (never re-derived here)."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    spec = FP4BlockScaleMoERunner.get_dynamic_tensor_specs(ep_size, tune_max_num_tokens, use_dp)[0]
    return spec.map_to_tuning_buckets


#: The environment value of the gen lever ``expert_tactic_rows``: ``<first>-<last>:<tile>,<config>`` spans of
#: dispatched rows, ``;``-separated (e.g. ``832-1016:128,23``).
ROW_OVERRIDES_ENV = "MUSESPARK_OPEN_DEP8_EXPERT_TACTIC_ROWS"

#: A named span: (first dispatched row, last dispatched row, (tile, config)).
RowOverride = Tuple[int, int, Tuple[int, int]]


def parse_row_overrides(text: str) -> Tuple[RowOverride, ...]:
    """``ROW_OVERRIDES_ENV``'s value as sorted spans.

    Raises:
        ValueError: a malformed span, first > last, first < 1, or overlapping spans.
    """
    spans = []
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            span, pair = part.split(":")
            first, last = (int(x) for x in span.split("-"))
            tile, config = (int(x) for x in pair.split(","))
        except ValueError:
            raise ValueError(f"expert_tactics {ROW_OVERRIDES_ENV}: {part!r} is not <first>-<last>:<tile>,<config>") from None
        if not 1 <= first <= last:
            raise ValueError(f"expert_tactics {ROW_OVERRIDES_ENV}: span {first}-{last} is empty or starts below 1")
        spans.append((first, last, (tile, config)))
    spans.sort()
    for (_, last, _), (first, _, _) in zip(spans, spans[1:]):
        if first <= last:
            raise ValueError(f"expert_tactics {ROW_OVERRIDES_ENV}: spans overlap at row {first}")
    return tuple(spans)


@dataclasses.dataclass(frozen=True)
class ExpertTactics:
    """One layer's table: its call's bucket rule and the tactic per bucket, and (gen lever
    ``expert_tactic_rows``, default none) named row spans whose tactic overrides their bucket's."""

    rule: Callable[[int], int]
    table: Dict[int, Tuple[int, int]]
    overrides: Tuple[RowOverride, ...] = ()

    @classmethod
    def for_call(cls, arguments: Dict[str, Any]) -> "ExpertTactics":
        """The table for a layer whose expert call takes ``arguments`` (``flat_moe.expert_arguments``)."""
        ep_size = arguments["num_experts"] // arguments["local_num_experts"]
        rule = bucket_rule(ep_size, arguments["tune_max_num_tokens"], arguments["use_dp"])
        table = dict(EXPERT_TACTICS)
        top = rule(ep_size << 40)  # the bucket every larger call falls into
        if top in EXPERT_TACTICS_ABOVE_8192:
            table[top] = EXPERT_TACTICS_ABOVE_8192[top]
        return cls(rule=rule, table=table)

    def tactic(self, rows: int) -> Tuple[int, int]:
        """The named tactic of a call with ``rows`` dispatched rows.

        Raises:
            KeyError: if the rule's bucket is not in the table (``check_table`` refuses such a
                table at load, so a served layer never gets here).
        """
        for first, last, tactic in self.overrides:
            if first <= rows <= last:
                return tactic
        bucket = self.rule(rows)
        if bucket not in self.table:
            raise KeyError(f"expert_tactics: no tactic for bucket {bucket} ({rows} dispatched rows)")
        return self.table[bucket]


def missing_buckets(rule: Callable[[int], int], buckets, ep_size: int) -> List[int]:
    """The buckets ``rule`` can return for some dispatched row count that ``buckets`` lacks.

    The rule deflates the rows by the EP size and takes the largest power of two, at least 1, up
    to its top bucket ``rule(ep_size << 40)`` (8192, or the call's ``tune_max_num_tokens`` when
    that is larger): so it returns 1, 2, 4, .. 8192 and the top bucket, and nothing else."""
    top = rule(ep_size << 40)
    reachable = {rule(ep_size * (1 << i)) for i in range(max(top, 1).bit_length())} | {rule(1), top}
    return sorted(reachable - set(buckets))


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


def check_row_overrides(
    arguments: Dict[str, Any], hidden_size: int, top_k: int, overrides: Tuple[RowOverride, ...], tiles: Tuple[int, ...]
) -> List[str]:
    """The named spans outside what the served call can take (empty: every span is servable).

    Every dispatched row count of a span that a dep8 step can produce (the multiples of the EP size in it) must
    have the span's pair LISTED by the runner at that count (stricter than ``check_table``'s certified unlisted
    spans: an override never relies on ``muse_dep8_dp_admits``), and the pair's tile must be one whose routing
    metadata the one-hop dispatch writes (``tiles``: ``a2a_stack.transport.TILES``).
    """
    a = arguments
    runner = _runner(arguments, top_k).get_runner()
    ep_size = a["num_experts"] // a["local_num_experts"]
    bad = []
    for first, last, tactic in overrides:
        if tactic[0] not in tiles:
            bad.append(f"rows {first}-{last}: tile {tactic[0]} is not one of the dispatch's tiles {list(tiles)}")
        start = -(-first // ep_size) * ep_size
        for rows in range(start, last + 1, ep_size):
            valid = runner.get_valid_configs(top_k, hidden_size, a["intermediate_size"], a["local_num_experts"], rows)
            if list(tactic) not in [list(v) for v in valid]:
                bad.append(f"rows {first}-{last}: {list(tactic)} is not listed by the runner at {rows} rows")
                break
    return bad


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

    bad = [
        f"bucket {bucket}: the layer's rule returns it (from {ep_size * bucket} dispatched rows) and the "
        "table names no tactic for it"
        for bucket in missing_buckets(tactics.rule, tactics.table, ep_size)
    ]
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

