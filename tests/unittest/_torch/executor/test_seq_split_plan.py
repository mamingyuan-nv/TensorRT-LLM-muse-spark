# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""seq_split_plan.build_plan: the context sequence split's per-step plan (pure; rows as head_split_plan.rank_row lays them out)."""

import pytest

from tensorrt_llm._torch.pyexecutor import seq_split_plan as ssp
from tensorrt_llm._torch.pyexecutor.head_split_plan import ROW_FIELDS

pytestmark = pytest.mark.cpu_only


def _row(tokens, req=-1, new_len=0, prefix_len=0):
    r = [0] * len(ROW_FIELDS)
    r[ssp.REQ], r[ssp.NEW_LEN], r[ssp.PREFIX_LEN], r[ssp.TOKENS] = req, new_len, prefix_len, tokens
    return r


def test_long_chunk_lends_to_every_idle_rank():
    rows = [_row(8192, 7, 8192, 100_000), _row(1024, 1, 1024), _row(1024, 2, 1024), _row(0)]
    p = ssp.build_plan(5, rows)
    assert p is not None and [(x.owner_rank, x.req_id, x.prefix_len, x.lent) for x in p.lends] == [(0, 7, 100_000, 5632)]
    # helpers by room: rank 3 (room 2,560) first, then ranks 1 and 2 (1,536 each); consecutive from the chunk's start
    assert [(s.helper_rank, s.offset, s.length) for s in p.segments] == [(3, 0, 2560), (1, 2560, 1536), (2, 4096, 1536)]
    assert p.planned_tokens == (2560, 2560, 2560, 2560)
    assert p.gain_ms == pytest.approx(20e-3 * (8192 - 2560) - 3.4e-3 * 5632 - 3.5)
    assert p.borrowed(1) == (p.segments[1],) and p.lend_of(0).lent == 5632 and p.lend_of(1) is None
    assert p.digest == ssp.build_plan(5, rows).digest  # deterministic: every rank gets the same plan
    assert p.digest != ssp.build_plan(6, rows).digest


def test_owner_keeps_the_tail_and_the_split_stays_in_its_chunk():
    # the owner's deepest chunk is only 3,000 new tokens of its 8,192 (several requests): lend at most 3,000 - 32
    rows = [_row(8192, 9, 3000, 5000), _row(0), _row(0), _row(0)]
    p = ssp.build_plan(1, rows)
    assert p is not None and p.lent == (3000 - 32) // 32 * 32 and p.lent < p.lends[0].new_len
    assert all(s.offset + s.length <= 3000 - 32 for s in p.segments)


def test_two_long_ranks_both_lend():
    rows = [_row(1000), _row(9000, 3, 9000, 1), _row(9000, 4, 9000, 2), _row(0)]
    p = ssp.build_plan(2, rows)  # mean 4,750: both long ranks lend 4,224 down to it
    assert p is not None and [x.owner_rank for x in p.lends] == [1, 2]
    assert all(s.helper_rank in (0, 3) for s in p.segments)
    assert max(p.planned_tokens) <= 4750 + 2 * ssp.ALIGN
    assert sum(p.planned_tokens) == sum([1000, 9000, 9000, 0])


def test_balanced_or_small_excess_or_no_gain_gives_no_plan():
    assert ssp.build_plan(1, [_row(4000, 1, 4000)] * 4) is None
    assert ssp.build_plan(1, [_row(3000, 1, 3000), _row(1500), _row(1500), _row(1500)]) is None  # excess 1,125 < 2,048
    assert ssp.build_plan(1, [_row(8192, 1, 8192)] + [_row(0)] * 3, min_excess=8000) is None
    assert ssp.build_plan(1, [_row(0)] * 4) is None
    assert ssp.build_plan(1, [_row(8192, -1, 0)] + [_row(0)] * 3) is None  # no chunk on the owner's row


def test_min_gain_override():
    rows = [_row(600, 1, 600, 50)] + [_row(0)] * 3  # mean 150: each helper takes 128 (aligned room), gain < 10 ms
    assert ssp.build_plan(1, rows, min_excess=64) is None
    p = ssp.build_plan(1, rows, min_excess=64, min_gain_ms=0.0)
    assert p is not None and p.lent == 3 * 128 and p.planned_tokens == (216, 128, 128, 128)
    assert ssp.min_gain_from_env({}) == ssp.MIN_GAIN_MS and ssp.min_gain_from_env({ssp.MIN_GAIN_ENV: "0"}) == 0.0


def test_env():
    assert not ssp.enabled({}) and ssp.enabled({ssp.ENV: "1"}) and not ssp.enabled({ssp.ENV: "0"})
    assert ssp.min_excess_from_env({}) == ssp.DEFAULT_MIN_EXCESS
    assert ssp.min_excess_from_env({ssp.MIN_EXCESS_ENV: "4096"}) == 4096
    with pytest.raises(ValueError):
        ssp.min_excess_from_env({ssp.MIN_EXCESS_ENV: "8"})
