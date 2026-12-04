# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context head-split planner's owner-wait score (``TLLM_HEAD_SPLIT_PLANNER=search_path``, planner bit PLANNER_PATH): off unless
named; with it the search scores a state by ``path_layers_ms`` (an owner waits for its helpers' shares) instead of the per-rank
max of attention plus local work."""
import pytest

from tensorrt_llm._torch.pyexecutor import head_split_plan as hsp

pytestmark = pytest.mark.cpu_only

HEADS = 16


class _Policy:
    num_kv_heads = HEADS
    rx_cap, stg_cap, o_cap, push_path = 512 << 20, 1536 << 20, 128 << 20, 65664

    def share_kv_bytes(self, new_len, prefix_len):
        return 2 * 2 * 64 * (new_len + prefix_len)

    def rx_bytes(self, new_len, prefix_len):
        return self.share_kv_bytes(new_len, prefix_len) + new_len * 16 * 64 + 64

    def o_bytes(self, new_len):
        return new_len * 16 * 64 * 2


def _rows(chunks, planner):
    """One chunk (new, prefix) a rank; (0, 0) = no context work. FUSE ratio 1.09, MI kept ratio 1.0 on kept K 2..12 (the served
    sink's report)."""
    p = _Policy()
    return [(r + 1, n, d, 1, hsp.chunk_pairs(n, d) if n else 0, n, HEADS, p.rx_cap, p.stg_cap, p.o_cap, 1090, 1000, 126, planner,
             p.push_path, hsp.ROW_LAYOUT_ID) for r, (n, d) in enumerate(chunks)]


def _per_helper(plan):
    out = {}
    for s in plan.shares:
        out[s.helper_rank] = out.get(s.helper_rank, 0) + 1
    return out


# one deep 8 k chunk on rank 0, a short deep chunk on rank 1, two empty ranks (the re-ratio step shape; c570x iteration 12547)
ONE_OWNER = [(8192, 18336), (352, 119040), (0, 0), (0, 0)]
SERVED = hsp.PLANNER_SEARCH | hsp.PLANNER_MULTI


def test_planner_from_env():
    assert hsp.planner_from_env({}) == hsp.PLANNER_GREEDY
    assert hsp.planner_from_env({"TLLM_HEAD_SPLIT_PLANNER": "search"}) == hsp.PLANNER_SEARCH
    assert hsp.planner_from_env({"TLLM_HEAD_SPLIT_PLANNER": "search_path"}) == hsp.PLANNER_SEARCH | hsp.PLANNER_PATH
    assert hsp.planner_from_env({"TLLM_HEAD_SPLIT_PLANNER": "search_path", "TLLM_HEAD_SPLIT_MULTI": "1"}) == SERVED | hsp.PLANNER_PATH
    with pytest.raises(ValueError):
        hsp.planner_from_env({"TLLM_HEAD_SPLIT_PLANNER": "path"})


def test_path_score_without_shares_is_the_step_model():
    rows = _rows(ONE_OWNER, SERVED)
    fa = [r[4] for r in rows]
    tokens = [r[5] for r in rows]
    assert hsp.path_layers_ms({}, {}, fa, tokens, HEADS, rows) == pytest.approx(hsp.global_layers_ms(fa, tokens), rel=1e-12)


def test_the_served_planner_still_ships_every_share_it_may():
    plan = hsp.build_plan(3, _rows(ONE_OWNER, SERVED), _Policy())
    assert len(plan.shares) == HEADS // 2 - 1
    assert _per_helper(plan) == {1: 1, 2: 3, 3: 3}


def test_search_path_keeps_heads_the_owner_would_wait_for():
    rows = _rows(ONE_OWNER, SERVED | hsp.PLANNER_PATH)
    plan = hsp.build_plan(3, rows, _Policy())
    assert plan is not None and {c.owner_rank for c in plan.chunks} == {0}
    assert _per_helper(plan) == {1: 2, 2: 2, 3: 2}
    served = hsp.build_plan(3, _rows(ONE_OWNER, SERVED), _Policy())
    fa = [r[4] for r in rows]
    tokens = [r[5] for r in rows]
    info = {0: (rows[0][0], rows[0][1], rows[0][2], hsp.chunk_pairs(rows[0][1], rows[0][2]) / (HEADS // 2),
                hsp.kernel_efficiency(2, rows[0][1]) / hsp.kernel_efficiency(HEADS, rows[0][1]), 7, 7, 0)}
    state = lambda p: {0: [s.helper_rank for s in p.shares]}  # noqa: E731
    assert (hsp.path_layers_ms(state(plan), info, fa, tokens, HEADS, rows)
            < hsp.path_layers_ms(state(served), info, fa, tokens, HEADS, rows))


def test_search_path_is_deterministic_and_the_same_on_every_rank():
    rows = _rows([(8163, 77085), (2221, 80627), (1894, 73050), (1309, 78691)], SERVED | hsp.PLANNER_PATH)
    a = hsp.build_plan(9, rows, _Policy())
    b = hsp.build_plan(9, [tuple(r) for r in rows], _Policy())
    assert a is not None and a == b


def test_a_balanced_step_gets_no_plan():
    rows = _rows([(4096, 20000), (4096, 20000), (4096, 20000), (4096, 20000)], SERVED | hsp.PLANNER_PATH)
    assert hsp.build_plan(1, rows, _Policy()) is None


def test_ranks_with_another_planner_get_no_plan():
    rows = _rows(ONE_OWNER, SERVED | hsp.PLANNER_PATH)
    rows[2] = rows[2][:hsp.PLANNER] + (SERVED,) + rows[2][hsp.PLANNER + 1:]
    assert hsp.build_plan(1, rows, _Policy()) is None
