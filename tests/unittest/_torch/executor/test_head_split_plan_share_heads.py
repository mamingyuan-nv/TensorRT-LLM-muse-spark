# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""head_split_plan with one KV head per share (TLLM_HEAD_SPLIT_SHARE_HEADS=1, planner id bit 3): the width in the planner id,
the shares' heads and the owners' kept counts, the kept-count mask read at bit K, the policy asked for one-head sizes, and the
planned global-layer time never above the two-head plan's on the same rows (pure, CPU)."""

import random

import pytest

from tensorrt_llm._torch.pyexecutor import head_split_plan as hsp

pytestmark = pytest.mark.cpu_only

H = 16
F = {name: i for i, name in enumerate(hsp.ROW_FIELDS)}


class _Policy:
    num_kv_heads, rx_cap, stg_cap, o_cap = H, 1 << 40, 1 << 40, 1 << 40

    def __init__(self):
        self.asked = set()

    def rx_bytes(self, n, d, heads=2):
        self.asked.add(heads)
        return heads * 1024

    def share_kv_bytes(self, n, d, heads=2):
        self.asked.add(heads)
        return heads * 1024

    def o_bytes(self, n, heads=2):
        self.asked.add(heads)
        return heads * 1024


def _row(n, d, tokens, planner, mask=0, kept=1000, rid=1):
    r = [0] * len(hsp.ROW_FIELDS)
    r[F["req_id"]], r[F["new_len"]], r[F["prefix_len"]] = (rid, n, d) if n else (-1, 0, 0)
    r[F["fuse_ok"]] = 1
    r[F["fa_pairs"]] = hsp.chunk_pairs(n, d) if n else 0
    r[F["tokens"]] = tokens
    r[F["num_kv_heads"]], r[F["rx_cap"]], r[F["stg_cap"]], r[F["o_cap"]] = H, 1 << 40, 1 << 40, 1 << 40
    r[F["fuse_ratio_milli"]], r[F["kept_ratio_milli"]], r[F["kept_mask_k"]] = 1000, kept, mask
    r[F["planner"]], r[F["push_path"]], r[F["row_layout"]] = planner, 32, hsp.ROW_LAYOUT_ID
    return r


def test_width_travels_in_the_planner_id():
    assert hsp.share_heads_from_env({}) == 2 and hsp.share_heads_from_env({hsp.SHARE_HEADS_ENV: "1"}) == 1
    with pytest.raises(ValueError):
        hsp.share_heads_from_env({hsp.SHARE_HEADS_ENV: "3"})
    pid = hsp.planner_from_env({hsp.SHARE_HEADS_ENV: "1", hsp.MULTI_ENV: "1"})
    assert pid & hsp.PLANNER_ONE_HEAD and pid & hsp.PLANNER_MULTI and hsp.share_heads_of(pid) == 1
    assert hsp.share_heads_of(hsp.planner_from_env({})) == 2 and pid in hsp.PLANNER_IDS


def test_one_head_shares_and_kept_counts():
    # a full-load step: every rank near 8,192 tokens, one prefix far deeper than the others
    pid = hsp.PLANNER_MULTI | hsp.PLANNER_ONE_HEAD
    rows = [_row(8192, 300_000, 8192, pid, rid=1), _row(8192, 120_000, 8192, pid, rid=2), _row(8192, 10_000, 8192, pid, rid=3),
            _row(8192, 60_000, 8192, pid, rid=4)]
    pol = _Policy()
    tr = {}
    plan = hsp.build_plan(1, rows, pol, trace=tr)
    assert plan is not None and pol.asked == {1, 2} and tr["share_heads"] == 1
    assert all(s.num_kv_heads == 1 for s in plan.shares)
    mine = sorted(s.first_kv_head for s in plan.shares if s.owner_rank == 0)
    assert mine == list(range(H - len(mine), H))   # the top heads, one each; the owner keeps 0 .. H - k - 1
    assert (H - len(mine)) % 2 == 1   # an odd kept count, which two-head shares cannot reach


def test_ratio_mask_is_read_at_bit_k():
    r = _row(4000, 50_000, 4000, 0, mask=(1 << 5) | (1 << 6), kept=2000)
    assert hsp.owner_ratio(r, 5) == 2.0 and hsp.owner_ratio(r, 6) == 2.0
    assert hsp.owner_ratio(r, 4) == 1.0 and hsp.owner_ratio(r, 7) == 1.0


def _objectives(shapes):
    out = {}
    for w, pid in ((2, hsp.PLANNER_MULTI), (1, hsp.PLANNER_MULTI | hsp.PLANNER_ONE_HEAD)):
        rows = [_row(n, d, n, pid, rid=r + 1) for r, (n, d) in enumerate(shapes)]
        tr = {}
        hsp.build_plan(1, rows, _Policy(), min_gain_ms=0.0, trace=tr)
        fa = [row[F["fa_pairs"]] for row in rows]
        out[w] = (tr.get("objective", hsp.global_layers_ms(fa, [row[F["tokens"]] for row in rows])), tr.get("share_heads", 0))
    return out


def test_allowing_one_head_never_raises_the_objective():
    rng = random.Random(7)
    for _ in range(300):
        shapes = [(n, rng.randint(1_000, 400_000) if n else 0) for n in (rng.choice([0, rng.randint(300, 8192)]) for _ in range(4))]
        if not any(n for n, _ in shapes):
            continue
        o = _objectives(shapes)
        assert o[1][0] <= o[2][0] + 1e-9


def test_full_load_steps_pick_one_head_shares_often():
    rng = random.Random(11)
    picked = total = 0
    gain = []
    for _ in range(200):   # full-load ctx steps: every rank near 8,192 tokens, prefixes of very different depth
        shapes = [(rng.randint(7000, 8192), rng.choice([rng.randint(2_000, 40_000), rng.randint(100_000, 500_000)]))
                  for _ in range(4)]
        o = _objectives(shapes)
        if o[2][1] == 0 and o[1][1] == 0:
            continue
        total += 1
        picked += o[1][1] == 1
        gain.append(o[2][0] - o[1][0])
    assert total > 50 and picked > total // 3, (picked, total)
    assert sum(gain) / len(gain) > 0


def test_one_head_shares_pay_the_fuse_ratio_where_the_sink_runs_another_kernel():
    pid = hsp.PLANNER_MULTI | hsp.PLANNER_ONE_HEAD
    shape = [(8192, 300_000), (8192, 120_000), (8192, 10_000), (8192, 60_000)]
    chosen = {}
    for mask, ratio in ((0, 1000), (1 << 8, 1300), (1 << 8, 3000)):
        rows = [_row(n, d, n, pid, mask=mask, kept=1000, rid=i + 1) for i, (n, d) in enumerate(shape)]
        for r in rows:
            r[F["fuse_ratio_milli"]] = ratio
        tr = {}
        hsp.build_plan(1, rows, _Policy(), min_gain_ms=0.0, trace=tr)
        chosen[(mask, ratio)] = (tr.get("share_heads"), tr.get("objective"))
    assert chosen[(0, 1000)][0] == 1               # FUSE everywhere: one-head shares win on this full-load step
    assert chosen[(1 << 8, 3000)][0] == 2          # a far faster kernel on the two-head helper form keeps two-head shares


def test_one_head_share_ratios_follow_the_measured_times():
    # MI one-head form over a two-head MI share (measured, spool): 0.605 at 8,192 new tokens, about 1 at or below 4,864,
    # 0.575 at 16,384 and beyond; FUSE one head over a two-head MI share: 0.72 at 4,096 / 8,192, 0.95 at 6,144
    assert hsp.one_head_share_ratios(8192)[0] == 0.605 and hsp.one_head_share_ratios(40000)[0] == 0.575
    assert 0.98 <= hsp.one_head_share_ratios(4096)[0] <= 0.99
    for n, fuse in ((4096, 0.713), (6144, 0.947), (8192, 0.718), (12288, 0.718)):
        assert abs(hsp.one_head_share_ratios(n)[1] - fuse) < 0.02 * fuse
    # FUSE's 32-row units fill one wave where MI's one-head form is capped by its pieces
    assert hsp.one_head_share_on_fuse(4096) and not hsp.one_head_share_on_fuse(8192) and not hsp.one_head_share_on_fuse(2048)


def test_mi_one_head_forms_price_one_head_shares_without_the_fuse_ratio():
    # the owner's 12,288-token chunk: MI's one-head form takes half a two-head share, so one-head shares pay off there
    # unless they are charged the owner's FUSE ratio (no odd bits: the sink would run them on FUSE)
    pid = hsp.PLANNER_MULTI | hsp.PLANNER_ONE_HEAD
    shape = [(12288, 300_000), (8192, 60_000), (4096, 10_000), (8192, 60_000)]
    even = sum(1 << k for k in (2, 4, 6, 8, 10, 12))
    odd = even | sum(1 << k for k in (1, 3, 5, 7, 9, 11))
    chosen = {}
    for mask in (even, odd):
        rows = [_row(n, d, n, pid, mask=mask, kept=1000, rid=i + 1) for i, (n, d) in enumerate(shape)]
        for r in rows:
            r[F["fuse_ratio_milli"]] = 3000
        tr = {}
        hsp.build_plan(1, rows, _Policy(), min_gain_ms=0.0, trace=tr)
        chosen[mask] = tr.get("share_heads")
    assert chosen[even] == 2 and chosen[odd] == 1


def test_own_cuts_switch_needs_one_head_shares():
    assert not hsp.one_head_own_cuts_from_env({})
    assert hsp.one_head_own_cuts_from_env({hsp.ONE_HEAD_OWN_CUTS_ENV: "1", hsp.SHARE_HEADS_ENV: "1"})
    with pytest.raises(ValueError):
        hsp.one_head_own_cuts_from_env({hsp.ONE_HEAD_OWN_CUTS_ENV: "1"})
    with pytest.raises(ValueError):
        hsp.one_head_own_cuts_from_env({hsp.ONE_HEAD_OWN_CUTS_ENV: "2", hsp.SHARE_HEADS_ENV: "1"})


def test_own_cuts_bit_charges_one_head_shares_their_own_plan():
    # bit 0 of the kept-count mask: one-head helper shares run their own split-KV plan, charged ONE_HEAD_OWN_CUTS_RATIO of a
    # two-head share instead of the two-head plan's first head (0.59 at 8,192 tokens); full-load steps then pick one-head
    # shares far more often
    assert hsp.one_head_share_ratios(8192, own_cuts=True)[0] == hsp.ONE_HEAD_OWN_CUTS_RATIO
    assert not hsp.one_head_share_on_fuse(4096, own_cuts=True)
    pid = hsp.PLANNER_MULTI | hsp.PLANNER_ONE_HEAD
    odd = sum(1 << k for k in range(1, 13))
    rng = random.Random(11)
    picked = {odd: 0, odd | hsp.OWN_CUTS_BIT: 0}
    for _ in range(150):
        shapes = [(rng.randint(7000, 8192), rng.choice([rng.randint(2_000, 40_000), rng.randint(100_000, 500_000)]))
                  for _ in range(4)]
        for mask in picked:
            rows = [_row(n, d, n, pid, mask=mask, kept=1000, rid=i + 1) for i, (n, d) in enumerate(shapes)]
            for r in rows:
                r[F["fuse_ratio_milli"]] = 1190
            tr = {}
            hsp.build_plan(1, rows, _Policy(), min_gain_ms=0.0, trace=tr)
            picked[mask] += tr.get("share_heads") == 1
    assert picked[odd | hsp.OWN_CUTS_BIT] > 3 * max(1, picked[odd]), picked
