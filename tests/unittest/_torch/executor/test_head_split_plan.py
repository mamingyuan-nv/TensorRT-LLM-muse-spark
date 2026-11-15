# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""head_split_plan: the per-step context head-split plan (HEAD_OFFLOAD.md section 9, A1-A8).

Every plan must pass the checks the model's sink applies at set_plan (rules 1-4): the kernel may run every split chunk's owner
call (the kernel runs per rank call, GEN r11), KV heads
move in aligned pairs, an owner's shares are disjoint and leave it >= 2 heads, helper != owner, at most one split chunk per
owner, every helper's receive bytes within the cap, and the digest equals the fields'. ``_check`` states them once; the
selection tests then pin the policy (owners above the mean with a chunk worth splitting, helpers by room, the head map, the
gain gate with the owner's FUSE ratio charged on its remaining work).
"""
import random
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.head_split_plan import (MIN_SPLIT_NEW_TOKENS, RATIO_SCALE, REQ_ID_MASK, HeadSplitPlan,
                                                            build_plan, chunk_pairs, global_layers_ms, kernel_efficiency,
                                                            owner_ratio, plan_digest, rank_row, splittable)

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
EMPTY_ROW = (-1, 0, 0, 0, 0, 0)   # rank_row's first six fields for a rank with no real chunk
CONSTS = (16, 768 * MIB, 1536 * MIB, 128 * MIB)   # _Policy()'s gathered constants
UNIT = (RATIO_SCALE, RATIO_SCALE, 0)   # rank_row's last fields: FUSE ratio 1.0, kept ratio 1.0, no kept count on another kernel


class _Policy:
    num_kv_heads = 16

    def __init__(self, rx_cap=768 * MIB, declines=(), stg_cap=1536 * MIB, o_cap=128 * MIB, ratios=None):
        self.rx_cap, self.stg_cap, self.o_cap = rx_cap, stg_cap, o_cap
        self.declines = set(declines)
        self.ratios = dict(ratios or {})

    def fuse_takes(self, q_lens, kv_lens, pure_context):
        assert isinstance(q_lens, tuple) and isinstance(kv_lens, tuple) and len(q_lens) == len(kv_lens)
        return pure_context and (q_lens, kv_lens) not in self.declines

    def fuse_ratio(self, q_lens, kv_lens):
        assert isinstance(q_lens, tuple) and isinstance(kv_lens, tuple) and len(q_lens) == len(kv_lens)
        assert (q_lens, kv_lens) not in self.declines, "asked only for a call the kernel may run"
        return self.ratios.get((q_lens, kv_lens), 1.0)

    def rx_bytes(self, new_len, prefix_len):
        return 256 * (prefix_len + new_len) + 1024 * new_len

    def share_kv_bytes(self, new_len, prefix_len):
        return 2 * -(-(prefix_len + new_len) // 32) * 4096

    def o_bytes(self, new_len):
        return -(-(new_len * 2048) // 4096) * 4096


def _full(r, policy):
    """A 6-field row (+ an optional 7th: the FUSE ratio in thousandths, and 8th / 9th: the kept ratio and kept-count mask)
    with the policy's constants inserted, as every rank's rank_row sends it."""
    tail = UNIT if len(r) <= 6 else (r[6],) + (tuple(r[7:9]) if len(r) > 8 else (RATIO_SCALE, 0))
    return tuple(r[:6]) + (policy.num_kv_heads, policy.rx_cap, policy.stg_cap, policy.o_cap) + tail


def _build(step, rows, policy, **kw):
    return build_plan(step, [_full(r, policy) for r in rows], policy, **kw)


def _row(req_id, n, d, tokens=None, extra_pairs=0, fuse_ok=1, ratio=1.0):
    return (req_id, n, d, fuse_ok, chunk_pairs(n, d) + extra_pairs, n if tokens is None else tokens,
            int(round(RATIO_SCALE * ratio)))


def _check(plan, rows, policy):
    """The sink's set_plan rules."""
    assert isinstance(plan, HeadSplitPlan)
    owners = [c.owner_rank for c in plan.chunks]
    assert len(owners) == len(set(owners)), "one split chunk per owner"
    by_owner = {c.owner_rank: c for c in plan.chunks}
    rx = {}
    for s in plan.shares:
        c = by_owner[s.owner_rank]
        assert s.req_id == c.req_id
        assert s.helper_rank != s.owner_rank
        assert s.num_kv_heads == 2 and s.first_kv_head % 2 == 0 and 0 <= s.first_kv_head < policy.num_kv_heads
        assert rows[c.owner_rank][3] == 1, "the owner's call is FUSE-taken"
        assert rows[c.owner_rank][:3] == (c.req_id, c.new_len, c.prefix_len)
        rx[s.helper_rank] = rx.get(s.helper_rank, 0) + policy.rx_bytes(c.new_len, c.prefix_len)
    for o in by_owner:
        heads = sorted(s.first_kv_head for s in plan.shares if s.owner_rank == o)
        sent = len(heads)
        assert 1 <= sent and policy.num_kv_heads - 2 * sent >= 2, "owner keeps >= 2 heads"
        # the shares are the top heads, so the owner keeps the contiguous heads 0 .. H - 2 * sent - 1
        assert heads == list(range(policy.num_kv_heads - 2 * sent, policy.num_kv_heads, 2))
        helpers = [s.helper_rank for s in plan.shares if s.owner_rank == o]
        assert len(helpers) == len(set(helpers)), "one share per helper per owner"
    assert all(v <= policy.rx_cap for v in rx.values())
    # no rank is both an owner and a helper (GEN r11's sink refuses it: 'owner also helper')
    assert not set(owners) & {s.helper_rank for s in plan.shares}
    assert list(plan.chunks) == sorted(plan.chunks, key=lambda c: (c.owner_rank, c.req_id))
    assert list(plan.shares) == sorted(plan.shares, key=lambda s: (s.owner_rank, s.req_id, s.first_kv_head))
    assert plan.digest == plan_digest(plan.step, plan.chunks, plan.shares)


# -- rank_row ----------------------------------------------------------------------------------------------------------------

def _req(rid, d, n, dummy=False):
    return SimpleNamespace(py_request_id=rid, context_current_position=d, context_chunk_size=n, is_dummy=dummy)


def test_rank_row_names_the_deepest_chunk_and_sums_every_chunk():
    reqs = [_req(7, 0, 4096), _req(9, 500_000, 2048), _req(1, 100, 8, dummy=True)]
    row = rank_row(reqs, _Policy(), True)
    assert row == (9, 2048, 500_000, 1, chunk_pairs(2048, 500_000) + chunk_pairs(4096, 0), 6144) + CONSTS + UNIT


def test_rank_row_carries_the_kernel_verdict_on_the_whole_call():
    # the call = every real chunk of the rank (dummies excluded), new lengths and prefix + new lengths, in batch order
    reqs = [_req(7, 0, 4096), _req(9, 500_000, 2048), _req(1, 100, 8, dummy=True)]
    call = ((4096, 2048), (4096, 502_048))
    assert rank_row(reqs, _Policy(), True)[3] == 1
    assert rank_row(reqs, _Policy(declines={call}), True)[3] == 0
    # declining only the deep chunk alone is not this call's verdict
    assert rank_row(reqs, _Policy(declines={((2048,), (502_048,))}), True)[3] == 1


def test_rank_row_breaks_pair_ties_by_depth_then_lower_request_id():
    # equal pairs (4 x (0 + 2) = 8 and 2 x (3 + 1) = 8): the deeper prefix wins; then equal chunks: the lower request id
    a, b = _req(5, 0, 4), _req(4, 3, 2)
    assert chunk_pairs(4, 0) == chunk_pairs(2, 3) == 8
    assert rank_row([a, b], _Policy(), True)[0] == 4
    assert rank_row([_req(8, 100, 64), _req(3, 100, 64)], _Policy(), True)[0] == 3


def test_a_rank_without_real_chunks_sends_the_empty_row():
    assert rank_row([], _Policy(), True) == EMPTY_ROW + CONSTS + UNIT
    assert rank_row([_req(1, 0, 8, dummy=True)], _Policy(), True) == EMPTY_ROW + CONSTS + UNIT


def test_rank_row_carries_the_whole_call_fuse_ratio_in_thousandths():
    reqs = [_req(7, 0, 4096), _req(9, 500_000, 2048)]
    call = ((4096, 2048), (4096, 502_048))
    assert rank_row(reqs, _Policy(ratios={call: 1.0434}), True)[10] == 1043
    assert rank_row(reqs, _Policy(ratios={call: 0.8}), True)[10] == 800
    # a call the kernel may not run is never asked (the policy asserts it) and reports 1.0
    assert rank_row(reqs, _Policy(declines={call}, ratios={call: 2.0}), True)[3:4] + rank_row(
        reqs, _Policy(declines={call}), True)[10:11] == (0, RATIO_SCALE)


def test_a_policy_without_a_fuse_ratio_reports_one():
    class _NoRatio(_Policy):
        fuse_ratio = None
    row = rank_row([_req(9, 500_000, 2048)], _NoRatio(), True)
    assert row[3] == 1 and row[10] == RATIO_SCALE


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -1.0, float("inf")])
def test_a_failing_or_absurd_fuse_ratio_reports_not_taken(bad):
    class _Bad(_Policy):
        def fuse_ratio(self, q_lens, kv_lens):
            return bad
    row = rank_row([_req(9, 500_000, 2048)], _Bad(), True)
    assert row[3] == 0 and row[10] == RATIO_SCALE

    class _Raising(_Policy):
        def fuse_ratio(self, q_lens, kv_lens):
            raise RuntimeError("boom")
    row = rank_row([_req(9, 500_000, 2048)], _Raising(), True)
    assert row[3] == 0 and row[10] == RATIO_SCALE


# -- build_plan ----------------------------------------------------------------------------------------------------------------

def _deep_step():
    """One rank with a 500 k-deep 2 k chunk, seven ranks with shallow 4 k chunks (the served shape the split targets)."""
    return [_row(100, 2048, 500_000)] + [_row(200 + r, 4096, 0) for r in range(1, 8)]


def test_one_deep_owner_ships_shares_to_the_lightest_ranks():
    rows, policy = _deep_step(), _Policy()
    plan = _build(3, rows, policy)
    _check(plan, rows, policy)
    assert plan.step == 3 and [c.owner_rank for c in plan.chunks] == [0]
    assert 1 <= len(plan.shares) <= 7
    # all helpers had the same room: the lower ranks first
    assert sorted(s.helper_rank for s in plan.shares) == list(range(1, 1 + len(plan.shares)))


def test_the_plan_is_identical_when_built_again_from_the_same_rows():
    rows, policy = _deep_step(), _Policy()
    assert _build(11, rows, policy) == _build(11, [tuple(r) for r in rows], policy)


def test_a_balanced_step_does_not_split():
    rows = [_row(r, 4096, 100_000) for r in range(8)]
    assert _build(1, rows, _Policy()) is None


def test_an_empty_step_does_not_split():
    assert _build(1, [EMPTY_ROW] * 8, _Policy()) is None


def test_a_chunk_the_kernel_declines_never_splits():
    rows = _deep_step()
    rows[0] = rows[0][:3] + (0,) + rows[0][4:]
    assert _build(1, rows, _Policy()) is None


def test_a_small_gain_is_below_the_gain_gate():
    # one share: the owner's global layers drop 114.9 -> 100.5 M pairs, the helper's rise 90.3 -> 104.7 M, i.e. ~4.3 ms
    rows = [_row(1, 4096, 26_000)] + [_row(2 + r, 4096, 20_000) for r in range(7)]
    fa, tokens = [r[4] for r in rows], [r[5] for r in rows]
    gain = global_layers_ms(fa, tokens) - global_layers_ms([fa[0] - fa[0] / 8, fa[1] + fa[0] / 8] + fa[2:], tokens)
    assert 0.0 < gain < 5.0
    assert _build(1, rows, _Policy()) is None
    plan = _build(1, rows, _Policy(), min_gain_ms=0.0)
    _check(plan, rows, _Policy())
    assert [(s.owner_rank, s.helper_rank, s.first_kv_head) for s in plan.shares] == [(0, 1, 14)]


def test_a_share_that_would_make_the_helper_the_slowest_rank_is_refused():
    # one share moves 12.3 M pairs onto a helper at 90.3 M: it ends above the owner's 98.5 M, so the step gets slower
    rows = [_row(1, 4096, 22_000)] + [_row(2 + r, 4096, 20_000) for r in range(7)]
    assert _build(1, rows, _Policy(), min_gain_ms=0.0) is None


def test_the_receive_cap_limits_each_helper():
    rows, base = _deep_step(), _Policy()
    one_share = base.rx_bytes(2048, 500_000)
    # each helper can take one such share: the same plan as uncapped (one share per helper per owner anyway)
    capped = _build(1, rows, _Policy(rx_cap=one_share))
    _check(capped, rows, _Policy(rx_cap=one_share))
    assert capped == _build(1, rows, base)
    # no helper can take one: no plan
    assert _build(1, rows, _Policy(rx_cap=one_share - 1)) is None


def test_two_owners_share_the_helpers_within_the_cap():
    rows = [_row(100, 2048, 600_000), _row(101, 2048, 450_000)] + [_row(200 + r, 4096, 0) for r in range(2, 8)]
    policy = _Policy(rx_cap=_Policy().rx_bytes(2048, 600_000) + _Policy().rx_bytes(2048, 450_000))
    plan = _build(1, rows, policy)
    _check(plan, rows, policy)
    assert [c.owner_rank for c in plan.chunks] == [0, 1]
    # the deeper owner chooses first
    first = [s for s in plan.shares if s.owner_rank == 0]
    assert first and all(s.helper_rank >= 2 for s in plan.shares)


def test_an_owner_never_ships_more_than_seven_shares():
    rows = [_row(1, 8192, 1_000_000)] + [EMPTY_ROW] * 7
    policy = _Policy(rx_cap=1 << 40, stg_cap=1 << 40)
    plan = _build(1, rows, policy)
    _check(plan, rows, policy)
    assert len(plan.shares) == 7 and min(s.first_kv_head for s in plan.shares) == 2


def test_only_the_deepest_chunk_of_a_multi_chunk_owner_splits():
    # the owner's FA includes a second chunk; the plan names only the deepest one
    rows = [_row(100, 2048, 500_000, tokens=6144, extra_pairs=chunk_pairs(4096, 0))] + \
        [_row(200 + r, 4096, 0) for r in range(1, 8)]
    plan = _build(1, rows, _Policy())
    _check(plan, rows, _Policy())
    assert plan.chunks[0].req_id == 100 and plan.chunks[0].new_len == 2048


@pytest.mark.parametrize("seed", range(40))
def test_random_steps_always_satisfy_the_sink_rules(seed):
    rng = random.Random(seed)
    rows = []
    for r in range(8):
        if rng.random() < 0.1:
            rows.append(EMPTY_ROW)
            continue
        n = rng.choice([256, 1024, 2048, 4096, 8192])
        d = rng.choice([0, 0, 10_000, 100_000, 300_000, 700_000])
        extra = rng.choice([0, 0, chunk_pairs(1024, 50_000)])
        rows.append(_row(1000 * seed + r, n, d, tokens=n + (1024 if extra else 0), extra_pairs=extra,
                         fuse_ok=int(rng.random() > 0.05), ratio=rng.choice([0.9, 1.0, 1.0, 1.04, 1.2])))
    policy = _Policy(rx_cap=rng.choice([64 * MIB, 256 * MIB, 768 * MIB]))
    plan = _build(seed, rows, policy)
    if plan is not None:
        _check(plan, rows, policy)
        for c in plan.chunks:
            assert rows[c.owner_rank][3] == 1
            assert 8 * rows[c.owner_rank][4] > sum(r[4] for r in rows), "owners are above the mean"
            assert c.new_len > MIN_SPLIT_NEW_TOKENS and c.prefix_len > 0, "owners split a chunk worth splitting"


def test_a_forward_that_is_not_pure_context_is_not_fuse_taken():
    assert rank_row([_req(9, 500_000, 2048)], _Policy(), False)[3] == 0


def test_a_failing_kernel_verdict_reports_not_taken_instead_of_raising():
    class _Raising(_Policy):
        def fuse_takes(self, q_lens, kv_lens, pure_context):
            raise RuntimeError("boom")
    assert rank_row([_req(9, 500_000, 2048)], _Raising(), True)[3] == 0


def test_request_ids_travel_masked_to_int64():
    big = (1 << 64) - 5
    rid = rank_row([_req(big, 500_000, 2048)], _Policy(), True)[0]
    assert rid == big & REQ_ID_MASK and 0 <= rid < (1 << 63)


def test_the_plan_uses_the_gathered_constants_not_the_local_policy():
    rows = _deep_step()
    one_share = _Policy().rx_bytes(2048, 500_000)
    # one rank's cap below one share: no helper can take a share (the smallest gathered cap rules)
    full = [_full(r, _Policy()) for r in rows]
    full[5] = full[5][:7] + (one_share - 1,) + full[5][8:]
    assert build_plan(1, full, _Policy()) is None
    # head counts that disagree: no plan
    mixed = [_full(r, _Policy()) for r in rows]
    mixed[3] = mixed[3][:6] + (8,) + mixed[3][7:]
    assert build_plan(1, mixed, _Policy()) is None
    # one rank's smaller staging cap rules every rank's plan
    small = [_full(r, _Policy()) for r in rows]
    small[2] = small[2][:8] + (_Policy().share_kv_bytes(2048, 500_000) * 2,) + small[2][9:]
    plan = build_plan(1, small, _Policy())
    assert plan is not None and len(plan.shares) == 2
    _check(plan, rows, _Policy())


def test_the_owner_staging_caps_bound_the_shares():
    rows = [_row(1, 8192, 1_000_000)] + [EMPTY_ROW] * 7
    big = _Policy(rx_cap=1 << 40)
    per = big.share_kv_bytes(8192, 1_000_000)   # 2 x 31,506 pages x 4 KiB = 258 MB: 6 fit in the 1.5 GiB staging
    assert (1536 * MIB) // per == 6 and len(_build(1, rows, big).shares) == 6
    assert len(_build(1, rows, _Policy(rx_cap=1 << 40, stg_cap=1 << 40)).shares) == 7
    assert len(_build(1, rows, _Policy(rx_cap=1 << 40, stg_cap=3 * per)).shares) == 3
    assert len(_build(1, rows, _Policy(rx_cap=1 << 40, o_cap=2 * big.o_bytes(8192))).shares) == 2


# -- (c) 11-11: short / fresh chunks never split; the owner's FUSE ratio is charged on its remaining work ---------------------

def test_splittable_needs_more_than_the_minimum_new_tokens_on_a_cached_prefix():
    assert MIN_SPLIT_NEW_TOKENS == 1024
    assert not splittable(1024, 500_000) and splittable(1025, 500_000)
    assert not splittable(8192, 0) and splittable(8192, 1)


def test_a_short_deepest_chunk_never_splits():
    rows = [_row(100, 1024, 500_000)] + [_row(200 + r, 256, 0) for r in range(1, 8)]
    assert _build(1, rows, _Policy(), min_gain_ms=0.0) is None
    rows[0] = _row(100, 1056, 500_000)
    plan = _build(1, rows, _Policy(), min_gain_ms=0.0)
    _check(plan, rows, _Policy())
    assert [c.owner_rank for c in plan.chunks] == [0]


def test_a_fresh_chunk_never_splits():
    # a fresh 8 k prompt on a rank whose neighbours are idle is above the mean, but FUSE at prefix 0 is >= 1.16x slower
    rows = [_row(100, 8192, 0)] + [EMPTY_ROW] * 7
    assert _build(1, rows, _Policy(), min_gain_ms=0.0) is None
    rows[0] = _row(100, 8192, 32)
    assert _build(1, rows, _Policy(), min_gain_ms=0.0) is not None


def test_a_short_owner_does_not_block_the_next_owner():
    # FA order: rank 0 (2 k on 500 k), rank 1 (1 k on 700 k: too short to split), rank 2 (2 k on 300 k)
    rows = [_row(100, 2048, 500_000), _row(101, 1024, 700_000), _row(102, 2048, 300_000)] + \
        [_row(200 + r, 256, 0) for r in range(3, 8)]
    assert rows[0][4] > rows[1][4] > rows[2][4] and 8 * rows[2][4] > sum(r[4] for r in rows)
    plan = _build(1, rows, _Policy(rx_cap=1 << 40))
    _check(plan, rows, _Policy(rx_cap=1 << 40))
    assert [c.owner_rank for c in plan.chunks] == [0, 2]
    # the short rank is neither an owner nor a helper (it is above the mean)
    assert all(s_.helper_rank != 1 for s_ in plan.shares)


def test_the_owner_fuse_ratio_is_charged_on_its_remaining_work():
    # the deep step's gain shrinks as the owner's ratio grows; the plan (who ships what) does not change with the ratio
    rows = _deep_step()
    fa, tokens = [r[4] for r in rows], [r[5] for r in rows]
    base = _build(1, rows, _Policy())
    _check(base, rows, _Policy())
    k = len(base.shares)
    share = chunk_pairs(2048, 500_000) / 8

    def gain(ratio):
        after = [float(f) for f in fa]
        after[0] = (fa[0] - k * share) * max(1.0, ratio)
        for s_ in base.shares:
            after[s_.helper_rank] += share / (kernel_efficiency(2, 2048) / kernel_efficiency(16, 2048))
        return global_layers_ms(fa, tokens) - global_layers_ms(after, tokens)

    assert gain(1.0) > 5.0
    # a ratio a little above 1 keeps the same plan
    rows_r = [_row(100, 2048, 500_000, ratio=1.03)] + rows[1:]
    assert _build(1, rows_r, _Policy()) == base
    # a ratio below 1 is not credited: the same plan as 1.0, and no plan exactly where 1.0 has none
    rows_f = [_row(100, 2048, 500_000, ratio=0.7)] + rows[1:]
    assert _build(1, rows_f, _Policy()) == base
    # a ratio that eats the gain: no plan (the gate is applied to the charged owner)
    big = next(r for r in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0) if gain(r) < 5.0)
    rows_b = [_row(100, 2048, 500_000, ratio=big)] + rows[1:]
    assert _build(1, rows_b, _Policy()) is None
    assert _build(1, rows_b, _Policy(), min_gain_ms=gain(big) - 0.01) == base


def test_a_multi_chunk_owner_with_a_ratio_above_one_splits_its_deepest_chunk_only():
    rows = [_row(100, 2048, 500_000, tokens=6144, extra_pairs=chunk_pairs(4096, 60_000), ratio=1.04)] + \
        [_row(200 + r, 4096, 0) for r in range(1, 8)]
    plan = _build(1, rows, _Policy())
    _check(plan, rows, _Policy())
    assert [(c.owner_rank, c.req_id, c.new_len, c.prefix_len) for c in plan.chunks] == [(0, 100, 2048, 500_000)]



# -- the owner's charge keyed by its kept-head count (r25c, main 11-14: A+ runs MI only on certified kept counts) ---------------

ALL_BUT_14 = sum(1 << (k // 2) for k in (2, 4, 6, 8, 10, 12))


def _row_k(req_id, n, d, ratio, kept_ratio=1.0, mask=0, **kw):
    return _row(req_id, n, d, ratio=ratio, **kw) + (int(round(RATIO_SCALE * kept_ratio)), mask)


def test_owner_ratio_follows_the_kept_count():
    row = (1, 2048, 500_000, 1, 1, 2048) + CONSTS + (1500, 1000, ALL_BUT_14)
    assert owner_ratio(row, 14) == 1.5
    assert all(owner_ratio(row, k) == 1.0 for k in (2, 4, 6, 8, 10, 12))
    assert owner_ratio(row[:12] + (0,), 12) == 1.5   # no mask: FUSE for every K


def test_rows_of_another_build_are_refused_loudly(monkeypatch):
    """Every rank must run the same build: the gathered rows of the 11-field format (before the kept-count charge), or of
    mixed widths, give no plan and one ERROR line instead of being read with the wrong layout."""
    from tensorrt_llm._torch.pyexecutor import head_split_plan as hsp

    errors = []
    monkeypatch.setattr(hsp.logger, "error", lambda msg, *a, **k: errors.append(msg))
    monkeypatch.setattr(hsp, "_ROW_WIDTH_LOGGED", False)
    rows = [_full(r, _Policy()) for r in _deep_step()]
    assert len(rows[0]) == len(hsp.ROW_FIELDS) == 13 and build_plan(1, rows, _Policy()) is not None
    assert build_plan(1, [r[:11] for r in rows], _Policy()) is None
    assert build_plan(2, [rows[0][:11]] + rows[1:], _Policy()) is None
    assert len(errors) == 1 and "every attention-DP rank must run the same build" in errors[0] and "[11]" in errors[0]


def test_rank_row_carries_the_kept_ratio_and_mask():
    class _Kept(_Policy):
        def kept_ratio(self, q_lens, kv_lens):
            assert (q_lens, kv_lens) not in self.declines, "asked only for a call the kernel may run"
            return 1.0, ALL_BUT_14

    reqs = [_req(9, 500_000, 2048)]
    call = ((2048,), (502_048,))
    assert rank_row(reqs, _Kept(ratios={call: 1.2}), True)[10:] == (1200, 1000, ALL_BUT_14)
    assert rank_row(reqs, _Kept(declines={call}), True)[3:4] + rank_row(reqs, _Kept(declines={call}), True)[10:] == (0,) + UNIT
    assert rank_row(reqs, _Policy(), True)[10:] == UNIT   # a policy without kept_ratio: FUSE for every K

    class _BadMask(_Policy):
        def kept_ratio(self, q_lens, kv_lens):
            return 1.0, -1
    row = rank_row(reqs, _BadMask(), True)
    assert row[3] == 0 and row[10:] == UNIT


def _gain(rows, plan, ratio):
    """The deep step's gate gain with the owner (rank 0) charged ``ratio`` on its remaining work."""
    fa, tokens = [r[4] for r in rows], [r[5] for r in rows]
    k = len(plan.shares)
    share = chunk_pairs(2048, 500_000) / 8
    after = [float(f) for f in fa]
    after[0] = (fa[0] - k * share) * max(1.0, ratio)
    for s_ in plan.shares:
        after[s_.helper_rank] += share / (kernel_efficiency(2, 2048) / kernel_efficiency(16, 2048))
    return global_layers_ms(fa, tokens) - global_layers_ms(after, tokens)


def test_a_one_share_owner_keeping_14_is_charged_the_fuse_ratio_and_a_kept_count_on_mi_is_not():
    """O staging for one share only: the owner keeps 14 KV heads. Its FUSE ratio large enough to eat the gain: with the
    mask naming K = 2 .. 12 only (A+'s certified forms) the owner is charged FUSE -> no plan; were 14 on the other kernel,
    the same rows give the plan. Several shares (K <= 12) under the same mask: charged the kept ratio 1.0 -> the plan."""
    one = _Policy(o_cap=_Policy().o_bytes(2048))
    rows1 = _deep_step()
    base1 = _build(1, rows1, one)
    _check(base1, rows1, one)
    assert len(base1.shares) == 1 and base1.shares[0].first_kv_head == 14
    big = next(r for r in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 20.0) if _gain(rows1, base1, r) < 5.0)
    k14 = [_row_k(100, 2048, 500_000, ratio=big, mask=ALL_BUT_14)] + rows1[1:]
    assert _build(1, k14, one) is None
    k14_on_mi = [_row_k(100, 2048, 500_000, ratio=big, mask=ALL_BUT_14 | (1 << 7))] + rows1[1:]
    assert _build(1, k14_on_mi, one) == base1

    many = _Policy()
    base = _build(1, _deep_step(), many)
    kept = 16 - 2 * len(base.shares)
    assert 2 <= kept <= 12
    big = next(r for r in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 20.0) if _gain(_deep_step(), base, r) < 5.0)
    on_mi = [_row_k(100, 2048, 500_000, ratio=big, mask=ALL_BUT_14)] + _deep_step()[1:]
    assert _build(1, on_mi, many) == base
    on_fuse = [_row_k(100, 2048, 500_000, ratio=big, mask=0)] + _deep_step()[1:]
    assert _build(1, on_fuse, many) is None


#: build_plan's digests (None: no plan) on _random_rows(seed), seeds 0 .. 299, computed with 9447a1e's head_split_plan
#: (before the kept-count charge; rows of 11 fields). With no kept count on another kernel (mask 0) every plan must be
#: unchanged, whatever the kept ratio says.
GOLDEN_9447A1E = [None, 1955754241, None, None, 3049802970, None, 3956049161, 531832118, 4090092181, 2901491111, None,
    3737253494, 951050658, 1144793046, 1240795805, 2739170670, None, 2510072428, 1780873332, 4065709284, None,
    2783377929, 2922512911, 3760139080, None, 2565390007, 2981581877, 2142590971, None, 1860371975, 127564144,
    908456439, None, 1323688533, 2010667095, 3906730418, 3029707791, None, 494618320, 1320673308, 1932631079, None,
    None, 4288247301, None, 3253894999, 2201250756, 3167987872, 1720104037, 2897879205, 1355382562, 611323085,
    1229403591, 1246464626, 2500888721, 4119581864, 3235934624, 1947142516, 3831868042, 2621128727, None, 179727003,
    1904178828, 1400313700, 3680204004, 1869499622, 1519210670, 831106486, 2781904531, None, 3964832545, 2469849958,
    696705373, 3767270706, 2516805425, 843143918, 1680851479, None, 3693912259, None, 1565144114, 785258494, None,
    2567929745, 4128749568, 1814992855, 3314037681, 2414612762, None, 1793328072, 74537029, 2631334302, 3082245044,
    71305698, 282908887, 667921409, 1844441884, None, 1203811798, 2315636327, None, 2154882236, 1922736950, 3716046799,
    None, 2979886293, 1291329746, 1032296949, 3349886096, 134934649, 2369415341, 3532797567, 3862928296, 324009129,
    1466466256, 3750209779, 2051975586, None, 3812811228, 2670853702, 996364816, 4163870533, None, 3910133584, None,
    3166356225, 2018979240, 32623007, 2208818456, 1921965366, 3382116331, 1798896193, 1972107681, 1508489958, None,
    643136534, 717170426, None, 548192720, 4021905364, 3782292226, 3190575191, 2352926530, 3547075523, 166339456,
    1042232697, 1955876400, None, 2164496130, 1456485134, 1726713308, 1201580491, 3608729831, 4257280815, 1637270103,
    3922702017, 1282411805, 3834021951, 2229102229, 2456924127, 2353915947, 1671541628, 711811858, 2219402657,
    1172061296, None, 3897884084, 3093420355, 2540618799, 243450364, 4195730785, 1134510079, 350885734, 25258865,
    1414490556, 648753046, 3863552858, 3164989572, 683656580, 3394873000, 3919180730, 3381529994, 126159883,
    4293830061, 1283063927, 2906022030, 3762670709, None, 1863048336, 108556873, 1705188609, 1295630528, 3431604320,
    3516350286, None, 2585536861, 2677827416, 981434914, 1221498153, 4199392088, None, None, None, None, 2632354737,
    None, 703240273, 2955446945, 3925799142, 1499075496, 653552482, 1717302296, 3783253070, None, 3911254371, None,
    854925637, 1478489697, 1267311453, 2544445074, 3659551718, 2051883588, 3579260183, 884376803, 2716441582,
    3246042249, 2013712644, 3589803930, 869535853, None, 1823699843, 392388983, None, None, 2942451482, 218841209,
    2041219152, 315426518, 251327955, None, 1153454046, 3985721979, 2906287429, 1700901943, None, 2742463996,
    2186191442, None, 1502615690, 956221180, 1901973602, 1889548946, None, 713265621, 787930341, 3369456738,
    2935365521, None, 3701522496, 481432064, 1131238373, 2148077487, 3738627911, 436140201, 2090588546, 1285236328,
    1703773741, None, 771768845, 529503061, 3832894701, 436348399, 834072056, 525140958, None, 2308730179, None, None,
    69280252, None, 4288556041, 879425794, 2384282004, 1176980619, 1291876003, 3853980370, None, 645819376, 2624915082,
    4178728413, None, 1037896296, 716939914, 3956006698, 3645526470, 3361596054, 3750535966, 3039532360, None,
    3072950630]


def _random_rows(seed):
    rng = random.Random(seed)
    rows = []
    for r in range(8):
        if rng.random() < 0.25:
            rows.append((-1, 0, 0, 0, 0, 0) + CONSTS + (1000,))
            continue
        n = rng.choice([512, 1024, 2048, 4096, 8000])
        d = rng.choice([0, rng.randrange(0, 700_000), rng.randrange(0, 700_000)])
        extra = rng.choice([0, 0, chunk_pairs(rng.choice([256, 4096]), rng.randrange(0, 50_000))])
        ok = 1 if rng.random() < 0.9 else 0
        ratio = rng.choice([1.0, 1.0, 0.8, 1.04, 1.16, 1.4, 2.5])
        rows.append((1000 + r, n, d, ok, chunk_pairs(n, d) + extra, n + rng.choice([0, 4096])) + CONSTS
                    + (int(round(1000 * ratio)),))
    return rows


def test_with_no_kept_count_on_another_kernel_every_plan_is_9447a1es():
    got = []
    for seed in range(300):
        rows = [r + (random.Random(seed * 31 + i).choice([500, 1000, 3000]), 0) for i, r in enumerate(_random_rows(seed))]
        plan = build_plan(seed + 1, rows, _Policy())
        got.append(None if plan is None else plan.digest)
    assert sum(g is not None for g in GOLDEN_9447A1E) == 245
    assert got == GOLDEN_9447A1E
