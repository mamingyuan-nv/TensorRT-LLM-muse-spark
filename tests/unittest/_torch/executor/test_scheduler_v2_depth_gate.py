# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mock unit tests for the default-off depth-aware first-chunk gate of KVCacheV2Scheduler (F1).

``TLLM_V2_CTX_DEPTH_GATE`` 1 skips, before prepare_context, a first context chunk that the
equal-cost cap would round to nothing at its reusable depth; 2 only verifies that prediction.
The decisions of every pass (which requests get which chunk) must equal the gate-off ones; only
the prepare / release pairs of the skipped attempts go away. No GPU required.
"""

import random
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only

CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value
GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value

GATE = "TLLM_V2_CTX_DEPTH_GATE"
OFFSET = "TLLM_V2_CTX_COST_KV_OFFSET"
THRESHOLD = "TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD"
BOUND = "TRTLLM_SCHED_MAX_STARTED_CTX"
SHARE = "TRTLLM_SCHED_STARTED_CTX_SHARE"
SPF = "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST"
DIAG = "TRTLLM_SCHED_ADMISSION_DIAG"
_ENVS = (
    GATE,
    OFFSET,
    THRESHOLD,
    "TLLM_V2_CTX_COST_PER_CHUNK_DEPTH_TOKENS",
    "TLLM_V2_CTX_COST_HOL_FLOOR_TOKENS",
    BOUND,
    SHARE,
    SPF,
    DIAG,
    "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL",
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES",
    "TRTLLM_SCHED_ADMISSION_DIAG_PASSES",
    "TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP",
    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN",
)
GLM = {OFFSET: "140000", THRESHOLD: "64000"}
# The served ctx line (sw450Ls): ECC 105000 / 66000, SPF, started bound 2 with share 0.25.
SERVED = {OFFSET: "105000", THRESHOLD: "66000", SPF: "1", BOUND: "2", SHARE: "0.25"}


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)

    def apply(values):
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    monkeypatch.apply = apply
    return monkeypatch


class Calls:
    def __init__(self):
        self.prepare = []
        self.free = []
        self.probe = []


def make_manager(reuse, calls=None):
    """*reuse* (read at call time) maps request id -> reusable prefix; probe and prepare agree."""
    calls = calls if calls is not None else Calls()
    active = {}
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = 1
    mgr.block_reuse_policy = BlockReusePolicy.PER_REQUEST
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = False
    mgr.enable_block_reuse = False
    mgr.num_extra_kv_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.can_evict = True
    mgr._has_cp_helix = False
    mgr.is_vswa = False
    mgr.reuse_match_backoff = 0
    mgr.has_cache_tier_below_gpu = True
    mgr.probe_first_new_block_key.side_effect = lambda req: None

    def probe(req):
        calls.probe.append(req.py_request_id)
        if req.py_request_id in active:
            return None
        return reuse.get(req.py_request_id, 0)

    mgr.probe_context_reuse.side_effect = probe
    mgr.prepare_context_cache.side_effect = lambda req, reuse_limit=None: 0
    mgr.mirror_admission_certainly_blocked.side_effect = lambda req: False
    mgr.admit_mirror.side_effect = lambda req: True
    mgr.has_pending_preemption.return_value = False

    class _Map(dict):
        def __contains__(self, rid):
            return rid in active

        def __getitem__(self, rid):
            entry = Mock()
            entry.is_active = active.get(rid, False)
            return entry

    mgr.kv_cache_map = _Map()

    def prepare_context(req, reuse_limit=None):
        calls.prepare.append(req.py_request_id)
        rid = req.py_request_id
        if rid not in active and req.is_first_context_chunk:
            req.context_current_position = max(req.context_current_position, reuse.get(rid, 0))
        active[rid] = True
        return True

    def free_resources(req):
        calls.free.append(req.py_request_id)
        active.pop(req.py_request_id, None)

    mgr.prepare_context.side_effect = prepare_context
    mgr.resize_context.side_effect = lambda req, n: True
    mgr.try_allocate_draft_context.side_effect = lambda req, n: True
    mgr.try_allocate_generation.side_effect = lambda req: True
    mgr.suspend_request.side_effect = lambda req: active.__setitem__(req.py_request_id, False)
    mgr.free_resources.side_effect = free_resources
    mgr.is_request_active.side_effect = lambda rid: active.get(rid, False)
    mgr.has_active_cache.side_effect = lambda req: active.get(req.py_request_id, False)
    return mgr, calls


class CtxRequest(Mock):
    @property
    def context_remaining_length(self):
        return self.prompt_len - self.context_current_position


def make_ctx_request(request_id, prompt_len, position=0, first=None):
    req = CtxRequest()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = CONTEXT_INIT
    req.prompt_len = prompt_len
    req.context_current_position = position
    req.py_connector_served_position = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.is_first_context_chunk = (position == 0) if first is None else first
    req.is_last_context_chunk = False
    req.context_chunk_size = 0
    req.lora_task_id = None
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_generation_to_complete_state = False
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_multimodal_data = None
    req.get_beam_width_by_iter.return_value = 1
    return req


def make_scheduler(mgr, max_num_tokens=8192, chunk_unit=64, policy=None):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(mgr),
    ):
        return KVCacheV2Scheduler(
            max_batch_size=1000,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(policy or ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, chunk_unit),
            enable_prefix_aware_scheduling=True,
            enable_recompute_pause=False,
        )


def ids(requests):
    return [r.py_request_id for r in requests]


def advance(out):
    for r in out.context_requests:
        r.context_current_position += r.context_chunk_size
        r.is_first_context_chunk = False
        if r.context_remaining_length == 0:
            r.state_value = GEN_IN_PROGRESS
            r.is_context_init_state = False


def three_requests():
    """GLM numbers: a started context spends the cost budget to 32,768,000; the deep follow-up
    turn (900k reused) then affords 31 tokens < one 64-token unit -> no chunk; the cold prompt
    behind it affords 234 -> 192 tokens. SPF order: 4,096 < 5,000 < 6,000 uncached."""
    started = make_ctx_request(0, 260_000 + 4096, position=260_000, first=False)
    deep = make_ctx_request(1, 905_000)
    cold = make_ctx_request(2, 6_000)
    return [started, deep, cold], {1: 900_000}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_off_by_default(self, env):
        env.apply(GLM)
        sched = make_scheduler(make_manager({})[0])
        assert sched._ctx_depth_gate == 0

    @pytest.mark.parametrize("mode", [1, 2])
    def test_on_with_equal_cost_chunking(self, env, mode):
        env.apply(dict(GLM, **{GATE: str(mode)}))
        assert make_scheduler(make_manager({})[0])._ctx_depth_gate == mode

    @pytest.mark.parametrize("value", ["3", "-1", "x"])
    def test_invalid_value_rejected(self, env, value):
        env.apply(dict(GLM, **{GATE: value}))
        with pytest.raises(ValueError, match=GATE):
            make_scheduler(make_manager({})[0])

    def test_inactive_without_equal_cost_chunking(self, env):
        env.apply({GATE: "1"})
        assert make_scheduler(make_manager({})[0])._ctx_depth_gate == 0

    def test_inactive_under_force_chunk(self, env):
        env.apply(dict(GLM, **{GATE: "1"}))
        sched = make_scheduler(make_manager({})[0], policy=ContextChunkingPolicy.FORCE_CHUNK)
        assert sched._ctx_depth_gate == 0

    @pytest.mark.parametrize(
        "attr, value",
        [("_spec_recompute_tail", 64), ("kv_connector_manager", object())],
    )
    def test_inactive_when_the_claim_is_not_the_probe(self, env, attr, value):
        env.apply(dict(GLM, **{GATE: "1"}))
        mgr, _ = make_manager({})
        setattr(mgr, attr, value)
        assert make_scheduler(mgr)._ctx_depth_gate == 0

    def test_inactive_with_joint_draft_reuse(self, env):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        env.apply(dict(GLM, **{GATE: "1"}))
        mgr, _ = make_manager({})
        mgr.enable_joint_kv_cache_reuse = True
        draft, _ = make_manager({})
        with patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
            new=type(mgr),
        ):
            sched = KVCacheV2Scheduler(
                max_batch_size=1000,
                max_num_tokens=8192,
                kv_cache_manager=mgr,
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
                ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
                draft_kv_cache_manager=draft,
                enable_prefix_aware_scheduling=True,
                enable_recompute_pause=False,
            )
        assert sched._ctx_depth_gate == 0

    def test_diag_suffix_only_with_the_gate(self, env):
        env.apply(dict(GLM, **{DIAG: "1"}))
        assert make_scheduler(make_manager({})[0])._admission_diag._depth_gate_suffix({}) == ""
        env.apply({GATE: "1"})
        sched = make_scheduler(make_manager({})[0])
        assert "depth-gated" in sched._admission_diag._depth_gate_suffix(sched._admission_diag._window)


# ---------------------------------------------------------------------------
# One pass
# ---------------------------------------------------------------------------


def run_once(env, values):
    env.apply(values)
    reqs, reuse = three_requests()
    mgr, calls = make_manager(reuse)
    sched = make_scheduler(mgr)
    out = sched.schedule_request(reqs, set())
    for name in values:
        env.delenv(name)
    return sched, out, calls, reqs


class TestOnePass:
    def test_gate_off_prepares_and_releases_the_hopeless_turn(self, env):
        _, out, calls, reqs = run_once(env, dict(GLM, **{SPF: "1"}))
        assert ids(out.context_requests) == [0, 2]
        assert [reqs[0].context_chunk_size, reqs[2].context_chunk_size] == [4096, 192]
        assert 1 in calls.prepare and 1 in calls.free
        assert reqs[1].context_current_position == 0  # rewound by the release

    def test_gate_skips_without_prepare_or_release(self, env):
        sched, out, calls, reqs = run_once(env, dict(GLM, **{SPF: "1", GATE: "1", DIAG: "1"}))
        assert ids(out.context_requests) == [0, 2]
        assert [reqs[0].context_chunk_size, reqs[2].context_chunk_size] == [4096, 192]
        assert 1 not in calls.prepare and 1 not in calls.free
        assert reqs[1].context_current_position == 0
        assert sched._ctx_depth_gate_stats["hopeless"] == 1
        window = sched._admission_diag._window
        assert window["depth_gated"] == 1
        assert window["attempts"] == 3  # the gated try still counts as an attempt
        assert window["gate_probe_calls"] == 1
        assert window["release_calls"] == 0

    def test_verify_mode_agrees_and_changes_nothing(self, env):
        sched, out, calls, reqs = run_once(env, dict(GLM, **{SPF: "1", GATE: "2"}))
        assert ids(out.context_requests) == [0, 2]
        assert 1 in calls.prepare and 1 in calls.free
        assert sched._ctx_depth_gate_stats["verify_agree"] == 1
        assert sched._ctx_depth_gate_stats["verify_false_skip"] == 0

    def test_no_memo_no_gate(self, env):
        """Without SPF or the started bound there is no memoized estimate: the full path runs."""
        sched, out, calls, _ = run_once(env, dict(GLM, **{GATE: "1"}))
        assert sched._ctx_depth_gate_stats["no_memo"] >= 1
        assert 1 in calls.prepare

    def test_stale_memo_is_rescued_by_the_fresh_probe(self, env):
        """The memo still says 900k reused but the prefix was evicted to 100k: the fresh probe
        affords a chunk, so the turn is prepared and scheduled exactly as with the gate off."""

        def run(values):
            env.apply(values)
            reqs, reuse = three_requests()
            mgr, calls = make_manager(reuse)
            sched = make_scheduler(mgr)
            sched._shortest_prefill_first._uncached_estimate[1] = 5_000  # probed at 900k
            reuse[1] = 100_000  # evicted since
            out = sched.schedule_request(reqs, set())
            for name in values:
                env.delenv(name)
            return sched, [(r.py_request_id, r.context_chunk_size) for r in out.context_requests], calls

        _, off, _ = run(dict(GLM, **{SPF: "1"}))
        sched, on, calls = run(dict(GLM, **{SPF: "1", GATE: "1"}))
        assert on == off and 1 in [rid for rid, _ in on]
        assert sched._ctx_depth_gate_stats["rescued"] == 1
        assert 1 in calls.prepare

    def test_backstop_when_the_memo_is_too_shallow(self, env):
        """The memo says 100k reused (affordable) but 900k is reusable now: no gate, the
        post-prepare round-down skips and releases as before."""
        env.apply(dict(GLM, **{SPF: "1", GATE: "1"}))
        reqs, reuse = three_requests()
        reqs[2] = make_ctx_request(2, 900_000)  # cold, ordered after the turn's 805k estimate
        mgr, calls = make_manager(reuse)
        sched = make_scheduler(mgr)
        sched._shortest_prefill_first._uncached_estimate[1] = 805_000
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 2]
        assert 1 in calls.prepare and 1 in calls.free
        assert sched._ctx_depth_gate_stats["memo_hopeless"] == 0

    def test_head_of_line_turn_is_never_gated(self, env):
        """The first context chunk of a pass gets the head-of-line floor at any depth."""
        env.apply(dict(GLM, **{SPF: "1", GATE: "1"}))
        mgr, calls = make_manager({1: 1_500_000})
        sched = make_scheduler(mgr)
        deep = make_ctx_request(1, 1_505_000)
        out = sched.schedule_request([deep], set())
        assert ids(out.context_requests) == [1] and deep.context_chunk_size == 2048
        assert sched._ctx_depth_gate_stats["memo_hopeless"] == 0


# ---------------------------------------------------------------------------
# Closed loop: identical decisions, fewer prepare / release pairs
# ---------------------------------------------------------------------------


def closed_loop(env, values, seed, passes=300, ranks_requests=48):
    """Deep follow-up turns, cold prompts and evictions between passes (driven by a separate
    RNG stream that does not depend on scheduling, so every mode sees the same evictions)."""
    env.apply(values)
    rng = random.Random(seed)
    evict_rng = random.Random(seed + 1000)
    reuse = {}
    reqs = []
    for i in range(ranks_requests):
        if i % 4 == 0:
            reqs.append(make_ctx_request(i, rng.randint(2_000, 60_000)))
        else:
            hit = rng.choice([30_000, 120_000, 250_000, 470_000, 700_000, 950_000])
            reuse[i] = hit
            reqs.append(make_ctx_request(i, hit + rng.randint(200, 9_000)))
    mgr, calls = make_manager(reuse)
    sched = make_scheduler(mgr, chunk_unit=32)
    active, pending = reqs[:24], reqs[24:]
    log = []
    for _ in range(passes):
        out = sched.schedule_request(list(active), set())
        log.append(
            [
                (r.py_request_id, r.context_current_position, r.context_chunk_size)
                for r in out.context_requests
            ]
        )
        advance(out)
        done = [r for r in active if r.state_value != CONTEXT_INIT]
        active = [r for r in active if r.state_value == CONTEXT_INIT]
        while done and pending:
            done.pop()
            active.append(pending.pop(0))
        # Evict part of some waiting turns' prefixes (same draws in every mode).
        for rid in sorted(reuse):
            if evict_rng.random() < 0.02:
                reuse[rid] = reuse[rid] // 2 // 32 * 32
        if not active:
            break
    for name in values:
        env.delenv(name)
    return log, calls, sched


class TestClosedLoop:
    @pytest.mark.parametrize("seed", [1, 2, 3, 4])
    @pytest.mark.parametrize("base", [SERVED, dict(GLM, **{SPF: "1"})])
    def test_decisions_identical_and_churn_removed(self, env, seed, base):
        off, off_calls, _ = closed_loop(env, base, seed)
        on, on_calls, on_sched = closed_loop(env, dict(base, **{GATE: "1"}), seed)
        ver, ver_calls, ver_sched = closed_loop(env, dict(base, **{GATE: "2"}), seed)
        assert on == off
        assert ver == off
        assert ver_sched._ctx_depth_gate_stats["verify_false_skip"] == 0
        assert ver_calls.prepare == off_calls.prepare
        gated = len(off_calls.prepare) - len(on_calls.prepare)
        assert gated >= 0
        assert len(off_calls.free) - len(on_calls.free) == gated

    def test_the_loop_exercises_the_gate(self, env):
        _, off_calls, _ = closed_loop(env, SERVED, 1)
        _, on_calls, on_sched = closed_loop(env, dict(SERVED, **{GATE: "1"}), 1)
        assert len(on_calls.prepare) < len(off_calls.prepare)
        assert len(on_calls.free) < len(off_calls.free)
