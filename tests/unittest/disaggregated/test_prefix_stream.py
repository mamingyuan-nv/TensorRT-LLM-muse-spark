# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prefix streaming (TRTLLM_PREFIX_STREAM): E2 offset masking, the E3 landing gate, the E4 release trigger and the
release itself on the native KV cache manager v2."""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation import prefix_stream as ps
from tensorrt_llm._torch.disaggregation.native.transfer import Sender
from tensorrt_llm._torch.disaggregation.resource.page import (
    AttentionLayerGroup,
    CacheKind,
    LayerGroup,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

TPB = 32


def _groups():
    """Full attention, sliding window, state: the three kinds a page table can hold."""
    full = AttentionLayerGroup(pool_group_idx=0, sliding_window_size=None)
    swa = AttentionLayerGroup(pool_group_idx=1, sliding_window_size=2048)
    state = LayerGroup(pool_group_idx=2, kind=CacheKind.STATE)
    return [full, swa, state]


def _req(prompt_len, k=None, rid=1):
    params = SimpleNamespace(prefix_stream_blocks=k)
    return SimpleNamespace(py_request_id=rid, prompt_len=prompt_len, py_disaggregated_params=params,
                           state="gen_init")


# ------------------------------------------------------------------------------------------------ E2, arithmetic
@pytest.mark.parametrize(
    "prompt_len,k,want",
    [
        (1000, 31, 31),  # P mod 32 = 8: the boundary block 31 holds prefix and new tokens and travels
        (1000, 40, 31),  # clamped: the block holding the last prompt token is never masked
        (1024, 32, 31),  # P mod 32 = 0: still clamped below the last prompt token's block
        (1000, 0, 0),  # k = 0: today's hand-off
        (1000, None, 0),
        (1, 5, 0),
    ],
)
def test_requested_blocks_clamps_to_last_prompt_block(prompt_len, k, want):
    assert ps.requested_blocks(_req(prompt_len, k), TPB) == want


def test_mask_touches_full_attention_only():
    groups = _groups()
    assert ps.full_attention_layer_groups(groups) == [0]
    assert ps.mask_full_attention([0, 64, 0], groups, 31 * TPB) == [31 * TPB, 64, 0]
    # a larger existing reuse count wins
    assert ps.mask_full_attention([40 * TPB, 0, 0], groups, 31 * TPB)[0] == 40 * TPB


def test_masked_table_pairs_only_blocks_past_k():
    """The receiver's positional table with the landed prefix masked: the sender's intersection moves blocks >= k
    of the full-attention group, the sliding-window group unchanged, and the byte count drops by exactly k blocks."""
    prompt_len, k = 1000, 31
    blocks = -(-prompt_len // TPB)
    groups = _groups()
    cached = ps.mask_full_attention([0, 0, 0], groups, k * TPB)
    gen_slots = np.arange(100, 100 + blocks, dtype=np.int64)
    gen_full = KvCacheTransceiverV2._positional_window(gen_slots, blocks, cached[0] // TPB)
    gen_swa = KvCacheTransceiverV2._positional_window(gen_slots, blocks, cached[1] // TPB)
    ctx_slots = np.arange(7, 7 + blocks, dtype=np.int64)
    assert ps.leading_holes(gen_full) == k and int((gen_full >= 0).sum()) == blocks - k
    assert ps.leading_holes(gen_swa) == 0
    src, dst = Sender._pair_ordinals(ctx_slots, gen_full)
    assert src.tolist() == ctx_slots[k:].tolist() and dst.tolist() == gen_slots[k:].tolist()
    src_w, _ = Sender._pair_ordinals(ctx_slots, gen_swa)
    assert src_w.size == blocks


def test_k_zero_table_is_unchanged():
    blocks = 32
    slots = np.arange(blocks, dtype=np.int64)
    groups = _groups()
    cached = ps.mask_full_attention([0, 0, 0], groups, 0)
    assert np.array_equal(KvCacheTransceiverV2._positional_window(slots, blocks, cached[0] // TPB), slots)


# --------------------------------------------------------------------------------------------- E4 trigger (sender)
def _info(tables):
    return SimpleNamespace(block_ids_per_layer_groups=[np.asarray(t, dtype=np.int64) for t in tables])


def _mapping(_info):
    return {(0, 0): (0, 0), (1, 0): (1, 0)}  # self lg -> peer lg, one pool each


def test_release_trigger_is_the_prefix_every_receiver_left_out():
    groups = _groups()
    n = 40
    swa = [-1] * 20 + list(range(20))  # a window group's stale blocks: never counted
    a = _info([[-1] * 31 + list(range(n - 31)), swa])
    b = _info([[-1] * 25 + list(range(n - 25)), swa])  # a TP peer that landed less
    assert ps.receivers_released_prefix([a], groups, _mapping) == 31
    assert ps.receivers_released_prefix([a, b], groups, _mapping) == 25
    full = _info([list(range(n)), swa])  # a peer that fell back to k = 0
    assert ps.receivers_released_prefix([a, full], groups, _mapping) == 0
    assert ps.receivers_released_prefix([], groups, _mapping) == 0


# ---------------------------------------------------------------------------------------------- E3, landing gate
class FakeLander:
    def __init__(self, outcome):
        self.outcome = outcome  # rid -> LandingState, or a callable(rid) -> LandingState
        self.started, self.cancelled = {}, []

    def start(self, rid, req, k, pages, fence):
        self.started[rid] = (k, pages, fence)

    def poll(self, rid):
        o = self.outcome[rid]
        return o() if callable(o) else o

    def cancel(self, rid):
        self.cancelled.append(rid)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _live(req):
    return req.state != "cancelled"


def test_gate_done_failed_timeout_dropped():
    clock = Clock()
    lander = FakeLander({
        1: ps.LandingState.DONE_STAGED,
        2: ps.LandingState.FAILED,
        3: ps.LandingState.PENDING,
        4: ps.LandingState.PENDING,
        5: ps.LandingState.DONE_REMOTE,
    })
    gate = ps.GenLandingGate(lander, deadline=0.2, clock=clock)
    reqs = {r: _req(1000, 31, rid=r) for r in range(1, 6)}
    for r, req in reqs.items():
        gate.admit(req, 31, {0: list(range(31))}, fence=f"fence{r}")
    reqs[4].state = "cancelled"
    ready, dropped = gate.advance(_live)
    got = {req.py_request_id: (k, fence) for req, k, fence in ready}
    assert got == {1: (31, "fence1"), 2: (0, "fence2"), 5: (31, "fence5")}
    # the FAILED landing (2) is cancelled too (a lander without reports_cancelled is quiesced when cancel returns)
    assert [r.py_request_id for r in dropped] == [4] and sorted(lander.cancelled) == [2, 4]
    assert 3 in gate
    clock.t = 0.1
    assert gate.advance(_live) == ([], [])  # still before its deadline: nothing, and no blocking
    clock.t = 0.25
    ready, _ = gate.advance(_live)
    assert [(r.py_request_id, k) for r, k, _ in ready] == [(3, 0)] and 3 in lander.cancelled
    assert not gate.entries
    st = gate.stats
    assert st.fell_back_failed == 1 and st.fell_back_timeout == 1 and st.dropped == 1
    assert st.landed == {"done_staged": 1, "done_remote": 1}



class PostingLander(FakeLander):
    """A lander that reports cancel completion: ``cancel`` never blocks, and after it ``poll`` says CANCELLED only once
    nothing it posted for the request is in flight (``inflight``: a posted write, such as a NIC read, that the test
    ends). ``start`` returns ``eta`` (a value, or a callable of the request id)."""

    reports_cancelled = True

    def __init__(self, outcome, eta=None):
        super().__init__(outcome)
        self.eta = eta
        self.inflight = set()

    def start(self, rid, req, k, pages, fence):
        super().start(rid, req, k, pages, fence)
        return self.eta(rid) if callable(self.eta) else self.eta

    def poll(self, rid):
        if rid in self.cancelled:
            return ps.LandingState.PENDING if rid in self.inflight else ps.LandingState.CANCELLED
        return super().poll(rid)


def _ids(ready):
    return [(req.py_request_id, k) for req, k, _ in ready]


def test_timeout_and_failed_publish_only_once_the_lander_quiesced():
    """Past the deadline, or FAILED, the landing is cancelled and the request stays held (unpublished, its pages
    neither freed nor written by the hand-off) until the lander reports CANCELLED; a cancel before anything was posted
    is CANCELLED at the next poll."""
    clock = Clock()
    lander = PostingLander({1: ps.LandingState.PENDING, 2: ps.LandingState.FAILED, 3: ps.LandingState.PENDING})
    gate = ps.GenLandingGate(lander, deadline=0.2, clock=clock)
    for r in (1, 2, 3):
        gate.admit(_req(1000, 31, rid=r), 31, {0: list(range(31))}, fence=None)
    lander.inflight |= {1, 2}  # 1 and 2 have a write in flight; 3 posted nothing
    clock.t = 0.25
    ready, dropped = gate.advance(_live)
    assert _ids(ready) == [(3, 0)] and dropped == []
    assert sorted(lander.cancelled) == [1, 2, 3] and gate.holds(1) and gate.holds(2) and gate.cancels_pending() == 2
    clock.t = 0.4
    assert gate.advance(_live) == ([], [])  # writes in flight: nothing published
    lander.inflight.discard(2)
    ready, _ = gate.advance(_live)
    assert _ids(ready) == [(2, 0)] and gate.holds(1)
    clock.t = 0.5
    lander.inflight.discard(1)
    ready, _ = gate.advance(_live)
    assert _ids(ready) == [(1, 0)] and not gate.entries
    st = gate.stats
    assert st.fell_back_timeout == 2 and st.fell_back_failed == 1 and sorted(lander.cancelled) == [1, 2, 3]
    assert st.quiesce_ms == pytest.approx([0.0, 150.0, 250.0])
    assert sorted(st.wait_ms_by) == ["failed", "timeout"] and st.landed == {}


def test_a_request_that_left_is_handed_back_only_once_the_lander_quiesced():
    """A request that left (or one the engine cancels: request_cancellation) is handed back as dropped, never
    published, and only once the lander reports CANCELLED; a drop after a timeout's cancel still drops it."""
    clock = Clock()
    lander = PostingLander({r: ps.LandingState.PENDING for r in (1, 2, 3)})
    gate = ps.GenLandingGate(lander, deadline=0.2, clock=clock)
    reqs = {r: _req(1000, 31, rid=r) for r in (1, 2, 3)}
    for r, req in reqs.items():
        gate.admit(req, 31, {0: []}, fence=None)
    lander.inflight |= {1, 3}
    reqs[1].state = reqs[2].state = "cancelled"
    ready, dropped = gate.advance(_live)
    assert ready == [] and [r.py_request_id for r in dropped] == [2] and gate.holds(1)
    clock.t = 0.25  # 3 times out with its write in flight, then leaves
    assert gate.advance(_live) == ([], []) and 3 in lander.cancelled
    gate.cancel(3, "dropped")
    lander.inflight.clear()
    ready, dropped = gate.advance(_live)
    assert ready == [] and sorted(r.py_request_id for r in dropped) == [1, 3] and not gate.entries
    assert sorted(lander.cancelled) == [1, 2, 3] and gate.stats.dropped == 3


def test_deadline_from_the_landers_eta():
    """The deadline is max(floor, 1.5 x ETA); the floor when start returns None."""
    clock = Clock()
    etas = {1: None, 2: 0.05, 3: 0.4}
    lander = PostingLander({r: ps.LandingState.PENDING for r in etas}, eta=etas.get)
    gate = ps.GenLandingGate(lander, deadline=0.2, clock=clock)
    for r in etas:
        gate.admit(_req(1000, 31, rid=r), 31, {0: []}, fence=None)
    assert gate.stats.deadline_ms == pytest.approx([200.0, 200.0, 600.0])
    clock.t = 0.25
    ready, _ = gate.advance(_live)
    assert sorted(_ids(ready)) == [(1, 0), (2, 0)] and gate.holds(3)
    clock.t = 0.61
    ready, _ = gate.advance(_live)
    assert _ids(ready) == [(3, 0)]
    assert gate.stats.landed_over_eta == []  # none landed


def test_landed_wait_against_the_eta():
    clock = Clock()
    lander = PostingLander({1: ps.LandingState.PENDING}, eta=0.1)
    gate = ps.GenLandingGate(lander, deadline=0.2, clock=clock)
    gate.admit(_req(1000, 31, rid=1), 31, {0: []}, fence=None)
    clock.t = 0.15
    lander.outcome[1] = ps.LandingState.DONE_REMOTE
    ready, _ = gate.advance(_live)
    assert _ids(ready) == [(1, 31)] and gate.stats.landed_over_eta == pytest.approx([1.5])


def _gen_coordinator(lander, clock):
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator

    tx_cancelled, published = [], []
    c = object.__new__(DisaggTransferCoordinator)
    c._transceiver = SimpleNamespace(
        kv_transfer_timeout_ms=None,
        cancel_request=lambda req: tx_cancelled.append(req.py_request_id) or True,
        abandon_unpublished_receive=lambda req: True,
        request_and_receive_async=lambda req: published.append(req.py_request_id))
    c._defer_unready_gen_receives = False
    c._unpublished_gen_receives = {}
    c._gen_only_fence_poll = False
    c._prefix_hold = None
    c._abandoned_cancelled_to_ctx = c._abandoned_notify_failed = 0
    c._timed_out_ctx_cancelled_ids, c._timed_out_gen_cancelled_ids = set(), set()
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
    c._prefix_gate = ps.GenLandingGate(lander, 0.2, clock)
    return c, tx_cancelled, published


def test_request_cancellation_keeps_the_pages_until_the_lander_quiesced():
    """The executor's cancel path (request_cancellation False = not yet safe to free) for a request the gate holds:
    its landing is cancelled, and only once CANCELLED is it dropped (the context peer told, nothing published) and
    the transceiver's cancel reports it safe to free."""
    from tensorrt_llm.bindings import LlmRequestState

    clock = Clock()
    lander = PostingLander({1: ps.LandingState.PENDING})
    c, tx_cancelled, published = _gen_coordinator(lander, clock)
    req = SimpleNamespace(py_request_id=1, state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
    c._prefix_gate.admit(req, 31, {0: []}, None)
    lander.inflight.add(1)
    assert c.request_cancellation(req) is False and lander.cancelled == [1]
    c._advance_prefix_landings()
    assert c.request_cancellation(req) is False and lander.cancelled == [1]  # still writing; one cancel
    lander.inflight.clear()
    c._advance_prefix_landings()
    assert not c._prefix_gate.holds(1) and c._abandoned_cancelled_to_ctx == 1 and published == []
    assert c.request_cancellation(req) is True and tx_cancelled == [1]


def test_a_free_that_skipped_the_gate_is_counted_and_never_published():
    from tensorrt_llm.bindings import LlmRequestState

    clock = Clock()
    lander = PostingLander({1: ps.LandingState.PENDING})
    c, _, published = _gen_coordinator(lander, clock)
    req = SimpleNamespace(py_request_id=1, state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
    c._prefix_gate.admit(req, 31, {0: []}, None)
    lander.inflight.add(1)
    c.forget_request(1)
    assert c._prefix_gate.stats.freed_while_held == 1 and lander.cancelled == [1]
    lander.inflight.clear()
    clock.t = 1.0
    c._advance_prefix_landings()
    assert published == [] and not c._prefix_gate.entries
    c.forget_request(2)  # a request the gate never held: nothing counted
    assert c._prefix_gate.stats.freed_while_held == 1

def test_lockstep_ranks_decide_independently_and_stay_consistent():
    """DEP (attention DP): each rank gates its own requests; TP: one request on every rank, each rank publishing its
    own table. The gate is rank-local and adds no collective, so every rank runs the same collective sequence
    whatever its landings do; a rank that falls back (k = 0) makes the sender's release trigger 0, never wrong."""
    collectives = []

    class Dist:
        def allgather(self, x):
            collectives.append(x)
            return [x]

    clocks = [Clock(), Clock()]
    landers = [FakeLander({7: ps.LandingState.DONE_STAGED}), FakeLander({7: ps.LandingState.PENDING})]
    gates = [ps.GenLandingGate(landers[i], 0.2, clocks[i]) for i in range(2)]
    req_on = [_req(1000, 31, rid=7), _req(1000, 31, rid=7)]
    for g, r in zip(gates, req_on):
        g.admit(r, 31, {0: list(range(31))}, None)
    out = [g.advance(_live)[0] for g in gates]
    assert [(r.py_request_id, k) for r, k, _ in out[0]] == [(7, 31)] and out[1] == []
    clocks[1].t = 1.0
    out1 = gates[1].advance(_live)[0]
    assert [(r.py_request_id, k) for r, k, _ in out1] == [(7, 0)]
    assert collectives == []  # the gate never synchronizes ranks
    blocks = -(-1000 // TPB)
    tables = []
    for k in (31, 0):
        cached = ps.mask_full_attention([0, 0, 0], _groups(), k * TPB)
        tables.append(_info([KvCacheTransceiverV2._positional_window(np.arange(blocks), blocks, cached[0] // TPB),
                             np.arange(blocks)]))
    assert ps.receivers_released_prefix(tables, _groups(), _mapping) == 0


def test_coordinator_publishes_with_landing_outcome():
    """The coordinator's gate integration: deferred and direct publication, k recorded on the request."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
    from tensorrt_llm.bindings import LlmRequestState

    published = []

    class Tx:
        kv_transfer_timeout_ms = None

        def request_and_receive_async(self, req):
            published.append((req.py_request_id, req.py_prefix_stream_k))

    for defer in (False, True):
        published.clear()
        c = object.__new__(DisaggTransferCoordinator)
        c._transceiver = Tx()
        c._defer_unready_gen_receives = defer
        c._unpublished_gen_receives = {}
        c._gen_only_fence_poll = False
        c._prefix_hold = None
        c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
        clock = Clock()
        c._prefix_gate = ps.GenLandingGate(
            FakeLander({1: ps.LandingState.DONE_STAGED, 2: ps.LandingState.PENDING}), 0.2, clock)
        reqs = []
        for rid in (1, 2):
            r = SimpleNamespace(py_request_id=rid, state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
            c._prefix_gate.admit(r, 31, {0: []}, None)
            reqs.append(r)
        c._advance_prefix_landings()
        assert published == [(1, 31)]
        clock.t = 1.0
        c._advance_prefix_landings()
        assert published == [(1, 31), (2, 0)], defer


def test_retry_asks_for_no_landing_and_tells_the_lander():
    """A request with retry_of (the router's retry after a failed landing) takes the whole prompt: requested_blocks is
    0 whatever prefix_stream_blocks says, the gate does not hold it, and the lander's optional on_retry hears of it at
    admission so an external pool attaches it to the first attempt's grant."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator

    retry = _req(1000, 31, rid=7)
    retry.py_disaggregated_params.retry_of = 7
    assert ps.requested_blocks(retry, TPB) == 0

    class RetryLander(FakeLander):
        def __init__(self):
            super().__init__({})
            self.retries = []

        def on_retry(self, rid, req):
            self.retries.append(rid)

    lander = RetryLander()
    c = object.__new__(DisaggTransferCoordinator)
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
    c._prefix_gate = ps.GenLandingGate(lander, 0.2, Clock())
    first = _req(1000, None, rid=3)
    assert c._gate_prefix_landings([retry, first], {}) == [retry, first]
    assert lander.retries == [7] and lander.started == {}


def test_release_verdict_is_timed_on_the_caller():
    """The prefill-end verdict query runs inline (the executor thread) and its time is recorded."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator

    asked = []

    class Verdict(ps.ReleaseVerdict):
        def release_ok(self, req, k):
            asked.append((req.py_request_id, k))
            return False

    old = ps.get_release_verdict()
    ps.set_release_verdict(Verdict())
    try:
        c = object.__new__(DisaggTransferCoordinator)
        c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
        c._prefix_hold = ps.HoldStats()
        c._ask_prefix_release_verdict(_req(1000, 31, rid=5))
        c._ask_prefix_release_verdict(_req(1000, None, rid=6))  # k = 0: not asked
    finally:
        ps.set_release_verdict(old)
    assert asked == [(5, 31)]
    assert len(c._prefix_hold.verdict_us) == 1 and c._prefix_hold.verdict_us[0] < ps.VERDICT_BUDGET_US
    assert "release verdict queries us n=1" in c._prefix_hold.summary()


# ------------------------------------------------------------------------------- E4': release at prefill end
class _Yes(ps.ReleaseVerdict):
    def release_ok(self, req, k):
        return True


def _released_req(rid, prompt_len=1000, k=31, released=True, gen_only=True):
    params = SimpleNamespace(prefix_stream_blocks=k, prefix_stream_released=released or None, retry_of=None)
    return SimpleNamespace(py_request_id=rid, prompt_len=prompt_len, py_disaggregated_params=params,
                           is_generation_only_request=gen_only, state="gen_init")


@pytest.fixture
def e4p(monkeypatch):
    """Prefix streaming on, release at prefill end on, a verdict that says yes."""
    ps._reset_for_tests(True)
    monkeypatch.setenv(ps.PREFILL_END_ENV, "1")
    old = ps.get_release_verdict()
    ps.set_release_verdict(_Yes())
    yield
    ps.set_release_verdict(old)
    ps._reset_for_tests(None)


def _ctx_coordinator():
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator

    released, noted = [], []
    c = object.__new__(DisaggTransferCoordinator)
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB,
                                          release_prefix_blocks=lambda req, k: released.append((req.py_request_id, k))
                                          or k)
    c._transceiver = SimpleNamespace(note_prefill_end_release=lambda req, k: noted.append((req.py_request_id, k)))
    c._prefix_hold = ps.HoldStats()
    c._prefix_released = set()
    return c, released, noted


def test_prefill_end_release_on_yes_marks_the_response(e4p):
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import attach_ctx_usage

    c, released, noted = _ctx_coordinator()
    req = _req(1000, 31, rid=5)
    req.py_prefix_prefill_end = 0.0
    c._ask_prefix_release_verdict(req)
    assert released == [(5, 31)] and noted == [(5, 31)] and req.py_prefix_stream_released == 31
    assert 5 in c._prefix_released and c._prefix_hold.prefill_end_releases == 1
    resp = SimpleNamespace(result=SimpleNamespace())
    req.py_disaggregated_params.ctx_usage = None
    attach_ctx_usage(req, resp)
    assert resp.result.prefix_stream_released == 31 and resp.result.prefix_stream_blocks == 31
    # a request whose response already left is never released at prefill end (its generation side would not know)
    late = _req(1000, 31, rid=6)
    late.py_prefix_ctx_responded = True
    c._ask_prefix_release_verdict(late)
    assert released == [(5, 31)] and not getattr(late, "py_prefix_stream_released", 0)



def test_k_travels_back_before_the_verdict_and_not_for_a_retry():
    """The context response carries k (prefix_stream_blocks) even when the response is created before the prefill-end
    verdict ran (the request's own k then); a retry asks for none."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import attach_ctx_usage

    ps._reset_for_tests(True)
    try:
        req = _req(1000, 40, rid=5)
        req.py_disaggregated_params.ctx_usage = None
        req.py_disaggregated_params.retry_of = None
        resp = SimpleNamespace(result=SimpleNamespace())
        attach_ctx_usage(req, resp)
        assert resp.result.prefix_stream_blocks == 40  # unclamped here; the generation side clamps it
        req.py_disaggregated_params.retry_of = 5
        resp = SimpleNamespace(result=SimpleNamespace())
        attach_ctx_usage(req, resp)
        assert not hasattr(resp.result, "prefix_stream_blocks")
    finally:
        ps._reset_for_tests(None)


class _Hooks:
    def __init__(self):
        self.released = []

    def on_prefix_released(self, req, k):
        self.released.append((req.py_request_id, k))


@pytest.fixture
def hooks(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import kv_hooks

    h = _Hooks()
    monkeypatch.setattr(kv_hooks, "_active", h)
    return h


def test_hook_hears_the_prefill_end_release(e4p, hooks):
    c, released, _ = _ctx_coordinator()
    req = _req(1000, 31, rid=5)
    c._ask_prefix_release_verdict(req)
    assert released == [(5, 31)] and hooks.released == [(5, 31)]


def test_debug_digest_before_the_prefill_end_release(e4p, monkeypatch, tmp_path):
    """TRTLLM_DISAGG_KV_DIGEST_DIR: the pages [0, k) are digested before they go (the last slice's digest no longer
    holds them), under the request's session id."""
    c, released, _ = _ctx_coordinator()
    order = []
    c._transceiver._write_kv_digest = lambda side, req, sid: order.append((side, sid, list(released)))
    req = _req(1000, 31, rid=5)
    req.py_disaggregated_params.disagg_request_id = 77
    c._ask_prefix_release_verdict(req)
    assert order == []  # off without the directory
    monkeypatch.setenv("TRTLLM_DISAGG_KV_DIGEST_DIR", str(tmp_path))
    req2 = _req(1000, 31, rid=6)
    req2.py_disaggregated_params.disagg_request_id = 78
    c._ask_prefix_release_verdict(req2)
    assert order == [("ctx_prefill_end", 78, [(5, 31)])]  # before req2's own release
    assert released == [(5, 31), (6, 31)]


def test_hook_hears_the_release_at_receive(hooks):
    """E4: the receivers left [0, k) out; the release then calls on_prefix_released(req, k) once."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
    from tensorrt_llm.bindings import LlmRequestState

    req = SimpleNamespace(py_request_id=7, request_id=7, py_disaggregated_params=None,
                          state=LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS)
    triggers = [[(7, 25)], [(7, 25)]]
    released = []
    c = object.__new__(DisaggTransferCoordinator)
    c._transceiver = SimpleNamespace(take_prefix_release_triggers=lambda: triggers.pop(0) if triggers else [])
    c._transfers = SimpleNamespace(requests_in_transfer=lambda: {7: req})
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB,
                                          release_prefix_blocks=lambda r, k: released.append((r.py_request_id, k)) or k)
    c._prefix_hold = ps.HoldStats()
    c._prefix_gate = None  # a context server
    c._prefix_triggers = {}
    c._prefix_released = set()
    c._release_landed_prefixes()
    c._release_landed_prefixes()  # the same trigger again: released once
    assert released == [(7, 25)] and hooks.released == [(7, 25)]


def test_hook_declared_only_with_prefix_streaming(monkeypatch):
    import importlib

    from tensorrt_llm._torch.pyexecutor import kv_hooks

    try:
        monkeypatch.setenv("TRTLLM_PREFIX_STREAM", "1")
        assert "on_prefix_released" in importlib.reload(kv_hooks).OPTIONAL_METHODS
        monkeypatch.setenv("TRTLLM_PREFIX_STREAM", "0")
        assert "on_prefix_released" not in importlib.reload(kv_hooks).OPTIONAL_METHODS
    finally:
        monkeypatch.delenv("TRTLLM_PREFIX_STREAM", raising=False)
        importlib.reload(kv_hooks)

def test_prefill_end_release_off_by_default(monkeypatch):
    ps._reset_for_tests(True)
    monkeypatch.delenv(ps.PREFILL_END_ENV, raising=False)
    old = ps.get_release_verdict()
    ps.set_release_verdict(_Yes())
    try:
        from tensorrt_llm._torch.disaggregation.orchestration.coordinator import attach_ctx_usage

        c, released, noted = _ctx_coordinator()
        req = _req(1000, 31, rid=5)
        c._ask_prefix_release_verdict(req)
        assert released == [] and noted == []
        resp = SimpleNamespace(result=SimpleNamespace())
        req.py_disaggregated_params.ctx_usage = None
        attach_ctx_usage(req, resp)
        assert not hasattr(resp.result, "prefix_stream_released")
        assert resp.result.prefix_stream_blocks == 31  # k still travels back: the generation side lands it
    finally:
        ps.set_release_verdict(old)
        ps._reset_for_tests(None)


def test_released_and_not_landed_leaves_the_prefix_out_and_fails_for_retry():
    """Rungs 1 and 2 publish with k as before; a released request whose landing failed (or ran past the deadline)
    still leaves [0, k) out of its receive (the context's request ends normally) and is flagged unlanded, which the
    transfer outcome turns into a failure for the router's retry (rung 3)."""
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
    from tensorrt_llm.bindings import LlmRequestState

    published = []

    class Tx:
        kv_transfer_timeout_ms = None

        def request_and_receive_async(self, req):
            published.append((req.py_request_id, req.py_prefix_stream_k,
                              getattr(req, "py_prefix_stream_unlanded", False)))

    c = object.__new__(DisaggTransferCoordinator)
    c._transceiver = Tx()
    c._defer_unready_gen_receives = False
    c._unpublished_gen_receives = {}
    c._gen_only_fence_poll = False
    c._prefix_hold = None
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
    outcomes = {1: ps.LandingState.DONE_STAGED, 2: ps.LandingState.DONE_REMOTE, 3: ps.LandingState.FAILED,
                4: ps.LandingState.FAILED}
    c._prefix_gate = ps.GenLandingGate(FakeLander(outcomes), 0.2, Clock())
    for rid in (1, 2, 3, 4):
        r = _released_req(rid, released=rid != 4)
        r.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        c._prefix_gate.admit(r, 31, {0: []}, None)
    c._advance_prefix_landings()
    assert sorted(published) == [(1, 31, False), (2, 31, False), (3, 31, True), (4, 0, False)]
    st = c._prefix_gate.stats
    assert st.landed == {"done_staged": 1, "done_remote": 1} and st.unlanded_after_release == 1


def test_no_lander_cannot_land_a_released_prefix():
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator

    c = object.__new__(DisaggTransferCoordinator)
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
    c._prefix_hold = ps.HoldStats()
    released, plain = _released_req(1), _released_req(2, released=False)
    c._mark_unlandable_releases([released, plain])
    assert released.py_prefix_stream_k == 31 and released.py_prefix_stream_unlanded
    assert not hasattr(plain, "py_prefix_stream_unlanded") and c._prefix_hold.unlanded_no_lander == 1


def test_transfer_errors_of_released_generation_requests_carry_the_retry_marker():
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
    from tensorrt_llm.disaggregated_params import PREFIX_STREAM_RETRY_MARKER

    failed = []
    c = object.__new__(DisaggTransferCoordinator)
    c._kv_cache_manager = SimpleNamespace(tokens_per_block=TPB)
    c._prefix_hold = ps.HoldStats()
    c._effects = SimpleNamespace(fail_requests=lambda msg, reqs, charge_budget: failed.append(
        (msg.startswith(PREFIX_STREAM_RETRY_MARKER), sorted(r.py_request_id for r in reqs))))
    reqs = [_released_req(1), _released_req(2, released=False), _released_req(3, gen_only=False)]
    c._fail_transfer_errors("Error in kv cache transfer", reqs)
    assert failed == [(True, [1]), (False, [2, 3])]
    failed.clear()
    c._prefix_hold = None  # prefix streaming off: one generic failure, as before
    c._fail_transfer_errors("Error in kv cache transfer", reqs)
    assert failed == [(False, [1, 2, 3])]


def test_verdict_from_the_environment(monkeypatch):
    ps._reset_for_tests(True)
    monkeypatch.setenv(ps.VERDICT_ENV, f"{__name__}:_Yes")
    try:
        assert isinstance(ps.get_release_verdict(), _Yes)
    finally:
        ps.set_release_verdict(ps.ReleaseVerdict())
        ps._reset_for_tests(None)


# --------------------------------------------------------------------- E4 release on the native KV cache manager v2
kv = pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")
torch = pytest.importorskip("torch")
KB = 1024


def _stats(m):
    s = m.get_storage_statistics()
    return {f: sum(int(getattr(x, f)) for x in s) for f in ("free", "evictable", "unavailable")}


@pytest.fixture
def native():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.zeros(1, device="cuda")
    layers = [
        kv.AttentionLayerConfig(layer_id=0, buffers=[kv.BufferConfig(role="key", size=KB),
                                                     kv.BufferConfig(role="value", size=KB)]),
        kv.AttentionLayerConfig(layer_id=1, buffers=[kv.BufferConfig(role="key", size=KB),
                                                     kv.BufferConfig(role="value", size=KB)],
                                sliding_window_size=2048),
    ]
    cfg = kv.KVCacheManagerConfig(tokens_per_block=TPB, cache_tiers=[kv.GpuCacheTierConfig(quota=8 << 20)],
                                  layers=layers, enable_stats=False)
    m = kv.KVCacheManager(cfg)
    stream = kv.CudaStream(torch.cuda.Stream().cuda_stream)
    yield m, cfg, stream
    while _OPEN:  # a failed assertion must not leave caches open at shutdown
        c = _OPEN.pop()
        if c.status.name != "CLOSED":
            c.close()
    m.shutdown()


def _manager_stub(m, cfg, caches):
    """What KVCacheManagerV2.release_prefix_blocks / full_attention_layer_group_ids read of the manager."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    stub = SimpleNamespace(impl=m, kv_cache_manager_py_config=cfg, kv_cache_map=caches)
    stub.full_attention_layer_group_ids = lambda: KVCacheManagerV2.full_attention_layer_group_ids(stub)
    return stub


_OPEN = []


def _open(m, stream, tokens):
    c = m.create_kv_cache(None, tokens)
    _OPEN.append(c)
    assert c.resume(stream)
    assert c.resize(len(tokens), len(tokens))
    return c


@pytest.mark.parametrize("prefix_len,new_len", [(1000, 200), (1024, 64)])
def test_release_prefix_blocks_native(native, prefix_len, new_len):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    m, cfg, stream = native
    base = _stats(m)
    tokens = list(range(5_000_000, 5_000_000 + prefix_len + new_len))
    a = _open(m, stream, tokens)
    req = SimpleNamespace(py_request_id=11, prompt_len=len(tokens), py_disaggregated_params=SimpleNamespace(
        prefix_stream_blocks=prefix_len // TPB))
    stub = _manager_stub(m, cfg, {11: a})
    full = KVCacheManagerV2.full_attention_layer_group_ids(stub)
    k = ps.requested_blocks(req, TPB)
    assert k == prefix_len // TPB
    swa = [lg for lg in range(2) if lg not in full]
    assert len(full) == 1 and len(swa) == 1
    swa_before = list(a.get_base_page_indices(swa[0]))
    full_before = list(a.get_base_page_indices(full[0]))
    live = _stats(m)
    n = KVCacheManagerV2.release_prefix_blocks(stub, req, k)
    after = _stats(m)
    assert n == k  # one page per block of the full-attention group, nothing of the window group
    assert after["unavailable"] == live["unavailable"] - k
    assert after["free"] - live["free"] == k  # uncommitted pages: free at once
    full_after = list(a.get_base_page_indices(full[0]))
    assert full_after[k:] == full_before[k:] and len(set(full_after[:k])) == 1
    assert list(a.get_base_page_indices(swa[0])) == swa_before
    assert KVCacheManagerV2.release_prefix_blocks(stub, req, 0) == 0
    a.close()
    assert _stats(m)["unavailable"] == base["unavailable"]


def test_release_prefix_blocks_shared_and_committed(native):
    """A committed prefix also held by another live request: releasing it on one request keeps the slots (the other
    request's share); after the other closes they are evictable, never lost."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    m, cfg, stream = native
    prefix = list(range(7_000_000, 7_000_000 + 31 * TPB))
    w = _open(m, stream, prefix)
    w.commit(prefix)
    w.stop_committing()
    w.close()
    a = _open(m, stream, prefix + list(range(8_000_000, 8_000_000 + 100)))
    b = _open(m, stream, prefix + list(range(9_000_000, 9_000_000 + 100)))
    assert int(a.num_committed_tokens) == len(prefix)
    req = SimpleNamespace(py_request_id=1)
    stub = _manager_stub(m, cfg, {1: a})
    live = _stats(m)
    assert KVCacheManagerV2.release_prefix_blocks(stub, req, 31) == 31
    assert _stats(m)["unavailable"] == live["unavailable"]
    b.close()
    s = _stats(m)
    assert s["evictable"] >= 31
    a.close()


def test_prefill_end_release_then_retry_hits_the_evictable_prefix(native):
    """E4' on the context: the committed prefix released at prefill end goes to evictable while the first attempt
    stays open (sending its tail). A retry of the same prompt under its own id arrives in that window: it matches
    the released prefix in the tree (no recompute of [0, k)), the two never share an id, and nothing leaks."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    m, cfg, stream = native
    base = _stats(m)
    k = 31
    prompt = list(range(10_000_000, 10_000_000 + k * TPB + 100))
    first = _open(m, stream, prompt)
    full_blocks = (len(prompt) // TPB) * TPB
    first.commit(prompt[:full_blocks])
    stub = _manager_stub(m, cfg, {1: first})
    live = _stats(m)
    assert KVCacheManagerV2.release_prefix_blocks(stub, SimpleNamespace(py_request_id=1), k) == k
    after = _stats(m)
    assert after["unavailable"] == live["unavailable"] - k and after["evictable"] - live["evictable"] >= k
    retry = m.create_kv_cache(None, prompt)  # the retry, while the first attempt is still open
    _OPEN.append(retry)
    assert retry.resume(stream)
    assert int(retry.num_committed_tokens) >= k * TPB
    first.close()
    retry.close()
    assert _stats(m)["unavailable"] == base["unavailable"]


def test_debug_digest_records_the_landed_prefix(tmp_path):
    """The generation side's digest line names the blocks it landed itself (prefix_k), so a comparison can tell the
    landed [0, k) from the received blocks; without a landing the line is as before."""
    import json

    from tensorrt_llm._torch.disaggregation.transceiver import _KvDigest

    d = _KvDigest(str(tmp_path), "inst", 0)
    d.write("gen", 7, [], None, rank=0, prefix_k=31)
    d.write("gen", 8, [], None, rank=0)
    rows = [json.loads(x) for x in open(tmp_path / "kv_digest_inst_0.jsonl")]
    assert rows[0]["prefix_k"] == 31 and "prefix_k" not in rows[1]
