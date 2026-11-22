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
"""kv_pool/ctx_side.py on CPU, over real arenas, the real mover and copy streams that run their copies only when an
event after them is waited for (dataplane_fakes.StreamOrderedCopies):

- a load's pages are the writer's bytes; every load is read back and checked against the writer's signature;
- I3, each with the ablation that must fail: `load_done` only after the copies that read the slots ran (else the
  directory's reuse of the slots races the copies and the pages get other bytes); a read-back task only after its
  copies ran (else the mover reads the check area before the copies wrote it); a check-area slice and a signing-ring
  range reused only after the mover answered for them (else a later copy overwrites what it still has to read);
- the send gate holds a request until its verdict and fails it on a bad one, with `lost`;
- a directory that does not answer, at lookup or at bind, never becomes "no hit" (I5); landing segments are
  waited for, bounded and counted;
- every page-freeing path before the hand-off gives back its read counts and pins and frees nothing (spec 2.7, M1);
- a hand-off after the release is void (I8).
xxhash is required (the signatures are xxh3_64)."""

__extra_import_path__ = ["."]

import ctypes
import time
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, LEASE, RING, WIN, World, chain, page_data, read_runs, xxh3  # noqa: E402
from dataplane_fakes import FakeClock, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

WINDOW = (6, 7, 8, 9)


@pytest.fixture
def world():
    w = World()
    yield w
    w.close()


def bind_and_load(w, rid, hashes, fa_blocks, window=(), *, page_base=0):
    """Look up, bind and load [0, fa_blocks) plus `window`'s pages into device pages page_base + block (FA) and
    page_base + 32 + block (window); returns (result, [(group, block, page index)])."""
    w.pool.lookup_ahead(rid, 1000 + rid, hashes)
    w.pump()
    assert w.pool.answer(rid) is not None
    w.pool.bind(rid, 0, fa_blocks, {WIN: list(window)} if window else {})
    w.pump()
    placed = [(FA, b, page_base + b) for b in range(fa_blocks)] + [(WIN, b, page_base + 32 + b) for b in window]
    result = w.pool.load(rid, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)
    return result, placed


def landed(w, data, placed):
    return [w.device.read(g, i) == data[(g, b)] for g, b, i in placed]


# ---------------------------------------------------------------------------------------------------------------
# a load: the writer's bytes, read back


def test_a_load_lands_the_writers_bytes_from_both_machines_and_is_read_back(world):
    w = world
    hashes, data = w.store_chain(1, 10, WINDOW, on_m1=(2, 3))
    answer = w.pool.lookup_ahead(1, 1001, hashes) or (w.pump(), w.pool.answer(1))[1]
    assert answer.fa_blocks == 10 and answer.window_blocks(WIN) == frozenset(WINDOW)
    result, placed = bind_and_load(w, 1, hashes, 10, WINDOW)
    assert result.ok and result.pages == 14 and result.readback_pages == 14
    assert all(landed(w, data, placed)) and w.violations() == []
    assert w.pool.verdict(1) == kc.Verdict(True, "read back")
    w.pump()
    copied = [f for f in w.directory.ops("load_done") if not f["final"]]
    assert len(copied) == 1 and copied[0]["bind"] == 1 and w.directory.held() == {}
    checks = [(op, f) for _h, op, f, _p in w.mover.results if op == "verified"]
    assert checks and all(f["ok"] for _op, f in checks) and sum(f["pages"] for _op, f in checks) == 14
    # every page read back came from where it was loaded, checked against its writer's signature
    assert w.pool.counts["readback_pages"] == 14 and w.pool.counts["lost"] == 0


@pytest.mark.parametrize("share,expected", [(1.0, 10), (0.5, 5), (0.0, 0)])
def test_the_read_back_share_picks_evenly_spaced_pages(share, expected):
    w = World(readback=share)
    try:
        hashes, data = w.store_chain(2, 10)
        result, placed = bind_and_load(w, 2, hashes, 10)
        assert result.ok and result.readback_pages == expected and all(landed(w, data, placed))
        assert w.pool.verdict(2).ok
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_load_done_goes_out_only_after_the_copies_reading_the_slots_ran(guarded, monkeypatch):
    """The directory reuses a slot once its read count is back (I3). `load_done` after the copies ran keeps that
    safe; sent at once (the ablation), the reuse writes into slots queued copies still read, and the pages get the
    next owner's bytes -- finite, wrong, caught here only by the read-back against the writer's signature."""
    w = World()
    try:
        hashes, data = w.store_chain(3, 8)

        def reuse(fields, keys):
            for key in keys:
                for g in w.directory.objects[key]["runs"]:
                    address = w.m0.address(g) if g.machine == "m0" else w.m1.address(g)
                    for st in w.streams:
                        st.host_write(address, g.count * GRAIN_BYTES)
                    ctypes.memmove(address, b"\x11" * (g.count * GRAIN_BYTES), g.count * GRAIN_BYTES)

        w.directory.on_load_done = reuse
        if not guarded:
            monkeypatch.setattr(kc.CtxPool, "_wait_copies", staticmethod(lambda copier, tickets: None))
        w.pool.lookup_ahead(3, None, hashes)
        w.pump()
        w.pool.bind(3, 0, 8, {})
        w.pump()
        placed = [(FA, b, b) for b in range(8)]
        w.pool.load(3, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)
        w.pump()  # load_done reaches the directory, which reuses the slots
        w.load_copier.drain()
        ok = all(landed(w, data, placed))
        if guarded:
            assert ok and w.violations() == [] and w.pool.verdict(3).ok
        else:
            assert w.violations() and not ok
            w.pump()
            assert not w.pool.verdict(3).ok and w.directory.lost  # the read-back caught the wrong bytes
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_a_read_back_is_checked_only_after_its_copies_ran(guarded, monkeypatch):
    """The mover reads the check area when it runs the task. Posted from `then` (every copy of the slice ran) it
    reads the loaded pages; posted at the submit (the ablation) it reads the check area before the copies wrote it."""
    w = World()
    try:
        hashes, data = w.store_chain(4, 8)
        if not guarded:
            submit = kc.CtxPool._submit

            def eager(self, copier, plan, *, source=None, then=None):
                ticket = submit(self, copier, plan, source=source)
                if then is not None:
                    then(ticket)
                return ticket

            monkeypatch.setattr(kc.CtxPool, "_submit", eager)
        result, placed = bind_and_load(w, 4, hashes, 8)
        assert result.ok and all(landed(w, data, placed))
        verdict = w.pool.verdict(4)
        if guarded:
            assert verdict.ok and w.violations() == []
        else:
            reads = [v for v in w.violations() if v[0] == "cpu read"]
            assert reads and not verdict.ok and "mismatch" in verdict.reason
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_a_check_slice_is_reused_only_after_the_mover_answered_for_it(guarded, monkeypatch):
    """One check slice of 8 pages, a 12-page load: the second slice of pages waits for the mover's answer on the
    first. Released at the post instead (the ablation), the second slice's copies overwrite the first before the
    (later) mover reads it: the first slice no longer matches its writers."""
    w = World(mover_delay_s=0.05, tunables=kc.CtxTunables(admit_wait_s=0.0, check_region_bytes=8 * GRAIN_BYTES))
    try:
        if not guarded:
            monkeypatch.setattr(kc.CtxPool, "_check_posted", lambda self, region: self.check.release(region))
            monkeypatch.setattr(kc.CtxPool, "_check_done", lambda self, region: None)
        hashes, data = w.store_chain(5, 12)
        result, placed = bind_and_load(w, 5, hashes, 12)
        w.mover.join()
        assert result.ok and all(landed(w, data, placed)) and w.pool.counts["readback_tasks"] == 2
        verdict = w.pool.verdict(5)
        assert verdict.ok if guarded else (not verdict.ok and "mismatch" in verdict.reason)
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# saves: copy-on-save into the arena, signed by the mover


def save_pass(w, rid, hashes, blocks, seed, group=FA, base=0):
    """One pass's saves of `blocks` (device pages base + block, written with `seed`'s bytes); returns their data."""
    data = {}
    for b in blocks:
        data[b] = page_data(group, seed * 100 + b)
        w.device.write(group, base + b, data[b])
    saves = [SimpleNamespace(request_id=rid, pages=[SimpleNamespace(block_hash=hashes[b], layer_group_id=group,
                                                                    page_index=base + b) for b in blocks])]
    w.pool.snapshot(saves)
    return data


def signatures(w, op):
    """{(rid, block): signature} of every answered sign task of `op`."""
    out = {}
    for header, got, fields, payload in w.mover.results:
        if got == op and fields.get("ok"):
            for block, sig in zip(header["meta"]["blocks"], km.unpack_sigs(payload)):
                out.setdefault((header["rid"], block), []).append(sig)
    return out


def test_saves_sign_full_attention_from_the_ring_and_keep_windows_in_leased_grains(world):
    w = world
    hashes = chain(20, 9)
    w.pool.lookup_ahead(9, 1009, hashes)
    w.pump()
    w.pool.note_unit(9, 12, 4)
    fa = save_pass(w, 9, hashes, [4, 5, 6], seed=1)
    win = save_pass(w, 9, hashes, [9, 10, 11], seed=2, group=WIN, base=32)
    w.pool.complete_saves()
    assert w.violations() == []
    fa_sigs, win_sigs = signatures(w, "sig"), signatures(w, "win_landed")
    assert fa_sigs == {(9, b): [xxh3(fa[b])] for b in fa} and win_sigs == {(9, b): [xxh3(win[b])] for b in win}
    sign = [h for h, op, _f, _p in w.mover.results if op == "win_landed"][0]
    assert sign["meta"]["own"] and sign["meta"]["end"] == 12 and sign["meta"]["resume"] == 4
    assert sign["meta"]["grains"] == sign["pages"]  # the directory learns where the window's owner is
    # the ring is whole again once signed; the leased grains of the window are the directory's now
    assert w.pool.ring.free_grains() == RING[0][3] and w.pool.lease.free_grains() == LEASE[0][3] - 3
    for header, op, _f, _p in w.mover.results:
        if op == "win_landed":
            for b, runs in zip(header["meta"]["blocks"], header["pages"]):
                got = read_runs(w.m0, [Grains("m0", *r) for r in runs], len(win[b]))
                assert got == win[b]


def test_copy_mode_keeps_full_attention_in_leased_grains():
    w = World(mode="copy")
    try:
        hashes = chain(10, 3)
        w.pool.lookup_ahead(3, None, hashes)
        w.pump()
        save_pass(w, 3, hashes, [0, 1], seed=4)
        w.pool.complete_saves()
        header = [h for h, op, _f, _p in w.mover.results if op == "sig"][0]
        assert header["meta"]["own"] and len(header["meta"]["grains"]) == 2
        assert w.pool.ring.free_grains() == RING[0][3] and w.pool.lease.free_grains() == LEASE[0][3] - 2
    finally:
        w.close()


@pytest.mark.parametrize("guarded", [True, False])
def test_a_ring_range_is_reused_only_after_the_mover_signed_it(guarded, monkeypatch):
    """A ring of 4 pages, two passes of 4 full-attention pages, a mover that answers late. The second pass finds the
    ring still out and drops its pages (counted); given back at the post instead (the ablation), it reuses the
    range and its copies overwrite the first pass's pages before the mover signs them: wrong writer signatures."""
    w = World(mover_delay_s=0.05)
    try:
        if not guarded:
            def early(self, task):
                for runs in task.runs:
                    self.ring.give_back(runs)

            monkeypatch.setattr(kc.CtxPool, "_sign_posted", early)
            monkeypatch.setattr(kc.CtxPool, "_sign_done", lambda self, task, ok: None)
        hashes = chain(20, 8)
        w.pool.lookup_ahead(8, None, hashes)
        w.pump()
        first = save_pass(w, 8, hashes, [0, 1, 2, 3], seed=5)
        w.pool.complete_saves()
        second = save_pass(w, 8, hashes, [4, 5, 6, 7], seed=6, base=8)
        w.pool.complete_saves()
        w.mover.join()
        sigs = signatures(w, "sig")
        firsts_right = all(sigs.get((8, b)) == [xxh3(first[b])] for b in first)
        if guarded:
            assert firsts_right and w.pool.counts["save_dropped"] == 4
            assert not any((8, b) in sigs for b in second)
        else:
            assert not firsts_right
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the send gate


class Requests:
    """Context-only requests as the coordinator's gate callbacks see them."""

    def __init__(self):
        self.failed = []

    def gate(self, pool):
        def hold(req):
            state, req.state = req.state, "held"
            return state

        def unhold(req, state):
            req.state = state

        return kc.SendGate(lambda: pool, finished=lambda r: r.finished, hold=hold, unhold=unhold,
                           fail=lambda r, why: self.failed.append((r.request_id, why)))


def test_the_send_gate_holds_a_request_until_its_verdict_and_fails_a_bad_one():
    w = World(check=[[0, 1, 4, 16]], lease=[[0, 1, 20, 12]],
              tunables=kc.CtxTunables(admit_wait_s=0.0, check_region_bytes=8 * GRAIN_BYTES))
    w.mover.holding = True  # the mover answers when the test says so
    try:
        good_hashes, good = w.store_chain(1, 6)
        bad_hashes, bad = w.store_chain(2, 6)
        obj = w.directory.objects[(FA, bad_hashes[2])]
        address = w.m0.address(obj["runs"][0])
        ctypes.memmove(address + 100, bytes([ctypes.string_at(address + 100, 1)[0] ^ 0x01]), 1)  # one bit
        assert bind_and_load(w, 1, good_hashes, 6)[0].ok and bind_and_load(w, 2, bad_hashes, 6, page_base=10)[0].ok
        reqs = Requests()
        gate = reqs.gate(w.pool)
        r1, r2, r3 = (SimpleNamespace(request_id=i, state="done", finished=True) for i in (1, 2, 3))
        idle = SimpleNamespace(request_id=4, state="chunk", finished=False)
        out = gate.admit([r1, r2, r3, idle])
        assert out == [r3, idle] and r1.state == r2.state == "held" and gate.holding() == 2  # r3 loaded nothing
        assert gate.admit([]) == []  # still no verdict: held another round
        w.mover.run_held()
        out = gate.admit([])
        assert out == [r1] and r1.state == "done"
        assert [rid for rid, _ in reqs.failed] == [2] and "mismatch" in reqs.failed[0][1] and r2.state == "held"
        assert gate.admit([]) == [] and len(reqs.failed) == 1  # failed once, left to the error path
        w.pump()
        assert [f["rid"] for f in w.directory.lost] == [2] and w.directory.lost[0]["reason"] == "readback_mismatch"
        gate.forget(2)
        assert gate.holding() == 0
    finally:
        w.close()


def test_a_verdict_that_never_comes_is_bad_after_the_timeout():
    clock = FakeClock()
    w = World(mover_delay_s=30.0, clock=clock, tunables=kc.CtxTunables(admit_wait_s=0.0, verify_timeout_s=5.0))
    try:
        hashes, _ = w.store_chain(1, 4)
        assert bind_and_load(w, 1, hashes, 4)[0].ok
        assert w.pool.verdict(1) is None
        clock.t += 6.0
        verdict = w.pool.verdict(1)
        assert not verdict.ok and verdict.reason.startswith("verify_timeout")
        w.pump()
        assert w.directory.lost[0]["reason"] == "verify_timeout" and w.pool.counts["verify_timeouts"] == 1
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# I5: "not known yet" is never "absent"


def test_a_directory_timeout_at_lookup_keeps_the_request_pending_never_a_miss():
    clock = FakeClock()
    w = World(clock=clock)
    try:
        hashes, _ = w.store_chain(1, 6)
        w.directory.lookup_status = "unknown"
        assert w.pool.pending([(1, 1001, lambda: hashes)], wait_s=0.0) == {1}
        for _ in range(3):
            w.pump()
            clock.t += 1.0
            assert w.pool.answer(1) is None and w.pool.pending([(1, 1001, lambda: hashes)], wait_s=0.0) == {1}
        assert w.pool.counts["lookup_unknown"] >= 3 and w.pool.counts["deferred"] >= 4
        assert w.pool.answer_now(1) is None and w.pool.counts["admit_unanswered"] == 1
        w.directory.lookup_status = "ok"
        clock.t += 1.0
        w.pump()
        assert w.pool.answer(1).fa_blocks == 6 and w.pool.pending([(1, 1001, lambda: hashes)], wait_s=0.0) == set()
    finally:
        w.close()


def test_a_directory_timeout_at_bind_is_retried_then_fails_the_load_softly():
    clock = FakeClock()
    w = World(clock=clock, tunables=kc.CtxTunables(admit_wait_s=0.0, bind_timeout_s=3.0))
    try:
        hashes, data = w.store_chain(1, 6)
        w.pool.lookup_ahead(1, None, hashes)
        w.pump()
        w.directory.bind_status = "unknown"
        w.pool.bind(1, 0, 6, {})
        w.pump()
        for _ in range(2):
            clock.t += 1.0
            w.pump()
        asked = len(w.directory.ops("bind"))
        assert asked >= 3 and not w.pool._state(1).bind_event.is_set()  # still asking, no answer made up
        clock.t += 2.0
        w.pump()
        result = w.pool.load(1, [(FA, hashes[b], b) for b in range(6)], w.load_copier)
        assert not result.ok and result.reoffer and "unknown" in result.reason
        assert not any(landed(w, data, [(FA, b, b) for b in range(6)]))  # nothing was copied
        w.pump()
        assert [f["reason"] for f in w.directory.ops("load_done")] == ["load_failed"]
        assert w.pool.counts["bind_unknown"] == 1
    finally:
        w.close()


def test_a_landing_segment_is_waited_for_then_loaded():
    w = World()
    try:
        hashes, data = w.store_chain(1, 6)
        w.directory.landing[(FA, hashes[4])] = time.time() + 0.1
        w.pool.lookup_ahead(1, None, hashes)
        w.pump()
        assert w.pool.answer(1).fa_blocks == 6  # landing counts as owned
        w.pool.bind(1, 0, 6, {})
        w.pump()
        assert w.pool.counts["bind_waits"] == 1 and not w.pool._state(1).bind_event.is_set()
        deadline = time.monotonic() + 5.0
        while not w.pool._state(1).bind_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.02)
            w.pump()
        result = w.pool.load(1, [(FA, hashes[b], b) for b in range(6)], w.load_copier)
        assert result.ok and all(landed(w, data, [(FA, b, b) for b in range(6)]))
        again = [f for f in w.directory.ops("bind") if f.get("again")]
        assert again and again[0]["waiting"] == [[FA, 4, 1]]
    finally:
        w.close()


def test_a_segment_that_does_not_land_in_time_fails_the_load_softly():
    clock = FakeClock()
    w = World(clock=clock, tunables=kc.CtxTunables(admit_wait_s=0.0, bind_wait_s=1.0))
    try:
        hashes, _ = w.store_chain(1, 6)
        w.directory.landing[(FA, hashes[4])] = time.time() + 3600
        w.pool.lookup_ahead(1, None, hashes)
        w.pump()
        w.pool.bind(1, 0, 6, {})
        w.pump()
        clock.t += 2.0
        w.pump()
        result = w.pool.load(1, [(FA, hashes[b], b) for b in range(6)], w.load_copier)
        assert not result.ok and result.reoffer and "wait_timeout" in result.reason
        w.pump()
        assert w.directory.held() == {} and w.pool.counts["bind_wait_timeout"] == 1
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# spec 2.7: the page-freeing paths, and the hand-off


@pytest.mark.parametrize("path", ["load_failed", "send_failed", "cancelled", "error", "timeout"])
def test_every_page_freeing_path_gives_back_its_read_counts_and_frees_nothing(path):
    """M1: the host copy is pinned to the hand-off (moved segments too), so a request whose pages are freed first
    loses nothing: one final load_done gives back every read count and pin, and every host copy stays."""
    w = World()
    try:
        w.directory.move = True
        hashes, data = w.store_chain(1, 8, (5, 6, 7))
        if path == "load_failed":
            w.directory.gone = {(FA, hashes[3])}  # the final answer is shorter than the lookup's
        result, placed = bind_and_load(w, 1, hashes, 8, (5, 6, 7))
        assert result.ok == (path != "load_failed")
        w.pump()
        if path == "load_failed":
            assert result.reoffer
            w.pool.release(1, "restart")  # the restart frees the allocation
        else:
            assert w.directory.held() and all(landed(w, data, placed))  # the moved segments stay pinned
            if path in ("send_failed", "timeout"):
                w.pool.note_end(1, path)
                w.pool.release(1, "freed")
            else:
                w.pool.release(1, path)
        w.pump()
        assert w.directory.held() == {}
        finals = [f for f in w.directory.ops("load_done") if f["final"]]
        assert len(finals) == 1 and finals[0]["reason"] == path
        assert not w.directory.lost and not w.directory.freed
        for (group, block), expected in data.items():  # every host copy is still the writer's bytes
            obj = w.directory.objects[(group, hashes[block])]
            arena = w.m0 if obj["machine"] == "m0" else w.m1
            assert read_runs(arena, obj["runs"], len(expected)) == expected
    finally:
        w.close()


def test_a_hand_off_releases_the_pins_and_a_later_release_sends_nothing(world):
    w = world
    w.directory.move = True
    hashes, _ = w.store_chain(1, 6)
    assert bind_and_load(w, 1, hashes, 6)[0].ok
    w.pump()
    assert w.directory.held()
    assert w.pool.handoff(1, [("gen0", 3, 77)])
    w.pump()
    assert w.directory.handoffs[0]["gen"] == [["gen0", 3, 77]] and w.directory.held() == {}
    assert not w.pool.release(1, "freed")
    w.pump()
    assert not [f for f in w.directory.ops("load_done") if f["final"]]


def test_a_hand_off_after_the_release_is_void(world):
    """I8: the release tombstones the request; a hand-off reported later (an early-terminated request whose transfer
    completes afterwards) sends nothing, and a hand-off the directory gets late anyway does not stand."""
    w = world
    w.directory.move = True
    hashes, _ = w.store_chain(1, 6)
    assert bind_and_load(w, 1, hashes, 6)[0].ok
    assert w.pool.release(1, "cancelled")
    assert not w.pool.handoff(1, [("gen0", 3, 77)])
    w.pump()
    assert w.pool.counts["handoff_void"] == 1 and not w.directory.ops("handoff")
    w.directory.send("handoff", rid=1, bind=1, gen=[["gen0", 3, 77]])  # one sent late by anyone
    assert w.directory.void_handoffs and not w.directory.handoffs and w.directory.held() == {}
    # a restarted request (a new lookup of the same id) is a new incarnation: its hand-off counts again
    w.pool.lookup_ahead(1, None, hashes)
    assert w.pool.handoff(1, [])


# ---------------------------------------------------------------------------------------------------------------
# pieces


def test_grain_allocator_prefers_one_run_and_cuts_a_page_only_when_fragmented():
    a = kc.GrainAllocator("m0", [[0, 1, 0, 3], [0, 1, 10, 7], [0, 2, 0, 2]])
    assert a.take(7) == (Grains("m0", 0, 1, 10, 7), )
    got = a.take(4)
    assert got == (Grains("m0", 0, 1, 0, 3), Grains("m0", 0, 2, 0, 1)) and a.free_grains() == 1
    assert a.take(2) is None
    a.give_back(got)
    assert a.free_grains() == 5 and a.take(3) == (Grains("m0", 0, 1, 0, 3), )
    with pytest.raises(ValueError):
        a.add([[0, 2, 1, 1]])  # overlaps a free run


def test_the_hand_off_table_is_bounded_and_keyed_by_the_disaggregated_id():
    t = kc.HandoffTable(cap=2)
    t.note(10, "gen0", 1)
    t.note(10, "gen0", 0, 99)
    t.note(11, "gen1", 2)
    t.note(12, "gen1", 3)
    assert t.counts["dropped"] == 1 and t.take(10) == [] and len(t) == 2
    assert t.take(11) == [("gen1", 2, 11)] and t.take(11) == [] and t.take(None) == []


def test_resume_point_rewinds_to_a_complete_window_end_and_falls_back():
    tpb, window = 4, 16

    def stale_end(_g, history):
        return max(0, (history + 1 - window) // tpb)

    common = dict(sink_blocks=lambda g: 0, stale_end=stale_end, tokens_per_block=tpb, rewind_tokens=8)
    # windows stored at the end 12 (blocks 8-11): full at 12; from 14 rewound to 12 (8 tokens back)
    assert kc.resume_point(0, 12, {WIN: frozenset(range(8, 12))}, **common)[:3] == (12, {WIN: 8}, "full")
    assert kc.resume_point(0, 14, {WIN: frozenset(range(8, 12))}, **common)[:3] == (12, {WIN: 8}, "rewound")
    # 20 is beyond the rewind of 2 blocks: the fallback finds the end 12, or gives up without it
    assert kc.resume_point(0, 20, {WIN: frozenset(range(8, 12))}, **common)[:3] == (12, {WIN: 8}, "recovered")
    assert kc.resume_point(0, 20, {WIN: frozenset(range(8, 12))}, fallback=False, **common)[:3] == (
        0, {}, "window_miss")
    assert kc.resume_point(0, 0, {WIN: frozenset()}, **common)[:3] == (0, {}, "fa_miss")
    assert kc.resume_point(0, 9, {}, **common)[:3] == (9, {}, "full")  # no window group


def test_the_pools_own_threads_drive_lookup_bind_load_and_signing():
    """threads=True, as in an engine: nothing pumped by hand. The gate's bounded wait sees the answer arrive."""
    w = World(threads=True, tunables=kc.CtxTunables(admit_wait_s=2.0))
    try:
        hashes, data = w.store_chain(1, 8, (4, 5, 6, 7))
        assert w.pool.pending([(1, 1001, lambda: hashes)]) == set()  # answered within the wait
        w.pool.bind(1, 0, 8, {WIN: [4, 5, 6, 7]})
        placed = [(FA, b, b) for b in range(8)] + [(WIN, b, 32 + b) for b in (4, 5, 6, 7)]
        result = w.pool.load(1, [(g, hashes[b], i) for g, b, i in placed], w.load_copier)
        assert result.ok and all(landed(w, data, placed)) and w.pool.verdict(1).ok
        w.pool.note_unit(1, 8, 0)
        fa = save_pass(w, 1, hashes, [8, 9], seed=3, base=10)
        deadline = time.monotonic() + 5
        while len(signatures(w, "sig")) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert signatures(w, "sig") == {(1, b): [xxh3(fa[b])] for b in fa}
        assert w.pool.handoff(1, [("gen0", 0, 1001)])
        deadline = time.monotonic() + 5
        while not w.directory.handoffs and time.monotonic() < deadline:
            time.sleep(0.01)
        assert w.directory.handoffs and w.directory.held() == {} and w.violations() == []
    finally:
        w.close()


@pytest.mark.parametrize("seed", range(8))
def test_a_random_world_of_requests_keeps_the_invariants(seed):
    """Eight requests, their steps interleaved at random: a clean load, a host copy one bit off, a final answer
    shorter than the lookup's, a segment still landing, the pages freed on any of the 2.7 paths or handed off, saves
    in between. At the end: no copy race, every read count and pin back, each bind ended once, every clean load the
    writer's bytes and a good verdict, every bad one a bad verdict and `lost`, no hand-off after a release."""
    import random

    rng = random.Random(seed)
    w = World(slots=128)
    try:
        w.directory.move = rng.random() < 0.5
        plans = {}
        for rid in range(1, 9):
            fa = rng.randint(2, 8)
            window = tuple(range(max(0, fa - 2), fa)) if rng.random() < 0.6 else ()
            hashes, data = w.store_chain(rid, fa, window)
            kind = rng.choice(("clean", "clean", "bad", "short", "landing"))
            if kind == "bad":
                obj = w.directory.objects[(FA, hashes[rng.randrange(fa)])]
                address = w.m0.address(obj["runs"][0]) if obj["machine"] == "m0" else w.m1.address(obj["runs"][0])
                ctypes.memmove(address + 7, bytes([ctypes.string_at(address + 7, 1)[0] ^ 0x10]), 1)
            elif kind == "short":
                w.directory.gone.add((FA, hashes[fa - 1]))
            elif kind == "landing":
                w.directory.landing[(FA, hashes[0])] = time.time() + 0.05
            ending = rng.choice(("handoff", "handoff", "cancelled", "error", "send_failed", "timeout"))
            plans[rid] = dict(hashes=hashes, data=data, fa=fa, window=window, kind=kind, ending=ending, step=0,
                              placed=[(FA, b, (rid - 1) * 16 + b) for b in range(fa)]
                              + [(WIN, b, (rid - 1) * 16 + 8 + b) for b in window], result=None)
        steps = ("lookup", "bind", "load", "save", "end")
        live = list(plans)
        while live:
            rid = rng.choice(live)
            p = plans[rid]
            step = steps[p["step"]]
            if step == "lookup":
                w.pool.pending([(rid, 100 + rid, lambda h=p["hashes"]: h)], wait_s=0.0)
                w.pump()
            elif step == "bind":
                w.pool.bind(rid, 0, p["fa"], {WIN: list(p["window"])} if p["window"] else {})
                w.pump()
            elif step == "load":
                deadline = time.monotonic() + 5
                while not w.pool._state(rid).bind_event.is_set() and time.monotonic() < deadline:
                    time.sleep(0.01)
                    w.pump()
                p["result"] = w.pool.load(rid, [(g, p["hashes"][b], i) for g, b, i in p["placed"]], w.load_copier)
            elif step == "save":
                w.pool.note_unit(rid, p["fa"] + 2, p["fa"])
                save_pass(w, rid, p["hashes"], [p["fa"], p["fa"] + 1], seed=rid, base=(rid - 1) * 16 + 12 - p["fa"])
                w.pool.complete_saves()
            else:
                if p["ending"] == "handoff" and p["result"].ok and w.pool.verdict(rid).ok:
                    assert w.pool.handoff(rid, [("gen0", rid % 4, 1000 + rid)])
                    assert not w.pool.release(rid, "freed")
                else:
                    if p["ending"] in ("send_failed", "timeout"):
                        w.pool.note_end(rid, p["ending"])
                    w.pool.release(rid, p["ending"])
                    assert not w.pool.handoff(rid, [("gen0", 0, 1000 + rid)])  # void after the release
                live.remove(rid)
            p["step"] += 1
            w.pump()
        w.pump()
        assert w.violations() == [] and w.directory.held() == {} and not w.directory.void_handoffs
        finals = {}
        for f in w.directory.ops("load_done"):
            if f["final"]:
                finals[(f["rid"], f["bind"])] = finals.get((f["rid"], f["bind"]), 0) + 1
        assert all(n == 1 for n in finals.values())
        handed = {h["rid"] for h in w.directory.handoffs}
        lost = {f["rid"] for f in w.directory.lost}
        for rid, p in plans.items():
            result = p["result"]
            assert result is not None
            if p["kind"] == "short":
                assert not result.ok and result.reoffer and rid not in handed
                continue
            assert result.ok, (rid, p["kind"], result)
            if p["kind"] == "bad":
                assert rid in lost and rid not in handed
            else:
                assert all(w.device.read(g, i) == p["data"][(g, b)] for g, b, i in p["placed"])
                assert rid not in lost
            assert (rid in handed) == (p["ending"] == "handoff" and p["kind"] != "bad")
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# review findings


def test_check_slices_too_small_for_a_page_are_never_used():
    """A check run whose tail cannot hold one page of every group leaves that tail unused (a read-back there would
    overrun into the next slice); with read-backs on and no slice at all the pool refuses to start."""
    from tensorrt_llm._torch.pyexecutor.kv_pool.layout import GroupSpec, PoolLayout, RegionSpec

    w = World()
    try:
        big = PoolLayout(4, (GroupSpec(WIN, 16, (RegionSpec(600 << 10, 600 << 10, "e4m3"), )),
                             GroupSpec(FA, None, (RegionSpec(64 << 10, 64 << 10, "e4m3"), ))))  # 2-grain pages

        def pool(check, readback=1.0):
            return kc.CtxPool(directory=kc.DirectoryLink(w.directory), mover=w.mover, layout=big, machine="m0",
                              rank=0, local_arena=w.m0, arenas=w.arenas, device_regions=w.device.regions,
                              load_copiers=[w.load_copier], save_copier=w.save_copier, check=check,
                              readback=readback, threads=False,
                              tunables=kc.CtxTunables(check_region_bytes=4 * GRAIN_BYTES))

        p = pool([[0, 1, 4, 5]])  # one slice of 4 grains, a 1-grain tail
        assert len(p._check_rows) == 1 and p.check_grains_unused == 1 and p.check._regions[0].nbytes == 4 * GRAIN_BYTES
        with pytest.raises(ValueError, match="no check area"):
            pool([[0, 1, 4, 1]])
        assert pool([[0, 1, 4, 1]], readback=0.0).check_grains_unused == 1
    finally:
        w.close()


def test_a_read_back_that_fails_before_its_copies_frees_its_slice():
    """Read-back setup failing after a slice was taken (here: a device page that cannot be addressed) gives the
    slice back and fails the verdict; the next load reads back as usual."""
    w = World()
    try:
        hashes, data = w.store_chain(1, 4)
        calls = []
        regions = w.device.regions

        def flaky(group, page_index):
            calls.append(page_index)
            if len(calls) == 5:  # the first read-back call (the load made 4)
                raise IndexError("unaddressable page")
            return regions(group, page_index)

        w.pool.device_regions = flaky
        result, _placed = bind_and_load(w, 1, hashes, 4)
        assert result.ok and w.pool.check.in_use() == 0
        verdict = w.pool.verdict(1)
        assert not verdict.ok and verdict.reason.startswith("readback_refused")
        w.pump()
        assert [f["reason"] for f in w.directory.lost] == ["readback_refused"]
        w.pool.device_regions = regions
        hashes2, data2 = w.store_chain(2, 4)
        result, placed = bind_and_load(w, 2, hashes2, 4, page_base=8)
        assert result.ok and w.pool.verdict(2).ok and all(landed(w, data2, placed))
    finally:
        w.close()


def test_an_answer_for_an_earlier_bind_never_settles_the_current_one():
    """A request released to run again and bound anew: the mover's late answers for the first bind free their slices
    but neither count for the second bind's verdict nor make it ok before its own read-back is answered."""
    w = World(check=[[0, 1, 4, 16]], lease=[[0, 1, 20, 12]],
              tunables=kc.CtxTunables(admit_wait_s=0.0, check_region_bytes=8 * GRAIN_BYTES))
    try:
        w.mover.holding = True
        hashes, data = w.store_chain(1, 4)
        assert bind_and_load(w, 1, hashes, 4)[0].ok
        assert w.pool.release(1, "restart", keep=True)
        w.pool.bind(1, 0, 4, {})
        w.pump()
        result = w.pool.load(1, [(FA, hashes[b], 10 + b) for b in range(4)], w.load_copier)
        assert result.ok and len(w.mover.held) == 2
        w.mover.run_held(1)  # the first bind's answer
        assert w.pool.verdict(1) is None and w.pool.check.in_use() == 1
        w.mover.run_held()
        assert w.pool.verdict(1).ok and w.pool.check.in_use() == 0
    finally:
        w.close()


def test_the_same_reservation_bound_twice_is_one_bind_and_a_new_range_ends_the_old_one(world):
    w = world
    hashes, _ = w.store_chain(1, 6)
    w.pool.lookup_ahead(1, None, hashes)
    w.pump()
    first = w.pool.bind(1, 0, 6, {})
    assert w.pool.bind(1, 0, 6, {}) == first  # a metadata rebuild lists it again
    w.pump()
    assert len(w.directory.ops("bind")) == 1
    second = w.pool.bind(1, 0, 4, {})
    w.pump()
    assert second != first and [(f["bind"], f["reason"]) for f in w.directory.ops("load_done")] == [(first,
                                                                                                    "rebound")]
    assert w.directory.held() == {(FA, hashes[b]): 1 for b in range(4)}


def test_states_kept_for_requests_that_never_come_back_are_bounded():
    w = World(tunables=kc.CtxTunables(admit_wait_s=0.0, max_kept=2))
    try:
        for rid in (1, 2, 3):
            hashes, _ = w.store_chain(rid, 3)
            w.pool.lookup_ahead(rid, None, hashes)
            w.pump()
            w.pool.bind(rid, 0, 3, {})
            w.pump()
            w.pool.release(rid, "restart", keep=True)
        assert w.pool._state(1) is None and w.pool._state(2) is not None and w.pool.counts["kept_dropped"] == 1
        assert not w.pool.handoff(1, []) and w.pool.counts["handoff_void"] == 1  # dropped means released
        w.pump()
        assert w.directory.held() == {}
    finally:
        w.close()


def test_the_send_gate_lets_a_request_changed_while_held_go_its_own_way():
    pool = SimpleNamespace(verdict=lambda rid: None)
    held = SimpleNamespace(request_id=1, state="done")
    gate = kc.SendGate(lambda: pool, finished=lambda r: True, hold=lambda r: r.state,
                       unhold=lambda r, st: False, fail=lambda r, why: None)
    assert gate.admit([held]) == [] and gate.holding() == 1
    pool.verdict = lambda rid: kc.Verdict(True)
    assert gate.admit([]) == [] and gate.holding() == 0 and gate.counts["stale"] == 1
