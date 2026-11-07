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
"""KV bounce levers ported from the VR disaggregation series (all opt-in, default off).

- TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING: the sender's gather stream skips the implicit wait on
  the legacy default stream (a gather no longer queues behind an in-flight forward step).
- TRTLLM_KV_BOUNCE_DIRECTION: a role-scoped transport (context = send, generation = recv) holds one
  region, which gets the free-memory budget both regions share by default.
- TRTLLM_KV_BOUNCE_JIT (+ _WAIT_MS): no receive region is reserved at dispatch; each writer asks
  for a slot of its exact size right before it gathers and releases it after its scatter. The DFlash
  drafter-state bytes of a one-writer pairing (TRTLLM_DFLASH_DISAGG_STATE) ride the grant.

The NIXL write is stood in for by a cudaMemcpy of the same source slot, destination and size.
"""

import itertools
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.disaggregation.native import transfer as tx
from tensorrt_llm._torch.disaggregation.native.bounce import config as bcfg
from tensorrt_llm._torch.disaggregation.native.bounce import impl as bimpl
from tensorrt_llm._torch.disaggregation.native.bounce.core import (
    Disposition,
    JitGrantCheck,
    JitTransferContext,
    JitVerdict,
    WriterLeaseState,
)

_MIB = 1024 * 1024
_ENV = (
    "TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING",
    "TRTLLM_KV_BOUNCE_DIRECTION",
    "TRTLLM_KV_BOUNCE_JIT",
    "TRTLLM_KV_BOUNCE_JIT_WAIT_MS",
    "TRTLLM_KV_BOUNCE_JIT_HEAD_FANIN",
)

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="bounce regions live on the GPU")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------------------------- #
# env parsing and region sizing
# --------------------------------------------------------------------------------------------- #
def test_env_defaults_are_the_legacy_behaviour():
    assert bcfg.send_stream_mode_from_env() == bcfg.SEND_STREAM_BLOCKING
    assert bcfg.direction_from_env() == bcfg.DIRECTION_BOTH
    assert bcfg.bounce_jit_from_env() is False
    assert bcfg.bounce_jit_wait_ms_from_env() == bcfg.DEFAULT_JIT_WAIT_MS == 1000


@pytest.mark.parametrize("raw,want", [("0", 0), ("1", 1), ("2", 2), (" ", 0)])
def test_send_stream_mode_values(monkeypatch, raw, want):
    monkeypatch.setenv("TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING", raw)
    assert bcfg.send_stream_mode_from_env() == want


@pytest.mark.parametrize(
    "name,raw",
    [
        ("TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING", "3"),
        ("TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING", "yes"),
        ("TRTLLM_KV_BOUNCE_DIRECTION", "sender"),
        ("TRTLLM_KV_BOUNCE_JIT", "true"),
        ("TRTLLM_KV_BOUNCE_JIT_WAIT_MS", "-1"),
        ("TRTLLM_KV_BOUNCE_JIT_WAIT_MS", "1.5"),
    ],
)
def test_env_typos_fail_loudly(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError):
        {
            "TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING": bcfg.send_stream_mode_from_env,
            "TRTLLM_KV_BOUNCE_DIRECTION": bcfg.direction_from_env,
            "TRTLLM_KV_BOUNCE_JIT": bcfg.bounce_jit_from_env,
            "TRTLLM_KV_BOUNCE_JIT_WAIT_MS": bcfg.bounce_jit_wait_ms_from_env,
        }[name]()


@pytest.mark.parametrize("raw,want", [("recv", "recv"), (" SEND ", "send"), ("both", "both")])
def test_direction_values(monkeypatch, raw, want):
    monkeypatch.setenv("TRTLLM_KV_BOUNCE_DIRECTION", raw)
    assert bcfg.direction_from_env() == want


def test_one_region_gets_the_budget_two_regions_share():
    chunk = 32 * _MIB
    free = 18 * 1024 * _MIB  # 18 GiB left after the KV pool
    want = 9216 * _MIB
    # default: two regions share free * 0.5 -> free / 4 each
    assert bcfg.fit_within_free(want, free_bytes=free, chunk_bytes=chunk) == 4608 * _MIB
    # role-scoped: the one region gets free / 2
    assert bcfg.fit_within_free(want, free_bytes=free, chunk_bytes=chunk, num_regions=1) == want
    small = 16 * 1024 * _MIB
    assert (
        bcfg.fit_within_free(want, free_bytes=small, chunk_bytes=chunk, num_regions=1)
        == 8192 * _MIB
    )
    assert bcfg.fit_within_free(want, free_bytes=chunk, chunk_bytes=chunk, num_regions=1) is None


# --------------------------------------------------------------------------------------------- #
# just-in-time state machine (CPU)
# --------------------------------------------------------------------------------------------- #
def _jit_ctx(ranks=(3,), cap=1000):
    return JitTransferContext(
        rid_slice=(7, 0), writer_ranks=tuple(ranks), writer_caps={r: cap for r in ranks}
    )


def _tail(n=2):
    return np.arange(n, dtype=np.int64) + 100, np.full(n, 8, dtype=np.int64)


def test_jit_one_writer_grant_write_scatter_release():
    ctx = _jit_ctx()
    assert ctx.grant_check(3, 1200) is JitGrantCheck.NO  # above the writer's cap
    assert ctx.grant_check(9, 10) is JitGrantCheck.NO  # not a writer of this slice
    assert ctx.grant_check(3, 800) is JitGrantCheck.ALLOCATE
    ctx.on_granted(3, slot_id=5, base=0x1000, nbytes=800)
    # a resend after a lost reply gets the same slot; a larger ask does not
    assert ctx.grant_check(3, 800) is JitGrantCheck.REGRANT
    assert ctx.grant_check(3, 900) is JitGrantCheck.NO
    dst, sizes = _tail()
    actions = ctx.record_report(3, True, src_base=0x1000, dst_ptrs=dst, sizes=sizes)
    assert [a[0] for a in actions] == ["scatter"] and actions[0][2][0] == 0x1000
    assert ctx.maybe_settle() is None  # a scatter is running
    assert ctx.finish_writer_scatter(3, True) == [("release", 5, 800)]
    st = ctx.maybe_settle()
    assert st is not None and st.success and st.slot_id is None
    assert st.disposition is Disposition.RELEASE
    assert ctx.maybe_settle() is None  # exactly once


def test_jit_per_fragment_write_without_grant_completes():
    ctx = _jit_ctx()
    # the writer never got a grant (region full past its wait budget): it wrote in place and
    # reports success without a bounce tail
    assert ctx.record_report(3, True) == []
    st = ctx.maybe_settle()
    assert st.success


@pytest.mark.parametrize("granted,src_base", [(False, 0x1000), (True, 0x2000)])
def test_jit_coalesced_write_outside_the_grant_fails(granted, src_base):
    ctx = _jit_ctx()
    if granted:
        ctx.on_granted(3, slot_id=1, base=0x1000, nbytes=64)
    dst, sizes = _tail()
    actions = ctx.record_report(3, True, src_base=src_base, dst_ptrs=dst, sizes=sizes)
    assert all(a[0] != "scatter" for a in actions)
    assert not ctx.maybe_settle().success


def test_jit_orphan_quarantines_a_granted_slot():
    ctx = _jit_ctx(ranks=(3, 4))
    ctx.on_granted(3, slot_id=1, base=0x1000, nbytes=64)
    assert ctx.mark_orphaned() == [("quarantine", 1, 64)]
    assert ctx.grant_check(4, 10) is JitGrantCheck.NO  # no grant after the orphan
    st = ctx.maybe_settle()
    assert st is not None and not st.success
    assert ctx.lease(3).state is WriterLeaseState.DONE


def test_jit_failed_writer_releases_and_fails_group():
    ctx = _jit_ctx(ranks=(3, 4))
    ctx.on_granted(3, slot_id=1, base=0x1000, nbytes=64)
    assert ctx.record_report(3, False) == [("release", 1, 64)]
    assert ctx.maybe_settle() is None  # writer 4 has not reported
    assert ctx.record_report(4, True) == []
    assert not ctx.maybe_settle().success


def test_jit_abort_publication_limits_the_cohort():
    ctx = _jit_ctx(ranks=(3, 4))
    ctx.abort_publication({3})
    assert ctx.grant_check(3, 10) is JitGrantCheck.NO
    ctx.record_report(3, True)
    st = ctx.maybe_settle()
    assert st is not None and not st.success


# --------------------------------------------------------------------------------------------- #
# transports on the GPU (fabric VMM regions, a stand-in agent)
# --------------------------------------------------------------------------------------------- #
class _Agent:
    def __init__(self):
        self.registered = []

    def register_memory(self, d):
        self.registered.append(d)

    def deregister_memory(self, d):
        self.registered.remove(d)


def _transport(direction="both", capacity_mb=64, block_bytes=4096, **kw):
    # The fabric allocator calls the driver API: make the primary context current first (a worker
    # has run the model by the time its transceiver allocates).
    torch.zeros(1, device="cuda")
    return bimpl.VmmBounceTransport(
        _Agent(),
        device_id=torch.cuda.current_device(),
        capacity_bytes=capacity_mb * _MIB,
        phys_chunk_size=32 * _MIB,
        block_bytes_per_group=[block_bytes],
        min_blocks=1,
        min_bytes=1,
        direction=direction,
        **kw,
    )


def _memcpy(dst: int, src: int, nbytes: int) -> None:
    from cuda.bindings import runtime as cudart

    err = cudart.cudaMemcpy(dst, src, nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice)[0]
    assert int(err) == 0, err
    torch.cuda.synchronize()


@gpu
@pytest.mark.parametrize("direction", ["both", "send", "recv"])
def test_direction_allocates_and_registers_only_the_used_region(direction):
    t = _transport(direction)
    try:
        assert t.can_send == (direction != "recv")
        assert t.can_recv == (direction != "send")
        assert len(t._agent.registered) == (2 if direction == "both" else 1)
        assert (t._scatter_thread is not None) == t.can_recv
        assert (t._send_stream is not None) == t.can_send
        req = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(4)], unique_rid=1, slice_id=0,
            bounce_dst_base=None,
        )
        assert t.reserve(req, 1) == t.can_recv
        t.release_send(None)  # no-op on every scope
    finally:
        t.close()
    assert t._agent.registered == []


@gpu
def test_from_config_gives_a_role_scoped_region_the_whole_budget(monkeypatch):
    from cuda.bindings import runtime as cudart

    free = 256 * _MIB  # bounce may take half of it
    monkeypatch.setattr(
        bimpl.cudart, "cudaMemGetInfo", lambda: (cudart.cudaError_t.cudaSuccess, free, 4 * free)
    )
    cfg = bcfg.config_from_size(1024)
    torch.zeros(1, device="cuda")
    sizes = {}
    for direction in ("both", "recv"):
        monkeypatch.setenv("TRTLLM_KV_BOUNCE_DIRECTION", direction)
        t = bimpl.VmmBounceTransport.from_config(
            _Agent(), cfg, device_id=torch.cuda.current_device(), block_bytes_per_group=[4096]
        )
        try:
            alloc = t._recv_alloc
            sizes[direction] = alloc.capacity
        finally:
            t.close()
    assert sizes == {"both": 64 * _MIB, "recv": 128 * _MIB}


def _fragments(n, frag_bytes, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    src = torch.randint(0, 255, (n, frag_bytes), dtype=torch.uint8, device="cuda", generator=g)
    dst = torch.zeros_like(src)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    src_ptrs = np.array([src[i].data_ptr() for i in range(n)], dtype=np.int64)
    dst_ptrs = np.array([dst[int(perm[i])].data_ptr() for i in range(n)], dtype=np.int64)
    sizes = np.full(n, frag_bytes, dtype=np.int64)
    return src, dst, perm, src_ptrs, dst_ptrs, sizes


def _write_meta(src_ptrs, dst_ptrs, sizes):
    return SimpleNamespace(
        src_ptrs=src_ptrs, dst_ptrs=dst_ptrs, sizes=sizes, bounce_dst_base=None,
        bounce_dst_capacity=None, dst_device_id=torch.cuda.current_device(), peer_name="gen0",
    )


@gpu
@pytest.mark.parametrize("drafter_bytes", [0, 3 * 4096 + 512])
def test_jit_grant_gather_write_scatter_is_bitwise(drafter_bytes):
    """One writer: register (no memory held), grant, gather, write, scatter; the destination equals
    the source bit for bit, the region is empty again, and a second slice waits (RETRY) while the
    first holds the region. With the drafter-state bytes the cap covers them."""
    frag, nblk = 16384, 1280  # 20 MiB of KV in a 32 MiB region: one slice at a time
    send = _transport("send", block_bytes=frag)
    recv = _transport("recv", capacity_mb=32, block_bytes=frag)
    try:
        src, dst, perm, sp, dp, sz = _fragments(nblk, frag, seed=1)
        extra = None
        if drafter_bytes:
            extra = torch.randint(0, 255, (drafter_bytes,), dtype=torch.uint8, device="cuda")
            extra_dst = torch.zeros_like(extra)
            p_src, p_dst, p_sz = tx.Sender._dflash_pieces(
                extra.data_ptr(), extra_dst.data_ptr(), drafter_bytes, frag
            )
            sp, dp, sz = np.concatenate([sp, p_src]), np.concatenate([dp, p_dst]), np.concatenate(
                [sz, p_sz]
            )
        req = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(nblk)], unique_rid=7, slice_id=0,
            bounce_dst_base=None,
        )
        assert recv.register_jit(req, writer_ranks=(3,), extra_bytes=drafter_bytes)
        assert recv._recv_alloc._in_use == {}  # nothing held at dispatch
        assert recv.is_bounced((7, 0)) and recv.writer_base((7, 0), 0) is None
        nbytes = int(sz.sum())
        assert nbytes == nblk * frag + drafter_bytes
        verdict, base, cap = recv.grant((7, 0), 3, nbytes)
        assert verdict == JitVerdict.GRANT and cap == nbytes
        assert recv.grant((7, 0), 3, nbytes + 1)[0] == JitVerdict.NO  # above the cap

        wm = _write_meta(sp, dp, sz)
        wm.bounce_dst_base, wm.bounce_dst_capacity = base, cap
        request, slot = bimpl.build_send_request(send, wm, fallback=lambda: "per-fragment")
        assert slot is not None and request != "per-fragment"
        src_addr = send._send_alloc._in_use[slot][0] + send._send_alloc._buf.base_ptr
        _memcpy(base, src_addr, nbytes)  # the NIXL write
        send.release_send(slot)

        # a second slice of the same size cannot fit while the first holds the region
        req2 = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(nblk)], unique_rid=8, slice_id=0,
            bounce_dst_base=None,
        )
        assert recv.register_jit(req2, writer_ranks=(3,))
        assert recv.grant((8, 0), 3, nblk * frag)[0] == JitVerdict.RETRY

        done = threading.Event()
        result = {}

        def on_done(ok):
            result["ok"] = ok
            done.set()

        tail = bimpl.decode_result_tail([b"", b""] + bimpl.encode_result_tail(wm))
        bimpl.scatter_write_result(recv, (7, 0), 3, tail[0], tail[1], tail[2], on_done)
        assert done.wait(30) and result["ok"]
        assert torch.equal(dst[torch.as_tensor(perm, device="cuda")], src)
        if drafter_bytes:
            assert torch.equal(extra_dst, extra)
        assert recv._recv_alloc._in_use == {}
        assert not recv.is_bounced((7, 0))
        assert recv.grant((8, 0), 3, nblk * frag)[0] == JitVerdict.GRANT
        recv.orphan_reservation((8, 0))  # its write never comes: quarantined, not reused
        assert recv._recv_alloc.quarantined_bytes >= nblk * frag
    finally:
        send.close()
        recv.close()


@gpu
def test_jit_cancel_before_any_grant_drops_the_context():
    recv = _transport("recv")
    try:
        req = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(4)], unique_rid=9, slice_id=1,
            bounce_dst_base=None,
        )
        assert recv.register_jit(req, writer_ranks=(0,))
        assert not recv.register_jit(req, writer_ranks=(0,))  # duplicate slice
        recv.release_idle_reservation((9, 1))
        assert not recv.is_bounced((9, 1))
        assert recv.grant((9, 1), 0, 4096)[0] == JitVerdict.NO
    finally:
        recv.close()


@gpu
def test_jit_writer_too_big_for_the_region_is_refused_at_registration():
    recv = _transport("recv", capacity_mb=32)
    try:
        nblk = (32 * _MIB) // 4096 + 1
        req = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(nblk)], unique_rid=9, slice_id=0,
            bounce_dst_base=None,
        )
        assert not recv.register_jit(req, writer_ranks=(0,))
        assert not recv.is_bounced((9, 0))
    finally:
        recv.close()


@gpu
def test_write_larger_than_its_grant_goes_per_fragment():
    send = _transport("send")
    try:
        _src, _dst, _perm, sp, dp, sz = _fragments(4, 4096, seed=2)
        wm = _write_meta(sp, dp, sz)
        wm.bounce_dst_base, wm.bounce_dst_capacity = 0x1000, int(sz.sum()) - 16
        assert bimpl.build_send_request(send, wm, fallback=lambda: "pf") == ("pf", None)
    finally:
        send.close()


@gpu
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_send_stream_mode_and_the_legacy_default_stream(monkeypatch, mode):
    """Mode 0 (blocking) gathers behind work queued on the legacy default stream; modes 1 and 2
    (non-blocking) do not wait for it. Both gather the same bytes."""
    monkeypatch.setenv("TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING", str(mode))
    send = _transport("send")
    try:
        assert send._send_stream_mode == mode
        src, _dst, _perm, sp, dp, sz = _fragments(8, 4096, seed=3)
        total = int(sz.sum())
        slot, addr = send._send_alloc.reserve(total)
        send._gather_blocking(addr, _write_meta(sp, dp, sz), total)  # warm-up: JIT + meta buffers
        torch.cuda.synchronize()
        legacy = torch.cuda.default_stream()
        with torch.cuda.stream(legacy):
            torch.cuda._sleep(int(2e9))  # ~1 s of spinning on the legacy default stream
        send._gather_blocking(addr, _write_meta(sp, dp, sz), total)
        busy_after_gather = not legacy.query()
        torch.cuda.synchronize()
        out = torch.empty(total, dtype=torch.uint8, device="cuda")
        _memcpy(out.data_ptr(), addr, total)
        assert torch.equal(out.view(8, 4096), src)
        assert busy_after_gather == (mode != 0)
        send._send_alloc.release(slot)
    finally:
        send.close()


# --------------------------------------------------------------------------------------------- #
# the grant protocol in transfer.py
# --------------------------------------------------------------------------------------------- #
class _Dealer:
    """A DEALER stand-in whose peer answers each request with ``answer(rank, rid, slice, nbytes)``
    (None = no reply)."""

    def __init__(self, answer, stale_first=False):
        self.answer, self.stale_first, self.inbox, self.sent = answer, stale_first, [], []

    def send(self, msg):
        assert msg[0] == tx.MessageType.BOUNCE_GRANT_REQUEST
        rank, rid, sl, nbytes, nonce = tx._GRANT_REQ.unpack(msg[1])
        self.sent.append((rank, rid, sl, nbytes))
        reply = self.answer(rank, rid, sl, nbytes)
        if reply is None:
            return
        if self.stale_first:
            self.stale_first = False
            self.inbox.append([tx.MessageType.BOUNCE_GRANT, tx._GRANT_REPLY.pack(nonce - 1, 1, 1, 1)])
        self.inbox.append([tx.MessageType.BOUNCE_GRANT, tx._GRANT_REPLY.pack(nonce, *reply)])

    def poll(self, timeout_ms):
        return bool(self.inbox)

    def receive(self):
        return self.inbox.pop(0)


def _sender(dealer, wait_ms=1000):
    s = tx.Sender.__new__(tx.Sender)
    s._instance_rank = 3
    s._bounce_jit_wait_s = wait_ms / 1000.0
    s._jit_nonce = itertools.count(1)
    s._get_or_connect_thread_dealer = lambda endpoint: dealer
    return s


def _wm():
    sizes = np.full(4, 4096, dtype=np.int64)
    return SimpleNamespace(
        sizes=sizes, unique_rid=7, receiver_slice_id=0, slice_id=0, peer_endpoint="tcp://x:1",
        bounce_dst_base=None, bounce_dst_capacity=None,
    )


def test_grant_on_first_ask_sets_base_and_capacity():
    d = _Dealer(lambda r, rid, sl, n: (int(JitVerdict.GRANT), 0xABC000, n), stale_first=True)
    wm = _wm()
    assert _sender(d)._request_bounce_grant(wm)
    assert (wm.bounce_dst_base, wm.bounce_dst_capacity) == (0xABC000, 16384)
    assert d.sent == [(3, 7, 0, 16384)]


def test_retry_until_the_region_frees():
    answers = iter([JitVerdict.RETRY, JitVerdict.RETRY, JitVerdict.GRANT])
    d = _Dealer(lambda r, rid, sl, n: (int(next(answers)), 0x1000, n))
    wm = _wm()
    assert _sender(d)._request_bounce_grant(wm)
    assert len(d.sent) == 3 and wm.bounce_dst_base == 0x1000


@pytest.mark.parametrize(
    "answer,wait_ms",
    [
        (lambda r, rid, sl, n: (int(JitVerdict.NO), 0, 0), 1000),  # refused
        (lambda r, rid, sl, n: (int(JitVerdict.RETRY), 0, 0), 20),  # budget runs out
        (lambda r, rid, sl, n: None, 1000),  # no reply in time
    ],
)
def test_no_grant_leaves_the_flow_per_fragment(answer, wait_ms):
    wm = _wm()
    t0 = time.monotonic()
    assert not _sender(_Dealer(answer), wait_ms)._request_bounce_grant(wm)
    assert wm.bounce_dst_base is None and time.monotonic() - t0 < 2.0


def _receiver(bounce_jit=True, can_recv=True, owned=False):
    r = tx.Receiver.__new__(tx.Receiver)
    r._bounce_jit = bounce_jit
    r._bounce = SimpleNamespace(can_recv=can_recv)
    r._enforce_physical_ownership = owned
    return r


@pytest.mark.parametrize(
    "kw,args,want",
    [
        ({}, (0, 0, 1, 0), True),
        ({}, (0, 0, 1, 42 << 20), True),  # DFlash drafter state, one writer: rides the grant
        ({}, (0, 0, 2, 42 << 20), False),  # drafter state with a fan-in: dispatch-time reserve
        ({}, (0, 4096, 1, 0), False),  # recurrent state
        ({}, (None, 0, 1, 0), False),  # gen-first ADP broadcast
        ({"bounce_jit": False}, (0, 0, 1, 0), False),
        ({"can_recv": False}, (0, 0, 1, 0), False),
        ({"owned": True}, (0, 0, 1, 0), False),
    ],
)
def test_jit_eligibility(kw, args, want):
    assert _receiver(**kw)._bounce_jit_eligible(*args) is want


def test_receiver_answers_a_grant_request_inline():
    calls, sent = [], []
    task = SimpleNamespace(slice_id=0)
    session = SimpleNamespace(disagg_request_id=7, _kv_tasks=[task])
    r = tx.Receiver.__new__(tx.Receiver)
    r._get_session = lambda rid: session if rid == 7 else None
    r._bounce = SimpleNamespace(
        grant=lambda key, rank, n: calls.append((key, rank, n)) or (int(JitVerdict.GRANT), 0x2000, n)
    )
    r._messenger = SimpleNamespace(send=lambda msg, recipient=None: sent.append((msg, recipient)))
    r._handle_bounce_grant(b"id", [tx.MessageType.BOUNCE_GRANT_REQUEST, tx._GRANT_REQ.pack(3, 7, 0, 512, 11)])
    r._handle_bounce_grant(b"id", [tx.MessageType.BOUNCE_GRANT_REQUEST, tx._GRANT_REQ.pack(3, 99, 0, 512, 12)])
    assert calls == [((7, 0), 3, 512)]
    assert [tx._GRANT_REPLY.unpack(m[1]) for m, _ in sent] == [(11, 1, 0x2000, 512), (12, 0, 0, 0)]
    assert all(rcp == b"id" for _, rcp in sent)


def test_recv_req_info_carries_the_flag_only_when_set():
    base = dict(
        sender_req_id=1, instance_name="gen", instance_rank=0,
        block_ids_per_layer_groups=[np.arange(3, dtype=np.int64)], unique_rid=7,
        dst_start_token=None, aux_slot=None, slice_id=0,
    )
    off = tx.RecvReqInfo(**base)
    import msgpack

    assert "bounce_jit" not in msgpack.unpackb(off.to_bytes(), raw=False)
    on = tx.RecvReqInfo(**base, bounce_jit=True)
    back = tx.RecvReqInfo.from_bytes(on.to_bytes())
    assert back.bounce_jit is True and tx.RecvReqInfo.from_bytes(off.to_bytes()).bounce_jit is False


def test_grant_wire_formats():
    assert tx._GRANT_REQ.size == 40 and tx._GRANT_REPLY.size == 25
    with pytest.raises(struct.error):
        tx._GRANT_REPLY.unpack(b"\x00" * 24)


# --- TRTLLM_KV_BOUNCE_JIT_HEAD_FANIN (TEP-ctx campaign, v2s8tep): a just-in-time grant for a
# tensor-parallel head-split fan-in (TP context ranks -> one attention-DP generation rank) whose
# layer groups differ in slot bytes (Muse: SWA vs full-attention groups). Default off.


@pytest.mark.parametrize("raw,want", [(None, False), ("", False), ("0", False), ("1", True)])
def test_head_fanin_env_values(monkeypatch, raw, want):
    if raw is not None:
        monkeypatch.setenv("TRTLLM_KV_BOUNCE_JIT_HEAD_FANIN", raw)
    assert tx._bounce_jit_head_fanin_from_env() is want


@pytest.mark.parametrize("raw", ["2", "on", "true", " yes"])
def test_head_fanin_env_typos_fail_loudly(monkeypatch, raw):
    monkeypatch.setenv("TRTLLM_KV_BOUNCE_JIT_HEAD_FANIN", raw)
    with pytest.raises(ValueError):
        tx._bounce_jit_head_fanin_from_env()


@pytest.mark.parametrize(
    "pp,dup,writers,extra,want",
    [
        (1, 1, 4, 0, True),  # TP4 context -> one attention-DP generation rank
        (1, 1, 1, 0, False),  # one writer: the uniform-bytes gate never applies anyway
        (2, 1, 4, 0, False),  # PP fan-in: writers hold different layers
        (1, 2, 4, 0, False),  # head duplication: some ranks send nothing
        (1, 1, 4, 42 << 20, False),  # drafter / state bytes ride one writer only
    ],
)
def test_head_split_fanin_predicate(pp, dup, writers, extra, want):
    ov = SimpleNamespace(overlap_pp_size=pp, duplicate_head_factor=dup)
    assert tx.Receiver._head_split_fanin(ov, writers, extra) is want


def _hetero_transport(direction, slot_bytes, capacity_mb=64):
    torch.zeros(1, device="cuda")
    return bimpl.VmmBounceTransport(
        _Agent(),
        device_id=torch.cuda.current_device(),
        capacity_bytes=capacity_mb * _MIB,
        phys_chunk_size=32 * _MIB,
        block_bytes_per_group=list(slot_bytes),
        min_blocks=1,
        min_bytes=1,
        direction=direction,
    )


@gpu
def test_head_split_fanin_four_writers_heterogeneous_groups_bitwise():
    """Four TP writers, two layer groups of different slot bytes (16 KiB and 8 KiB per slot on the
    receiver; each writer owns a quarter of every slot). Without the flag the registration falls
    back (the legacy gate); with it each writer is granted exactly total / 4, a writer asking one
    byte more gets NO, and after the four gathers / writes / scatters every quarter of every slot
    equals its writer's source bit for bit and the region is empty again."""
    sa, sb, na, nb, nw = 16384, 8192, 96, 160, 4
    send = _hetero_transport("send", (sa, sb))
    recv = _hetero_transport("recv", (sa, sb))
    try:
        req = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(na), np.arange(nb)], unique_rid=11, slice_id=0,
            bounce_dst_base=None,
        )
        assert not recv.register_jit(req, writer_ranks=tuple(range(nw)))  # legacy gate
        assert not recv.is_bounced((11, 0))
        assert recv.register_jit(req, writer_ranks=tuple(range(nw)), head_split_fanin=True)
        total = na * sa + nb * sb
        assert recv._recv_alloc._in_use == {}
        dst_a = torch.zeros((na, sa), dtype=torch.uint8, device="cuda")
        dst_b = torch.zeros((nb, sb), dtype=torch.uint8, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(5)
        srcs = []
        done = threading.Event()
        result = {"calls": 0}

        def on_done(ok):
            result["ok"] = ok
            result["calls"] += 1
            done.set()

        for r in range(nw):
            qa, qb = sa // nw, sb // nw
            src_a = torch.randint(0, 255, (na, qa), dtype=torch.uint8, device="cuda", generator=g)
            src_b = torch.randint(0, 255, (nb, qb), dtype=torch.uint8, device="cuda", generator=g)
            srcs.append((src_a, src_b))
            sp = np.array([src_a[i].data_ptr() for i in range(na)] + [src_b[i].data_ptr() for i in range(nb)], dtype=np.int64)
            dp = np.array([dst_a[i].data_ptr() + r * qa for i in range(na)] + [dst_b[i].data_ptr() + r * qb for i in range(nb)], dtype=np.int64)
            sz = np.array([qa] * na + [qb] * nb, dtype=np.int64)
            nbytes = int(sz.sum())
            assert nbytes * nw == total
            assert recv.grant((11, 0), r, nbytes + 1)[0] == JitVerdict.NO  # above the exact cap
            verdict, base, cap = recv.grant((11, 0), r, nbytes)
            assert verdict == JitVerdict.GRANT and cap == nbytes
            wm = _write_meta(sp, dp, sz)
            wm.bounce_dst_base, wm.bounce_dst_capacity = base, cap
            request, slot = bimpl.build_send_request(send, wm, fallback=lambda: "per-fragment")
            assert slot is not None and request != "per-fragment"
            src_addr = send._send_alloc._in_use[slot][0] + send._send_alloc._buf.base_ptr
            _memcpy(base, src_addr, nbytes)  # the NIXL write
            send.release_send(slot)
            tail = bimpl.decode_result_tail([b"", b""] + bimpl.encode_result_tail(wm))
            bimpl.scatter_write_result(recv, (11, 0), r, tail[0], tail[1], tail[2], on_done)
        assert done.wait(30) and result["ok"]
        for r, (src_a, src_b) in enumerate(srcs):
            qa, qb = sa // nw, sb // nw
            assert torch.equal(dst_a[:, r * qa:(r + 1) * qa], src_a)
            assert torch.equal(dst_b[:, r * qb:(r + 1) * qb], src_b)
        deadline = time.time() + 10
        while recv._recv_alloc._in_use and time.time() < deadline:
            time.sleep(0.05)
        assert recv._recv_alloc._in_use == {}
        assert not recv.is_bounced((11, 0))
    finally:
        send.close()
        recv.close()


@gpu
def test_head_split_fanin_flag_does_not_touch_the_dispatch_time_reserve():
    """The dispatch-time reserve keeps the legacy gate for heterogeneous groups (the flag is a
    just-in-time-grant-only exception)."""
    recv = _hetero_transport("recv", (16384, 8192))
    try:
        req = SimpleNamespace(
            block_ids_per_layer_groups=[np.arange(8), np.arange(8)], unique_rid=12, slice_id=0,
            bounce_dst_base=None,
        )
        assert not recv.reserve(req, 4)
        assert not recv.is_bounced((12, 0))
    finally:
        recv.close()
