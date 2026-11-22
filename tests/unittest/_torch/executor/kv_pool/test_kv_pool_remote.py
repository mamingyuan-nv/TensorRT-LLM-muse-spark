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
"""kv_pool/remote.py on CPU: the batched copier over a stream that runs its copies only when an event after them is
waited for (any host write into bytes a queued copy still reads or writes is a violation, I3), with the ablations
that must fail; the in-flight bound, the drain on an error part way, the token buckets, the background importer of
other machines' arenas, and the copies of a window page whose regions straddle two grain runs."""

__extra_import_path__ = ["."]

import ctypes

import pytest
from dataplane_fakes import FakeClock, FakeCuMemDriver, StreamOrderedCopies, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

PAGE = 4096
BATCH = 32
SEG = 4 << 20


class Buf:
    """Host bytes standing for device pages or a host region; writes and reads go through the stream's checks."""

    def __init__(self, nbytes: int):
        self._buf = (ctypes.c_ubyte * nbytes)()
        self.base = ctypes.addressof(self._buf)

    def page(self, i: int) -> int:
        return self.base + i * PAGE

    def write(self, offset: int, data: bytes, stream: StreamOrderedCopies) -> None:
        stream.host_write(self.base + offset, len(data))
        ctypes.memmove(self.base + offset, data, len(data))

    def read(self, offset: int, nbytes: int, stream: StreamOrderedCopies = None) -> bytes:
        if stream is not None:
            stream.host_read(self.base + offset, nbytes)
        return ctypes.string_at(self.base + offset, nbytes)


def copier(stream: StreamOrderedCopies, **kw) -> kr.BatchCopier:
    return kr.BatchCopier(7, engine=stream, events=stream, **kw)


def one_batch(dst: Buf, src: Buf, first_dst: int = 0):
    return [dst.page(first_dst + k) for k in range(BATCH)], [src.page(k) for k in range(BATCH)], [PAGE] * BATCH


def test_copies_go_in_batches_of_whole_pages_with_an_event_after_each():
    st = StreamOrderedCopies()
    c = copier(st, batch_pages=BATCH, max_inflight=100)
    src, dst = Buf(100 * PAGE), Buf(100 * PAGE)
    ctypes.memmove(src.base, bytes(range(256)) * (100 * PAGE // 256), 100 * PAGE)
    half = PAGE // 2
    dsts = [dst.page(p) + h * half for p in range(100) for h in range(2)]  # two regions per page
    srcs = [src.page(p) + h * half for p in range(100) for h in range(2)]
    t = c.submit(dsts, srcs, [half] * 200, page_ends=[2 * (p + 1) for p in range(100)])
    assert st.batch_sizes == [64, 64, 64, 8] and t.batches == 4 and t.pages == 100 and t.nbytes == 100 * PAGE
    assert not c.done(t) and c.pending() == 4  # nothing ran yet
    c.wait(t)
    assert t.done and c.pending() == 0 and st.pending == [] and dst.read(0, 100 * PAGE) == src.read(0, 100 * PAGE)
    assert c.stats["batches"] == 4 and c.stats["copies"] == 200 and c.stats["paths"] == {"batched": 4}
    with pytest.raises(ValueError):
        kr.BatchCopier(7, engine=st, events=st, batch_pages=kr.MIN_BATCH_PAGES - 1)
    with pytest.raises(ValueError):
        c.submit([1, 2], [3, 4], [5, 6], page_ends=[2, 2])
    empty = c.submit([], [], [])
    assert empty.done and empty.batches == 0


@pytest.mark.parametrize("guarded", [True, False])
def test_a_reused_staging_region_is_rewritten_only_after_the_copies_reading_it_ran(guarded, monkeypatch):
    """One staging region, five rounds: stage (CPU), copy out (queued), give the region back. The pool's release
    waits for the copies still reading it. Without that wait (the ablation) the CPU rewrites bytes queued copies
    have yet to read, and the first pages get a later round's bytes -- finite, wrong, invisible to a NaN scan."""
    st = StreamOrderedCopies()
    c = copier(st, batch_pages=BATCH)
    staging, dst = Buf(BATCH * PAGE), Buf(5 * BATCH * PAGE)
    pool = kr.RegionPool([(staging.base, BATCH * PAGE)], [c])
    if not guarded:
        monkeypatch.setattr(c, "guard", lambda address, nbytes: 0)
    for i in range(5):
        region = pool.take(timeout=0)
        assert region is not None and pool.take(timeout=0) is None
        staging.write(0, bytes([i + 1]) * (BATCH * PAGE), st)
        c.submit(*one_batch(dst, staging, first_dst=i * BATCH))
        pool.release(region)
    c.drain()
    rounds_ok = [dst.read(i * BATCH * PAGE, BATCH * PAGE) == bytes([i + 1]) * (BATCH * PAGE) for i in range(5)]
    if guarded:
        assert st.violations == [] and all(rounds_ok)
    else:
        assert st.violations and not all(rounds_ok)


@pytest.mark.parametrize("gated", [True, False])
def test_a_check_area_is_read_only_after_the_copy_into_it_ran(gated):
    """A read-back: device pages -> the check area, then the mover hashes the check area. Told from `then` (after
    the copy ran), it sees the pages' bytes; told right after the submit (the ablation), it reads the area before
    the copy wrote it."""
    st = StreamOrderedCopies()
    c = copier(st)
    pages, check = Buf(BATCH * PAGE), Buf(BATCH * PAGE)
    want = bytes([0x5A]) * (BATCH * PAGE)
    ctypes.memmove(pages.base, want, len(want))
    seen = []

    def tell_mover(ticket=None):
        seen.append(check.read(0, BATCH * PAGE, st))

    t = c.submit(*one_batch(check, pages), then=tell_mover if gated else None)
    if gated:
        assert seen == []  # not before the copy ran
        c.wait(t)
        assert seen == [want] and st.violations == []
    else:
        tell_mover()
        c.wait(t)
        assert st.violations and seen[0] != want


def test_at_most_max_inflight_batches_are_queued_on_the_stream():
    st = StreamOrderedCopies()
    c = copier(st, batch_pages=BATCH, max_inflight=2)
    src, dst = Buf(10 * BATCH * PAGE), Buf(10 * BATCH * PAGE)
    n = 10 * BATCH
    t = c.submit([dst.page(k) for k in range(n)], [src.page(k) for k in range(n)], [PAGE] * n)
    assert st.calls == 10 and max(st.pending_at_call) == BATCH  # one batch queued when the next one is issued
    assert c.stats["inflight_waits"] == 8 and c.pending() == 2
    c.wait(t)
    assert st.pending == []


def test_a_callback_may_submit_on_the_same_copier_even_from_inside_a_submit():
    """A load's `then` issues its read-back on the same stream. With max_inflight 1 the next submit waits for the
    load's batch, so the callback runs on the submitting thread: it must not deadlock."""
    st = StreamOrderedCopies()
    c = copier(st, max_inflight=1)
    host, pages, check, sink = Buf(BATCH * PAGE), Buf(BATCH * PAGE), Buf(BATCH * PAGE), Buf(BATCH * PAGE)
    ctypes.memmove(host.base, b"\x42" * (BATCH * PAGE), BATCH * PAGE)
    readbacks = []

    def read_back(ticket):
        readbacks.append(c.submit(*one_batch(check, pages)))

    c.submit(*one_batch(pages, host), then=read_back)
    other = c.submit(*one_batch(sink, host))  # waits for the load's batch: read_back runs in here
    assert len(readbacks) == 1
    c.wait(readbacks[0])
    c.wait(other)
    assert check.read(0, BATCH * PAGE) == sink.read(0, BATCH * PAGE) == b"\x42" * (BATCH * PAGE)
    assert st.violations == []


def test_a_submit_that_fails_part_way_leaves_nothing_queued_and_runs_no_callback():
    st = StreamOrderedCopies(fail_on_call=3)
    c = copier(st, batch_pages=BATCH, max_inflight=100)
    src, dst = Buf(4 * BATCH * PAGE), Buf(4 * BATCH * PAGE)
    ctypes.memmove(src.base, b"\x11" * (4 * BATCH * PAGE), 4 * BATCH * PAGE)
    called = []
    n = 4 * BATCH
    with pytest.raises(RuntimeError, match="injected"):
        c.submit([dst.page(k) for k in range(n)], [src.page(k) for k in range(n)], [PAGE] * n, then=called.append)
    assert st.pending == [] and c.pending() == 0 and called == []  # drained before it raised
    assert dst.read(0, 2 * BATCH * PAGE) == b"\x11" * (2 * BATCH * PAGE)  # what was issued has run
    assert c.stats["errors"] == 1
    t = c.submit(*one_batch(dst, src))  # the copier stays usable
    c.wait(t)
    assert t.done and not t.error


def test_token_buckets_per_source_card_and_per_source_machine():
    clock = FakeClock()
    lim = kr.SourceLimits("m0", card_bps=25e9, machine_bps=60e9, burst_s=0.0, clock=clock)
    assert lim.reserve(None, 10**9) == 0 and lim.reserve(("m0", 3), 10**9) == 0  # this machine: never limited
    assert [lim.reserve(("m1", 0), 25 * 10**6) for _ in range(4)] == pytest.approx([0, 0.001, 0.002, 0.003])
    # three cards of one machine at once: the machine's 60 GB/s binds before any card's 25
    waits = [lim.reserve(("m2", card), 30 * 10**6) for _ in range(2) for card in range(3)]
    assert waits == pytest.approx([0, 0.0005, 0.001, 0.0015, 0.002, 0.0025])
    assert lim.stats["limited_bytes"] == 4 * 25 * 10**6 + 6 * 30 * 10**6 and lim.stats["waits"] == 8
    half = kr.SourceLimits("m0", share=0.5, burst_s=0.0, clock=clock)  # this process's half of each budget
    assert [half.reserve(("m1", 0), 25 * 10**6) for _ in range(2)] == pytest.approx([0, 0.002])
    with pytest.raises(ValueError):
        kr.SourceLimits("m0", share=0)


def test_a_machine_with_a_budget_of_its_own_is_paced_at_it():
    """set_machine_bps: one machine's bucket at its own rate (times this process's share), made anew -- also one
    made at the default before -- while the other machines keep the default."""
    clock = FakeClock()
    lim = kr.SourceLimits("m0", card_bps=1e12, machine_bps=10e9, share=0.5, burst_s=0.0, clock=clock)
    assert lim.reserve(("m1", 0), 10**6) == 0  # m1's bucket made at the default
    lim.set_machine_bps("m1", 2e9)
    assert [lim.reserve(("m1", 1), 10**6) for _ in range(2)] == pytest.approx([0, 0.001])  # 1 GB/s: 2 x 0.5
    assert [lim.reserve(("m2", 0), 10**6) for _ in range(2)] == pytest.approx([0, 0.0002])  # 5 GB/s: 10 x 0.5
    lim.set_machine_bps("m3", 4e9)  # before its first copy
    assert [lim.reserve(("m3", 1), 10**6) for _ in range(2)] == pytest.approx([0, 0.0005])
    assert lim.reserve(("m0", 0), 10**9) == 0  # this machine: never limited


def test_copies_of_a_remote_source_are_paced_batch_by_batch_and_local_ones_are_not():
    clock = FakeClock()
    st = StreamOrderedCopies()
    lim = kr.SourceLimits("m0", card_bps=1e9, machine_bps=10e9, burst_s=0.0, clock=clock)
    c = kr.BatchCopier(7, engine=st, events=st, limits=lim, batch_pages=BATCH, max_inflight=100, sleep=clock.sleep)
    src, dst = Buf(4 * BATCH * PAGE), Buf(4 * BATCH * PAGE)
    n = 4 * BATCH
    copies = ([dst.page(k) for k in range(n)], [src.page(k) for k in range(n)], [PAGE] * n)
    t = c.submit(*copies, source=("m1", 2))
    batch_s = BATCH * PAGE / 1e9
    assert clock.slept == pytest.approx([batch_s] * 3) and t.rate_wait_s == pytest.approx(3 * batch_s)
    local = c.submit(*copies, source=None)
    assert len(clock.slept) == 3 and local.rate_wait_s == 0
    c.drain()


def test_an_engine_that_takes_arrays_gets_each_batch_as_numpy_arrays():
    """No Python object per copy: an engine declaring `takes_arrays` gets the batch's int64 arrays as they are (the
    generation pre-copy's driver batch call); the default engine keeps getting lists."""
    import numpy as np

    class Recording(StreamOrderedCopies):
        def copy(self, dsts, srcs, sizes, stream):
            self.types = (type(dsts), type(srcs), type(sizes))
            return super().copy(dsts, srcs, sizes, stream)

    class Arrays(Recording):
        takes_arrays = True

    src, dst = Buf(BATCH * PAGE), Buf(BATCH * PAGE)
    for engine, want in ((Arrays(), np.ndarray), (Recording(), list)):
        c = kr.BatchCopier(7, engine=engine, events=engine, batch_pages=BATCH)
        src.write(0, bytes(range(256)) * (BATCH * PAGE // 256), engine)
        c.wait(c.submit(*one_batch(dst, src)))
        assert engine.types == (want, want, want) and dst.read(0, BATCH * PAGE) == src.read(0, BATCH * PAGE)


def test_the_default_engine_is_l1_peer_copy_engine():
    c = kr.BatchCopier(7, events=StreamOrderedCopies())
    assert type(c._engine).__name__ == "CopyEngine" and type(c._engine).__module__.endswith("l1_peer.fabric")


def test_region_pool_hands_out_free_regions_only():
    st = StreamOrderedCopies()
    c = copier(st)
    buf = Buf(2 * PAGE)
    pool = kr.RegionPool([(buf.base, PAGE), (buf.base + PAGE, PAGE)], [c])
    a, b = pool.take(timeout=0), pool.take(timeout=0)
    assert {a.index, b.index} == {0, 1} and pool.take(timeout=0) is None and pool.in_use() == 2
    pool.release(a)
    with pytest.raises(KeyError):
        pool.release(a)
    assert pool.take(timeout=0) == a


def owner_arena(machine: str, drv: FakeCuMemDriver) -> ka.CuMemArena:
    return ka.CuMemArena.create(machine, {0: 2 * SEG, 1: SEG}, devices_by_numa={0: [0, 1], 1: [2]},
                                segment_bytes=SEG, driver=drv)


def test_other_machines_arenas_are_imported_in_the_background_and_not_yet_is_never_absent():
    m1, m2 = owner_arena("m1", FakeCuMemDriver()), ka.AnonArena.create("m2", {0: SEG}, segment_bytes=SEG, lock=False)
    drv = FakeCuMemDriver()
    remote = kr.RemoteArenas("m0", device=3, importer=lambda e: ka.import_export(e, handle="fabric", device=3,
                                                                                 driver=drv), start=False)
    try:
        g = Grains("m1", 0, 1, 2, 2)
        with pytest.raises(kr.NotReady):
            remote.address(g)  # not offered yet
        assert remote.offer({"m0": {"kind": "cumem"}, "m1": m1.export(), "m2": m2.export()}) == 1
        with pytest.raises(kr.NotReady):
            remote.address(g)  # offered, not imported yet
        with pytest.raises(ka.ArenaError, match="network path") as refused:
            remote.address(Grains("m2", 0, 0, 0, 1))
        assert not isinstance(refused.value, kr.NotReady)  # a private arena of another machine: a real "no"
        assert remote.import_pending() == 1 and remote.wait(["m1"], timeout=0)
        m1.view(g)[:4] = b"m1m1"
        assert ctypes.string_at(remote.address(g), 4) == b"m1m1"  # this GPU's mapping of m1's host memory
        assert remote.spans([g]) == [(remote.address(g), 2 * GRAIN_BYTES)]
        assert remote.source(g) == ("m1", 1) and remote.source(Grains("m1", 1, 0, 0, 1)) == ("m1", 2)
        assert remote.offer({"m1": m1.export()}) == 0  # the same export again: nothing to do
        remote.offer({"m1": dict(m1.export(), pid=12345)})
        assert "restarted" in remote.failed["m1"]
        assert not remote.wait(["m1", "m9"], timeout=0)
    finally:
        remote.close()
        m1.close()
        m2.close()
    assert drv.live()["maps"] == 0 and drv.live()["vas"] == 0


def test_the_background_thread_imports_and_retries():
    m1 = owner_arena("m1", FakeCuMemDriver())
    drv, attempts = FakeCuMemDriver(), []

    def flaky(export):
        attempts.append(1)
        if len(attempts) == 1:
            raise ka.ArenaError("cuMemImportFromShareableHandle(FABRIC) failed: CUDA_ERROR_NOT_READY")
        return ka.import_export(export, handle="fabric", device=0, driver=drv)

    remote = kr.RemoteArenas("m0", device=0, importer=flaky, backoff_s=0.001)
    try:
        remote.offer({"m1": m1.export()})
        assert remote.wait(["m1"], timeout=10)
        assert len(attempts) == 2 and "m1" in remote.import_s and "m1" not in remote.failed
        local = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
        remote.set_local(local)
        assert remote.source(Grains("m0", 0, 0, 0, 1)) is None
        assert remote.address(Grains("m0", 0, 0, 3, 1)) == local.address(Grains("m0", 0, 0, 3, 1))
    finally:
        remote.close()
        local.close()
        m1.close()


def test_a_window_page_whose_regions_straddle_two_grain_runs_takes_one_copy_per_piece():
    e4m3, bf16 = 3014656, 655360  # the Muse Spark window page: 2.875 MiB e4m3 + 0.625 MiB BF16 = 7 grains
    regions = [(0x10000000, e4m3), (0x20000000, bf16)]
    runs = [(0x90000000, 6 * GRAIN_BYTES), (0xA0000000, GRAIN_BYTES)]  # the free list had no 7 in a row
    tail = 6 * GRAIN_BYTES - e4m3
    load = list(zip(*kr.page_copies(regions, runs, to_host=False)))
    assert load == [(0x10000000, 0x90000000, e4m3), (0x20000000, 0x90000000 + e4m3, tail),
                    (0x20000000 + tail, 0xA0000000, bf16 - tail)]
    save = list(zip(*kr.page_copies(regions, runs, to_host=True)))
    assert save == [(s, d, n) for d, s, n in load]
    d, s, z, ends = kr.plan_copies([(regions, runs), (regions, [(0xB0000000, 7 * GRAIN_BYTES)])], to_host=False)
    assert ends == [3, 5] and sum(z) == 2 * (e4m3 + bf16)
    with pytest.raises(ka.ArenaError):
        kr.page_copies(regions, [(0x90000000, 6 * GRAIN_BYTES)], to_host=False)  # 6 grains cannot hold the page


def test_a_machines_host_and_device_arenas_resolve_by_location_and_local_hbm_reads_are_paced():
    """Machine m1 exports its host arena (the mover's) and a device arena (a rank's HBM on GPU 2); on this machine
    m0 one rank owns GPU 0's device arena and another rank's GPU 1 arena is offered like any other."""
    m1_host = owner_arena("m1", FakeCuMemDriver())
    m1_dev = ka.CuMemDeviceArena.create("m1", 2, 8 << 20, driver=FakeCuMemDriver())
    m0_dev1 = ka.CuMemDeviceArena.create("m0", 1, 8 << 20, driver=FakeCuMemDriver())
    owned = ka.CuMemDeviceArena.create("m0", 0, 8 << 20, driver=FakeCuMemDriver())
    local = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    drv = FakeCuMemDriver()
    remote = kr.RemoteArenas("m0", device=0, start=False,
                             importer=lambda e: ka.import_export(e, handle="fabric", device=0, driver=drv))
    try:
        remote.set_local(local)
        remote.add_owned(owned)
        exports = {"m1": m1_host.export(), "m1/gpu2": m1_dev.export(), "whatever": m0_dev1.export(),
                   "m0/gpu0": owned.export()}
        assert kr.arena_id(m1_dev.export()) == "m1/gpu2" and kr.arena_id(m1_host.export()) == "m1"
        assert remote.offer(exports) == 3  # this process's own device arena is not imported again
        g1 = Grains("m1", ka.device_location(2), 0, 3, 2)
        with pytest.raises(kr.NotReady):
            remote.address(g1)
        assert not remote.wait(["m1"], timeout=0)
        assert remote.import_pending() == 3 and remote.wait(["m1", "m0"], timeout=0)
        ctypes.memmove(m1_dev.address(g1), b"m1-hbm", 6)
        assert ctypes.string_at(remote.address(g1), 6) == b"m1-hbm"
        g0 = Grains("m0", ka.device_location(1), 0, 0, 1)
        ctypes.memmove(m0_dev1.address(g0), b"gpu1", 4)
        assert ctypes.string_at(remote.address(g0), 4) == b"gpu1"
        own = Grains("m0", ka.device_location(0), 0, 1, 1)
        assert remote.address(own) == owned.address(own)  # resolved in place, no import
        host1, host0 = Grains("m1", 1, 0, 2, 2), Grains("m0", 0, 0, 1, 1)
        assert remote.address(host0) == local.address(host0)
        assert remote.source(host1) == ("m1", 2) and remote.source(host0) is None
        assert remote.source(g1) == ("m1", 2, "hbm") and remote.source(g0) == ("m0", 1, "hbm")
        assert remote.source(own) == ("m0", 0, "hbm")
        clock = FakeClock()
        lim = kr.SourceLimits("m0", card_bps=1e9, machine_bps=1e10, burst_s=0.0, clock=clock)
        assert lim.reserve(remote.source(host0), 10**9) == 0 and lim.reserve(remote.source(host0), 10**9) == 0
        assert lim.reserve(remote.source(g0), 10**8) == 0 and lim.reserve(remote.source(g0), 10**8) == pytest.approx(
            0.1)  # GPU 1's NVLink on this machine: paced by its card
    finally:
        remote.close()
        assert drv.live()["maps"] == 0  # the three imports went; the owned and the local arenas are their owners'
        assert owned.address(Grains("m0", ka.device_location(0), 0, 0, 1)) and local.address(Grains("m0", 0, 0, 0, 1))
        for a in (m1_host, m1_dev, m0_dev1, owned, local):
            a.close()


def test_a_device_arena_that_cannot_be_imported_is_a_refusal_and_a_restarted_owner_is_caught():
    dev = ka.CuMemDeviceArena.create("m1", 3, 8 << 20, driver=FakeCuMemDriver())

    def refuse(export):
        raise ka.ArenaError("cuMemImportFromShareableHandle(FABRIC) failed: CUDA_ERROR_NOT_PERMITTED")

    remote = kr.RemoteArenas("m0", device=0, start=False, importer=refuse, backoff_s=0)
    try:
        assert remote.offer({"m1/gpu3": dev.export()}) == 1 and remote.import_pending() == 1
        g = Grains("m1", ka.device_location(3), 0, 0, 1)
        with pytest.raises(ka.ArenaError, match="NOT_PERMITTED") as refused:
            remote.address(g)
        assert not isinstance(refused.value, kr.NotReady) and not remote.wait(["m1"], timeout=0)
        remote.offer({"m1/gpu3": dict(dev.export(), pid=4321)})
        assert "rank restarted" in remote.failed["m1/gpu3"]
    finally:
        remote.close()
        dev.close()
