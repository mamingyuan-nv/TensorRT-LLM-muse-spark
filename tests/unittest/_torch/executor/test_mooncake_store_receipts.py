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
"""TRTLLM_MOONCAKE_STORE_CHECKSUM_RECEIPTS: page objects are exactly their payload; the checksum travels in the name
of an 8-byte receipt "<page key>#c<fold>" (worker.py), which the pool evictor removes with the page (eviction.py).

CPU only: the save path over a host ring and a fake pool (receipts first, pages only behind a landed receipt, a failed
page's receipt retracted, receipts announced to the evictor), the load-side receipt check given the sums (the device
sums are covered by test_mooncake_store_nonfinite_scan.py), the host-bytes check put-verify uses, and the evictor's
reclamation (after the page, never before; leased receipts retried; retired windows swept; several writers).
"""

import ctypes
import json
import struct
import threading
import types
from collections import OrderedDict

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W

pytestmark = pytest.mark.cpu_only

U64 = (1 << 64) - 1
REGIONS = (64, 32)  # bytes per region of a test page: an FP8-like and a BF16-like region
PAGE = sum(REGIONS)
PREFIX = "ns/m~R/w1r0/lg1/t4b96"


# ---- helpers ---------------------------------------------------------------------------------------------------------


def page_bytes(seed: int) -> bytes:
    g = torch.Generator().manual_seed(seed)
    return bytes(torch.randint(0, 256, (PAGE,), dtype=torch.uint8, generator=g).tolist())


def content_sums(data: bytes):
    """The device sums of one page, on the CPU (`region_checksum_reference`, word index from the page start)."""
    out, offset = [], 0
    for size in REGIONS:
        region = torch.frombuffer(bytearray(data[offset:offset + size]), dtype=torch.uint8)
        out.append(W.region_checksum_reference(region, offset // 8))
        offset += size
    return out


def fold_of(data: bytes) -> int:
    return W.fold_checksum(content_sums(data))


def block_hash(i: int) -> bytes:
    return bytes([i]) * 16


def page_key(i: int) -> str:
    return f"{PREFIX}/{block_hash(i).hex()}"


class Pool:
    """Objects by key (bytes copied from the source address at put). Put refuses keys in `refuse`; remove refuses
    keys in `leased`; an existing key is reported stored (Mooncake's put of an existing key answers success)."""

    def __init__(self, objects=None, refuse=(), leased=()):
        self.objects = dict(objects or {})
        self.refuse = set(refuse)
        self.leased = set(leased)
        self.calls = []
        self.fail_exist = False

    def batch_is_exist(self, keys):
        if self.fail_exist:
            raise RuntimeError("master unreachable")
        self.calls.append(("exist", list(keys)))
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, config=None):
        self.calls.append(("put", list(keys), config))
        out = []
        for key, (address,), (size,) in zip(keys, addresses, sizes):
            if key in self.refuse:
                out.append(-200)
                continue
            self.objects.setdefault(key, ctypes.string_at(address, size))
            out.append(0)
        return out

    def remove(self, key):
        return self.batch_remove([key])[0]

    def batch_remove(self, keys, force=False):
        self.calls.append(("remove", list(keys)))
        out = []
        for key in keys:
            if key in self.leased:
                out.append(eviction.OBJECT_HAS_LEASE)
            elif key not in self.objects:
                out.append(eviction.OBJECT_NOT_FOUND)
            else:
                del self.objects[key]
                out.append(0)
        return out


class Publisher:
    def __init__(self):
        self.sent = []

    def receipts(self, entries):
        self.sent.extend(entries)


def bind(stub, *names):
    for name in names:
        setattr(stub, name, types.MethodType(getattr(W.MooncakeStoreConnectorWorker, name), stub))
    return stub


def saver(pool, publisher=None, config=None):
    stub = types.SimpleNamespace(
        _rank=0, _scan_lock=threading.Lock(), _digest_file=None, _batch_size=64, _store=pool,
        _bad_keys=OrderedDict(), _tombstones=False, _tombstones_seen=False, _rewritten_tombstones=set(),
        _put_verifier=None, _num_save_threads=1, _receipts=True, _receipt_config=config,
        endpoint_publisher=publisher, _trailer_regions=2, _checksum=True,
        _scan_totals={"rc_written": 0, "rc_put_failed": 0, "rc_retracted": 0, "rc_probe_failed": 0},
    )
    return bind(stub, "_put_receipts", "_retract_receipts", "_publish_receipts", "_receipt_names", "_tombstones_live",
                "_rewrite_bad_keys", "_drop_tombstones", "_write_receipts", "_put_snapshot")


class Ring:
    """A host "ring" holding pages back to back, each followed by the 8 bytes of its receipt."""

    def __init__(self, pages):
        self.buffer = ctypes.create_string_buffer((PAGE + W.RECEIPT_BYTES) * len(pages))
        self.base = ctypes.addressof(self.buffer)
        self.addresses = []
        for i, data in enumerate(pages):
            address = self.base + i * (PAGE + W.RECEIPT_BYTES)
            ctypes.memmove(address, data, PAGE)
            self.addresses.append(address)


def snapshot_of(pages, ids, keep=None):
    """A copy-on-save snapshot of `pages` (stored under page_key(ids[i])) with their sums, before `_write_receipts`."""
    ring = Ring(pages)
    sums = [v for data in pages for v in content_sums(data)]
    snap = W._Snapshot(offset=0, keys=[page_key(i) for i in ids], addresses=list(ring.addresses),
                       sizes=[PAGE] * len(pages), meta=None)
    snap.payload = tuple([PAGE] * len(pages))
    snap.region_sizes = tuple(REGIONS for _ in pages)
    snap.checksums = torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in sums], dtype=torch.int64)
    snap.page_ids = tuple((1, block_hash(i)) for i in ids)
    snap.page_requests = tuple(7 for _ in pages)
    snap._ring = ring  # keep the buffer alive
    return snap


# ---- fold / names ----------------------------------------------------------------------------------------------------


def test_fold_is_the_directory_fold_and_order_sensitive():
    sums = [0x1234, 0xFFFF_FFFF_FFFF_FFFF]
    expected = 0
    for r, value in enumerate(sums):
        x = (value ^ (r * 0x9E3779B97F4A7C15)) & U64
        x ^= x >> 31
        x = (x * 0xBF58476D1CE4E5B9) & U64
        x ^= x >> 27
        x = (x * 0x94D049BB133111EB) & U64
        x ^= x >> 31
        expected = (expected + x) & U64
    assert W.fold_checksum(sums) == expected
    assert W.fold_checksum(sums[::-1]) != expected  # region order matters
    assert W.receipt_key("a/b", 0xAB) == "a/b#c00000000000000ab"
    assert W.receipt_key("a/b", -1) == "a/b#cffffffffffffffff"


def test_evictor_env_name_matches_the_scheduler():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import EVICTOR_ENV

    assert W._EVICTOR_ENV == EVICTOR_ENV


def test_receipts_are_the_default_and_pinned_only_with_an_evictor(monkeypatch):
    layout = types.SimpleNamespace(groups=[types.SimpleNamespace(regions=[1, 2]), types.SimpleNamespace(regions=[1])])
    monkeypatch.setenv(W.COPY_ON_SAVE_ENV, "1")
    for name in (W.CHECKSUM_ENV, W.RECEIPTS_ENV, W.RECEIPT_PIN_ENV, W._EVICTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    stub = types.SimpleNamespace(_rank=0, _receipt_pin_wanted=W.MooncakeStoreConnectorWorker._receipt_pin_wanted)
    W.MooncakeStoreConnectorWorker._decide_checksum(stub, layout)
    assert stub._checksum and stub._receipts and stub._trailer_bytes == 0 and stub._ring_tail == W.RECEIPT_BYTES
    assert stub._trailer_regions == 2 and not stub._receipt_pinned and stub._receipt_config is None
    monkeypatch.setenv(W._EVICTOR_ENV, "file:/x")
    W.MooncakeStoreConnectorWorker._decide_checksum(stub, layout)
    assert stub._receipt_pinned
    monkeypatch.setenv(W.RECEIPT_PIN_ENV, "0")
    W.MooncakeStoreConnectorWorker._decide_checksum(stub, layout)
    assert not stub._receipt_pinned
    monkeypatch.setenv(W.RECEIPTS_ENV, "0")  # the in-object trailer, as in 3883e2bf16
    W.MooncakeStoreConnectorWorker._decide_checksum(stub, layout)
    assert stub._checksum and not stub._receipts and stub._trailer_bytes == 24 and stub._ring_tail == 24
    monkeypatch.setenv(W.CHECKSUM_ENV, "0")
    W.MooncakeStoreConnectorWorker._decide_checksum(stub, layout)
    assert not stub._checksum and not stub._receipts and stub._ring_tail == 0


# ---- save path -------------------------------------------------------------------------------------------------------


def test_save_writes_receipts_first_then_whole_pages():
    pages = [page_bytes(1), page_bytes(2)]
    pool, publisher = Pool(), Publisher()
    stub = saver(pool, publisher, config="PINNED")
    snap = snapshot_of(pages, [1, 2])
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    assert snap.folds == (fold_of(pages[0]), fold_of(pages[1]))
    # The fold is the receipt's 8 bytes, right after the payload in the ring.
    assert struct.unpack("<Q", ctypes.string_at(snap.addresses[1] + PAGE, 8))[0] == snap.folds[1]
    written, present, nbytes = stub._put_snapshot(snap)
    assert (written, present, nbytes) == (2, 0, 2 * PAGE)
    puts = [c for c in pool.calls if c[0] == "put"]
    assert [c[1] for c in puts] == [[W.receipt_key(page_key(i), f) for i, f in zip((1, 2), snap.folds)],
                                    [page_key(1), page_key(2)]]
    assert puts[0][2] == "PINNED" and puts[1][2] is None  # only the receipts carry the pin config
    assert pool.objects[page_key(1)] == pages[0] and len(pool.objects[page_key(2)]) == PAGE  # exactly the payload
    assert publisher.sent == [(1, block_hash(1), snap.folds[0]), (1, block_hash(2), snap.folds[1])]
    assert stub._scan_totals["rc_written"] == 2


def test_a_page_whose_receipt_did_not_land_is_not_put():
    pages = [page_bytes(3), page_bytes(4)]
    snap = snapshot_of(pages, [3, 4])
    pool = Pool(refuse={W.receipt_key(page_key(4), fold_of(pages[1]))})
    stub = saver(pool, Publisher())
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    written, present, _ = stub._put_snapshot(snap)
    assert (written, present) == (1, 0)
    assert page_key(3) in pool.objects and page_key(4) not in pool.objects
    assert stub._scan_totals["rc_put_failed"] == 1 and stub.endpoint_publisher.sent == [(1, block_hash(3),
                                                                                        snap.folds[0])]


def test_a_failed_page_put_retracts_its_receipt():
    pages = [page_bytes(5), page_bytes(6)]
    snap = snapshot_of(pages, [5, 6])
    pool = Pool(refuse={page_key(6)})
    stub = saver(pool, Publisher())
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    written, _, _ = stub._put_snapshot(snap)
    assert written == 1
    assert W.receipt_key(page_key(6), snap.folds[1]) not in pool.objects  # retracted
    assert W.receipt_key(page_key(5), snap.folds[0]) in pool.objects
    assert stub._scan_totals["rc_retracted"] == 1 and [e[1] for e in stub.endpoint_publisher.sent] == [block_hash(5)]


def test_dedupe_skips_stored_pages_and_their_receipts():
    pages = [page_bytes(7), page_bytes(8)]
    snap = snapshot_of(pages, [7, 8])
    pool = Pool(objects={page_key(7): b"x" * PAGE})
    stub = saver(pool, Publisher())
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    assert stub._put_snapshot(snap)[:2] == (1, 1)
    assert not any(key.startswith(page_key(7) + W.RECEIPT_SEPARATOR) for key in pool.objects)


def test_a_tombstoned_key_is_rewritten_with_a_receipt_of_the_new_bytes():
    pages = [page_bytes(9)]
    snap = snapshot_of(pages, [9])
    old = W.receipt_key(page_key(9), 0x1111)
    pool = Pool(objects={page_key(9): b"bad" * 32, page_key(9) + W.TOMBSTONE_SUFFIX: b"\1" * 8, old: b"\0" * 8})
    stub = saver(pool, Publisher())
    stub._tombstones = stub._tombstones_seen = True
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    assert stub._put_snapshot(snap)[:2] == (1, 0)
    assert pool.objects[page_key(9)] == pages[0] and W.receipt_key(page_key(9), snap.folds[0]) in pool.objects
    assert page_key(9) + W.TOMBSTONE_SUFFIX not in pool.objects
    assert old in pool.objects  # the old version's receipt is harmless (it names bytes no longer stored); evictor's


def test_refuse_nonfinite_keeps_folds_and_page_ids_aligned():
    snap = W._Snapshot(offset=0, keys=["a", "b", "c"], addresses=[1, 2, 3], sizes=[8, 8, 8], meta=None,
                       scan_pages=(0, 1, 2), scan_counts=torch.tensor([0, 3, 0], dtype=torch.int32),
                       page_requests=(1, 1, 1))
    snap.payload, snap.region_sizes = (8, 8, 8), ((8,), (8,), (8,))
    snap.folds, snap.page_ids = (10, 11, 12), ((1, b"a"), (1, b"b"), (1, b"c"))
    stub = types.SimpleNamespace(_rank=0, _scan_lock=threading.Lock(),
                                 _scan_totals={k: 0 for k in ("saves", "saves_bad", "save_pages_bad", "save_bytes",
                                                              "forks", "forks_refused")})
    out = W.MooncakeStoreConnectorWorker._refuse_nonfinite(stub, snap)
    assert out.keys == ["a", "c"] and out.folds == (10, 12) and out.page_ids == ((1, b"a"), (1, b"c"))
    assert out.region_sizes == ((8,), (8,))


# ---- load path (given the device sums) -------------------------------------------------------------------------------


def loader(pool):
    stub = types.SimpleNamespace(_rank=0, _store=pool, _trailer_regions=2, _probe_chunk=2, _probe_pool=None)
    return bind(stub, "_receipts_present", "_check_receipts", "_describe_receipt_misses")


def sums_of(pages):
    return [v for data in pages for v in content_sums(data)]


def test_load_passes_only_bytes_some_writer_put_under_that_key():
    good = [page_bytes(20), page_bytes(21), page_bytes(22)]
    keys = [page_key(20), page_key(21), page_key(22)]
    pool = Pool(objects={W.receipt_key(k, fold_of(p)): b"" for k, p in zip(keys, good)})
    stub = loader(pool)
    sizes = [list(REGIONS)] * 3
    folds, missing, unverified = stub._check_receipts(keys, sizes, sums_of(good))
    assert missing == {} and unverified == 0 and folds == [fold_of(p) for p in good]
    stale = bytearray(good[1])
    stale[40:48] = page_bytes(99)[40:48]  # 8 stale finite bytes
    loaded = [good[1], bytes(stale), good[2]]  # page 0 holds page 1's whole object (foreign), page 1 is stale
    _, missing, unverified = stub._check_receipts(keys, sizes, sums_of(loaded))
    assert sorted(missing) == [0, 1] and unverified == 0
    assert len([c for c in pool.calls if c[0] == "exist"]) == 4  # chunks of _probe_chunk names


def test_two_writers_of_one_key_both_verify():
    """C8q: a second writer put the same key with different bytes; the object holds the winner's bytes. Each writer
    left its own receipt, so whichever bytes the object holds verify -- and no third version does."""
    a, b = page_bytes(30), page_bytes(31)
    key = page_key(30)
    pool = Pool(objects={W.receipt_key(key, fold_of(a)): b"", W.receipt_key(key, fold_of(b)): b""})
    stub = loader(pool)
    for data in (a, b):
        assert stub._check_receipts([key], [list(REGIONS)], sums_of([data]))[1] == {}
    assert stub._check_receipts([key], [list(REGIONS)], sums_of([page_bytes(32)]))[1] == {0: [0, 1]}


def test_failed_receipt_call_is_unverified_not_bad():
    pool = Pool()
    pool.fail_exist = True
    _, missing, unverified = loader(pool)._check_receipts([page_key(1)], [list(REGIONS)], sums_of([page_bytes(1)]))
    assert missing == {} and unverified == 1


def test_miss_diagnosis_names_permutations_and_zero_sums():
    pages = [page_bytes(40), page_bytes(41), page_bytes(42)]
    keys = [page_key(40), page_key(41), page_key(42)]
    pool = Pool(objects={W.receipt_key(k, fold_of(p)): b"" for k, p in zip(keys, pages)})
    stub = loader(pool)
    got = sums_of([pages[1], pages[0]]) + [0, 0]  # pages 0 and 1 swapped; page 2 summed as zeros
    folds, missing, _ = stub._check_receipts(keys, [list(REGIONS)] * 3, got)
    assert sorted(missing) == [0, 1, 2]
    text = stub._describe_receipt_misses(keys, [list(REGIONS)] * 3, got, folds, missing)
    assert "1 of 3 with all-zero computed sums" in text and "2 holding another page of this load" in text
    assert f"page 0 ({keys[0]}) holds page 1's bytes ({keys[1]})" in text


def test_object_consistency_on_host_bytes_with_receipts():
    data = page_bytes(50)
    key = "x/lg0/t32b96/k"
    pool = Pool(objects={W.receipt_key(key, fold_of(data)): b""})
    stub = types.SimpleNamespace(
        _checksum=True, _receipts=True, _trailer_bytes=0, _trailer_regions=2, _store=pool,
        _addressing=types.SimpleNamespace(layer_group_ids=(0,), buffers=lambda g, i: ([0, 64], list(REGIONS))),
    )
    check = W.MooncakeStoreConnectorWorker._object_consistent
    assert check(stub, key, data) is True
    assert check(stub, "x/lg0/t32b96/other", data) is False  # no receipt for these bytes under another key
    assert check(stub, key, data[:10] + bytes([data[10] ^ 1]) + data[11:]) is False
    assert check(stub, "x/lg7/t32b96/k", data) is None
    pool.fail_exist = True
    assert check(stub, key, data) is None


# ---- evictor -------------------------------------------------------------------------------------------------------


WIN, FA = 0, 1
NS = {WIN: "ns/m~R/w1r0/lg0/t4b30", FA: "ns/m~R/w1r0/lg1/t4b64"}


def hashes_of(n, base=0):
    return [bytes([base + i]) * 16 for i in range(n)]


def evictor_with(pool, fill=(950, 1000), **kwargs):
    state = {"fill": fill}
    clock = types.SimpleNamespace(now=1000.0)
    evictor = eviction.PoolEvictor(lambda keys: pool.batch_remove(keys, False), lambda: state["fill"], high=0.9,
                                   low=0.8, clock=lambda: clock.now, **kwargs)
    return evictor, state, clock


def index_end(evictor, hashes, end, window, gc_end=0):
    frames = eviction.endpoint_message(
        end_block=end, resume_block=0, hashes=hashes, unit_blocks={WIN: window}, commit={WIN: window[-1]},
        namespaces=NS, bytes_per_page={WIN: 30, FA: 64}, window_groups=(WIN,), tokens_per_block=4, clean=True,
        gc_end=gc_end, rank=0,
    )
    evictor.receive(json.loads(frames[1]), frames[2])


def announce(evictor, entries):
    frames = eviction.receipts_message(entries=entries, namespaces=NS, rank=3)
    assert frames[0] == eviction.RECEIPT_MAGIC
    evictor.receive_receipts(json.loads(frames[1]), frames[2])


def key_of(group, h):
    return f"{NS[group]}/{h.hex()}"


def rkey(group, h, fold):
    return W.receipt_key(key_of(group, h), fold)


def stored_end(pool, hashes, end, window, fold=lambda g, i: 1000 * g + i):
    """Pages and receipts of one stored end in the pool, and its receipt entries."""
    entries = []
    for i in range(end):
        pool.objects[key_of(FA, hashes[i])] = b"f"
        pool.objects[rkey(FA, hashes[i], fold(FA, i))] = b"r"
        entries.append((FA, hashes[i], fold(FA, i)))
    for i in window:
        pool.objects[key_of(WIN, hashes[i])] = b"w"
        pool.objects[rkey(WIN, hashes[i], fold(WIN, i))] = b"r"
        entries.append((WIN, hashes[i], fold(WIN, i)))
    return entries


def test_receipts_message_roundtrip_skips_bad_records():
    entries = [(1, b"\1" * 16, U64), (0, b"\2" * 16, 5), (300, b"\3" * 16, 1), (1, b"\4" * 15, 1)]
    frames = eviction.receipts_message(entries=entries, namespaces=NS, rank=2)
    header = json.loads(frames[1])
    assert header["n"] == 2 and header["rank"] == 2 and header["ns"] == {str(g): p for g, p in NS.items()}
    assert eviction.parse_receipts(frames[2]) == [(1, b"\1" * 16, U64), (0, b"\2" * 16, 5)]


def test_evicting_an_end_removes_its_receipts_after_its_pages():
    pool = Pool()
    hashes = hashes_of(3)
    entries = stored_end(pool, hashes, 3, [2])
    evictor, _, _ = evictor_with(pool)
    index_end(evictor, hashes, 3, [2])
    announce(evictor, entries)
    assert len(evictor.receipts) == 4
    evictor.run_pass()
    removes = [c[1] for c in pool.calls if c[0] == "remove"]
    # Every receipt removal comes after the removal that took its page, in its own call.
    for group, h, fold in entries:
        page_call = next(n for n, keys in enumerate(removes) if key_of(group, h) in keys)
        receipt_call = next(n for n, keys in enumerate(removes) if rkey(group, h, fold) in keys)
        assert receipt_call > page_call
    assert pool.objects == {} and evictor.receipts == {} and evictor.receipt_stats["removed"] == 4


def test_a_leased_page_keeps_its_receipts_and_a_leased_receipt_is_retried():
    pool = Pool()
    hashes = hashes_of(2, base=10)
    entries = stored_end(pool, hashes, 2, [1])
    pool.leased = {key_of(FA, hashes[0]), rkey(FA, hashes[1], 1001)}
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 2, [1])
    announce(evictor, entries)
    evictor.run_pass()
    assert key_of(FA, hashes[0]) in pool.objects and rkey(FA, hashes[0], 1000) in pool.objects  # page in use: kept
    assert rkey(FA, hashes[1], 1001) in pool.objects and rkey(FA, hashes[1], 1001) in evictor.garbage
    assert key_of(FA, hashes[0]) in evictor.garbage
    pool.leased = set()
    state["fill"] = (0, 1000)
    clock.now += eviction.GARBAGE_RETRY_S + 1
    evictor.run_pass()
    assert pool.objects == {} and evictor.receipts == {}


def test_a_page_already_gone_still_takes_its_receipts():
    pool = Pool()
    hashes = hashes_of(2, base=20)
    entries = stored_end(pool, hashes, 2, [1])
    del pool.objects[key_of(FA, hashes[0])]  # the master evicted it, or a load removed it as bad
    evictor, _, _ = evictor_with(pool)
    index_end(evictor, hashes, 2, [1])
    announce(evictor, entries)
    evictor.run_pass()
    assert pool.objects == {} and evictor.receipt_stats["removed"] == 3 + 0 and evictor.receipts == {}


def test_every_writers_receipt_goes_with_the_page():
    pool = Pool()
    hashes = hashes_of(1, base=30)
    entries = stored_end(pool, hashes, 1, [0])
    pool.objects[rkey(FA, hashes[0], 77)] = b"r"  # a second writer's receipt for the same key
    evictor, _, _ = evictor_with(pool)
    index_end(evictor, hashes, 1, [0])
    announce(evictor, entries)
    announce(evictor, [(FA, hashes[0], 77)])
    announce(evictor, [(FA, hashes[0], 77)])  # announced twice: kept once
    assert evictor.receipts[next(iter(evictor.receipts))] == (1000, 77)
    evictor.run_pass()
    assert pool.objects == {}


def test_a_receipt_put_again_leaves_the_garbage():
    pool = Pool()
    hashes = hashes_of(1, base=40)
    entries = stored_end(pool, hashes, 1, [0])
    pool.leased = {rkey(FA, hashes[0], 1000)}
    evictor, _, _ = evictor_with(pool)
    index_end(evictor, hashes, 1, [0])
    announce(evictor, entries)
    evictor.run_pass()
    assert rkey(FA, hashes[0], 1000) in evictor.garbage
    announce(evictor, [(FA, hashes[0], 1000)])  # the page was put again with the same bytes: its receipt is live
    assert rkey(FA, hashes[0], 1000) not in evictor.garbage


def test_windows_the_endpoint_gc_retires_are_swept_with_their_receipts():
    pool = Pool()
    hashes = hashes_of(6, base=50)
    # End 3 with window [1, 2]; then end 6 resumed from it, window [4, 5], gc_end 3: the worker removes pages 1, 2.
    entries = stored_end(pool, hashes, 3, [1, 2])
    entries += stored_end(pool, hashes, 6, [4, 5])
    evictor, state, clock = evictor_with(pool, fill=(0, 1000), receipt_sweep_s=60.0)
    index_end(evictor, hashes, 3, [1, 2])
    announce(evictor, entries)
    index_end(evictor, hashes, 6, [2, 4, 5], gc_end=3)  # window page 2 is still held by the new end
    assert [page for _, page in evictor.receipt_sweep] == [bytes(2) + hashes[1], bytes(2) + hashes[2]]
    del pool.objects[key_of(WIN, hashes[1])]  # the worker's endpoint GC removed it
    evictor.run_pass()
    assert rkey(WIN, hashes[1], 1) in pool.objects  # not due yet
    clock.now += 61
    evictor.run_pass()
    assert rkey(WIN, hashes[1], 1) not in pool.objects and key_of(WIN, hashes[2]) in pool.objects
    assert rkey(WIN, hashes[2], 2) in pool.objects and evictor.receipt_stats["swept_pages"] == 1
    assert evictor.receipt_stats["sweep_held"] == 1


def test_a_swept_window_page_held_again_is_kept():
    pool = Pool()
    hashes = hashes_of(6, base=70)
    entries = stored_end(pool, hashes, 3, [1, 2]) + stored_end(pool, hashes, 6, [4, 5])
    evictor, _, clock = evictor_with(pool, fill=(0, 1000), receipt_sweep_s=60.0)
    index_end(evictor, hashes, 3, [1, 2])
    announce(evictor, entries)
    index_end(evictor, hashes, 6, [4, 5], gc_end=3)
    index_end(evictor, hashes, 3, [1, 2])  # a branch saved the old end again before the sweep
    clock.now += 61
    evictor.run_pass()
    assert key_of(WIN, hashes[1]) in pool.objects and rkey(WIN, hashes[1], 1) in pool.objects
    assert evictor.receipt_stats["sweep_held"] == 2


def test_the_receipt_table_is_capped():
    evictor, _, _ = evictor_with(Pool(), receipt_cap=3)
    announce(evictor, [(FA, h, i) for i, h in enumerate(hashes_of(5, base=90))])
    assert len(evictor.receipts) == 3 and evictor.receipt_stats["forgotten"] == 2
    assert "checksum receipts: announced 5" in evictor.report(0, 1000)


def test_receipts_ride_the_service_socket_frames():
    """serve() dispatches RECEIPT_MAGIC frames to receive_receipts (the frame layout the publisher sends)."""
    evictor, _, _ = evictor_with(Pool())
    publisher = eviction.EndpointPublisher.__new__(eviction.EndpointPublisher)
    sent = []
    publisher._worker = types.SimpleNamespace(_rank=1, _namespaces={g: types.SimpleNamespace(prefix=p)
                                                                    for g, p in NS.items()})
    publisher._send = lambda frames: sent.append(frames) or True
    publisher.receipts_sent = publisher.receipts_dropped = 0
    publisher.receipts([(FA, b"\5" * 16, 9)])
    assert publisher.receipts_sent == 1 and sent[0][0] == eviction.RECEIPT_MAGIC
    evictor.receive_receipts(json.loads(sent[0][1]), sent[0][2])
    assert evictor.receipt_stats["received"] == 1
