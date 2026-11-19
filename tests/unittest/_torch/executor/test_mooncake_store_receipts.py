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
of an 8-byte receipt "<page key>#c<fold>" (worker.py), which the pool evictor reclaims once the page is gone
(eviction.py).

CPU only: the save path over a host ring and a fake pool (receipts first, pages only behind a landed receipt, a writer
never removes a receipt, the receipts of a landed batch confirmed once and put again if missing, every landed receipt
announced with whether its page was stored), the load-side judgement given the sums (verified / corrupt only with
evidence / unverifiable; the device sums are covered by test_mooncake_store_nonfinite_scan.py), the lookups' cool-down,
the host-bytes check put-verify uses, the job-level decision (receipts only with the evictor and soft load failures),
and the evictor's reclamation (only after the page stayed absent for the grace; put back if it reappeared; orphans
found by the scan). The tests named test_review_* are the adversarial review's repros of c5f8a5f46c, now asserting the
fixed behaviour.
"""

import ctypes
import json
import struct
import threading
import time
import types
from collections import OrderedDict, deque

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
    """Receipts announced: `sent` for stored pages, `unstored` for pages whose put failed."""

    def __init__(self):
        self.sent = []
        self.unstored = []

    def receipts(self, entries, stored=True):
        (self.sent if stored else self.unstored).extend(entries)


def bind(stub, *names):
    for name in names:
        setattr(stub, name, types.MethodType(getattr(W.MooncakeStoreConnectorWorker, name), stub))
    return stub


RC_TOTALS = ("rc_written", "rc_put_failed", "rc_probe_failed", "rc_reput", "rc_reput_failed", "rc_confirm_failed",
             "rc_unsummed", "unverified_receipt", "unverified_receipt_loads")


def saver(pool, publisher=None, config=None):
    stub = types.SimpleNamespace(
        _rank=0, _scan_lock=threading.Lock(), _digest_file=None, _batch_size=64, _store=pool,
        _bad_keys=OrderedDict(), _tombstones=False, _tombstones_seen=False, _rewritten_tombstones=set(),
        _put_verifier=None, _num_save_threads=1, _receipts=True, _receipt_config=config,
        endpoint_publisher=publisher, _trailer_regions=2, _checksum=True, _saved_sums=OrderedDict(),
        _scan_totals={name: 0 for name in RC_TOTALS},
    )
    return bind(stub, "_put_receipts", "_confirm_receipts", "_publish_receipts", "_remember_saved", "_receipt_names",
                "_tombstones_live", "_rewrite_bad_keys", "_drop_tombstones", "_write_receipts", "_put_snapshot")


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


# ---- which format a job uses -----------------------------------------------------------------------------------------


def _decide(monkeypatch, **env):
    layout = types.SimpleNamespace(groups=[types.SimpleNamespace(regions=[1, 2]), types.SimpleNamespace(regions=[1])])
    monkeypatch.setenv(W.COPY_ON_SAVE_ENV, "1")
    for name in (W.CHECKSUM_ENV, W.RECEIPTS_ENV, W.RECEIPT_PIN_ENV, W._EVICTOR_ENV, W.SYNC_LOAD_ENV,
                 W.RESTART_FAILED_LOADS_ENV, "TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(getattr(W, name, name), value)
    stub = types.SimpleNamespace(_rank=0, _receipt_pin_wanted=W.MooncakeStoreConnectorWorker._receipt_pin_wanted)
    W.MooncakeStoreConnectorWorker._decide_checksum(stub, layout)
    return stub


SOFT = {"_EVICTOR_ENV": "file:/x", "RESTART_FAILED_LOADS_ENV": "1"}


def test_without_an_evictor_the_job_uses_the_trailer(monkeypatch):
    """Review 2: without an evictor, receipts were unpinned and the master's LRU (oldest lease first; lookups renew
    pages, not receipts) took them before their pages. Now receipts are used only with the evictor, pinned."""
    stub = _decide(monkeypatch, RESTART_FAILED_LOADS_ENV="1")
    assert stub._checksum and not stub._receipts and stub._trailer_bytes == 24 and stub._ring_tail == 24
    stub = _decide(monkeypatch, RECEIPTS_ENV="1", RESTART_FAILED_LOADS_ENV="1")  # asked for: refused, trailer
    assert stub._checksum and not stub._receipts and stub._trailer_bytes == 24
    stub = _decide(monkeypatch, **SOFT)
    assert stub._checksum and stub._receipts and stub._trailer_bytes == 0 and stub._ring_tail == W.RECEIPT_BYTES
    assert stub._trailer_regions == 2 and stub._receipt_pinned
    stub = _decide(monkeypatch, RECEIPT_PIN_ENV="0", **SOFT)  # an explicit unpin is honoured (with a WARNING)
    assert stub._receipts and not stub._receipt_pinned and stub._receipt_config is None


def test_receipts_need_loads_that_fail_softly(monkeypatch):
    """(e) SYNC_LOAD ignored verification: receipts are refused with synchronous loads, and without restarts (a load
    whose receipt went missing must be able to fail without killing the server)."""
    assert not _decide(monkeypatch, _EVICTOR_ENV="file:/x")._receipts  # RESTART_FAILED_LOADS off
    assert not _decide(monkeypatch, SYNC_LOAD_ENV="1", **SOFT)._receipts
    assert _decide(monkeypatch, SYNC_LOAD_ENV="1", **SOFT)._trailer_bytes == 24
    assert not _decide(monkeypatch, RECEIPTS_ENV="0", **SOFT)._receipts
    stub = _decide(monkeypatch, CHECKSUM_ENV="0", **SOFT)
    assert not stub._checksum and not stub._receipts and stub._ring_tail == 0


def test_the_l1_slot_engine_turns_the_checksum_off(monkeypatch):
    """Leak / fail-open: the slot engine's rescue snapshots carry no sums, so with receipts they would be put without
    receipts (and with the trailer under keys that say a trailer follows)."""
    stub = _decide(monkeypatch, TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE="2", **SOFT)
    assert not stub._checksum and not stub._receipts


def test_synchronous_offers_are_refused_with_receipts():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as S

    sched = types.SimpleNamespace(_worker=types.SimpleNamespace(_receipts=True))
    assert S.MooncakeStoreConnectorScheduler._sync_offers_refused(sched) is True
    sched = types.SimpleNamespace(_worker=types.SimpleNamespace(_receipts=False))
    assert S.MooncakeStoreConnectorScheduler._sync_offers_refused(sched) is False


# ---- save path -------------------------------------------------------------------------------------------------------


def test_save_writes_receipts_first_then_whole_pages_then_confirms_once():
    pages = [page_bytes(1), page_bytes(2)]
    pool, publisher = Pool(), Publisher()
    stub = saver(pool, publisher, config="PINNED")
    snap = snapshot_of(pages, [1, 2])
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    assert snap.folds == (fold_of(pages[0]), fold_of(pages[1]))
    assert snap.page_sums == (tuple(content_sums(pages[0])), tuple(content_sums(pages[1])))
    # The fold is the receipt's 8 bytes, right after the payload in the ring.
    assert struct.unpack("<Q", ctypes.string_at(snap.addresses[1] + PAGE, 8))[0] == snap.folds[1]
    written, present, nbytes = stub._put_snapshot(snap)
    assert (written, present, nbytes) == (2, 0, 2 * PAGE)
    names = [W.receipt_key(page_key(i), f) for i, f in zip((1, 2), snap.folds)]
    puts = [c for c in pool.calls if c[0] == "put"]
    assert [c[1] for c in puts] == [names, [page_key(1), page_key(2)]]
    assert puts[0][2] == "PINNED" and puts[1][2] is None  # only the receipts carry the pin config
    # (b): one existence call over the batch's receipts after the pages landed, nothing put again.
    assert [c[1] for c in pool.calls if c[0] == "exist"] == [[page_key(1), page_key(2)], names]
    assert pool.objects[page_key(1)] == pages[0] and len(pool.objects[page_key(2)]) == PAGE  # exactly the payload
    assert publisher.sent == [(1, block_hash(1), snap.folds[0]), (1, block_hash(2), snap.folds[1])]
    assert publisher.unstored == []
    assert stub._scan_totals["rc_written"] == 2 and stub._scan_totals["rc_reput"] == 0
    assert list(stub._saved_sums.values()) == list(snap.page_sums)  # what this rank saved, for load evidence


def test_a_page_whose_receipt_did_not_land_is_not_put():
    pages = [page_bytes(3), page_bytes(4)]
    snap = snapshot_of(pages, [3, 4])
    pool = Pool(refuse={W.receipt_key(page_key(4), fold_of(pages[1]))})
    stub = saver(pool, Publisher())
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    written, present, _ = stub._put_snapshot(snap)
    assert (written, present) == (1, 0)
    assert page_key(3) in pool.objects and page_key(4) not in pool.objects
    assert stub._scan_totals["rc_put_failed"] == 1
    assert stub.endpoint_publisher.sent == [(1, block_hash(3), snap.folds[0])]
    assert stub.endpoint_publisher.unstored == []  # no receipt landed for page 4: nothing to reclaim


def test_a_failed_page_put_keeps_its_receipt_and_announces_it_unstored():
    """(b): a writer never removes a receipt -- the same name may be another writer's -- and the evictor learns of
    it, flagged unstored, so it reclaims it once the page has stayed absent for the grace."""
    pages = [page_bytes(5), page_bytes(6)]
    snap = snapshot_of(pages, [5, 6])
    pool = Pool(refuse={page_key(6)})
    stub = saver(pool, Publisher())
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    written, _, _ = stub._put_snapshot(snap)
    assert written == 1
    assert W.receipt_key(page_key(6), snap.folds[1]) in pool.objects  # kept
    assert not [c for c in pool.calls if c[0] == "remove"]
    assert stub.endpoint_publisher.sent == [(1, block_hash(5), snap.folds[0])]
    assert stub.endpoint_publisher.unstored == [(1, block_hash(6), snap.folds[1])]
    assert list(stub._saved_sums) == [hash(page_key(5))]  # only stored pages are remembered


def test_a_receipt_reclaimed_while_the_page_was_put_is_put_again():
    """(b): the evictor removed the (same-named) receipt of an absent page while this rank put the page again: the
    receipt put found the old name and did nothing, the page landed, the receipt is gone. The one existence call after
    the batch finds it missing and puts it again."""
    pages = [page_bytes(10), page_bytes(11)]
    snap = snapshot_of(pages, [10, 11])
    victim = W.receipt_key(page_key(11), fold_of(pages[1]))

    class EvictingPool(Pool):
        def batch_put_from_multi_buffers(self, keys, addresses, sizes, config=None):
            out = super().batch_put_from_multi_buffers(keys, addresses, sizes, config)
            if page_key(11) in keys:
                self.objects.pop(victim, None)  # the evictor's removal lands between the two puts
            return out

    pool = EvictingPool()
    stub = saver(pool, Publisher(), config="PINNED")
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    assert stub._put_snapshot(snap)[0] == 2
    assert victim in pool.objects and stub._scan_totals["rc_reput"] == 1
    puts = [c for c in pool.calls if c[0] == "put"]
    assert puts[-1][1] == [victim] and puts[-1][2] == "PINNED"
    assert len([c for c in pool.calls if c[0] == "exist"]) == 2  # dedupe + one confirmation per batch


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


def test_pages_without_their_sums_are_not_stored():
    """Review 7 (fail-open): a snapshot without folds or page ids was put without receipts (every load of it would
    then fail, and nothing could reclaim a receipt the evictor never heard of). Now nothing of it is stored."""
    pages = [page_bytes(12), page_bytes(13)]
    snap = snapshot_of(pages, [12, 13])
    pool = Pool()
    stub = saver(pool, Publisher())
    assert stub._put_snapshot(snap) == (0, 0, 0)  # no _write_receipts: no folds
    assert pool.objects == {} and pool.calls == [] and stub._scan_totals["rc_unsummed"] == 2
    W.MooncakeStoreConnectorWorker._write_receipts(stub, snap)
    snap.page_ids = ()
    assert stub._put_snapshot(snap) == (0, 0, 0) and pool.objects == {}


def test_refuse_nonfinite_keeps_folds_page_ids_and_sums_aligned():
    snap = W._Snapshot(offset=0, keys=["a", "b", "c"], addresses=[1, 2, 3], sizes=[8, 8, 8], meta=None,
                       scan_pages=(0, 1, 2), scan_counts=torch.tensor([0, 3, 0], dtype=torch.int32),
                       page_requests=(1, 1, 1))
    snap.payload, snap.region_sizes = (8, 8, 8), ((8,), (8,), (8,))
    snap.folds, snap.page_ids = (10, 11, 12), ((1, b"a"), (1, b"b"), (1, b"c"))
    snap.page_sums = ((1,), (2,), (3,))
    stub = types.SimpleNamespace(_rank=0, _scan_lock=threading.Lock(),
                                 _scan_totals={k: 0 for k in ("saves", "saves_bad", "save_pages_bad", "save_bytes",
                                                              "forks", "forks_refused")})
    out = W.MooncakeStoreConnectorWorker._refuse_nonfinite(stub, snap)
    assert out.keys == ["a", "c"] and out.folds == (10, 12) and out.page_ids == ((1, b"a"), (1, b"c"))
    assert out.region_sizes == ((8,), (8,)) and out.page_sums == ((1,), (3,))


# ---- the adversarial review's repros (c5f8a5f46c), now fixed --------------------------------------------------------


def test_review_a_writer_no_longer_takes_another_writers_receipt():
    """Review 1: writer A's receipt for key K landed (same bytes -> same name); A's page put had not started. Writer B's
    receipt put of that name answered 0 (already there), B's page put failed (no space) -> B used to remove the shared
    receipt, and A's page then landed without one. Now B keeps it, and A's page verifies."""
    data = page_bytes(5)
    key = page_key(5)
    name = W.receipt_key(key, fold_of(data))
    pool = Pool(objects={name: b"A"}, refuse={key})
    b = saver(pool, Publisher())
    snap = snapshot_of([data], [5])
    W.MooncakeStoreConnectorWorker._write_receipts(b, snap)
    assert b._put_snapshot(snap)[0] == 0
    assert name in pool.objects  # B left the shared receipt alone
    assert b.endpoint_publisher.unstored == [(1, block_hash(5), snap.folds[0])]
    pool.refuse = set()
    pool.objects[key] = data  # A's page put lands
    _, missing, unverified = loader(pool)._check_receipts([key], [list(REGIONS)], sums_of([data]))
    assert missing == {} and unverified == 0


def test_review_dg2_with_a_refused_receipt_no_longer_raises():
    """Review 4: with DIGEST2 on, a picked page whose receipt put failed was gone from `pending`, but the SR mark still
    looked it up -> KeyError after the page put; the batch was dropped as failed and its receipts never announced."""
    pages = [page_bytes(3), page_bytes(4)]
    snap = snapshot_of(pages, [3, 4])
    snap.meta = [("m", "x", 0), ("m", "y", 1)]
    snap.before = {0: torch.zeros(1), 1: torch.zeros(1)}
    snap.after = {0: torch.zeros(1), 1: torch.zeros(1)}
    pool = Pool(refuse={W.receipt_key(page_key(4), fold_of(pages[1]))})
    pub = Publisher()
    s = saver(pool, pub)
    marks = []
    s._dg2_host = s._dg2_copy = lambda op, items: marks.append((op, [item[0] for item in items]))
    s._dg2_mark = lambda op, items, results: marks.append((op, [item[0] for item in items], list(results)))
    W.MooncakeStoreConnectorWorker._write_receipts(s, snap)
    assert s._put_snapshot(snap)[0] == 1
    assert page_key(3) in pool.objects and pub.sent == [(1, block_hash(3), snap.folds[0])]
    # Only the page that was put is digested and marked, with its own put result.
    assert ("SS", [page_key(3)]) in marks and ("SR", [page_key(3)], [0]) in marks
    assert not any(page_key(4) in entry[1] for entry in marks if entry[0] in ("SS", "SD", "SR"))


def test_review_two_save_threads_keep_the_right_receipts():
    """Review 3: SAVE_THREADS>1: after the 'stored by the other thread' recheck, `pending` was re-indexed but `failed`
    kept the old indices, so the wrong page's receipt was retracted. Now outcomes are by page index, nothing is
    retracted, and each receipt is announced with its page's real outcome."""
    pages = [page_bytes(60), page_bytes(61), page_bytes(62)]
    keys = [page_key(i) for i in (60, 61, 62)]

    class RacePool(Pool):
        def batch_put_from_multi_buffers(self, ks, addresses, sizes, config=None):
            out = super().batch_put_from_multi_buffers(ks, addresses, sizes, config)
            if keys[0] in ks:  # the other save thread stored page 0 meanwhile; ours was refused
                self.objects[keys[0]] = pages[0]
            return out

    pool = RacePool(refuse={keys[0], keys[1]})
    s = saver(pool, Publisher())
    s._num_save_threads = 2
    snap = snapshot_of(pages, [60, 61, 62])
    W.MooncakeStoreConnectorWorker._write_receipts(s, snap)
    written, present, nbytes = s._put_snapshot(snap)
    assert (written, present, nbytes) == (1, 1, PAGE)
    assert pool.objects[keys[2]] == pages[2]
    for i in range(3):
        assert W.receipt_key(keys[i], snap.folds[i]) in pool.objects  # nothing retracted
    assert s.endpoint_publisher.sent == [(1, block_hash(60), snap.folds[0]), (1, block_hash(62), snap.folds[2])]
    assert s.endpoint_publisher.unstored == [(1, block_hash(61), snap.folds[1])]


def _one_page_evictor(base):
    pool = Pool()
    hashes = hashes_of(1, base=base)
    entries = stored_end(pool, hashes, 1, [0])
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 1, [0])
    announce(evictor, entries)
    return pool, hashes, entries, evictor, state, clock


def test_review_a_page_resaved_right_after_its_removal_keeps_its_receipt():
    """Review 1 (evictor): the evictor removed page P (ok); before its receipt removal, a saver put P again with the
    same bytes (its receipt put found the old name). The evictor used to remove the receipt right after the page. Now
    the page is only a candidate; after the grace it is found present again and keeps its receipt."""
    pool, hashes, _, evictor, state, clock = _one_page_evictor(110)
    fa_key = key_of(FA, hashes[0])
    fa_receipt = rkey(FA, hashes[0], 1000)
    real = evictor._remove

    def remove(keys):
        out = real(keys)
        if fa_key in keys:  # the saver's whole put lands right after the page removal
            pool.objects.setdefault(fa_receipt, b"r")
            pool.objects[fa_key] = b"f"
        return out

    evictor._remove = remove
    evictor._remove_keys([fa_key])
    assert fa_key in pool.objects and fa_receipt in pool.objects
    state["fill"] = (0, 1000)
    clock.now += eviction.DEFAULT_RECEIPT_GRACE_S + 1
    evictor.run_pass()
    assert fa_receipt in pool.objects and evictor.receipt_stats["back"] >= 1


def test_review_a_garbage_retry_no_longer_takes_a_reused_receipt():
    """Review 1 (garbage): a receipt leased at the page's eviction used to become garbage, retried 65 s later even
    though the page had been put again meanwhile (receipt put a no-op on the existing name)."""
    pool, hashes, _, evictor, state, clock = _one_page_evictor(120)
    fa_key = key_of(FA, hashes[0])
    fa_receipt = rkey(FA, hashes[0], 1000)
    pool.leased = {fa_receipt}
    evictor.run_pass()
    assert fa_key not in pool.objects and fa_receipt not in evictor.garbage
    pool.leased = set()
    pool.objects[fa_key] = b"f"  # put again; the receipt put was a no-op on the existing name
    state["fill"] = (0, 1000)
    for _ in range(3):
        clock.now += eviction.GARBAGE_RETRY_S + 1
        evictor.run_pass()  # the saver's announcement still in the socket
    assert fa_key in pool.objects and fa_receipt in pool.objects


def test_review_the_receipt_table_cap_is_linear():
    """Review 6: at the cap every announcement popped the oldest entry with next(iter(dict)), which walks the dict's
    deleted slots (quadratic); the table is an OrderedDict popped from its front now."""
    evictor, _, _ = evictor_with(Pool(), receipt_cap=1000)
    assert isinstance(evictor.receipts, OrderedDict)
    began = time.perf_counter()
    for start in range(0, 100000, 100):
        announce(evictor, [(FA, i.to_bytes(16, "little"), i) for i in range(start, start + 100)])
    assert len(evictor.receipts) == 1000 and evictor.receipt_stats["forgotten"] == 99000
    assert time.perf_counter() - began < 20.0  # quadratic took minutes at this size


# ---- load path (given the device sums) -------------------------------------------------------------------------------


class Breaker:
    def __init__(self):
        self.noted = []

    def note_load(self, bad, what=""):
        self.noted.append(bool(bad))


def loader(pool, saved=None):
    stub = types.SimpleNamespace(
        _rank=0, _store=pool, _trailer_regions=2, _probe_chunk=2, _probe_pool=None, _scan_lock=threading.Lock(),
        _scan_totals={k: 0 for k in ("loads", "loads_bad", "load_bytes", "load_pages_bad", "ck_pages", "ck_unverified",
                                     "ck_mismatch_pages", "ck_mismatch_loads") + RC_TOTALS},
        _bad_keys=OrderedDict(), _tombstones=True, _breaker=Breaker(), _cooldown_s=30.0,
        _cooldown_lock=threading.Lock(), _load_cooldown=OrderedDict(), _cooldown_skips=0, _failed_removals=deque(),
        _saved_sums=OrderedDict(saved or {}),
    )
    stub.tombstoned = []
    stub._put_tombstones = lambda keys: stub.tombstoned.extend(keys) or len(keys)
    stub._describe_placement = lambda keys: ""
    return bind(stub, "_receipts_present", "_check_receipts", "_receipt_evidence", "_judge_load", "_drop_failed_keys",
                "_cool_down", "_cooling", "_probe", "_retry_failed_removals", "_describe_nonfinite_pages")


def sums_of(pages):
    return [v for data in pages for v in content_sums(data)]


def judge(stub, keys, loaded):
    transfers = [types.SimpleNamespace(request_id=7, pages=[types.SimpleNamespace(layer_group_id=1)] * len(keys))]
    sizes = [list(REGIONS)] * len(keys)
    return stub._judge_load(transfers, keys, [[0, 64]] * len(keys), sizes, [1] * len(keys), [], [], 0,
                            sums_of(loaded), None, True)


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


def test_a_missing_receipt_without_evidence_is_unverifiable_not_corrupt():
    """(a) Review 1 / 5: a good page whose receipt someone removed (or whose receipt's segment left the pool) used to
    be judged corrupt: removed, tombstoned for every rank, fed to the job-wide breaker. Now it is unverifiable: the
    load fails (the request recomputes), the key is removed best effort and rewritten by this rank's next save, no
    tombstone, no breaker count, counted as unverified_receipt, and this rank's lookups skip it for a while."""
    good = [page_bytes(70), page_bytes(71)]
    keys = [page_key(70), page_key(71)]
    pool = Pool(objects={keys[0]: good[0], keys[1]: good[1], W.receipt_key(keys[0], fold_of(good[0])): b""})
    stub = loader(pool)
    assert judge(stub, keys, good) == 1  # the load fails
    assert stub.tombstoned == [] and stub._breaker.noted == [False]
    assert stub._scan_totals["unverified_receipt"] == 1 and stub._scan_totals["ck_mismatch_pages"] == 0
    assert keys[1] not in pool.objects and keys[1] in stub._bad_keys  # removed; rewritten by the next save
    assert keys[0] in pool.objects and keys[1] in stub._load_cooldown


def test_the_loads_own_lease_leaves_the_key_to_the_next_save_and_lookups_skip_it():
    """Review 1 (amplification): the failed load's own read lease refuses the removal, and lookups did not skip the
    key, so a hot page failed load after load. Now this rank's probes answer it absent during the cool-down without
    asking the pool (a probe would renew the lease), the removal is tried again once the lease lapsed, and the next
    save of it removes and rewrites it."""
    good = page_bytes(72)
    key = page_key(72)
    pool = Pool(objects={key: good, page_key(74): b"x"}, leased={key})
    stub = loader(pool)
    assert judge(stub, [key], [good]) == 1
    assert key in pool.objects and key in stub._bad_keys  # the lease refused the removal
    assert [entry[1] for entry in stub._failed_removals] == [key]  # tried again later
    pool.calls.clear()
    assert stub._probe([key, page_key(73), page_key(74)]) == [0, 0, 1] and stub._cooldown_skips == 1
    assert pool.calls == [("exist", [page_key(73), page_key(74)])]  # the cooled key is not sent
    assert stub._probe([key]) == [0] and pool.calls[-1][1] == [page_key(73), page_key(74)]  # no call at all
    stub._load_cooldown[key] = time.monotonic() - 1  # the cool-down is over
    assert stub._probe([key]) == [1] and not stub._load_cooldown
    stub._retry_failed_removals()  # not due yet
    assert key in pool.objects
    stub._failed_removals[0] = (time.monotonic() - 1,) + stub._failed_removals[0][1:]
    stub._retry_failed_removals()  # still leased: queued again
    assert key in pool.objects and len(stub._failed_removals) == 1
    # The next save of the key on this rank removes the old object and puts its own bytes + receipt.
    pool.leased = set()
    s = saver(pool, Publisher())
    s._bad_keys = stub._bad_keys
    snap = snapshot_of([good], [72])
    W.MooncakeStoreConnectorWorker._write_receipts(s, snap)
    assert s._put_snapshot(snap)[:2] == (1, 0)
    assert W.receipt_key(key, fold_of(good)) in pool.objects and key not in s._bad_keys


def test_a_refused_removal_is_tried_again_once_the_lease_lapsed():
    good = page_bytes(75)
    key = page_key(75)
    pool = Pool(objects={key: good}, leased={key})
    stub = loader(pool)
    assert judge(stub, [key], [good]) == 1 and key in pool.objects
    pool.leased = set()  # the load's own read lease lapsed
    stub._failed_removals[0] = (time.monotonic() - 1,) + stub._failed_removals[0][1:]
    stub._retry_failed_removals()
    assert key not in pool.objects and key not in stub._bad_keys and not stub._failed_removals
    assert stub._scan_totals["failed_keys_removed"] == 1


def test_a_permutation_is_evidence_of_corruption():
    pages = [page_bytes(40), page_bytes(41), page_bytes(42)]
    keys = [page_key(40), page_key(41), page_key(42)]
    pool = Pool(objects={W.receipt_key(k, fold_of(p)): b"" for k, p in zip(keys, pages)})
    stub = loader(pool)
    got = sums_of([pages[1], pages[0]]) + [0, 0]  # pages 0 and 1 swapped; page 2 summed as zeros
    folds, missing, _ = stub._check_receipts(keys, [list(REGIONS)] * 3, got)
    assert sorted(missing) == [0, 1, 2]
    corrupt, text = stub._receipt_evidence(keys, [list(REGIONS)] * 3, got, folds, missing)
    assert sorted(corrupt) == [0, 1]  # page 2: no evidence -> unverifiable
    assert "1 of 3 with all-zero computed sums" in text and "2 holding another page of this load" in text
    assert f"page 0 ({keys[0]}) holds page 1's bytes ({keys[1]})" in text


def test_another_keys_whole_object_is_corrupt_and_tombstoned():
    good = [page_bytes(43), page_bytes(44)]
    keys = [page_key(43), page_key(44)]
    pool = Pool(objects={W.receipt_key(k, fold_of(p)): b"" for k, p in zip(keys, good)})
    pool.objects.update({keys[0]: good[0], keys[1]: good[0]})
    stub = loader(pool)
    assert judge(stub, keys, [good[0], good[0]]) == 1
    assert stub.tombstoned == [keys[1]] and stub._breaker.noted == [True]
    assert stub._scan_totals["ck_mismatch_pages"] == 1 and stub._scan_totals["unverified_receipt"] == 0


def test_what_this_rank_saved_names_the_regions_that_differ():
    """Positive evidence from this rank's own save: the receipt of what it saved under the key is there, none names
    the bytes the load brought -> corrupt, with the regions that differ (the region-level diagnosis of the trailer)."""
    good = page_bytes(45)
    key = page_key(45)
    bad = bytearray(good)
    bad[70] ^= 0x10  # region 1 (bytes 64..95)
    pool = Pool(objects={key: bytes(bad), W.receipt_key(key, fold_of(good)): b""})
    stub = loader(pool, saved={hash(key): tuple(content_sums(good))})
    sums = sums_of([bytes(bad)])
    folds, missing, _ = stub._check_receipts([key], [list(REGIONS)], sums)
    corrupt, text = stub._receipt_evidence([key], [list(REGIONS)], sums, folds, missing)
    assert corrupt == {0: [1]} and "1 of 1 that this rank saved differ from what it saved" in text
    assert judge(stub, [key], [bytes(bad)]) == 1 and stub.tombstoned == [key] and stub._breaker.noted == [True]
    # Without the receipt of what it saved (e.g. its segment left the pool) the same bytes are only unverifiable.
    del pool.objects[W.receipt_key(key, fold_of(good))]
    stub = loader(pool, saved={hash(key): tuple(content_sums(good))})
    assert judge(stub, [key], [bytes(bad)]) == 1 and stub.tombstoned == [] and stub._breaker.noted == [False]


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
GRACE = eviction.DEFAULT_RECEIPT_GRACE_S


def hashes_of(n, base=0):
    return [bytes([base + i]) * 16 for i in range(n)]


def evictor_with(pool, fill=(950, 1000), **kwargs):
    state = {"fill": fill}
    clock = types.SimpleNamespace(now=1000.0)

    def put_receipt(name, fold):
        pool.calls.append(("put_receipt", name))
        pool.objects.setdefault(name, struct.pack("<Q", fold))
        return True

    kwargs.setdefault("exist", pool.batch_is_exist)
    kwargs.setdefault("put_receipt", put_receipt)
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


def announce(evictor, entries, stored=True):
    frames = eviction.receipts_message(entries=entries, namespaces=NS, rank=3, stored=stored)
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


def page_id(evictor, group, h):
    """The evictor's receipt-table key of a page."""
    return evictor.prefix_ids[NS[group]].to_bytes(2, "little") + h


def after_grace(evictor, state, clock, seconds=GRACE + 1):
    state["fill"] = (0, 1000)
    clock.now += seconds
    evictor.run_pass()


def test_receipts_message_roundtrip_skips_bad_records():
    entries = [(1, b"\1" * 16, U64), (0, b"\2" * 16, 5), (300, b"\3" * 16, 1), (1, b"\4" * 15, 1)]
    frames = eviction.receipts_message(entries=entries, namespaces=NS, rank=2)
    header = json.loads(frames[1])
    assert header["n"] == 2 and header["rank"] == 2 and header["ns"] == {str(g): p for g, p in NS.items()}
    assert "stored" not in header
    assert eviction.parse_receipts(frames[2]) == [(1, b"\1" * 16, U64), (0, b"\2" * 16, 5)]
    unstored = eviction.receipts_message(entries=entries, namespaces=NS, rank=2, stored=False)
    assert json.loads(unstored[1])["stored"] is False


def test_evicting_an_end_removes_its_receipts_only_after_the_grace():
    pool = Pool()
    hashes = hashes_of(3)
    entries = stored_end(pool, hashes, 3, [2])
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 3, [2])
    announce(evictor, entries)
    assert len(evictor.receipts) == 4
    evictor.run_pass()
    assert not any(not key.count("#c") for key in pool.objects)  # every page went ...
    assert len(pool.objects) == 4 and len(evictor.receipt_absent) == 4  # ... no receipt yet
    after_grace(evictor, state, clock, GRACE / 2)
    assert len(pool.objects) == 4  # still within the grace
    after_grace(evictor, state, clock, GRACE / 2 + 1)
    assert pool.objects == {} and evictor.receipts == {} and evictor.receipt_stats["removed"] == 4
    assert evictor.receipt_absent == {}


def test_a_leased_page_keeps_its_receipts_and_a_leased_receipt_is_tried_again():
    pool = Pool()
    hashes = hashes_of(2, base=10)
    entries = stored_end(pool, hashes, 2, [1])
    pool.leased = {key_of(FA, hashes[0]), rkey(FA, hashes[1], 1001)}
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 2, [1])
    announce(evictor, entries)
    evictor.run_pass()
    assert key_of(FA, hashes[0]) in evictor.garbage  # page in use: kept, retried as garbage
    after_grace(evictor, state, clock)
    assert key_of(FA, hashes[0]) in pool.objects and rkey(FA, hashes[0], 1000) in pool.objects
    assert rkey(FA, hashes[1], 1001) in pool.objects and evictor.receipt_stats["leased"] == 1
    pool.leased = set()
    after_grace(evictor, state, clock, eviction.GARBAGE_RETRY_S + 1)  # the page's garbage retry; the receipt's retry
    after_grace(evictor, state, clock)  # ... and the grace of the page removed by the retry
    assert pool.objects == {} and evictor.receipts == {}


def test_a_page_already_gone_still_loses_its_receipts():
    pool = Pool()
    hashes = hashes_of(2, base=20)
    entries = stored_end(pool, hashes, 2, [1])
    del pool.objects[key_of(FA, hashes[0])]  # the master evicted it, or a load removed it
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 2, [1])
    announce(evictor, entries)
    evictor.run_pass()
    after_grace(evictor, state, clock)
    assert pool.objects == {} and evictor.receipt_stats["removed"] == 3 and evictor.receipts == {}


def test_every_writers_receipt_goes_with_the_page():
    pool = Pool()
    hashes = hashes_of(1, base=30)
    entries = stored_end(pool, hashes, 1, [0])
    pool.objects[rkey(FA, hashes[0], 77)] = b"r"  # a second writer's receipt for the same key
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 1, [0])
    announce(evictor, entries)
    announce(evictor, [(FA, hashes[0], 77)])
    announce(evictor, [(FA, hashes[0], 77)])  # announced twice: kept once
    assert evictor.receipts[page_id(evictor, FA, hashes[0])] == (1000, 77)
    evictor.run_pass()
    after_grace(evictor, state, clock)
    assert pool.objects == {}


def test_a_page_that_reappears_right_after_its_receipts_went_gets_them_back():
    """(c): still absent at the end of the grace -> receipts removed; a saver's put lands right then (its receipt put
    found the old name): the probe right after the removal sees the page and puts the receipt back, pinned."""
    pool = Pool()
    hashes = hashes_of(1, base=35)
    entries = stored_end(pool, hashes, 1, [0])
    evictor, state, clock = evictor_with(pool)
    index_end(evictor, hashes, 1, [0])
    announce(evictor, entries)
    evictor.run_pass()
    fa_key, fa_receipt = key_of(FA, hashes[0]), rkey(FA, hashes[0], 1000)
    real = evictor._remove

    def remove(keys):
        out = real(keys)
        if fa_receipt in keys:
            pool.objects[fa_key] = b"f"  # the page landed again between the last probe and the receipt removal
        return out

    evictor._remove = remove
    after_grace(evictor, state, clock)
    assert fa_receipt in pool.objects and ("put_receipt", fa_receipt) in pool.calls
    assert evictor.receipt_stats["reput"] == 1 and fa_receipt.rsplit("#c", 1)[0] == fa_key
    assert page_id(evictor, FA, hashes[0]) in evictor.receipts  # tracked again
    assert rkey(WIN, hashes[0], 0) not in pool.objects  # the window page stayed gone, so did its receipt


def test_receipts_of_an_unstored_page_go_after_the_grace_unless_another_writer_stored_it():
    pool = Pool()
    a, b = hashes_of(2, base=80)
    pool.objects[rkey(FA, a, 5)] = b"r"
    pool.objects[rkey(FA, b, 6)] = b"r"
    pool.objects[key_of(FA, b)] = b"f"  # page b: another writer's put landed
    evictor, state, clock = evictor_with(pool, fill=(0, 1000))
    announce(evictor, [(FA, a, 5), (FA, b, 6)], stored=False)
    assert evictor.receipt_stats["unstored"] == 2 and len(evictor.receipt_absent) == 2
    after_grace(evictor, state, clock)
    assert rkey(FA, a, 5) not in pool.objects and rkey(FA, b, 6) in pool.objects
    assert evictor.receipt_stats["back"] == 1 and len(evictor.receipts) == 1


def test_the_scan_finds_pages_gone_without_the_evictor_knowing():
    """Orphans: the master evicted a page, or a load removed it; nothing told the evictor. A round of the scan probes
    every tracked page; one found gone loses its receipts after the grace."""
    pool = Pool()
    hashes = hashes_of(4, base=90)
    for i, h in enumerate(hashes):
        pool.objects[key_of(FA, h)] = b"f"
        pool.objects[rkey(FA, h, i)] = b"r"
    evictor, state, clock = evictor_with(pool, fill=(0, 1000), receipt_scan_s=100.0)
    announce(evictor, [(FA, h, i) for i, h in enumerate(hashes)])
    del pool.objects[key_of(FA, hashes[2])]
    evictor.run_pass()  # starts the round clock
    clock.now += 100
    evictor.run_pass()  # one whole round
    assert evictor.receipt_stats["scanned"] == 4 and evictor.receipt_stats["orphans"] == 1
    after_grace(evictor, state, clock)
    assert rkey(FA, hashes[2], 2) not in pool.objects
    assert all(rkey(FA, h, i) in pool.objects for i, h in enumerate(hashes) if i != 2)


def test_without_an_existence_probe_no_receipt_is_ever_removed():
    pool = Pool()
    hashes = hashes_of(1, base=95)
    entries = stored_end(pool, hashes, 1, [0])
    evictor, state, clock = evictor_with(pool, exist=None)
    index_end(evictor, hashes, 1, [0])
    announce(evictor, entries)
    evictor.run_pass()
    after_grace(evictor, state, clock)
    assert rkey(FA, hashes[0], 1000) in pool.objects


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
    evictor.run_pass()  # swept: page 1 is a candidate now, page 2 held again
    assert rkey(WIN, hashes[1], 1) in pool.objects and evictor.receipt_stats["swept_pages"] == 1
    after_grace(evictor, state, clock)
    assert rkey(WIN, hashes[1], 1) not in pool.objects and key_of(WIN, hashes[2]) in pool.objects
    assert rkey(WIN, hashes[2], 2) in pool.objects and evictor.receipt_stats["sweep_held"] == 1


def test_a_swept_window_page_held_again_is_kept():
    pool = Pool()
    hashes = hashes_of(6, base=70)
    entries = stored_end(pool, hashes, 3, [1, 2]) + stored_end(pool, hashes, 6, [4, 5])
    evictor, state, clock = evictor_with(pool, fill=(0, 1000), receipt_sweep_s=60.0)
    index_end(evictor, hashes, 3, [1, 2])
    announce(evictor, entries)
    index_end(evictor, hashes, 6, [4, 5], gc_end=3)
    index_end(evictor, hashes, 3, [1, 2])  # a branch saved the old end again before the sweep
    clock.now += 61
    evictor.run_pass()
    after_grace(evictor, state, clock)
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
    publisher.receipts([(FA, b"\6" * 16, 9)], stored=False)
    assert publisher.receipts_sent == 2 and sent[0][0] == eviction.RECEIPT_MAGIC
    for frames in sent:
        evictor.receive_receipts(json.loads(frames[1]), frames[2])
    assert evictor.receipt_stats["received"] == 2 and evictor.receipt_stats["unstored"] == 1
