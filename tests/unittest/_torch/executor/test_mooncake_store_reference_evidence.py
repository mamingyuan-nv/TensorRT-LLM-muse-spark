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
"""REFERENCE_EVIDENCE_ENV (mooncake_store/reference_evidence.py and its worker hooks), on CPU: the sampling rule, the
page difference in quantization steps and buffers, the claim table, the log, and the worker's records -- the reference
comparison's per-page rows (store and device hashes, the claim of a bad page by another request, the guarded receipt
check), the pool loader's release stamp and guarded checksums before the page-reuse wait, the ring copy's put record
(ring bytes at and after the put, the device truth, the put's result) and the off arm's get record. Off by default:
nothing is recorded and the comparison is the one it was."""

import ctypes
import json
import os
import queue
import threading
import types
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import reference_evidence as RE
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import MooncakeStoreConnectorWorker

pytestmark = pytest.mark.cpu_only

KEY = "ns/m~R/w1r0/lg1/t32b64/"


def key(i: int) -> str:
    return KEY + f"{i:032x}"


def records(log):
    with open(log.path) as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setenv(RE.PAGE_EVERY_ENV, "1")
    monkeypatch.setenv(RE.PASS_EVERY_ENV, "1")
    out = RE.EvidenceLog(str(tmp_path), 0)
    yield out


# ---- the module ------------------------------------------------------------------------------------------------------


def test_keys_are_sampled_by_their_last_hex_digits_like_digest2():
    assert RE.key_sampled(key(64), 64) and RE.key_sampled(key(128), 64)
    assert not RE.key_sampled(key(65), 64)
    assert not RE.key_sampled(key(64), 0)  # 0: never
    assert not RE.key_sampled("no-hex-here", 4)
    assert RE.key_group(key(1)) == 1 and RE.key_block(key(5)) == f"{5:032x}"


def test_page_hash_is_the_movers_xxh3_64():
    xxhash = pytest.importorskip("xxhash")
    data = bytes(range(256)) * 4
    assert RE.page_hash(data) == f"{xxhash.xxh3_64_intdigest(data):016x}"
    assert RE.page_hash(memoryview(data)) == RE.page_hash(data)


def test_e4m3_difference_in_quantization_steps_and_buffers():
    a = bytearray(np.arange(64, dtype=np.uint8).tobytes())  # 4 buffers of 16 B
    b = bytearray(a)
    b[33] += 1  # buffer 2: one code up, one step
    b[34] ^= 0x80  # buffer 2: the sign flipped, 2 * 34 steps
    b[0] = 0x80  # buffer 0: +0 -> -0, bytes differ, values do not
    d = RE.region_diff(bytes(a), bytes(b), "e4m3", buffers=4)
    assert d["bytes_differ"] == 3 and d["first_byte"] == 0 and d["buffers_differ"] == [0, 2]
    assert d["elements"] == 64 and d["elements_differ"] == 2 and d["steps_le_1"] == 1
    assert d["max_steps"] == 68
    assert -1.0 <= d["cosine"] < 1.0
    same = RE.region_diff(bytes(a), bytes(a), "e4m3", buffers=4)
    assert same["bytes_differ"] == 0 and "max_steps" not in same


def test_bf16_difference_and_a_page_split_by_its_regions():
    x = torch.linspace(-2, 2, 16, dtype=torch.bfloat16)
    a = x.view(torch.uint8).numpy().tobytes()
    y = x.clone().view(torch.int16)
    y[3] += 1
    b = y.view(torch.uint8).numpy().tobytes()
    page_a = bytes(32) + a
    page_b = bytes(32) + b
    regions = RE.page_diff(page_a, page_b, [(32, "e4m3", 2), (32, "bf16", 2)])
    assert regions[0]["bytes_differ"] == 0
    assert regions[1]["elements_differ"] == 1 and regions[1]["max_steps"] == 1 and regions[1]["buffers_differ"] == [0]
    assert regions[1]["cosine"] > 0.999


def test_the_claim_table_reports_only_another_requests_later_claim():
    claims = RE.SlotClaims()
    page = SimpleNamespace(layer_group_id=1, page_index=7)
    claims.note([SimpleNamespace(request_id=5, pages=[page])], "pool_load", now=10.0)
    assert claims.other_since(1, 7, rid=5, since=9.0) is None  # its own
    claims.note([SimpleNamespace(request_id=6, pages=[page])], "save", now=11.0)
    assert claims.other_since(1, 7, rid=5, since=9.0) == (6, "save", 11.0)
    assert claims.other_since(1, 7, rid=5, since=12.0) is None  # before the load started
    assert claims.other_since(1, 8, rid=5, since=0.0) is None


def test_the_log_writes_records_raw_copies_up_to_its_limit_and_samples_truth_passes(tmp_path, monkeypatch):
    monkeypatch.setenv(RE.PASS_EVERY_ENV, "3")
    ev = RE.EvidenceLog(str(tmp_path), 2)
    assert [ev.truth_pass() for _ in range(7)] == [True, False, False, True, False, False, True]
    names = [ev.raw("lg1", b"a", b"b") for _ in range(RE.RAW_FIRST + 1)]
    assert all(names[:RE.RAW_FIRST]) and names[RE.RAW_FIRST] is None
    assert open(os.path.join(str(tmp_path), names[0][1]), "rb").read() == b"b"
    ev.count("x", 2)
    ev.write({"op": "probe", "v": 1})
    ev.close()
    ops = [r["op"] for r in records(ev)]
    assert ops == ["start", "probe", "end"] and records(ev)[-1]["counts"] == {"x": 2}
    assert [ev.detail_bad() for _ in range(RE.BAD_DETAIL_FIRST)] == [True] * RE.BAD_DETAIL_FIRST


def test_off_by_default_and_a_directory_is_required(monkeypatch, tmp_path):
    monkeypatch.delenv(RE.REFERENCE_EVIDENCE_ENV, raising=False)
    assert RE.open_evidence(0) is None
    monkeypatch.setenv(RE.REFERENCE_EVIDENCE_ENV, "1")
    monkeypatch.delenv(RE.EVIDENCE_DIR_ENV, raising=False)
    assert RE.open_evidence(0) is None
    monkeypatch.setenv(RE.EVIDENCE_DIR_ENV, str(tmp_path / "ev"))
    ev = RE.open_evidence(3)
    assert ev is not None and os.path.exists(ev.path)
    assert MooncakeStoreConnectorWorker._evidence is None and MooncakeStoreConnectorWorker._evidence_claims is None


# ---- the reference comparison ----------------------------------------------------------------------------------------


class np_bytes:
    def __init__(self, address, size):
        self.data = ctypes.string_at(address, size)

    def tobytes(self):
        return self.data


def comparing_worker(monkeypatch, ev, device_pages, stored_pages):
    """A worker whose `_resolve` gives `device_pages` (lg1 pages 10, 11, ...) and whose store holds `stored_pages`."""
    n = len(device_pages)
    size = len(device_pages[0])
    device = [ctypes.create_string_buffer(p, size) for p in device_pages]
    slots = [ctypes.create_string_buffer(size) for _ in range(n)]
    keys = [key(i) for i in range(n)]
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._rank = 0
    worker._batch_size = 8
    worker._resolve = lambda transfers: (keys, [[ctypes.addressof(d)] for d in device], [[size]] * n, n)
    worker._async_load_stagings = [SimpleNamespace(num_slots=n, reserve=lambda z: None,
                                                   slot_address=lambda i: ctypes.addressof(slots[i]))]

    def get(names, addresses, sizes):
        for name, (address, ), (z, ) in zip(names, addresses, sizes):
            ctypes.memmove(address, stored_pages[keys.index(name)], z)
        return [z for (z, ) in sizes]

    worker._store = SimpleNamespace(batch_get_into_multi_buffers=get)
    worker._checksum = False
    worker._addressing = SimpleNamespace(layout=SimpleNamespace(group=lambda g: SimpleNamespace(regions=[
        SimpleNamespace(size=size, dtype=torch.float8_e4m3fn, buffers=(0, 1, 2, 3))])))
    worker._kv_element_size = 1
    worker._evidence = ev
    worker._evidence_claims = RE.SlotClaims()
    noted = []
    worker.kv_pool = SimpleNamespace(note_reference=lambda *a: noted.append(a))
    monkeypatch.setattr(W, "_device_bytes", lambda address, z: SimpleNamespace(numpy=lambda: np_bytes(address, z)))
    transfers = SimpleNamespace(request_id=9, pages=[SimpleNamespace(layer_group_id=1, page_index=10 + i)
                                                     for i in range(n)])
    return worker, transfers, keys, noted


def test_the_comparison_records_every_page_and_the_claim_of_a_bad_one(monkeypatch, log):
    pages = [bytes([1]) * 64, bytes([2]) * 64]
    stored = [pages[0], pages[1][:-1] + b"\x03"]
    worker, transfers, keys, noted = comparing_worker(monkeypatch, log, pages, stored)
    witness = [100.0, 100.5, None]
    # After the release another request's save took page 11 (the bad one): the comparison read its bytes.
    worker._evidence_claims.note([SimpleNamespace(request_id=4, pages=[transfers.pages[1]])], "save", now=100.75)
    worker._reference_compare(transfers, 0, witness=witness)
    # the counts as before, with the bad page's class: no guarded check, no pool signature -- unexplained
    assert noted == [(2, 1, 0, keys[1], dict(dict.fromkeys(RE.REF_CLASSES, 0), ref_unexplained_pages=1), keys[1])]
    out = {r["op"]: r for r in records(log)}
    load = out["ref_load"]
    assert (load["rid"], load["compared"], load["bad"], load["t_load"], load["t_landed"]) == (9, 2, 1, 100.0, 100.5)
    good, bad = load["pages"]
    assert good == [f"{0:032x}", 1, 10, RE.page_hash(pages[0]), None]
    assert bad[:5] == [f"{1:032x}", 1, 11, RE.page_hash(stored[1]), None]
    assert bad[5] == RE.page_hash(pages[1]) and bad[6] == [4, "save", 250.0]  # 250 ms after the release
    assert bad[7] == "ref_unexplained_pages" and load["classes"]["ref_unexplained_pages"] == 1
    detail = out["ref_bad"]
    assert detail["key"] == keys[1] and detail["claim"] == [4, "save", 250.0] and detail["raw"]
    assert detail["diff"][0]["bytes_differ"] == 1 and detail["diff"][0]["buffers_differ"] == [3]
    assert detail["stored_receipt"] is None  # the checksum is off in this worker
    assert log.counts["ref_bad"] == 1 and log.counts["ref_bad_claimed"] == 1 and log.counts["ref_pages"] == 2


def test_the_guarded_checksums_are_checked_against_the_stores_receipts(monkeypatch, log):
    pages = [bytes([1]) * 64, bytes([2]) * 64]
    stored = [pages[0], bytes([5]) * 64]
    worker, transfers, keys, _ = comparing_worker(monkeypatch, log, pages, stored)
    worker._receipts = True
    worker._trailer_regions = 1
    asked = []

    def present(names):
        asked.extend(names)
        return [1, 0]

    worker._receipts_present = present
    sums = torch.tensor([11, 22], dtype=torch.int64)
    done = SimpleNamespace(synchronize=lambda: None)
    worker._reference_compare(transfers, 0, witness=[1.0, 2.0, (keys, [[64], [64]], sums, done, None)])
    assert asked == [W.receipt_key(keys[0], W.fold_checksum([11])), W.receipt_key(keys[1], W.fold_checksum([22]))]
    load = next(r for r in records(log) if r["op"] == "ref_load")
    assert load["guarded"] is True and [row[4] for row in load["pages"]] == [1, 0]
    assert log.counts["guard_receipt_found"] == 1 and log.counts["guard_receipt_absent"] == 1
    assert log.counts["ref_bad_guard_absent"] == 1 and log.counts["ref_bad_guard_found"] == 0


def test_without_the_switch_the_comparison_records_nothing(monkeypatch, log):
    pages = [bytes([1]) * 64]
    worker, transfers, _keys, noted = comparing_worker(monkeypatch, log, pages, [bytes([2]) * 64])
    worker._reference_compare(transfers, 0)
    assert noted == [(1, 1, 0, key(0))]
    assert [r["op"] for r in records(log)] == ["start"]


# ---- the pool loader -------------------------------------------------------------------------------------------------


def test_the_pool_loader_stamps_the_release_and_guards_before_the_page_reuse_wait(monkeypatch, log):
    """Landed-after-H2D: the guarded checksums are queued before the read-back's page-reuse event is recorded, the
    release is stamped when the pool says landed, and the comparison gets [start, release, guard] after load returns."""
    order, seen = [], {}
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._rank = 0
    worker._device_index = None
    worker._pool_streams = ["stream0"]
    worker._landing_gate = None
    worker._reference_arm = True
    worker._evidence = log
    worker._evidence_claims = RE.SlotClaims()
    worker._load_queue = queue.Queue()
    transfers = SimpleNamespace(request_id=3, pages=[SimpleNamespace(layer_group_id=1, page_index=4, block_hash=b"x")])
    worker._load_queue.put((50, transfers, None, 0.0, None))
    worker._load_queue.put(None)
    worker._evidence_guard = lambda t, stream: order.append(("guard", stream)) or "guard"
    worker._note_pending_page_read = lambda rid, stream: order.append(("reuse_wait", rid))
    worker._release = lambda t, kind: order.append(("release", kind))
    worker._pool_load_ended = lambda *a: order.append(("ended", a[1]))

    def compare(t, index, witness=None):
        order.append(("compare", index))
        seen["witness"] = list(witness)

    worker._reference_compare = compare

    def load(rid, pages, copier, after_readback=None, landed=None, **kw):
        after_readback(rid)
        landed()
        order.append(("load_returns", rid))
        return W.LoadResult(True) if hasattr(W, "LoadResult") else SimpleNamespace(ok=True)

    worker.kv_pool = SimpleNamespace(load_copiers=["copier0"], timeline=False, landed_after_h2d=True, load=load)
    started = threading.Event()
    worker._drain_pool_loads(0, started)
    assert [o[0] for o in order] == ["guard", "reuse_wait", "release", "ended", "load_returns", "compare"]
    t_load, t_landed, guard = seen["witness"]
    assert guard == "guard" and t_landed >= t_load
    assert worker._evidence_claims.other_since(1, 4, rid=99, since=0.0)[:2] == (3, "pool_load")


# ---- the ring copy's put and the off arm's get -----------------------------------------------------------------------


class Pool:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def batch_is_exist(self, names):
        return [1 if n in self.objects else 0 for n in names]

    def batch_put_from_multi_buffers(self, names, addresses, sizes, config=None):
        for n, (a, ), (z, ) in zip(names, addresses, sizes):
            self.objects.setdefault(n, ctypes.string_at(a, z))
        return [0] * len(names)


class Elapsed:
    def __init__(self, ms):
        self.ms = ms

    def elapsed_time(self, other):
        return self.ms


def test_the_put_record_has_the_ring_bytes_the_truth_and_the_result(log):
    pages = [bytes([7]) * 64, bytes([8]) * 64]
    ring = ctypes.create_string_buffer(b"".join(pages), 128)
    addresses = [ctypes.addressof(ring), ctypes.addressof(ring) + 64]
    pool = Pool({key(1): pages[1]})  # the second page is stored already
    stub = SimpleNamespace(_rank=0, _scan_lock=threading.Lock(), _digest_file=None, _batch_size=64, _store=pool,
                           _bad_keys=OrderedDict(), _tombstones=False, _tombstones_seen=False,
                           _rewritten_tombstones=set(), _put_verifier=None, _num_save_threads=1, _receipts=False,
                           _evidence=log)
    for name in ("_tombstones_live", "_rewrite_bad_keys", "_drop_tombstones", "_put_snapshot", "_evidence_ring",
                 "_evidence_put"):
        setattr(stub, name, types.MethodType(getattr(MooncakeStoreConnectorWorker, name), stub))
    snap = W._Snapshot(offset=0, keys=[key(0), key(1)], addresses=addresses, sizes=[64, 64], meta=None)
    snap.payload = (64, 64)
    snap.started = Elapsed(0.25)
    snap.finished = Elapsed(0.0)
    snap.evidence = {"pages": {0: {"key": key(0), "rid": 5, "lg": 1, "page": 3, "owned": True,
                                   "truth": RE.page_hash(pages[0])},
                               1: {"key": key(1), "rid": 5, "lg": 1, "page": 4, "owned": False,
                                   "truth": RE.page_hash(b"\x00" * 64)}},
                     "mark": Elapsed(-0.5), "t_enqueue": 1.0, "stream": 11, "current_stream": 11, "copy_stream": 12,
                     "truth": True, "truth_ms": 3.0}
    assert stub._put_snapshot(snap)[:2] == (1, 1)
    put = next(r for r in records(log) if r["op"] == "put")
    assert put["mark_to_copy_ms"] == -0.5 and put["copy_ms"] == 0.25 and put["stream"] == 11
    first, second = put["pages"]
    assert first["ring"] == first["ring_after"] == first["truth"] and first["put"] == 0
    assert second["put"] == "present" and second["truth"] != second["ring"]
    assert log.counts["put_pages"] == 2 and log.counts["put_truth_differs"] == 1 and log.counts["put_not_owned"] == 1
    assert log.counts["put_copy_before_mark"] == 1 and log.counts["put_ring_changed"] == 0


def test_the_ring_copy_mark_samples_pages_and_asks_whether_each_is_still_its_requests(monkeypatch, log):
    class Event:
        def __init__(self, enable_timing=False):
            self.recorded = None

        def record(self, stream):
            self.recorded = stream

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=11))
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._evidence = log
    worker._page_ready_source = lambda rid, groups: {g: SimpleNamespace(base_page_indices=[5]) for g in groups}
    pages = [SimpleNamespace(layer_group_id=1, page_index=5), SimpleNamespace(layer_group_id=1, page_index=6),
             SimpleNamespace(layer_group_id=1, page_index=7)]
    stream, copy = SimpleNamespace(cuda_stream=11), SimpleNamespace(cuda_stream=12)
    mark = worker._evidence_mark([SimpleNamespace(request_id=3, pages=pages)], [key(0), key(1), key(2)], 2, stream,
                                 copy)
    assert sorted(mark["pages"]) == [0, 1]  # the third page did not fit the ring
    assert [mark["pages"][i]["owned"] for i in (0, 1)] == [True, False]
    assert mark["mark"].recorded is stream and mark["truth"] is True
    assert (mark["stream"], mark["current_stream"], mark["copy_stream"]) == (11, 11, 12)


def test_the_off_arms_get_records_the_sampled_keys_bytes(log):
    data = [bytes([3]) * 32, bytes([4]) * 32]
    slots = [ctypes.create_string_buffer(d, 32) for d in data]
    worker = object.__new__(MooncakeStoreConnectorWorker)
    worker._evidence = log
    worker._evidence_get([SimpleNamespace(request_id=8)], 0, [key(0), key(1)],
                         [[ctypes.addressof(s)] for s in slots], [[32], [32]])
    get = next(r for r in records(log) if r["op"] == "get")
    assert get["rids"] == [8] and get["pages"] == [[key(0), RE.page_hash(data[0])], [key(1), RE.page_hash(data[1])]]


# ---- the bad pages by why (the coordinator's reclassification, 11-24) ------------------------------------------------


def test_a_bad_page_is_classed_after_release_multi_writer_unsigned_window_or_unexplained():
    other = RE.page_hash(b"another writer's bytes")
    assert RE.classify_bad(1, None, other, None, False) == "ref_after_release_pages"  # landed right (guarded receipt)
    assert RE.classify_bad(0, 7, other, True, False) == "ref_multi_writer_pages"  # intact store copy, not the pool's
    assert RE.classify_bad(0, 7, other, True, True) == "ref_unsigned_window_pages"
    assert RE.classify_bad(0, 7, f"{7:016x}", True, False) == "ref_unexplained_pages"  # the store has the pool's
    assert RE.classify_bad(0, 7, other, False, False) == "ref_unexplained_pages"  # a store copy failing its receipt
    assert RE.classify_bad(0, None, other, True, False) == "ref_unexplained_pages"  # no signature the load checked
    assert RE.classify_bad(None, 7, other, None, False) == "ref_unexplained_pages"  # no receipt check at all


def test_the_comparison_counts_each_bad_page_by_why_and_warns_of_the_unexplained_alone(monkeypatch, log):
    """Four bad pages, one of each class: page 10 landed right (its guarded checksum has a receipt), page 11 is
    another writer's intact copy in the store, page 12 the same of a window page, page 13 has the pool's own version
    in the store but different bytes on the device and no receipt for them -- unexplained, the one warned of."""
    pages = [bytes([i + 1]) * 64 for i in range(4)]
    stored = [bytes([9]) * 64, bytes([8]) * 64, bytes([7]) * 64, bytes([6]) * 64]
    worker, transfers, keys, noted = comparing_worker(monkeypatch, log, pages, stored)
    transfers.pages[2] = SimpleNamespace(layer_group_id=0, page_index=12)  # a window page
    sig = lambda b: int(RE.page_hash(b), 16)  # noqa: E731
    pool = {(1, 10): sig(pages[0]), (1, 11): sig(pages[1]), (0, 12): sig(pages[2]), (1, 13): sig(stored[3])}
    taken = []
    worker.kv_pool = SimpleNamespace(note_reference=lambda *a: noted.append(a), win_group=0,
                                     loaded_sigs=lambda rid: taken.append(rid) or dict(pool))
    worker._object_consistent = lambda k, data: True  # every store copy passes its own receipt
    worker._receipts = True
    worker._trailer_regions = 1
    worker._receipts_present = lambda names: [1, 0, 0, 0]
    sums = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    done = SimpleNamespace(synchronize=lambda: None)
    worker._reference_compare(transfers, 0, witness=[1.0, 2.0, (keys, [[64]] * 4, sums, done, None)])
    assert taken == [9]
    (compared, bad, missing, first_bad, classes, first_unexplained), = noted
    assert (compared, bad, missing, first_bad) == (4, 4, 0, keys[0])
    assert classes == {"ref_after_release_pages": 1, "ref_multi_writer_pages": 1, "ref_unsigned_window_pages": 1,
                       "ref_unexplained_pages": 1} and first_unexplained == keys[3]
    load = next(r for r in records(log) if r["op"] == "ref_load")
    assert [row[7] for row in load["pages"]] == ["ref_after_release_pages", "ref_multi_writer_pages",
                                                 "ref_unsigned_window_pages", "ref_unexplained_pages"]
    assert all(log.counts[k] == 1 for k in RE.REF_CLASSES)
