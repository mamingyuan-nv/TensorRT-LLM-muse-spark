# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_MOONCAKE_STORE_NONFINITE_SCAN: the non-finite KV scans of the mooncake-store worker.

* ``scan_nonfinite`` counts e4m3 NaN bytes (0x7F / 0xFF) or BF16 Inf/NaN elements in raw device regions;
* a fork snapshot whose pages held any is refused as a whole (no page of it is put), other entries of the pass kept;
* fork entries are marked ``fork=True`` whether or not the pool evictor is configured.
(N7G 1993468: the three requests that attended over NaN KV were exactly the three resumers of one fork snapshot.)
"""

import threading
import types

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import RequestTransfers

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_scan_counts_fp8_nan_bytes_per_region():
    buf = torch.zeros(3, 4096, dtype=torch.uint8, device="cuda")
    buf[0, 10] = 0x7F
    buf[0, 4000:4005] = 0xFF
    buf[1, 7] = 0x7E  # finite (448)
    buf[2, 0] = 0xFF
    regions = [(buf[i].data_ptr(), 4096) for i in range(3)]
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    W.scan_nonfinite(regions, counts, 1, None)
    torch.cuda.synchronize()
    assert counts.tolist() == [7, 2]


@cuda
def test_scan_counts_bf16_inf_nan():
    buf = torch.ones(2, 1024, dtype=torch.bfloat16, device="cuda")
    buf[0, 3] = float("nan")
    buf[1, 9] = float("inf")
    buf[1, 10] = -float("inf")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    W.scan_nonfinite([(buf[i].data_ptr(), buf[i].numel() * 2) for i in range(2)], counts, 2, None)
    torch.cuda.synchronize()
    assert counts.tolist() == [3, 2]


def _worker_stub():
    return types.SimpleNamespace(
        _rank=0,
        _scan_lock=threading.Lock(),
        _scan_totals={"saves": 0, "saves_bad": 0, "save_pages_bad": 0, "save_bytes": 0, "forks": 0,
                      "forks_refused": 0, "loads": 0, "loads_bad": 0, "load_pages_bad": 0, "load_bytes": 0},
    )


def _snapshot(per_region):
    """Pages own0, own1 (request 3) and fork0, fork1 (request 7's fork entry), two regions (layers) per page."""
    return W._Snapshot(
        offset=0,
        keys=["own0", "own1", "fork0", "fork1"],
        addresses=[100, 200, 300, 400],
        sizes=[10, 10, 10, 10],
        meta=None,
        before={1: "b1", 3: "b3"},
        after={1: "a1", 3: "a3"},
        scan_pages=(0, 0, 1, 1, 2, 2, 3, 3),
        scan_counts=torch.tensor(per_region, dtype=torch.int32),
        page_requests=(3, 3, 7, 7),
        fork_indices=(2, 3),
        fork_owners=((7, 1297),),
    )


def test_clean_pass_is_stored_whole():
    stub = _worker_stub()
    out = W.MooncakeStoreConnectorWorker._refuse_nonfinite(stub, _snapshot([0] * 8))
    assert out.keys == ["own0", "own1", "fork0", "fork1"] and out.scan_counts is None
    assert stub._scan_totals["saves"] == 1 and stub._scan_totals["saves_bad"] == 0


def test_nonfinite_own_page_is_dropped_alone():
    stub = _worker_stub()
    out = W.MooncakeStoreConnectorWorker._refuse_nonfinite(stub, _snapshot([0, 0, 0, 4, 0, 0, 0, 0]))
    assert out.keys == ["own0", "fork0", "fork1"] and out.addresses == [100, 300, 400]
    assert out.before == {2: "b3"} and out.after == {2: "a3"}
    assert out.fork_indices == (1, 2) and out.page_requests == (3, 7, 7)
    assert stub._scan_totals["save_pages_bad"] == 1 and stub._scan_totals["forks_refused"] == 0


def test_fork_snapshot_with_a_nonfinite_page_is_refused_whole():
    stub = _worker_stub()
    out = W.MooncakeStoreConnectorWorker._refuse_nonfinite(stub, _snapshot([0, 0, 0, 0, 0, 0, 5, 0]))
    assert out.keys == ["own0", "own1"] and out.fork_indices == ()
    assert stub._scan_totals["forks_refused"] == 1 and stub._scan_totals["save_bytes"] == 5


def test_fork_entries_are_marked():
    assert RequestTransfers(1).fork is False
    assert RequestTransfers(1, fork=True).fork is True


@cuda
def test_scan_reports_per_region_counts():
    buf = torch.zeros(4, 512, dtype=torch.uint8, device="cuda")
    buf[1, 3] = 0x7F
    buf[3, :2] = 0xFF
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    per = torch.zeros(4, dtype=torch.int32, device="cuda")
    W.scan_nonfinite([(buf[i].data_ptr(), 512) for i in range(4)], counts, 1, None, per)
    torch.cuda.synchronize()
    assert per.tolist() == [0, 1, 0, 2] and counts.tolist() == [3, 2]


def test_bad_key_is_removed_and_rewritten_by_the_next_save():
    from collections import OrderedDict

    removed = []
    stub = _worker_stub()
    stub._tombstones, stub._rewritten_tombstones = False, set()
    stub._bad_keys = OrderedDict([("k1", None), ("k9", None)])
    stub._store = types.SimpleNamespace(remove=lambda key: removed.append(key) or 0)
    out = W.MooncakeStoreConnectorWorker._rewrite_bad_keys(stub, ["k0", "k1", "k2"], [1, 1, 0])
    assert out == [1, 0, 0] and removed == ["k1"]
    assert list(stub._bad_keys) == ["k9"] and stub._scan_totals["rewritten"] == 1


def test_bad_key_kept_while_the_pool_refuses_its_removal():
    from collections import OrderedDict

    stub = _worker_stub()
    stub._tombstones, stub._rewritten_tombstones = False, set()
    stub._bad_keys = OrderedDict([("k1", None)])
    stub._store = types.SimpleNamespace(remove=lambda key: -706)  # OBJECT_HAS_LEASE
    out = W.MooncakeStoreConnectorWorker._rewrite_bad_keys(stub, ["k1"], [1])
    assert out == [1] and "k1" in stub._bad_keys


@cuda
@pytest.mark.parametrize("gib", [0.25, 1.3])
def test_scan_throughput(gib):
    """Microbenchmark (prints): one scan over `gib` GiB of 64 KiB page regions, the size of a long restore."""
    region = 64 << 10
    n = int(gib * (1 << 30)) // region
    buf = torch.zeros(n, region, dtype=torch.uint8, device="cuda")
    regions = [(buf[i].data_ptr(), region) for i in range(n)]
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    W.scan_nonfinite(regions, counts, 1, None)  # build + warm
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    W.scan_nonfinite(regions, counts, 1, None)
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end)
    print(f"non-finite scan: {gib} GiB in {n} regions: {ms:.3f} ms on device ({gib / (ms / 1000):.0f} GiB/s)")
    assert counts.tolist() == [0, 0]


def _bf16_with_7f_bytes(n):
    """Finite BF16 values whose low (mantissa) byte is 0x7F / 0xFF: e4m3 NaN bytes if read with the wrong type."""
    bits = torch.tensor([0x3F7F, 0x3FFF, 0xBF7F - 0x10000, 0x40FF] * (n // 4), dtype=torch.int16)
    values = bits.view(torch.bfloat16)
    assert bool(torch.isfinite(values.float()).all())
    return values


@cuda
def test_bf16_drafter_region_is_not_read_as_fp8():
    """C8 1995183: the DFlash drafter's BF16 layers share the sliding-window pages with the FP8 target layers; scanning
    them with the FP8 mask refused every window page. Per-region element sizes count 0 there."""
    bf = _bf16_with_7f_bytes(1024).cuda()
    fp8 = torch.zeros(512, dtype=torch.uint8, device="cuda")
    fp8[5] = 0x7F
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    per = torch.zeros(2, dtype=torch.int32, device="cuda")
    W.scan_nonfinite([(fp8.data_ptr(), 512, 1), (bf.data_ptr(), bf.numel() * 2, 2)], counts, 1, None, per)
    torch.cuda.synchronize()
    assert counts.tolist() == [1, 1] and per.tolist() == [1, 0]
    wrong = torch.zeros(2, dtype=torch.int64, device="cuda")
    W.scan_nonfinite([(bf.data_ptr(), bf.numel() * 2, 1)], wrong, 1, None)  # the C8 mistake, for the record
    torch.cuda.synchronize()
    assert wrong[0].item() > 0


@cuda
def test_region_of_unknown_type_is_skipped():
    buf = torch.full((256,), 0xFF, dtype=torch.uint8, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    per = torch.zeros(1, dtype=torch.int32, device="cuda")
    W.scan_nonfinite([(buf.data_ptr(), 256, 0)], counts, 1, None, per)
    torch.cuda.synchronize()
    assert counts.tolist() == [0, 0] and per.tolist() == [0]


def test_region_dtype_from_layer_dtypes():
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import KvCacheBufferRef, _region_dtype
    from tensorrt_llm.bindings import DataType

    manager = types.SimpleNamespace(get_layer_dtype=lambda layer: DataType.FP8 if layer < 62 else DataType.BF16)
    target = [KvCacheBufferRef(layer, role) for layer in (0, 2) for role in ("key", "value")]
    drafter = [KvCacheBufferRef(layer, role) for layer in (62, 63) for role in ("key", "value")]
    assert _region_dtype(manager, target) == torch.float8_e4m3fn
    assert _region_dtype(manager, drafter) == torch.bfloat16
    assert _region_dtype(manager, target + drafter) is None  # mixed: never guessed
    assert _region_dtype(manager, [KvCacheBufferRef(0, "key_block_scale")]) is None
    assert _region_dtype(types.SimpleNamespace(), target) is None


# ---- CHECKSUM_ENV: end-to-end page checksum ---------------------------------------------------------------------------


def test_trailer_roundtrip_and_bad_magic():
    raw = W.pack_trailer([1, (1 << 64) - 1], 2)
    assert len(raw) == 24 and W.unpack_trailer(raw, 2) == (1, (1 << 64) - 1)
    assert W.unpack_trailer(b"\0" * 24, 2) is None
    assert W.pack_trailer([7], 2)[16:] == b"\0" * 8  # a one-region page pads the second slot


def _page(seed, nbytes=3 * 4096, split=8192):
    """Random but finite page bytes: an FP8 region [0, split) and a BF16 region [split, nbytes)."""
    g = torch.Generator().manual_seed(seed)
    page = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g)
    fp8 = page[:split]
    fp8[(fp8 & 0x7F) == 0x7F] = 0x11
    bf16 = page[split:].view(torch.int16)
    bf16[(bf16 & 0x7F80) == 0x7F80] = 0x3F80
    return page


def _ref_sums(page, split=8192):
    return [W.region_checksum_reference(page[:split], 0), W.region_checksum_reference(page[split:], split // 8)]


@pytest.mark.parametrize(
    "corrupt",
    ["foreign_swap", "bf16_region_over_fp8", "stale_finite_rows"],
)
def test_reference_checksum_catches_wrong_but_finite_bytes(corrupt):
    good, other = _page(1), _page(2)
    bad = good.clone()
    if corrupt == "foreign_swap":
        bad[:] = other  # another page's bytes under this key
    elif corrupt == "bf16_region_over_fp8":
        bad[:4096] = good[8192:]  # the page's BF16 region landing on the head of its FP8 region (C8g pattern)
    else:
        bad[2048:2112] = other[2048:2112]  # one stale 64-byte row, all of it finite
    assert _ref_sums(bad) != _ref_sums(good)


@cuda
def test_device_checksum_matches_reference():
    page = _page(3).cuda()
    regions = [(page.data_ptr(), 8192, 1, 0, 0), (page.data_ptr() + 8192, 4096, 2, 1, 1024)]
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    sums = torch.zeros(2, dtype=torch.int64, device="cuda")
    W.scan_nonfinite(regions, counts, 1, None, sums=sums, scan=False)
    torch.cuda.synchronize()
    assert [v & ((1 << 64) - 1) for v in sums.tolist()] == _ref_sums(page.cpu())


def _load_stub(pages, trailers_ok=True):
    """A worker stub whose `_resolve` names device `pages` (two regions each, lg0) for `_scan_load`."""
    from collections import OrderedDict

    removed = []
    keys = [f"k{i}" for i in range(len(pages))]
    addresses = [[p.data_ptr(), p.data_ptr() + 8192] for p in pages]
    sizes = [[8192, 4096] for _ in pages]
    stub = types.SimpleNamespace(
        _rank=0, _checksum=True, _nonfinite_scan=True, _kv_element_size=1, _trailer_regions=2,
        _region_elements={0: [1, 2]}, _device_index=torch.cuda.current_device(), _scan_lock=threading.Lock(),
        _scan_totals={"loads": 0, "loads_bad": 0, "load_bytes": 0, "load_pages_bad": 0, "ck_pages": 0,
                      "ck_mismatch_pages": 0, "ck_mismatch_loads": 0, "ck_unverified": 0},
        _bad_keys=OrderedDict(), _tombstones=False,
        _store=types.SimpleNamespace(remove=lambda key: removed.append(key) or 0),
        _resolve=lambda transfers: (keys, addresses, sizes, len(keys)),
    )
    stub._checksum_regions = types.MethodType(W.MooncakeStoreConnectorWorker._checksum_regions, stub)
    for name in ("_judge_load", "_drop_failed_keys", "_cool_down"):
        setattr(stub, name, types.MethodType(getattr(W.MooncakeStoreConnectorWorker, name), stub))
    stub._put_tombstones = lambda keys: 0
    stub._describe_nonfinite_pages = types.MethodType(W.MooncakeStoreConnectorWorker._describe_nonfinite_pages, stub)
    stub._describe_mismatches = types.MethodType(W.MooncakeStoreConnectorWorker._describe_mismatches, stub)
    stub._describe_placement = lambda keys: ""
    transfers = [types.SimpleNamespace(request_id=9, pages=[types.SimpleNamespace(layer_group_id=0)] * len(pages))]
    return stub, transfers, removed


def _trailer(page, key):
    """What the save writes for `page` stored under `key`: its region sums bound to the key."""
    return tuple(W.bind_sums(key, _ref_sums(page), [8192, 4096]))


@cuda
@pytest.mark.parametrize("corrupt", [None, "foreign_swap", "bf16_region_over_fp8", "stale_finite_rows"])
def test_load_verification_fails_wrong_bytes(corrupt):
    good = [_page(10), _page(11)]
    trailers = [_trailer(p, f"k{i}") for i, p in enumerate(good)]  # what the save wrote
    loaded = [p.clone() for p in good]
    if corrupt == "foreign_swap":
        loaded[1] = good[0].clone()
    elif corrupt == "bf16_region_over_fp8":
        loaded[1][:4096] = good[1][8192:]
    elif corrupt == "stale_finite_rows":
        loaded[1][2048:2112] = _page(12)[2048:2112]
    loaded = [p.cuda() for p in loaded]
    stub, transfers, removed = _load_stub(loaded)
    bad = W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None, trailers=list(trailers))
    if corrupt is None:
        assert bad == 0 and removed == [] and stub._scan_totals["ck_pages"] == 2
    else:
        assert bad >= 1 and "k1" in removed and "k0" not in removed
        assert stub._scan_totals["ck_mismatch_pages"] == 1 and "k1" in stub._bad_keys


@cuda
def test_load_without_a_valid_trailer_fails():
    loaded = [_page(20).cuda()]
    stub, transfers, removed = _load_stub(loaded)
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None, trailers=[None]) == 1
    assert removed == ["k0"]


@cuda
@pytest.mark.parametrize("gib", [0.25, 1.3])
def test_scan_and_checksum_throughput(gib):
    """Microbenchmark (prints): the fused non-finite scan + checksum over `gib` GiB of 64 KiB FP8 regions."""
    region = 64 << 10
    n = int(gib * (1 << 30)) // region
    buf = torch.zeros(n, region, dtype=torch.uint8, device="cuda")
    regions = [(buf[i].data_ptr(), region, 1, i, 0) for i in range(n)]
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    sums = torch.zeros(n, dtype=torch.int64, device="cuda")
    W.scan_nonfinite(regions, counts, 1, None, sums=sums)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    W.scan_nonfinite(regions, counts, 1, None, sums=sums)
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end)
    print(f"scan + checksum: {gib} GiB in {n} regions: {ms:.3f} ms on device ({gib / (ms / 1000):.0f} GiB/s)")


@cuda
def test_whole_foreign_object_with_its_own_trailer_fails():
    """The C8g / N7G worry: the pool hands back another key's object, trailer included. Its trailer is internally
    consistent with its bytes, but it is bound to the other key."""
    good = [_page(30), _page(31)]
    loaded = [good[0].cuda(), good[0].clone().cuda()]  # key k1 got k0's object ...
    trailers = [_trailer(good[0], "k0"), _trailer(good[0], "k0")]  # ... and k0's trailer
    stub, transfers, removed = _load_stub(loaded)
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None, trailers=trailers) == 1
    assert removed == ["k1"]


@cuda
@pytest.mark.parametrize("corrupt", [False, True])
def test_every_verified_load_feeds_the_breaker(corrupt):
    good = [_page(40), _page(41)]
    trailers = [_trailer(p, f"k{i}") for i, p in enumerate(good)]
    loaded = [p.clone() for p in good]
    if corrupt:
        loaded[0][100] ^= 1
    loaded = [p.cuda() for p in loaded]  # kept alive: the stub holds only their addresses
    stub, transfers, _ = _load_stub(loaded)
    noted = []
    stub._breaker = types.SimpleNamespace(note_load=lambda bad, what="": noted.append((bad, what)))
    W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None, trailers=trailers)
    assert [bad for bad, _ in noted] == [corrupt] and "request(s) [9]" in noted[0][1]


@cuda
def test_load_verification_is_ordered_on_the_loader_stream():
    """C8h 2002015: the sums were zero-filled on the thread's default stream and summed on the loader's; with the
    default stream busy the fill ran after the kernel, and every page of the load "mismatched"."""
    good = [_page(60), _page(61)]
    trailers = [_trailer(p, f"k{i}") for i, p in enumerate(good)]
    loaded = [p.cuda() for p in good]  # kept alive: the stub holds only their addresses
    stub, transfers, removed = _load_stub(loaded)
    loader = torch.cuda.Stream()
    torch.cuda.synchronize()
    torch.cuda._sleep(int(2e9))  # the default stream stays busy well past the kernel
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, loader, trailers=trailers) == 0
    assert removed == [] and stub._scan_totals["ck_mismatch_pages"] == 0
    torch.cuda.synchronize()


def test_mismatch_diagnosis_names_permutations_and_zero_sums():
    keys = ["k0", "k1", "k2"]
    sizes = [[8192, 4096]] * 3
    pages = [_page(50 + i) for i in range(3)]
    content = [_ref_sums(p) for p in pages]
    trailers = [_trailer(p, k) for p, k in zip(pages, keys)]
    got = list(content[1]) + list(content[0]) + [0, 0]  # pages 0 and 1 swapped; page 2 summed as zeros
    stub = types.SimpleNamespace(_trailer_regions=2)
    text = W.MooncakeStoreConnectorWorker._describe_mismatches(
        stub, keys, sizes, trailers, got, {0: [0, 1], 1: [0, 1], 2: [0, 1]}
    )
    assert "1 of 3 with all-zero computed sums" in text and "2 holding another page of this load" in text
    assert "page 0 (k0) holds page 1's bytes (k1)" in text and "page 1 (k1) holds page 0's bytes (k0)" in text


def test_object_consistency_on_host_bytes():
    page = _page(70)
    raw = page.numpy().tobytes() + W.pack_trailer(_trailer(page, "x/lg0/t32b12312/k"), 2)
    stub = types.SimpleNamespace(
        _checksum=True, _trailer_bytes=24, _trailer_regions=2,
        _addressing=types.SimpleNamespace(layer_group_ids=(0,), buffers=lambda g, i: ([0, 8192], [8192, 4096])),
    )
    check = W.MooncakeStoreConnectorWorker._object_consistent
    assert check(stub, "x/lg0/t32b12312/k", raw) is True
    assert check(stub, "x/lg0/t32b12312/other", raw) is False  # bound to another key
    assert check(stub, "x/lg0/t32b12312/k", raw[:100] + b"\x01" + raw[101:]) is False
    assert check(stub, "x/lg0/t32b12312/k", raw[:-24] + bytes(24)) is False  # no valid trailer
    assert check(stub, "x/lg7/t32b12312/k", raw) is None


# ---- RECEIPTS_ENV: the checksum in a receipt's name, page objects exactly their payload ----------------------------


class _ReceiptPool:
    """Receipt names that exist; removals recorded; `fail` makes every existence call raise."""

    def __init__(self, names=()):
        self.names = set(names)
        self.removed = []
        self.fail = False

    def batch_is_exist(self, keys):
        if self.fail:
            raise RuntimeError("master unreachable")
        return [1 if key in self.names else 0 for key in keys]

    def remove(self, key):
        self.removed.append(key)
        return 0


def _receipt_load_stub(pages, pool):
    """`_load_stub` with receipts on: the load checks "<key>#c<fold of the device sums>" in `pool`."""
    stub, transfers, _ = _load_stub(pages)
    stub._receipts, stub._store, stub._probe_chunk, stub._probe_pool = True, pool, 0, None
    for name in ("_check_receipts", "_receipts_present", "_receipt_evidence"):
        setattr(stub, name, types.MethodType(getattr(W.MooncakeStoreConnectorWorker, name), stub))
    stub._scan_totals.update(rc_probe_failed=0)
    stub.tombstoned = []
    stub._put_tombstones = lambda keys: stub.tombstoned.extend(keys) or len(keys)
    return stub, transfers


def _receipt(page, key):
    """The receipt a save of `page` under `key` writes: its name carries the fold of the page's region sums."""
    return W.receipt_key(key, W.fold_checksum(_ref_sums(page)))


@cuda
def test_device_sums_fold_to_the_receipt_the_save_names():
    """Save and load fold the same device sums: the receipt a save writes is the one a load of those bytes asks for."""
    page = _page(80).cuda()
    regions = [(page.data_ptr(), 8192, 1, 0, 0), (page.data_ptr() + 8192, 4096, 2, 1, 1024)]
    sums = torch.zeros(2, dtype=torch.int64, device="cuda")
    W.scan_nonfinite(regions, torch.zeros(2, dtype=torch.int64, device="cuda"), 1, None, sums=sums, scan=False)
    torch.cuda.synchronize()
    got = [v & ((1 << 64) - 1) for v in sums.tolist()]
    assert W.receipt_key("k", W.fold_checksum(got)) == _receipt(page.cpu(), "k")


@cuda
@pytest.mark.parametrize("corrupt", [None, "foreign_swap", "bf16_region_over_fp8", "stale_finite_rows"])
@pytest.mark.parametrize("saved_here", [False, True])
def test_receipt_load_verification_fails_wrong_bytes(corrupt, saved_here):
    """Every wrong page fails its load. Corrupt (tombstoned, breaker-counted) only with evidence: the bytes carry
    another page's receipt (foreign), or this rank saved the key and the receipt of what it saved is there (then the
    regions that differ are named); otherwise unverifiable (removed, not tombstoned)."""
    good = [_page(90), _page(91)]
    pool = _ReceiptPool(_receipt(p, f"k{i}") for i, p in enumerate(good))  # what the saves wrote
    loaded = [p.clone() for p in good]
    if corrupt == "foreign_swap":
        loaded[1] = good[0].clone()
    elif corrupt == "bf16_region_over_fp8":
        loaded[1][:4096] = good[1][8192:]
    elif corrupt == "stale_finite_rows":
        loaded[1][2048:2112] = _page(92)[2048:2112]
    loaded = [p.cuda() for p in loaded]
    stub, transfers = _receipt_load_stub(loaded, pool)
    if saved_here:
        from collections import OrderedDict

        stub._saved_sums = OrderedDict((hash(f"k{i}"), tuple(_ref_sums(p))) for i, p in enumerate(good))
    bad = W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None)
    if corrupt is None:
        assert bad == 0 and pool.removed == [] and stub._scan_totals["ck_pages"] == 2
        return
    assert bad >= 1 and pool.removed == ["k1"] and "k1" in stub._bad_keys
    if corrupt == "foreign_swap" or saved_here:
        assert stub._scan_totals["ck_mismatch_pages"] == 1 and stub.tombstoned == ["k1"]
    elif corrupt == "bf16_region_over_fp8":
        # BF16 bytes read as FP8 hold NaN encodings: the non-finite scan proves the page bad on its own.
        assert stub._scan_totals["load_pages_bad"] == 1 and stub.tombstoned == ["k1"]
        assert stub._scan_totals.get("unverified_receipt", 0) == 0
    else:
        assert stub._scan_totals["ck_mismatch_pages"] == 0 and stub.tombstoned == []
        assert stub._scan_totals["unverified_receipt"] == 1


@cuda
def test_receipt_evidence_names_the_regions_that_differ():
    """A stale row in the FP8 region (region 0) of a page this rank saved: corrupt, region 0 named."""
    good = _page(88)
    loaded = good.clone()
    loaded[2048:2112] = _page(89)[2048:2112]
    pool = _ReceiptPool([_receipt(good, "k0")])
    stub, transfers = _receipt_load_stub([loaded.cuda()], pool)
    from collections import OrderedDict

    stub._saved_sums = OrderedDict([(hash("k0"), tuple(_ref_sums(good)))])
    keys, _, sizes, _ = stub._resolve(transfers)
    got = [v & ((1 << 64) - 1) for v in _ref_sums(loaded)]
    folds, missing, _ = stub._check_receipts(keys, sizes, got)
    corrupt, text = stub._receipt_evidence(keys, sizes, got, folds, missing)
    assert corrupt == {0: [0]} and "regions [0]" in text


@cuda
def test_receipt_load_whole_foreign_object_fails():
    """Another key's whole object (its own receipt exists, under its own key) does not verify under this key."""
    good = [_page(93), _page(94)]
    pool = _ReceiptPool([_receipt(good[0], "k0"), _receipt(good[1], "k1")])
    loaded = [good[0].cuda(), good[0].clone().cuda()]  # kept alive: the stub holds only their addresses
    stub, transfers = _receipt_load_stub(loaded, pool)
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None) == 1 and pool.removed == ["k1"]


@cuda
def test_receipt_load_of_either_writers_bytes_passes():
    """C8q: two ranks put k0 with different bytes; whichever the object holds has its writer's receipt."""
    a, b = _page(95), _page(96)
    pool = _ReceiptPool([_receipt(a, "k0"), _receipt(b, "k0")])
    for held in (a, b):
        loaded = [held.cuda()]  # kept alive: the stub holds only its address
        stub, transfers = _receipt_load_stub(loaded, pool)
        assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None) == 0
    assert pool.removed == []


@cuda
def test_receipt_missing_fails_and_an_unanswered_check_fails_unverified():
    page = _page(97)
    loaded = [page.cuda()]  # kept alive: the stub holds only its address
    stub, transfers = _receipt_load_stub(loaded, _ReceiptPool())  # the receipt is gone
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None) == 1
    assert stub._store.removed == ["k0"] and stub.tombstoned == []  # unverifiable: removed, not tombstoned
    assert stub._scan_totals["unverified_receipt"] == 1
    pool = _ReceiptPool([_receipt(page, "k0")])
    pool.fail = True
    stub, transfers = _receipt_load_stub(loaded, pool)
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None) == 1  # the load fails ...
    assert pool.removed == [] and stub._scan_totals["ck_unverified"] == 1  # ... and nothing is removed
    assert stub._scan_totals["rc_probe_failed"] == 1


@cuda
@pytest.mark.parametrize("case", ["clean", "foreign", "receipt_lost"])
def test_every_receipt_verified_load_feeds_the_breaker(case):
    """Every load is noted; only a page proven wrong counts as bad (a missing receipt alone is not proof)."""
    good = [_page(98), _page(99)]
    pool = _ReceiptPool(_receipt(p, f"k{i}") for i, p in enumerate(good))
    loaded = [p.clone() for p in good]
    if case == "foreign":
        loaded[0] = good[1].clone()
    elif case == "receipt_lost":
        pool.names.discard(_receipt(good[0], "k0"))
    loaded = [p.cuda() for p in loaded]
    stub, transfers = _receipt_load_stub(loaded, pool)
    noted = []
    stub._breaker = types.SimpleNamespace(note_load=lambda bad, what="": noted.append((bad, what)))
    assert (W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, None) > 0) == (case != "clean")
    assert [bad for bad, _ in noted] == [case == "foreign"]


@cuda
def test_receipt_load_verification_is_ordered_on_the_loader_stream():
    good = [_page(100), _page(101)]
    pool = _ReceiptPool(_receipt(p, f"k{i}") for i, p in enumerate(good))
    loaded = [p.cuda() for p in good]  # kept alive: the stub holds only their addresses
    stub, transfers = _receipt_load_stub(loaded, pool)
    loader = torch.cuda.Stream()
    torch.cuda.synchronize()
    torch.cuda._sleep(int(2e9))  # the default stream stays busy well past the kernel
    assert W.MooncakeStoreConnectorWorker._scan_load(stub, transfers, loader) == 0 and pool.removed == []
    torch.cuda.synchronize()


def test_key_term_depends_on_key_region_and_size():
    base = W.key_term("k", 0, 4096)
    assert base != W.key_term("k2", 0, 4096) and base != W.key_term("k", 1, 4096) and base != W.key_term("k", 0, 8192)
    assert W.bind_sums("k", [5], [4096]) == [(5 + base) & ((1 << 64) - 1)]


class _FakePool:
    """Objects by key; remove refuses keys in `leased`."""

    def __init__(self, keys, leased=()):
        self.objects = set(keys)
        self.leased = set(leased)
        self.registered = []

    def batch_is_exist(self, keys):
        return [1 if key in self.objects else 0 for key in keys]

    def remove(self, key):
        if key in self.leased:
            return -706
        if key not in self.objects:
            return -704
        self.objects.discard(key)
        return 0

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return 0

    def batch_put_from_multi_buffers(self, keys, addresses, sizes):
        self.objects.update(keys)
        return [0] * len(keys)


def _tombstone_stub(pool):
    from collections import OrderedDict

    stub = _worker_stub()
    stub._tombstones, stub._rewritten_tombstones, stub._bad_keys = True, set(), OrderedDict()
    stub._store, stub._tombstone_buffer, stub._tombstone_lock = pool, None, threading.Lock()
    stub._tombstones_seen, stub._tombstone_poll_at = True, 0.0
    return stub


def test_tombstone_from_another_rank_forces_a_rewrite():
    pool = _FakePool({"k0", "k1", "k2", "k1#bad"})
    stub = _tombstone_stub(pool)  # this rank never loaded k1 itself
    present = W.MooncakeStoreConnectorWorker._rewrite_bad_keys(stub, ["k0", "k1", "k2"], [1, 1, 1])
    assert present == [1, 0, 1] and "k1" not in pool.objects and stub._rewritten_tombstones == {"k1"}
    W.MooncakeStoreConnectorWorker._drop_tombstones(stub, ["k1"])
    assert "k1#bad" not in pool.objects and stub._rewritten_tombstones == set()


def test_tombstoned_key_still_leased_is_kept_for_a_later_save():
    pool = _FakePool({"k1", "k1#bad"}, leased={"k1"})
    stub = _tombstone_stub(pool)
    assert W.MooncakeStoreConnectorWorker._rewrite_bad_keys(stub, ["k1"], [1]) == [1]
    assert "k1#bad" in pool.objects and stub._rewritten_tombstones == set()


def test_load_hit_writes_tombstones_for_every_rank():
    pool = _FakePool(set())
    stub = _tombstone_stub(pool)
    assert W.MooncakeStoreConnectorWorker._put_tombstones(stub, ["k3", "k4"]) == 2
    assert {"k3#bad", "k4#bad", W.TOMBSTONE_MARKER} <= pool.objects and len(pool.registered) == 1
    assert stub._scan_totals["tombstones"] == 2


def test_dedupe_checks_tombstones_only_after_some_rank_wrote_one():
    pool = _FakePool({"k1"})
    other = _tombstone_stub(pool)
    other._tombstones_seen = False
    other._rank = 1
    assert W.MooncakeStoreConnectorWorker._tombstones_live(other) is False  # clean run: one poll, then quiet
    assert other._tombstone_poll_at > 0
    loader = _tombstone_stub(pool)
    loader._tombstones_seen = False
    W.MooncakeStoreConnectorWorker._put_tombstones(loader, ["k1"])  # the loader's hit, on another rank
    assert loader._tombstones_seen and W.TOMBSTONE_MARKER in pool.objects
    assert W.MooncakeStoreConnectorWorker._tombstones_live(other) is False  # not before its next poll
    other._tombstone_poll_at = 0.0
    assert W.MooncakeStoreConnectorWorker._tombstones_live(other) is True
    assert W.MooncakeStoreConnectorWorker._rewrite_bad_keys(other, ["k1"], [1]) == [0]


def test_tombstones_off_never_probe():
    pool = _FakePool({"k1", "k1#bad", W.TOMBSTONE_MARKER})
    stub = _tombstone_stub(pool)
    stub._tombstones = False
    pool.batch_is_exist = None  # any probe would raise
    assert W.MooncakeStoreConnectorWorker._tombstones_live(stub) is False
    assert W.MooncakeStoreConnectorWorker._rewrite_bad_keys(stub, ["k1"], [1]) == [1]
