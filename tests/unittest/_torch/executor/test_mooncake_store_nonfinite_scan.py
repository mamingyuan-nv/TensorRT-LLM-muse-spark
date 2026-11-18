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
    stub._bad_keys = OrderedDict([("k1", None), ("k9", None)])
    stub._store = types.SimpleNamespace(remove=lambda key: removed.append(key) or 0)
    out = W.MooncakeStoreConnectorWorker._rewrite_bad_keys(stub, ["k0", "k1", "k2"], [1, 1, 0])
    assert out == [1, 0, 0] and removed == ["k1"]
    assert list(stub._bad_keys) == ["k9"] and stub._scan_totals["rewritten"] == 1


def test_bad_key_kept_while_the_pool_refuses_its_removal():
    from collections import OrderedDict

    stub = _worker_stub()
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
