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
        _scan_totals={"forks": 0, "forks_refused": 0, "fork_bytes": 0, "loads": 0, "loads_bad": 0, "load_bytes": 0},
    )


def _snapshot(fork_counts):
    return W._Snapshot(
        offset=0,
        keys=["own0", "own1", "fork0", "fork1"],
        addresses=[100, 200, 300, 400],
        sizes=[10, 10, 10, 10],
        meta=None,
        before={1: "b1", 3: "b3"},
        after={1: "a1", 3: "a3"},
        fork_indices=(2, 3),
        fork_scan=torch.tensor(fork_counts, dtype=torch.int64),
        fork_owners=((7, 1297),),
    )


def test_clean_fork_snapshot_is_kept():
    stub = _worker_stub()
    snap = _snapshot([0, 0])
    out = W.MooncakeStoreConnectorWorker._refuse_bad_fork(stub, snap)
    assert out is snap
    assert stub._scan_totals["forks"] == 1 and stub._scan_totals["forks_refused"] == 0


def test_fork_snapshot_with_nonfinite_bytes_is_refused_whole():
    stub = _worker_stub()
    out = W.MooncakeStoreConnectorWorker._refuse_bad_fork(stub, _snapshot([5, 2]))
    assert out.keys == ["own0", "own1"] and out.addresses == [100, 200] and out.sizes == [10, 10]
    assert out.before == {1: "b1"} and out.after == {1: "a1"}
    assert out.fork_scan is None and out.fork_indices == ()
    assert stub._scan_totals["forks_refused"] == 1 and stub._scan_totals["fork_bytes"] == 5


def test_fork_entries_are_marked():
    assert RequestTransfers(1).fork is False
    assert RequestTransfers(1, fork=True).fork is True
