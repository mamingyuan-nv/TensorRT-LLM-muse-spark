# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""s8mcdg (DIAGNOSTIC): TRTLLM_MOONCAKE_STORE_DIGEST2_DIR byte-path digests and the page alias check.

Off by default (no file, no claims). On, a clean save -> pool -> load round trip writes equal digests at every point
(S0 device at put start, SS staged bytes, SD device at staging, LG pool bytes, LD device after scatter, LE device at
load end), with request / layer group / page per line; and a page claimed by two requests' saves or loads for
different blocks is reported as an alias.
"""

import os
from collections import defaultdict

import pytest
import torch
from test_mooncake_store_adp import (  # noqa: F401 - fixtures are used by name
    TOKENS_PER_BLOCK,
    WINDOW,
    byte_store,
    device_layout,
    fake_layout,
    make_worker,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import PageTransfer, RequestTransfers


def _lines(directory):
    out = []
    for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name)) as f:
            out += [line.split() for line in f]
    return out


def test_digest2_is_off_by_default(store_config, byte_store, monkeypatch):
    monkeypatch.delenv(worker_module.DIGEST2_DIR_ENV, raising=False)
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout(window=WINDOW)) as worker:
        assert worker._dg2 is None
        worker._claim([RequestTransfers(1, [PageTransfer(b"\x01" * 16, 1, 3)])], "save")
        assert not worker._claims


def test_alias_check_reports_two_owners_of_one_page(store_config, byte_store, monkeypatch, tmp_path):
    monkeypatch.setenv(worker_module.DIGEST2_DIR_ENV, str(tmp_path / "dg2"))
    with make_worker(byte_store, monkeypatch, rank=0, layout=fake_layout(window=WINDOW)) as worker:
        a, b = b"\x0a" * 16, b"\x0b" * 16
        saves = [RequestTransfers(1, [PageTransfer(a, 1, 5)])]
        worker._claim(saves, "save")
        worker._claim([RequestTransfers(1, [PageTransfer(a, 1, 5)])], "save")  # same request: no alias
        worker._claim([RequestTransfers(2, [PageTransfer(a, 1, 5)])], "save")  # same block (shared page): no alias
        worker._claim([RequestTransfers(3, [PageTransfer(b, 1, 5)])], "load")  # other request, other block: alias
        worker._claim([RequestTransfers(4, [PageTransfer(b, 1, 6)])], "load")  # other page: no alias
        aliases = [line for line in _lines(tmp_path / "dg2") if line[0] == "A"]
        assert len(aliases) == 3  # request 3 against request 1's two claims and request 2's
        assert aliases[0][1:3] == ["1", "5"] and aliases[0][5:7] == ["3", "load"] and aliases[0][8:10] == ["1", "save"]
        worker._release(saves, "save")
        worker._release(saves, "save")
        worker._release([RequestTransfers(2, [PageTransfer(a, 1, 5)])], "save")
        worker._release([RequestTransfers(3, [PageTransfer(b, 1, 5)])], "load")
        worker._claim([RequestTransfers(5, [PageTransfer(a, 1, 5)])], "load")  # page free again: no alias
        assert len([line for line in _lines(tmp_path / "dg2") if line[0] == "A"]) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for staging")
def test_digest2_round_trip_is_equal_at_every_point(store_config, byte_store, monkeypatch, tmp_path):
    torch.cuda.set_device(0)
    page, slots = 4096, 12
    sizes = [page * slots, 2 * page * slots] * 2

    def pools(seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return [torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen) for n in sizes]

    src_pools, dst_pools = pools(71), pools(72)
    src_layout = device_layout(src_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    dst_layout = device_layout(dst_pools, page_bytes=page, num_slots=slots, window=WINDOW)
    monkeypatch.setenv(worker_module.DIGEST2_DIR_ENV, str(tmp_path / "dg2"))
    monkeypatch.setenv(worker_module.DIGEST2_SAMPLE_ENV, "1")
    hashes = list(BlockHashChain(TOKENS_PER_BLOCK).extend(list(range(5 * TOKENS_PER_BLOCK))))
    src_slots, dst_slots = [1, 4, 7, 9], [11, 0, 5, 2]
    with make_worker(byte_store, monkeypatch, rank=2, layout=src_layout) as saver:
        saver._save_stream = torch.cuda.Stream()
        saves = RequestTransfers(10, [PageTransfer(hashes[b], g, s) for b, s in enumerate(src_slots) for g in (0, 1)])
        assert saver._put([saves])[:2] == (8, 0)
        assert saver._put([saves])[:2] == (0, 8)  # second time: SP marks
        with make_worker(byte_store, monkeypatch, rank=7, layout=dst_layout) as loader:
            loads = RequestTransfers(20, [PageTransfer(hashes[b], g, s) for b, s in enumerate(dst_slots) for g in (0, 1)])
            stream = torch.cuda.Stream()
            loader._load_pages([loads], loader._load_staging, int(stream.cuda_stream))
            stream.synchronize()
    by_key = defaultdict(lambda: defaultdict(set))
    fields = {}
    for line in _lines(tmp_path / "dg2"):
        op, key, digest = line[:3]
        by_key[key][op].add(digest)
        fields[(op, key)] = line[3:]
    assert len(by_key) == 8
    for key, ops in by_key.items():
        assert set(ops) == {"S0", "SS", "SD", "SR", "SP", "LG", "LD", "LE"}, (key, set(ops))
        digests = set().union(*(ops[op] for op in ("S0", "SS", "SD", "LG", "LD", "LE")))
        assert len(digests) == 1, (key, dict(ops))
        assert ops["SP"] == {"-"}
        t, rank, request, group, slot = fields[("SS", key)]
        assert rank == "2" and request == "10" and group in ("0", "1") and int(slot) in src_slots
        t, rank, request, group, slot = fields[("LD", key)]
        assert rank == "7" and request == "20" and int(slot) in dst_slots
