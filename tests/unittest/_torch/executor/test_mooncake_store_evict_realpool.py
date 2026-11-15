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
"""The pool evictor (E4) against a live Mooncake master: it engages, removes whole units, never removes a key a lookup
leased, and an older end's eviction leaves a newer end's window and rewind tail intact."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import threading
import time

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
    StoreRole,
    local_address,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction as eviction_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.eviction import (
    PoolEvictor,
    commit_block,
    endpoint_message,
    read_pool_fill,
    serve,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import _open_store

pytestmark = pytest.mark.skipif(shutil.which("mooncake_master") is None, reason="needs the mooncake_master binary")

WINDOW, GLOBAL = 0, 1
PAGE = 256 << 10
NS = {WINDOW: f"evict-test/m/w1r0/lg0/t32b{PAGE}", GLOBAL: f"evict-test/m/w1r0/lg1/t32b{PAGE}"}
WINDOW_BLOCKS, TAIL_BLOCKS, SINKS = 4, 2, 1
LEASE_MS = 3000
KEEPER_SEGMENT = 64 << 20


def _free_ports(n):
    sockets = [socket.socket() for _ in range(n)]
    for s in sockets:
        s.bind(("", 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


def _chain(seed, n):
    return [hashlib.blake2b(f"{seed}/{i}".encode(), digest_size=16).digest() for i in range(n)]


def _unit_blocks(end):
    return [*range(SINKS), *range(max(SINKS, end - TAIL_BLOCKS - WINDOW_BLOCKS), end)]


def _keys(hashes, end):
    keys = [f"{NS[GLOBAL]}/{hashes[b].hex()}" for b in range(end)]
    keys += [f"{NS[WINDOW]}/{hashes[b].hex()}" for b in _unit_blocks(end)]
    return keys


def _message(hashes, end):
    blocks = _unit_blocks(end)
    frames = endpoint_message(
        end_block=end, resume_block=0, hashes=hashes, unit_blocks={WINDOW: blocks},
        commit={WINDOW: commit_block(end, blocks, SINKS, max(SINKS, end - WINDOW_BLOCKS))},
        namespaces=NS, bytes_per_page={WINDOW: PAGE, GLOBAL: PAGE}, window_groups=(WINDOW,), tokens_per_block=32,
        clean=True, gc_end=0, rank=0,
    )
    return json.loads(frames[1]), frames[2]


@pytest.fixture
def live_pool(tmp_path):
    rpc, metrics = _free_ports(2)
    log = open(tmp_path / "master.log", "wb")
    master = subprocess.Popen(  # nosec B603
        [shutil.which("mooncake_master"), f"--rpc_port={rpc}", f"--metrics_port={metrics}",
         "--enable_metric_reporting=true", f"--default_kv_lease_ttl={LEASE_MS}",
         "--eviction_high_watermark_ratio=0.99", "--eviction_ratio=0.01"],
        stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, GLOG_logtostderr="1"),
    )
    stores = []
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection((local_address(), rpc), timeout=1).close()
                break
            except OSError:
                assert master.poll() is None and time.monotonic() < deadline, (tmp_path / "master.log").read_text()
                time.sleep(0.2)
        host = local_address()

        def client(segment):
            store, _ = _open_store(MooncakeStoreConnectorConfig(
                master_server_address=f"{host}:{rpc}", protocol="tcp", global_segment_size=segment,
                role=StoreRole.CAPACITY if segment else StoreRole.BOTH))
            stores.append(store)
            return store

        keeper = client(KEEPER_SEGMENT)
        yield client(0), client(0), f"http://{host}:{metrics}/metrics", keeper
    finally:
        for store in reversed(stores):
            store.close()
        master.terminate()
        master.wait(timeout=30)
        log.close()


def _present(store, keys):
    """Which keys exist. A probe leases them for LEASE_MS, as a lookup does."""
    return {k for k, rc in zip(keys, store.batch_is_exist(keys)) if rc == 1}


def test_real_pool_engages_never_removes_a_leased_key_and_keeps_a_newer_ends_tail(live_pool, monkeypatch):
    writer, reader, metrics_url, _ = live_pool
    a = _chain("a", 22)          # end A = 20, and end B = 22 on the same path: B's window + tail overlap A's unit
    c = _chain("c", 30)          # an unrelated conversation, end C = 30
    keys_a, keys_b, keys_c = _keys(a, 20), _keys(a, 22), _keys(c, 30)
    page = b"\xa5" * PAGE
    for key in sorted(set(keys_a + keys_b + keys_c)):
        assert writer.put(key, page) == 0, key
    allocated, capacity = read_pool_fill(metrics_url)
    assert KEEPER_SEGMENT <= capacity <= 2 * KEEPER_SEGMENT and allocated >= len(set(keys_a + keys_b + keys_c)) * PAGE

    evictor = PoolEvictor(lambda keys: writer.batch_remove(keys, False), lambda: read_pool_fill(metrics_url),
                          high=0.05, low=0.01)
    for hashes, end in ((a, 20), (a, 22), (c, 30)):
        evictor.receive(*_message(hashes, end))
    # Lookups hold the commit pages of B and C (a resume at either end reads them).
    commit_b, commit_c = f"{NS[WINDOW]}/{a[22 - TAIL_BLOCKS - 1].hex()}", f"{NS[WINDOW]}/{c[30 - TAIL_BLOCKS - 1].hex()}"
    assert reader.batch_is_exist([commit_b, commit_c]) == [1, 1]

    info = []
    monkeypatch.setattr(eviction_module, "_note", info.append)
    stop = threading.Event()
    loop = threading.Thread(target=serve, args=(evictor, "tcp://127.0.0.1:0"),
                            kwargs=dict(interval=0.2, stop=stop, fill=lambda: read_pool_fill(metrics_url)))
    loop.start()
    try:
        deadline = time.monotonic() + 2.0   # well inside the lease
        while evictor.stats["refused_in_use"] < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        stop.set()
        loop.join(timeout=30)
    assert not loop.is_alive()
    assert any("mooncake-store evictor started" in line for line in info), info
    assert any("mooncake-store evictor engaged" in line for line in info), info

    assert evictor.stats["units_evicted"] == 1 and evictor.stats["refused_in_use"] >= 2
    # B and C are in use: every page of both is still there. A's exclusive pages are gone; everything A shared with B
    # (the prefix, and the window blocks inside B's window + tail) stayed.
    assert _present(reader, keys_b) == set(keys_b), "a newer end lost a page to an older end's eviction"
    assert _present(reader, keys_c) == set(keys_c), "a leased unit lost a page"
    gone_a = set(keys_a) - set(keys_b)
    assert gone_a and not _present(reader, sorted(gone_a))

    # Once the leases (and the probes above) have lapsed, B and C go as whole units.
    time.sleep(LEASE_MS / 1e3 + 1.0)
    evictor.low = 0.001
    evictor.run_pass()
    assert evictor.stats["units_evicted"] == 3
    assert not _present(reader, sorted(set(keys_b + keys_c)))
    assert evictor.stats["errors"] == 0


def test_real_pool_evicts_the_least_recently_saved_conversation_whole(live_pool):
    """ROUND3 4 (LRU): X saved first, Y next, then X extended to a newer end: Y is the least recently used conversation
    and goes whole (its FA path and window); X's two ends -- re-aged by the extension -- stay."""
    writer, reader, metrics_url, _ = live_pool
    x = _chain("x", 26)
    y = _chain("y", 30)
    page = b"\x5a" * PAGE
    keys_x20, keys_x26, keys_y = _keys(x, 20), _keys(x, 26), _keys(y, 30)
    for key in sorted(set(keys_x20 + keys_x26 + keys_y)):
        assert writer.put(key, page) == 0, key
    evictor = PoolEvictor(lambda keys: writer.batch_remove(keys, False), lambda: read_pool_fill(metrics_url),
                          high=0.05, low=0.01)
    evictor.receive(*_message(x, 20))
    time.sleep(0.01)
    evictor.receive(*_message(y, 30))
    time.sleep(0.01)
    evictor.receive(*_message(x, 26))
    victim = evictor.index.next_victim()
    assert victim is not None and victim.end == 30, "Y is the least recently saved conversation"
    assert evictor.evict_unit(victim, time.monotonic()) is not None
    assert not _present(reader, sorted(set(keys_y))), "Y left whole"
    assert _present(reader, sorted(set(keys_x26))) == set(keys_x26), "X's newest end is intact"
    assert evictor.stats["errors"] == 0
