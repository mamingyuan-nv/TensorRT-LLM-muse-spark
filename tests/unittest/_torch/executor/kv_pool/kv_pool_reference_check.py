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
"""The reference arm (TRTLLM_KV_POOL_REFERENCE, mooncake_store/worker.py) without a model or a mover: a KV pool of a
full-attention and a window layer group in `device` memory, the store connector worker's real save-side registration
(pinned load staging and copy-on-save ring registered with a host stand-in of the Mooncake store, the save threads,
then the pool's registration with the context pool stood in for), one pass through `_snapshot_and_queue` -- the pool's
copy-on-save first, then the store's: the pages copied D2H into the ring, put by a save thread -- and the comparison
of a "pool load" of those pages with the store's copy (`_reference_compare`): clean, one byte off on the device, one
page the store no longer holds.

The GPU smoke (test_kv_pool_gpu_smoke.py) runs it on GPU 0 with every CUDA piece real; the CPU suite
(test_kv_pool_ctx_connector_hooks.py) runs the same flow with CUDA's streams, events, the batch D2H copy and the
device reads stood in for (`cuda_fakes`)."""

import contextlib
import ctypes
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (KvCacheBufferRef, KvCacheLayerGroupLayout,
                                                                        KvCacheLayout, KvCacheRegion)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import PageTransfer, RequestTransfers
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc

TPB = 4
WIN, FA = 0, 1
WINDOW_TOKENS = 16
REGIONS = {WIN: (48 << 10, 16 << 10), FA: (24 << 10, 40 << 10)}  # bytes of one page per region
SLOTS = 16
CONFIG = ('{"metadata_server": "http://127.0.0.1:8080/metadata", "master_server_address": "127.0.0.1:50051", '
          '"protocol": "tcp", "device_name": "", "global_segment_size": "1GiB", "local_buffer_size": "256MiB", '
          '"model_key": "reference-check"}')
MISSING = -704  # the store's OBJECT_NOT_FOUND


class HostStore:
    """MooncakeDistributedStore's calls the save side and the comparison make, over host bytes: registrations,
    existence, batch put from / get into registered buffers (the bytes copied at the call), remove, close."""

    def __init__(self):
        self.objects = {}
        self.registered = []
        self.unregistered = []
        self.puts = 0
        self.closed = False
        self.lock = threading.Lock()

    def register_buffer(self, address, size):
        self.registered.append((int(address), int(size)))
        return 0

    def unregister_buffer(self, address):
        self.unregistered.append(int(address))
        return 0

    def batch_is_exist(self, keys):
        with self.lock:
            return [1 if k in self.objects else 0 for k in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes):
        out = []
        with self.lock:
            for key, spans, lens in zip(keys, addresses, sizes):
                self.objects[key] = b"".join(ctypes.string_at(int(a), int(n)) for a, n in zip(spans, lens))
                self.puts += 1
                out.append(sum(int(n) for n in lens))
        return out

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        out = []
        with self.lock:
            for key, spans, lens in zip(keys, addresses, sizes):
                data = self.objects.get(key)
                if data is None:
                    out.append(MISSING)
                    continue
                done = 0
                for a, n in zip(spans, lens):
                    n = min(int(n), len(data) - done)
                    ctypes.memmove(int(a), data[done:done + n], n)
                    done += n
                out.append(done)
        return out

    def remove(self, key):
        with self.lock:
            self.objects.pop(key, None)
        return 0

    def get_hostname(self):
        return "reference-check"

    def close(self):
        self.closed = True


class StubPool:
    """The context pool as the worker uses it here: its loader threads' copiers, the copy-on-save (both stream
    orderings run, as CtxPool.snapshot runs them), the reference counts, close."""

    def __init__(self, loaders: int):
        self.load_copiers = [object() for _ in range(loaders)]
        self.snapshots = []
        self.references = []
        self.closed = False

    def snapshot(self, saves, *, order_after, order_before):
        order_after()
        order_before()
        self.snapshots.append([page.page_index for entry in saves for page in entry.pages])

    def note_reference(self, compared, bad, missing, first_bad=None, classes=None, first_unexplained=None):
        self.references.append((compared, bad, missing, first_bad))

    def close(self):
        self.closed = True


class FakeStream:
    cuda_stream = 0

    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass

    def synchronize(self):
        pass


class FakeEvent:
    def __init__(self, *args, **kwargs):
        pass

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0


def install_cuda_fakes(monkeypatch) -> None:
    """CPU: CUDA's streams and events, the batch D2H copy and the device reads, over host memory."""
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())

    def memcpy_batch(dsts, srcs, lens, handle):
        for dst, src, n in zip(dsts, srcs, lens):
            ctypes.memmove(int(dst), int(src), int(n))
        return True

    monkeypatch.setattr(worker_module, "_memcpy_batch", memcpy_batch)
    monkeypatch.setattr(worker_module, "_device_bytes", lambda address, size: SimpleNamespace(
        numpy=lambda: np.frombuffer(ctypes.string_at(int(address), int(size)), dtype=np.uint8)))


def llm_args():
    return SimpleNamespace(
        model="/models/reference-check",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB,
                                        block_reuse_config=SimpleNamespace(swa_endpoint_rewind_tokens=0)),
        tensor_parallel_size=1, pipeline_parallel_size=1, context_parallel_size=1, sparse_attention_config=None,
        enable_attention_dp=True,
        kv_connector_config=SimpleNamespace(connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)))


def make_layout(device: str):
    """The KV pool: one tensor per region of each group (SLOTS pages), finite e4m3 bytes; (layout, tensors)."""
    rng = torch.Generator(device="cpu").manual_seed(11)
    tensors, groups = {}, []
    for gid, window in ((WIN, WINDOW_TOKENS), (FA, None)):
        regions = []
        for r, size in enumerate(REGIONS[gid]):
            t = torch.randint(0, 0x7F, (SLOTS * size, ), dtype=torch.uint8, generator=rng).to(device)
            tensors[(gid, r)] = t
            regions.append(KvCacheRegion(base=int(t.data_ptr()), size=size, stride=size, num_slots=SLOTS,
                                         buffers=(KvCacheBufferRef(layer_id=gid, role="key"), )))
        groups.append(KvCacheLayerGroupLayout(layer_group_id=gid, layer_ids=(gid, ), window_size=window,
                                              regions=tuple(regions)))
    return KvCacheLayout(tokens_per_block=TPB, groups=tuple(groups)), tensors


def run(device: str, monkeypatch, tmp_path, *, cuda_fakes: bool = False, timeout_s: float = 60.0) -> dict:
    """The flow (see the module doc); what it saw: the store's registrations and objects, the stub pool's snapshots
    and reference counts (clean, one byte off, one page missing), the pool's registration arguments."""
    config = tmp_path / "mooncake.json"
    config.write_text(CONFIG)
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config))
    for name in ("TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE", "TRTLLM_MOONCAKE_STORE_SAVE_DEDUPE",
                 "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC", "TRTLLM_MOONCAKE_STORE_LOOKUP_CACHE",
                 "TRTLLM_MOONCAKE_STORE_EVICTOR", "TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    monkeypatch.setenv("TRTLLM_KV_POOL_REFERENCE", "1")
    monkeypatch.setenv("TRTLLM_KV_POOL_REF_SPLIT", "0.5")
    monkeypatch.setenv(worker_module.LOAD_THREADS_ENV, "1")
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_GIB_ENV, "0.0625")  # a 64 MiB ring
    store = HostStore()
    pool = StubPool(1)
    started = []
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "h"))
    monkeypatch.setattr(worker_module, "record_segment", lambda *a, **k: None)
    monkeypatch.setattr(kc, "start_ctx_pool", lambda **kw: (started.append(kw), pool)[1])
    if cuda_fakes:
        install_cuda_fakes(monkeypatch)
    layout, tensors = make_layout(device)
    worker = worker_module.MooncakeStoreConnectorWorker(llm_args())
    seen = {"store": store, "pool": pool, "started": started}
    try:
        worker.register_kv_cache_layout(layout)
        seen["registered"] = list(store.registered)
        seen["save_threads"] = sum(t.is_alive() for t in worker._save_threads)
        seen["load_threads"] = sum(t.is_alive() for t in worker._load_threads)
        hashes = [bytes([b]) * 16 for b in range(1, 9)]
        pages = [PageTransfer(hashes[b], FA, b) for b in range(6)] + \
            [PageTransfer(hashes[b], WIN, b + 8) for b in range(4)]
        saves = [RequestTransfers(1, pages)]
        stream = torch.cuda.current_stream()
        worker._snapshot_and_queue(saves, stream, None)
        deadline = time.monotonic() + timeout_s
        while store.puts < len(pages) and time.monotonic() < deadline:
            time.sleep(0.01)
        seen["puts"] = store.puts
        if device != "cpu":
            torch.cuda.synchronize()
        worker._reference_compare(saves[0], 0)
        seen["clean"] = pool.references[-1]
        t = tensors[(FA, 1)]
        t[3 * REGIONS[FA][1] + 17] ^= 1  # one bit off in FA page 3's second region, on the device
        worker._reference_compare(saves[0], 0)
        seen["flipped"] = pool.references[-1]
        seen["flipped_key"] = worker._namespaces[FA].key(hashes[3])
        store.remove(worker._namespaces[WIN].key(hashes[1]))  # evicted at the store's share
        worker._reference_compare(saves[0], 0)
        seen["missing"] = pool.references[-1]
        return seen
    finally:
        worker.shutdown()
        seen["store_closed"] = store.closed  # its registrations go with it (the worker frees the buffers after)
        seen["pool_closed"] = pool.closed
