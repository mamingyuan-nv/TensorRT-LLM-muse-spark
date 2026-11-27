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
"""``AtriumRank``'s backend on a GPU: the KVCM v2 seam primitives (T11), copy engines, FABRIC mappings, the host arena.

Threads: the pool thread does everything here except ``exec_copy``/``exec_event``/``cache_slots`` (executor thread).
The pool thread's copies, events and manager calls go on one stream of its own (``self.stream``); the executor's
snapshot copies go on the executor's current stream, right behind the forward that wrote the pages.
"""

import os
import time
from typing import Dict, Optional

import numpy as np

from .copier import Copier
from .fabric import CuDriver, HostSegment, PeerHost, PeerPools, export_pools, walk_chunks
from .keeper import PRIORITY_MAX, ReceiveSlots, Seam, destroy_event, record_event, wait_event
from .layout import KvLayout, SlotStore

__all__ = ["KvcmBackend", "arena_gib"]

GiB = 1 << 30
#: priority of lent window pages (snapshots): what a later borrow may not take
SNAP_PRIORITY = 35


def _cudart():
    from cuda.bindings import runtime as cudart

    return cudart


def numa_free_bytes(numa: int) -> int:
    """Free memory of one NUMA node (``MemFree``; page cache is not counted: a pinned NUMA-local arena needs pages
    that are free on that node, and the driver does not reclaim cache for it)."""
    with open(f"/sys/devices/system/node/node{int(numa)}/meminfo") as f:
        for line in f:
            if "MemFree:" in line:
                return int(line.split()[-2]) * 1024
    return 0


def drop_page_cache(paths, cap_s: float = 30.0) -> int:
    """Evict the page cache of every file under ``paths`` (posix_fadvise DONTNEED: clean pages, any user). The model's
    weights stay cached on one NUMA node after loading and take that node's free memory. Returns bytes of the files."""
    t0 = time.monotonic()
    total = 0
    for root in paths:
        for d, _, files in os.walk(root):
            for name in files:
                if time.monotonic() - t0 > cap_s:
                    return total
                try:
                    fd = os.open(os.path.join(d, name), os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    total += os.fstat(fd).st_size
                except OSError:
                    pass
                finally:
                    os.close(fd)
    return total


def arena_gib(numa_free: Optional[int] = None, ranks_on_numa: int = 1) -> float:
    """This process's host arena: TRTLLM_ATRIUM_HOST_GIB, else its share of its NUMA node's free memory:
    (MemFree of the node - TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB) / processes on that node, at most
    TRTLLM_ATRIUM_HOST_MAX_GIB. ``numa_free``: the node's free bytes as every process on it saw them at once (the
    caller gathers them, so the processes of one NUMA node split the same amount)."""
    explicit = os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip()
    if explicit:
        return float(explicit)
    reserve = float(os.environ.get("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "64"))
    cap = float(os.environ.get("TRTLLM_ATRIUM_HOST_MAX_GIB", "230"))
    if numa_free is None:
        return 0.0
    return max(0.0, min(cap, (numa_free / GiB - reserve) / max(1, ranks_on_numa)))


class _HoldHandle:
    __slots__ = ("cache", "rid", "fa_slots", "partial", "n")

    def __init__(self, cache, rid, fa_slots, partial, n):
        self.cache, self.rid, self.fa_slots, self.partial, self.n = cache, rid, fa_slots, partial, n


class _PoolView:
    """A GPU pool as a (num_slots, slot_bytes / 4) int32 tensor, without a copy."""

    def __init__(self, base, slot_bytes, num_slots):
        self.__cuda_array_interface__ = {"shape": (int(num_slots), int(slot_bytes) // 4), "typestr": "<i4",
                                         "data": (int(base), False), "version": 3, "strides": None}


class KvcmBackend:
    def __init__(self, kvcm, device: int, rewind_tokens: int, arena_bytes: int, win_frac: float = 0.25,
                 numa: Optional[int] = None):
        import torch

        self.torch = torch
        self.kvcm = kvcm
        self.mgr = kvcm.impl
        self.device = int(device)
        self.layout = KvLayout.from_manager(self.mgr, self.device)
        lay = self.layout
        if len(lay.fa_groups) != 1 or len(lay.window_groups) > 1:
            raise ValueError(f"atrium v1 needs one full-attention and at most one window layer group: {lay.describe()}")
        self.tokens_per_block = lay.tokens_per_block
        self.fa_lg = lay.fa_groups[0]
        self.win_lg = lay.window_groups[0] if lay.window_groups else None
        self.window = lay.group(self.win_lg).window if self.win_lg is not None else 0
        self.window_blocks = (lay.group(self.win_lg).window_blocks(self.tokens_per_block, rewind_tokens)
                              if self.win_lg is not None else 0)
        self._stream_obj = torch.cuda.Stream(device=self.device)
        self.stream = int(self._stream_obj.cuda_stream)
        self.seam = Seam(self.mgr, lay, self.stream)
        self.copier = Copier()
        self.exec_copier = Copier()
        self._gpu_store = lay.gpu_store()
        self._peers = {}
        self._peer_hosts = {}
        self.cu = CuDriver()
        self.numa = self.cu.host_numa_of(self.device) if numa is None else int(numa)
        # host arena carved like the GPU pools; the window share by bytes
        self.arena = None
        self.arena_slots: Dict[int, int] = {}
        self.arena_shrunk = 0
        while arena_bytes >= GiB:
            fa_page = lay.group(self.fa_lg).page_bytes
            win_page = lay.group(self.win_lg).page_bytes if self.win_lg is not None else 0
            n_win = int(arena_bytes * win_frac) // win_page if win_page else 0
            n_fa = int(arena_bytes - n_win * win_page) // fa_page
            self.arena_slots = {self.fa_lg: n_fa}
            if self.win_lg is not None:
                self.arena_slots[self.win_lg] = n_win
            t0 = time.perf_counter()
            need = n_fa * fa_page + n_win * win_page
            try:
                self.arena = HostSegment(need, self.numa, self.device, self.cu)
            except RuntimeError as exc:
                if "OUT_OF_MEMORY" not in str(exc):
                    raise
                # the NUMA node has less free than planned (another process took more, cache came back): 10 % less
                arena_bytes = int(arena_bytes * 0.9)
                self.arena_shrunk += 1
                continue
            self.arena_create_s = time.perf_counter() - t0
            break
        if self.arena is not None:
            self._arena_store, _ = SlotStore.host_like(lay, self.arena.base, self.arena_slots, owner="own")
        else:
            self.arena_slots = {}
        self.lg_page = {g.layer_group_id: g.page_bytes for g in lay.groups}
        self._events = 0
        self.nic = None
        self.nic_open_s = 0.0

    # ---------------------------------------------------------------- registration
    def bind_thread(self) -> None:
        self.seam.bind_thread()
        self.torch.cuda.set_device(self.device)

    def fingerprint(self) -> str:
        return self.layout.fingerprint()

    def groups_desc(self) -> list:
        return [{"lg": g.layer_group_id, "window": g.window, "page_bytes": g.page_bytes, "num_slots": g.num_slots,
                 "tpb": self.tokens_per_block, "pools": [p.slot_bytes for p in g.pools]} for g in self.layout.groups]

    def capacity_bytes(self) -> Dict[int, int]:
        return {g.layer_group_id: g.num_slots * g.page_bytes for g in self.layout.groups}

    def export_pools(self) -> dict:
        return export_pools(self.layout, self.cu)

    def arena_desc(self) -> Optional[dict]:
        if self.arena is None:
            return None
        return {"size": self.arena.size, "blob": self.arena.export(), "numa": self.numa, "base": self.arena.base,
                "num_slots": {str(k): v for k, v in self.arena_slots.items()}}

    # ---------------------------------------------------------------- NIC (RDMA, nic.py)
    def nic_open(self, name: str, gpu_pools: bool) -> None:
        """This process's NIC agent: the host arena registered (peers read and write it), and with ``gpu_pools`` the
        GPU pools too (GPUDirect RDMA into and out of them), one registration per physical piece."""
        from .nic import REG_MAX, NicAgent, rail_devices

        t0 = time.perf_counter()
        nic = NicAgent(f"atrium-nic-{name}-{os.getpid()}", rail_devices(self.device))
        if self.arena is not None:
            # the NIC registers the arena by its CPU mapping: give the CPU access to it (the GPU keeps its own)
            self.cu.set_access(self.arena.base, self.arena.size, [self.device], host_numa=self.numa)
            st = self._arena_store
            for lg, pools in st.groups.items():
                for base, sb in pools:
                    nic.register_slots(base, sb, st.num_slots.get(lg, 0), "DRAM")
        if gpu_pools:
            seen = set()
            for g in self.layout.groups:
                for p in g.pools:
                    key = (p.pool_group, p.pool)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows = []
                    for off, size, _ in walk_chunks(self.cu, p.base, p.slot_bytes * p.num_slots):
                        rows += [(p.base + off + o, min(REG_MAX, size - o)) for o in range(0, size, REG_MAX)]
                    nic.register(rows, "VRAM", self.device)
        self.nic = nic
        self.nic_open_s = time.perf_counter() - t0

    def nic_desc(self) -> Optional[dict]:
        if self.nic is None:
            return None
        return {"meta": self.nic.metadata(), "devices": self.nic.env.get("UCX_NET_DEVICES"),
                "registered": self.nic.registered_bytes()}

    def nic_transfer(self, op: str, local_store, local_slots: Dict[int, np.ndarray], arena: dict,
                     remote_slots: Dict[int, np.ndarray]):
        """Start a one-sided ``op`` ("read": the peer arena's slots -> local slots; "write": local -> arena) over the
        NIC. ``local_store``: this process's GPU pools or its own arena. Returns the handle (``nic_state``)."""
        if self.nic is None:
            raise RuntimeError("no NIC agent in this process")
        if not arena.get("nic"):
            raise RuntimeError(f"arena {arena.get('idx')} has no NIC registration")
        rstore, _ = SlotStore.host_like(self.layout, int(arena["base"]),
                                        {int(k): int(v) for k, v in arena["num_slots"].items()})
        la, ln, ra = [], [], []
        for lg, ls in local_slots.items():
            ls = np.asarray(ls, np.int64)
            rs = np.asarray(remote_slots[lg], np.int64)
            for (lb, sb), (rb, rsb) in zip(local_store.groups[lg], rstore.groups[lg]):
                if sb != rsb:
                    raise ValueError(f"layer group {lg}: slot bytes {sb} here, {rsb} in arena {arena.get('idx')}")
                la.append(lb + ls * sb)
                ln.append(np.full(ls.size, sb, np.int64))
                ra.append(rb + rs * sb)
        peer = self.nic.connect(str(arena.get("owner", arena.get("idx"))), bytes(arena["nic"]))
        kind = "VRAM" if local_store.kind == "gpu" else "DRAM"
        return self.nic.post(op.upper(), (np.concatenate(la), np.concatenate(ln)), kind, self.device,
                             np.concatenate(ra), "DRAM", peer)

    def nic_state(self, h) -> str:
        return self.nic.state(h)

    def forget_arena(self, idx: int) -> None:
        """A peer arena was replaced (its owner came back): its old mapping goes."""
        ph = self._peer_hosts.pop(int(idx), None)
        if ph is not None:
            ph.close()

    def page_bytes(self, lg: int) -> int:
        return self.lg_page[lg]

    def describe(self) -> dict:
        return self.layout.describe()

    # ---------------------------------------------------------------- stores
    def gpu_store(self):
        return self._gpu_store

    def peer_store(self, export, name):
        pp = PeerPools(export, self.device, self.layout, owner=name, cu=self.cu)
        self._peers[name] = pp
        return pp.store

    def arena_store(self, arena: dict, own: bool):
        if own and self.arena is not None:
            return self._arena_store
        key = int(arena["idx"])
        ph = self._peer_hosts.get(key)
        if ph is None:
            ph = PeerHost(bytes(arena["blob"]), int(arena["size"]), self.device, self.cu)
            self._peer_hosts[key] = ph
        store, _ = SlotStore.host_like(self.layout, ph.base, {int(k): int(v) for k, v in arena["num_slots"].items()},
                                       owner=str(arena.get("owner", key)))
        return store

    def free_bytes(self) -> Dict[int, int]:
        stats = self.mgr.get_storage_statistics(0)
        out = {}
        for g in self.layout.groups:
            s = stats[g.pool_group]
            out[g.layer_group_id] = (int(s.free) + int(s.evictable)) * g.page_bytes
        return out

    # ---------------------------------------------------------------- copies and events
    def copy(self, dst_store, dst, src_store, src) -> None:
        self.copier.copy_slots(dst_store, dst, src_store, src, self.stream)

    def exec_copy(self, dst_store, dst, src_store, src) -> None:
        self.exec_copier.copy_slots(dst_store, dst, src_store, src, int(self.torch.cuda.current_stream().cuda_stream))

    def record(self):
        self._events += 1
        return record_event(self.stream)

    def exec_event(self):
        return record_event(int(self.torch.cuda.current_stream().cuda_stream))

    def done(self, ev) -> bool:
        if ev is None:
            return True
        rt = _cudart()
        err = rt.cudaEventQuery(ev)
        err = err[0] if isinstance(err, tuple) else err
        if err == rt.cudaError_t.cudaSuccess:
            return True
        if err == rt.cudaError_t.cudaErrorNotReady:
            return False
        raise RuntimeError(f"cudaEventQuery: {err}")

    def sync(self, ev) -> None:
        if ev is not None:
            rt = _cudart()
            rt.cudaEventSynchronize(ev)

    def wait_event(self, ev) -> None:
        if ev is not None:
            wait_event(self.stream, ev)

    def destroy(self, ev) -> None:
        if ev is not None:
            destroy_event(ev)

    # ---------------------------------------------------------------- caches
    @staticmethod
    def cache_slots(cache, lg: int, n: int) -> np.ndarray:
        idx = np.asarray(cache.get_base_page_indices(lg), dtype=np.int64)
        out = np.full(int(n), -1, np.int64)
        m = min(int(n), idx.size)
        out[:m] = idx[:m]
        return out

    def receive_alloc(self, scope, tokens, end: int, rewind: int, match_end: Optional[int] = None):
        return ReceiveSlots.alloc(self.seam, scope, tokens, end, rewind, match_local=True, prefree_slice=256,
                                  match_end=match_end)

    def receive_wait_ready(self, rs) -> None:
        rs.wait_ready(self.stream)

    def receive_publish(self, rs, ev, slice_blocks: int) -> None:
        rs.publish(ev, slice_blocks=slice_blocks, suspend=False)

    def receive_slots(self, rs, lg: int, n: int) -> np.ndarray:
        return self.cache_slots(rs.cache, lg, n)

    def receive_close(self, rs) -> None:
        rs.close()

    def borrow_window(self, n: int):
        self.seam.bind_thread()
        tags = list(self.mgr.borrow_external_pages(self.win_lg, int(n), SNAP_PRIORITY, PRIORITY_MAX + 1, self.stream))
        if len(tags) != int(n):
            if tags:
                self.mgr.release_external_pages(tags, self.stream)
            return None
        return tags, np.asarray(self.mgr.external_page_slot_ids(tags), np.int64)

    def release_window(self, tags) -> None:
        self.mgr.release_external_pages(list(tags), self.stream)

    def hold(self, cache, k: int) -> _HoldHandle:
        """Take a finished request's cache over as the holder of its FA blocks [0, k): its window pages and the FA
        pages past k are released now (an active cache; a suspended one keeps everything until closed)."""
        self.seam.bind_thread()
        rid = int(getattr(cache, "id", -1)) if hasattr(cache, "id") else -1
        n = int(cache.num_blocks)
        fa = self.cache_slots(cache, self.fa_lg, k)
        partial = bool(cache.is_active)
        if partial:
            if self.win_lg is not None:
                cache.release_block_pages(self.win_lg, 0, n)
            if n > k:
                cache.release_block_pages(self.fa_lg, k, n)
        return _HoldHandle(cache, rid, fa, partial, n)

    def hold_release(self, h: _HoldHandle, a: int, b: int) -> None:
        if h.partial and h.cache is not None:
            h.cache.release_block_pages(self.fa_lg, int(a), int(b))

    def hold_close(self, h: _HoldHandle) -> None:
        if h.cache is not None:
            self.seam.bind_thread()
            h.cache.close()
            h.cache = None

    # ---------------------------------------------------------------- checksums (own GPU pools only)
    def _digest_rows(self, store, lg: int, slots: np.ndarray, chunk: int = 8) -> np.ndarray:
        torch = self.torch
        slots = np.asarray(slots, np.int64)
        out = np.zeros(slots.size, np.uint64)
        if not slots.size:
            return out
        with torch.cuda.stream(torch.cuda.ExternalStream(self.stream, device=torch.device("cuda", self.device))):
            acc = None
            for pi, (base, sb) in enumerate(store.groups[lg]):
                view = torch.as_tensor(_PoolView(base, sb, store.num_slots[lg]), device=f"cuda:{self.device}")
                w = view.shape[1]
                ar = torch.arange(w, device=view.device, dtype=torch.int64)
                w1 = ar % 1021 + 1
                w2 = (ar * 7) % 509 + 1
                parts = []
                for i in range(0, slots.size, chunk):
                    idx = torch.as_tensor(slots[i:i + chunk], device=view.device)
                    rows = view.index_select(0, idx).to(torch.int64)
                    parts.append(torch.stack([(rows * w1).sum(1), (rows * w2).sum(1)], 1))
                d = torch.cat(parts).cpu().numpy().astype(np.uint64)
                h = d[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ d[:, 1] ^ np.uint64(pi + 1) * np.uint64(0xBF58476D1CE4E5B9)
                acc = h if acc is None else (acc * np.uint64(1099511628211)) ^ h
            torch.cuda.current_stream().synchronize()
        return acc

    def checksum(self, store, lg: int, slots) -> np.ndarray:
        with np.errstate(over="ignore"):
            return self._digest_rows(store, lg, slots)

    def checksum_all(self, store, lg: int, slots) -> np.ndarray:
        return self.checksum(store, lg, slots)

    def close(self) -> None:
        for pp in self._peers.values():
            pp.close()
        for ph in self._peer_hosts.values():
            ph.close()
        if self.arena is not None:
            self.arena.close()
