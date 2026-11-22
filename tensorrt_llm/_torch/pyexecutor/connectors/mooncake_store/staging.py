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
"""Pinned host slots that every page passes through on its way to the pool.

Registering the KV pools themselves needs the HCA to pin GPU pages, which means
GPUDirect RDMA via `nvidia_peermem` or dma-buf, and one registration per pool
mapping. Staging trades a copy for both: Mooncake is given a pinned host buffer
instead of the pools, and each page passes through a slot in it, gathered from
its device regions before a write and scattered back after a read.

A slot holds the page's regions concatenated in region order, which is the same
payload a registered pool would produce, so a pool written by one path is
readable by the other.

Copies go through `cudaMemcpyAsync` rather than the batched Triton kernel in
`disaggregation/native/bounce/gather_scatter.py`, since one side here is host
memory and the copy engines move that over the host link by DMA.
"""

import os
import threading
import time
from collections import deque
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cudart

from tensorrt_llm._utils import CUASSERT
from tensorrt_llm.logger import logger

__all__ = [
    "MAX_STAGING_BUFFER_BYTES",
    "HostSnapshotRing",
    "HostStagingPool",
    "plan_slot_geometry",
    "sync_stream",
]

#: Ceiling on the pinned allocation per direction, bounding what a large page
#: times a large batch could demand. The memory is pinned for the process's
#: lifetime and comes out of the DRAM the pool segment is charged against.
MAX_STAGING_BUFFER_BYTES = 1 << 30

#: Stated explicitly rather than inferred from the pointers, which would be
#: wrong for a host pointer outside the unified address space.
_DEVICE_TO_HOST = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
_HOST_TO_DEVICE = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice


def _memcpy_async(dst: int, src: int, size: int, kind, stream: int) -> None:
    """One asynchronous copy between a device page and a host slot."""
    status = cudart.cudaMemcpyAsync(int(dst), int(src), int(size), kind, stream)[0]
    if status == cudart.cudaError_t.cudaSuccess:
        return
    # Raised here rather than through CUASSERT so the operands appear in the
    # message; a bare cudaErrorInvalidValue names no cause.
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    raise RuntimeError(
        f"cudaMemcpyAsync failed with {status} staging a KV page: "
        f"dst={int(dst):#x} src={int(src):#x} size={size} "
        f"stream={int(stream):#x} current_device={device}. An invalid value here "
        "is usually a stream created on a different device than the pages, which "
        "happens when a thread issues the copy without inheriting the rank's "
        "device, since torch's current device is thread-local."
    )


#: Set to 1 to issue a staging batch's copies as ONE cudaMemcpyBatchAsync call (every region of every page of the
#: batch) instead of one Python-level cudaMemcpyAsync per region (s8mcp P3; DEP_MOONCAKE_DESIGN 11.5). Same bytes, same
#: stream ordering (source access order = stream); removes the per-region Python loop, and with it most of the GIL time
#: the loader and save threads take from the executor thread. If the API is missing or refuses a call, the batch falls
#: back to the per-region path (logged once) and later batches do too. A batch on the legacy default stream (handle 0
#: or 1), which the batched API does not accept, takes the per-region path on its own. Default off.
BATCHED_COPIES_ENV = "TRTLLM_MOONCAKE_STORE_BATCHED_COPIES"

#: Copies issued through each path since start (tests and the stats line read this).
BATCH_COPY_STATS = {"batched_calls": 0, "batched_copies": 0, "fallback_batches": 0, "default_stream_batches": 0}
_BATCH_LOCK = threading.Lock()
_BATCH_DISABLED: List[str] = []


def _batched_copies_enabled() -> bool:
    return os.environ.get(BATCHED_COPIES_ENV, "0") == "1" and not _BATCH_DISABLED


def _memcpy_batch(dsts: Sequence[int], srcs: Sequence[int], sizes: Sequence[int], stream: int) -> bool:
    """All copies of a staging batch in one cudaMemcpyBatchAsync call, ordered on `stream`.

    Returns False (nothing issued) when the batched API is unavailable or refuses the call; the caller then issues the
    per-region copies. A refusal disables the batched path for the rest of the process, logged once.
    """
    if not sizes:
        return True
    if int(stream) in (0, 1):
        with _BATCH_LOCK:
            BATCH_COPY_STATS["default_stream_batches"] += 1
        return False
    fn = getattr(cudart, "cudaMemcpyBatchAsync", None)
    if fn is None:
        _disable_batched("cuda.bindings has no cudaMemcpyBatchAsync")
        return False
    try:
        attrs = cudart.cudaMemcpyAttributes()
        attrs.srcAccessOrder = cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        result = fn(
            [int(d) for d in dsts], [int(x) for x in srcs], [int(n) for n in sizes], len(sizes), [attrs], [0], 1,
            int(stream),
        )
    except Exception as exc:  # noqa: BLE001 - an API mismatch must degrade to the proven path, not fail a transfer
        _disable_batched(f"cudaMemcpyBatchAsync raised {type(exc).__name__}: {exc}")
        return False
    status = result[0] if isinstance(result, tuple) else result
    if status != cudart.cudaError_t.cudaSuccess:
        _disable_batched(f"cudaMemcpyBatchAsync returned {status}")
        return False
    with _BATCH_LOCK:
        BATCH_COPY_STATS["batched_calls"] += 1
        BATCH_COPY_STATS["batched_copies"] += len(sizes)
    return True


def _disable_batched(reason: str) -> None:
    with _BATCH_LOCK:
        if not _BATCH_DISABLED:
            _BATCH_DISABLED.append(reason)
            logger.warning(
                f"mooncake-store staging: batched copies off for the rest of this process ({reason}); "
                "per-region cudaMemcpyAsync is used instead"
            )
        BATCH_COPY_STATS["fallback_batches"] += 1


def _batch_regions(pool, indices, addresses, sizes, to_host: bool):
    """Flat (dst, src, size) lists over every region of the given pages, in the per-region path's order.

    Pages with equal region counts (every batch the connector builds: a layer group's pages all have its regions) are
    laid out in one numpy pass rather than a Python loop per region (s8mcs), so the save and loader threads hold the
    GIL, which the executor thread is waiting for, a fraction as long. Same values in the same order as the loop,
    which mixed region counts still take.
    """
    indices = list(indices)
    if not indices:
        return [], [], []
    width = len(sizes[indices[0]])
    if width == 0 or any(len(sizes[i]) != width or len(addresses[i]) != width for i in indices):
        return _batch_regions_loop(pool, indices, addresses, sizes, to_host)
    order = np.asarray(indices, dtype=np.int64)
    page_sizes = np.asarray([sizes[i] for i in indices], dtype=np.int64)
    page_addresses = np.asarray([addresses[i] for i in indices], dtype=np.uint64)
    # The checks the loop makes page by page, made once on the extremes.
    pool._check_fits(int(page_sizes.sum(axis=1).max()))
    pool.slot_address(int(order.min()))
    pool.slot_address(int(order.max()))
    slots = np.uint64(pool.slot_address(0)) + order.astype(np.uint64) * np.uint64(pool.slot_bytes)
    offsets = (np.cumsum(page_sizes, axis=1) - page_sizes).astype(np.uint64)
    slot_regions = slots[:, None] + offsets
    dsts, srcs = (slot_regions, page_addresses) if to_host else (page_addresses, slot_regions)
    return dsts.ravel().tolist(), srcs.ravel().tolist(), page_sizes.ravel().tolist()


def _batch_regions_loop(pool, indices, addresses, sizes, to_host: bool):
    """`_batch_regions` one region at a time, for a batch whose pages differ in region count."""
    dsts: List[int] = []
    srcs: List[int] = []
    lens: List[int] = []
    for index in indices:
        page_addresses, page_sizes = addresses[index], sizes[index]
        pool._check_fits(sum(page_sizes))
        slot = pool.slot_address(index)
        offset = 0
        for address, size in zip(page_addresses, page_sizes, strict=True):
            if to_host:
                dsts.append(slot + offset)
                srcs.append(address)
            else:
                dsts.append(address)
                srcs.append(slot + offset)
            lens.append(size)
            offset += size
    return dsts, srcs, lens


def sync_stream(stream: int) -> None:
    """Wait for a stream's copies to finish, given its raw handle."""
    CUASSERT(cudart.cudaStreamSynchronize(stream))


def plan_slot_geometry(
    max_bytes_per_page: int,
    transfer_batch_size: int,
    budget_bytes: int = MAX_STAGING_BUFFER_BYTES,
) -> Tuple[int, int]:
    """Choose how many pages may be staged at once, and how wide a slot is.

    The geometry follows from the layout rather than from configuration: a slot
    has to hold the largest page any layer group produces, and there is no
    point holding more slots than a transfer batch has pages. A budget below
    one page is raised to one rather than refused.

    Args:
        max_bytes_per_page: Largest page payload across layer groups.
        transfer_batch_size: Pages the connector puts in one store call.
        budget_bytes: Ceiling on this pool's pinned allocation.

    Returns:
        Slot width in bytes, and the number of slots.
    """
    if max_bytes_per_page <= 0:
        raise ValueError(f"max_bytes_per_page must be > 0, got {max_bytes_per_page}")
    if transfer_batch_size <= 0:
        raise ValueError(f"transfer_batch_size must be > 0, got {transfer_batch_size}")

    affordable = budget_bytes // max_bytes_per_page
    num_slots = max(1, min(transfer_batch_size, affordable))
    return max_bytes_per_page, num_slots


class HostStagingPool:
    """A registered pinned buffer, sliced into per-page slots.

    One pool serves one direction. Loads run on the executor thread and saves
    on the connector's background thread, so sharing slots would need a lock on
    the transfer path for no benefit.
    """

    def __init__(
        self,
        *,
        slot_bytes: int,
        num_slots: int,
        store,
        label: str,
    ):
        self._slot_bytes = int(slot_bytes)
        self._num_slots = int(num_slots)
        self._store = store
        self._label = label

        # Page-locking is a correctness requirement here rather than a
        # copy-speed preference: this memory is handed to the store to register.
        pin = torch.cuda.is_available()
        self._buffer = torch.empty(
            self._slot_bytes * self._num_slots, dtype=torch.uint8, pin_memory=pin
        )
        self._base = int(self._buffer.data_ptr())

        status = store.register_buffer(self._base, self._buffer.numel())
        if status != 0:
            raise RuntimeError(
                f"MooncakeDistributedStore.register_buffer failed with status "
                f"{status} for the {label} host staging buffer at "
                f"[{self._base:#x}, {self._base + self._buffer.numel():#x}). Host "
                f"memory registration failing points at the pool or the fabric "
                f"rather than at GPUDirect, which is what staging avoids."
            )
        logger.warning(
            f"mooncake-store {label} staging: {self._num_slots} slots x "
            f"{self._slot_bytes} B = {self._buffer.numel() / 1024**2:.1f} MiB pinned "
            f"(pinned={pin})"
        )

    def close(self) -> None:
        """Hand the registration back before the buffer is freed.

        The store registers an address range rather than the tensor, so a
        buffer freed while it still holds one leaves the fabric able to reach
        memory the allocator has since handed out again. Idempotent, and a
        failed unregistration keeps the buffer.
        """
        if self._buffer is None:
            return
        status = self._store.unregister_buffer(self._base)
        if status != 0:
            raise RuntimeError(
                f"MooncakeDistributedStore.unregister_buffer failed with status "
                f"{status} for the {self._label} host staging buffer at "
                f"{self._base:#x}. The buffer is kept alive rather than freed."
            )
        self._buffer = None

    @property
    def num_slots(self) -> int:
        """Pages this pool can hold at once."""
        return self._num_slots

    @property
    def slot_bytes(self) -> int:
        """Capacity of one slot."""
        return self._slot_bytes

    def slot_address(self, index: int) -> int:
        """Address of slot `index`."""
        if not 0 <= index < self._num_slots:
            raise IndexError(f"slot {index} out of range [0, {self._num_slots})")
        return self._base + index * self._slot_bytes

    def _check_fits(self, total: int) -> None:
        if total > self._slot_bytes:
            raise ValueError(
                f"a {total} B page does not fit the {self._slot_bytes} B "
                f"{self._label} staging slot; the pool was sized from the layout's "
                "largest page, so this means the layout changed after registration"
            )

    def gather(
        self,
        index: int,
        addresses: Sequence[int],
        sizes: Sequence[int],
        stream: int,
    ) -> Tuple[int, int]:
        """Copy one page's device regions into slot `index`, concatenated.

        Args:
            index: Slot to fill.
            addresses: Device addresses of the page's regions, in region order.
            sizes: Byte counts matching `addresses`.
            stream: CUDA stream handle the copies are issued on.

        Returns:
            The slot's address and the total bytes written, ready to hand to
            the store as a single buffer.
        """
        total = sum(sizes)
        self._check_fits(total)
        destination = self.slot_address(index)
        offset = 0
        for address, size in zip(addresses, sizes, strict=True):
            _memcpy_async(destination + offset, address, size, _DEVICE_TO_HOST, stream)
            offset += size
        return destination, total

    def scatter(
        self,
        index: int,
        addresses: Sequence[int],
        sizes: Sequence[int],
        stream: int,
    ) -> None:
        """Copy slot `index` back out to one page's device regions.

        The inverse of :meth:`gather`, walking the regions in the same order so
        the split matches the concatenation the slot holds.
        """
        self._check_fits(sum(sizes))
        source = self.slot_address(index)
        offset = 0
        for address, size in zip(addresses, sizes, strict=True):
            _memcpy_async(address, source + offset, size, _HOST_TO_DEVICE, stream)
            offset += size

    def reserve(self, total: int) -> None:
        """Assert a page of `total` bytes is stageable, without copying."""
        self._check_fits(total)


class HostSnapshotRing:
    """A registered pinned buffer handed out as contiguous byte ranges and returned in any order (copy-on-save).

    The executor thread takes one range per pass and copies the pass's pages into it; a save thread gives it back once
    the pool holds those bytes. Ranges are cut from the head, so the free space is the gap from the head round to the
    oldest range still out, and a range given back before older ones frees its space once they are back too. A take
    that does not fit returns None rather than waiting; a caller that would rather wait than go without (copy-on-save
    with TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_WAIT) blocks in `wait_for_room` until the save threads give enough back.
    """

    def __init__(self, *, capacity: int, store, label: str = "copy-on-save"):
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        self._capacity = int(capacity)
        self._store = store
        self._label = label
        pin = torch.cuda.is_available()
        self._buffer = torch.empty(self._capacity, dtype=torch.uint8, pin_memory=pin)
        self._base = int(self._buffer.data_ptr())
        status = store.register_buffer(self._base, self._capacity)
        if status != 0:
            raise RuntimeError(
                f"MooncakeDistributedStore.register_buffer failed with status {status} for the {label} ring at "
                f"[{self._base:#x}, {self._base + self._capacity:#x})."
            )
        self._lock = threading.Lock()
        # Notified whenever a give-back moves the oldest range out on (`wait_for_room`).
        self._room = threading.Condition(self._lock)
        self._head = 0
        # [offset, size, given back] per range out, oldest first.
        self._out: "deque[List]" = deque()
        self._peak = 0
        logger.warning(
            f"mooncake-store {label} ring: {self._capacity / 1024**3:.2f} GiB pinned (pinned={pin})"
        )

    @property
    def capacity(self) -> int:
        return self._capacity

    def address(self, offset: int) -> int:
        return self._base + int(offset)

    def _free_spans(self) -> List[Tuple[int, int]]:
        if not self._out:
            return [(0, self._capacity)]
        tail = self._out[0][0]
        if self._head > tail:
            return [(self._head, self._capacity - self._head), (0, tail)]
        if self._head < tail:
            return [(self._head, tail - self._head)]
        return []  # the head has come round to the oldest range: full

    def largest(self) -> int:
        """The largest range `take` would hand out now."""
        with self._lock:
            return max((length for _, length in self._free_spans()), default=0)

    def take(self, size: int) -> Optional[int]:
        """The offset of a free contiguous range of `size` bytes, now out; None when none is free."""
        if size <= 0:
            raise ValueError(f"size must be > 0, got {size}")
        with self._lock:
            for start, length in self._free_spans():
                if size <= length:
                    self._out.append([start, int(size), False])
                    self._head = start + int(size)
                    self._peak = max(self._peak, self._in_use_locked())
                    return start
            return None

    def give_back(self, offset: int) -> None:
        """Return the range taken at `offset`."""
        with self._lock:
            for item in self._out:
                if item[0] == offset and not item[2]:
                    item[2] = True
                    break
            else:
                raise KeyError(f"no {self._label} range out at offset {offset}")
            freed = False
            while self._out and self._out[0][2]:
                self._out.popleft()
                freed = True
            if not self._out:
                self._head = 0
            if freed:
                self._room.notify_all()

    def wait_for_room(self, size: int, timeout: float) -> bool:
        """Block until `take(size)` would succeed, at most `timeout` seconds; whether it would.

        The room comes from `give_back` (the save threads, as their puts land), so this never waits on the caller's
        own thread. False at once for a size larger than the whole ring, which can never fit.
        """
        if size > self._capacity:
            return False
        deadline = time.monotonic() + timeout
        with self._room:
            while max((length for _, length in self._free_spans()), default=0) < size:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._room.wait(left)
            return True

    def _in_use_locked(self) -> int:
        if not self._out:
            return 0
        tail = self._out[0][0]
        if self._head > tail:
            return self._head - tail
        return self._capacity - tail + self._head

    def take_peak(self) -> int:
        """The most bytes out at once since the last call (stats)."""
        with self._lock:
            peak, self._peak = self._peak, self._in_use_locked()
        return peak

    def close(self) -> None:
        if self._buffer is None:
            return
        unregister = getattr(self._store, "unregister_buffer", None)
        if unregister is not None:
            status = unregister(self._base)
            if status != 0:
                raise RuntimeError(
                    f"MooncakeDistributedStore.unregister_buffer failed with status {status} for the {self._label} "
                    f"ring at {self._base:#x}. The buffer is kept alive rather than freed."
                )
        self._buffer = None


def stage_batch_for_put(
    pool: HostStagingPool,
    addresses: Sequence[Sequence[int]],
    sizes: Sequence[Sequence[int]],
    stream: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Gather a batch of device pages into slots and describe them for the store.

    Args:
        pool: Slots to stage through. The batch must not exceed its slot count.
        addresses: Per-page device region addresses.
        sizes: Per-page device region sizes.
        stream: Stream the copies are issued on. The caller must synchronize it
            before the store reads the slots.

    Returns:
        Per-page address and size lists, each a single staged buffer.
    """
    if len(addresses) > pool.num_slots:
        raise ValueError(f"batch of {len(addresses)} pages exceeds {pool.num_slots} staging slots")
    if _batched_copies_enabled():
        dsts, srcs, lens = _batch_regions(pool, range(len(addresses)), addresses, sizes, to_host=True)
        if _memcpy_batch(dsts, srcs, lens, stream):
            return (
                [[pool.slot_address(index)] for index in range(len(addresses))],
                [[sum(page_sizes)] for page_sizes in sizes],
            )
    staged_addresses: List[List[int]] = []
    staged_sizes: List[List[int]] = []
    for index, (page_addresses, page_sizes) in enumerate(zip(addresses, sizes, strict=True)):
        slot, total = pool.gather(index, page_addresses, page_sizes, stream)
        staged_addresses.append([slot])
        staged_sizes.append([total])
    return staged_addresses, staged_sizes


def describe_batch_for_get(
    pool: HostStagingPool,
    sizes: Sequence[Sequence[int]],
) -> Tuple[List[List[int]], List[List[int]]]:
    """Describe slots for the store to read a batch into, before scattering.

    Unlike the put direction there is nothing to copy first: the slots are the
    destination, and :func:`unstage_batch_after_get` moves the bytes on once
    the store has filled them.
    """
    if len(sizes) > pool.num_slots:
        raise ValueError(f"batch of {len(sizes)} pages exceeds {pool.num_slots} staging slots")
    staged_addresses: List[List[int]] = []
    staged_sizes: List[List[int]] = []
    for index, page_sizes in enumerate(sizes):
        total = sum(page_sizes)
        pool.reserve(total)
        staged_addresses.append([pool.slot_address(index)])
        staged_sizes.append([total])
    return staged_addresses, staged_sizes


def unstage_batch_after_get(
    pool: HostStagingPool,
    addresses: Sequence[Sequence[int]],
    sizes: Sequence[Sequence[int]],
    stream: int,
    only: Optional[Sequence[int]] = None,
) -> None:
    """Scatter filled slots back to their device pages.

    Args:
        pool: Slots the store just wrote into.
        addresses: Per-page device region addresses.
        sizes: Per-page device region sizes.
        stream: Stream the copies are issued on. The caller must synchronize it
            before the pages are read.
        only: Slot indices to scatter. Defaults to all of them; a caller that
            knows some reads failed passes the rest, so no device page is
            overwritten with whatever a failed slot held.
    """
    indices = range(len(addresses)) if only is None else only
    if _batched_copies_enabled():
        dsts, srcs, lens = _batch_regions(pool, list(indices), addresses, sizes, to_host=False)
        if _memcpy_batch(dsts, srcs, lens, stream):
            return
    for index in indices:
        pool.scatter(index, addresses[index], sizes[index], stream)
