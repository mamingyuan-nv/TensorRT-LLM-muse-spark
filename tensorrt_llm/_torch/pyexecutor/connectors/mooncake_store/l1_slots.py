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
"""L1/L2 exclusivity of full-attention KV on context ranks, the low-overhead engine
(TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=2; l1_exclusive.py is the first one, =1).

Same contract as the first engine -- write-through of a covered request's full-attention (FA) pages is off, and a
block that leaves the rank's KV cache (L1) is copied to the store (L2) before its page is reused -- with a per-block
host cost of a few dictionary operations instead of tens of microseconds. Replays of job 1976357 put the first
engine at 45 ms of executor time per iteration and 0.7 s for one 20k-block load: a Python object, an LRU position,
a radix lookup and four copy descriptors per block. Here:

* No LRU mirror, no pre-save ahead: KVCM evicts what it evicts, and every block it evicts is rescued at the next
  drain point (`after_schedule`, right after the iteration's allocations, before any load or forward can write the
  pages; or the top of the iteration). The order of eviction does not matter.
* Tables by page slot (numpy, one row per slot of the first FA group): the block's KVCM wire hash, its store key
  hash, its slots in the other FA groups, what the store holds of it (nothing, a copy, a promoted copy) and its byte
  guard reference. A dict maps a live wire to its slot.
* The feed: the private streaming event sink's runs, of which only `block_hashes` and `parent_block_hash` are read
  (never `token_ids`: the binding builds a new list at every access, 640k ints for a 20k-block load). A stored run
  is placed by position: its parent's slot gives the parent's key hash and depth, the request the scheduler holds
  at that key hash (its chain and page table, from `hold`) gives the key hashes and slots of the run's blocks --
  numpy slices, no per-block work but a dict insert. A run whose parent is the root is matched by KVCM's key of the
  request's first block (`hold(..., first_tokens=)`). A run that cannot be placed (its parent unknown, two requests
  extending one block in one drain) is counted and never rescued.
* References: each iteration, the slots whose producing writes are done get their byte-guard samples in one GPU
  gather (a kernel per region) and one copy to pinned memory; no copy descriptor per block.
* Rescue: the evicted slots that need it (a block only this rank holds first, then one promoted from the store)
  are copied in one pass on a side stream: a gather kernel into a small device staging buffer and one copy to the
  copy-on-save ring per staging chunk, then the post-copy samples in one more gather; both executor streams (and
  the load stream) wait on one event. The save thread checks the guard with numpy over the whole batch and puts.
* What does not fit the ring is lost, except that a block only this rank holds waits for ring room up to
  TRTLLM_MOONCAKE_STORE_L1_RESCUE_WAIT_MS per iteration (default 30 ms here).

Demotion feedback (with the pool evictor and TRTLLM_MOONCAKE_STORE_L1_DEMOTE on): a load's promoted blocks are
demoted in the evictor with this rank's feedback address and their expected remaining life here (the evictor removes
the store copies whose other copy will live longest first, eviction.ELSEWHERE_CLASSES). The evictor sends back, once
per pass and in one message, the chain hashes of the demoted copies it removed; those slots become blocks only this
rank holds (written back when evicted, waiting for ring room). Promoted blocks evicted without a copy are sent back
to the evictor in one UNDEMOTE message per drain, so their store copies stay.

Safety as in the first engine: a slot is copied only while the drain that reports its block's removal is the first
point after the eviction (before any writer of the new owner is enqueued), and the guard compares the copied bytes
and the device bytes after the copy with the reference taken after the block's producing writes; a wrong slot or an
unordered writer costs the block, never publishes other bytes.
"""

import ctypes
import math
import os
import threading
import time
import traceback
from collections import OrderedDict, deque
from itertools import repeat
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm.logger import logger

from .l1_exclusive import (
    DEMOTE_ENV,
    L1_EXCLUSIVE_ENV,
    PRESAVE_REQUEST_ID,
    RESCUE_WAIT_MS_ENV,
    _SampleBuffer,
    native_root_wire,
    sample_plan,
)
from .l1_mirror import DEFAULT_SEED
from .metadata import PageTransfer, RequestTransfers
from .staging import _DEVICE_TO_HOST, _memcpy_async
from .worker import COPY_ON_SAVE_ENV, LOAD_STATS_INTERVAL, _Snapshot

__all__ = ["L1SlotPresaver", "SLOTS_ENGINE", "slots_engine_selected"]

#: TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE value that selects this engine.
SLOTS_ENGINE = "2"
#: 1 (default): blocks a prefill computes are written through as without exclusivity -- they are ~5 % of what enters
#: a context KV cache (jobs 1967332, 1975495: 95 % is prefetched from the store) but all of the bursty write-back --
#: and only promoted copies (prefetched, their store copy demoted) are exclusive: written back when evicted only once
#: the evictor says it removed their store copy (demotion feedback). 0: computed blocks are exclusive too.
WRITE_THROUGH_ENV = "TRTLLM_MOONCAKE_STORE_L1_WRITE_THROUGH"
#: Milliseconds per iteration the executor thread may wait for ring room to rescue blocks only this rank holds.
DEFAULT_WAIT_MS = 30.0
#: Blocks per staging chunk of a rescue copy (device memory: this many blocks' bytes, 64 MiB at 1 MiB per block).
STAGING_BLOCKS = 64
#: References gathered per iteration at most (the rest wait, blocks only this rank holds first).
CAPTURES_PER_ITER = 16384
#: Iterations a stored run waits for the hold that places it (a load commits before its request's first pass).
WAIT_ITERS = 64
#: Bound of the key-hash -> request index and of the per-request bookkeeping (leak guards).
HOLDER_CAP = 1 << 20
HOLD_TTL_S = 3600.0
#: Consecutive failures after which the engine turns itself off.
MAX_ERRORS = 8

#: Slot states.
EMPTY, UNIQUE, IN_STORE, PROMOTED = 0, 1, 2, 3
_STATE_NAMES = ("empty", "unique", "in_store", "promoted")


def slots_engine_selected() -> bool:
    return os.environ.get(L1_EXCLUSIVE_ENV, "0") == SLOTS_ENGINE


class _CudaBytes:
    """A device byte range as a `__cuda_array_interface__` object (torch.as_tensor wraps it without a copy)."""

    def __init__(self, address: int, size: int):
        self.__cuda_array_interface__ = {
            "shape": (int(size),),
            "typestr": "|u1",
            "data": (int(address), False),
            "version": 3,
        }


class SlotOps:
    """The engine's GPU work, a few launches per batch whatever its size (stood in for by a fake in unit tests).

    `regions[g]` lists (base, stride, size) per region of FA group g; `columns[g][r]` the byte offsets of the guard's
    samples within region r of a page of group g (in reference order).
    """

    def __init__(self, regions, columns, num_slots: int, block_bytes: int, staging_blocks: int):
        self._streams = {
            "marker": torch.cuda.Stream(),
            "copy": torch.cuda.Stream(),
            "sample": torch.cuda.Stream(),
            # Only the slot index copies run here: nothing queued ahead of them, so a copy from pageable memory
            # (which first syncs its stream) never waits for a forward.
            "index": torch.cuda.Stream(),
        }
        self._views = [
            [
                torch.as_tensor(_CudaBytes(base, stride * num_slots), device="cuda").view(
                    num_slots, stride
                )
                for base, stride, _ in group
            ]
            for group in regions
        ]
        self._sizes = [[size for _, _, size in group] for group in regions]
        self._columns = [
            [torch.tensor(cols, dtype=torch.int64, device="cuda") for cols in group]
            for group in columns
        ]
        self._block_bytes = int(block_bytes)
        self._staging_blocks = int(staging_blocks)
        self._staging = torch.empty(
            (self._staging_blocks, self._block_bytes), dtype=torch.uint8, device="cuda"
        )
        #: Rows of one region of a chunk, for regions whose stride is not their size (else straight into staging).
        widest = max(view.shape[1] for group in self._views for view in group)
        self._rows = torch.empty(self._staging_blocks * widest, dtype=torch.uint8, device="cuda")
        self._keep: Deque[Tuple[torch.cuda.Event, list]] = deque()

    def warm(self) -> None:
        """Launch every kernel the engine uses once, at engagement, with one slot and with a full staging chunk: a
        first launch loads its kernel (lazily, unless CUDA_MODULE_LOADING=EAGER), which waits for the device -- a
        forward, if it happens at a rescue (replay 1984154: one 648 ms after-schedule drain, at the first rescue;
        PyTorch selects a different index_select kernel above 16 indices, and the warm-up had used one)."""
        for count in (1, self._staging_blocks):
            indices = self._indices(
                np.zeros((count, len(self._views)), dtype=np.int64), self._streams["copy"]
            )
            with torch.cuda.stream(self._streams["copy"]):
                for g, idx in enumerate(indices):
                    for view, size in zip(self._views[g], self._sizes[g]):
                        if view.shape[1] == size == self._block_bytes:
                            torch.index_select(view, 0, idx, out=self._staging[:count])
                        else:
                            rows = self._rows[: count * view.shape[1]].view(count, view.shape[1])
                            torch.index_select(view, 0, idx, out=rows)
                            self._staging[:count, :size].copy_(rows[:, :size])
                self._samples(indices).contiguous()
        torch.cuda.synchronize()

    def mark(self, streams) -> torch.cuda.Event:
        marker = self._streams["marker"]
        for stream in streams:
            marker.wait_stream(stream)
        event = torch.cuda.Event()
        event.record(marker)
        return event

    def host_buffer(self, nbytes: int):
        buffer = torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=True)
        return int(buffer.data_ptr()), buffer

    def _indices(self, slots: np.ndarray, stream) -> List[torch.Tensor]:
        """The slot columns on the device. Copied from pageable memory on a stream of their own (it first syncs that
        stream, which holds nothing else), then `stream` waits for them: no pinned allocation per call (cudaHostAlloc
        waits for the device: replay 1983546's 650 ms after-schedule drains) and no wait behind a forward."""
        index_stream = self._streams["index"]
        with torch.cuda.stream(index_stream):
            out = [
                torch.from_numpy(np.ascontiguousarray(slots[:, g], dtype=np.int64)).to("cuda")
                for g in range(slots.shape[1])
            ]
        ready = torch.cuda.Event()
        ready.record(index_stream)
        stream.wait_event(ready)
        for tensor in out:
            tensor.record_stream(stream)
        return out

    def _samples(self, indices: List[torch.Tensor]) -> torch.Tensor:
        parts = []
        for g, idx in enumerate(indices):
            for view, cols in zip(self._views[g], self._columns[g]):
                parts.append(view[idx[:, None], cols[None, :]])
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1).contiguous()

    def _to_host(self, tensor: torch.Tensor, address: int, stream) -> None:
        tensor = tensor.contiguous()
        _memcpy_async(
            int(address),
            int(tensor.data_ptr()),
            tensor.numel(),
            _DEVICE_TO_HOST,
            int(stream.cuda_stream),
        )
        tensor.record_stream(stream)

    def gather(self, slots: np.ndarray, out_address: int, *, after) -> torch.cuda.Event:
        """The guard's samples of `slots` (n x groups) to pinned `out_address`, after `after`."""
        stream = self._streams["sample"]
        indices = self._indices(slots, stream)
        if after is not None:
            stream.wait_event(after)
        with torch.cuda.stream(stream):
            self._to_host(self._samples(indices), out_address, stream)
        done = torch.cuda.Event()
        done.record(stream)
        return done

    def copy(
        self, slots: np.ndarray, ring_address: int, post_address: int, *, after, fence
    ) -> torch.cuda.Event:
        """The pages of `slots` into the ring (block i at ring_address + i * block_bytes, its groups' regions
        concatenated), then their samples from the device again to `post_address`; `fence` streams wait."""
        stream = self._streams["copy"]
        indices = self._indices(slots, stream)
        if after is not None:
            stream.wait_event(after)
        staging, chunk = self._staging, self._staging_blocks
        with torch.cuda.stream(stream):
            for start in range(0, slots.shape[0], chunk):
                count = min(chunk, slots.shape[0] - start)
                offset = 0
                for g, idx in enumerate(indices):
                    part = idx[start : start + count]
                    for view, size in zip(self._views[g], self._sizes[g]):
                        if view.shape[1] == size == self._block_bytes:
                            torch.index_select(view, 0, part, out=staging[:count])
                        else:
                            rows = self._rows[: count * view.shape[1]].view(count, view.shape[1])
                            torch.index_select(view, 0, part, out=rows)
                            staging[:count, offset : offset + size].copy_(rows[:, :size])
                        offset += size
                _memcpy_async(
                    int(ring_address) + start * self._block_bytes,
                    int(staging.data_ptr()),
                    count * self._block_bytes,
                    _DEVICE_TO_HOST,
                    int(stream.cuda_stream),
                )
            self._to_host(self._samples(indices), post_address, stream)
        done = torch.cuda.Event()
        done.record(stream)
        for other in fence:
            other.wait_event(done)
        return done

    def drain(self) -> None:
        self._streams["copy"].synchronize()


class _Feedback:
    """The evictor's FEEDBACK messages, received on a thread of their own (a PULL socket on a random port), handed to
    the executor thread as raw blobs of 16-byte chain hashes."""

    def __init__(self):
        import zmq

        from .config import local_address

        self._zmq = zmq
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PULL)
        self._socket.setsockopt(zmq.LINGER, 0)
        port = self._socket.bind_to_random_port("tcp://*")
        self.address = f"tcp://{local_address()}:{port}"
        self.blobs: Deque[bytes] = deque()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="l1x-feedback", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from .eviction import FEEDBACK_MAGIC

        poller = self._zmq.Poller()
        poller.register(self._socket, self._zmq.POLLIN)
        while not self._stop.is_set():
            if not poller.poll(200):
                continue
            try:
                frames = self._socket.recv_multipart(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                continue
            if len(frames) == 3 and frames[0] == FEEDBACK_MAGIC:
                self.blobs.append(bytes(frames[2]))

    def take(self) -> bytes:
        parts = []
        while self.blobs:
            parts.append(self.blobs.popleft())
        return b"".join(parts)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._socket.close(linger=0)
        self._context.term()


def _fingerprint(keys: np.ndarray) -> np.ndarray:
    """A 64-bit fingerprint per 16-byte key hash row (np.isin over these is ~10x faster than over the rows; a collision
    -- 2^-64 per pair -- only makes a promoted block be written back once more)."""
    words = np.ascontiguousarray(keys).view("<u8").reshape(-1, 2)
    return words[:, 0] ^ (words[:, 1] * np.uint64(0x9E3779B97F4A7C15))


class _Req:
    __slots__ = ("hashes", "rows", "upto", "stored", "promoted", "since", "released")

    def __init__(self, now: float):
        #: Iteration the scheduler released it (None: running); kept WAIT_ITERS more for its last runs.
        self.released: Optional[int] = None
        self.hashes: Sequence[bytes] = ()
        self.rows: List[Optional[Sequence[int]]] = []
        self.upto = 0
        self.stored: Optional[Tuple[int, int]] = None
        self.promoted: Optional[Tuple[int, int]] = None
        self.since = now


class _Batch:
    """One rescue put: its slots' wires (for the report) and what the guard let through."""

    __slots__ = ("wires", "refs", "post", "base", "keys", "kept", "prebuilt")

    def __init__(self, wires: np.ndarray, refs: np.ndarray, post: int, base: int, keys: np.ndarray):
        self.wires = wires
        self.refs = refs
        self.post = post
        self.base = base
        self.keys = keys
        self.kept = len(wires)
        self.prebuilt = False


class L1SlotPresaver:
    """Owned by the worker; driven by the executor (`presave`, `after_schedule`), the scheduler (`hold`, `release`,
    `note_promotion`), the save threads (guard, put results) and the loader threads (`on_load_landed`)."""

    def __init__(
        self, worker, *, ops=None, root_wire=None, clock: Callable[[], float] = time.monotonic
    ):
        addressing = worker._addressing
        self._worker = worker
        self._rank = worker._rank
        self._clock = clock
        self.fa_groups: Tuple[int, ...] = tuple(
            g for g in addressing.layer_group_ids if g not in worker._life_cycles
        )
        if not self.fa_groups:
            raise ValueError("L1-exclusive needs a full-attention layer group")
        self.tokens_per_block = addressing.tokens_per_block
        self.num_slots = min(addressing.num_slots(g) for g in self.fa_groups)
        self._page_bytes = [addressing.bytes_per_page(g) for g in self.fa_groups]
        self.block_bytes = sum(self._page_bytes)
        self._regions = []
        self._columns = []
        ref_len = 0
        for group in self.fa_groups:
            first, sizes = addressing.buffers(group, 0)
            second = addressing.buffers(group, 1)[0] if addressing.num_slots(group) > 1 else first
            self._regions.append(
                [(int(a), int(b) - int(a), int(z)) for a, b, z in zip(first, second, sizes)]
            )
            plan = sample_plan(sizes)
            per_region = [[] for _ in sizes]
            for region, offset, length in plan:
                per_region[region].extend(range(offset, offset + length))
            self._columns.append(per_region)
            ref_len += sum(length for _, _, length in plan)
        self.ref_len = ref_len
        #: Where the guard's samples sit in a block as the ring holds it (its groups' regions concatenated).
        ring_cols = []
        base = 0
        for group_regions, group_cols in zip(self._regions, self._columns):
            for (_, _, size), cols in zip(group_regions, group_cols):
                ring_cols.extend(base + c for c in cols)
                base += size
        self._ring_cols = np.asarray(ring_cols, dtype=np.int64)
        self._ops = ops
        self._root_wire = root_wire
        self._wait_s = max(0.0, float(os.environ.get(RESCUE_WAIT_MS_ENV, DEFAULT_WAIT_MS))) * 1e-3
        self._demote = os.environ.get(DEMOTE_ENV, "1") != "0"
        #: Computed blocks written through (WRITE_THROUGH_ENV): the scheduler reads this.
        self.write_through = os.environ.get(WRITE_THROUGH_ENV, "1") != "0"
        n, groups = self.num_slots, len(self.fa_groups)
        # ---- the tables (executor thread) ----
        self.slot_wire = np.zeros(n, dtype=np.int64)
        self.slot_live = np.zeros(n, dtype=bool)
        self.slot_key = np.zeros((n, 16), dtype=np.uint8)
        #: A 64-bit fingerprint of each slot's key hash (feedback matching: one isin over uint64, not 16-byte rows).
        self.slot_fp = np.zeros(n, dtype=np.uint64)
        self.slot_depth = np.zeros(n, dtype=np.int64)
        self.slot_groups = np.zeros((n, groups), dtype=np.int64)
        self.slot_state = np.zeros(n, dtype=np.uint8)
        self.slot_ready = np.zeros(n, dtype=np.int64)
        self.slot_ref = np.zeros((n, self.ref_len), dtype=np.uint8)
        self.slot_has_ref = np.zeros(n, dtype=bool)
        self.slot_capturing = np.zeros(n, dtype=bool)
        self._w2s: Dict[int, int] = {}
        #: Stored runs waiting for the hold that places them: (wires, parent wire, ready iteration, since iteration).
        self._waiting: Deque[Tuple[List[int], Optional[int], int, int]] = deque()
        self._waiting_blocks = 0
        #: A hold changed since the waiting runs were last retried (only then can one be placed, or by age).
        self._retry_due = False
        # ---- the scheduler's holds ----
        self._reqs: Dict[int, _Req] = {}
        self._holder: "OrderedDict[bytes, int]" = OrderedDict()
        #: Released requests, in release order: (iteration, request id), purged after WAIT_ITERS.
        self._released: Deque[Tuple[int, int]] = deque()
        self._roots: Dict[int, int] = {}
        # ---- the iteration ----
        self.engaged = False
        self.iteration = 0
        self._fence: List = []
        self._ready: Dict[int, object] = {}
        self._wait_left = 0.0
        self._sink = None
        self._samples: Optional[_SampleBuffer] = None
        self._samples_keep = None
        self._captures: Deque[Tuple[object, np.ndarray, np.ndarray, int]] = deque()
        self._errors = 0
        self._lock = threading.Lock()
        self._promotions: Dict[int, Tuple[bytes, int]] = {}
        #: Demotion feedback (`_Feedback`), started when demotion is engaged; eviction rate (blocks/s, smoothed) for the
        #: expected remaining life of a promoted block here.
        self._feedback: Optional[_Feedback] = None
        self._feedback_failed = False
        self._rate = 0.0
        self._rate_at: Optional[float] = None
        self._rate_removed = 0
        self.counts: Dict[str, int] = dict.fromkeys(
            (
                "stored",
                "stored_unplaced",
                "stored_waiting",
                "stored_placed_late",
                "stored_untracked",
                "removed",
                "removed_unknown",
                "removed_in_store",
                "removed_promoted",
                "rescued",
                "lost",
                "lost_unresolved",
                "lost_rescue_short",
                "refs",
                "guard_checked",
                "guard_dropped",
                "put_written",
                "put_present",
                "put_failed",
                "demotes",
                "feedback_blocks",
                "feedback_unique",
                "undemoted",
            ),
            0,
        )
        self._reported = dict(self.counts)
        self._since = time.monotonic()
        self._host_ms: List[float] = []
        self._phase = {
            "top": [0.0, 0.0],
            "after": [0.0, 0.0],
            "capture": [0.0, 0.0],
            "rescue": [0.0, 0.0],
        }
        self._waited_ms = 0.0

    # ---- creation and engagement ----

    @classmethod
    def create(cls, worker) -> Optional["L1SlotPresaver"]:
        why = None
        if not worker._config.role.saves:
            why = "this rank's role does not save"
        elif not worker._copy_on_save or worker._snapshot_ring is None:
            why = f"it copies into the copy-on-save ring, which is off ({COPY_ON_SAVE_ENV}=1 turns it on)"
        elif not worker._attention_dp and worker._world_size > 1:
            why = "it needs attention DP (each rank's own scheduler, requests and KV cache events)"
        elif all(g in worker._life_cycles for g in worker._addressing.layer_group_ids):
            why = "the layout has no full-attention layer group"
        if why is not None:
            logger.error(
                f"mooncake-store rank {worker._rank}: {L1_EXCLUSIVE_ENV}={SLOTS_ENGINE} ignored: {why}; "
                "full-attention pages are written through as before"
            )
            return None
        presaver = cls(worker)
        logger.warning(
            f"mooncake-store rank {worker._rank}: L1-exclusive (slot engine) armed: full-attention groups "
            f"{list(presaver.fa_groups)}, {presaver.num_slots} slots, {presaver.block_bytes} B per block, guard "
            f"{presaver.ref_len} B per block"
        )
        return presaver

    def _bind(self, kv_cache_manager) -> bool:
        sink = getattr(kv_cache_manager, "l1_exclusive_event_sink", None)
        if sink is None:
            self._disable("the KV cache manager has no private event sink")
            return False
        if self._ops is None:
            self._ops = SlotOps(
                self._regions, self._columns, self.num_slots, self.block_bytes, STAGING_BLOCKS
            )
            self._ops.warm()
        if self._root_wire is None:
            self._root_wire = native_root_wire(self.tokens_per_block)
        capacity = 2 * CAPTURES_PER_ITER * max(1, self.ref_len)
        address, self._samples_keep = self._ops.host_buffer(capacity)
        self._samples = _SampleBuffer(address, capacity)
        sink.set_target_life_cycle(int(self.fa_groups[0]))
        self._sink = sink
        self.engaged = True
        logger.warning(
            f"mooncake-store rank {self._rank}: L1-exclusive (slot engine) engaged: computed full-attention pages "
            f"{'written through (only promoted copies are exclusive)' if self.write_through else 'kept here only'}; "
            f"every evicted block the store does not hold is rescued at the next drain point (waiting up to "
            f"{1e3 * self._wait_s:.0f} ms per iteration for ring room), demotion {'on' if self._demote else 'off'}"
        )
        return True

    def _disable(self, why: str) -> None:
        logger.error(f"mooncake-store rank {self._rank}: L1-exclusive (slot engine) off: {why}")
        self.engaged = False
        self._worker.l1_presaver = None
        self._worker.l1_presave = None
        sink, self._sink = self._sink, None
        if sink is not None:
            sink.set_target_life_cycle(1 << 30)
            sink.drain_iteration_events()
        feedback, self._feedback = self._feedback, None
        if feedback is not None:
            feedback.close()

    # ---- scheduler side (executor thread) ----

    def covers(self, chain) -> bool:
        return self.engaged and getattr(chain, "seed", None) == DEFAULT_SEED

    def hold(
        self, request_id, hashes, upto, pages=None, stored=None, promoted=None, first_tokens=None
    ):
        """A running request holds blocks [0, upto) of its chain; `pages` its page table (a mapping or a sequence by
        layer group); `stored` / `promoted` what its lookup found in the store / what a load promoted;
        `first_tokens` its first block's tokens (to place the run its first commit stores)."""
        req = self._reqs.get(request_id)
        if req is None:
            req = self._reqs[request_id] = _Req(self._clock())
            if first_tokens is not None and len(first_tokens) >= self.tokens_per_block:
                wire = self._root_wire(first_tokens[: self.tokens_per_block])
                if wire is not None:
                    self._roots[int(wire)] = request_id
                    if len(self._roots) > HOLDER_CAP:
                        del self._roots[next(iter(self._roots))]
        req.hashes = hashes
        if pages is not None:
            get = (
                pages.get
                if hasattr(pages, "get")
                else (lambda g: pages[g] if 0 <= g < len(pages) else None)
            )
            req.rows = [get(g) for g in self.fa_groups]
        req.stored, req.promoted = stored, promoted
        upto = min(int(upto), len(hashes))
        if upto > req.upto:
            self._holder.update(zip(hashes[req.upto : upto], repeat(request_id)))
            req.upto = upto
            self._retry_due = True
            while len(self._holder) > HOLDER_CAP:
                self._holder.popitem(last=False)

    def release(self, request_id, pages_by_layer_group=None) -> None:
        """The request ended. Its last chunk's run is stored at the next drain point, so it stays known (for placing)
        WAIT_ITERS more iterations."""
        req = self._reqs.get(request_id)
        if req is not None and req.released is None:
            req.released = self.iteration
            self._released.append((self.iteration, request_id))

    def _purge(self) -> None:
        """Forget requests released more than WAIT_ITERS ago, and their entries of the key-hash index."""
        holder = self._holder
        while self._released and self.iteration - self._released[0][0] > WAIT_ITERS:
            _, request_id = self._released.popleft()
            req = self._reqs.pop(request_id, None)
            if req is None:
                continue
            for key in req.hashes[: req.upto]:
                if holder.get(key) == request_id:
                    del holder[key]

    def note_promotion(self, request_id: int, end_hash: bytes, blocks: int) -> bool:
        if not self._demote or getattr(self._worker, "endpoint_publisher", None) is None:
            return False
        with self._lock:
            if len(self._promotions) >= 4096:
                self._promotions.clear()
            self._promotions[request_id] = (end_hash, int(blocks))
        return True

    def on_load_landed(self, transfers: RequestTransfers, landed: bool) -> None:
        with self._lock:
            promotion = self._promotions.pop(transfers.request_id, None)
        if promotion is None or not landed:
            return
        end_hash, blocks = promotion
        for group in self.fa_groups:
            pages = [page for page in transfers.pages if page.layer_group_id == group]
            if len(pages) != blocks or not pages or pages[-1].block_hash != end_hash:
                return
        demote = getattr(getattr(self._worker, "endpoint_publisher", None), "demote", None)
        if demote is None:
            return
        reply = self._feedback_address()
        try:
            if reply is None:
                demote(end_hash, blocks)
            else:
                demote(end_hash, blocks, reply=reply, residual_s=self.residual_s())
        except Exception as exc:  # noqa: BLE001 - the evictor is advisory
            logger.warning(f"mooncake-store: demote publish failed: {type(exc).__name__}: {exc}")
            return
        with self._lock:
            self.counts["demotes"] += 1

    def _feedback_address(self) -> Optional[str]:
        """This rank's feedback address (the receiver starts on first use; None if it cannot)."""
        if self._feedback is None and not self._feedback_failed:
            with self._lock:
                if self._feedback is None and not self._feedback_failed:
                    try:
                        self._feedback = _Feedback()
                    except Exception as exc:  # noqa: BLE001 - demotion works without feedback (rescue if room)
                        self._feedback_failed = True
                        logger.warning(f"mooncake-store L1-exclusive: no demotion feedback: {exc}")
        return None if self._feedback is None else self._feedback.address

    def residual_s(self) -> float:
        """Expected remaining life here of a block that just arrived: the slots over the eviction rate."""
        return float(min(3600.0, self.num_slots / max(1e-3, self._rate)))

    def _apply_feedback(self) -> None:
        """Demoted copies the evictor removed: their live promoted slots now hold the only copy (written back when
        evicted). One numpy match per batch of messages."""
        blob = self._feedback.take() if self._feedback is not None else b""
        if not blob:
            return
        removed = np.frombuffer(blob[: len(blob) - len(blob) % 16], dtype=np.uint8).reshape(-1, 16)
        self.counts["feedback_blocks"] += removed.shape[0]
        candidates = np.flatnonzero(self.slot_live & (self.slot_state == PROMOTED))
        if not candidates.size:
            return
        hit = candidates[np.isin(self.slot_fp[candidates], _fingerprint(removed))]
        self.slot_state[hit] = UNIQUE
        self.counts["feedback_unique"] += hit.size

    def _update_rate(self) -> None:
        now = self._clock()
        removed = self.counts["removed"]
        if self._rate_at is not None and now > self._rate_at:
            instant = (removed - self._rate_removed) / (now - self._rate_at)
            weight = 1.0 - math.exp(-(now - self._rate_at) / 10.0)
            self._rate += weight * (instant - self._rate)
        self._rate_at, self._rate_removed = now, removed

    # ---- the executor hooks ----

    def presave(self, kv_cache_manager, current_stream=None, execution_stream=None) -> None:
        """Top of an iteration: mark it, drain (rescue what was evicted since the last drain point, place what was
        stored), gather the references whose producing writes are done."""
        began = time.perf_counter()
        if not self.engaged:
            try:
                if not self._bind(kv_cache_manager):
                    return
            except Exception as exc:  # noqa: BLE001
                self._disable(f"binding failed: {type(exc).__name__}: {exc}")
                return
        try:
            self.iteration += 1
            self._fence = [s for s in (current_stream, execution_stream) if s is not None]
            self._wait_left = self._wait_s
            self._ready[self.iteration] = self._ops.mark(self._fence)
            for old in [k for k in self._ready if k < self.iteration - 16]:
                del self._ready[old]
            self._apply_feedback()
            self._purge()
            self._drain(self.iteration)
            self._update_rate()
            t = time.perf_counter()
            self._harvest()
            self._capture()
            self._add_phase("capture", time.perf_counter() - t)
            self._errors = 0
        except Exception as exc:  # noqa: BLE001 - a pre-save is an optimisation; the forward must go on
            self._fail("pre-save", exc)
        elapsed = time.perf_counter() - began
        self._add_phase("top", elapsed)
        self._host_ms.append(1e3 * elapsed)
        if time.monotonic() - self._since >= LOAD_STATS_INTERVAL:
            try:
                logger.info(
                    f"mooncake-store rank {self._rank} L1-exclusive (slot engine): {self.report()}"
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(f"mooncake-store rank {self._rank} L1-exclusive report failed: {exc}")

    def after_schedule(self, stream=None) -> None:
        """Right after the iteration's allocations (the worker's start_load_kv): rescue what they evicted, fenced on
        both executor streams and `stream`. Runs stored here are ordered after the next iteration's marker."""
        if not self.engaged or self._sink is None or not self._fence:
            return
        began = time.perf_counter()
        try:
            if stream is not None and not any(stream == s for s in self._fence):
                self._fence.append(stream)
            self._drain(self.iteration + 1)
            self._errors = 0
        except Exception as exc:  # noqa: BLE001
            self._fail("after-schedule drain", exc)
        self._add_phase("after", time.perf_counter() - began)

    def _fail(self, what: str, exc: Exception) -> None:
        self._errors += 1
        logger.error(
            f"mooncake-store rank {self._rank} L1-exclusive (slot engine) {what} failed ({self._errors} in a row): "
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        )
        if self._errors >= MAX_ERRORS:
            self._disable(f"{self._errors} failures in a row")

    def _add_phase(self, name: str, seconds: float) -> None:
        entry = self._phase[name]
        entry[0] += 1e3 * seconds
        entry[1] = max(entry[1], 1e3 * seconds)

    # ---- the feed ----

    def _drain(self, ready_iteration: int) -> None:
        """Apply one drain of the sink, in order: removals rescue and clear their slots, stored runs are placed (or
        wait for the hold that places them: a load's run is committed before its request's first pass)."""
        events = self._sink.drain_iteration_events()
        if self._waiting:
            gone = {
                int(w)
                for e in events
                if not hasattr(e, "parent_block_hash")
                for w in e.block_hashes
            }
            # Only a hold can make a waiting run placeable; removals and age drop runs (age checked every 8th time).
            if self._retry_due or gone or self.iteration % 8 == 0:
                self._retry_waiting(gone)
        evicted: List[int] = []
        for event in events:
            if hasattr(event, "parent_block_hash"):
                if evicted:
                    # A run stored after removals of the same drain may reuse their slots: rescue those first.
                    self._evict(evicted)
                    evicted = []
                wires = list(event.block_hashes)
                self.counts["stored"] += len(wires)
                if getattr(event, "lora_id", None) is not None:
                    self.counts["stored_untracked"] += len(wires)
                    continue
                run = (wires, event.parent_block_hash, ready_iteration, self.iteration)
                if self._place(*run[:3]) is None:
                    self._wait(run)
            else:
                evicted.extend(event.block_hashes)
        if evicted:
            self._evict(evicted)

    def _wait(self, run) -> None:
        self._waiting.append(run)
        self._waiting_blocks += len(run[0])
        self.counts["stored_waiting"] += len(run[0])

    def _retry_waiting(self, gone: set) -> None:
        """Place the runs that waited for their request's hold, oldest first (a parent before its children); drop
        runs a removal named meanwhile, and runs that waited longer than WAIT_ITERS."""
        waiting, self._waiting = self._waiting, deque()
        self._retry_due = False
        for run in waiting:
            wires, parent, ready, since = run
            if (gone and not gone.isdisjoint(wires)) or self.iteration - since > WAIT_ITERS:
                self.counts["stored_unplaced"] += len(wires)
                self._waiting_blocks -= len(wires)
                continue
            placed = self._place(wires, parent, ready)
            if placed is None:
                self._waiting.append(run)
            else:
                self._waiting_blocks -= len(wires)
                if placed:
                    self.counts["stored_placed_late"] += len(wires)

    def _place(
        self, wires: List[int], parent: Optional[int], ready_iteration: int
    ) -> Optional[bool]:
        """A stored run: by its parent (or the root), the request whose chain and page table it is a part of. True
        when placed, False when it never will be (counted), None when its request's hold has not come yet."""
        n = len(wires)
        if parent is None:
            request_id = self._roots.get(int(wires[0]))
            depth = 0
        else:
            slot = self._w2s.get(int(parent), -1)
            if slot < 0:
                return None  # its parent's run may be waiting too
            depth = int(self.slot_depth[slot]) + 1
            request_id = self._holder.get(self.slot_key[slot].tobytes())
        req = self._reqs.get(request_id) if request_id is not None else None
        if req is None or depth + n > req.upto or not req.rows or any(r is None for r in req.rows):
            return None
        if (
            parent is not None
            and req.hashes[depth - 1] != self.slot_key[self._w2s[int(parent)]].tobytes()
        ):
            self.counts["stored_unplaced"] += n
            return False
        try:
            groups = np.stack(
                [np.asarray(row[depth : depth + n], dtype=np.int64) for row in req.rows], axis=1
            )
        except ValueError:
            self.counts["stored_unplaced"] += n
            return False
        slots = groups[:, 0]
        if groups.shape[0] != n or (slots < 0).any() or (slots >= self.num_slots).any():
            self.counts["stored_unplaced"] += n
            return False
        live = self.slot_live[slots]
        if live.any():
            # Slots another live block names: a page table that is not the tree's (a private copy). Not placed.
            self.counts["stored_unplaced"] += n
            return False
        wire_array = np.asarray(wires, dtype=np.int64)
        self.slot_wire[slots] = wire_array
        self.slot_live[slots] = True
        keys = self.slot_key[slots] = np.frombuffer(
            b"".join(req.hashes[depth : depth + n]), dtype=np.uint8
        ).reshape(n, 16)
        self.slot_fp[slots] = _fingerprint(keys)
        self.slot_depth[slots] = np.arange(depth, depth + n)
        self.slot_groups[slots] = groups
        state = np.full(n, IN_STORE if self.write_through else UNIQUE, dtype=np.uint8)
        positions = np.arange(depth, depth + n)
        if req.stored is not None:
            state[(positions >= req.stored[0]) & (positions < req.stored[1])] = IN_STORE
        if req.promoted is not None:
            state[(positions >= req.promoted[0]) & (positions < req.promoted[1])] = PROMOTED
        self.slot_state[slots] = state
        self.slot_ready[slots] = ready_iteration
        self.slot_has_ref[slots] = False
        self.slot_capturing[slots] = False
        self._w2s.update(zip(wire_array.tolist(), slots.tolist()))
        return True

    def _evict(self, wires: List[int]) -> None:
        """Removed blocks: rescue the ones that need it, then free their slots."""
        pop = self._w2s.pop
        slots = np.fromiter((pop(int(w), -1) for w in wires), dtype=np.int64, count=len(wires))
        known = slots >= 0
        self.counts["removed"] += len(wires)
        self.counts["removed_unknown"] += int((~known).sum())
        slots = slots[known]
        if not slots.size:
            return
        wire_array = np.asarray(wires, dtype=np.int64)[known]
        same = self.slot_wire[slots] == wire_array
        slots = slots[same]
        state = self.slot_state[slots]
        self.counts["removed_in_store"] += int((state == IN_STORE).sum())
        has_ref = self.slot_has_ref[slots]
        unique = slots[(state == UNIQUE) & has_ref]
        promoted = slots[(state == PROMOTED) & has_ref]
        self.counts["lost_unresolved"] += int(((state == UNIQUE) & ~has_ref).sum())
        self.counts["lost"] += int(((state == UNIQUE) & ~has_ref).sum())
        t = time.perf_counter()
        copied_unique = self._rescue(unique, wait=True)
        # A promoted block's store copy is there unless the evictor said otherwise (feedback made it unique); without a
        # feedback channel it may be gone unannounced, so it is copied if the ring has room.
        copied_promoted = 0 if self._feedback is not None else self._rescue(promoted, wait=False)
        uncopied = np.concatenate(
            [promoted[copied_promoted:], slots[(state == PROMOTED) & ~has_ref]]
        )
        if uncopied.size:
            # Gone from here without a copy: their store copies are the only ones now (one message per drain).
            undemote = getattr(getattr(self._worker, "endpoint_publisher", None), "undemote", None)
            if undemote is not None:
                undemote(self.slot_key[uncopied].tobytes())
                self.counts["undemoted"] += uncopied.size
        self._add_phase("rescue", time.perf_counter() - t)
        short_unique = unique.size - copied_unique
        self.counts["lost_rescue_short"] += short_unique
        self.counts["lost"] += short_unique
        self.counts["removed_promoted"] += int(((state == PROMOTED) & ~has_ref).sum()) + (
            promoted.size - copied_promoted
        )
        self.counts["rescued"] += copied_unique + copied_promoted
        self.slot_live[slots] = False
        self.slot_state[slots] = EMPTY
        self.slot_has_ref[slots] = False

    # ---- references ----

    def _capture(self) -> None:
        """Gather the references of slots whose producing writes are done (one GPU gather), within the buffer."""
        due = np.flatnonzero(
            self.slot_live
            & ~self.slot_has_ref
            & ~self.slot_capturing
            & (self.slot_ready <= self.iteration)
            & ((self.slot_state == UNIQUE) | (self.slot_state == PROMOTED))
        )
        if not due.size:
            return
        if due.size > CAPTURES_PER_ITER:
            order = np.argsort(self.slot_state[due] != UNIQUE, kind="stable")
            due = due[order[:CAPTURES_PER_ITER]]
        count = due.size
        offset = self._samples.take(count * self.ref_len)
        while offset is None and count > 1:
            count //= 2
            offset = self._samples.take(count * self.ref_len)
        if offset is None:
            return  # the buffer is full of gathers in flight: the next iteration
        due = due[:count]
        address = self._samples.base + offset
        done = self._ops.gather(self.slot_groups[due], address, after=self._ready[self.iteration])
        self.slot_capturing[due] = True
        self._captures.append((done, due, self.slot_wire[due].copy(), address))

    def _harvest(self) -> None:
        while self._captures and self._captures[0][0].query():
            _, slots, wires, address = self._captures.popleft()
            samples = np.ctypeslib.as_array(
                (ctypes.c_uint8 * (len(slots) * self.ref_len)).from_address(address)
            ).reshape(len(slots), self.ref_len)
            still = (
                self.slot_live[slots]
                & (self.slot_wire[slots] == wires)
                & self.slot_capturing[slots]
            )
            keep = slots[still]
            self.slot_ref[keep] = samples[still]
            self.slot_has_ref[keep] = True
            self.slot_capturing[slots] = False
            self.counts["refs"] += int(still.sum())
            self._samples.give_back_oldest()

    # ---- rescue ----

    def _rescue(self, slots: np.ndarray, *, wait: bool) -> int:
        """Copy `slots`' blocks into the ring in one pass per ring range, queue their puts; returns how many."""
        if not slots.size:
            return 0
        ring = self._worker._snapshot_ring
        per_block = self.block_bytes + self.ref_len
        cap = max(1, (ring.capacity // 2) // per_block)
        done = 0
        waited = 0.0
        while done < slots.size:
            count = min(slots.size - done, cap, ring.largest() // per_block)
            if count > 0:
                offset = ring.take(count * per_block)
                if offset is not None:
                    self._queue(slots[done : done + count], ring, offset)
                    done += count
                    continue
            if not wait or waited >= self._wait_left:
                break
            began = time.perf_counter()
            time.sleep(0.0005)
            waited += time.perf_counter() - began
        self._wait_left = max(0.0, self._wait_left - waited)
        self._waited_ms += 1e3 * waited
        return done

    def _queue(self, slots: np.ndarray, ring, offset: int) -> None:
        worker = self._worker
        n = slots.size
        base = ring.address(offset)
        post = base + n * self.block_bytes
        queued = False
        try:
            done = self._ops.copy(
                self.slot_groups[slots],
                base,
                post,
                after=self._ready.get(
                    int(self.slot_ready[slots].max()), self._ready[self.iteration]
                ),
                fence=self._fence,
            )
            batch = _Batch(
                self.slot_wire[slots].copy(),
                self.slot_ref[slots].copy(),
                post,
                base,
                self.slot_key[slots].copy(),
            )
            pages: List[PageTransfer] = []
            if worker._dg2 is None:
                # Keys, addresses and sizes are built on the save thread, for the blocks the guard keeps.
                snapshot = _Snapshot(offset, [], [], [], None)
            else:
                # DIGEST2 (a diagnostic) digests pages on the executor thread: build everything now.
                keys, addresses, sizes = self._layout(batch, np.arange(n))
                for key, row in zip(batch.keys, self.slot_groups[slots]):
                    pages.extend(
                        PageTransfer(bytes(key), g, int(s)) for g, s in zip(self.fa_groups, row)
                    )
                meta = worker._dg2_meta([RequestTransfers(PRESAVE_REQUEST_ID, pages)])
                snapshot = _Snapshot(offset, keys, addresses, sizes, meta)
                batch.prebuilt = True
            snapshot.verify = lambda snap, batch=batch: self._guard(snap, batch)
            snapshot.on_put = lambda landed, written, present, nbytes: self._on_put(
                landed, written, present
            )
            transfers = RequestTransfers(PRESAVE_REQUEST_ID, pages)
            worker._save_queue.put((done, [transfers], time.monotonic(), None, snapshot))
            queued = True
        finally:
            if not queued:
                drain = getattr(self._ops, "drain", None)
                if drain is not None:
                    drain()
                ring.give_back(offset)

    # ---- save threads ----

    def _guard(self, snapshot: _Snapshot, batch: _Batch) -> _Snapshot:
        """The byte guard over a whole rescue batch (save thread, after the copy, before the put)."""
        n = len(batch.wires)
        groups = len(self.fa_groups)
        ring = np.ctypeslib.as_array(
            (ctypes.c_uint8 * (n * self.block_bytes)).from_address(batch.base)
        )
        copied = ring.reshape(n, self.block_bytes)[:, self._ring_cols]
        post = np.ctypeslib.as_array(
            (ctypes.c_uint8 * (n * self.ref_len)).from_address(batch.post)
        ).reshape(n, self.ref_len)
        good = (copied == batch.refs).all(axis=1) & (post == batch.refs).all(axis=1)
        dropped = int(n - good.sum())
        with self._lock:
            self.counts["guard_checked"] += n
            self.counts["guard_dropped"] += dropped
        batch.kept = int(good.sum())
        if dropped:
            logger.error(
                f"mooncake-store rank {self._rank} L1-exclusive (slot engine) byte guard: dropped {dropped} of {n} "
                "rescued blocks instead of publishing them"
            )
        if not batch.prebuilt:
            keys, addresses, sizes = self._layout(batch, np.flatnonzero(good))
            return _Snapshot(snapshot.offset, keys, addresses, sizes, None, on_put=snapshot.on_put)
        if not dropped:
            return snapshot
        index = np.flatnonzero(np.repeat(good, groups)).tolist()
        return _Snapshot(
            snapshot.offset,
            [snapshot.keys[i] for i in index],
            [snapshot.addresses[i] for i in index],
            [snapshot.sizes[i] for i in index],
            [snapshot.meta[i] for i in index] if snapshot.meta else snapshot.meta,
            on_put=snapshot.on_put,
        )

    def _layout(self, batch: _Batch, blocks: np.ndarray):
        """Keys, ring addresses and sizes of `blocks` of a batch: one page per FA group per block, block i's group g
        page at base + i * block_bytes + the groups before it."""
        prefixes = [self._worker._namespaces[g].prefix + "/" for g in self.fa_groups]
        offsets = np.cumsum([0] + self._page_bytes[:-1])
        addresses = (
            (batch.base + blocks[:, None] * self.block_bytes + offsets[None, :]).ravel().tolist()
        )
        sizes = list(self._page_bytes) * len(blocks)
        keys = [prefix + bytes(batch.keys[i]).hex() for i in blocks.tolist() for prefix in prefixes]
        return keys, addresses, sizes

    def _on_put(self, landed: bool, written: int, present: int) -> None:
        with self._lock:
            self.counts["put_written"] += written
            self.counts["put_present"] += present
            if not landed:
                self.counts["put_failed"] += 1

    # ---- report ----

    def resident_keys(self) -> set:
        """Key hashes of the blocks the tables hold (a stress harness's view of what is still in L1)."""
        return {bytes(row) for row in self.slot_key[self.slot_live]}

    def report(self) -> str:
        now = time.monotonic()
        elapsed = max(1e-9, now - self._since)
        with self._lock:
            counts = dict(self.counts)
        d = {k: v - self._reported.get(k, 0) for k, v in counts.items()}
        self._reported = counts
        unique_left = d["lost"] + d["rescued"]
        host = sorted(self._host_ms)
        iters = max(1, len(host))
        host_part = (
            f"{sum(host) / iters:.2f} ms/iter mean, p90 {host[int(0.9 * (len(host) - 1))]:.2f}, max {host[-1]:.2f}"
            if host
            else "n/a"
        )
        phases = ", ".join(
            f"{name} {total / iters:.2f}/{peak:.1f}" for name, (total, peak) in self._phase.items()
        )
        line = (
            f"removed {d['removed']} blocks ({d['removed'] * self.block_bytes / (1 << 30) / elapsed:.3f} GiB/s): "
            f"rescued {d['rescued']}, in store {d['removed_in_store']}, promoted not copied {d['removed_promoted']}, "
            f"lost {d['lost']} (f {100.0 * d['lost'] / max(1, unique_left):.2f} %: no reference "
            f"{d['lost_unresolved']}, "
            f"ring short {d['lost_rescue_short']}), unknown {d['removed_unknown']}; stored {d['stored']} (not placed "
            f"{d['stored_unplaced']}, placed after waiting {d['stored_placed_late']}, waiting now "
            f"{self._waiting_blocks}, untracked {d['stored_untracked']}), references {d['refs']}; guard checked "
            f"{d['guard_checked']} dropped {d['guard_dropped']}; puts written {d['put_written']} present "
            f"{d['put_present']} failed {d['put_failed']}; live slots {int(self.slot_live.sum())} of {self.num_slots}; "
            f"waited {self._waited_ms:.0f} ms; host {host_part} over {len(host)} iters (per phase mean/max ms: "
            f"{phases}); demotes {d['demotes']} (expected life here {self.residual_s():.0f} s), feedback "
            f"{d['feedback_blocks']} blocks removed from the store ({d['feedback_unique']} still here), undemoted "
            f"{d['undemoted']}"
        )
        self._since = now
        self._host_ms = []
        self._phase = {name: [0.0, 0.0] for name in self._phase}
        self._waited_ms = 0.0
        return line
