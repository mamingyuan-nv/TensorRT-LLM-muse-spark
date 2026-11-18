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
"""L1/L2 exclusivity for full-attention KV on context ranks, Python only (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=1).

With write-through, every full-attention (FA) block a prefill computes is put to the Mooncake store (L2) at once, and
the store keeps it longer than the rank's KV cache (L1) does, so L1 holds a subset of L2 and adds no unique capacity.
Here an eligible request's FA blocks stay in L1 only; each executor iteration, before anything allocates pages, the
pre-saver copies the coldest FA blocks of L1 that L2 does not hold into the copy-on-save ring, and the save threads
put them exactly like any other save (same keys, ledger, DIGEST2). L1 and L2 then hold mostly different blocks:
the overlap is the cold window (TRTLLM_MOONCAKE_STORE_L1_PRESAVE_GIB) plus blocks promoted back from L2.

Pieces:
* Write-through off: the scheduler leaves an eligible request's FA pages out of its saves (default reuse scope: no
  cache salt, LoRA or multimodal digests); sliding-window prompt-end window saves are unchanged.
* `l1_mirror.L1Mirror`: KVCM's FA eviction order, from a private native event sink (kv_cache_manager_v2.py attaches
  one when this is on and no KV cache events are configured) and the scheduler's holds and releases.
* Slots: `_introspection.reuse_match_pages` on the executor thread, without a hold. Holding would re-push the pages
  at the most-recent end on release (page.cpp ~251) and keep the cold blocks from ever being the next victims. The
  match is read-only and runs on the thread that makes every KVCM call, so nothing mutates the tree meanwhile.
* Safety of the unheld read: the copy is ordered after the block's producing writes (an event recorded at the start of
  the iteration that saw it stored), and both executor streams (the current stream, the execution stream) wait for the
  copy. Every writer of a KVCM page is ordered on one of them after that point: allocation-side copies and the forward
  on the execution stream, synchronous connector loads on the current stream, asynchronous loads behind an event
  recorded on the current stream later in the iteration. A committed page never changes while its block is in the
  tree, and a block that left the tree is no longer matched. A slot that differs from the one the releasing request
  reported is skipped (stale), and DIGEST2 claims and digests cover the pages as for any save.
* L2 dedup: after an asynchronous load lands every FA block of a stored prompt end in this rank's L1, the evictor is
  told to remove that end's FA blocks no other retained end shares first when the pool needs room (never window pages;
  eviction.py demotion).
* Loss f: FA blocks that leave L1 never pre-saved are recomputed if asked for again; one INFO line per 30 s counts them
  with the pre-save volume, the mirror and the per-iteration cost.

Needs copy-on-save (TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE=1) and attention DP (or one rank).
"""

import os
import threading
import time
import traceback
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm.logger import logger

from .l1_mirror import DEFAULT_SEED, L1Mirror, MirrorNode, wire_hash
from .metadata import PageTransfer, RequestTransfers
from .staging import _DEVICE_TO_HOST, _memcpy_async, _memcpy_batch
from .worker import COPY_ON_SAVE_ENV, LOAD_STATS_INTERVAL, _Snapshot

__all__ = [
    "L1_EXCLUSIVE_ENV",
    "L1Presaver",
    "L1Settings",
    "l1_exclusive_enabled",
]

#: Set to 1 for L1/L2 exclusivity of full-attention KV on context ranks (default off: write-through as before).
#: kv_cache_manager_v2.py reads the same name to attach the private event sink.
L1_EXCLUSIVE_ENV = "TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE"
#: GiB of the coldest full-attention blocks per rank kept in the store too (the pre-save window). The next victims are
#: in it, so a block leaves L1 without a copy only when allocation outruns the pre-save by more than this.
PRESAVE_GIB_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_GIB"
DEFAULT_PRESAVE_GIB = 8.0
#: MiB the pre-save copies per iteration at most (the copy overlaps the previous forward, which the next one waits for).
PRESAVE_MIB_PER_ITER_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MIB_PER_ITER"
DEFAULT_PRESAVE_MIB_PER_ITER = 256.0
#: Slot lookups (one per full-attention group and chain) per iteration at most: bounds the executor thread's time.
PRESAVE_MATCHES_ENV = "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MATCHES_PER_ITER"
DEFAULT_PRESAVE_MATCHES = 8
#: Seconds a pre-saved block counts as held by the store; one reused after that is saved again when it is cold again
#: (the pool ages copies out: L2 lifetime was 246-275 s on the E11 replays).
TRUST_S_ENV = "TRTLLM_MOONCAKE_STORE_L1_TRUST_S"
DEFAULT_TRUST_S = 240.0
#: 0 turns off the evictor demotion of promoted ends (default on with L1-exclusive and the pool evictor).
DEMOTE_ENV = "TRTLLM_MOONCAKE_STORE_L1_DEMOTE"

#: Share of the copy-on-save ring the pre-save leaves free for the passes' own (window) saves.
RING_RESERVE_FRACTION = 0.5
#: Iteration-start events kept for ordering a copy after a block's producing writes (older blocks use the oldest).
READY_EVENTS = 16
#: The request id pre-save queue items carry (no request waits on them).
PRESAVE_REQUEST_ID = -1
#: Consecutive pre-save failures after which it turns itself off (write-through stays off for requests already
#: listed; new ones are written through again).
MAX_ERRORS = 8
#: Seconds after which a hold the scheduler never released is dropped (leak guard).
HOLD_TTL_S = 3600.0
#: Promotions noted at once, at most (a load that never lands is never popped).
PROMOTIONS_CAP = 4096
#: A life cycle id no layout has: the sink publishes nothing new once the pre-saver turned itself off.
NO_LIFE_CYCLE = 1 << 30


def l1_exclusive_enabled() -> bool:
    return os.environ.get(L1_EXCLUSIVE_ENV, "0") == "1"


@dataclass(frozen=True)
class L1Settings:
    window_bytes: int
    iter_bytes: int
    max_matches: int
    trust_s: float
    demote: bool

    @staticmethod
    def from_env() -> "L1Settings":
        return L1Settings(
            window_bytes=int(
                float(os.environ.get(PRESAVE_GIB_ENV, DEFAULT_PRESAVE_GIB)) * (1 << 30)
            ),
            iter_bytes=int(
                float(os.environ.get(PRESAVE_MIB_PER_ITER_ENV, DEFAULT_PRESAVE_MIB_PER_ITER))
                * (1 << 20)
            ),
            max_matches=max(1, int(os.environ.get(PRESAVE_MATCHES_ENV, DEFAULT_PRESAVE_MATCHES))),
            trust_s=float(os.environ.get(TRUST_S_ENV, DEFAULT_TRUST_S)),
            demote=os.environ.get(DEMOTE_ENV, "1") != "0",
        )


# ---- native pieces (stood in for by fakes in unit tests) ----


class CudaOps:
    """The pre-saver's CUDA work: an ordering marker per iteration and the device-to-host copy."""

    def __init__(self):
        self._marker = torch.cuda.Stream()
        self._copy = torch.cuda.Stream()
        self._timings: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def mark(self, streams: Sequence[torch.cuda.Stream]) -> torch.cuda.Event:
        """An event after everything queued so far on `streams` (recorded on a stream of our own: no new edges)."""
        for stream in streams:
            self._marker.wait_stream(stream)
        event = torch.cuda.Event()
        event.record(self._marker)
        return event

    def copy(
        self,
        dsts: Sequence[int],
        srcs: Sequence[int],
        lens: Sequence[int],
        *,
        after,
        fence: Sequence[torch.cuda.Stream],
        before_fn: Optional[Callable[[], None]] = None,
        after_fn: Optional[Callable[[], None]] = None,
    ) -> torch.cuda.Event:
        """Copy device ranges to host after `after`; every stream in `fence` waits for the copy."""
        stream = self._copy
        if after is not None:
            stream.wait_event(after)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            if before_fn is not None:
                before_fn()
            started.record(stream)
            handle = int(stream.cuda_stream)
            if not _memcpy_batch(dsts, srcs, lens, handle):
                for dst, src, size in zip(dsts, srcs, lens):
                    _memcpy_async(dst, src, size, _DEVICE_TO_HOST, handle)
            finished.record(stream)
            if after_fn is not None:
                after_fn()
        done = torch.cuda.Event()
        done.record(stream)
        for other in fence:
            other.wait_event(done)
        self._timings.append((started, finished))
        return done

    def take_copy_ms(self) -> Tuple[float, int]:
        """GPU milliseconds of the copies that have completed since the last call, and how many."""
        total, count, pending = 0.0, 0, []
        for started, finished in self._timings:
            if finished.query():
                total += started.elapsed_time(finished)
                count += 1
            else:
                pending.append((started, finished))
        self._timings = pending
        return total, count


class NativeMatcher:
    """`_introspection.reuse_match_pages` in the default reuse scope, zero-copy where the bindings allow it."""

    def __init__(self, impl):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope, _introspection

        self._impl = impl
        self._scope = ReuseScope(lora_id=None, salt=None)
        self._introspection = _introspection
        try:
            # The wrapper copies the tokens into a list; the native call also takes an int32 array as is.
            self._native = _introspection._cpp().reuse_match_pages
        except Exception:  # noqa: BLE001 - fall back to the wrapper
            self._native = None

    def __call__(
        self, tokens: bytes, life_cycle_id: int
    ) -> Tuple[int, List[Optional[Tuple[int, Optional[int]]]]]:
        if self._native is not None:
            view = np.frombuffer(tokens, dtype="<i4")
            num_tokens, raw = self._native(self._impl, self._scope, view, int(life_cycle_id), False)
            return int(num_tokens), [
                None if entry is None else (int(entry[0]), None if entry[1] < 0 else int(entry[1]))
                for entry in raw
            ]
        values = array("i")
        values.frombytes(tokens)
        return self._introspection.reuse_match_pages(
            self._impl, self._scope, values.tolist(), int(life_cycle_id)
        )


def native_root_wire(tokens_per_block: int) -> Callable[[Sequence[int]], Optional[int]]:
    """KVCM's wire hash of a first block with these tokens in the default reuse scope (root-level check)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope, sequence_to_blockchain_keys

    scope = ReuseScope(lora_id=None, salt=None)

    def root_wire(tokens: Sequence[int]) -> Optional[int]:
        keys = sequence_to_blockchain_keys(tokens_per_block, scope, [int(t) for t in tokens])
        next(keys, None)  # the root key labels no block
        step = next(keys, None)
        return None if step is None else wire_hash(step[1])

    return root_wire


# ---- stats ----


class _Stats:
    """Per-interval totals of the executor thread (the mirror keeps its own cumulative counts). `puts` (cumulative)
    and the demote counts are written by save and loader threads under the pre-saver's lock."""

    def __init__(self):
        self.reset(time.monotonic())
        self.puts = {"written": 0, "present": 0, "failed": 0, "items": 0}
        self.demotes = 0
        self.demotes_partial = 0

    def reset(self, now: float) -> None:
        self.since = now
        self.iters = 0
        self.host_ms: List[float] = []
        self.matches = 0
        self.queued_blocks = 0
        self.queued_bytes = 0
        self.ring_short = 0
        self.ring_full = 0


# ---- the pre-saver ----


class L1Presaver:
    """Owned by the worker; driven by the executor (`presave`), the scheduler (holds, releases, promotions) and the
    loader threads (`on_load_landed`)."""

    def __init__(
        self,
        worker,
        settings: L1Settings,
        *,
        ops=None,
        matcher_factory: Callable = NativeMatcher,
        root_wire: Optional[Callable[[Sequence[int]], Optional[int]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        addressing = worker._addressing
        self._worker = worker
        self._rank = worker._rank
        self._settings = settings
        self.fa_groups: Tuple[int, ...] = tuple(
            g for g in addressing.layer_group_ids if g not in worker._life_cycles
        )
        if not self.fa_groups:
            raise ValueError("L1-exclusive needs a full-attention layer group")
        self._num_slots = {g: addressing.num_slots(g) for g in self.fa_groups}
        self.block_bytes = sum(addressing.bytes_per_page(g) for g in self.fa_groups)
        self.tokens_per_block = addressing.tokens_per_block
        self.mirror = L1Mirror(
            self.tokens_per_block,
            self.block_bytes,
            root_wire=root_wire
            if root_wire is not None
            else native_root_wire(self.tokens_per_block),
            cap=2 * max(self._num_slots.values()),
            trust_s=settings.trust_s,
            clock=clock,
        )
        self._ops = ops
        self._matcher_factory = matcher_factory
        self._matcher = None
        self._sink = None
        self.engaged = False
        self.iteration = 0
        self._ready: "OrderedDict[int, object]" = OrderedDict()
        self._errors = 0
        self._lock = threading.Lock()
        self._promotions: Dict[int, Tuple[bytes, int]] = {}
        self._stats = _Stats()
        self._reported_counts = dict(self.mirror.counts)
        self._reported_puts = dict(self._stats.puts)

    @classmethod
    def create(cls, worker) -> Optional["L1Presaver"]:
        """The pre-saver the environment asks for, or None (off, or not possible on this rank: logged)."""
        if not l1_exclusive_enabled():
            return None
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
                f"mooncake-store rank {worker._rank}: {L1_EXCLUSIVE_ENV}=1 ignored: {why}; full-attention pages are "
                "written through as before"
            )
            return None
        presaver = cls(worker, L1Settings.from_env())
        logger.warning(
            f"mooncake-store rank {worker._rank}: L1-exclusive armed (engages at the first executor iteration): "
            f"full-attention groups {list(presaver.fa_groups)}, {presaver.block_bytes} B per block"
        )
        return presaver

    # ---- engagement ----

    def _bind(self, kv_cache_manager) -> bool:
        sink = getattr(kv_cache_manager, "l1_exclusive_event_sink", None)
        impl = getattr(kv_cache_manager, "impl", None)
        if sink is None or impl is None:
            self._disable(
                "the KV cache manager has no private event sink (KV cache events are configured for another "
                f"consumer, {L1_EXCLUSIVE_ENV} was not set when it was built, or it is not KVCacheManagerV2)"
            )
            return False
        sink.set_target_life_cycle(int(self.fa_groups[0]))
        self._sink = sink
        self._matcher = self._matcher_factory(impl)
        if self._ops is None:
            self._ops = CudaOps()
        self.engaged = True
        s = self._settings
        logger.warning(
            f"mooncake-store rank {self._rank}: L1-exclusive engaged: full-attention write-through off for requests "
            f"in the default reuse scope; pre-save window {s.window_bytes / (1 << 30):.1f} GiB, at most "
            f"{s.iter_bytes / (1 << 20):.0f} MiB and {s.max_matches} slot lookups per iteration, store copies trusted "
            f"{s.trust_s:.0f} s, evictor demotion {'on' if s.demote else 'off'}"
        )
        return True

    def _disable(self, why: str) -> None:
        logger.error(
            f"mooncake-store rank {self._rank}: L1-exclusive off: {why}; full-attention pages are written through "
            "as before"
        )
        self.engaged = False
        self._worker.l1_presaver = None
        self._worker.l1_presave = None
        sink, self._sink = self._sink, None
        if sink is not None:
            # Nothing drains it any more: aim it at no life cycle (no new block is published) and empty it.
            sink.set_target_life_cycle(NO_LIFE_CYCLE)
            sink.drain_iteration_events()

    # ---- scheduler side (executor thread) ----

    def covers(self, chain) -> bool:
        """Whether a request with this hash chain keeps its full-attention pages in L1 (no write-through)."""
        return self.engaged and getattr(chain, "seed", None) == DEFAULT_SEED

    def hold(self, request_id: int, hashes: Sequence[bytes], upto: int) -> None:
        self.mirror.hold(request_id, hashes, upto)

    def release(
        self, request_id: int, pages_by_layer_group: Optional[Sequence[Sequence[int]]] = None
    ) -> None:
        slots = None
        if pages_by_layer_group:
            slots = [
                pages_by_layer_group[g] if g < len(pages_by_layer_group) else None
                for g in self.fa_groups
            ]
        self.mirror.release(request_id, slots)

    def note_promotion(self, request_id: int, end_hash: bytes, blocks: int) -> None:
        """An asynchronous load will bring `blocks` full-attention blocks ending at `end_hash` into this L1."""
        if not self._settings.demote or getattr(self._worker, "endpoint_publisher", None) is None:
            return
        with self._lock:
            if len(self._promotions) >= PROMOTIONS_CAP:
                self._promotions.clear()
            self._promotions[request_id] = (end_hash, int(blocks))

    # ---- loader side (loader threads) ----

    def on_load_landed(self, transfers: RequestTransfers, landed: bool) -> None:
        """A noted load ended: if it landed every full-attention block of the end, have the evictor demote it."""
        with self._lock:
            promotion = self._promotions.pop(transfers.request_id, None)
        if promotion is None or not landed:
            return
        end_hash, blocks = promotion
        for group in self.fa_groups:
            pages = [page for page in transfers.pages if page.layer_group_id == group]
            if len(pages) != blocks or not pages or pages[-1].block_hash != end_hash:
                with self._lock:
                    self._stats.demotes_partial += 1
                return
        publisher = getattr(self._worker, "endpoint_publisher", None)
        demote = getattr(publisher, "demote", None)
        if demote is None:
            return
        try:
            demote(end_hash, blocks)
        except Exception as exc:  # noqa: BLE001 - the evictor is advisory; a load must not fail on it
            logger.warning(f"mooncake-store: demote publish failed: {type(exc).__name__}: {exc}")
            return
        with self._lock:
            self._stats.demotes += 1

    # ---- save side (save threads) ----

    def _on_put(
        self, landed: bool, written: int, present: int, written_bytes: int, pages: int
    ) -> None:
        with self._lock:
            puts = self._stats.puts
            puts["items"] += 1
            puts["written"] += written
            puts["present"] += present
            puts["failed"] += pages - written - present if landed else pages

    # ---- the executor hook ----

    def presave(self, kv_cache_manager, current_stream=None, execution_stream=None) -> None:
        """Once per executor iteration, before scheduling allocates: pre-save the coldest blocks (executor thread)."""
        began = time.perf_counter()
        if not self.engaged and not self._bind(kv_cache_manager):
            return
        try:
            self._step([s for s in (current_stream, execution_stream) if s is not None])
            self._errors = 0
        except Exception as exc:  # noqa: BLE001 - a pre-save is an optimisation; the forward must go on
            self._errors += 1
            logger.error(
                f"mooncake-store rank {self._rank} L1-exclusive pre-save failed ({self._errors} in a row): "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )
            if self._errors >= MAX_ERRORS:
                self._disable(f"{self._errors} pre-save failures in a row")
                return
        stats = self._stats
        stats.iters += 1
        stats.host_ms.append(1e3 * (time.perf_counter() - began))
        if time.monotonic() - stats.since >= LOAD_STATS_INTERVAL:
            self.mirror.expire_holds(HOLD_TTL_S)
            logger.info(f"mooncake-store rank {self._rank} L1-exclusive: {self.report()}")

    def _step(self, fence: Sequence) -> None:
        self.iteration += 1
        iteration = self.iteration
        self._ready[iteration] = self._ops.mark(fence)
        while len(self._ready) > READY_EVENTS:
            self._ready.popitem(last=False)
        self.mirror.apply(self._sink.drain_iteration_events(), iteration)
        ring = self._worker._snapshot_ring
        budget = min(
            self._settings.iter_bytes, ring.largest() - int(ring.capacity * RING_RESERVE_FRACTION)
        )
        if budget < self.block_bytes:
            self._stats.ring_short += 1
            return
        picked = self.mirror.select(self._settings.window_bytes, budget, iteration)
        if picked:
            self._presave(picked, iteration, fence)

    def _ready_event(self, iteration: int):
        """The first retained iteration-start event at or after `iteration` (the oldest one for an older block)."""
        event = None
        for at, candidate in self._ready.items():
            event = candidate
            if at >= iteration:
                break
        return event

    def _presave(self, picked: List[MirrorNode], iteration: int, fence: Sequence) -> None:
        slots: Dict[int, Tuple[int, ...]] = {}
        tried = set()
        matches = 0
        groups = len(self.fa_groups)
        for candidate in picked:
            if candidate.wire in tried:
                continue
            if matches + groups > self._settings.max_matches:
                break
            path = self.mirror.path(candidate)
            if not path:
                tried.add(candidate.wire)
                self.mirror.mark_skipped(candidate, "unreachable", iteration)
                continue
            tokens = b"".join(node.tokens for node in path)
            results = [self._matcher(tokens, group) for group in self.fa_groups]
            matches += groups
            on_path = {node.wire for node in path}
            for node in picked:
                if node.wire in tried or node.wire not in on_path:
                    continue
                tried.add(node.wire)
                verdict, node_slots = self._verify(node, results)
                if verdict is None:
                    slots[node.wire] = node_slots
                else:
                    self.mirror.mark_skipped(node, verdict, iteration)
        self._stats.matches += matches
        ready = [node for node in picked if node.wire in slots]
        if ready:
            self._queue_copy(ready, slots, fence)

    def _verify(self, node: MirrorNode, results) -> Tuple[Optional[str], Optional[Tuple[int, ...]]]:
        """The block's page per full-attention group, or why the match cannot vouch for it."""
        depth, tpb = node.depth, self.tokens_per_block
        found = []
        for index, (group, (num_tokens, pages)) in enumerate(zip(self.fa_groups, results)):
            if num_tokens < (depth + 1) * tpb or depth >= len(pages) or pages[depth] is None:
                return "unreachable", None
            slot, tokens_in_block = pages[depth]
            if tokens_in_block != tpb:
                return "partial", None
            if not 0 <= slot < self._num_slots[group]:
                return "stale", None
            if node.expected is not None and (
                index >= len(node.expected) or node.expected[index] != slot
            ):
                return "stale", None
            found.append(int(slot))
        return None, tuple(found)

    def _queue_copy(
        self, nodes: List[MirrorNode], slots: Dict[int, Tuple[int, ...]], fence: Sequence
    ) -> None:
        """Copy `nodes`' pages into the ring and queue their put on the save threads, as copy-on-save does."""
        worker = self._worker
        transfers = RequestTransfers(
            PRESAVE_REQUEST_ID,
            [
                PageTransfer(node.conn, group, slot)
                for node in nodes
                for group, slot in zip(self.fa_groups, slots[node.wire])
            ],
        )
        keys, addresses, sizes, _ = worker._resolve([transfers])
        totals = [sum(page_sizes) for page_sizes in sizes]
        need = sum(totals)
        ring = worker._snapshot_ring
        offset = ring.take(need)
        if offset is None:
            self._stats.ring_full += 1
            return
        queued = False
        try:
            base = ring.address(offset)
            dsts: List[int] = []
            srcs: List[int] = []
            lens: List[int] = []
            slot_addresses: List[int] = []
            position = 0
            for page_addresses, page_sizes in zip(addresses, sizes):
                slot_addresses.append(base + position)
                for address, size in zip(page_addresses, page_sizes):
                    dsts.append(base + position)
                    srcs.append(int(address))
                    lens.append(int(size))
                    position += int(size)
            meta = worker._dg2_meta([transfers]) if worker._dg2 is not None else None
            snapshot = _Snapshot(offset, keys, slot_addresses, totals, meta)
            pages = len(keys)
            snapshot.on_put = lambda landed, written, present, nbytes: self._on_put(
                landed, written, present, nbytes, pages
            )
            picked = (
                [i for i in range(len(keys)) if worker._dg2_selected(meta[i][1], keys[i])]
                if meta
                else []
            )

            def before_fn():
                for i in picked:
                    snapshot.before[i] = worker._device_copy(addresses[i], sizes[i])

            def after_fn():
                for i in picked:
                    snapshot.after[i] = worker._device_copy(addresses[i], sizes[i])

            # Recorded for the alias diagnostic while the pages are read; released once the copy is ordered.
            worker._claim([transfers], "presave")
            try:
                done = self._ops.copy(
                    dsts,
                    srcs,
                    lens,
                    after=self._ready_event(max(node.ready_iter for node in nodes)),
                    fence=fence,
                    before_fn=before_fn if picked else None,
                    after_fn=after_fn if picked else None,
                )
            finally:
                worker._release([transfers], "presave")
            worker._save_queue.put((done, [transfers], time.monotonic(), None, snapshot))
            queued = True
        finally:
            if not queued:
                ring.give_back(offset)
        self.mirror.mark_saved(nodes)
        self._stats.queued_blocks += len(nodes)
        self._stats.queued_bytes += need

    # ---- report ----

    def report(self) -> str:
        """The interval's line (and start the next interval)."""
        now = time.monotonic()
        stats, mirror = self._stats, self.mirror
        elapsed = max(1e-9, now - stats.since)
        counts = dict(mirror.counts)
        d = {key: value - self._reported_counts.get(key, 0) for key, value in counts.items()}
        self._reported_counts = counts
        with self._lock:
            puts = dict(stats.puts)
            demotes, demotes_partial = stats.demotes, stats.demotes_partial
            stats.demotes = stats.demotes_partial = 0
        p = {key: value - self._reported_puts.get(key, 0) for key, value in puts.items()}
        self._reported_puts = puts
        gib = float(1 << 30)
        block_gib = self.block_bytes / gib
        leaving = d["lost"] + d["removed_presaved"]
        host = sorted(stats.host_ms)
        host_part = (
            f"{sum(host) / len(host):.2f} ms/iter mean, p90 {host[int(0.9 * (len(host) - 1))]:.2f}, max {host[-1]:.2f}"
            if host
            else "n/a"
        )
        copy_ms, copies = self._ops.take_copy_ms() if self._ops is not None else (0.0, 0)
        sink_stats = getattr(self._sink, "stats", None)
        dropped = getattr(sink_stats, "dropped_events", 0) if sink_stats is not None else 0
        line = (
            f"mirror {mirror.tracked} blocks ({mirror.tracked * block_gib:.1f} GiB: cold saved "
            f"{len(mirror.cold_saved)}, lru {len(mirror.lru)}, held {mirror.held}), untracked {mirror.untracked}; "
            f"window {self._settings.window_bytes / gib:.1f} GiB; presaved {stats.queued_blocks} blocks "
            f"({stats.queued_bytes / gib:.2f} GiB, {stats.queued_bytes / gib / elapsed:.3f} GiB/s) in {elapsed:.0f}s; "
            f"puts written {p['written']} present {p['present']} failed {p['failed']}; "
            f"L1 removals {d['removed']}: presaved {d['removed_presaved']}, lost {d['lost']} "
            f"({d['lost'] * block_gib:.2f} GiB, f {100.0 * d['lost'] / max(1, leaving):.2f} %: never tried "
            f"{d['lost_never_tried']}, unreachable {d['lost_unreachable']}, partial {d['lost_partial']}, stale "
            f"{d['lost_stale']}), held {d['removed_held']}, untracked {d['removed_untracked']}, unknown "
            f"{d['removed_unknown']}; skipped unreachable {d['skip_unreachable']} partial {d['skip_partial']} stale "
            f"{d['skip_stale']}; ring short {stats.ring_short} iters, ring full {stats.ring_full}; host {host_part} "
            f"over {stats.iters} iters, {stats.matches} slot lookups; copy {copy_ms:.1f} GPU ms over {copies}; "
            f"events stored {d['stored']} (untracked {d['stored_untracked']}, restored {d['restored']}), sink "
            f"dropped {dropped} (cumulative), overflow {d['overflow']}, holds expired {d['holds_expired']}, trust "
            f"expired {d['trust_expired']}; demotes {demotes} (partial {demotes_partial})"
        )
        stats.reset(now)
        return line
