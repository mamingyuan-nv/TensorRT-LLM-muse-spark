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
"""Gen relay: the prompt KV a generation server holds for a decoding request counts as pool capacity.

TRTLLM_MOONCAKE_STORE_GEN_RELAY=1 on both roles (default off: nothing changes).

While a request decodes, its prompt KV is in the generation rank's HBM and, with write-through, also in the Mooncake
pool. The pool copy is only needed again when the conversation's next turn arrives, after the decode. So:

1. Lease (context rank, scheduler.py / eviction.EndpointPublisher). A context-only request's endpoint message carries
   "lease": {"id": its disaggregated request id, "from": the first leasable block}. Blocks below
   TRTLLM_MOONCAKE_STORE_GEN_RELAY_FLOOR_TOKENS (16k tokens by default) are never leased: they are the prefixes other
   conversations and sub-agents read (S1: 0.10 % of requests hit a leased block with it, 0.18 % without).
2. Lease-aware eviction (pool evictor, eviction.LeaseBook). Under pressure, the session-unique full-attention blocks of
   live leases go first, oldest lease first, within an optional budget. Below the watermark nothing goes, so the
   relay traffic follows eviction pressure.
3. Relay (generation rank, this module). When a leased request finishes, the executor hands it to `GenRelay.take`
   instead of freeing its pages. The relay thread asks the evictor which blocks went (`release`; the lease stops
   being evictable there), checks every one against its own hash chain of the request's tokens, copies exactly those
   pages into a pinned ring (cudaMemcpyBatchAsync on its own stream), and only then lets the executor free the pages
   (`release_ready`). Put threads write the ring to the pool and report `landed` (with the blocks that failed).

Never wrong bytes: a page is put under the key of the chain hash this rank computed from the request's own tokens,
under the namespace this rank derives from its own layout (checked equal to the evictor's), and its pages stay owned
by the request until the copy has completed. Any doubt (hash or namespace mismatch, a page that is not there, an
answer that does not come in time, a full ring past the hold bound) drops the relay: the blocks stay out of the pool
and the evictor orders the end first (a recompute later, never a wrong page).

Executor cost: `take` (once per finishing request: eligibility, the full-attention page list of [floor, end), a
queue put) and `release_ready` (once per iteration: a deque check). Both are timed and reported every 30 s, with
the hold time, the ask round trip, the copy and put rates.
"""

import dataclasses
import itertools
import json
import os
import queue
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from tensorrt_llm.logger import logger

from .keys import HASH_DIGEST_BYTES, _digest

__all__ = [
    "GEN_RELAY_ENV",
    "GenRelay",
    "RelaySettings",
    "gen_relay_enabled",
    "lease_floor_blocks",
]

#: 1 on context ranks: leases ride on their endpoint messages; 1 on generation ranks: finished requests are relayed.
GEN_RELAY_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY"
#: Tokens at the start of every prompt that are never leased (rounded down to whole blocks).
FLOOR_TOKENS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_FLOOR_TOKENS"
DEFAULT_FLOOR_TOKENS = 16384
#: Generation ranks: the evictor's relay socket (host:port, file:<path> as --relay-address-file writes it, env:<NAME>).
EVICTOR_ADDRESS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_EVICTOR"
#: Generation ranks: pinned ring the relayed pages are copied into, GiB per rank.
RING_GIB_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_RING_GIB"
DEFAULT_RING_GIB = 8.0
#: Milliseconds the relay thread waits for the evictor's answer to a release.
ASK_TIMEOUT_MS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_ASK_TIMEOUT_MS"
DEFAULT_ASK_TIMEOUT_MS = 1000.0
#: Milliseconds a finished request's pages are held at most (from `take`); what is not copied by then is dropped.
HOLD_MAX_MS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_HOLD_MAX_MS"
DEFAULT_HOLD_MAX_MS = 3000.0
#: Pages per store put call, and put threads.
PUT_BATCH_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_PUT_BATCH"
DEFAULT_PUT_BATCH = 256
PUT_THREADS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_PUT_THREADS"
DEFAULT_PUT_THREADS = 2
#: Blocks hashed between two GIL hand-offs while the relay thread checks a request's chain.
HASH_SLICE_BLOCKS = 256
STATS_PERIOD_S = 30.0
#: The relay's Mooncake client lends nothing; its own transfer buffer is a token (the ring is registered separately).
RELAY_LOCAL_BUFFER = 16 << 20

#: Same tag as eviction.RELAY_MAGIC (kept here so this module imports nothing heavy).
RELAY_MAGIC = b"mooncake-store-relay/1"


def gen_relay_enabled() -> bool:
    return os.environ.get(GEN_RELAY_ENV, "0") == "1"


def lease_floor_blocks(tokens_per_block: int) -> int:
    """The first leasable block of every prompt."""
    tokens = int(os.environ.get(FLOOR_TOKENS_ENV, DEFAULT_FLOOR_TOKENS))
    if tokens < 0:
        raise ValueError(f"{FLOOR_TOKENS_ENV} must be >= 0, got {tokens}")
    return tokens // int(tokens_per_block)


@dataclass(frozen=True)
class RelaySettings:
    floor_tokens: int = DEFAULT_FLOOR_TOKENS
    ring_bytes: int = int(DEFAULT_RING_GIB * (1 << 30))
    ask_timeout_s: float = DEFAULT_ASK_TIMEOUT_MS / 1e3
    hold_max_s: float = DEFAULT_HOLD_MAX_MS / 1e3
    put_batch: int = DEFAULT_PUT_BATCH
    put_threads: int = DEFAULT_PUT_THREADS

    @staticmethod
    def from_env() -> "RelaySettings":
        settings = RelaySettings(
            floor_tokens=int(os.environ.get(FLOOR_TOKENS_ENV, DEFAULT_FLOOR_TOKENS)),
            ring_bytes=int(float(os.environ.get(RING_GIB_ENV, DEFAULT_RING_GIB)) * (1 << 30)),
            ask_timeout_s=float(os.environ.get(ASK_TIMEOUT_MS_ENV, DEFAULT_ASK_TIMEOUT_MS)) / 1e3,
            hold_max_s=float(os.environ.get(HOLD_MAX_MS_ENV, DEFAULT_HOLD_MAX_MS)) / 1e3,
            put_batch=int(os.environ.get(PUT_BATCH_ENV, DEFAULT_PUT_BATCH)),
            put_threads=int(os.environ.get(PUT_THREADS_ENV, DEFAULT_PUT_THREADS)),
        )
        if (settings.floor_tokens < 0 or settings.ring_bytes <= 0 or settings.ask_timeout_s <= 0
                or settings.hold_max_s <= 0 or settings.put_batch <= 0 or settings.put_threads <= 0):
            raise ValueError(f"bad gen relay settings: {settings}")
        return settings


# ---------------------------------------------------------------------------------------------------------------
# protocol (generation rank <-> evictor), frames of a DEALER socket: [b"", RELAY_MAGIC, JSON header]


def release_frames(lease_id: int, gen_blocks: int, rank: int, seq: int) -> List[bytes]:
    header = {"op": "release", "id": int(lease_id), "blocks": int(gen_blocks), "rank": int(rank), "seq": int(seq)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def landed_frames(lease_id: int, failed: Sequence[int], rank: int) -> List[bytes]:
    header = {"op": "landed", "id": int(lease_id), "failed": [int(b) for b in failed], "rank": int(rank)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def drop_frames(lease_id: int, rank: int) -> List[bytes]:
    header = {"op": "drop", "id": int(lease_id), "rank": int(rank)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def parse_reply(frames: Sequence[bytes]) -> Optional[Tuple[dict, List[bytes]]]:
    """(header, the named blocks' chain hashes) of a release reply [b"", RELAY_MAGIC, header, blob], or None."""
    if len(frames) < 3 or frames[0] != b"" or frames[1] != RELAY_MAGIC:
        return None
    try:
        header = json.loads(frames[2])
    except ValueError:
        return None
    blob = frames[3] if len(frames) > 3 else b""
    if len(blob) % HASH_DIGEST_BYTES:
        return None
    hashes = [bytes(blob[i:i + HASH_DIGEST_BYTES]) for i in range(0, len(blob), HASH_DIGEST_BYTES)]
    if header.get("status") == "relay" and len(hashes) != len(header.get("blocks", ())):
        return None
    return header, hashes


class EvictorLink:
    """One thread's DEALER socket to the evictor's relay ROUTER. Not thread-safe: one per thread."""

    def __init__(self, address: str):
        import zmq

        self._zmq = zmq
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.DEALER)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SNDHWM, 0)
        self._socket.connect(f"tcp://{address}")
        self._poller = zmq.Poller()
        self._poller.register(self._socket, zmq.POLLIN)
        self._seq = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def request(self, frames: List[bytes], seq: int, timeout_s: float) -> Optional[Tuple[dict, List[bytes]]]:
        """Send and wait for the reply carrying `seq` (stale replies of timed-out requests are skipped)."""
        self._socket.send_multipart(frames)
        deadline = time.monotonic() + timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not self._poller.poll(max(1, int(left * 1e3))):
                return None
            reply = parse_reply(self._socket.recv_multipart())
            if reply is not None and reply[0].get("seq") == seq:
                return reply

    def send(self, frames: List[bytes]) -> None:
        self._socket.send_multipart(frames)

    def close(self) -> None:
        self._socket.close(linger=0)


# ---------------------------------------------------------------------------------------------------------------
# the relay


@dataclass
class RelayJob:
    """One finished request whose pages the relay holds."""

    lease_id: int
    request: object
    #: Full prompt blocks the request holds, and the first block whose pages were captured ([floor, prompt_blocks)).
    prompt_blocks: int
    floor: int
    #: Full-attention layer group -> page slot of each block in [floor, prompt_blocks).
    pages: Dict[int, List[int]]
    taken: float
    deadline: float
    state: str = "queued"
    blocks: List[int] = field(default_factory=list)
    #: Chain hash of every block that passed the check (what its key names).
    hashes: Dict[int, bytes] = field(default_factory=dict)
    failed: List[int] = field(default_factory=list)
    #: Blocks handed to the put threads (a failure after that is theirs to report).
    queued: Set[int] = field(default_factory=set)
    chunks_out: int = 0
    copied: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class _Stats:
    """Counters and timings for the 30-s line (each field written by one thread)."""

    def __init__(self):
        self.reset(time.monotonic())

    def reset(self, now: float) -> None:
        self.since = now
        self.counts: Dict[str, int] = {}
        self.take_us: List[float] = []
        self.poll_us: List[float] = []
        self.hold_ms: List[float] = []
        self.ask_ms: List[float] = []
        self.hash_ms: List[float] = []
        self.copy_bytes = 0
        self.copy_s = 0.0
        self.put_bytes = 0
        self.put_s = 0.0

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


def _q(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * (len(ordered) - 1) + 0.5))]


def chain_hashes(tokens: Sequence[int], tokens_per_block: int, seed: bytes, blocks: int,
                 yield_every: int = HASH_SLICE_BLOCKS) -> List[bytes]:
    """`BlockHashChain(tokens_per_block, scope).extend(tokens).hashes[:blocks]`, computed slice by slice with a GIL
    hand-off between slices, so a long prompt never holds the executor thread off for long."""
    out: List[bytes] = []
    parent = seed
    step = 8 * tokens_per_block
    blocks = min(int(blocks), len(tokens) // tokens_per_block)
    for first in range(0, blocks, yield_every):
        last = min(blocks, first + yield_every)
        packed = struct.pack(f"<{(last - first) * tokens_per_block}q",
                             *tokens[first * tokens_per_block:last * tokens_per_block])
        for offset in range(0, len(packed), step):
            parent = _digest(parent, packed[offset:offset + step])
            out.append(parent)
        time.sleep(0)
    return out


class GenRelay:
    """See the module doc. Executor-thread API: `take`, `release_ready`, `close`; the rest runs on its threads.

    Args:
        addressing: `PageAddressing` of this rank's KV cache layout (page slot -> device byte ranges).
        fa_groups: Full-attention layer groups (the ones the evictor leases).
        prefixes: This rank's key namespace prefix per full-attention group (must equal the evictor's).
        store: Mooncake store handle (`batch_put_from_multi_buffers`, `batch_is_exist`).
        ring: `HostSnapshotRing` registered with `store`.
        link_factory: () -> EvictorLink-like (`next_seq`, `request`, `send`, `close`), one per thread.
        copier: (dsts, srcs, sizes) -> handle with `synchronize()`; device to pinned host, in order.
        scope_seed: request -> hash-chain seed of its reuse scope, or None when its pages have no key.
    """

    def __init__(self, *, addressing, fa_groups: Sequence[int], prefixes: Dict[int, str], store, ring,
                 link_factory: Callable[[], object], copier: Callable, scope_seed: Callable[[object], Optional[bytes]],
                 tokens_per_block: int, settings: RelaySettings, rank: int = 0,
                 thread_init: Optional[Callable[[], None]] = None, clock: Callable[[], float] = time.monotonic,
                 start: bool = True):
        self._addressing = addressing
        self._fa_groups = tuple(int(g) for g in fa_groups)
        if not self._fa_groups:
            raise ValueError("gen relay: the layout has no full-attention layer group")
        self._prefixes = {int(g): p for g, p in prefixes.items()}
        self._bytes = {g: int(addressing.bytes_per_page(g)) for g in self._fa_groups}
        self._block_bytes = sum(self._bytes.values())
        self._store = store
        self._ring = ring
        self._link_factory = link_factory
        self._copier = copier
        self._scope_seed = scope_seed
        self._tpb = int(tokens_per_block)
        self._settings = settings
        self._floor = settings.floor_tokens // self._tpb
        self._rank = int(rank)
        self._thread_init = thread_init
        self._clock = clock
        # Executor thread only.
        self._held: Dict[int, RelayJob] = {}
        self._released: Set[int] = set()
        # Relay thread -> executor thread.
        self._ready: Deque[RelayJob] = deque()
        self._jobs: "queue.Queue[Optional[RelayJob]]" = queue.Queue()
        self._puts: "queue.Queue[Optional[Tuple[RelayJob, List[int], int]]]" = queue.Queue()
        self._chunk_blocks = max(1, min(int(ring.capacity) // 4, 1 << 30) // self._block_bytes)
        self._disabled: Optional[str] = None
        self._stats = _Stats()
        self._stats_lock = threading.Lock()
        self._last_watch = clock()
        self._threads: List[threading.Thread] = []
        self._stop = False
        if start:
            self.start()

    # ---- life cycle ----

    def start(self) -> None:
        relay = threading.Thread(target=self._relay_loop, name=f"gen-relay-{self._rank}", daemon=True)
        relay.start()
        self._threads.append(relay)
        for index in range(self._settings.put_threads):
            thread = threading.Thread(target=self._put_loop, name=f"gen-relay-put-{self._rank}-{index}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def close(self) -> None:
        self._stop = True
        self._jobs.put(None)
        for _ in range(self._settings.put_threads):
            self._puts.put(None)
        for thread in self._threads:
            thread.join(timeout=10.0)

    # ---- executor thread ----

    def _count(self, key: str, n: int = 1) -> None:
        with self._stats_lock:
            self._stats.count(key, n)

    def take(self, request, kv_cache_manager) -> bool:
        """Hold a finished generation request's pages for the relay. False: free them as usual (and, for a request
        whose lease cannot be relayed, the evictor is told so)."""
        started = time.perf_counter()
        try:
            return self._take(request, kv_cache_manager)
        finally:
            took = (time.perf_counter() - started) * 1e6
            with self._stats_lock:
                self._stats.take_us.append(took)

    def _take(self, request, kv_cache_manager) -> bool:
        request_id = int(request.py_request_id)
        if request_id in self._released:
            self._released.discard(request_id)
            return False
        if request_id in self._held:
            return True
        if getattr(request, "is_attention_dp_dummy", False) or getattr(request, "is_dummy_request", False):
            return False
        if not getattr(request, "is_generation_only_request", False):
            return False
        prompt_blocks = int(getattr(request, "py_prompt_len", 0)) // self._tpb
        if prompt_blocks <= self._floor:
            return False  # nothing leasable: no context rank leased it
        if self._disabled is not None:
            self._send_drop(request_id)
            return False
        if (getattr(request, "py_kv_transfer_timed_out", False)
                or getattr(request, "is_disagg_generation_transmission_in_progress", False)
                or int(getattr(request, "py_decoding_iter", 0) or 0) < 1):
            # Its prompt KV may never have fully arrived: nothing it holds may go to the pool.
            self._count("not_received")
            self._send_drop(request_id)
            return False
        pages = self._fa_pages(kv_cache_manager, request, prompt_blocks)
        if pages is None:
            self._count("no_pages")
            self._send_drop(request_id)
            return False
        now = self._clock()
        job = RelayJob(request_id, request, prompt_blocks, self._floor, pages, now, now + self._settings.hold_max_s)
        self._held[request_id] = job
        self._jobs.put(job)
        self._count("taken")
        return True

    def _fa_pages(self, kv_cache_manager, request, prompt_blocks: int) -> Optional[Dict[int, List[int]]]:
        """Page slot per block of [floor, prompt_blocks) in each full-attention group, or None if one is missing."""
        kv_cache_map = getattr(kv_cache_manager, "kv_cache_map", None)
        kv_cache = kv_cache_map.get(request.py_request_id) if kv_cache_map is not None else None
        by_group = None
        if kv_cache is None:
            by_group = kv_cache_manager.get_page_indices_by_layer_group(request)
        out: Dict[int, List[int]] = {}
        for group in self._fa_groups:
            if kv_cache is not None:
                indices = kv_cache.get_aggregated_page_indices(group, valid_only=False)
            else:
                indices = by_group[group] if group < len(by_group) else []
            pages = list(itertools.islice(indices, self._floor, prompt_blocks))
            if len(pages) != prompt_blocks - self._floor or min(pages) < 0:
                return None
            out[group] = pages
        return out

    def _send_drop(self, lease_id: int) -> None:
        # From the executor thread through the relay thread's socket: queue a job-less message.
        self._jobs.put(RelayJob(lease_id, None, 0, 0, {}, 0.0, 0.0, state="drop"))

    def release_ready(self) -> List[object]:
        """Requests whose pages the relay no longer needs (call once per iteration; terminate each one: `take` will
        decline it)."""
        started = time.perf_counter()
        out = []
        while self._ready:
            job = self._ready.popleft()
            if self._held.pop(job.lease_id, None) is None:
                continue
            self._released.add(job.lease_id)
            out.append(job.request)
            with self._stats_lock:
                self._stats.hold_ms.append((self._clock() - job.taken) * 1e3)
        now = self._clock()
        if now - self._last_watch >= 0.1:
            self._last_watch = now
            self._watch(now)
        with self._stats_lock:
            self._stats.poll_us.append((time.perf_counter() - started) * 1e6)
            due = now - self._stats.since >= STATS_PERIOD_S
        if due:
            self._report(now)
        return out

    def _watch(self, now: float) -> None:
        """A job the relay thread never started (it died, or is stuck) is let go after its hold bound plus a grace;
        a job whose copy was enqueued is never let go before the copy completed."""
        grace = self._settings.ask_timeout_s
        for job in list(self._held.values()):
            if now > job.deadline + grace and job.state in ("queued", "asking", "hashing"):
                with job.lock:
                    if job.state in ("queued", "asking", "hashing"):
                        job.state = "abandoned"
                        self._ready.append(job)
                        self._count("abandoned")

    def held(self) -> int:
        return len(self._held)

    def holds_pages(self) -> bool:
        """Whether some finished request's pages are held (they come back within the hold bound by themselves)."""
        return bool(self._held)

    def _report(self, now: float) -> None:
        with self._stats_lock:
            s, self._stats = self._stats, _Stats()
        elapsed = max(1e-6, now - s.since)
        counts = " ".join(f"{k} {v}" for k, v in sorted(s.counts.items()))
        logger.warning(
            f"gen relay rank {self._rank}: {counts or 'idle'} in {elapsed:.0f}s; executor host time: take "
            f"{sum(s.take_us) / max(1, len(s.take_us)):.0f} us mean / {max(s.take_us, default=0):.0f} max "
            f"({len(s.take_us)} calls), per-iteration poll {sum(s.poll_us) / max(1, len(s.poll_us)):.1f} us mean / "
            f"{max(s.poll_us, default=0):.0f} max ({len(s.poll_us)} iterations); hold p50 {_q(s.hold_ms, .5):.1f} p99 "
            f"{_q(s.hold_ms, .99):.1f} max {max(s.hold_ms, default=0):.1f} ms; ask p50 {_q(s.ask_ms, .5):.1f} p99 "
            f"{_q(s.ask_ms, .99):.1f} ms; hash p50 {_q(s.hash_ms, .5):.1f} ms; copy "
            f"{s.copy_bytes / (1 << 30):.2f} GiB at {s.copy_bytes / max(1e-9, s.copy_s) / 1e9:.1f} GB/s; put "
            f"{s.put_bytes / (1 << 30):.2f} GiB ({s.put_bytes / elapsed / (1 << 30):.2f} GiB/s, "
            f"{s.put_bytes / max(1e-9, s.put_s) / 1e9:.1f} GB/s per call); held now {len(self._held)}; ring peak "
            f"{self._ring.take_peak() / (1 << 30):.2f} of {self._ring.capacity / (1 << 30):.2f} GiB"
            + (f"; DISABLED: {self._disabled}" if self._disabled else "")
        )

    # ---- relay thread ----

    def _relay_loop(self) -> None:
        if self._thread_init is not None:
            self._thread_init()
        link = self._link_factory()
        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    return
                try:
                    if job.state == "drop":
                        link.send(drop_frames(job.lease_id, self._rank))
                        continue
                    self._relay(job, link)
                except Exception as exc:  # noqa: BLE001 - a relay must never take the server down
                    self._count("errors")
                    logger.warning(f"gen relay rank {self._rank}: lease {job.lease_id} failed: "
                                   f"{type(exc).__name__}: {exc}")
                    if job.state == "drop":
                        continue
                    with job.lock:
                        job.failed.extend(b for b in job.blocks if b not in job.queued)
                    if self._finish_copy(job, give_up=True):
                        # Nothing is with the put threads: nobody else will report this lease. A lease the evictor
                        # already moved to relaying gets its landing (with the failures), any other one a drop.
                        try:
                            if job.blocks:
                                self._send_landed(job, link)
                            else:
                                link.send(drop_frames(job.lease_id, self._rank))
                        except Exception:  # noqa: BLE001
                            pass
        finally:
            link.close()

    def _let_go(self, job: RelayJob, state: str) -> None:
        """Hand the pages back (nothing copied, nothing in flight)."""
        with job.lock:
            if job.state == "abandoned":
                return
            job.state = state
            self._ready.append(job)

    def _relay(self, job: RelayJob, link) -> None:
        if self._clock() > job.deadline:
            self._count("late_start")
            self._let_go(job, "late")
            link.send(drop_frames(job.lease_id, self._rank))
            return
        with job.lock:
            if job.state == "abandoned":
                link.send(drop_frames(job.lease_id, self._rank))
                return
            job.state = "asking"
        seq = link.next_seq()
        asked = time.perf_counter()
        reply = link.request(release_frames(job.lease_id, job.prompt_blocks, self._rank, seq), seq,
                             self._settings.ask_timeout_s)
        with self._stats_lock:
            self._stats.ask_ms.append((time.perf_counter() - asked) * 1e3)
        if reply is None:
            self._count("ask_timeout")
            self._let_go(job, "ask_timeout")
            # The evictor may have closed the lease after all: it then marks the end, rather than wait for a landing.
            link.send(drop_frames(job.lease_id, self._rank))
            return
        header, hashes = reply
        status = header.get("status")
        if status != "relay":
            self._count(f"release_{status}")
            self._let_go(job, str(status))
            return
        problem = self._check_format(header)
        if problem is not None:
            self._disabled = problem
            logger.error(f"gen relay rank {self._rank} disabled: {problem}")
            self._let_go(job, "format")
            link.send(drop_frames(job.lease_id, self._rank))
            return
        blocks = [int(b) for b in header["blocks"]]
        with job.lock:
            if job.state == "abandoned":
                link.send(drop_frames(job.lease_id, self._rank))
                return
            job.state = "hashing"
        hashed = time.perf_counter()
        own = self._own_hashes(job, max(blocks) + 1)
        with self._stats_lock:
            self._stats.hash_ms.append((time.perf_counter() - hashed) * 1e3)
        good, bad = [], []
        for block, block_hash in zip(blocks, hashes):
            if job.floor <= block < job.prompt_blocks and block < len(own) and own[block] == block_hash:
                good.append(block)
                job.hashes[block] = own[block]
            else:
                bad.append(block)
        if bad:
            # A mismatch means the evictor's lease names another prompt than this request's: put nothing of it.
            self._count("hash_mismatch_blocks", len(bad))
        job.blocks = blocks
        job.failed = list(bad)
        if not good:
            self._let_go(job, "nothing_to_copy")
            self._send_landed(job, link)
            return
        with job.lock:
            if job.state == "abandoned":
                link.send(drop_frames(job.lease_id, self._rank))
                return
            job.state = "copying"
        if self._copy_and_queue(job, good):
            self._send_landed(job, link)

    def _check_format(self, header: dict) -> Optional[str]:
        groups = [int(g) for g in header.get("groups", ())]
        if sorted(groups) != sorted(self._fa_groups):
            return f"the evictor leases groups {groups}, this rank's full-attention groups are {list(self._fa_groups)}"
        if int(header.get("tpb", self._tpb)) != self._tpb:
            return f"tokens per block {header.get('tpb')} at the evictor vs {self._tpb} here"
        for group in groups:
            theirs = header.get("ns", {}).get(str(group))
            if theirs != self._prefixes.get(group):
                return (f"key namespace of group {group} differs: evictor {theirs!r} vs this rank "
                        f"{self._prefixes.get(group)!r} (page format or model key differ between the roles)")
            if int(header.get("bpp", {}).get(str(group), -1)) != self._bytes[group]:
                return f"bytes per page of group {group} differ"
        return None

    def _own_hashes(self, job: RelayJob, blocks: int) -> List[bytes]:
        seed = self._scope_seed(job.request)
        if seed is None:
            return []
        tokens = job.request.get_tokens(0)
        return chain_hashes(tokens, self._tpb, seed, min(blocks, job.prompt_blocks))

    def _copy_and_queue(self, job: RelayJob, blocks: List[int]) -> bool:
        """Copy `blocks` chunk by chunk into the ring and queue each for the put threads, then let the pages go.
        True when nothing reached the put threads (the caller reports the landing)."""
        chunks = [blocks[i:i + self._chunk_blocks] for i in range(0, len(blocks), self._chunk_blocks)]
        for index, chunk in enumerate(chunks):
            size = len(chunk) * self._block_bytes
            offset = self._ring.take(size)
            while offset is None and self._clock() < job.deadline and not self._stop:
                time.sleep(0.002)
                offset = self._ring.take(size)
            if offset is None:
                # Past the hold bound with no room: what is not copied stays out of the pool.
                rest = [b for c in chunks[index:] for b in c]
                with job.lock:
                    job.failed.extend(rest)
                self._count("ring_full_blocks", len(rest))
                break
            base = self._ring.address(offset)
            dsts: List[int] = []
            srcs: List[int] = []
            sizes: List[int] = []
            position = base
            for block in chunk:
                for group in self._fa_groups:
                    addresses, lengths = self._addressing.buffers(group, job.pages[group][block - job.floor])
                    for address, length in zip(addresses, lengths):
                        dsts.append(position)
                        srcs.append(int(address))
                        sizes.append(int(length))
                        position += int(length)
            copy_started = time.perf_counter()
            try:
                self._copier(dsts, srcs, sizes).synchronize()
            except BaseException:
                # The copier completed or abandoned its stream before raising; the range holds nothing to put.
                self._ring.give_back(offset)
                raise
            with self._stats_lock:
                self._stats.copy_s += time.perf_counter() - copy_started
                self._stats.copy_bytes += size
            with job.lock:
                job.chunks_out += 1
                job.queued.update(chunk)
            self._puts.put((job, chunk, offset))
        return self._finish_copy(job)

    def _finish_copy(self, job: RelayJob, give_up: bool = False) -> bool:
        """Every copy of `job` completed (or none will be made): its pages may go. True when no chunk is with the put
        threads (then nobody else reports the landing)."""
        with job.lock:
            if job.copied:
                return False
            job.copied = True
            if job.state != "abandoned":
                job.state = "copied" if not give_up else "error"
                self._ready.append(job)
            return job.chunks_out == 0

    # ---- put threads ----

    def _put_loop(self) -> None:
        if self._thread_init is not None:
            self._thread_init()
        link = self._link_factory()
        try:
            while True:
                item = self._puts.get()
                if item is None:
                    return
                job, chunk, offset = item
                failed: List[int] = []
                try:
                    failed = self._put_chunk(job, chunk, offset)
                except Exception as exc:  # noqa: BLE001
                    failed = list(chunk)
                    self._count("put_errors")
                    logger.warning(f"gen relay rank {self._rank}: put of lease {job.lease_id} failed: "
                                   f"{type(exc).__name__}: {exc}")
                finally:
                    self._ring.give_back(offset)
                with job.lock:
                    job.failed.extend(failed)
                    job.chunks_out -= 1
                    done = job.copied and job.chunks_out == 0
                if done:
                    self._send_landed(job, link)
        finally:
            link.close()

    def _send_landed(self, job: RelayJob, link) -> None:
        link.send(landed_frames(job.lease_id, sorted(set(job.failed)), self._rank))
        self._count("landed")
        self._count("relayed_blocks", len(job.blocks) - len(set(job.failed)))
        if job.failed:
            self._count("failed_blocks", len(set(job.failed)))

    def _put_chunk(self, job: RelayJob, chunk: List[int], offset: int) -> List[int]:
        """Put one copied chunk (block-major, groups in order); the blocks that did not land."""
        keys: List[str] = []
        addresses: List[int] = []
        sizes: List[int] = []
        owners: List[int] = []
        position = self._ring.address(offset)
        for block in chunk:
            block_hash = job.hashes[block]
            for group in self._fa_groups:
                keys.append(f"{self._prefixes[group]}/{block_hash.hex()}")
                addresses.append(position)
                sizes.append(self._bytes[group])
                owners.append(block)
                position += self._bytes[group]
        failed: Set[int] = set()
        started = time.perf_counter()
        put_bytes = 0
        batch = self._settings.put_batch
        for first in range(0, len(keys), batch):
            batch_keys = keys[first:first + batch]
            results = self._store.batch_put_from_multi_buffers(
                batch_keys, [[a] for a in addresses[first:first + batch]], [[z] for z in sizes[first:first + batch]])
            bad = [i for i, rc in enumerate(results) if not isinstance(rc, int) or rc < 0]
            if len(results) < len(batch_keys):
                bad += list(range(len(results), len(batch_keys)))
            if bad:
                # A key a context rank wrote back meanwhile (a recompute) is refused as existing: that is a landing.
                again = self._store.batch_is_exist([batch_keys[i] for i in bad])
                bad = [i for i, status in zip(bad, again) if status != 1]
            for i in bad:
                failed.add(owners[first + i])
            put_bytes += sum(sizes[first:first + batch]) - sum(sizes[first + i] for i in bad)
        with self._stats_lock:
            self._stats.put_s += time.perf_counter() - started
            self._stats.put_bytes += put_bytes
        return sorted(failed)


# ---------------------------------------------------------------------------------------------------------------
# executor wiring


class _CudaCopier:
    """Device pages -> pinned ring on the relay thread's own stream; returns an event to wait on."""

    def __init__(self, device_index: Optional[int]):
        self._device_index = device_index
        self._stream = None

    def __call__(self, dsts: Sequence[int], srcs: Sequence[int], sizes: Sequence[int]):
        import torch

        from .staging import _DEVICE_TO_HOST, _memcpy_async, _memcpy_batch

        if self._stream is None:
            self._stream = torch.cuda.Stream(device=self._device_index)
        handle = int(self._stream.cuda_stream)
        try:
            if not _memcpy_batch(dsts, srcs, sizes, handle):
                for dst, src, size in zip(dsts, srcs, sizes):
                    _memcpy_async(dst, src, size, _DEVICE_TO_HOST, handle)
        except BaseException:
            # Whatever was enqueued completes before the caller gives the ring range back.
            self._stream.synchronize()
            raise
        event = torch.cuda.Event()
        event.record(self._stream)
        return event


def _scope_seed(request) -> Optional[bytes]:
    from .scheduler import _reuse_scope

    scope = _reuse_scope(request)
    return scope.seed() if scope is not None else None


def create_for_executor(executor) -> Optional[GenRelay]:
    """The relay of a generation executor (TRTLLM_MOONCAKE_STORE_GEN_RELAY=1), or None, with the reason logged, when
    this executor has nothing to relay (a context server: its connector saves) or cannot (no KVCM v2, no transceiver,
    no attention DP)."""
    if not gen_relay_enabled():
        return None
    rank = int(getattr(getattr(executor, "dist", None), "rank", 0) or 0)
    connector = getattr(executor, "kv_connector_manager", None)
    reason = None
    kv_cache_manager = getattr(executor, "kv_cache_manager", None)
    if connector is not None and not getattr(connector, "capacity_only", False):
        reason = "a KV connector that saves is attached (a context server: it sends leases, it does not relay)"
    elif getattr(executor, "kv_cache_transceiver", None) is None:
        reason = "no KV cache transceiver (not a disaggregated generation server)"
    elif kv_cache_manager is None or not hasattr(kv_cache_manager, "kv_cache_map"):
        reason = "the KV cache manager is not KVCacheManagerV2"
    elif not getattr(executor, "enable_attention_dp", False) and int(executor.dist.world_size) > 1:
        reason = "attention DP is off (pool keys are per shard then)"
    elif not os.environ.get(EVICTOR_ADDRESS_ENV, "").strip():
        reason = f"{EVICTOR_ADDRESS_ENV} is unset"
    if reason is not None:
        logger.warning(f"gen relay rank {rank}: off: {reason}")
        return None

    import torch

    from ..kv_cache_layout import build_kv_cache_layout_v2
    from .addressing import PageAddressing
    from .config import MooncakeStoreConnectorConfig, _resolve_indirect_address
    from .keys import KeyNamespace
    from .staging import HostSnapshotRing
    from .worker import _open_store, layout_digest

    settings = RelaySettings.from_env()
    llm_args = executor.llm_args
    layout = build_kv_cache_layout_v2(kv_cache_manager)
    addressing = PageAddressing(layout)
    fa_groups = [group.layer_group_id for group in layout.groups if group.window_size is None]
    config = MooncakeStoreConnectorConfig.resolve(llm_args)
    model_key = f"{config.resolve_model_key(llm_args.model)}~L{layout_digest(layout)}"
    prefixes = {
        group: KeyNamespace(
            namespace=config.namespace, model_key=model_key, rank=0, world_size=1, layer_group_id=group,
            tokens_per_block=addressing.tokens_per_block, bytes_per_page=addressing.bytes_per_page(group),
        ).prefix
        for group in fa_groups
    }
    store, _ = _open_store(dataclasses.replace(config, global_segment_size=0, local_buffer_size=RELAY_LOCAL_BUFFER))
    ring = HostSnapshotRing(capacity=settings.ring_bytes, store=store, label=f"gen-relay rank {rank}")
    address = _resolve_indirect_address(os.environ[EVICTOR_ADDRESS_ENV])
    device_index = torch.cuda.current_device() if torch.cuda.is_available() else None

    def thread_init() -> None:
        if device_index is not None:
            torch.cuda.set_device(device_index)

    relay = GenRelay(
        addressing=addressing, fa_groups=fa_groups, prefixes=prefixes, store=store, ring=ring,
        link_factory=lambda: EvictorLink(address), copier=_CudaCopier(device_index), scope_seed=_scope_seed,
        tokens_per_block=addressing.tokens_per_block, settings=settings, rank=rank, thread_init=thread_init,
    )
    logger.warning(
        f"gen relay rank {rank}: on: evictor {address}, floor {settings.floor_tokens} tokens "
        f"({settings.floor_tokens // addressing.tokens_per_block} blocks), groups {fa_groups} "
        f"({sum(addressing.bytes_per_page(g) for g in fa_groups)} B/block), ring "
        f"{settings.ring_bytes / (1 << 30):.1f} GiB, "
        f"ask timeout {settings.ask_timeout_s * 1e3:.0f} ms, hold max {settings.hold_max_s * 1e3:.0f} ms, keys "
        f"{prefixes[fa_groups[0]]}/..."
    )
    return relay
