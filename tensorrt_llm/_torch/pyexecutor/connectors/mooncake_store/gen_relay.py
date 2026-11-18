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

Executor cost, with nothing per block on the executor thread: `take` (once per finishing request: eligibility, one
numpy slice of the KV cache's zero-copy base page index view per full-attention group, a queue put) and
`release_ready` (once per iteration: a deque check). Both are timed and reported every 30 s, with the hold time, the
ask round trip, the copy and put rates. Block sets travel and are kept as [lo, hi) ranges (per request); the copy
plan is one numpy table per chunk and one cudaMemcpyBatchAsync; the per-page work the store API needs (key strings)
and the hash check (GIL handed off every 256 blocks) run on the relay and put threads.

Relay traffic is paced and yields to KV transfers (RelaySettings rate / burst / copy chunk / put batch / yield). The
relay is opportunistic capacity: it must never be what slows the context -> generation KV transfers. K4R c920
(job 1983972) ran it unpaced -- 1 GiB device -> host copies at ~190 GB/s and 256-page puts at ~35 GB/s per call on
every generation rank -- and the transfers' p99 went from 0.1-0.3 s (K4, no relay) to 10-150 s while the bounce
receive regions refused grants (JIT grant retries 3.2 M vs 38 k). Now the puts take their bytes from a token bucket
(long-run rate, burst allowance; the ring absorbs a burst of finished requests and drains at that rate), copy chunks
and put batches are small, and while this rank's KV receive path is under pressure (`busy`: its bounce receive region
refused a grant lately or is three quarters full) a copy chunk or put batch waits for it to clear, up to a bound. A
copy never waits past its hold deadline: what cannot be copied by then is not relayed (the pages go back on time).
"""

import dataclasses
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
#: Pages per store put call (64 = 64 MiB of 1 MiB full-attention pages: a put call never holds the rails for long),
#: and put threads.
PUT_BATCH_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_PUT_BATCH"
DEFAULT_PUT_BATCH = 64
PUT_THREADS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_PUT_THREADS"
DEFAULT_PUT_THREADS = 2
#: Relay pacing per generation rank: the long-run put rate in GiB/s (0: unpaced) and the burst the puts may send at
#: once after an idle spell. 4 GiB/s is above what a rank relays on average (K4R c920: 0.2-2 GiB/s per rank per
#: 30 s) and ~10x below the unpaced put calls (35-45 GB/s each, two threads). The device -> host copies have their
#: own rate, off by default: they free the generation pages, the ring absorbs the burst.
RATE_GIBPS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_RATE_GIBPS"
DEFAULT_RATE_GIBPS = 4.0
COPY_RATE_GIBPS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_COPY_RATE_GIBPS"
DEFAULT_COPY_RATE_GIBPS = 0.0
BURST_MIB_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_BURST_MIB"
DEFAULT_BURST_MIB = 256.0
#: Bytes per device -> host copy call (was min(ring / 4, 1 GiB)).
COPY_CHUNK_MIB_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_COPY_CHUNK_MIB"
DEFAULT_COPY_CHUNK_MIB = 256.0
#: Milliseconds a copy chunk or put batch waits at most while this rank's KV receive path is busy (0: never waits).
YIELD_MS_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY_YIELD_MS"
DEFAULT_YIELD_MS = 50.0
YIELD_POLL_S = 0.001
#: Seconds between two "alive" messages to the evictor (it grants leases only while a relay is alive).
HEARTBEAT_S = 5.0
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
    rate_bytes_per_s: float = DEFAULT_RATE_GIBPS * (1 << 30)
    copy_rate_bytes_per_s: float = DEFAULT_COPY_RATE_GIBPS * (1 << 30)
    burst_bytes: int = int(DEFAULT_BURST_MIB * (1 << 20))
    copy_chunk_bytes: int = int(DEFAULT_COPY_CHUNK_MIB * (1 << 20))
    yield_max_s: float = DEFAULT_YIELD_MS / 1e3

    @staticmethod
    def from_env() -> "RelaySettings":
        settings = RelaySettings(
            floor_tokens=int(os.environ.get(FLOOR_TOKENS_ENV, DEFAULT_FLOOR_TOKENS)),
            ring_bytes=int(float(os.environ.get(RING_GIB_ENV, DEFAULT_RING_GIB)) * (1 << 30)),
            ask_timeout_s=float(os.environ.get(ASK_TIMEOUT_MS_ENV, DEFAULT_ASK_TIMEOUT_MS)) / 1e3,
            hold_max_s=float(os.environ.get(HOLD_MAX_MS_ENV, DEFAULT_HOLD_MAX_MS)) / 1e3,
            put_batch=int(os.environ.get(PUT_BATCH_ENV, DEFAULT_PUT_BATCH)),
            put_threads=int(os.environ.get(PUT_THREADS_ENV, DEFAULT_PUT_THREADS)),
            rate_bytes_per_s=float(os.environ.get(RATE_GIBPS_ENV, DEFAULT_RATE_GIBPS)) * (1 << 30),
            copy_rate_bytes_per_s=float(os.environ.get(COPY_RATE_GIBPS_ENV, DEFAULT_COPY_RATE_GIBPS)) * (1 << 30),
            burst_bytes=int(float(os.environ.get(BURST_MIB_ENV, DEFAULT_BURST_MIB)) * (1 << 20)),
            copy_chunk_bytes=int(float(os.environ.get(COPY_CHUNK_MIB_ENV, DEFAULT_COPY_CHUNK_MIB)) * (1 << 20)),
            yield_max_s=float(os.environ.get(YIELD_MS_ENV, DEFAULT_YIELD_MS)) / 1e3,
        )
        settings.check()
        return settings

    def check(self) -> None:
        if (self.floor_tokens < 0 or self.ring_bytes <= 0 or self.ask_timeout_s <= 0 or self.hold_max_s <= 0
                or self.put_batch <= 0 or self.put_threads <= 0 or self.rate_bytes_per_s < 0
                or self.copy_rate_bytes_per_s < 0 or self.burst_bytes <= 0
                or self.copy_chunk_bytes <= 0 or self.yield_max_s < 0):
            raise ValueError(f"bad gen relay settings: {self}")


class Pacer:
    """A long-run byte rate with a burst allowance, shared by the threads of one relay stage (GCRA: the budget is kept
    as the theoretical time the stage would be done, which may run at most `burst / rate` ahead of now).

    `wait(n)` reserves n bytes and sleeps until they may go; with a deadline the bytes are refused (None, nothing
    reserved) when they could not go before it. Rate 0 never waits."""

    def __init__(self, rate_bytes_per_s: float, burst_bytes: int, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self._rate = float(rate_bytes_per_s)
        self._ahead_s = (float(burst_bytes) / self._rate) if self._rate > 0 else 0.0
        self._tat = float("-inf")
        self._lock = threading.Lock()
        self._clock, self._sleep = clock, sleep

    @property
    def rate(self) -> float:
        return self._rate

    def reserve(self, nbytes: int, now: float, deadline: Optional[float] = None) -> Optional[float]:
        """Reserve `nbytes` at `now`: the seconds the caller must wait before sending them, or None (nothing
        reserved) when that wait ends past `deadline`."""
        if self._rate <= 0 or nbytes <= 0:
            return 0.0
        with self._lock:
            tat = max(self._tat, now)
            wait = max(0.0, tat - self._ahead_s - now)
            if deadline is not None and now + wait > deadline:
                return None
            self._tat = tat + float(nbytes) / self._rate
        return wait

    def wait(self, nbytes: int, deadline: Optional[float] = None) -> Optional[float]:
        wait = self.reserve(nbytes, self._clock(), deadline)
        if wait:
            self._sleep(wait)
        return wait


# ---------------------------------------------------------------------------------------------------------------
# protocol (generation rank <-> evictor), frames of a DEALER socket: [b"", RELAY_MAGIC, JSON header(, blob)]
# Block sets travel as [lo, hi) ranges (a leased end loses one suffix): per request, never per block.


class ReceivePressure:
    """Whether this rank's KV receive path is under pressure, from its bounce transport's just-in-time grant counters
    (`_jit_stats`: `retries` counts grants refused because the receive region was full, `inflight_bytes` the bytes
    granted and not yet scattered): busy while a refusal happened in the last `window_s`, or while the granted bytes
    fill at least `fill` of the region (K4 c720, no relay: 35-55 % on average, refusals rare; the refusals are the
    congestion signal, the fill one anticipates it). Lock-free reads of ints the bounce thread updates (a stale value
    only shifts a yield by one poll)."""

    def __init__(self, stats: Dict[str, int], capacity_bytes: int, *, window_s: float = 0.2, fill: float = 0.75,
                 clock: Callable[[], float] = time.monotonic):
        self._stats = stats
        self._capacity = int(capacity_bytes)
        self._window_s = float(window_s)
        self._fill = float(fill)
        self._clock = clock
        self._lock = threading.Lock()
        self._retries = int(stats.get("retries", 0))
        self._refused_at = float("-inf")

    @staticmethod
    def of_executor(executor) -> Optional["ReceivePressure"]:
        """The probe of a generation executor's bounce transport, or None when it has no JIT receive region."""
        worker = getattr(getattr(executor, "kv_cache_transceiver", None), "_transfer_worker", None)
        bounce = getattr(worker, "_bounce", None)
        stats = getattr(bounce, "_jit_stats", None)
        region = getattr(bounce, "_recv_alloc", None)
        if not isinstance(stats, dict) or region is None:
            return None
        return ReceivePressure(stats, int(getattr(region, "capacity", 0) or 0))

    def __call__(self) -> bool:
        now = self._clock()
        retries = int(self._stats.get("retries", 0))
        with self._lock:
            if retries != self._retries:
                self._retries = retries
                self._refused_at = now
            if now - self._refused_at < self._window_s:
                return True
        return self._capacity > 0 and int(self._stats.get("inflight_bytes", 0)) >= self._fill * self._capacity


def merge_ranges(ranges: Sequence[Sequence[int]]) -> List[List[int]]:
    """Sorted, disjoint, merged [lo, hi) block ranges."""
    out: List[List[int]] = []
    for lo, hi in sorted((int(a), int(b)) for a, b in ranges if int(b) > int(a)):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def range_blocks(ranges: Sequence[Sequence[int]]) -> int:
    return sum(int(hi) - int(lo) for lo, hi in ranges)


def release_frames(lease_id: int, gen_blocks: int, rank: int, seq: int) -> List[bytes]:
    header = {"op": "release", "id": int(lease_id), "blocks": int(gen_blocks), "rank": int(rank), "seq": int(seq)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def landed_frames(lease_id: int, failed: Sequence[Sequence[int]], rank: int) -> List[bytes]:
    header = {"op": "landed", "id": int(lease_id), "failed": merge_ranges(failed), "rank": int(rank)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def alive_frames(rank: int, alive: bool = True) -> List[bytes]:
    header = {"op": "alive" if alive else "bye", "rank": int(rank)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def drop_frames(lease_id: int, rank: int) -> List[bytes]:
    header = {"op": "drop", "id": int(lease_id), "rank": int(rank)}
    return [b"", RELAY_MAGIC, json.dumps(header, separators=(",", ":")).encode()]


def parse_reply(frames: Sequence[bytes]) -> Optional[Tuple[dict, bytes]]:
    """(header, the named blocks' chain hashes, 16 B each in range order) of a release reply, or None."""
    if len(frames) < 3 or frames[0] != b"" or frames[1] != RELAY_MAGIC:
        return None
    try:
        header = json.loads(frames[2])
    except ValueError:
        return None
    blob = bytes(frames[3]) if len(frames) > 3 else b""
    if header.get("status") == "relay":
        try:
            ranges = [[int(lo), int(hi)] for lo, hi in header["ranges"]]
        except (KeyError, TypeError, ValueError):
            return None
        if not ranges or any(hi <= lo or lo < 0 for lo, hi in ranges):
            return None
        if len(blob) != HASH_DIGEST_BYTES * range_blocks(ranges):
            return None
        header["ranges"] = ranges
    return header, blob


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

    def request(self, frames: List[bytes], seq: int, timeout_s: float) -> Optional[Tuple[dict, bytes]]:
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
    #: Full-attention layer group -> int64 array: page slot of each block of [floor, prompt_blocks).
    pages: Dict[int, "object"]
    taken: float
    deadline: float
    state: str = "queued"
    #: The ranges the evictor named, and their chain hashes (16 B per block, in range order).
    ranges: List[List[int]] = field(default_factory=list)
    hashes: bytes = b""
    #: Ranges that will not land (refused, not copied, failed puts).
    failed: List[List[int]] = field(default_factory=list)
    #: Ranges handed to the put threads (a failure after that is theirs to report).
    queued: List[List[int]] = field(default_factory=list)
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
        self.copy_calls = 0
        self.put_bytes = 0
        self.put_s = 0.0
        self.put_calls = 0
        #: Seconds the copy and put stages slept for the rate, and waited for a busy KV receive path.
        self.pace_s = 0.0
        self.yield_s = 0.0
        self.yields = 0

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


def _q(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * (len(ordered) - 1) + 0.5))]


def chain_hashes(tokens: Sequence[int], tokens_per_block: int, seed: bytes, blocks: int,
                 yield_every: int = HASH_SLICE_BLOCKS) -> bytes:
    """The chain hashes of `BlockHashChain(tokens_per_block, scope).extend(tokens)` for the first `blocks` blocks,
    concatenated (16 B each), computed slice by slice with a GIL hand-off between slices: a side thread's work that
    never holds the executor thread off for more than one slice (~0.3 ms)."""
    out = bytearray()
    parent = seed
    step = 8 * tokens_per_block
    blocks = min(int(blocks), len(tokens) // tokens_per_block)
    for first in range(0, blocks, yield_every):
        last = min(blocks, first + yield_every)
        packed = struct.pack(f"<{(last - first) * tokens_per_block}q",
                             *tokens[first * tokens_per_block:last * tokens_per_block])
        for offset in range(0, len(packed), step):
            parent = _digest(parent, packed[offset:offset + step])
            out += parent
        time.sleep(0)
    return bytes(out)


def _group_regions(addressing, group: int) -> List[Tuple[int, int, int]]:
    """(base, stride, size) of each region of a layer group's page, in page order."""
    regions = getattr(addressing, "regions", None)
    if callable(regions):
        return [(int(b), int(t), int(z)) for b, t, z in regions(group)]
    return [(int(r.base), int(r.stride), int(r.size)) for r in addressing.layout.group(group).regions]


class GenRelay:
    """See the module doc. Executor-thread API: `take`, `release_ready`, `holds_pages`, `close`; the rest runs on
    its own threads. Nothing on the executor thread is per block: the page slots of a request are one numpy slice of
    the KV cache's zero-copy base page index view.

    Args:
        addressing: `PageAddressing` of this rank's KV cache layout (page slot -> device byte ranges).
        fa_groups: Full-attention layer groups (the ones the evictor leases).
        prefixes: This rank's key namespace prefix per full-attention group (must equal the evictor's).
        store: Mooncake store handle (`batch_put_from_multi_buffers`, `batch_is_exist`).
        ring: `HostSnapshotRing` registered with `store`.
        link_factory: () -> EvictorLink-like (`next_seq`, `request`, `send`, `close`), one per thread.
        copier: (dsts, srcs, sizes) -> handle with `synchronize()`; device to pinned host, in order.
        scope_seed: request -> hash-chain seed of its reuse scope, or None when its pages have no key.
        busy: () -> whether this rank's KV receive path is under pressure (`ReceivePressure`); the relay's copy and
            put stages wait while it is (bounded by `settings.yield_max_s`). None: never busy.
    """

    def __init__(self, *, addressing, fa_groups: Sequence[int], prefixes: Dict[int, str], store, ring,
                 link_factory: Callable[[], object], copier: Callable, scope_seed: Callable[[object], Optional[bytes]],
                 tokens_per_block: int, settings: RelaySettings, rank: int = 0,
                 thread_init: Optional[Callable[[], None]] = None, clock: Callable[[], float] = time.monotonic,
                 start: bool = True, on_close: Optional[Callable[[], None]] = None,
                 busy: Optional[Callable[[], bool]] = None, sleep: Callable[[float], None] = time.sleep):
        import numpy as np

        self._np = np
        self._addressing = addressing
        self._fa_groups = tuple(int(g) for g in fa_groups)
        if not self._fa_groups:
            raise ValueError("gen relay: the layout has no full-attention layer group")
        self._prefixes = {int(g): p for g, p in prefixes.items()}
        self._bytes = {g: int(addressing.bytes_per_page(g)) for g in self._fa_groups}
        self._block_bytes = sum(self._bytes.values())
        # Copy plan per block, block-major: for every region of every group, (base, stride, size, offset in block).
        bases, strides, sizes, offsets = [], [], [], []
        position = 0
        for group in self._fa_groups:
            for base, stride, size in _group_regions(addressing, group):
                bases.append(base)
                strides.append(stride)
                sizes.append(size)
                offsets.append(position)
                position += size
            if position != sum(self._bytes[g] for g in self._fa_groups if g <= group):
                raise ValueError(f"gen relay: regions of group {group} do not add up to its page size")
        self._region_group = np.repeat(np.arange(len(self._fa_groups)),
                                       [len(_group_regions(addressing, g)) for g in self._fa_groups])
        self._region_base = np.asarray(bases, dtype=np.int64)
        self._region_stride = np.asarray(strides, dtype=np.int64)
        self._region_size = np.asarray(sizes, dtype=np.int64)
        self._region_offset = np.asarray(offsets, dtype=np.int64)
        self._group_offset = np.cumsum([0] + [self._bytes[g] for g in self._fa_groups])[:-1].astype(np.int64)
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
        self._puts: "queue.Queue[Optional[Tuple[RelayJob, object, int, bytes]]]" = queue.Queue()
        settings.check()
        # A copy chunk is at most a quarter of the ring (four chunks in flight with the put threads) and at most
        # copy_chunk_bytes (one copy call never holds the copy engine and the rails for long).
        self._chunk_blocks = max(1, min(int(ring.capacity) // 4, settings.copy_chunk_bytes) // self._block_bytes)
        self._busy = busy
        self._sleep = sleep
        self._copy_pacer = Pacer(settings.copy_rate_bytes_per_s, settings.burst_bytes, clock=clock, sleep=sleep)
        self._put_pacer = Pacer(settings.rate_bytes_per_s, settings.burst_bytes, clock=clock, sleep=sleep)
        self._disabled: Optional[str] = None
        self._stats = _Stats()
        self._stats_lock = threading.Lock()
        self._last_watch = clock()
        self._threads: List[threading.Thread] = []
        self._stop = False
        self._closed = False
        self._floor_warned = False
        self._threads_checked = clock()
        #: Releases what the relay owns once its threads are gone (create_for_executor: the ring and the store client).
        self._on_close = on_close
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

    def close(self, timeout_s: float = 10.0) -> bool:
        """Stop and join the relay's threads (executor shutdown; idempotent). Work still queued is not started: a
        held request is let go with its lease dropped, a copied chunk is not put (reported as failed), so shutdown
        waits at most for the call in flight (an ask is bounded by the ask timeout, a copy by its size, a put by the
        store). Then the ring and the store client are released. True when every thread exited in time."""
        if self._closed:
            return not any(thread.is_alive() for thread in self._threads)
        self._closed = True
        self._stop = True
        deadline = time.monotonic() + timeout_s
        # The relay thread first (it may still hand chunks to the put threads), then the put threads after it.
        self._jobs.put(None)
        relay_threads, put_threads = self._threads[:1], self._threads[1:]
        for thread in relay_threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        for _ in put_threads:
            self._puts.put(None)
        for thread in put_threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [thread.name for thread in self._threads if thread.is_alive()]
        if alive:
            logger.warning(f"gen relay rank {self._rank}: {alive} still running {timeout_s:g} s after close; the ring "
                           "and the store client are left open")
            return False
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception as exc:  # noqa: BLE001 - shutdown goes on
                logger.warning(f"gen relay rank {self._rank}: releasing the ring / store failed: "
                               f"{type(exc).__name__}: {exc}")
        return True

    def __enter__(self) -> "GenRelay":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- executor thread ----

    def _count(self, key: str, n: int = 1) -> None:
        with self._stats_lock:
            self._stats.count(key, n)

    def _is_busy(self) -> bool:
        busy = self._busy
        if busy is None:
            return False
        try:
            return bool(busy())
        except Exception as exc:  # noqa: BLE001 - a broken probe means no yielding, never a dead relay
            self._busy = None
            logger.warning(f"gen relay rank {self._rank}: receive-pressure probe failed, not yielding from now on: "
                           f"{type(exc).__name__}: {exc}")
            return False

    def _make_way(self, pacer: "Pacer", nbytes: int, deadline: Optional[float] = None) -> bool:
        """Before a copy chunk or a put batch: wait while this rank's KV receive path is busy (at most yield_max_s,
        never past `deadline`), then take `nbytes` from the stage's rate. False when the bytes cannot go before
        `deadline` (nothing reserved): a copy never runs past the hold bound."""
        yielded = None
        limit = self._settings.yield_max_s
        if self._busy is not None and limit > 0:
            started = self._clock()
            stop = started + limit if deadline is None else min(started + limit, deadline)
            polls = int(limit / YIELD_POLL_S) + 1  # bound even when the clock does not move
            while polls > 0 and not self._stop and self._clock() < stop and self._is_busy():
                self._sleep(YIELD_POLL_S)
                polls -= 1
                yielded = started
        if yielded is not None:
            yielded = max(0.0, self._clock() - yielded)
        paced = None if deadline is not None and self._clock() >= deadline else pacer.wait(nbytes, deadline)
        with self._stats_lock:
            self._stats.pace_s += paced or 0.0
            if yielded is not None:
                self._stats.yields += 1
                self._stats.yield_s += yielded
        return paced is not None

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
        # Pages from block 0: the evictor's floor (the context ranks') may be lower than this rank's.
        job = RelayJob(request_id, request, prompt_blocks, 0, pages, now, now + self._settings.hold_max_s)
        self._held[request_id] = job
        self._jobs.put(job)
        self._count("taken")
        return True

    def _fa_pages(self, kv_cache_manager, request, prompt_blocks: int):
        """Page slots of blocks [0, prompt_blocks) per full-attention group (int64 arrays), or None if one is missing.
        One vectorized slice of the KV cache's zero-copy base page index view per group."""
        np = self._np
        kv_cache_map = getattr(kv_cache_manager, "kv_cache_map", None)
        kv_cache = kv_cache_map.get(request.py_request_id) if kv_cache_map is not None else None
        if kv_cache is None:
            return None
        out = {}
        for group in self._fa_groups:
            view = np.asarray(kv_cache.get_base_page_indices(group))
            if view.shape[0] < prompt_blocks:
                return None
            pages = view[:prompt_blocks].astype(np.int64)  # a copy: the view dies with the cache
            if pages.min() < 0:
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
        if self._held and now - self._last_watch >= 0.1:
            self._last_watch = now
            self._watch(now)
        if now - self._threads_checked >= 1.0:
            self._threads_checked = now
            self._check_threads()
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

    def _check_threads(self) -> None:
        """A relay or put thread that died disables the relay: requests are freed at once from then on, and the
        heartbeat stops, so the evictor grants no new leases."""
        if self._closed or self._disabled is not None or not self._threads:
            return
        dead = [thread.name for thread in self._threads if not thread.is_alive()]
        if dead:
            self._disabled = f"thread(s) {dead} died"
            logger.error(f"gen relay rank {self._rank} disabled: {self._disabled}")
            # Jobs the relay thread will never reach: let their pages go (the watchdog would, after the hold bound).
            for job in list(self._held.values()):
                with job.lock:
                    if job.state == "queued":
                        job.state = "abandoned"
                        self._ready.append(job)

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
            f"{s.copy_bytes / (1 << 30):.2f} GiB at {s.copy_bytes / max(1e-9, s.copy_s) / 1e9:.1f} GB/s "
            f"({s.copy_calls} calls); put "
            f"{s.put_bytes / (1 << 30):.2f} GiB ({s.put_bytes / elapsed / (1 << 30):.2f} GiB/s, "
            f"{s.put_bytes / max(1e-9, s.put_s) / 1e9:.1f} GB/s per call, {s.put_calls} calls); paced "
            f"{s.pace_s:.2f} s, yielded to KV transfers {s.yield_s:.2f} s ({s.yields} waits); held now "
            f"{len(self._held)}; ring peak "
            f"{self._ring.take_peak() / (1 << 30):.2f} of {self._ring.capacity / (1 << 30):.2f} GiB"
            + (f"; DISABLED: {self._disabled}" if self._disabled else "")
        )

    # ---- relay thread ----

    def _relay_loop(self) -> None:
        if self._thread_init is not None:
            self._thread_init()
        link = self._link_factory()
        said_alive = None
        try:
            while True:
                now = time.monotonic()
                if self._disabled is None and not self._stop:
                    if said_alive is None or now - said_alive >= HEARTBEAT_S:
                        link.send(alive_frames(self._rank))
                        said_alive = now
                elif said_alive is not None:
                    link.send(alive_frames(self._rank, alive=False))  # no new leases for this relay
                    said_alive = None
                try:
                    job = self._jobs.get(timeout=HEARTBEAT_S)
                except queue.Empty:
                    continue
                if job is None:
                    if said_alive is not None:
                        link.send(alive_frames(self._rank, alive=False))
                    return
                if job.state == "drop":
                    try:
                        link.send(drop_frames(job.lease_id, self._rank))
                    except Exception:  # noqa: BLE001
                        self._count("errors")
                    continue
                if self._stop:
                    # Shutting down: let the pages go untouched; the evictor marks the lease's end at once.
                    self._count("shutdown_dropped")
                    self._let_go(job, "shutdown")
                    try:
                        link.send(drop_frames(job.lease_id, self._rank))
                    except Exception:  # noqa: BLE001
                        pass
                    continue
                try:
                    self._relay(job, link)
                except Exception as exc:  # noqa: BLE001 - a relay must never take the server down
                    self._count("errors")
                    logger.warning(f"gen relay rank {self._rank}: lease {job.lease_id} failed: "
                                   f"{type(exc).__name__}: {exc}")
                    self._fail_unqueued(job)
                    if self._finish_copy(job, give_up=True):
                        # Nothing is with the put threads: nobody else will report this lease. A lease the evictor
                        # already moved to relaying gets its landing (with the failures), any other one a drop.
                        try:
                            if job.ranges:
                                self._send_landed(job, link)
                            else:
                                link.send(drop_frames(job.lease_id, self._rank))
                        except Exception:  # noqa: BLE001
                            pass
        finally:
            link.close()

    def _fail_unqueued(self, job: RelayJob) -> None:
        """Every named block not handed to the put threads counts as failed (exception path)."""
        with job.lock:
            job.failed = merge_ranges(job.failed + _subtract(job.ranges, job.queued))

    def _let_go(self, job: RelayJob, state: str) -> None:
        """Hand the pages back (nothing copied, nothing in flight)."""
        with job.lock:
            if job.state == "abandoned":
                return
            job.state = state
            self._ready.append(job)

    def _transition(self, job: RelayJob, state: str) -> bool:
        with job.lock:
            if job.state == "abandoned":
                return False
            job.state = state
            return True

    def _relay(self, job: RelayJob, link) -> None:
        if self._clock() > job.deadline:
            self._count("late_start")
            self._let_go(job, "late")
            link.send(drop_frames(job.lease_id, self._rank))
            return
        if not self._transition(job, "asking"):
            link.send(drop_frames(job.lease_id, self._rank))
            return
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
        header, blob = reply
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
        job.ranges = header["ranges"]
        job.hashes = blob
        floor = header.get("floor")
        if floor is not None and int(floor) != self._floor and not self._floor_warned:
            self._floor_warned = True
            logger.warning(f"gen relay rank {self._rank}: the evictor's lease floor is block {floor}, this rank's "
                           f"{self._floor} (TRTLLM_MOONCAKE_STORE_GEN_RELAY_FLOOR_TOKENS differs between the roles): "
                           "prompts between the two are leased but not released here and expire")
        if not self._transition(job, "hashing"):
            link.send(drop_frames(job.lease_id, self._rank))
            return
        hashed = time.perf_counter()
        good, bad = self._verify(job)
        with self._stats_lock:
            self._stats.hash_ms.append((time.perf_counter() - hashed) * 1e3)
        if bad:
            # A mismatch means the evictor's lease names another prompt than this request's: put nothing of it.
            self._count("hash_mismatch_blocks", range_blocks(bad))
        job.failed = list(bad)
        if not good:
            self._let_go(job, "nothing_to_copy")
            self._send_landed(job, link)
            return
        if not self._transition(job, "copying"):
            link.send(drop_frames(job.lease_id, self._rank))
            return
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

    def _verify(self, job: RelayJob) -> Tuple[List[List[int]], List[List[int]]]:
        """Split the named ranges into (good, bad): good blocks lie in [floor, prompt_blocks) and their hash equals
        this rank's own chain hash of the request's tokens. Compared range by range (block by block only inside a
        range that differs, which is an id mix-up, never the normal case)."""
        ranges = job.ranges
        top = max(hi for _, hi in ranges)
        seed = self._scope_seed(job.request)
        own = b""
        if seed is not None:
            own = chain_hashes(job.request.get_tokens(0), self._tpb, seed, min(top, job.prompt_blocks))
        width = HASH_DIGEST_BYTES
        known = len(own) // width
        good: List[List[int]] = []
        bad: List[List[int]] = []
        offset = 0
        for lo, hi in ranges:
            theirs = job.hashes[offset * width:(offset + hi - lo) * width]
            offset += hi - lo
            inside_lo, inside_hi = max(lo, job.floor), min(hi, job.prompt_blocks, known)
            if inside_lo > lo:
                bad.append([lo, inside_lo])
            if inside_hi < hi:
                bad.append([max(inside_hi, inside_lo), hi])
            if inside_hi <= inside_lo:
                continue
            mine = own[inside_lo * width:inside_hi * width]
            part = theirs[(inside_lo - lo) * width:(inside_hi - lo) * width]
            if mine == part:
                good.append([inside_lo, inside_hi])
                continue
            for block in range(inside_lo, inside_hi):
                i = block - inside_lo
                (good if mine[i * width:(i + 1) * width] == part[i * width:(i + 1) * width] else bad).append(
                    [block, block + 1])
        return merge_ranges(good), merge_ranges(bad)

    def _copy_and_queue(self, job: RelayJob, good: List[List[int]]) -> bool:
        """Copy the good ranges chunk by chunk into the ring and queue each chunk for the put threads, then let the
        pages go. True when nothing reached the put threads (the caller reports the landing)."""
        np = self._np
        blocks = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in good])
        width = HASH_DIGEST_BYTES
        # Where each good block's hash sits in the reply blob (the hashes of job.ranges, in their order); every good
        # range lies inside one named range.
        range_lo = np.asarray([lo for lo, _ in job.ranges], dtype=np.int64)
        range_pos = np.cumsum([0] + [hi - lo for lo, hi in job.ranges])[:-1].astype(np.int64)
        order = np.argsort(range_lo, kind="stable")
        range_lo, range_pos = range_lo[order], range_pos[order]
        owner = np.searchsorted(range_lo, blocks, side="right") - 1
        hash_index = range_pos[owner] + (blocks - range_lo[owner])
        hash_table = np.frombuffer(job.hashes, dtype=np.uint8).reshape(-1, width)
        for first in range(0, blocks.shape[0], self._chunk_blocks):
            chunk = blocks[first:first + self._chunk_blocks]
            size = int(chunk.shape[0]) * self._block_bytes
            if not self._make_way(self._copy_pacer, size, job.deadline):
                # The copy rate cannot fit this chunk before the hold bound: the rest is not relayed.
                rest = blocks[first:]
                with job.lock:
                    job.failed = merge_ranges(job.failed + _runs(rest))
                self._count("paced_out_blocks", int(rest.shape[0]))
                break
            offset = self._ring.take(size)
            while offset is None and self._clock() < job.deadline and not self._stop:
                time.sleep(0.002)
                offset = self._ring.take(size)
            if offset is None:
                # Past the hold bound with no room: what is not copied stays out of the pool.
                rest = blocks[first:]
                with job.lock:
                    job.failed = merge_ranges(job.failed + _runs(rest))
                self._count("ring_full_blocks", int(rest.shape[0]))
                break
            base = self._ring.address(offset)
            # Block-major, groups in order, regions in order: one (blocks x regions) table, no per-block loop.
            slots = np.stack([job.pages[g][chunk - job.floor] for g in self._fa_groups])  # (groups, blocks)
            src = self._region_base[None, :] + self._region_stride[None, :] * slots[self._region_group].T
            dst = (base + np.arange(chunk.shape[0], dtype=np.int64)[:, None] * self._block_bytes
                   + self._region_offset[None, :])
            sizes = np.broadcast_to(self._region_size[None, :], src.shape)
            copy_started = time.perf_counter()
            try:
                self._copier(dst.ravel().tolist(), src.ravel().tolist(), sizes.ravel().tolist()).synchronize()
            except BaseException:
                # The copier completed or abandoned its stream before raising; the range holds nothing to put.
                self._ring.give_back(offset)
                raise
            with self._stats_lock:
                self._stats.copy_s += time.perf_counter() - copy_started
                self._stats.copy_bytes += size
                self._stats.copy_calls += 1
            chunk_hashes = hash_table[hash_index[first:first + chunk.shape[0]]].tobytes()
            with job.lock:
                job.chunks_out += 1
                job.queued = merge_ranges(job.queued + _runs(chunk))
            self._puts.put((job, chunk, offset, chunk_hashes))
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
                job, chunk, offset, chunk_hashes = item
                failed: List[List[int]] = []
                try:
                    if self._stop:
                        failed = _runs(chunk)  # shutting down: not put, reported as failed
                        self._count("shutdown_unput_blocks", int(chunk.shape[0]))
                    else:
                        failed = self._put_chunk(chunk, offset, chunk_hashes)
                except Exception as exc:  # noqa: BLE001
                    failed = _runs(chunk)
                    self._count("put_errors")
                    logger.warning(f"gen relay rank {self._rank}: put of lease {job.lease_id} failed: "
                                   f"{type(exc).__name__}: {exc}")
                finally:
                    self._ring.give_back(offset)
                with job.lock:
                    job.failed = merge_ranges(job.failed + failed)
                    job.chunks_out -= 1
                    done = job.copied and job.chunks_out == 0
                if done:
                    self._send_landed(job, link)
        finally:
            link.close()

    def _send_landed(self, job: RelayJob, link) -> None:
        failed = merge_ranges(job.failed)
        link.send(landed_frames(job.lease_id, failed, self._rank))
        self._count("landed")
        self._count("relayed_blocks", max(0, range_blocks(job.ranges) - range_blocks(failed)))
        if failed:
            self._count("failed_blocks", range_blocks(failed))

    def _put_chunk(self, chunk, offset: int, chunk_hashes: bytes) -> List[List[int]]:
        """Put one copied chunk (block-major, groups in order); the ranges that did not land. Side thread: the key
        strings and buffer lists the store API takes are per page by its contract."""
        np = self._np
        hexes = chunk_hashes.hex()
        width = 2 * HASH_DIGEST_BYTES
        count = int(chunk.shape[0])
        groups = len(self._fa_groups)
        keys: List[str] = []
        for i in range(count):
            digest = hexes[i * width:(i + 1) * width]
            for group in self._fa_groups:
                keys.append(f"{self._prefixes[group]}/{digest}")
        base = self._ring.address(offset)
        page_sizes = np.asarray([self._bytes[g] for g in self._fa_groups], dtype=np.int64)
        addresses = (base + np.arange(count, dtype=np.int64)[:, None] * self._block_bytes
                     + self._group_offset[None, :]).ravel().tolist()
        sizes = np.broadcast_to(page_sizes[None, :], (count, groups)).ravel().tolist()
        failed_pages: List[int] = []
        put_s = 0.0
        put_bytes = 0
        calls = 0
        batch = self._settings.put_batch
        for first in range(0, len(keys), batch):
            batch_keys = keys[first:first + batch]
            self._make_way(self._put_pacer, sum(sizes[first:first + batch]))
            started = time.perf_counter()
            calls += 1
            results = self._store.batch_put_from_multi_buffers(
                batch_keys, [[a] for a in addresses[first:first + batch]], [[z] for z in sizes[first:first + batch]])
            bad = [i for i, rc in enumerate(results) if not isinstance(rc, int) or rc < 0]
            if len(results) < len(batch_keys):
                bad += list(range(len(results), len(batch_keys)))
            if bad:
                # A key a context rank wrote back meanwhile (a recompute) is refused as existing: that is a landing.
                again = self._store.batch_is_exist([batch_keys[i] for i in bad])
                bad = [i for i, status in zip(bad, again) if status != 1]
            put_s += time.perf_counter() - started
            failed_pages.extend(first + i for i in bad)
            put_bytes += sum(sizes[first:first + batch]) - sum(sizes[first + i] for i in bad)
        with self._stats_lock:
            self._stats.put_s += put_s
            self._stats.put_bytes += put_bytes
            self._stats.put_calls += calls
        if not failed_pages:
            return []
        return _runs(chunk[sorted({page // groups for page in failed_pages})])


def _runs(blocks) -> List[List[int]]:
    """[lo, hi) ranges of an ascending int array of block ordinals (vectorized)."""
    import numpy as np

    blocks = np.asarray(blocks, dtype=np.int64)
    if blocks.shape[0] == 0:
        return []
    breaks = np.flatnonzero(np.diff(blocks) != 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [blocks.shape[0]]])
    return [[int(blocks[a]), int(blocks[b - 1]) + 1] for a, b in zip(starts, ends)]


def _subtract(ranges: Sequence[Sequence[int]], minus: Sequence[Sequence[int]]) -> List[List[int]]:
    """`ranges` without the blocks of `minus`."""
    out: List[List[int]] = []
    minus = merge_ranges(minus)
    for lo, hi in merge_ranges(ranges):
        cursor = lo
        for mlo, mhi in minus:
            if mhi <= cursor or mlo >= hi:
                continue
            if mlo > cursor:
                out.append([cursor, mlo])
            cursor = max(cursor, mhi)
        if cursor < hi:
            out.append([cursor, hi])
    return out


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

    def release_resources() -> None:
        ring.close()
        store.close()

    busy = ReceivePressure.of_executor(executor) if settings.yield_max_s > 0 else None
    relay = GenRelay(
        addressing=addressing, fa_groups=fa_groups, prefixes=prefixes, store=store, ring=ring,
        link_factory=lambda: EvictorLink(address), copier=_CudaCopier(device_index), scope_seed=_scope_seed,
        tokens_per_block=addressing.tokens_per_block, settings=settings, rank=rank, thread_init=thread_init,
        on_close=release_resources, busy=busy,
    )
    logger.warning(
        f"gen relay rank {rank}: on: evictor {address}, floor {settings.floor_tokens} tokens "
        f"({settings.floor_tokens // addressing.tokens_per_block} blocks), groups {fa_groups} "
        f"({sum(addressing.bytes_per_page(g) for g in fa_groups)} B/block), ring "
        f"{settings.ring_bytes / (1 << 30):.1f} GiB, "
        f"ask timeout {settings.ask_timeout_s * 1e3:.0f} ms, hold max {settings.hold_max_s * 1e3:.0f} ms, put rate "
        f"{settings.rate_bytes_per_s / (1 << 30):.2f} GiB/s (copy {settings.copy_rate_bytes_per_s / (1 << 30):.2f}, "
        f"0 = unpaced), burst {settings.burst_bytes >> 20} MiB, copy chunk {settings.copy_chunk_bytes >> 20} MiB, put "
        f"batch {settings.put_batch} pages, yield to KV transfers "
        + (f"up to {settings.yield_max_s * 1e3:.0f} ms" if busy is not None else "off (no JIT receive region)")
        + ", keys "
        f"{prefixes[fa_groups[0]]}/..."
    )
    return relay
