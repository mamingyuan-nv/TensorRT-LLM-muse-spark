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
"""Worker side of the Mooncake store KV cache connector.

One worker per rank owns a `MooncakeDistributedStore` handle and moves pages
between that pool and its own GPU KV cache. It is also the only place that
knows how a page is addressed and how a key is spelled, which is why the
leader, colocated with rank 0's worker, asks it to run prefix lookups.

Loads must land before the request computes: the runtime has already counted
those tokens, so a failed load is a wrong answer rather than a slow one. A
confirmed prefix reservation loads on a loader thread while its request waits
outside the batch (`SYNC_LOAD_ENV` loads it in the executor's step instead).

Saves are asynchronous and gated on a CUDA event, since the pages are complete
only once the forward pass that wrote them has retired and blocking the
executor loop on an RDMA write is the cost the store exists to avoid. The
scheduler reports such a request as saving asynchronously, which keeps its
pages pinned until `get_finished` says the writes landed. A save that fails is
logged and dropped: a write that did not land costs a future cache miss and
nothing else, so the request retires either way. Only a save or loader thread
failing to start is fatal, because that would strand every request behind pages
nothing will release or loads nothing will run.

A capacity-only worker opens its handle and stops there, with no layout, no
buffer registration and no save or loader threads, so a node can lend host memory to the
pool without an HCA that can pin GPU pages.
"""

import ctypes
import hashlib
import heapq
import os
import threading
import time
import traceback
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from queue import Queue
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from tensorrt_llm._utils import mpi_rank, mpi_world_size
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import AttnLifeCycle

from ..kv_cache_connector import KvCacheConnectorWorker
from ..kv_cache_layout import KvCacheLayout
from ..l1_peer.protocol import PeerLoad, PeerLoadError
from .addressing import PageAddressing
from .config import CONFIG_PATH_ENV, MooncakeStoreConnectorConfig, local_address, pool_config
from .hbm_lend import HbmLender, lend_hbm_enabled
from .keys import KeyNamespace
from .ledger import record_segment
from .metadata import MooncakeStoreMetadata, PrefixLoadTransfers, RequestTransfers
from .put_verify import PutVerifier, put_verify_every
from .staging import (
    _DEVICE_TO_HOST,
    MAX_STAGING_BUFFER_BYTES,
    HostSnapshotRing,
    HostStagingPool,
    describe_batch_for_get,
    plan_slot_geometry,
    stage_batch_for_put,
    unstage_batch_after_get,
)
from .staging import _memcpy_async, _memcpy_batch
from .staging import sync_stream as _sync_stream
from .store_health import LoadBreaker, StoreSelfTest, replica_places, selftest_enabled
from .validation import (
    DROP_PAGE_CACHE_ENV,
    drop_checkpoint_page_cache,
    validate_layout,
    validate_llm_args,
    validate_node_budget,
)

__all__ = ["MooncakeStoreConnectorWorker", "PrefixHit", "resolve_local_worker"]

#: Set by the worker's constructor so the leader, which the executor builds in
#: the same process on rank 0, can reach the store handle without a second
#: connection. `py_executor_creator` constructs the two concurrently, so the
#: leader waits on `_LOCAL_WORKER_READY`.
_LOCAL_WORKER: Optional["MooncakeStoreConnectorWorker"] = None
_LOCAL_WORKER_READY = threading.Event()

#: Seconds `shutdown` gives the save thread, and each loader thread, to drain its queue and return.
#: Sized for a backlog of pages over a congested fabric rather than a healthy
#: one, since what follows the wait is only safe once the thread has stopped.
SAVE_DRAIN_TIMEOUT = 30.0

#: Seconds between the loader, save and lookup statistics reports.
LOAD_STATS_INTERVAL = 30.0
#: Opt-in (default off): split each asynchronous load's time into the wait for the pages' release (`ready`, GPU
#: events around the stream wait), the store reads (host time in batch_get) and the host-to-device copies (GPU events
#: around each batch's unstage), reported as per-load means in the loader's periodic INFO line.
LOAD_SPLIT_ENV = "TRTLLM_MOONCAKE_STORE_LOAD_SPLIT"

#: Asynchronous prefix-load threads per loading rank, each with a staging pool
#: and stream of its own.
LOAD_THREADS_ENV = "TRTLLM_MOONCAKE_STORE_LOAD_THREADS"
DEFAULT_LOAD_THREADS = 2


#: Set to 1 for reserved prefixes to load synchronously, in the executor's step that computes the rest of the prompt,
#: instead of on loader threads; read by the scheduler, and here to start no loader threads. Asynchronous loads (the
#: default) park the request until its pages are on the device while the others keep running, so a load costs that
#: request time instead of the batch.
SYNC_LOAD_ENV = "TRTLLM_MOONCAKE_STORE_SYNC_LOAD"

#: Whether a lookup that finds no window within the rewind looks further back for an
#: earlier prompt end whose window is stored, instead of reporting a miss (on by default; 0 turns it off).
WINDOW_FALLBACK_ENV = "TRTLLM_MOONCAKE_STORE_WINDOW_FALLBACK"

#: Keys per existence-probe call, 0 for one call. A lookup over a long prefix probes one key per block per rank, which
#: the master answers on one RPC thread while the scheduler waits; split, the calls run concurrently on the master's
#: thread pool.
PROBE_CHUNK_ENV = "TRTLLM_MOONCAKE_STORE_PROBE_CHUNK"
DEFAULT_PROBE_CHUNK = 4096
#: Concurrent probe calls per lookup.
PROBE_THREADS = 4

#: Set to 1 for an asynchronous prefix load that still fails after its retries to restart its request (the runtime
#: drops the pages and recomputes the prefix, with no store offer for that request again) instead of failing the
#: server. Works under tensor parallelism (the leader learns a rank failed through the completion reports and every
#: rank restarts the request) and attention DP (the owner alone). Default off: a failed load is fatal.
RESTART_FAILED_LOADS_ENV = "TRTLLM_MOONCAKE_STORE_RESTART_FAILED_LOADS"

#: Retries of the pages of a load batch whose get failed, before the load is declared failed (a failed load is fatal:
#: its tokens were already counted). A transient transfer error (an RDMA timeout, a segment briefly unreachable) then
#: costs a little latency instead of the server. An absent key fails every retry. 0 restores fail-fast.
LOAD_RETRIES_ENV = "TRTLLM_MOONCAKE_STORE_LOAD_RETRIES"
DEFAULT_LOAD_RETRIES = 2
LOAD_RETRY_BACKOFF_S = 0.05

#: Set to 1 to delete superseded sliding-window endpoint windows from the pool (attention-DP design, DEP_MOONCAKE_DESIGN
#: 2.7). A conversation that resumed at a stored prompt end and then stores the window of its new prompt end no longer
#: needs the old window; left in place it ages out by LRU and costs ~1/3 of the pool's write volume. Removal is deferred
#: past the master's lease TTL, because the lookup that found the old window leased it and Mooncake refuses to remove a
#: leased object; a removal that is refused (another reader leased it since) is simply dropped. Default off.
ENDPOINT_GC_ENV = "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC"
#: Seconds a superseded window waits before removal; must exceed the master's default_kv_lease_ttl.
ENDPOINT_GC_DELAY_ENV = "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_DELAY_S"
DEFAULT_ENDPOINT_GC_DELAY_S = 75.0

#: Test / validation only: a directory to which every rank appends one line per page it saves or loads,
#: "<op> <key> <sha256 of the device bytes>", op S = device page read for a save (after the producing pass retired),
#: op L = device page after a load landed. Equal digests for a key across S and L lines (any ranks, any instances)
#: prove the pool moved the bytes unchanged (DEP_MOONCAKE_DESIGN 6.2 T1). Costs a device-to-host copy per page.
DIGEST_DIR_ENV = "TRTLLM_MOONCAKE_STORE_DIGEST_DIR"

#: DIAGNOSTIC only (s8mcdg, T1 follow-up 11-08): a directory for the corrected byte-path digests and the page alias check.
#: Lines "<op> <key> <sha256 or -> <t> <rank> <request> <layer group> <page index>"; op:
#:   S0 device page when `_put` starts (after the pass event)      SS staged bytes exactly as handed to the put
#:   SD device page right after the staging copy synced            SP page already stored (no put; no digest)
#:   SR put result for the page (in the digest column)              LG bytes the store returned, before the scatter
#:   LD device page right after its batch's scatter synced          LE device page again at the end of the load
#: Window-group pages are always digested; full-attention pages 1 in DIGEST2_SAMPLE_ENV (by key). Independently of
#: the digests, every page queued for a save or a load is claimed as (layer group, page index) until that save or load
#: ends, and a claim by another request for another block on a page still claimed writes
#: "A <layer group> <page> <t> <rank> <request> <kind> <block hash> <holder request> <holder kind> <holder hash>"
#: and a warning: two owners of one device page at once. Unset, nothing here runs.
DIGEST2_DIR_ENV = "TRTLLM_MOONCAKE_STORE_DIGEST2_DIR"
DIGEST2_SAMPLE_ENV = "TRTLLM_MOONCAKE_STORE_DIGEST2_SAMPLE"

#: Prompts that computed at least this many tokens list every full-attention block again at their last chunk, so the
#: save path refreshes the chain's head and rewrites what the pool evicted during the prefill. 0 turns it off. Read by
#: the scheduler.
RESAVE_MIN_TOKENS_ENV = "TRTLLM_MOONCAKE_STORE_RESAVE_MIN_TOKENS"


#: Save threads per saving rank (s8mcs), each with a staging pool and stream of its own, draining the one save queue.
#: A save thread stages a batch one cudaMemcpyAsync per page, and every such call gives up the GIL, so behind a busy
#: executor thread each page waits for the GIL again (s8mcs/SAVE_PATH.md: ~3 ms a page against a spinning thread, ~0.3
#: GiB/s). More threads pass the GIL among themselves instead. Each pins one more staging pool. Default 1.
SAVE_THREADS_ENV = "TRTLLM_MOONCAKE_STORE_SAVE_THREADS"
DEFAULT_SAVE_THREADS = 1

#: Set to 1 for lease-aware endpoint GC (s8mcs; acts only with ENDPOINT_GC_ENV). (a) A pass's superseded windows are
#: queued once that pass's saves have landed, not when the pass is handed over, so the delay runs from the moment the
#: new window is readable: leases taken on the old window before then (a continuation that resumed from it while the
#: new one was still queued) lapse within the delay. (b) A removal refused while its key is still stored (leased again)
#: is retried after another delay, up to ENDPOINT_GC_RETRIES_ENV times; a key no longer stored is not retried.
#: Default off: removals are queued at hand-over and a refused one is dropped.
ENDPOINT_GC_LEASE_AWARE_ENV = "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_LEASE_AWARE"
ENDPOINT_GC_RETRIES_ENV = "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_RETRIES"
DEFAULT_ENDPOINT_GC_RETRIES = 2


#: Set to 1 for copy-on-save (s8mccos; the T1 residual of the full2 smokes 997387/995730, s8mcs/SAVE_PATH.md §14):
#: every page a pass saves is copied to pinned host memory in `wait_for_save`, right after the pass's forward and before
#: its commit, and the save thread puts those host bytes. Nothing reads the GPU page after that, so whatever later frees
#: or reassigns it -- a commit rebase, a sliding window moving on, the scheduler evicting a started request for pages,
#: a context allocation rolled back and freed -- is ordered after the copy on the GPU, and the stored bytes are the
#: pass's by construction. The scheduler addresses the saves with the page indices the pass ran on and hands them over
#: in the same pass. The host memory is one pinned ring per saving
#: rank (COPY_ON_SAVE_GIB_ENV), in place of the save threads' staging pools. A pass whose pages do not all fit what is
#: free saves those that fit, in order, and drops the rest, counted: a dropped save is a missing cache entry, never
#: wrong bytes. Default off.
COPY_ON_SAVE_ENV = "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE"
#: Pinned GiB per saving rank for copy-on-save's ring.
COPY_ON_SAVE_GIB_ENV = "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_GIB"
DEFAULT_COPY_ON_SAVE_GIB = 1.0
#: Set to 1 so a copy-on-save pass that does not fit the ring's free space waits for the save threads to give room
#: back instead of dropping pages (GL12 2092034, 11-21: once the ctx host ran a step ahead of the GPU -- fused V-tail
#: zeroing, 4x launch queues -- each pass held its range from `wait_for_save` until its put landed, ~2-3 passes of
#: ~0.5 GiB at once, and the 2 GiB ring cut 2.05 % of the prompt ends; a cut end breaks its conversation's chain and
#: the next turn recomputes 73-91K tokens). The executor thread waits in `wait_for_save` for one contiguous range for
#: the whole pass, so the pass is still one save item; the host only falls behind the GPU if the wait outlasts its
#: lead. A pass larger than the whole ring (a ring sized below one pass), or a wait that sees no room for
#: COPY_ON_SAVE_WAIT_TIMEOUT_S (the save threads are stuck), still drops what does not fit, with an ERROR. Default
#: off: drop at once.
COPY_ON_SAVE_WAIT_ENV = "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_WAIT"
COPY_ON_SAVE_WAIT_TIMEOUT_S = 60.0
#: Set to 1, with COPY_ON_SAVE_WAIT_ENV, so a pass larger than the whole ring goes out in pieces instead of dropping
#: what does not fit (GL14 2106546 / GL14-11 2106547, 11-21: each of their 13 + 4 dropped prompt ends in the window
#: was one pass of 4.5-16 GB -- a long cold prompt saved in one pass -- against a 4 GiB ring). A piece is whole pages,
#: at most 1 / COPY_ON_SAVE_PIECE_SHARE of the ring; it waits for its room like a pass and is a save item of its own.
#: The pass's held removals and its ends' ledger lines are recorded once, after every piece is done. Default off.
COPY_ON_SAVE_SPLIT_ENV = "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_SPLIT"
COPY_ON_SAVE_PIECE_SHARE = 4
#: Set to 1 so the save threads wait for a pass's copy (copy-on-save) or forward (without it) on a blocking-sync CUDA
#: event, asleep in the driver, instead of the default event, which spins (GL12 2092034, 11-21: with the ctx host a
#: step ahead of the GPU each save thread spun through most of that step; its CPU per GiB written went 0.65 -> 2.02 s
#: and it was busy 83 % of the time instead of 31 %). Only how the save thread waits changes: the event marks the same
#: point on the same stream. Default off.
BLOCKING_SAVE_WAIT_ENV = "TRTLLM_MOONCAKE_STORE_BLOCKING_SAVE_WAIT"

#: Pool ledger (tools/pool_ledger.py reads it): one INFO line per finished request (scheduler), per prompt-end save
#: and per superseded-window removal batch of a request (worker). On by default; 0 turns the lines off.
LEDGER_ENV = "TRTLLM_MOONCAKE_STORE_LEDGER"
#: Requests with ring-cut pages counted at once, at most. A request cut and never finished stays counted; past this
#: many the counts are cleared (a gap in the ledger, never a leak).
LEDGER_DROPS_CAP = 4096


def copy_on_save_enabled() -> bool:
    """COPY_ON_SAVE_ENV, read the same way by the scheduler and the worker."""
    return os.environ.get(COPY_ON_SAVE_ENV, "0") == "1"


#: Set to 0 to turn off the non-finite KV scans (default 1). The bytes of a stored or restored page are KV values, so an
#: e4m3 NaN byte (0x7F / 0xFF; BF16 / FP16 Inf or NaN) in one is never valid data. A stored NaN page poisons every
#: request that restores it, whose own saves then carry it on to the next turn (N7G 1993468: ~6000 requests in 15 min
#: from one seed, 99 % of them store restores), and the save dedupe keeps a stored key forever. Counted on the device:
#:   * saves (copy-on-save): every page of the pass, on the copy stream right before its copy (the bytes the copy
#:     reads). The save thread stores none of the pages that held a non-finite byte, and refuses a fork snapshot
#:     (fork_snapshot.py) whole if any of its pages did.
#:   * prefix loads: every loaded page (full-attention and sliding-window) right after it landed. The keys of pages
#:     with a non-finite byte are removed from the store; an asynchronous load with any fails
#:     (TRTLLM_MOONCAKE_STORE_RESTART_FAILED_LOADS: the request recomputes), a synchronous one is logged.
#: WARNING lines per hit name the requests; an INFO line a minute gives the totals. Cost: one device read of the saved /
#: loaded bytes (no host sync on saves; one stream sync per load, on the loader thread for asynchronous loads).
NONFINITE_SCAN_ENV = "TRTLLM_MOONCAKE_STORE_NONFINITE_SCAN"
#: Set to 0 to turn off the end-to-end page checksum (default 1). Copy-on-save puts compute one 64-bit sum per region
#: of every page on the device over the bytes the copy reads (fused into the non-finite scan's pass) and store them
#: with the page -- by default in a receipt whose name carries them (RECEIPTS_ENV), else in a trailer appended to the
#: page object (8 bytes of magic, then the sums); every load recomputes the sums over the device pages it filled and
#: checks them against the receipt / the trailer it fetched. A mismatch is handled like a non-finite hit (the keys are
#: removed, an asynchronous load fails and the request recomputes) and logged with key, layer group and region. Catches
#: what the NaN scan cannot: finite but foreign or stale bytes (C8g 2000075: two stored ends whose resumers computed NaN
#: from finite restored pages). The sum is sum_i fmix(word_i ^ (i * golden)) over the page's 64-bit words in order, i
#: the word's index in the page: position-dependent, so swapped, shifted or foreign bytes change it. Off automatically
#: (one WARNING) where not every put and get of the job goes through the copy-on-save ring and the host staging slots:
#: without copy-on-save, with the gen relay, with L1-exclusive or its slot engine. With the trailer, keys carry it in
#: their byte count, so objects with and without a trailer never meet (with receipts, keys carry RECEIPT_KEY_MARK).
CHECKSUM_ENV = "TRTLLM_MOONCAKE_STORE_CHECKSUM"
_TRAILER_MAGIC = 0x324B4353434B4D4D  # b"MMKCSCK2": region sums bound to the object key (key_term)
_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_U64 = (1 << 64) - 1

#: With the checksum on: where the sums travel -- "auto" (default) in receipts when the job can use them, else in a
#: trailer inside each page object (the 3883e2bf16 format); "1" asks for receipts (refused, with a WARNING, where they
#: cannot be used); "0" the trailer. Receipts need (a) the pool evictor (TRTLLM_MOONCAKE_STORE_EVICTOR), which
#: reclaims them, (b) asynchronous loads (SYNC_LOAD_ENV unset) that restart their request when they fail
#: (RESTART_FAILED_LOADS_ENV=1): a receipt can go missing without the page being wrong, and such a load must be able to
#: fail softly. Every rank and role of a job must decide the same (same env), else their keys never meet (misses).
#: Why receipts: the master's offset allocator rounds every allocation up to a size class with a 3-bit mantissa, so a
#: 1 MiB + 24 B object takes 1.125 MiB and a 3.5 MiB + 24 B one 3.75 MiB; a pool of trailer objects is physically full
#: at ~88.9 % of what the master reports (C8h 2002015, DG2 2002481, C8l 2006239: allocations failed from 87.4-88.5 %,
#: the master evicted 5 TB by key-LRU; C8f 1996540 without the trailer held 94-95 %).
#:
#: A receipt is an 8-byte object whose NAME carries the checksum: "<page key>#c<16 hex digits>", the digits being
#: `fold_checksum` of the page's region sums (the same device sums the trailer held). The page object is exactly its
#: payload again. A save writes the receipts of the pages it puts first (their own put call, hard-pinned), puts only the
#: pages whose receipt landed, then checks once (one existence call per batch) that the receipts of the pages it put
#: are still there and puts again any that went missing (the evictor may have reclaimed a same-named receipt while the
#: page was absent). A writer never removes a receipt: the name is shared by every writer of the same bytes under the
#: same key. Every receipt that landed is announced to the evictor, with whether its page was stored.
#: A load computes the sums over the device pages it filled, as before, folds them, and asks whether the receipt of
#: exactly those bytes exists under exactly that key (one existence call per load, no RDMA):
#:   * present: verified.
#:   * missing, with positive evidence that the bytes are wrong -- they carry the receipt of another page of the same
#:     load (a permutation), or this rank saved the key recently and the receipt of what it saved is there while none
#:     names these bytes -- CORRUPT: as a trailer mismatch was (key removed and tombstoned, the load fails and its
#:     request recomputes, the load circuit breaker counts it); the second kind names the regions that differ.
#:   * missing without such evidence: UNVERIFIABLE (a receipt can be lost without the page being wrong: reclaimed by
#:     the evictor in a race, on a segment that left the pool): the load fails and its request recomputes, the key is
#:     removed best effort and rewritten by this rank's next save of it, but no tombstone and no breaker count
#:     ("unverified_receipt" in the totals line).
#:   * the existence call failing: unverified, nothing removed.
#: Keys of a failed load are skipped by this rank's lookups for LOAD_COOLDOWN_ENV seconds (the load's own read lease
#: blocks their removal for the master's default_kv_lease_ttl), so a hot page does not fail load after load.
#: What it catches, like the trailer: another key's object, a torn object, stale or foreign bytes (no receipt for their
#: fold). What the trailer could not do: two ranks that put one key with different bytes each leave a receipt, and the
#: object holds the bytes of the one whose put won -- which its own receipt names (C8q 2007057 measured such a second
#: writer in ~1e-4 of puts, ~60 % of the bytes different). An older version of the same key also verifies, as it did
#: with the trailer: it is that key's KV.
#: Reclamation (eviction.py): receipts have no lifetime of their own. The evictor removes a page's receipts only after
#: the page has been absent for its --receipt-grace-s (60 s), probes the page again right after, and puts back the
#: receipts it removed if the page reappeared; receipts whose page never landed or went away by other means are found
#: by a slow scan of its table (--receipt-scan-s). Keys carry RECEIPT_KEY_MARK, so objects of a job without receipts
#: never meet these.
RECEIPTS_ENV = "TRTLLM_MOONCAKE_STORE_CHECKSUM_RECEIPTS"
RECEIPT_SEPARATOR = "#c"
RECEIPT_BYTES = 8
RECEIPT_KEY_MARK = "~R"
#: Hard-pin receipts (the master never evicts them; only the evictor's removes do): on by default with receipts (which
#: imply the evictor); "0" unpins them (WARNING: the master's LRU may then take a receipt before its page, whose loads
#: then fail unverifiable until it is rewritten).
RECEIPT_PIN_ENV = "TRTLLM_MOONCAKE_STORE_RECEIPT_PIN"
#: scheduler.EVICTOR_ENV (not imported: the scheduler imports this module).
_EVICTOR_ENV = "TRTLLM_MOONCAKE_STORE_EVICTOR"
#: Seconds this rank's lookups treat the keys of a load that failed verification (or found no receipt) as absent
#: (default 30; past the master's default_kv_lease_ttl, the read lease the failed load itself holds on them). 0: off.
LOAD_COOLDOWN_ENV = "TRTLLM_MOONCAKE_STORE_LOAD_COOLDOWN_S"
DEFAULT_LOAD_COOLDOWN_S = 30.0
#: Keys in cool-down at most (oldest dropped first).
LOAD_COOLDOWN_CAP = 1 << 16
#: A failed load's key whose removal a read lease refused is tried again this many seconds later (past the master's
#: default_kv_lease_ttl, 10 s in the recipes), at most FAILED_REMOVAL_TRIES times, by the save threads.
FAILED_REMOVAL_DELAY_S = 12.0
FAILED_REMOVAL_TRIES = 3
#: Mooncake answers of a remove refused because the key is in use (eviction.IN_USE: leased, replica not ready,
#: replication task).
_REMOVE_IN_USE = (-706, -703, -708)
#: Region sums of the pages this rank saved recently, by key hash (the positive evidence a missing receipt needs to
#: count as corruption, and the regions that differ); oldest forgotten first.
SAVED_SUMS_CAP = 1 << 16


#: Set to 0 to turn off the job-wide bad-key tombstones (default 1, with the non-finite scan or the checksum on). A
#: rank whose load finds a page non-finite or checksum-mismatched puts a small tombstone object "<key>#bad" in the pool
#: next to removing the key; every rank's save dedupe then checks the tombstones of the keys it would skip as already
#: stored, removes such a key and writes its own (scanned, checksummed) bytes, then drops the tombstone. A removal the
#: pool refuses (the key is leased) leaves the key and its tombstone for the next save of that key on any rank.
#: Clean runs pay nothing: the first tombstone of the job also writes TOMBSTONE_MARKER, which each saving rank polls
#: once per TOMBSTONE_POLL_S, and only after it has seen the marker does its dedupe check tombstones (one existence
#: probe per save batch of already-stored keys). A tombstone the pool evicts only loses the shortcut: every load still
#: verifies.
TOMBSTONE_ENV = "TRTLLM_MOONCAKE_STORE_TOMBSTONES"
TOMBSTONE_SUFFIX = "#bad"
TOMBSTONE_MARKER = "__trtllm_mooncake_store_tombstones__"
TOMBSTONE_POLL_S = 5.0
_TOMBSTONE_BYTES = 8


def tombstones_requested() -> bool:
    return os.environ.get(TOMBSTONE_ENV, "1").strip() != "0"


def checksum_requested() -> bool:
    return os.environ.get(CHECKSUM_ENV, "1").strip() != "0"


def receipts_requested() -> str:
    """RECEIPTS_ENV: "auto" (default), "1" (asked for) or "0"."""
    value = os.environ.get(RECEIPTS_ENV, "auto").strip().lower()
    if value in ("", "auto"):
        return "auto"
    return "0" if value in ("0", "false", "no", "off") else "1"


def receipts_blocker() -> Optional[str]:
    """Why this process cannot use receipts (RECEIPTS_ENV), or None. Env only, so every rank of a job decides alike."""
    if not os.environ.get(_EVICTOR_ENV, "").strip():
        return f"no pool evictor ({_EVICTOR_ENV}) to reclaim them"
    if os.environ.get(SYNC_LOAD_ENV, "0") == "1":
        return f"synchronous loads ({SYNC_LOAD_ENV}=1) cannot fail a request whose page has no receipt"
    if os.environ.get(RESTART_FAILED_LOADS_ENV, "0") != "1":
        return (f"a failed load is fatal without {RESTART_FAILED_LOADS_ENV}=1, and a load whose receipt went missing "
                "must fail softly")
    return None


def fold_checksum(region_sums: Sequence[int]) -> int:
    """One u64 per page from its per-region content sums: sum_r splitmix64(sum_r ^ r * golden) mod 2^64 (the same fold
    as kv_directory.fold_checksum, so a directory value names the same receipt)."""
    total = 0
    for r, value in enumerate(region_sums):
        x = (int(value) ^ (r * _GOLDEN)) & _U64
        x ^= x >> 31
        x = (x * _MIX1) & _U64
        x ^= x >> 27
        x = (x * _MIX2) & _U64
        x ^= x >> 31
        total = (total + x) & _U64
    return total


def receipt_key(page_key: str, fold: int) -> str:
    """The receipt of the page bytes whose region sums fold to `fold`, stored under `page_key`."""
    return f"{page_key}{RECEIPT_SEPARATOR}{int(fold) & _U64:016x}"


def region_checksum_reference(data: torch.Tensor, word_offset: int) -> int:
    """CPU twin of the device sum for one region: ``data`` its bytes (uint8, length a multiple of 8), ``word_offset``
    the index of its first 64-bit word in the page."""
    import numpy as np

    words = np.frombuffer(data.contiguous().cpu().numpy().tobytes(), dtype="<u8")
    with np.errstate(over="ignore"):
        idx = np.arange(words.size, dtype=np.uint64) + np.uint64(word_offset)
        x = words ^ (idx * np.uint64(_GOLDEN))
        x ^= x >> np.uint64(31)
        x *= np.uint64(_MIX1)
        x ^= x >> np.uint64(27)
        x *= np.uint64(_MIX2)
        x ^= x >> np.uint64(31)
        return int(x.sum(dtype=np.uint64)) & _U64


def key_term(key: str, region: int, size: int) -> int:
    """The part of a region's trailer sum that binds it to its object: a 64-bit hash of (key, region index, region
    bytes). The stored sum is (content sum + key_term) mod 2^64, so a whole foreign object that arrives with its own,
    internally valid trailer still fails verification under this key."""
    digest = hashlib.blake2b(f"{key}\x00{int(region)}\x00{int(size)}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def bind_sums(key: str, sums: Sequence[int], sizes: Sequence[int]) -> List[int]:
    """Content sums of one page's regions -> the key-bound values its trailer holds."""
    return [(int(v) + key_term(key, j, int(z))) & _U64 for j, (v, z) in enumerate(zip(sums, sizes))]


def pack_trailer(sums: Sequence[int], regions: int) -> bytes:
    import struct

    values = [int(v) & _U64 for v in sums][:regions] + [0] * max(0, regions - len(sums))
    return struct.pack(f"<{1 + regions}Q", _TRAILER_MAGIC, *values)


def unpack_trailer(raw: bytes, regions: int) -> Optional[Tuple[int, ...]]:
    """The region sums of a trailer, or None when its magic is wrong (not a trailer written by this format)."""
    import struct

    values = struct.unpack(f"<{1 + regions}Q", raw[: 8 * (1 + regions)])
    return tuple(values[1:]) if values[0] == _TRAILER_MAGIC else None


#: Bits that are all set exactly in a non-finite value, per KV element size.
_NONFINITE_BITS = {1: 0x7F, 2: 0x7F80}
_NONFINITE_KERNEL: list = []


def nonfinite_scan_enabled() -> bool:
    return os.environ.get(NONFINITE_SCAN_ENV, "1").strip() != "0"


def _nonfinite_kernel():
    """One pass per raw device region (address, bytes, element size, sum slot, first word index):
    * SCAN: count non-finite KV elements -- counts[0] += elements, counts[1] += regions holding any, per[r] = region r's
      own count. Element size 1 reads e4m3 (NaN: S.1111.111), 2 reads BF16 / FP16 (exponent all ones), anything else is
      skipped -- never a guessed mask: a BF16 region read as e4m3 flags every mantissa byte that happens to be 0x7F /
      0xFF (C8 1995183).
    * SUM: sums[slot] += sum_i fmix64(word_i ^ (word index * golden)) over the region's 64-bit words (wrapping), the
      word index counted from the page's first byte (``region_checksum_reference``).
    Built once, lazily."""
    if not _NONFINITE_KERNEL:
        import triton
        import triton.language as tl

        @triton.jit
        def kernel(addr_ptr, size_ptr, elem_ptr, slot_ptr, woff_ptr, counts_ptr, per_ptr, sums_ptr,
                   PER: tl.constexpr, SCAN: tl.constexpr, SUM: tl.constexpr, BLOCK: tl.constexpr,
                   WBLOCK: tl.constexpr):
            r = tl.program_id(0)
            addr = tl.load(addr_ptr + r)
            nbytes = tl.load(size_ptr + r)
            if SCAN:
                elem = tl.load(elem_ptr + r)
                hits = tl.zeros([BLOCK], dtype=tl.int32)
                if elem == 2:
                    base16 = addr.to(tl.pointer_type(tl.int16))
                    n16 = nbytes // 2
                    for start in range(0, n16, BLOCK):
                        offs = start + tl.arange(0, BLOCK)
                        m = offs < n16
                        x = tl.load(base16 + offs, mask=m, other=0)
                        hits += (((x & 0x7F80) == 0x7F80) & m).to(tl.int32)
                elif elem == 1:
                    base8 = addr.to(tl.pointer_type(tl.uint8))
                    for start in range(0, nbytes, BLOCK):
                        offs = start + tl.arange(0, BLOCK)
                        m = offs < nbytes
                        x = tl.load(base8 + offs, mask=m, other=0)
                        hits += (((x & 0x7F) == 0x7F) & m).to(tl.int32)
                total = tl.sum(hits, axis=0).to(tl.int64)
                tl.atomic_add(counts_ptr, total, mask=total > 0)
                tl.atomic_add(counts_ptr + 1, (total > 0).to(tl.int64), mask=total > 0)
                if PER:
                    tl.store(per_ptr + r, total.to(tl.int32))
            if SUM:
                base64 = addr.to(tl.pointer_type(tl.uint64))
                nwords = nbytes // 8
                woff = tl.load(woff_ptr + r).to(tl.uint64)
                acc = tl.zeros([WBLOCK], dtype=tl.uint64)
                for start in range(0, nwords, WBLOCK):
                    offs = start + tl.arange(0, WBLOCK)
                    m = offs < nwords
                    w = tl.load(base64 + offs, mask=m, other=0)
                    x = w ^ ((woff + offs.to(tl.uint64)) * 0x9E3779B97F4A7C15)
                    x = x ^ (x >> 31)
                    x = x * 0xBF58476D1CE4E5B9
                    x = x ^ (x >> 27)
                    x = x * 0x94D049BB133111EB
                    x = x ^ (x >> 31)
                    acc += tl.where(m, x, tl.zeros_like(x))
                partial = tl.sum(acc, axis=0)
                tl.atomic_add(sums_ptr + tl.load(slot_ptr + r), partial.to(tl.int64, bitcast=True))

        _NONFINITE_KERNEL.append(kernel)
    return _NONFINITE_KERNEL[0]


def scan_nonfinite(
    regions: Sequence[Tuple[int, ...]],
    counts: torch.Tensor,
    element_size: int,
    stream: Optional[torch.cuda.Stream],
    per_region: Optional[torch.Tensor] = None,
    sums: Optional[torch.Tensor] = None,
    scan: bool = True,
) -> None:
    """One device pass over ``regions`` on ``stream`` (the current stream when None), no host sync.

    A region is ``(address, bytes)`` read with ``element_size``, ``(address, bytes, element size)``, or ``(address,
    bytes, element size, sum slot, first word index)``. With ``scan``: add to ``counts`` (device int64 [2]) the
    non-finite elements and the regions holding any, and with ``per_region`` (device int32 [len(regions)]) each
    region's own count; element sizes other than 1 and 2 are not scanned. With ``sums`` (device int64): add each
    region's checksum into ``sums[slot]`` (5-tuples only)."""
    if not regions:
        return
    rows = []
    for r in regions:
        element = r[2] if len(r) > 2 else element_size
        rows.append((
            int(r[0]), int(r[1]), element if element in _NONFINITE_BITS else 0,
            int(r[3]) if len(r) > 4 else 0, int(r[4]) if len(r) > 4 else 0,
        ))
    do_scan = bool(scan) and any(e for _, _, e, _, _ in rows)
    do_sum = sums is not None
    if not do_scan and not do_sum:
        return
    with torch.cuda.stream(stream) if stream is not None else _nullcontext():
        table = torch.tensor(rows, dtype=torch.int64).to(counts.device, non_blocking=True)
        _nonfinite_kernel()[(len(rows),)](
            table[:, 0].contiguous(),
            table[:, 1].contiguous(),
            table[:, 2].to(torch.int32).contiguous(),
            table[:, 3].contiguous(),
            table[:, 4].contiguous(),
            counts,
            per_region if per_region is not None else counts,
            sums if sums is not None else counts,
            PER=per_region is not None and do_scan,
            SCAN=do_scan,
            SUM=do_sum,
            BLOCK=4096,
            WBLOCK=1024,
        )


#: Opt-in (default off): an asynchronous store load waits only for the previous users of the pages it writes, not
#: for the executor's whole stream. Today the loader waits for an event recorded on the executor's stream when the
#: load is queued, so it waits for the step in flight (0.35-0.45 s of a 0.56-0.65 s load in GL13 / GL15, where the
#: bytes need ~0.16 s); the load then misses the same iteration's landing check and its first chunk computes two
#: steps after bind. With the knob, the executor hands the worker (`set_page_ready_source`) a per-request view of
#: KVCacheManagerV2's page-storage snapshots: each page's ready event completes when its previous users are done
#: (a newly allocated slot carries the finish event its last owner recorded at release, on the stream the forwards
#: run on), and the loader queues those events on its own stream before it writes. The snapshots are taken on the
#: executor thread; the waits are issued on the loader thread. A load falls back to the stream event when the source
#: is missing, the request is unknown, or a page it writes is not in its snapshot (counted, by reason, in the
#: loader's report). Store loads with host staging only; peer loads keep the stream event. In the unified KV pool's
#: mode (KV_POOL_ENV) the same switch covers the pool's loads: its loader threads queue the same waits on their own
#: streams before the pool's copies (the fallback counts go on the pool's stats line, page_wait_*). Refused at start
#: (`set_page_ready_source`: one WARNING line, a flag on the pool's stats line) where no load could take the waits --
#: no snapshots offered, no loader with its own stream -- and while victim pages are on (VICTIM_PAGES_ENV): a
#: revoked lent page's last users are not yet known to be in its ready event.
LOAD_WAIT_PAGES_ENV = "TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES"
#: The unified pool's victim pages (kv_pool/victim.py VICTIM_ENV, "1" = on): see LOAD_WAIT_PAGES_ENV.
VICTIM_PAGES_ENV = "TRTLLM_KV_POOL_VICTIM"

#: (Placed after the non-finite scan kernel on purpose: Triton's cache key holds each kernel's starting line, so the
#: kernel keeps gen16-main's line and a gen16-main TRITON_CACHE_DIR stays warm for it -- triton_line_check.py.)
#: The unified KV pool (tensorrt_llm/_torch/pyexecutor/kv_pool, spec v6 M1): off | copy | unique, off by default. With
#: it on, this connector's lookups, loads and saves go to the pool's directory, host arena and mover (kv_pool/ctx_side)
#: instead of the Mooncake store, and no Mooncake client is made. Off: nothing here changes and the pool package is
#: never imported.
KV_POOL_ENV = "TRTLLM_KV_POOL"


def kv_pool_mode() -> Optional[str]:
    """None with the pool off, else its mode (copy | unique), read the same way by the scheduler and the worker."""
    mode = os.environ.get(KV_POOL_ENV, "off").strip() or "off"
    return None if mode == "off" else mode


#: The gates' reference arm (kv_pool settings: TRTLLM_KV_POOL_REFERENCE=1, with the pool on): every new end is also
#: written through this connector's Mooncake store, and every page a pool load brings is compared with the store's
#: copy (`reference_compared` / `reference_bad` / `reference_missing`, on the pool's counts). The store gets this
#: share of its configured capacity (REF_SPLIT; the gate gives the arena the rest, in the mover's config).
REF_SPLIT_ENV = "TRTLLM_KV_POOL_REF_SPLIT"


def kv_pool_reference() -> bool:
    return kv_pool_mode() is not None and os.environ.get("TRTLLM_KV_POOL_REFERENCE", "0").strip() == "1"


def _device_bytes(address: int, size: int) -> torch.Tensor:
    """A host copy of `size` device bytes at `address` (diagnostics only)."""
    from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

    view = convert_to_torch_tensor(TensorWrapper(int(address), torch.uint8, shape=(int(size),), strides=(1,)))
    return view.cpu()


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@dataclass
class _Snapshot:
    """One pass's pages in the copy-on-save ring: a queue item's payload for the save thread."""

    offset: int
    keys: List[str]
    addresses: List[int]
    sizes: List[int]
    meta: Optional[List[Tuple[int, int, int, bytes]]]
    #: DIGEST2 only: per digested page index, its device bytes copied right before and right after the snapshot.
    before: Dict[int, torch.Tensor] = field(default_factory=dict)
    after: Dict[int, torch.Tensor] = field(default_factory=dict)
    #: Timing events around the copies (the copy-on-save stats line reports their elapsed time).
    started: Optional[torch.cuda.Event] = None
    finished: Optional[torch.cuda.Event] = None
    #: L1-exclusive pre-save (l1_exclusive.py): called on the save thread with (landed, written, present, bytes).
    on_put: Optional[Callable[[bool, int, int, int], None]] = None
    #: L1-exclusive byte guard: called on the save thread once the copy completed, before the put; returns the
    #: snapshot to put (the same, or one without the pages it refused).
    verify: Optional[Callable[["_Snapshot"], "_Snapshot"]] = None
    #: NONFINITE_SCAN_ENV: per scanned region the index (into keys) of its page, and the pinned per-region count of
    #: non-finite elements found right before the copy (None: not scanned); the request of each page; the indices of
    #: fork-snapshot pages and (request, end block) per fork entry.
    scan_pages: Tuple[int, ...] = ()
    scan_counts: Optional[torch.Tensor] = None
    page_requests: Tuple[int, ...] = ()
    fork_indices: Tuple[int, ...] = ()
    fork_owners: Tuple[Tuple[int, Optional[int]], ...] = ()
    #: CHECKSUM_ENV: each page's payload bytes (its trailer, or its receipt's 8 source bytes, follows them in the ring)
    #: and the pinned per-(page, region) sums the save thread writes into those trailers / receipts before the put; None
    #: with the checksum off.
    payload: Tuple[int, ...] = ()
    checksums: Optional[torch.Tensor] = None
    region_sizes: Tuple[Tuple[int, ...], ...] = ()
    #: RECEIPTS_ENV: each page's folded checksum (its receipt's name; set by `_write_receipts`) and its (layer group,
    #: block hash), which the pool evictor needs to remove the receipt with the page.
    folds: Tuple[int, ...] = ()
    page_ids: Tuple[Tuple[int, bytes], ...] = ()
    #: RECEIPTS_ENV: each page's region sums (what this rank remembers of the pages it saved, `_remember_saved`).
    page_sums: Tuple[Tuple[int, ...], ...] = ()
    #: REFERENCE_EVIDENCE_ENV (reference_evidence.py): the sampled pages of this copy by key, and its timing marks.
    evidence: Optional[dict] = None


class _PassPieces:
    """A copy-on-save pass larger than the ring, handed over in pieces (COPY_ON_SAVE_SPLIT_ENV). Each piece is a save
    item of its own; a last item, queued after them, waits for every piece and then records the pass's held window
    removals and its prompt ends' ledger lines, on whether all the pieces landed and stored all their pages, as one save
    item's would."""

    def __init__(self, entries: Sequence[RequestTransfers], removals):
        self.entries = list(entries)
        self.removals = removals
        self._done = threading.Condition()
        self._pending = 0
        self.landed = self.stored = True
        self.written = self.present = 0
        #: Requests whose pages a piece dropped because their in-pass load failed: their removals are withheld.
        self.doomed: Set[int] = set()

    def queued(self) -> None:
        with self._done:
            self._pending += 1

    def piece_done(self, landed: bool, stored: bool, written: int, present: int, doomed=()) -> None:
        with self._done:
            self.doomed.update(doomed)
            self._pending -= 1
            self.landed = self.landed and landed
            self.stored = self.stored and stored
            self.written += written
            self.present += present
            self._done.notify_all()

    def fail(self) -> None:
        """Pages of the pass were never handed over (the save threads freed no ring room in time)."""
        with self._done:
            self.stored = False

    def wait(self) -> None:
        """Until every piece is done; the last item comes after them in the queue, so none of them still waits there."""
        with self._done:
            while self._pending:
                self._done.wait()


class _SnapshotStats:
    """Copy-on-save totals, reported once per `LOAD_STATS_INTERVAL` from the executor thread.

    With `waits` (COPY_ON_SAVE_WAIT_ENV) the line also gives the passes that waited for ring room and how long
    (part of their host time); with `pieces` (COPY_ON_SAVE_SPLIT_ENV) the passes larger than the ring and their
    pieces."""

    def __init__(self, waits: bool = False, pieces: bool = False):
        self.waits = waits
        self.split = pieces
        self._reset(time.monotonic())

    def _reset(self, now: float) -> None:
        self.since = now
        self.passes = self.pages = self.bytes = self.dropped_pages = self.dropped_bytes = 0
        self.host_s = self.max_host_s = 0.0
        self.waited_passes = 0
        self.wait_s = self.max_wait_s = 0.0
        self.split_passes = self.split_pieces = 0
        self.gpu_ms: List[float] = []

    def add(
        self, pages: int, nbytes: int, dropped_pages: int, dropped_bytes: int, host_s: float, wait_s: float = 0.0,
        pieces: int = 0,
    ) -> bool:
        self.passes += 1
        if pieces:
            self.split_passes += 1
            self.split_pieces += pieces
        self.pages += pages
        self.bytes += nbytes
        self.dropped_pages += dropped_pages
        self.dropped_bytes += dropped_bytes
        self.host_s += host_s
        self.max_host_s = max(self.max_host_s, host_s)
        if wait_s > 0.0:
            self.waited_passes += 1
            self.wait_s += wait_s
            self.max_wait_s = max(self.max_wait_s, wait_s)
        return time.monotonic() - self.since >= LOAD_STATS_INTERVAL

    def report(self, peak: int, capacity: int) -> str:
        elapsed = time.monotonic() - self.since
        gpu = sorted(self.gpu_ms)
        gpu_part = (
            f"copy {sum(gpu) / len(gpu):.2f} ms/pass mean, p90 {gpu[int(0.9 * (len(gpu) - 1))]:.2f}, max {gpu[-1]:.2f}"
            if gpu
            else "copy n/a"
        )
        total = self.pages + self.dropped_pages
        line = (
            f"{self.passes} passes, {self.pages} pages copied ({self.bytes / (1 << 30):.2f} GiB), "
            f"{self.dropped_pages} dropped ({self.dropped_bytes / (1 << 30):.2f} GiB, "
            f"{100.0 * self.dropped_pages / max(1, total):.2f} %) in {elapsed:.0f}s; {gpu_part}; "
            f"host {1e3 * self.host_s / max(1, self.passes):.2f} ms/pass mean, max {1e3 * self.max_host_s:.2f}; "
            f"ring peak {peak / (1 << 30):.2f} of {capacity / (1 << 30):.2f} GiB"
        )
        if self.waits:
            line += (
                f"; waited for room in {self.waited_passes} passes ({1e3 * self.wait_s:.0f} ms, "
                f"max {1e3 * self.max_wait_s:.0f} ms)"
            )
        if self.split:
            line += f"; {self.split_passes} passes larger than the ring went out in {self.split_pieces} pieces"
        self._reset(time.monotonic())
        return line


def _save_thread_count() -> int:
    count = int(os.environ.get(SAVE_THREADS_ENV, DEFAULT_SAVE_THREADS))
    if count < 1:
        raise ValueError(f"{SAVE_THREADS_ENV} must be at least 1, got {count}")
    return count


def _load_thread_count() -> int:
    count = int(os.environ.get(LOAD_THREADS_ENV, DEFAULT_LOAD_THREADS))
    if count < 1:
        raise ValueError(f"{LOAD_THREADS_ENV} must be at least 1, got {count}")
    return count


def resolve_local_worker(timeout: float = 60.0) -> "MooncakeStoreConnectorWorker":
    """The worker living in this process, once it has been constructed.

    Args:
        timeout: Seconds to wait. Exceeding it means construction failed.
    """
    if not _LOCAL_WORKER_READY.wait(timeout):
        raise RuntimeError(
            "The mooncake-store leader could not find a worker in its process. "
            "The leader only runs on rank 0, where the executor also builds a "
            "worker, so this means worker construction failed."
        )
    assert _LOCAL_WORKER is not None
    return _LOCAL_WORKER


def _open_store(config: MooncakeStoreConnectorConfig):
    """Connect to the Mooncake master and return a live store handle.

    Returns:
        The store handle, and the host the segment is registered under.
    """
    try:
        from mooncake.store import MooncakeDistributedStore
    except ImportError as exc:
        raise ImportError(
            "The mooncake-store connector needs the Mooncake Python bindings, "
            "which `tensorrt-llm` pulls in as `mooncake-transfer-engine-cuda13`, "
            "so reinstall that package if this environment dropped it. The C++ "
            "transfer engine built into the container is a different component "
            "and does not provide MooncakeDistributedStore."
        ) from exc

    from ...kv_pool import MOONCAKE_USE

    MOONCAKE_USE["store_clients"] += 1  # pool-only mode makes none (kv_pool.check_pool_only)
    store = MooncakeDistributedStore()
    hostname = config.local_hostname or local_address(config.master_server_address)
    setup_kwargs = {}
    if config.tenant_id:
        setup_kwargs["tenant_id"] = config.tenant_id
    status = store.setup(
        hostname,
        config.metadata_server,
        config.global_segment_size,
        config.local_buffer_size,
        config.protocol,
        config.device_name,
        config.master_server_address,
        **setup_kwargs,
    )
    if status != 0:
        raise RuntimeError(
            f"MooncakeDistributedStore.setup failed with status {status} "
            f"(master={config.master_server_address!r}, "
            f"metadata={config.metadata_server!r}, protocol={config.protocol!r}, "
            f"global_segment_size={config.global_segment_size}). The master "
            "must already be accepting connections; the protocol and device "
            "must be usable from this host; and this node must have the "
            "segment's worth of memory to spare once every rank on it has "
            f"claimed one. Check the config named by {CONFIG_PATH_ENV}."
        )
    return store, hostname


def _interleaved_keys(
    namespaces: Sequence[KeyNamespace], block_hashes: Sequence[bytes]
) -> List[str]:
    """Every namespace's key of every block, block by block in namespace order.

    Built per namespace from its fixed prefix, then interleaved: a lookup over a long prompt builds one key per block
    per rank on the scheduler's path, and calling `KeyNamespace.key` per key costs several times as much.
    """
    if not namespaces or not block_hashes:
        return []
    hexes = [block_hash.hex() for block_hash in block_hashes]
    columns = []
    for namespace in namespaces:
        prefix = namespace.prefix + "/"
        columns.append([prefix + digest for digest in hexes])
    if len(columns) == 1:
        return columns[0]
    return [key for row in zip(*columns) for key in row]


class _DeviceBytes:
    """A zero-copy view of a device byte range for torch (debug digests only)."""

    def __init__(self, address: int, size: int):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


def _device_page_digest(addresses: Sequence[int], sizes: Sequence[int]) -> str:
    """sha256 of one page's device bytes, regions concatenated in page order."""
    digest = hashlib.sha256()
    for address, size in zip(addresses, sizes):
        view = torch.as_tensor(_DeviceBytes(int(address), int(size)), device="cuda")
        digest.update(view.cpu().numpy().tobytes())
    return digest.hexdigest()


def layout_digest(layout: KvCacheLayout) -> str:
    """A short digest of everything that fixes a page's byte format.

    Under attention DP the store key names no rank, so pages written by any rank
    or any server sharing the namespace are interchangeable. They are only if
    the page format agrees: tokens per block, each group's layers, window and
    sinks, and each region's buffers and size in page order. Mixed into the
    model key so a format change can never alias a stored page.
    """
    parts = [f"tpb={layout.tokens_per_block}", f"dtype={layout.dtype}"]
    for group in layout.groups:
        parts.append(
            f"lg{group.layer_group_id}:layers={','.join(map(str, group.layer_ids))}"
            f":w={group.window_size}:s={group.num_sink_tokens}"
        )
        for region in group.regions:
            parts.append(
                f"r{region.size}:"
                + ",".join(f"{b.layer_id}/{b.role}/{b.expansion}" for b in region.buffers)
            )
    return hashlib.blake2b("|".join(parts).encode(), digest_size=6).hexdigest()


class _Retired:
    """An event that has already happened (a save queue item with nothing to wait for)."""

    def synchronize(self) -> None:
        pass


class _LostClaim(Exception):
    """A load whose landing-gate ticket the watchdog took before its first copy: the loader copies nothing (its request
    restarts; the watchdog already reported it failed)."""


#: Seconds between the landing gate watchdog's scans (`set_landing_gate`).
LANDING_WATCHDOG_TICK_S = 0.02
#: A save of an in-pass request waits this long for its load's host-side judgment (its scan, checked after the issue)
#: before it is dropped as unjudged.
LANDING_SAVE_WAIT_S = 5.0

#: Set to 1 for the allocator diagnostics of the load path (default off; decision-neutral). Every MEM_DIAG_INTERVAL_S
#: the rank logs the deltas of the four torch.cuda.memory_stats() counters whose events can stall a stream or the whole
#: device (device frees, all-stream syncs, allocation retries, OOMs), and how many loads saw any of them change while
#: they ran: an in-pass load from its claim to its landing -- the window in which a device-synchronizing call would wait
#: for the very release the load enables -- and a parked load from its first copy to its verification.
MEM_DIAG_ENV = "TRTLLM_MOONCAKE_STORE_MEM_DIAG"
MEM_DIAG_INTERVAL_S = 30.0
_MEM_DIAG_KEYS = ("num_device_free", "num_sync_all_streams", "num_alloc_retries", "num_ooms")


def _memory_counters(device_index: Optional[int]) -> Tuple[int, ...]:
    """The MEM_DIAG_ENV counters of the caching allocator on `device_index` (None: the current device; host-side
    bookkeeping, no device call)."""
    stats = torch.cuda.memory_stats(device_index)
    return tuple(int(stats.get(key, 0)) for key in _MEM_DIAG_KEYS)


class _MemDiag:
    """MEM_DIAG_ENV: the loads' windows (loader threads) and the periodic line (the executor thread)."""

    KINDS = ("in-pass", "parked")

    def __init__(self, interval_s: float = MEM_DIAG_INTERVAL_S):
        self._lock = threading.Lock()
        self._interval = interval_s
        self._since: Optional[Tuple[float, Tuple[int, ...]]] = None
        self._loads = self._empty()

    @staticmethod
    def _empty():
        return {kind: [0, 0, [0] * len(_MEM_DIAG_KEYS)] for kind in _MemDiag.KINDS}

    def window(self, kind: str, before: Tuple[int, ...], after: Tuple[int, ...]) -> None:
        delta = [b - a for a, b in zip(before, after)]
        with self._lock:
            entry = self._loads[kind]
            entry[0] += 1
            if any(delta):
                entry[1] += 1
                entry[2] = [x + d for x, d in zip(entry[2], delta)]

    def report(self, device_index: int, now: float) -> Optional[str]:
        if self._since is not None and now - self._since[0] < self._interval:
            return None
        counters = _memory_counters(device_index)
        if self._since is None:
            self._since = (now, counters)
            return None
        began, before = self._since
        self._since = (now, counters)
        with self._lock:
            loads, self._loads = self._loads, self._empty()
        delta = [b - a for a, b in zip(before, counters)]

        def part(kind):
            n, hit, d = loads[kind]
            return f"{kind} {hit} of {n} saw any (frees +{d[0]}, syncs +{d[1]}, retries +{d[2]}, OOMs +{d[3]})"

        return (
            f"memory over {now - began:.0f} s: device frees +{delta[0]}, all-stream syncs +{delta[1]}, alloc retries "
            f"+{delta[2]}, OOMs +{delta[3]}; inside loads: {part('in-pass')}, {part('parked')}"
        )


class _LandingFirstQueue(Queue):
    """The loader threads' queue: first in, first out, except that a load its pass computes over in flight (a
    landing-gate ticket, the item's fifth field) goes ahead of every parked load. A rank's lockstep forward waits for
    it, while a parked load's request only waits outside the batch."""

    def _init(self, maxsize):
        super()._init(maxsize)
        self._ahead = 0  # ticketed items at the head of the deque

    def _put(self, item):
        if item is not None and len(item) > 4 and item[4] is not None:
            self.queue.insert(self._ahead, item)
            self._ahead += 1
        else:
            self.queue.append(item)

    def _get(self):
        if self._ahead:
            self._ahead -= 1
        return self.queue.popleft()


class _PoolLanded:
    """What `_drain_pool_loads` reports for a load the pool says landed (CtxPool.load's `landed`, landed-after-H2D)."""

    ok = True
    reoffer = False


_POOL_LANDED = _PoolLanded()


class _PageWaits:
    """What one asynchronous load waits for under LOAD_WAIT_PAGES_ENV: the ready events of the pages it writes.

    KVCacheManagerV2 page-storage snapshots, taken on the executor thread when the load is queued. A snapshot is an
    independent copy (its events are shared payloads, not the request's live state), so another thread may queue its
    waits; each page's event completes when the page's previous users are done. The snapshot covers every page of
    the request's layer group, a superset of the pages the load writes, so a wait is never missing.
    """

    __slots__ = ("snapshots",)

    def __init__(self, snapshots) -> None:
        self.snapshots = list(snapshots)

    def queue_on(self, cuda_stream: int) -> None:
        """Make the work queued on `cuda_stream` after this call wait for the pages' previous users (no CPU block)."""
        for snapshot in self.snapshots:
            snapshot.wait_ready(cuda_stream)

    def event_on(self, stream: "torch.cuda.Stream") -> "torch.cuda.Event":
        """An event on `stream` that completes once the pages' previous users are done, for a consumer that takes an
        event (a peer or pool loader)."""
        self.queue_on(int(stream.cuda_stream))
        event = torch.cuda.Event()
        event.record(stream)
        return event


def _snapshots_cover(snapshots: Dict[int, object], targets: Dict[int, Set[int]]) -> bool:
    """Whether every page a load writes ({layer group: page indices}) is in its request's page-storage snapshot of
    that group: the condition for a load to wait for the snapshots' ready events instead of the executor stream
    (LOAD_WAIT_PAGES_ENV), so that no page it writes is left out of the waits."""
    for group, pages in targets.items():
        snapshot = snapshots.get(group)
        if snapshot is None or not pages.issubset(snapshot.base_page_indices):
            return False
    return True


def _batched(items: Sequence, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _stream_handle(stream: Optional[torch.cuda.Stream]) -> int:
    """The raw CUDA stream handle behind a torch stream.

    `None` maps to 0, the default stream, which is what the runtime passes when
    it has no stream of its own to offer.
    """
    if stream is None:
        return 0
    return int(stream.cuda_stream)


class _LoadStats:
    """The loader thread's running totals, reported once per `LOAD_STATS_INTERVAL`."""

    def __init__(self):
        self._reset(time.monotonic())

    def _reset(self, now: float) -> None:
        self.since = now
        self.loads = self.pages = self.loaded_bytes = 0
        self.busy = self.waited = self.max_wait = 0.0
        self.split_n = 0
        self.ready_ms = self.get_ms = self.h2d_ms = 0.0
        # LOAD_WAIT_PAGES_ENV: loads that waited for their pages only; of those split, how many still found a previous
        # user of one of their pages running (ready-wait > 1 ms) and the longest such wait.
        self.page_waits = self.page_split_n = self.page_waited = 0
        self.page_ready_max_ms = 0.0
        # The loader thread's own CPU time per load (time.thread_time): the host work that competes with the executor
        # thread for the interpreter while it runs.
        self.cpu_s = self.cpu_max_s = 0.0
        self.landed = self.lost_claims = 0

    def add_split(self, ready_ms: float, get_ms: float, h2d_ms: float, page_wait: bool = False) -> None:
        """Count one load's split (LOAD_SPLIT_ENV); reported with the next interval's line."""
        self.split_n += 1
        self.ready_ms += ready_ms
        self.get_ms += get_ms
        self.h2d_ms += h2d_ms
        if page_wait:
            self.page_split_n += 1
            self.page_waited += int(ready_ms > 1.0)
            self.page_ready_max_ms = max(self.page_ready_max_ms, ready_ms)

    def add(self, pages: int, loaded_bytes: int, wait: float, busy: float) -> Optional[str]:
        """Count one load; past the interval, return the report and start a new one."""
        self.loads += 1
        self.pages += pages
        self.loaded_bytes += loaded_bytes
        self.busy += busy
        self.waited += wait
        self.max_wait = max(self.max_wait, wait)
        now = time.monotonic()
        elapsed = now - self.since
        if elapsed < LOAD_STATS_INTERVAL:
            return None
        report = (
            f"{self.loads} loads, {self.pages} pages, {self.loaded_bytes / (1 << 30):.2f} GiB "
            f"in {elapsed:.0f}s ({self.busy:.1f}s busy, "
            f"{self.loaded_bytes / (1 << 30) / max(self.busy, 1e-9):.1f} GiB/s while busy); "
            f"queue wait mean {self.waited / self.loads:.3f}s max {self.max_wait:.3f}s"
        )
        if self.split_n:
            n = self.split_n
            report += (
                f"; split over {n} loads (per load, ms): ready-wait {self.ready_ms / n:.1f}, get {self.get_ms / n:.1f}, "
                f"H2D {self.h2d_ms / n:.1f}, busy {1000.0 * self.busy / max(self.loads, 1):.1f}"
            )
        report += (
            f"; loader CPU per load mean {1000.0 * self.cpu_s / max(self.loads, 1):.1f} ms, max "
            f"{1000.0 * self.cpu_max_s:.1f} ms"
        )
        if self.landed or self.lost_claims:
            report += (f"; landing gate: {self.landed} landed in flight, {self.lost_claims} lost to the watchdog or "
                       "the waiting executor")
        if self.page_waits:
            report += f"; {self.page_waits} waited for their pages only"
            if self.page_split_n:
                report += (
                    f" ({self.page_waited} of {self.page_split_n} split found a previous page user still running, "
                    f"longest {self.page_ready_max_ms:.1f} ms)"
                )
        self._reset(now)
        return report


class _SaveStats:
    """The save thread's running totals, reported once per `LOAD_STATS_INTERVAL`.

    Copy-on-save items also split the time from their hand-over to their landing (the time their ring range is held)
    into: until their copy was done (the host's lead over the GPU), from then until the save thread took them up (a
    real backlog behind earlier items), and the put. The plain queue wait mixes the first two.
    """

    def __init__(self):
        self._reset(time.monotonic())

    def _reset(self, now: float) -> None:
        self.since = now
        self.batches = self.written = self.present = self.written_bytes = 0
        self.busy = self.waited = self.max_wait = self.cpu = 0.0
        self.split: List[Tuple[float, float, float]] = []

    def add(
        self, written: int, present: int, written_bytes: int, wait: float, busy: float, cpu: float = 0.0,
        split: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[str]:
        """Count one queued save; past the interval, return the report and start a new one.

        `cpu` is the save thread's own CPU time for the save (time.thread_time): an upper bound of the time it held
        the GIL, which is what can delay the executor thread's launches. `split`: a copy-on-save item's (until its
        copy was done, backlog, put) seconds.
        """
        if split is not None:
            self.split.append(split)
        self.cpu += cpu
        self.batches += 1
        self.written += written
        self.present += present
        self.written_bytes += written_bytes
        self.busy += busy
        self.waited += wait
        self.max_wait = max(self.max_wait, wait)
        now = time.monotonic()
        elapsed = now - self.since
        if elapsed < LOAD_STATS_INTERVAL:
            return None
        report = (
            f"{self.batches} batches, {self.written} pages written ({self.written_bytes / (1 << 30):.2f} GiB), "
            f"{self.present} already stored, in {elapsed:.0f}s ({self.busy:.1f}s busy, {self.cpu:.1f}s thread cpu); "
            f"queue wait mean {self.waited / self.batches:.3f}s max {self.max_wait:.3f}s"
        )
        if self.split:
            ready, backlog, put = (sorted(column) for column in zip(*self.split))
            n = len(self.split)
            report += (
                f"; per copy-on-save item ({n}): copy done after {sum(ready) / n:.3f}s (max {ready[-1]:.3f}s), "
                f"backlog {sum(backlog) / n:.3f}s (max {backlog[-1]:.3f}s, {sum(b > 0.5 for b in backlog)} over 0.5s, "
                f"{sum(b > 1.0 for b in backlog)} over 1s), put {sum(put) / n:.3f}s (max {put[-1]:.3f}s)"
            )
        self._reset(now)
        return report


class _LookupStats:
    """Lookup outcomes on the leader, reported once per `LOAD_STATS_INTERVAL`.

    full: the window at the full-attention hit's end is stored. rewound: one within the rewind is. recovered: an
    earlier end found by the fallback. window_miss: full-attention blocks but no usable window. fa_miss: not even
    the first full-attention block.
    """

    OUTCOMES = ("full", "rewound", "recovered", "window_miss", "fa_miss")

    def __init__(self):
        self._reset(time.monotonic())

    def _reset(self, now: float) -> None:
        self.since = now
        self.counts = dict.fromkeys(self.OUTCOMES, 0)
        self.hit_blocks = self.lost_blocks = 0
        self.probe_seconds = 0.0
        self.max_probe = 0.0

    def add(
        self, outcome: str, hit_blocks: int, lost_blocks: int, probe_seconds: float
    ) -> Optional[str]:
        self.counts[outcome] += 1
        self.hit_blocks += hit_blocks
        self.lost_blocks += lost_blocks
        self.probe_seconds += probe_seconds
        self.max_probe = max(self.max_probe, probe_seconds)
        now = time.monotonic()
        elapsed = now - self.since
        if elapsed < LOAD_STATS_INTERVAL:
            return None
        total = sum(self.counts.values())
        report = (
            f"{total} lookups ("
            + ", ".join(f"{name} {count}" for name, count in self.counts.items())
            + f"), {self.hit_blocks} blocks hit, {self.lost_blocks} blocks behind the full-attention hit lost, "
            f"probe mean {self.probe_seconds / max(1, total) * 1e3:.1f}ms max {self.max_probe * 1e3:.1f}ms "
            f"in {elapsed:.0f}s"
        )
        self._reset(now)
        return report


@dataclass(frozen=True)
class PrefixHit:
    """How far a request can resume from the store, and what backs it."""

    #: Leading candidate blocks the store can replay.
    blocks: int
    #: Per sliding-window group, the first block from which the store holds
    #: every page up to the hit's end. A replay the runtime cuts short reads its
    #: window from further back, which is sound only down to this block.
    window_present_from: Dict[int, int] = field(default_factory=dict)
    #: For the pool ledger only (not compared): the lookup's outcome (`_LookupStats.OUTCOMES`, or "probe_failed"),
    #: where the full-attention hit ends (absolute block), and the window pages stored / needed at that end.
    outcome: str = field(default="", compare=False)
    fa_end: int = field(default=-1, compare=False)
    end_window: Tuple[int, int] = field(default=(0, 0), compare=False)


def _live_blocks(sinks: int, stale_end: int, lo: int, hi: int) -> List[int]:
    """Block ordinals in ``[lo, hi)`` a window still reads: its sinks and its tail."""
    return [*range(lo, min(sinks, hi)), *range(max(lo, sinks, stale_end), hi)]


class _LoadStamps:
    """TRTLLM_KV_POOL_REQ_TIMELINE: a pool loader thread's GPU timing marks on its stream (CtxPool.load's `stamps`):
    three timing events (no BlockingSync) made once, at the loader's start, and re-recorded for every load -- a
    loader runs one load at a time. `read` (once the copies ran): gpu_wait_ms, from "issue" to "start" (the stream's
    wait for the pages' previous owner), and gpu_copy_ms, from "start" to "end" (the copies)."""

    NAMES = ("issue", "start", "end")

    def __init__(self, stream):
        self.stream = stream
        self.events = {name: torch.cuda.Event(enable_timing=True) for name in self.NAMES}
        self.marked: set = set()

    def mark(self, name: str) -> None:
        self.events[name].record(self.stream)
        self.marked.add(name)

    def read(self) -> Dict[str, float]:
        if self.marked != set(self.NAMES):
            return {}
        self.marked = set()
        self.events["end"].synchronize()  # right behind the copies the loader already waited for
        return {"gpu_wait_ms": self.events["issue"].elapsed_time(self.events["start"]),
                "gpu_copy_ms": self.events["start"].elapsed_time(self.events["end"])}


class MooncakeStoreConnectorWorker(KvCacheConnectorWorker):
    """Moves KV pages between this rank's GPU cache and the Mooncake pool."""

    #: Owner-local under attention DP: each rank's worker moves its own
    #: requests' pages, which hold every KV head, so keys name no rank.
    supports_attention_dp = True
    #: The unified KV pool (KV_POOL_ENV): set by `__init__`; class-level so a worker assembled without it is off.
    _kv_pool_mode = None
    kv_pool = None
    #: Whether this rank's pool started (its layout registered) and whether it closed since: a request freed before
    #: it started -- the engine's warmup and CUDA-graph dummy requests -- held nothing of it (`pre_pool_resets`,
    #: counted by the leader's `request_reset`, carried into the pool's counts when it starts), and nothing is
    #: released after it closed (`closed_pool_resets`).
    kv_pool_registered = False
    kv_pool_closed = False
    pre_pool_resets = 0
    closed_pool_resets = 0
    _pool_reoffer = frozenset()
    _reference_arm = False
    #: The executor's host phase timer (TLLM_HOST_PHASE_TIMING), or None: times this worker's page-wait snapshots.
    host_timer = None
    #: REFERENCE_EVIDENCE_ENV (reference_evidence.py): the evidence log and the device-page claim table, or None.
    _evidence = None
    _evidence_claims = None

    def __init__(self, llm_args: TorchLlmArgs):
        super().__init__(llm_args)

        validate_llm_args(llm_args)
        self._config = MooncakeStoreConnectorConfig.resolve(llm_args)
        # Where this rank records the segment it mounts. `None` when the
        # deployment named no directory, which only makes the run
        # unreportable; see `ledger.record_segment`.
        pool = pool_config(llm_args)
        self._run_dir = pool.run_dir if pool is not None else None
        self._rank = mpi_rank()
        self._world_size = mpi_world_size()
        # The engine's tokens a pass at most: pool mode's FA write-ahead covers one pass (kv_pool FA_AHEAD_ENV).
        self._max_num_tokens = getattr(llm_args, "max_num_tokens", None)
        # The shard of the KV this rank's pages hold, as the key names it. Under
        # tensor parallelism rank r of W holds heads of shard r, so pages are
        # keyed per shard and a prefix is whole only when all W are stored.
        # Under attention DP every rank holds all KV heads of the requests it
        # owns, so its pages are whole pages: one shard (0 of 1), and a page
        # stored by any rank -- or any server sharing the namespace -- serves
        # every rank. (Same namespace as a TP1 server of the same checkpoint,
        # whose pages are byte-compatible.)
        self._attention_dp = bool(getattr(llm_args, "enable_attention_dp", False))
        if self._attention_dp:
            self._shard_rank, self._shard_world = 0, 1
        else:
            self._shard_rank, self._shard_world = self._rank, self._world_size
        self._model_key = self._config.resolve_model_key(llm_args.model)
        self._compression_configured = (
            getattr(llm_args, "kv_cache_compression_config", None) is not None
        )

        self._addressing: Optional[PageAddressing] = None
        # Namespaces for this rank, used for both directions of transfer.
        self._namespaces: Dict[int, KeyNamespace] = {}
        # The same namespaces for every rank. A prefix is only reusable when all
        # shards of it are present, so a lookup has to ask about all of them.
        self._peer_namespaces: Dict[int, Tuple[KeyNamespace, ...]] = {}
        # The cache's own life cycle per sliding-window group, which decides
        # the blocks such a group still reads at a given history length.
        self._life_cycles: Dict[int, AttnLifeCycle] = {}

        # Checked before the segment is mounted, since the kernel answers an
        # unaffordable total by killing the process rather than by failing the
        # allocation.
        # No loader threads, and no staging pools for them, when reserved prefixes load synchronously.
        self._num_load_threads = (
            _load_thread_count()
            if self._config.role.loads and os.environ.get(SYNC_LOAD_ENV, "0") != "1"
            else 0
        )
        # A sliding-window layout is served through prefix reservations only; see register_kv_cache_layout.
        self._prefix_aware_scheduling = bool(
            getattr(
                getattr(llm_args, "scheduler_config", None), "enable_prefix_aware_scheduling", True
            )
        )
        # Save threads, each with a staging pool and stream of its own (SAVE_THREADS_ENV).
        self._num_save_threads = _save_thread_count() if self._config.role.saves else 0
        # Copy-on-save: one pinned ring per saving rank instead of the save threads' staging pools.
        self._copy_on_save = bool(self._config.role.saves) and copy_on_save_enabled()
        self._copy_on_save_wait = self._copy_on_save and os.environ.get(COPY_ON_SAVE_WAIT_ENV, "0") == "1"
        self._copy_on_save_split = self._copy_on_save_wait and os.environ.get(COPY_ON_SAVE_SPLIT_ENV, "0") == "1"
        self._blocking_save_wait = os.environ.get(BLOCKING_SAVE_WAIT_ENV, "0") == "1"
        self._snapshot_bytes = (
            int(float(os.environ.get(COPY_ON_SAVE_GIB_ENV, DEFAULT_COPY_ON_SAVE_GIB)) * (1 << 30))
            if self._copy_on_save
            else 0
        )
        if os.environ.get(DROP_PAGE_CACHE_ENV, "0") == "1" and self._config.global_segment_size > 0:
            dropped = drop_checkpoint_page_cache(str(getattr(llm_args, "model", "") or ""))
            if dropped is not None:
                logger.info(
                    f"mooncake-store rank {self._rank}: dropped the checkpoint page cache before mounting the segment "
                    f"({dropped[0]} files, {dropped[1] / (1 << 30):.1f} GiB, {dropped[2]:.1f} s; {DROP_PAGE_CACHE_ENV})"
                )
        #: The unified KV pool (KV_POOL_ENV): its mode, None while off; `kv_pool` is this rank's context pool
        #: (kv_pool/ctx_side.CtxPool), started at layout registration.
        self._kv_pool_mode = kv_pool_mode()
        self.kv_pool = None
        #: Pool loads that failed in a way a fresh lookup may well serve (`reoffer_after_failed_load`).
        self._pool_reoffer: Set[int] = set()
        self._reference_arm = kv_pool_reference()
        if getattr(self, "_kv_pool_mode", None) is not None and self._reference_arm:
            self._check_kv_pool()
            # The reference arm: the store too, at its share of the capacity, written through by every new end and read
            # only to compare the pool's loads with (no lookup, no store load, no breaker).
            split = float(os.environ.get(REF_SPLIT_ENV, "0.5") or 0.5)
            if not 0.0 < split <= 1.0:
                raise ValueError(f"{REF_SPLIT_ENV}={split}: the store's share of its capacity, in (0, 1]")
            config = replace(
                self._config, global_segment_size=int(self._config.global_segment_size * split)
            )
            self._store, self._segment_host = _open_store(config)
            record_segment(
                self._run_dir,
                host=self._segment_host,
                rank=self._rank,
                segment_size=config.global_segment_size,
                role=self._config.role.value,
                model_key=self._model_key,
            )
        elif getattr(self, "_kv_pool_mode", None) is not None:
            self._check_kv_pool()
            # The pool replaces the store: no Mooncake client, no segment of this rank, no breaker over it.
            self._store, self._segment_host = None, None
        else:
            validate_node_budget(
                self._config,
                load_threads=self._num_load_threads,
                save_threads=max(1, self._num_save_threads),
                save_pinned_bytes=self._snapshot_bytes if self._copy_on_save else None,
            )

            self._store, self._segment_host = _open_store(self._config)
            record_segment(
                self._run_dir,
                host=self._segment_host,
                rank=self._rank,
                segment_size=self._config.global_segment_size,
                role=self._config.role.value,
                model_key=self._model_key,
            )
        #: Job-wide circuit breaker for store loads (store_health.py; BREAKER_ENV), on loading ranks; the startup
        #: self-test (SELFTEST_ENV) runs at the end of `register_kv_cache_layout`.
        self._breaker: Optional[LoadBreaker] = (
            LoadBreaker(self._store, self._rank, os.uname().nodename)
            if self._config.role.loads and not self._config.capacity_only and self._kv_pool_mode is None
            else None
        )
        self._selftest: Optional[StoreSelfTest] = None
        #: DIAGNOSTIC (put_verify.py, TRTLLM_MOONCAKE_STORE_PUT_VERIFY): read-after-write of sampled puts; created at
        #: the end of `register_kv_cache_layout`, after the HBM lend.
        self._put_verifier: Optional[PutVerifier] = None

        self._save_queue: "Queue[Optional[Tuple[torch.cuda.Event, List[RequestTransfers]]]]" = (
            Queue()
        )
        # The save threads, one by default; they share the queue above.
        self._save_threads: List[threading.Thread] = []
        self._save_lock = threading.Lock()
        # Host staging, when the pool cannot register device memory.
        self._load_staging: Optional[HostStagingPool] = None
        # One staging pool per save thread; `_save_staging` and `_save_stream`
        # are the first thread's.
        self._save_stagings: List[HostStagingPool] = []
        self._save_staging: Optional[HostStagingPool] = None
        self._save_stream: Optional[torch.cuda.Stream] = None
        # Copy-on-save: the ring, the stream its copies run on, and the stats line.
        self._snapshot_ring: Optional[HostSnapshotRing] = None
        self._snapshot_stream: Optional[torch.cuda.Stream] = None
        #: NONFINITE_SCAN_ENV totals: fork snapshots scanned / refused, prefix loads scanned / with non-finite window
        #: pages, and the non-finite elements those held (guarded by _scan_lock; logged by _maybe_report_scans).
        self._nonfinite_scan = nonfinite_scan_enabled()
        self._kv_element_size = 0
        self._region_elements: Dict[int, List[int]] = {}
        #: TOMBSTONE_ENV: a registered pinned 8-byte source for tombstone puts (allocated with the first one).
        self._tombstones = tombstones_requested()
        self._tombstone_buffer: Optional[torch.Tensor] = None
        self._tombstone_lock = threading.Lock()
        #: Whether this rank has seen TOMBSTONE_MARKER (latched), and when it may poll for it next.
        self._tombstones_seen = False
        self._tombstone_poll_at = 0.0
        #: CHECKSUM_ENV, decided at layout registration: regions per page in the sums table (the most any group has),
        #: the bytes of the in-object trailer (0 with receipts: page objects are exactly their payload), whether the
        #: sums travel in receipts (RECEIPTS_ENV), the ring bytes reserved after each page (the trailer, or the
        #: receipt's source), and the ReplicateConfig receipts are put with (None: the binding's default).
        self._checksum = False
        self._trailer_regions = 0
        self._trailer_bytes = 0
        self._receipts = False
        self._ring_tail = 0
        self._receipt_config = None
        self._receipt_pinned = False
        self._scan_lock = threading.Lock()
        self._scan_totals = {"saves": 0, "saves_bad": 0, "save_pages_bad": 0, "save_bytes": 0, "forks": 0,
                             "forks_refused": 0, "loads": 0, "loads_bad": 0, "load_pages_bad": 0, "load_bytes": 0,
                             "ck_pages": 0, "ck_mismatch_pages": 0, "ck_mismatch_loads": 0, "ck_unverified": 0,
                             "rc_written": 0, "rc_put_failed": 0, "rc_probe_failed": 0, "rc_reput": 0,
                             "rc_reput_failed": 0, "rc_confirm_failed": 0, "rc_unsummed": 0, "unverified_receipt": 0,
                             "unverified_receipt_loads": 0}
        self._scan_reported: Tuple[int, ...] = ()
        self._scan_report_at = time.monotonic()
        #: Keys a load found non-finite whose removal the pool refused (leased) or that may come back: the next save
        #: of the same key on this rank removes and rewrites it with its scanned bytes instead of the dedupe keeping
        #: the poisoned object (bounded; oldest forgotten first).
        self._bad_keys: "OrderedDict[str, None]" = OrderedDict()
        #: LOAD_COOLDOWN_ENV: keys of failed loads this rank's lookups skip until (monotonic s), oldest first; lookups
        #: they made answer absent without asking the pool (`_cooling`).
        self._cooldown_s = max(0.0, float(os.environ.get(LOAD_COOLDOWN_ENV, DEFAULT_LOAD_COOLDOWN_S)))
        self._cooldown_lock = threading.Lock()
        self._load_cooldown: "OrderedDict[str, float]" = OrderedDict()
        self._cooldown_skips = 0
        #: (due, key, tries) of failed loads' keys whose removal a lease refused (`_retry_failed_removals`).
        self._failed_removals: "deque[Tuple[float, str, int]]" = deque()
        #: RECEIPTS_ENV: region sums of pages this rank saved, by hash(key) (`_receipt_evidence`; SAVED_SUMS_CAP).
        self._saved_sums: "OrderedDict[int, Tuple[int, ...]]" = OrderedDict()
        #: Keys whose tombstone this rank found and whose object it removed for a rewrite (save thread).
        self._rewritten_tombstones: set = set()
        self._snapshot_stats = _SnapshotStats(waits=self._copy_on_save_wait, pieces=self._copy_on_save_split)
        #: COPY_ON_SAVE_WAIT_ENV: passes that still dropped pages (larger than the ring, or no room within the timeout).
        self._wait_failures = 0
        #: Pool ledger: per request whose pages the ring cut, [window pages dropped from its prompt-end pass, its other
        #: pages dropped from that pass, window pages dropped from earlier passes (rewind tail), full-attention pages
        #: dropped from earlier passes, removals withheld]. Written on the executor thread (drop path only), read by
        #: the request's prompt-end save line on the save thread.
        self._ledger_drops: Dict[int, List[int]] = {}
        self._ledger = os.environ.get(LEDGER_ENV, "1") != "0"
        # This rank's device, captured on the executor thread; see _drain_saves.
        self._device_index: Optional[int] = None
        # Pages per store call. Staging narrows this to the slots it can afford.
        self._batch_size = self._config.transfer_batch_size
        # Save submissions still in flight, per request.
        self._outstanding_saves: Dict[int, int] = defaultdict(int)
        #: Pool-evictor endpoint descriptors whose request still has saves in flight, and requests one of whose save
        #: items did not store every page (guarded by `_save_lock`). `endpoint_publisher(endpoint, clean)` is called
        #: on a save thread once a request's last save is done; None (no evictor) drops them.
        self._endpoints_waiting: Dict[int, object] = {}
        self._endpoint_unclean: Set[int] = set()
        self.endpoint_publisher = None
        # Requests the runtime has told us are done producing KV. Their pages
        # stay pinned until we report them back through `get_finished`.
        self._closed_requests: Set[int] = set()
        # Why the save thread never reached its transfer loop, read back by
        # `register_kv_cache_layout`. A failure inside the loop is dropped
        # there instead.
        self._save_startup_error: Optional[BaseException] = None
        # Asynchronous prefix loads run on threads of their own, each with its
        # own staging slots and stream, while their requests wait outside the
        # batch. The threads share one queue.
        #: (reservation, transfers, what the scatters wait for -- an executor-stream event, or the pages' own events
        #: under LOAD_WAIT_PAGES_ENV --, the time queued, and the load's landing-gate ticket or None); ticketed loads
        #: first (`_LandingFirstQueue`).
        self._load_queue: "Queue[Optional[Tuple[int, RequestTransfers, object, float, object]]]" = (
            _LandingFirstQueue()
        )
        self._load_threads: List[threading.Thread] = []
        self._load_startup_error: Optional[BaseException] = None
        self._async_load_stagings: List[HostStagingPool] = []
        self._load_wait_pages = os.environ.get(LOAD_WAIT_PAGES_ENV, "0") == "1"
        #: LOAD_WAIT_PAGES_ENV: (request id, layer group ids) -> {layer group id: page-storage snapshot} or None.
        self._page_ready_source: Optional[Callable[[int, Sequence[int]], Optional[Dict[int, object]]]] = None
        #: Loads that fell back to the executor-stream event under the knob, by reason (under `_load_lock`).
        self._page_wait_fallbacks: Dict[str, int] = defaultdict(int)
        #: The hang dump's view of the loader threads (`loader_state`, `loader_streams`): each one's stream and its last
        #: step (step, since, reservation, landing pass), by loader index; plain assignments, read without a lock.
        self._loader_streams: Dict[int, torch.cuda.Stream] = {}
        self._loader_steps: Dict[int, Tuple[str, float, Optional[int], Optional[int]]] = {}
        #: The executor's landing gate (`set_landing_gate`) and its watchdog thread.
        self._landing_gate = None
        self._landing_watchdog: Optional[threading.Thread] = None
        self._landing_watchdog_stop: Optional[threading.Event] = None
        #: In-pass loads (executor thread): the tickets the connector manager issued for the next `start_load_kv`, by
        #: reservation, and the ticket of each request whose load its passes compute over, by request, until the
        #: manager settles it (`forget_landing`). A save queued for such a request carries its ticket, and the save
        #: thread drops the save if that load failed (`_landing_doomed`).
        self._landing_tickets: Dict[int, object] = {}
        self._landing_by_request: Dict[int, object] = {}
        #: Fetch-at-bind step 1 (landing_gate.FETCH_AT_BIND_ENV, `set_landing_gate`): the tickets this worker opened,
        #: in no pass, for the loads it queued parked since the connector manager last took them
        #: (`take_opened_landings`).
        self._fetch_at_bind = False
        self._opened_landings: Dict[int, object] = {}
        #: The unified pool's landed-after-H2D mode (CtxPool.landed_after_h2d): the requests whose pool load this
        #: worker queued since the executor last took them (`take_verdict_loads`), so that it holds their block
        #: commits until their load's read-back verdict.
        self._verdict_loads: List[int] = []
        #: The unified pool's landed-after-H2D mode (CtxPool.landed_after_h2d): per request, the completion events of
        #: page reads still running on a loader stream (the load's read-back, `after_readback`), which the executor
        #: joins into its stream before it frees or slides any of the request's pages (`join_pending_page_reads`).
        self._pending_page_reads: Dict[int, List[object]] = {}
        #: SAVE_ASYNC_ENV: the copy events of the save passes the pool's planner ran since the executor's last join
        self._async_save_lock = threading.Lock()
        self._async_save_events: List[object] = []
        #: Saves dropped because their request's in-pass load failed: [items, pages, requests] (under `_save_lock`).
        self._landing_dropped = [0, 0, 0]
        #: MEM_DIAG_ENV: the allocator diagnostics of the load path, or None.
        self._mem_diag: Optional[_MemDiag] = _MemDiag() if os.environ.get(MEM_DIAG_ENV, "0") == "1" else None
        self._window_fallback = os.environ.get(WINDOW_FALLBACK_ENV, "1") != "0"
        self._lookup_stats = _LookupStats()
        self._probe_chunk = int(os.environ.get(PROBE_CHUNK_ENV, DEFAULT_PROBE_CHUNK))
        # Lookups run on the leader's scheduler, so only a loading role probes.
        self._probe_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=PROBE_THREADS, thread_name_prefix=f"mooncake-store-probe-{self._rank}"
            )
            if self._config.role.loads and self._probe_chunk > 0 and self._kv_pool_mode is None
            else None
        )
        self._load_lock = threading.Lock()
        self._load_retries = max(0, int(os.environ.get(LOAD_RETRIES_ENV, DEFAULT_LOAD_RETRIES)))
        # Reservations whose pages landed, until `get_finished_prefix_loads`.
        self._finished_prefix_loads: List[int] = []
        # Reservations whose asynchronous load failed (restart mode), until
        # `get_failed_prefix_loads`.
        self._failed_prefix_loads: List[int] = []
        self._restart_failed_loads = os.environ.get(RESTART_FAILED_LOADS_ENV, "0") == "1"
        # The loader thread's first failure, raised on the executor thread.
        self._load_error: Optional[BaseException] = None

        # Superseded endpoint windows awaiting removal: a heap of (due time,
        # sequence, keys), drained by the GC thread.
        self._endpoint_gc = os.environ.get(ENDPOINT_GC_ENV, "0") == "1"
        self._endpoint_gc_delay = float(
            os.environ.get(ENDPOINT_GC_DELAY_ENV, DEFAULT_ENDPOINT_GC_DELAY_S)
        )
        #: (due time, sequence, keys, attempt, the request each key's removal came from).
        self._gc_heap: List[Tuple[float, int, List[str], int, List[Optional[int]]]] = []
        self._gc_lease_aware = os.environ.get(ENDPOINT_GC_LEASE_AWARE_ENV, "0") == "1"
        self._gc_retries = max(
            0, int(os.environ.get(ENDPOINT_GC_RETRIES_ENV, DEFAULT_ENDPOINT_GC_RETRIES))
        )
        self._gc_seq = 0
        self._gc_cond = threading.Condition()
        self._gc_thread: Optional[threading.Thread] = None
        self._gc_stop = False
        self._gc_stats = {
            "queued": 0, "removed": 0, "refused": 0, "errors": 0, "retried": 0, "gone": 0, "gave_up": 0,
            "withheld": 0,
        }
        #: Whether the first removal kept back because its new end was not fully stored was logged (engagement).
        self._gc_withheld_logged = False
        self._gc_last_report = time.monotonic()
        digest_dir = os.environ.get(DIGEST_DIR_ENV)
        self._digest_file = None
        self._digest_lock = threading.Lock()
        if digest_dir:
            os.makedirs(digest_dir, exist_ok=True)
            self._digest_file = open(
                os.path.join(
                    digest_dir, f"pages_{os.uname().nodename}_r{self._rank}_{os.getpid()}.txt"
                ),
                "a",
                buffering=1,
            )

        digest2_dir = os.environ.get(DIGEST2_DIR_ENV)
        self._dg2 = None
        self._dg2_lock = threading.Lock()
        self._dg2_sample = max(1, int(os.environ.get(DIGEST2_SAMPLE_ENV, "64")))
        # (layer group, page index) -> [(request, kind, block hash, t)] of the saves and loads holding it.
        self._claims: Dict[Tuple[int, int], List[Tuple[int, str, bytes, float]]] = defaultdict(list)
        self._alias_count = 0
        if digest2_dir:
            os.makedirs(digest2_dir, exist_ok=True)
            self._dg2 = open(
                os.path.join(digest2_dir, f"dg2_{os.uname().nodename}_r{self._rank}_{os.getpid()}.txt"),
                "a",
                buffering=1,
            )

        from .reference_evidence import SlotClaims, open_evidence
        self._evidence = open_evidence(self._rank)
        self._evidence_claims = SlotClaims() if self._evidence is not None else None

        #: HBM this rank lent to the pool (TRTLLM_MOONCAKE_STORE_LEND_HBM, see hbm_lend.py): mounted at the end of
        #: `register_kv_cache_layout`, unmounted and freed by `shutdown`. None unless lending.
        self._hbm_lender: Optional[HbmLender] = None
        #: The intra-worker shared L1 (TRTLLM_KV_L1_PEER, see l1_peer): attached by the executor once every rank of
        #: the worker mapped the others' KV pools; polled from this worker's hooks, peer loads go to its own loader
        #: thread, and `shutdown` stops it after this worker's loader threads. None while off.
        self._l1_peer = None
        #: Failed peer loads (reservation ids) until the manager asks `reoffer_after_failed_load` about them.
        self._peer_failed: Set[int] = set()
        self._peer_poll_failures = 0
        self._peer_load_failures = 0
        #: L1-exclusive pre-saver (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE, l1_exclusive.py), set by
        #: `register_kv_cache_layout`; `l1_presave` is the executor's per-iteration hook. None unless on.
        self.l1_presaver = None
        self.l1_presave = None

        global _LOCAL_WORKER
        _LOCAL_WORKER = self
        _LOCAL_WORKER_READY.set()

        logger.warning(
            f"mooncake-store worker rank {self._rank}/{self._world_size} ready "
            f"(key shard {self._shard_rank}/{self._shard_world}"
            f"{', attention DP: owner-local, rank-independent keys' if self._attention_dp else ''}) "
            f"(role={self._config.role.value}, model_key={self._model_key}, "
            f"master={self._config.master_server_address}, "
            f"segment={self._config.global_segment_size / (1 << 30):.1f} GiB "
            f"on {self._segment_host})"
        )
        if self.capacity_only:
            # Said plainly, since every other sign of a working connector is
            # absent by design and otherwise looks like a broken deployment.
            logger.warning(
                f"mooncake-store worker rank {self._rank}: capacity-only. Its "
                "memory is in the pool and its KV cache is not: no lookups, no "
                "loads, no saves, and no staging buffers pinned for them."
            )

    # ---- registration ----

    @property
    def _save_thread(self) -> Optional[threading.Thread]:
        """The first save thread, or None once none is running."""
        return self._save_threads[0] if self._save_threads else None

    @property
    def capacity_only(self) -> bool:
        """Whether this rank lends memory to the pool and transfers nothing."""
        return self._config.capacity_only

    def register_kv_caches(self, kv_cache_tensor: torch.Tensor):
        """Reject the V1 single-pool registration, unless capacity-only.

        Raises:
            NotImplementedError: Unless capacity-only. V1 supplies block hashes
                over a single flat block space, while this connector keys pages
                per layer group from a hash chain of its own, so running the V2
                addressing against V1 block ids would mislabel pages.
        """
        if self.capacity_only:
            # Nothing is addressed, so which manager describes the cache does
            # not matter.
            return
        raise NotImplementedError(
            "The mooncake-store connector requires KVCacheManagerV2. Set "
            "kv_cache_config.use_kv_cache_manager_v2=True."
        )

    def _warm_scan_kernels(self) -> None:
        """TLLM_MUSESPARK_ROUTER_WARMUP=1 (the serving-kernel warm-up, serving_jit.py): the store's scan kernel
        (`scan_nonfinite`) in every variant this worker launches -- per-region counts with and without the checksum
        (the copy-on-save pass and the post-load scan) and the save's checksum-only pass -- compiled or loaded now,
        not at the first save or load while serving (RW 2146340: the copy-on-save variant was first used 40 minutes
        in). On a scratch region of its own stream; nothing of the pool is read or written.

        Each variant goes out twice, over one region and over two: `scan_nonfinite` hands the kernel the columns of its
        region table, and a one-row table's columns are views at 8-byte offsets (`.contiguous()` keeps a one-element
        slice as it is) where a longer table's are fresh aligned copies, so Triton specializes the two differently
        (RW3 2153145: the one-region warm-up left all three variants to load again for a two-region pass)."""
        if self._device_index is None or not torch.cuda.is_available() or not (self._nonfinite_scan or self._checksum):
            return
        device = torch.device("cuda", self._device_index)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            scratch = torch.zeros(8192, dtype=torch.uint8, device=device)
            counts = torch.zeros(2, dtype=torch.int64, device=device)
            per = torch.zeros(2, dtype=torch.int32, device=device)
            sums = torch.zeros(max(2, self._trailer_regions), dtype=torch.int64, device=device)
            one = [(scratch.data_ptr(), 4096, self._kv_element_size, 0, 0)]
            two = one + [(scratch.data_ptr() + 4096, 4096, self._kv_element_size, 1, 0)]
            for regions in (one, two):
                for with_sums in (True, False) if self._checksum else (False,):
                    scan_nonfinite(regions, counts, self._kv_element_size, stream, per,
                                   sums=sums if with_sums else None, scan=self._nonfinite_scan)
                if self._checksum:
                    scan_nonfinite(regions, sums, 0, stream, sums=sums, scan=False)
        stream.synchronize()

    def register_kv_cache_layout(self, layout: KvCacheLayout) -> None:
        """Register the KV pools with Mooncake and start the save thread."""
        if self._addressing is not None:
            raise RuntimeError("KV cache layout already registered")

        if self.capacity_only:
            # Nothing will ask the store to reach this rank's pages, so the
            # addressing, buffer registration, staging pool and save thread
            # are all skipped.
            logger.warning(
                f"mooncake-store worker rank {self._rank}: capacity-only, so "
                "the KV cache layout is not registered and no page of it is "
                "reachable from the pool."
            )
            return

        reference = getattr(self, "_kv_pool_mode", None) is not None and getattr(self, "_reference_arm", False)
        if getattr(self, "_kv_pool_mode", None) is not None and not reference:
            self._register_kv_pool(layout)
            return

        validate_layout(layout)
        if self._attention_dp:
            # Rank-independent keys are shared by every server in the namespace,
            # so the page format joins the model key (see `layout_digest`).
            self._model_key = f"{self._model_key}~L{layout_digest(layout)}"
        if self._compression_configured:
            # PyExecutor refuses every cache tier below GPU before registering a
            # layout, and a cold-page codec only runs when a page migrates to or
            # from such a tier (KVCM2 StorageManager). So no page this connector
            # reads or writes is ever in the codec's format: the pool holds the
            # device pages' byte image (FP8).
            logger.warning(
                f"mooncake-store worker rank {self._rank}: cold-page codec inert under "
                "mooncake-store (no cold tier): pages are stored and loaded as the device "
                "byte image"
            )
        addressing = PageAddressing(layout)
        # Torch's current device is thread-local, so read it here on the
        # executor thread; the save thread would otherwise see device 0.
        if torch.cuda.is_available():
            self._device_index = torch.cuda.current_device()
        self._decide_checksum(layout)
        if self._receipts:
            # Page objects of a receipt job are byte-for-byte the size of a job without the checksum; the mark keeps
            # either from finding the other's objects (a load that would find no receipt is a miss instead).
            self._model_key = f"{self._model_key}{RECEIPT_KEY_MARK}"
        # Host staging is the only transfer path, which is why
        # stage_through_host is forced True upstream rather than read here.
        self._open_staging(addressing)

        self._addressing = addressing
        self._kv_element_size = torch.tensor([], dtype=layout.dtype).element_size()
        #: Per layer group, the element size of each region in `PageAddressing.buffers` order (0: unknown or mixed
        #: element types -- that region is not scanned).
        self._region_elements = {
            group.layer_group_id: [
                torch.tensor([], dtype=region.dtype).element_size() if getattr(region, "dtype", None) else 0
                for region in group.regions
            ]
            for group in layout.groups
        }
        if self._nonfinite_scan and not any(e for sizes in self._region_elements.values() for e in sizes):
            logger.warning(
                f"mooncake-store rank {self._rank} non-finite scan: the layout reports no region element types, so "
                "nothing is scanned"
            )
        from ...serving_jit import warmup_enabled

        if warmup_enabled():
            self._warm_scan_kernels()
        for layer_group_id in addressing.layer_group_ids:
            # With the trailer the object is the page plus its trailer: keys say so, so objects with and without a
            # trailer never share a key (with receipts `_trailer_bytes` is 0 and RECEIPT_KEY_MARK tells them apart).
            bytes_per_page = addressing.bytes_per_page(layer_group_id) + self._trailer_bytes
            self._namespaces[layer_group_id] = self._namespace(
                self._shard_rank, layer_group_id, bytes_per_page
            )
            self._peer_namespaces[layer_group_id] = tuple(
                self._namespace(rank, layer_group_id, bytes_per_page)
                for rank in range(self._shard_world)
            )
        for group in layout.groups:
            if group.window_size is not None:
                self._life_cycles[group.layer_group_id] = AttnLifeCycle.make(
                    group.window_size, group.num_sink_tokens, layout.tokens_per_block
                )
        if self._life_cycles and self._config.role.loads and not self._prefix_aware_scheduling:
            raise ValueError(
                "The mooncake-store connector serves sliding-window layer groups only through prefix "
                "reservations, which scheduler_config.enable_prefix_aware_scheduling=False turns off. Without "
                "them the runtime can honour a stored prefix only up to a point whose window the lookup never "
                "verified (its fallback when the full offer does not fit), and the load would then read a "
                "window page nothing wrote. Leave enable_prefix_aware_scheduling on."
            )

        if self._config.role.saves:
            started = []
            for index in range(self._num_save_threads):
                # Set once the thread has finished its device and stream setup,
                # whether or not that succeeded.
                event = threading.Event()
                thread = threading.Thread(
                    target=self._drain_saves,
                    args=(index, event),
                    name=f"mooncake-store-save-{self._rank}" + (f"-{index}" if index else ""),
                    daemon=True,
                )
                thread.start()
                self._save_threads.append(thread)
                started.append(event)
            # A thread that cannot bind this rank's device has to fail bringup
            # here, or its requests stay pinned on saves nothing will consume.
            for event in started:
                event.wait()
            with self._save_lock:
                startup_error, self._save_startup_error = self._save_startup_error, None
            if startup_error is not None:
                raise RuntimeError(
                    f"mooncake-store: the save thread for rank {self._rank} "
                    "could not start, so this worker would accept pages it "
                    "could never write to the pool."
                ) from startup_error

        if self._config.role.loads and not reference:  # the reference arm loads through the pool's own threads
            started = []
            for index in range(self._num_load_threads):
                # Set once the thread has finished its device and stream setup,
                # whether or not that succeeded.
                event = threading.Event()
                thread = threading.Thread(
                    target=self._drain_loads,
                    args=(index, event),
                    name=f"mooncake-store-load-{self._rank}-{index}",
                    daemon=True,
                )
                thread.start()
                self._load_threads.append(thread)
                started.append(event)
            # As for the save thread: a loader that cannot bind this rank's
            # device would leave every parked request waiting for good.
            for event in started:
                event.wait()
            with self._load_lock:
                startup_error, self._load_startup_error = self._load_startup_error, None
            if startup_error is not None:
                raise RuntimeError(
                    f"mooncake-store: the load thread for rank {self._rank} "
                    "could not start, so asynchronous prefix loads would never land."
                ) from startup_error

        if reference:
            # The store's save side is up (keys, staging, the copy-on-save ring, the save threads); the pool takes the
            # loads. Nothing of the store's read side -- GC, evictor, L1, HBM lend, self-test -- runs.
            logger.warning(
                f"mooncake-store worker rank {self._rank}: the reference arm's store registered (saves only): "
                f"{addressing.describe()}"
            )
            self._register_kv_pool(layout)
            return

        if self._endpoint_gc and self._config.role.saves and self._life_cycles:
            self._gc_thread = threading.Thread(
                target=self._drain_gc, name=f"mooncake-store-gc-{self._rank}", daemon=True
            )
            self._gc_thread.start()

        if self._config.role.saves:
            # Pool evictor (TRTLLM_MOONCAKE_STORE_EVICTOR, unset = off): the save threads send it each prompt end
            # once all of its request's saves have landed (`_retire_save_item`).
            from .eviction import EndpointPublisher

            self.endpoint_publisher = EndpointPublisher.from_env(self)

        logger.warning(
            f"mooncake-store worker rank {self._rank} registered layout: {addressing.describe()}"
            f"; keys {next(iter(self._namespaces.values())).prefix.rsplit('/lg', 1)[0]}/..."
            f"{'; endpoint GC on' if self._gc_thread is not None else ''}"
            + (
                " (lease-aware; a superseded window is removed only after the pass that stores its request's new end "
                "stored every page it listed)"
                if self._gc_thread is not None and self._gc_lease_aware
                else ""
            )
        )

        if self._config.role.saves:
            from .l1_exclusive import L1Presaver
            from .l1_slots import L1SlotPresaver, slots_engine_selected

            # TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=2: the slot engine (l1_slots.py); =1: the first one.
            engine = L1SlotPresaver if slots_engine_selected() else L1Presaver
            self.l1_presaver = engine.create(self)
            self.l1_presave = self.l1_presaver.presave if self.l1_presaver is not None else None

        if lend_hbm_enabled():
            self._lend_hbm()
        if self._config.role.loads and selftest_enabled():
            self._run_selftest(addressing)
        if self._config.role.saves and self._copy_on_save and put_verify_every() > 0:
            lender = self._hbm_lender
            mounted = getattr(lender, "mounted_range", None) if lender is not None else None
            device_index = self._device_index

            def device_reader(address: int, size: int) -> bytes:
                if device_index is not None:
                    torch.cuda.set_device(device_index)
                return _device_bytes(address, size).numpy().tobytes()

            try:
                hostname = self._store.get_hostname() if hasattr(self._store, "get_hostname") else None
            except Exception:  # noqa: BLE001
                hostname = None
            self._put_verifier = PutVerifier(
                consistent=self._object_consistent,
                store=self._store,
                rank=self._rank,
                every=put_verify_every(),
                max_object_bytes=max(addressing.bytes_per_page(g) for g in addressing.layer_group_ids)
                + self._trailer_bytes,
                lend_range=(int(mounted[0]), int(mounted[1])) if mounted is not None else None,
                device_reader=device_reader,
                hostname=hostname,
            )

    # ---- the unified KV pool (KV_POOL_ENV; kv_pool/ctx_side.py) ----

    def _check_kv_pool(self) -> None:
        """What the pool needs of this worker, refused at construction rather than at the first request."""
        problems = []
        if not self._attention_dp:
            problems.append("attention DP (owner-local requests; the V2 scheduler's gate and the loads are per rank)")
        if self._config.role.loads and self._num_load_threads == 0:
            problems.append(f"asynchronous loads ({SYNC_LOAD_ENV}=1 is refused: a pool load is read back first)")
        if not self._prefix_aware_scheduling:
            problems.append("prefix reservations (scheduler_config.enable_prefix_aware_scheduling)")
        if problems:
            raise ValueError(f"{KV_POOL_ENV}={self._kv_pool_mode} needs " + "; ".join(problems))
        # Copy-on-save addressing (the scheduler forces it too): a pass's pages are copied into the arena in the pass.
        self._copy_on_save = bool(self._config.role.saves)
        if self._copy_on_save and not self._snapshot_bytes:
            # Forced on here, so sized here: the reference arm opens the store's copy-on-save ring with this size.
            gib = float(os.environ.get(COPY_ON_SAVE_GIB_ENV, DEFAULT_COPY_ON_SAVE_GIB))
            self._snapshot_bytes = int(gib * (1 << 30))

    def _register_kv_pool(self, layout: KvCacheLayout) -> None:
        """Pool mode: this rank's context pool takes the layout (kv_pool/ctx_side.start_ctx_pool: the mover's arena,
        the other machines' arenas, the directory's hello) and the pool's loader threads start. None of the store's
        registration -- buffers, staging, save threads, the endpoint GC, the evictor's publisher, the self-tests,
        the HBM lend -- runs."""
        validate_layout(layout)
        addressing = PageAddressing(layout)
        if torch.cuda.is_available():
            self._device_index = torch.cuda.current_device()
        for group in layout.groups:
            if group.window_size is not None:
                self._life_cycles[group.layer_group_id] = AttnLifeCycle.make(
                    group.window_size, group.num_sink_tokens, layout.tokens_per_block
                )
        self._addressing = addressing
        from ...kv_pool.ctx_side import start_ctx_pool

        loaders = max(1, self._num_load_threads) if self._config.role.loads else 0
        self._pool_streams = [torch.cuda.Stream() for _ in range(max(1, loaders))]
        self._snapshot_stream = torch.cuda.Stream()
        self.kv_pool = start_ctx_pool(
            kv_layout=layout,
            device_regions=self._pool_device_regions,
            rank=self._rank,
            device_index=self._device_index,
            load_streams=self._pool_streams,
            save_stream=self._snapshot_stream,
            max_num_tokens=self._max_num_tokens,
        )
        started = []
        for index in range(loaders):
            event = threading.Event()
            thread = threading.Thread(
                target=self._drain_pool_loads,
                args=(index, event),
                name=f"kvpool-load-{self._rank}-{index}",
                daemon=True,
            )
            thread.start()
            self._load_threads.append(thread)
            started.append(event)
        for event in started:
            event.wait()
        with self._load_lock:
            startup_error, self._load_startup_error = self._load_startup_error, None
        if startup_error is not None:
            raise RuntimeError(
                f"mooncake-store: a pool load thread for rank {self._rank} could not start"
            ) from startup_error
        self.kv_pool_registered = True
        counts = getattr(self.kv_pool, "counts", None)  # (a test's stand-in pool may keep none)
        if counts is not None:
            counts["pre_pool_resets"] = self.pre_pool_resets
        logger.warning(
            f"mooncake-store worker rank {self._rank} registered layout with the unified KV pool "
            f"({KV_POOL_ENV}={self._kv_pool_mode}, {loaders} loader threads; {self.pre_pool_resets} requests freed "
            f"before it started, warmup's, held nothing of it): {addressing.describe()}"
        )

    def _reference_compare(self, transfers: RequestTransfers, index: int, witness: Optional[list] = None) -> None:
        """The reference arm: every page a pool load brought, compared byte for byte with the store's copy of the same
        page (written through by the new end that wrote the pool's), host and generation sources alike; on the pool's
        counts as reference_compared / reference_bad / reference_missing (the store had none: evicted at its share).

        `witness` (REFERENCE_EVIDENCE_ENV): [load start, release time or None, guarded checksums or None] -- each
        compared page's evidence goes to the evidence log (`_evidence_page`, `_evidence_compare_end`)."""
        keys, addresses, sizes, _ = self._resolve([transfers])
        staging = self._async_load_stagings[index]
        compared = bad = missing = 0
        first_bad = None
        evidence = self._evidence_compare_start(transfers, keys, sizes, witness) if witness is not None else None
        if evidence is not None:  # the bad pages by why (reference_evidence.classify_bad): the pool's signatures
            from .reference_evidence import REF_CLASSES

            take = getattr(self.kv_pool, "loaded_sigs", None)
            evidence["pool_sigs"] = (take(transfers.request_id) if callable(take) else None) or {}
            evidence["classes"] = dict.fromkeys(REF_CLASSES, 0)
            evidence["first_unexplained"] = None
        for start, (batch_keys, batch_addresses, batch_sizes) in zip(range(0, len(keys), self._batch_size), zip(
            _batched(keys, self._batch_size), _batched(addresses, self._batch_size), _batched(sizes, self._batch_size)
        )):
            targets, target_sizes = describe_batch_for_get(staging, batch_sizes)
            results = list(self._store.batch_get_into_multi_buffers(list(batch_keys), targets, target_sizes))
            for i, key in enumerate(batch_keys):
                result = results[i] if i < len(results) else -1
                if not isinstance(result, int) or result < 0:
                    missing += 1
                    continue
                stored = ctypes.string_at(targets[i][0], target_sizes[i][0])
                loaded = b"".join(
                    _device_bytes(a, n).numpy().tobytes() for a, n in zip(batch_addresses[i], batch_sizes[i])
                )
                compared += 1
                differs = stored[: len(loaded)] != loaded
                if differs:
                    bad += 1
                    first_bad = first_bad or str(key)
                if evidence is not None:
                    self._evidence_page(evidence, start + i, str(key), stored[: len(loaded)], loaded, differs)
        if evidence is not None:
            self._evidence_compare_end(evidence, compared, bad, missing)
            self.kv_pool.note_reference(compared, bad, missing, first_bad, evidence["classes"],
                                        evidence["first_unexplained"])
        else:
            self.kv_pool.note_reference(compared, bad, missing, first_bad)

    # ---- REFERENCE_EVIDENCE_ENV (reference_evidence.py): which copy of a page is wrong ----

    def _evidence_regions(self, group: int) -> List[Tuple[int, str, int]]:
        """(bytes, element, buffers) of each region of `group`'s pages, in page order."""
        layout = self._addressing.layout if self._addressing is not None else None
        if layout is None:
            return []
        names = {torch.bfloat16: "bf16", getattr(torch, "float8_e4m3fn", None): "e4m3"}
        out = []
        for region in layout.group(group).regions:
            element = names.get(region.dtype)
            if element is None:
                element = {1: "e4m3", 2: "bf16"}.get(int(self._kv_element_size or 0), "u8")
            out.append((int(region.size), element, max(1, len(region.buffers))))
        return out

    def _evidence_guard(self, transfers: RequestTransfers, stream) -> Optional[tuple]:
        """Landed-after-H2D, on the loader thread before the release: the loaded pages' device checksums, queued on
        `stream` right behind the load's H2D and read-back, and copied to pinned memory there (the caller then records
        the page-reuse wait's event after them). (keys, sizes, host sums, done event, device buffers) or None."""
        try:
            keys, addresses, sizes, _ = self._resolve([transfers])
            if not keys or not getattr(self, "_region_elements", None) or self._device_index is None:
                return None
            groups = [page.layer_group_id for page in transfers.pages]
            regions = self._checksum_regions(groups, addresses, sizes, len(keys))
            device = torch.device("cuda", self._device_index)
            with torch.cuda.stream(stream):
                counts = torch.zeros(2, dtype=torch.int64, device=device)
                sums = torch.zeros(len(keys) * max(self._trailer_regions, 1), dtype=torch.int64, device=device)
            scan_nonfinite(regions, counts, self._kv_element_size, stream, sums=sums, scan=False)
            host = torch.zeros(sums.numel(), dtype=torch.int64, pin_memory=True)
            with torch.cuda.stream(stream):
                host.copy_(sums, non_blocking=True)
                done = torch.cuda.Event()
                done.record(stream)
            return keys, sizes, host, done, (sums, counts)
        except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the load
            self._evidence.count("guard_errors")
            logger.warning_once(f"[kv-pool evidence] rank {self._rank}: the guarded checksums failed: {exc!r}",
                                key="kv_pool_evidence_guard_error")
            return None

    def _evidence_compare_start(self, transfers, keys, sizes, witness) -> dict:
        """The comparison's evidence state: the guarded checksums' receipt check (1 found, 0 absent, -1 unknown)."""
        state = {"rid": int(transfers.request_id), "witness": witness, "t0": time.time(), "pages": transfers.pages,
                 "rows": [], "guarded": None, "claimed": 0, "detailed": 0}
        guard = witness[2]
        if guard is not None and getattr(self, "_receipts", False):
            g_keys, g_sizes, host, done, _ = guard
            done.synchronize()
            per = max(self._trailer_regions, 1)
            sums = host.tolist()
            folds = [fold_checksum(sums[i * per:i * per + len(g_sizes[i])]) for i in range(len(g_keys))]
            found = self._receipts_present([receipt_key(k, f) for k, f in zip(g_keys, folds)])
            state["guarded"] = list(found) if found is not None and len(found) == len(g_keys) else None
        return state

    def _evidence_page(self, state: dict, position: int, key: str, stored: bytes, loaded: bytes, differs: bool) -> None:
        from .reference_evidence import classify_bad, key_block, page_diff, page_hash

        ev = self._evidence
        page = state["pages"][position]
        guarded = state["guarded"][position] if state["guarded"] is not None else None
        row = [key_block(key), int(page.layer_group_id), int(page.page_index), page_hash(stored), guarded]
        if differs:
            witness = state["witness"]
            claim = self._evidence_claims.other_since(page.layer_group_id, page.page_index, state["rid"], witness[0])
            released = witness[1] if witness[1] is not None else witness[0]
            claim_row = [claim[0], claim[1], round((claim[2] - released) * 1e3, 3)] if claim else None
            state["claimed"] += claim is not None
            consistent = self._object_consistent(key, stored) if guarded != 1 else None
            pool_sig = state.get("pool_sigs", {}).get((int(page.layer_group_id), int(page.page_index)))
            why = classify_bad(guarded, pool_sig, row[3], consistent,
                               int(page.layer_group_id) == int(getattr(self.kv_pool, "win_group", -1)))
            if "classes" in state:
                state["classes"][why] += 1
                if why == "ref_unexplained_pages" and state["first_unexplained"] is None:
                    state["first_unexplained"] = key
            row += [page_hash(loaded), claim_row, why]
            if ev.detail_bad():
                state["detailed"] += 1
                record = {"op": "ref_bad", "rid": state["rid"], "key": key, "pos": position, "lg": row[1],
                          "page": row[2], "xs": row[3], "xn": row[5], "guarded": guarded, "claim": claim_row,
                          "stored_receipt": self._object_consistent(key, stored),
                          "device_receipt": self._object_consistent(key, loaded),
                          "diff": page_diff(stored, loaded, self._evidence_regions(page.layer_group_id))}
                raw = ev.raw(f"lg{row[1]}", stored, loaded)
                if raw:
                    record["raw"] = raw
                ev.write(record)
        state["rows"].append(row)

    def _evidence_compare_end(self, state: dict, compared: int, bad: int, missing: int) -> None:
        ev, witness, guarded = self._evidence, state["witness"], state["guarded"]
        bad_rows = [r for r in state["rows"] if len(r) > 5]
        ev.count("ref_loads")
        ev.count("ref_pages", compared)
        ev.count("ref_bad", bad)
        ev.count("ref_bad_claimed", state["claimed"])
        if guarded is not None:
            ev.count("guard_pages", len(guarded))
            ev.count("guard_receipt_found", sum(1 for g in guarded if g == 1))
            ev.count("guard_receipt_absent", sum(1 for g in guarded if g == 0))
            ev.count("ref_bad_guard_found", sum(1 for r in bad_rows if r[4] == 1))
            ev.count("ref_bad_guard_absent", sum(1 for r in bad_rows if r[4] == 0))
        for why, n in (state.get("classes") or {}).items():
            ev.count(why, n)
        ev.write({"op": "ref_load", "rid": state["rid"], "t_load": witness[0], "t_landed": witness[1],
                  "t_cmp0": state["t0"], "t_cmp1": time.time(), "compared": compared, "bad": bad, "missing": missing,
                  "guarded": guarded is not None, "classes": state.get("classes"), "pages": state["rows"]})

    def _evidence_mark(self, entries, keys, kept: int, stream, copy_stream) -> Optional[dict]:
        """Executor thread, the ring copy about to be queued: its sampled pages (by key) with their request, page id
        and whether that id is still one of the request's pages (KVCacheManagerV2's page-storage snapshot), and an event
        recorded on `stream` -- the point the copy waits for -- to time the copy's start from. None: no page sampled."""
        ev = self._evidence
        pages: Dict[int, dict] = {}
        index = 0
        for entry in entries:
            for page in entry.pages:
                if index >= kept:
                    break
                if ev.sampled(keys[index]):
                    pages[index] = {"key": keys[index], "rid": int(entry.request_id), "lg": int(page.layer_group_id),
                                    "page": int(page.page_index)}
                index += 1
        if not pages:
            return None
        source = getattr(self, "_page_ready_source", None)
        if source is not None:
            for item in pages.values():
                try:
                    snapshots = source(item["rid"], [item["lg"]])
                    snap = snapshots.get(item["lg"]) if snapshots else None
                    item["owned"] = None if snap is None else int(item["page"]) in set(snap.base_page_indices)
                except Exception:  # noqa: BLE001 - unknown
                    item["owned"] = None
        mark = torch.cuda.Event(enable_timing=True)
        mark.record(stream)
        current = torch.cuda.current_stream()
        return {"pages": pages, "mark": mark, "t_enqueue": time.time(), "stream": int(stream.cuda_stream),
                "current_stream": int(current.cuda_stream), "copy_stream": int(copy_stream.cuda_stream),
                "truth": ev.truth_pass()}

    def _evidence_truth(self, witness: dict, keys, addresses, sizes, kept: int) -> None:
        """Executor thread, a sampled pass, the ring copy queued and nothing of the pass released yet: a full device
        synchronize, then each sampled page's device bytes -- the pages as the forward left them."""
        from .reference_evidence import page_hash

        began = time.monotonic()
        torch.cuda.synchronize()
        for i, item in witness["pages"].items():
            if i < kept:
                item["truth"] = page_hash(b"".join(
                    _device_bytes(a, n).numpy().tobytes() for a, n in zip(addresses[i], sizes[i])))
        witness["truth_ms"] = round((time.monotonic() - began) * 1e3, 3)
        self._evidence.count("truth_passes")

    def _evidence_ring(self, snapshot: _Snapshot) -> Dict[int, dict]:
        """Save thread, the copy done, before the put: each sampled page's ring bytes; {index in the snapshot: item}."""
        from .reference_evidence import host_bytes, page_hash

        witness = snapshot.evidence
        by_key = {item["key"]: item for item in witness["pages"].values()}
        out: Dict[int, dict] = {}
        for i, key in enumerate(snapshot.keys):
            item = by_key.get(key)
            if item is None:
                continue
            payload = snapshot.payload[i] if i < len(snapshot.payload) else snapshot.sizes[i]
            item["ring"] = page_hash(host_bytes(snapshot.addresses[i], payload))
            item["fold"] = f"{snapshot.folds[i]:016x}" if i < len(snapshot.folds) else None
            out[i] = item
        try:
            witness["mark_to_copy_ms"] = round(witness["mark"].elapsed_time(snapshot.started), 4)
            witness["copy_ms"] = round(snapshot.started.elapsed_time(snapshot.finished), 4)
        except Exception:  # noqa: BLE001 - timing unknown
            witness["mark_to_copy_ms"] = witness["copy_ms"] = None
        return out

    def _evidence_put(self, snapshot: _Snapshot, items: Dict[int, dict]) -> None:
        """Save thread, after the put: the ring bytes again (unchanged while the put read them?) and the record."""
        from .reference_evidence import host_bytes, page_hash

        ev, witness = self._evidence, snapshot.evidence
        for i, item in items.items():
            payload = snapshot.payload[i] if i < len(snapshot.payload) else snapshot.sizes[i]
            item["ring_after"] = page_hash(host_bytes(snapshot.addresses[i], payload))
        rows = list(items.values())
        ev.count("put_pages", len(rows))
        ev.count("put_ring_changed", sum(1 for r in rows if r["ring_after"] != r["ring"]))
        ev.count("put_truth_pages", sum(1 for r in rows if "truth" in r))
        ev.count("put_truth_differs", sum(1 for r in rows if "truth" in r and r["truth"] != r["ring"]))
        ev.count("put_not_owned", sum(1 for r in rows if r.get("owned") is False))
        if (witness.get("mark_to_copy_ms") or 0) < 0:
            ev.count("put_copy_before_mark")
        ev.write({"op": "put", "t_enqueue": witness["t_enqueue"], "stream": witness["stream"],
                  "current_stream": witness["current_stream"], "copy_stream": witness["copy_stream"],
                  "mark_to_copy_ms": witness.get("mark_to_copy_ms"), "copy_ms": witness.get("copy_ms"),
                  "truth_ms": witness.get("truth_ms"), "pages": rows})

    def _evidence_get(self, transfers, start: int, batch_keys, target_addresses, batch_sizes) -> None:
        """A store load's batch as the store returned it, before the scatter: the sampled keys' bytes."""
        from .reference_evidence import host_bytes, page_hash

        ev = self._evidence
        rows = []
        for i, key in enumerate(batch_keys):
            if ev.sampled(key):
                rows.append([key, page_hash(host_bytes(target_addresses[i][0], sum(batch_sizes[i])))])
        if rows:
            rids = sorted({int(entry.request_id) for entry in transfers})
            ev.count("get_pages", len(rows))
            ev.write({"op": "get", "rids": rids, "pages": rows})

    def _pool_device_regions(self, layer_group_id: int, page_index: int) -> List[Tuple[int, int]]:
        """(address, bytes) of one page's device regions, in the order the pool's host copy concatenates them."""
        addresses, sizes = self._addressing.buffers(layer_group_id, page_index)
        return list(zip(addresses, sizes))

    def _drain_pool_loads(self, index: int, started: threading.Event) -> None:
        """Pool mode's loader thread: per parked request, the pool's direct copies from the host arena into its pages
        and their read-back (kv_pool/ctx_side.CtxPool.load) -- no staging, and no scan kernel on this lockstep card
        (spec I9). A failure never stops the thread: the reservation is reported failed and the request restarts
        (re-offerable when a fresh lookup may serve it)."""
        try:
            if self._device_index is not None:
                torch.cuda.set_device(self._device_index)
            stream = self._pool_streams[index]
            copier = self.kv_pool.load_copiers[index]
            # The request timeline's GPU marks (TRTLLM_KV_POOL_REQ_TIMELINE): made here, before serving, reused.
            stamps = _LoadStamps(stream) if getattr(self.kv_pool, "timeline", False) else None
        except Exception as exc:
            with self._load_lock:
                if self._load_startup_error is None:
                    self._load_startup_error = exc
            return
        finally:
            started.set()
        while True:
            item = self._load_queue.get()
            if item is None:
                return
            reservation_id, transfers, ready, queued_at, ticket = item
            gate = self._landing_gate if ticket is not None else None
            refused = [False]  # the gate failed the ticket before this load's first write (its watchdog)

            def claim(gate=gate, ticket=ticket, refused=refused):
                owned = gate.claim(ticket)
                refused[0] = not owned
                return owned

            # Landed-after-H2D (CtxPool.landed_after_h2d): the pool queues the load's read-back right behind its copies
            # and says so (`after_readback`), every load, before it waits for anything. An in-pass load's issue event
            # is recorded after the copies at once but published only then, so its forward never runs ahead of the
            # registration the executor's join needs (the read-back reads pages the pass may free).
            late = getattr(self.kv_pool, "landed_after_h2d", False)
            unpublished = [None]

            def issued(gate=gate, ticket=ticket, stream=stream, late=late, unpublished=unpublished):
                # Every copy is queued: the event the in-pass forward waits for goes after them on this stream.
                if late:
                    unpublished[0] = gate.event()
                    unpublished[0].record(stream)
                else:
                    gate.issued_after(ticket, stream)

            # REFERENCE_EVIDENCE_ENV with the reference arm: [load start, release time, guarded device checksums].
            witness = ([time.time(), None, None]
                       if getattr(self, "_evidence", None) is not None and self._reference_arm else None)
            if witness is not None and not getattr(self.kv_pool, "keep_loaded_sigs", True):
                self.kv_pool.keep_loaded_sigs = True  # the comparison's classes need the signatures the load checked

            def after_readback(rid, stream=stream, gate=gate, ticket=ticket, unpublished=unpublished,
                               transfers=transfers, witness=witness):
                # `rid`: the load's read-back is queued on this stream (None: there is none, or the load failed first).
                if rid is not None:
                    if witness is not None:  # queued before the page-reuse wait's event below, so it covers them
                        witness[2] = self._evidence_guard(transfers, stream)
                    self._note_pending_page_read(rid, stream)
                if unpublished[0] is not None:
                    event, unpublished[0] = unpublished[0], None
                    gate.issued(ticket, event)

            def wait_ready(ready=ready, stream=stream):
                # The pages were just allocated: their previous owner's last forward may still be queued on the
                # executor's stream, so the copies go after the event recorded there -- or, under
                # LOAD_WAIT_PAGES_ENV, after each page's own ready event (its previous users), queued on this stream.
                if isinstance(ready, _PageWaits):
                    ready.queue_on(int(stream.cuda_stream))
                elif ready is not None:
                    stream.wait_event(ready)

            ended = [False]

            def end(result, reservation_id=reservation_id, transfers=transfers, gate=gate, ticket=ticket,
                    refused=refused, unpublished=unpublished, ended=ended, after_readback=after_readback):
                # The load is over for the executor -- once: from `landed` (landed-after-H2D: its H2D ran, its
                # read-back may still run; a bad verdict comes through the pool's take_bad_verdicts) or when the
                # pool's load returns.
                if ended[0]:
                    return
                ended[0] = True
                if unpublished[0] is not None:  # the pool never said: publish now rather than strand the pass
                    after_readback(None)
                self._release([transfers], "load")
                self._pool_load_ended(reservation_id, result, gate, ticket, refused[0])

            pages = [(page.layer_group_id, page.block_hash, page.page_index) for page in transfers.pages]
            extra = {"after_readback": after_readback, "landed": lambda end=end: end(_POOL_LANDED)} if late else {}
            if witness is not None:
                self._evidence_claims.note([transfers], "pool_load", witness[0])
                if late:
                    extra["landed"] = lambda end=end, witness=witness: (witness.__setitem__(1, time.time()),
                                                                        end(_POOL_LANDED))
            result = self.kv_pool.load(transfers.request_id, pages, copier, wait_ready=wait_ready, stamps=stamps,
                                       queued_at=queued_at, claim=claim if gate is not None else None,
                                       issued=issued if gate is not None else None, **extra)
            if result.ok and getattr(self, "_reference_arm", False):
                try:
                    if witness is not None:
                        self._reference_compare(transfers, index, witness=witness)
                    else:
                        self._reference_compare(transfers, index)
                except Exception as exc:  # noqa: BLE001 - a comparison that could not run says nothing of the load
                    logger.error(f"mooncake-store rank {self._rank}: a reference comparison failed: {exc!r}")
            end(result)

    def _note_pending_page_read(self, request_id: int, stream) -> None:
        """A loader thread queued reads of `request_id`'s pages on `stream` and does not wait for them before the
        executor may free those pages (the pool's read-back under landed-after-H2D): their completion event, for
        `join_pending_page_reads`."""
        event = torch.cuda.Event()
        event.record(stream)
        with self._load_lock:
            self._pending_page_reads.setdefault(request_id, []).append(event)

    def join_async_saves(self, streams) -> int:
        """SAVE_ASYNC_ENV, executor thread, before it frees, slides or allocates pages (the scheduler's pass, a context
        update, a release): every queued save pass has run (the pool's `drain_saves`), and each of `streams` waits
        for their copy events, so nothing later on them -- a page's release, a new owner's forward or load -- comes
        before a copy read its page. Returns the copy events joined; 0 without the switch."""
        pool = getattr(self, "kv_pool", None)
        if pool is None or not getattr(pool, "save_async", False):
            return 0
        pool.drain_saves()
        with self._async_save_lock:
            events, self._async_save_events = self._async_save_events, []
        for event in events:
            for stream in streams:
                if stream is not None:
                    stream.wait_event(event)
        return len(events)

    def join_pending_page_reads(self, request_ids: Sequence[int], stream) -> int:
        """Executor thread, right before it may free or slide pages of `request_ids` (the pass's context update, a
        release): `stream` -- the one the KV cache manager records page releases on -- waits for each of their page
        reads still running elsewhere, so a released page's ready event comes after them; finished ones are dropped
        without a wait. Returns how many it joined; O(1) when none is pending."""
        if not self._pending_page_reads:
            return 0
        joined = 0
        with self._load_lock:
            for request_id in request_ids:
                for event in self._pending_page_reads.pop(request_id, ()):
                    if not event.query():
                        stream.wait_event(event)
                        joined += 1
        return joined

    def _pool_load_ended(self, reservation_id: int, result, gate, ticket, refused: bool) -> None:
        """A pool load has ended -- its copies ran, or none was queued: settle its landing ticket (an in-pass load) and
        report it, once. Before its issue the forward went on without it, after it the forward ran over it: a failed
        in-pass load restarts its request either way. A ticket the gate failed before the load's first write (its
        watchdog, or the waiting executor) was reported by the gate's side: nothing more of it here."""
        if refused:
            return
        if gate is not None:
            if result.ok:
                gate.landed(ticket)
            else:
                gate.loader_failed(ticket)
        with self._load_lock:
            if result.ok:
                self._finished_prefix_loads.append(reservation_id)
            else:
                self._failed_prefix_loads.append(reservation_id)
                if result.reoffer:
                    self._pool_reoffer.add(reservation_id)

    def _run_selftest(self, addressing: PageAddressing) -> None:
        """SELFTEST_ENV (store_health.py): after this rank's segments are mounted, write patterned objects of this
        job's page-object sizes onto every pool segment, read them back bitwise, then read every other loading rank's
        for a while on a background thread; any mismatch trips the load circuit breaker. Never raises."""
        lender = self._hbm_lender
        buffer = getattr(lender, "_buffer", None) if lender is not None else None
        try:
            self._selftest = StoreSelfTest(
                self._store,
                rank=self._rank,
                object_sizes=[
                    addressing.bytes_per_page(group) + self._trailer_bytes for group in addressing.layer_group_ids
                ],
                breaker=self._breaker,
                master_server_address=self._config.master_server_address,
                run_dir=self._run_dir,
                hbm_range=(int(buffer.ptr), int(buffer.size)) if buffer is not None else None,
            )
            self._selftest.run()
        except Exception as exc:  # noqa: BLE001 - a self-test that cannot run must not fail bring-up
            logger.warning(
                f"mooncake-store rank {self._rank}: store self-test did not run: {type(exc).__name__}: {exc}"
            )

    def _object_consistent(self, key: str, data: bytes) -> Optional[bool]:
        """Whether an object's bytes (as stored: page payload, + trailer in the trailer format) pass the load
        verification, computed on host bytes (put_verify.py): with receipts, whether the receipt of these bytes exists
        under `key` (one existence call); with the trailer, whether they match their key-bound trailer. None when the
        checksum is off, the key names no known group, or the existence call failed."""
        import re

        match = re.search(r"/lg(\d+)/", key)
        if not self._checksum or match is None or self._addressing is None:
            return None
        group = int(match.group(1))
        if group not in self._addressing.layer_group_ids:
            return None
        sizes = [int(z) for z in self._addressing.buffers(group, 0)[1]]
        payload = sum(sizes)
        if len(data) < payload + self._trailer_bytes:
            return False
        sums, offset = [], 0
        for size in sizes:
            region = torch.frombuffer(bytearray(data[offset:offset + size]), dtype=torch.uint8)
            sums.append(region_checksum_reference(region, offset // 8))
            offset += size
        if getattr(self, "_receipts", False):
            try:
                found = list(self._store.batch_is_exist([receipt_key(key, fold_checksum(sums))]))
            except Exception:  # noqa: BLE001 - cannot tell
                return None
            return None if not found or found[0] < 0 else found[0] == 1
        expected = unpack_trailer(data[payload:payload + self._trailer_bytes], self._trailer_regions)
        if expected is None:
            return False
        return bind_sums(key, sums, sizes) == list(expected[: len(sizes)])

    def store_loads_disabled(self) -> bool:
        """Whether the load circuit breaker (store_health.py) turned store loads off for this job. Called from the
        scheduler's lookups; at most one existence probe per BREAKER_POLL_S."""
        return self._breaker is not None and self._breaker.loads_disabled()

    # ---- intra-worker shared L1 (TRTLLM_KV_L1_PEER) ----

    def l1_peer_unsupported_reason(self) -> Optional[str]:
        """Why this worker cannot load prefixes from another rank of its worker, or None. Configuration only."""
        if self.capacity_only or not self._config.role.loads:
            return "the mooncake-store role loads nothing"
        if getattr(self, "_kv_pool_mode", None) is not None:
            return f"the unified KV pool is on ({KV_POOL_ENV}={self._kv_pool_mode})"
        if not self._attention_dp:
            return "the mooncake-store connector is not running owner-local (attention DP)"
        if self._num_load_threads == 0:
            return f"reserved prefixes load synchronously ({SYNC_LOAD_ENV}=1); peer loads are asynchronous only"
        if self._addressing is None:
            return "no KV cache layout is registered"
        return None

    def attach_l1_peer(self, service) -> None:
        """The executor's handle on the shared L1 service, once it started on every rank."""
        self._l1_peer = service

    def reoffer_after_failed_load(self, reservation_id: int) -> bool:
        """Whether a failed load was a peer load: its failure says nothing about the store, which is offered again. In
        pool mode: whether a fresh lookup may serve the request (the directory did not answer, a segment did not
        land in time, the final answer was shorter than the lookup's)."""
        with self._load_lock:
            if reservation_id in self._peer_failed:
                self._peer_failed.discard(reservation_id)
                return True
            if reservation_id in self._pool_reoffer:
                self._pool_reoffer.discard(reservation_id)
                return True
        return False

    def _poll_l1_peer(self) -> None:
        """Move the shared L1's messages (executor thread); never raises into the forward."""
        service = self._l1_peer
        if service is None:
            return
        try:
            service.poll()
        except Exception as exc:  # noqa: BLE001 - a channel problem must not fail the step
            self._peer_poll_failures += 1
            if self._peer_poll_failures <= 10 or self._peer_poll_failures % 1000 == 0:
                logger.warning(
                    f"kv-l1-peer rank {self._rank}: poll failed ({self._peer_poll_failures} so far): "
                    f"{type(exc).__name__}: {exc}"
                )

    def _lend_hbm(self) -> None:
        """Lend the rank's spare HBM to the pool as a device segment (TRTLLM_MOONCAKE_STORE_LEND_HBM=1).

        Here because this is the connector's first call after warmup: `PyExecutor.__init__` runs
        `model_engine.warmup` (torch.compile, autotuner, CUDA graph capture, the max-shape memory-pool prepopulation)
        before `_maybe_init_kv_connector_manager` registers the layout, and the save and load threads and their
        staging are up by now. Never raises: a rank that cannot lend serves without lending. See hbm_lend.py.
        """
        try:
            self._hbm_lender = HbmLender.lend(
                self._store, rank=self._rank, device_index=self._device_index
            )
        except Exception as exc:  # noqa: BLE001 - `lend` reports its own failures; this guards a defect in it
            self._hbm_lender = None
            logger.warning(
                f"mooncake-store rank {self._rank}: not lending HBM to the pool: {type(exc).__name__}: {exc}"
            )

    def _decide_checksum(self, layout: KvCacheLayout) -> None:
        """CHECKSUM_ENV: on only where every put of this process goes through the copy-on-save ring and every get
        through the host staging slots, the two places the trailer (or the receipt's source) is written and the bytes
        are summed. RECEIPTS_ENV picks receipts (where the job can use them, `receipts_blocker`) or the in-object
        trailer."""
        self._checksum = False
        self._receipts = False
        self._trailer_regions = self._trailer_bytes = self._ring_tail = 0
        self._receipt_config = None
        self._receipt_pinned = False
        if not checksum_requested():
            return
        why = None
        if not copy_on_save_enabled():
            # Job-wide: a load-only process must agree with the savers on whether objects carry a trailer, and every
            # saver writes it only through the copy-on-save ring.
            why = f"copy-on-save ({COPY_ON_SAVE_ENV}) is off"
        else:
            try:
                from .gen_relay import gen_relay_enabled
                from .l1_exclusive import l1_exclusive_enabled
                from .l1_slots import slots_engine_selected

                if gen_relay_enabled():
                    why = "the gen relay puts pages without the trailer"
                elif l1_exclusive_enabled():
                    why = "the L1-exclusive engine moves pages outside the ring"
                elif slots_engine_selected():
                    why = "the L1-exclusive slot engine puts rescued pages without their sums"
            except Exception as exc:  # noqa: BLE001 - unknown wiring: stay off rather than mismatch object sizes
                why = f"cannot check the relay / L1-exclusive switches ({type(exc).__name__})"
        if why is not None:
            logger.warning(f"mooncake-store rank {self._rank}: {CHECKSUM_ENV} ignored: {why}")
            return
        self._trailer_regions = max(1, max(len(group.regions) for group in layout.groups))
        self._checksum = True
        wanted = receipts_requested()
        blocker = receipts_blocker() if wanted != "0" else None
        if wanted != "0" and blocker is None:
            self._receipts = True
            self._ring_tail = RECEIPT_BYTES
            self._receipt_pinned = self._receipt_pin_wanted()
            if self._receipt_pinned:
                from .store_health import replicate_config

                self._receipt_config = replicate_config(hard_pin=True)
            else:
                logger.warning(
                    f"mooncake-store rank {self._rank}: checksum receipts NOT pinned ({RECEIPT_PIN_ENV}=0): the "
                    "master's LRU may take a receipt before its page, whose loads then fail unverifiable (recomputed) "
                    "until the page is rewritten"
                )
            logger.info(
                f"mooncake-store rank {self._rank}: page checksum on ({CHECKSUM_ENV}=1) with receipts "
                f"({RECEIPTS_ENV}={os.environ.get(RECEIPTS_ENV, 'auto')}): page objects are exactly their payload; "
                f"each put page has an {RECEIPT_BYTES} B receipt '<key>{RECEIPT_SEPARATOR}<fold>' "
                f"({'hard-pinned' if self._receipt_pinned else 'not pinned'}, reclaimed by the pool evictor), whose "
                f"existence every load checks for the bytes it brought; a missing one without evidence of corruption "
                f"fails the load unverifiable (no tombstone, no breaker count)"
            )
            return
        if wanted == "1":
            logger.warning(
                f"mooncake-store rank {self._rank}: {RECEIPTS_ENV}=1 refused: {blocker}; the in-object trailer is used "
                f"(every rank of the job must decide alike: set the same env everywhere)"
            )
        self._trailer_bytes = 8 * (1 + self._trailer_regions)
        self._ring_tail = self._trailer_bytes
        logger.info(
            f"mooncake-store rank {self._rank}: page checksum on ({CHECKSUM_ENV}=1): a {self._trailer_bytes} B trailer "
            f"per page object, verified at every load ({'receipts: ' + blocker if blocker else RECEIPTS_ENV + '=0'})"
        )

    @staticmethod
    def _receipt_pin_wanted() -> bool:
        """RECEIPT_PIN_ENV: pinned unless set to 0 (receipts imply the pool evictor, which removes them)."""
        value = os.environ.get(RECEIPT_PIN_ENV, "auto").strip().lower()
        return value not in ("0", "false", "no", "off")

    def _write_receipts(self, snapshot: _Snapshot) -> None:
        """Save thread, after the copy event (RECEIPTS_ENV): fold each page's region sums into its receipt name and
        write the fold (the receipt's 8 bytes, informational) right after its payload in the ring, the put's source."""
        import struct

        sums = snapshot.checksums.tolist()
        regions = self._trailer_regions
        folds, page_sums = [], []
        for i, (address, payload) in enumerate(zip(snapshot.addresses, snapshot.payload)):
            n = len(snapshot.region_sizes[i])
            region_sums = tuple(int(v) & _U64 for v in sums[i * regions:i * regions + n])
            fold = fold_checksum(region_sums)
            folds.append(fold)
            page_sums.append(region_sums)
            ctypes.memmove(int(address) + int(payload), struct.pack("<Q", fold), RECEIPT_BYTES)
        snapshot.folds = tuple(folds)
        snapshot.page_sums = tuple(page_sums)

    def _write_trailers(self, snapshot: _Snapshot) -> None:
        """Save thread, after the copy event: write each page's key-bound trailer right after its payload in the ring
        (before any filtering, so `keys`, `addresses`, `payload` and `region_sizes` are still aligned)."""
        sums = snapshot.checksums.tolist()
        regions = self._trailer_regions
        for i, (key, address, payload) in enumerate(zip(snapshot.keys, snapshot.addresses, snapshot.payload)):
            region_sizes = snapshot.region_sizes[i]
            bound = bind_sums(key, sums[i * regions:i * regions + len(region_sizes)], region_sizes)
            raw = pack_trailer(bound, regions)
            ctypes.memmove(int(address) + int(payload), raw, len(raw))

    def _checksum_regions(self, page_groups, addresses, sizes, count: int):
        """5-tuple scan rows over `count` pages: (address, bytes, element size, page * regions + j, first word)."""
        regions = []
        for i in range(count):
            elements = self._region_elements.get(page_groups[i], ())
            word = 0
            for j, (a, z) in enumerate(zip(addresses[i], sizes[i])):
                regions.append((int(a), int(z), elements[j] if j < len(elements) else 0,
                                i * max(self._trailer_regions, 1) + j, word))
                word += int(z) // 8
        return regions

    def _open_staging(self, addressing: PageAddressing) -> None:
        """Allocate and register the pinned slots pages will pass through.

        Only the directions this role drives get a pool, since each one costs
        a pinned allocation of its own.
        """
        max_bytes_per_page = max(
            addressing.bytes_per_page(layer_group_id)
            for layer_group_id in addressing.layer_group_ids
        ) + self._trailer_bytes
        slot_bytes, num_slots = plan_slot_geometry(
            max_bytes_per_page,
            self._config.transfer_batch_size,
            MAX_STAGING_BUFFER_BYTES,
        )
        if self._config.role.loads:
            self._load_staging = HostStagingPool(
                slot_bytes=slot_bytes,
                num_slots=num_slots,
                store=self._store,
                label="load",
            )
            # Each loader thread's own slots, so none waits on another's or the
            # executor's.
            self._async_load_stagings = [
                HostStagingPool(
                    slot_bytes=slot_bytes,
                    num_slots=num_slots,
                    store=self._store,
                    label=f"async-load-{index}",
                )
                for index in range(self._num_load_threads)
            ]
        if self._config.role.saves and self._copy_on_save:
            # The pages are copied into the ring on the executor's side; the save threads only put host bytes.
            self._snapshot_ring = HostSnapshotRing(capacity=self._snapshot_bytes, store=self._store)
            if self._snapshot_bytes < max_bytes_per_page:
                raise ValueError(
                    f"{COPY_ON_SAVE_GIB_ENV} gives a {self._snapshot_bytes} B ring, smaller than one "
                    f"{max_bytes_per_page} B page"
                )
            logger.warning(
                f"mooncake-store rank {self._rank}: copy-on-save on ({self._snapshot_bytes / (1 << 30):.2f} GiB "
                "pinned ring; pages are copied at wait_for_save, before the pass commits; a pass that does not fit "
                + ("waits for ring room, COPY_ON_SAVE_WAIT" if self._copy_on_save_wait else "drops what does not fit")
                + ("; a pass larger than the ring goes out in pieces, COPY_ON_SAVE_SPLIT"
                   if self._copy_on_save_split else "")
                + ")"
            )
        elif self._config.role.saves:
            # Each save thread's own slots, so none waits on another's.
            self._save_stagings = [
                HostStagingPool(
                    slot_bytes=slot_bytes,
                    num_slots=num_slots,
                    store=self._store,
                    label="save" if index == 0 else f"save-{index}",
                )
                for index in range(self._num_save_threads)
            ]
            self._save_staging = self._save_stagings[0]
        self._batch_size = min(self._config.transfer_batch_size, num_slots)
        if self._batch_size < self._config.transfer_batch_size:
            logger.warning(
                f"mooncake-store rank {self._rank} reduced its transfer batch from "
                f"{self._config.transfer_batch_size} to {self._batch_size} pages: "
                f"staging {max_bytes_per_page} B pages within the "
                f"{MAX_STAGING_BUFFER_BYTES} B pinned-memory ceiling does not fit "
                f"more. Lower transfer_batch_size to make the reduction explicit."
            )

    def _namespace(self, rank: int, layer_group_id: int, bytes_per_page: int) -> KeyNamespace:
        return KeyNamespace(
            namespace=self._config.namespace,
            model_key=self._model_key,
            rank=rank,
            world_size=self._shard_world,
            layer_group_id=layer_group_id,
            tokens_per_block=self._addressing.tokens_per_block,
            bytes_per_page=bytes_per_page,
        )

    # ---- leader-facing lookup ----

    @property
    def config(self) -> MooncakeStoreConnectorConfig:
        """The resolved connector configuration."""
        return self._config

    @property
    def is_registered(self) -> bool:
        """Whether a KV cache layout has been registered yet."""
        return self._addressing is not None

    @property
    def windowed_group_ids(self) -> Tuple[int, ...]:
        """Layer groups with a sliding window, in layout order.

        Such a group keeps only the tail of a sequence, so the scheduler saves
        its pages where prompts end and a lookup has to land on one of those.
        """
        return tuple(self._life_cycles)

    def sink_blocks(self, layer_group_id: int) -> int:
        """Leading blocks a sliding-window group keeps however far it moves."""
        life_cycle = self._life_cycles.get(layer_group_id)
        return 0 if life_cycle is None else int(life_cycle.num_sink_blocks)

    def stale_blocks(self, layer_group_id: int, history_length: int) -> Tuple[int, int]:
        """Block ordinals ``[start, end)`` a group no longer reads at ``history_length``.

        Answered by the cache's own life cycle, as
        `KVCacheManagerV2._stale_block_range` is, so the blocks a lookup asks
        for are the ones the runtime gives pages to. Empty for full attention.
        """
        life_cycle = self._life_cycles.get(layer_group_id)
        if life_cycle is None:
            return 0, 0
        stale = life_cycle.get_stale_range(history_length, self._addressing.tokens_per_block)
        # Read `beg`/`end` rather than unpacking: only the pure-Python
        # `HalfOpenRange` is a tuple subclass, the bound one is not.
        return int(stale.beg), int(stale.end)

    def count_prefix_hit(self, block_hashes: Sequence[bytes]) -> int:
        """How many leading blocks of `block_hashes` are fully present.

        A block counts only when every layer group and every rank has its
        page, since a prefix is replayed as a whole. The scan stops at the
        first incomplete block, a later hit being unusable on its own.

        Args:
            block_hashes: Candidate hashes in block order.

        Returns:
            Length of the usable prefix, in blocks.
        """
        if not block_hashes or self._addressing is None:
            return 0
        return self._count_leading(block_hashes, tuple(self._peer_namespaces))

    def count_stored_full_attention(self, block_hashes: Sequence[bytes]) -> int:
        """How many leading blocks of `block_hashes` have every full-attention page stored on every rank.

        For the scheduler's save dedupe (TRTLLM_MOONCAKE_STORE_SAVE_DEDUPE): the window groups hold pages only near
        stored prompt ends, so a prefix's full-attention pages are checked on their own. A failed probe counts as
        nothing stored.
        """
        if not block_hashes or self._addressing is None:
            return 0
        full_groups = tuple(g for g in self._peer_namespaces if g not in self._life_cycles)
        return self._count_leading(block_hashes, full_groups) if full_groups else 0

    def find_prefix_hit(
        self,
        block_hashes: Sequence[bytes],
        first_block: int,
        rewind_tokens: int = 0,
        record_stats: bool = True,
    ) -> PrefixHit:
        """The longest stored prefix a request can resume from, windows included.

        Full-attention groups need every block of the prefix. A sliding-window
        group needs only the blocks it still reads where the prefix ends, and
        the store holds those only near the ends of earlier prompts, so the
        search starts at the longest full-attention hit and walks back up to
        `rewind_tokens`, taking the first prompt end whose window is complete.
        With no window this is `count_prefix_hit`.

        When no end within the rewind has its window, the full-attention blocks
        can still reach past the last stored window (a save that has not landed
        yet, or a window evicted on its own). Rather than give up the whole
        prefix, the search then probes the window pages further back and
        resumes at the latest earlier end whose window is complete.

        Args:
            block_hashes: Candidate hashes in block order.
            first_block: Block ordinal of `block_hashes[0]`. Everything before it
                is on device already, window included.
            rewind_tokens: How far back from the full-attention hit to look for
                a prompt end whose window is stored.

        Returns:
            The usable prefix in blocks, and for each sliding-window group the
            first block from which the store holds every page up to its end.
        """
        started = time.monotonic()
        hit, outcome, fa_end, end_window = self._find_prefix_hit(block_hashes, first_block, rewind_tokens)
        if record_stats and self._life_cycles and block_hashes and self._addressing is not None:
            report = self._lookup_stats.add(
                outcome,
                hit.blocks,
                max(0, fa_end - first_block - hit.blocks),
                time.monotonic() - started,
            )
            if report:
                logger.info(f"mooncake-store rank {self._rank} lookups: {report}")
        if end_window is None:
            return replace(hit, outcome="probe_failed", fa_end=fa_end)
        return replace(hit, outcome=outcome, fa_end=fa_end, end_window=end_window)

    def _find_prefix_hit(
        self, block_hashes: Sequence[bytes], first_block: int, rewind_tokens: int
    ) -> Tuple[PrefixHit, str, int, Optional[Tuple[int, int]]]:
        """`find_prefix_hit`, which of `_LookupStats.OUTCOMES` it came to, where the full-attention hit ends, and the
        window pages (stored, needed) at that end -- None when a window probe failed."""
        if not block_hashes or self._addressing is None:
            return PrefixHit(0), "fa_miss", first_block, (0, 0)
        full_groups = tuple(g for g in self._peer_namespaces if g not in self._life_cycles)
        hit = self._count_leading(block_hashes, full_groups) if full_groups else len(block_hashes)
        if not self._life_cycles or hit == 0:
            return PrefixHit(hit), ("full" if hit else "fa_miss"), first_block + hit, (0, 0)

        tokens_per_block = self._addressing.tokens_per_block
        end = first_block + hit
        # The search for a stored prompt end goes back at most `rewind_tokens`;
        # past that, only the fallback looks.
        lowest_end = max(first_block + 1, end - -(-rewind_tokens // tokens_per_block))

        # Every block some candidate end reads, probed in one call: the sinks,
        # and the tail from where the lowest end's window starts.
        probed: Dict[int, List[int]] = {}
        for layer_group_id in self._life_cycles:
            _, stale_end = self.stale_blocks(layer_group_id, lowest_end * tokens_per_block)
            probed[layer_group_id] = _live_blocks(
                self.sink_blocks(layer_group_id), stale_end, first_block, end
            )
        stored = self._probe_window_blocks(block_hashes, first_block, probed)
        if stored is None:
            return PrefixHit(0), "window_miss", end, None
        end_window = self._window_count(stored, first_block, end)

        for candidate in range(end, lowest_end - 1, -1):
            if self._window_complete(stored, first_block, candidate):
                outcome = "full" if candidate == end else "rewound"
                hit_at = PrefixHit(
                    candidate - first_block, self._present_from(stored, first_block, candidate)
                )
                return hit_at, outcome, end, end_window

        if not self._window_fallback or lowest_end <= first_block + 1:
            return PrefixHit(0), "window_miss", end, end_window

        # The fallback: probe each window group's blocks below what the first
        # call covered, then take the latest earlier end with a complete window.
        below: Dict[int, List[int]] = {}
        for layer_group_id, blocks in probed.items():
            low = max(first_block, self.sink_blocks(layer_group_id))
            first_probed = next((b for b in blocks if b >= low), end)
            below[layer_group_id] = list(range(low, first_probed))
        more = self._probe_window_blocks(block_hashes, first_block, below)
        if more is None:
            return PrefixHit(0), "window_miss", end, None
        for layer_group_id, blocks in more.items():
            stored[layer_group_id] |= blocks
        # Missing-block prefix sums per group over [first_block, end), so each
        # candidate's window is checked in constant time.
        missing: Dict[int, List[int]] = {}
        for layer_group_id, blocks in stored.items():
            sums = [0]
            for block in range(first_block, end):
                sums.append(sums[-1] + (block not in blocks))
            missing[layer_group_id] = sums
        for candidate in range(lowest_end - 1, first_block, -1):
            history_length = candidate * tokens_per_block
            complete = True
            for layer_group_id, sums in missing.items():
                sinks = self.sink_blocks(layer_group_id)
                tail_from = min(
                    candidate,
                    max(first_block, sinks, self.stale_blocks(layer_group_id, history_length)[1]),
                )
                sink_hi = max(first_block, min(sinks, candidate))
                if (
                    sums[sink_hi - first_block]
                    or sums[candidate - first_block] - sums[tail_from - first_block]
                ):
                    complete = False
                    break
            if complete:
                return (
                    PrefixHit(
                        candidate - first_block, self._present_from(stored, first_block, candidate)
                    ),
                    "recovered",
                    end,
                    end_window,
                )
        return PrefixHit(0), "window_miss", end, end_window

    def window_blocks_stored(
        self, block_hashes: Sequence[bytes], blocks_by_group: Dict[int, List[int]]
    ) -> Optional[Dict[int, Set[int]]]:
        """Which of the given sliding-window blocks (ordinals into `block_hashes`) have their page stored on every
        rank, per layer group, in one existence call; None if the probe failed (the scheduler's exact-end endpoint
        GC, ENDPOINT_GC_EXACT_ENV)."""
        if self._addressing is None:
            return None
        if not any(blocks_by_group.values()):
            return {layer_group_id: set() for layer_group_id in blocks_by_group}
        return self._probe_window_blocks(block_hashes, 0, blocks_by_group)

    def _probe_window_blocks(
        self, block_hashes: Sequence[bytes], first_block: int, blocks_by_group: Dict[int, List[int]]
    ) -> Optional[Dict[int, Set[int]]]:
        """Which of the given window-group blocks every rank holds, or None if the probe failed."""
        keys: List[str] = []
        for layer_group_id, blocks in blocks_by_group.items():
            keys.extend(
                _interleaved_keys(
                    self._peer_namespaces[layer_group_id],
                    [block_hashes[block - first_block] for block in blocks],
                )
            )
        present = self._probe(keys) if keys else []
        if present is None:
            return None
        stored: Dict[int, Set[int]] = {}
        index = 0
        for layer_group_id, blocks in blocks_by_group.items():
            stored[layer_group_id] = set()
            width = len(self._peer_namespaces[layer_group_id])
            for block in blocks:
                statuses = present[index : index + width]
                index += width
                if all(status == 1 for status in statuses):
                    stored[layer_group_id].add(block)
        return stored

    def _window_count(self, stored: Dict[int, Set[int]], first_block: int, end: int) -> Tuple[int, int]:
        """(stored, needed) window pages at `end` over every window group, blocks below `first_block` excluded."""
        history_length = end * self._addressing.tokens_per_block
        present = needed = 0
        for layer_group_id in self._life_cycles:
            blocks = stored[layer_group_id]
            live = _live_blocks(
                self.sink_blocks(layer_group_id),
                self.stale_blocks(layer_group_id, history_length)[1],
                first_block,
                end,
            )
            needed += len(live)
            present += sum(1 for block in live if block in blocks)
        return present, needed

    def _window_complete(
        self, stored: Dict[int, Set[int]], first_block: int, candidate: int
    ) -> bool:
        """Whether every window group holds the blocks it reads at `candidate`."""
        history_length = candidate * self._addressing.tokens_per_block
        return all(
            set(
                _live_blocks(
                    self.sink_blocks(layer_group_id),
                    self.stale_blocks(layer_group_id, history_length)[1],
                    first_block,
                    candidate,
                )
            )
            <= stored[layer_group_id]
            for layer_group_id in self._life_cycles
        )

    @staticmethod
    def _present_from(
        stored: Dict[int, Set[int]], first_block: int, candidate: int
    ) -> Dict[int, int]:
        """Per window group, the first block of the stored run that ends at `candidate`."""
        present_from = {}
        for layer_group_id, blocks in stored.items():
            block = candidate
            while block - 1 >= first_block and block - 1 in blocks:
                block -= 1
            present_from[layer_group_id] = block
        return present_from

    def _count_leading(self, block_hashes: Sequence[bytes], group_ids: Sequence[int]) -> int:
        """Leading blocks whose pages every rank holds in each of `group_ids`."""
        namespaces = [
            namespace
            for layer_group_id in group_ids
            for namespace in self._peer_namespaces[layer_group_id]
        ]
        keys = _interleaved_keys(namespaces, block_hashes)
        keys_per_block = len(namespaces)

        present = self._probe(keys)
        if present is None:
            return 0

        # Mooncake reports 1 for present, 0 for absent and a negative value for
        # a failed probe. Anything but a definite 1 is treated as a miss, and
        # the hit ends at the block holding the first one.
        first_miss = next(
            (index for index, status in enumerate(present) if status != 1), len(present)
        )
        return first_miss // keys_per_block

    def _probe(self, keys: List[str]) -> Optional[List[int]]:
        """`batch_is_exist` over `keys`, or None when the probe itself failed.

        Long key lists go out as concurrent chunks of `PROBE_CHUNK_ENV` keys, answered in order. Keys of a load that
        just failed on this rank answer absent for LOAD_COOLDOWN_ENV seconds without being sent (`_cooling`): an
        existence probe renews the master's read lease, which would keep refusing their removal.
        """
        if getattr(self, "_kv_pool_mode", None) is not None:
            # The pool's lookups go to the directory, ahead of admission (kv_pool/ctx_side, the scheduler's lookups):
            # nothing may fall back to an existence probe -- there is no store, and "absent" must never stand in for
            # "not known yet" (spec I5).
            raise RuntimeError(f"mooncake-store: an existence probe with {KV_POOL_ENV}={self._kv_pool_mode}")
        cooling = self._cooling(keys)
        if cooling:
            asked = [key for index, key in enumerate(keys) if index not in cooling]
            answered = self._probe(asked) if asked else []
            if answered is None:
                return None
            answers_left = iter(answered)
            return [0 if index in cooling else next(answers_left) for index in range(len(keys))]
        chunk = self._probe_chunk
        if self._probe_pool is None or chunk <= 0 or len(keys) <= chunk:
            chunks = [keys]
        else:
            chunks = [keys[start : start + chunk] for start in range(0, len(keys), chunk)]
        try:
            if len(chunks) == 1:
                answers = [self._store.batch_is_exist(chunks[0])]
            else:
                futures = [
                    self._probe_pool.submit(self._store.batch_is_exist, part) for part in chunks
                ]
                answers = [future.result() for future in futures]
        except Exception as exc:
            logger.warning(
                f"mooncake-store lookup failed; treating as a miss: "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )
            return None

        present: List[int] = []
        for part, answer in zip(chunks, answers):
            if len(answer) != len(part):
                logger.warning(
                    f"mooncake-store batch_is_exist returned {len(answer)} results for "
                    f"{len(part)} keys; treating as a miss"
                )
                return None
            present.extend(answer)
        return present

    # ---- load path ----

    def start_load_kv(self, stream: torch.cuda.Stream):
        """Pull this pass's pages into their GPU slots, or hand them to the loader thread.

        Synchronous loads land before the forward pass. An asynchronous prefix
        load's request is parked outside the batch, so its pages go to the
        loader thread and are reported through `get_finished_prefix_loads`.

        L1-exclusive first rescues what this iteration's allocations evicted,
        before any load or the forward can write those pages.
        """
        presaver = self.l1_presaver
        if presaver is not None:
            presaver.after_schedule(stream)
        self._poll_l1_peer()
        self._maybe_report_scans()
        tickets, self._landing_tickets = self._landing_tickets, {}
        if self._mem_diag is not None:
            line = self._mem_diag.report(self._device_index, time.monotonic())
            if line:
                logger.info(f"mooncake-store rank {self._rank} {line}")
        metadata: Optional[MooncakeStoreMetadata] = self.get_connector_meta()
        if metadata is None:
            self._abandon_landings(tickets, "no connector metadata was bound for its pass")
            return
        self._raise_load_error()

        now: List[RequestTransfers] = list(metadata.loads)
        finished: List[int] = []
        for prefix_load in getattr(metadata, "prefix_loads", ()):
            ticket = tickets.pop(prefix_load.reservation_id, None)
            if ticket is not None:
                if not prefix_load.is_async or getattr(prefix_load, "peer", None) is not None:
                    self._abandon_landings({prefix_load.reservation_id: ticket}, "it is not an asynchronous store load")
                else:
                    prefix_load.landing = ticket
                    self._landing_by_request[prefix_load.transfers.request_id] = ticket
            if prefix_load.is_async or getattr(prefix_load, "peer", None) is not None:
                self._queue_async_load(prefix_load, stream)
            else:
                now.append(prefix_load.transfers)
                finished.append(prefix_load.reservation_id)
        if now:
            staging = self._load_staging
            self._claim(now, "syncload")
            trailers: list = []
            self._load_pages(now, staging, _stream_handle(stream) if staging is not None else 0, trailers=trailers)
            bad = self._scan_load(now, stream, trailers=trailers if self._checksum else None)
            self._release(now, "syncload")
            if bad and getattr(self, "_receipts", False):
                # A synchronous load cannot fail its request, and with receipts a page may come without one: the
                # scheduler makes no synchronous offers then, and SYNC_LOAD_ENV=1 turns receipts off. Never run a
                # forward on bytes that failed or escaped verification.
                raise RuntimeError(
                    f"mooncake-store rank {self._rank}: a synchronous load failed verification ({bad} non-finite "
                    "elements + failed / unverifiable pages) with checksum receipts on"
                )
        if finished:
            with self._load_lock:
                self._finished_prefix_loads.extend(finished)
        self._abandon_landings(tickets, "its pass's metadata did not carry its load")

    def take_verdict_loads(self) -> List[int]:
        """The unified pool's landed-after-H2D mode (executor thread, right after `start_load_kv`): the request ids of
        the pool loads queued since the last call -- each gets a read-back verdict (CtxPool.take_good_verdicts /
        take_bad_verdicts), and its request computes over the load before that verdict. Empty with the mode off."""
        out, self._verdict_loads = self._verdict_loads, []
        return out

    def take_opened_landings(self) -> Dict[int, object]:
        """Fetch-at-bind step 1 (executor thread): {reservation: ticket} of the parked loads this worker queued with a
        ticket in no pass since the last call."""
        opened, self._opened_landings = self._opened_landings, {}
        return opened

    def set_landing_tickets(self, tickets: Dict[int, object]) -> None:
        """In-pass loads (executor thread, right before `start_load_kv`): the landing-gate tickets of this pass's loads
        that its forward computes over, by reservation id (the connector manager's `issue_landing_tickets`)."""
        self._landing_tickets = dict(tickets)

    def forget_landing(self, request_id: int) -> None:
        """The executor settled the request's in-pass load (it landed, or the request restarts): saves queued from
        now on are its own again (executor thread; a save already queued keeps the ticket it was queued with)."""
        self._landing_by_request.pop(request_id, None)

    def in_pass_load_refusals(self) -> List[str]:
        """Why this worker cannot serve in-pass loads (empty: it can)."""
        reasons = []
        if not torch.cuda.is_available():
            reasons.append("no CUDA device")
        if not self._config.role.loads:
            reasons.append("the worker does not load")
        if not self._load_wait_pages:
            reasons.append(f"{LOAD_WAIT_PAGES_ENV}=1 is required (a load must not wait for the stream its pass is on)")
        if self._kv_pool_mode is not None:
            if self._num_load_threads <= 0:
                reasons.append("no pool loader threads")
            if not getattr(self.kv_pool, "landed_after_h2d", False):
                # Its forward computes over the loaded pages before their read-back verdict: only safe behind the
                # landed-after-H2D guards (the hand-off, the pass's saves, the reuse tree and M4 wait for the
                # verdict; a bad one recomputes).
                reasons.append("the unified KV pool needs TRTLLM_KV_POOL_LANDED_AFTER_H2D=1 (its verdict guards)")
        elif self._num_load_threads <= 0 or not self._async_load_stagings:
            reasons.append("no asynchronous loader threads with staging")
        if self._l1_peer is not None:
            reasons.append("the shared L1 (TRTLLM_KV_L1_PEER) serves loads outside the landing gate")
        return reasons

    def _abandon_landings(self, tickets: Dict[int, object], why: str) -> None:
        """Release tickets whose loads will never run on this pass: failed, so their requests restart."""
        gate = self._landing_gate
        if not tickets or gate is None:
            return
        for ticket in tickets.values():
            gate.loader_failed(ticket)
        logger.error(
            f"mooncake-store rank {self._rank}: {len(tickets)} in-pass load(s) (reservations "
            f"{sorted(tickets)[:4]}) released failed because {why}; their requests restart"
        )

    def get_finished_prefix_loads(self) -> List[int]:
        """Reservations whose pages are on this rank's device since the last call."""
        self._raise_load_error()
        with self._load_lock:
            finished, self._finished_prefix_loads = self._finished_prefix_loads, []
        return finished

    def get_failed_prefix_loads(self) -> List[int]:
        """Reservations whose asynchronous load failed since the last call (restart mode only)."""
        with self._load_lock:
            failed, self._failed_prefix_loads = self._failed_prefix_loads, []
        return failed

    def loader_state(self) -> str:
        """The hang dump's host-side view of this worker's loads (hang_dump.py): each loader's last step and the
        landing gate's tickets. No CUDA call (`loader_streams` makes those)."""
        now = time.monotonic()
        lines = [f"mooncake-store rank {self._rank}: {self._load_queue.qsize()} loads queued"]
        for index, (name, since, reservation_id, pass_no) in sorted(dict(self._loader_steps).items()):
            stream = self._loader_streams.get(index)
            lines.append(
                f"loader {index}: {name} for {now - since:.1f} s (reservation {reservation_id}, landing pass {pass_no}), "
                f"stream {_stream_handle(stream):#x}"
            )
        gate = self._landing_gate
        if gate is not None:
            lines.append(gate.snapshot())
        return "\n".join(lines)

    def loader_streams(self) -> str:
        """The hang dump's CUDA view: whether each loader stream and the gate's streams and events are idle (queries,
        which block if the driver is stuck: the dump gives them a deadline)."""
        lines = [f"loader {index} stream {_stream_handle(stream):#x} idle {stream.query()}"
                 for index, stream in sorted(dict(self._loader_streams).items())]
        gate = self._landing_gate
        if gate is not None:
            lines.append(gate.query_device())
        return "\n".join(lines)

    def report_landing_failures(self, reservations: Sequence[int], why: str) -> None:
        """In-pass loads failed before any copy (the watchdog thread or the waiting executor won their claim): reported
        failed once, so the runtime restarts their requests."""
        logger.warning(
            f"mooncake-store rank {self._rank}: {len(reservations)} in-pass load(s) failed because {why} "
            f"(reservations {list(reservations)[:4]}); their requests restart"
        )
        with self._load_lock:
            self._failed_prefix_loads.extend(reservations)

    def set_landing_gate(self, gate) -> None:
        """The executor's landing gate (connectors/landing_gate.py) for loads their pass computes over in flight
        (`PrefixLoadTransfers.landing`), and the thread that times their loads out: a load the watchdog releases is
        reported failed here, once, so the runtime restarts its request."""
        self._landing_gate = gate
        from ..landing_gate import FETCH_AT_BIND_ENV

        self._fetch_at_bind = gate is not None and os.environ.get(FETCH_AT_BIND_ENV, "0").strip() == "1"
        if gate is None or self._landing_watchdog is not None:
            return
        if self._kv_pool_mode is None:  # the pool's loads run no scan kernel on this card (spec I9)
            self._warm_landing_kernels()
        self._landing_watchdog_stop = threading.Event()

        def watch():
            while not self._landing_watchdog_stop.wait(LANDING_WATCHDOG_TICK_S):
                released = gate.scan()
                if released:
                    self.report_landing_failures(released, "no loader claimed it in time (the watchdog)")

        self._landing_watchdog = threading.Thread(
            target=watch, daemon=True, name=f"mooncake-store-landing-watchdog-{self._rank}"
        )
        self._landing_watchdog.start()

    def _warm_landing_kernels(self) -> None:
        """In-pass loads: the post-load scan's kernel (`_scan_load`, the same variant a copy-on-save snapshot runs) is
        compiled and loaded on its first call, which may be a rank's first load, before it ever saved: load it now, so
        no load pays the compile."""
        if self._device_index is None or not torch.cuda.is_available() or not (self._nonfinite_scan or self._checksum):
            return
        device = torch.device("cuda", self._device_index)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            scratch = torch.zeros(4096, dtype=torch.uint8, device=device)
            counts = torch.zeros(2, dtype=torch.int64, device=device)
            per = torch.zeros(1, dtype=torch.int32, device=device)
            sums = (
                torch.zeros(max(1, self._trailer_regions), dtype=torch.int64, device=device) if self._checksum else None
            )
            scan_nonfinite(
                [(scratch.data_ptr(), scratch.numel(), self._kv_element_size, 0, 0)],
                counts, self._kv_element_size, stream, per, sums=sums, scan=self._nonfinite_scan,
            )
        stream.synchronize()

    def set_page_ready_source(
        self, source: Optional[Callable[[int, Sequence[int]], Optional[Dict[int, object]]]]
    ) -> None:
        """LOAD_WAIT_PAGES_ENV: how a store load finds its pages' ready events.

        `source(request_id, layer_group_ids)` returns {layer group id: KVCacheManagerV2 PageStorageSnapshot} of an
        active request, or None. The executor sets it at start (None: it has none to offer); it is called on the
        executor thread when a load is queued. Where no load could take the page waits the switch is refused here.
        """
        self._page_ready_source = source
        if not self._load_wait_pages:
            return
        if not self._config.role.loads:
            self._load_wait_pages = False  # nothing loads here: nothing to wait for
            return
        reasons = self._page_wait_refusals(source)
        if reasons:
            self._load_wait_pages = False
            self.note_refused_switch(LOAD_WAIT_PAGES_ENV, reasons, "every load waits for the executor stream as before")
            return
        if self._rank == 0:
            logger.info(
                f"{LOAD_WAIT_PAGES_ENV}=1: an asynchronous {'pool' if self._kv_pool_mode else 'store'} load waits "
                "for its pages' previous users (KVCacheManagerV2 page ready events), not the executor stream; "
                f"fallbacks are counted in the {'pool stats line' if self._kv_pool_mode else 'loader report'}"
            )

    def _page_wait_refusals(self, source) -> List[str]:
        """Why LOAD_WAIT_PAGES_ENV cannot take effect on any of this rank's loads (empty: it can)."""
        reasons = []
        if source is None:
            reasons.append(
                "the executor offers no page-storage snapshots (a KV cache manager other than KVCacheManagerV2, or "
                "SWA scratch reuse)"
            )
        if self._kv_pool_mode is not None:  # the pool's loader threads copy on streams of their own, no staging
            if not getattr(self, "_pool_streams", None):
                reasons.append("the pool has no loader streams")
            if os.environ.get(VICTIM_PAGES_ENV, "").strip() == "1":
                reasons.append(
                    f"victim pages ({VICTIM_PAGES_ENV}=1): a revoked lent page's last users are not known to be in its "
                    "ready event"
                )
        elif not self._async_load_stagings:
            reasons.append("no asynchronous loader threads with staging")
        return reasons

    def note_refused_switch(self, env: str, reasons: Sequence[str], fallback: str) -> None:
        """A switch set to 1 that cannot take effect on this rank (start time): one WARNING line and, in the unified
        pool's mode, a flag on the context pool's stats line (`refused_<env>`: 1), so a readout sees the refusal."""
        logger.warning(f"mooncake-store rank {self._rank}: {env}=1 refused ({'; '.join(reasons)}); {fallback}")
        pool = self.kv_pool if self._kv_pool_mode is not None else None
        counts = getattr(pool, "counts", None)
        if isinstance(counts, dict):
            counts[f"refused_{env}"] = 1

    def _page_waits(self, transfers: RequestTransfers) -> Optional[_PageWaits]:
        """The page waits of one store load, or None: fall back to the executor-stream event (reason counted).

        Every page the load writes must be in its request's snapshot of that layer group, so that its ready event is
        among those waited for; a snapshot of an inactive request lists no pages, so it never passes.
        """
        reason = None
        snapshots = None
        targets: Dict[int, Set[int]] = defaultdict(set)
        if self._page_ready_source is None:
            reason = "no_source"  # never offered (an offer of none refuses the switch at start)
        else:
            for page in transfers.pages:
                targets[page.layer_group_id].add(page.page_index)
            try:
                snapshots = self._page_ready_source(transfers.request_id, sorted(targets))
            except Exception as exc:
                reason = "source_error"
                logger.warning_once(
                    f"mooncake-store rank {self._rank}: {LOAD_WAIT_PAGES_ENV}: the page-storage snapshot failed "
                    f"({type(exc).__name__}: {exc}); this load waits for the executor stream",
                    key="mooncake_store_page_waits_source_error",
                )
            if reason is None and snapshots is None:
                reason = "unknown_request"
            if reason is None and not _snapshots_cover(snapshots, targets):
                reason = "page_not_in_snapshot"
        pool = self.kv_pool if self._kv_pool_mode is not None else None
        if reason is not None:
            with self._load_lock:
                self._page_wait_fallbacks[reason] += 1
            if pool is not None:  # on the pool's stats line; the executor thread is the only writer of these keys
                key = f"page_wait_fallback_{reason}"
                pool.counts[key] = pool.counts.get(key, 0) + 1
            return None
        if pool is not None:
            pool.counts["page_wait_loads"] = pool.counts.get("page_wait_loads", 0) + 1
        return _PageWaits(snapshots[group] for group in sorted(targets))

    def _page_wait_fallback_report(self) -> str:
        """The loads that fell back to the stream event under LOAD_WAIT_PAGES_ENV since the last call."""
        with self._load_lock:
            counts, self._page_wait_fallbacks = self._page_wait_fallbacks, defaultdict(int)
        if not counts:
            return ""
        return "; waited for the executor stream instead: " + ", ".join(
            f"{reason} {count}" for reason, count in sorted(counts.items())
        )

    def _queue_async_load(self, prefix_load: PrefixLoadTransfers, stream) -> None:
        """Hand a parked request's pages to the loader thread.

        The pages were just allocated, and their previous owner's last forward
        may still be queued on the executor's stream, so the loader waits for
        an event recorded there before it writes them -- or, under
        LOAD_WAIT_PAGES_ENV, only for the pages' own ready events. A peer load
        (TRTLLM_KV_L1_PEER) goes to the shared L1's own loader with the
        stream event, so waiting for a donor's grant never holds up the store
        loads.
        """
        peer = getattr(prefix_load, "peer", None)
        if peer is not None:
            ready = None
            if torch.cuda.is_available():
                ready = torch.cuda.Event()
                ready.record(stream)
            reservation_id = prefix_load.reservation_id
            service = self._l1_peer
            if service is None:
                self._peer_load_done(reservation_id, peer, PeerLoadError("off", "the shared L1 has stopped"))
                return
            service.submit(peer, ready, lambda error: self._peer_load_done(reservation_id, peer, error))
            return
        if not prefix_load.transfers.pages:
            ticket = getattr(prefix_load, "landing", None)
            if ticket is not None and self._landing_gate is not None and self._landing_gate.claim(ticket):
                # Nothing to copy: issued and landed with its pass's prior work.
                self._landing_gate.issued_after(ticket, stream)
                self._landing_gate.landed(ticket)
            with self._load_lock:
                self._finished_prefix_loads.append(prefix_load.reservation_id)
            return
        if getattr(prefix_load, "landing", None) is None and self._fetch_at_bind and self._landing_gate is not None:
            # Fetch-at-bind step 1: it goes out parked with a ticket in no pass, so that a later pass may compute over
            # it in flight (the connector manager attaches the ticket then); its saves, should one, follow the ticket.
            ticket = self._landing_gate.open_load(prefix_load.reservation_id)
            prefix_load.landing = ticket
            self._opened_landings[prefix_load.reservation_id] = ticket
            self._landing_by_request[prefix_load.transfers.request_id] = ticket
        ready = None
        if torch.cuda.is_available():
            if self._load_wait_pages:
                timer = self.host_timer
                started = time.perf_counter() if timer is not None else 0.0
                ready = self._page_waits(prefix_load.transfers)
                if timer is not None:  # the executor thread, in start_batch or a parked load's dispatch
                    timer.note_sub("load.page_waits", time.perf_counter() - started)
            if ready is None:
                ready = torch.cuda.Event()
                ready.record(stream)
        self._claim([prefix_load.transfers], "load")
        if self._kv_pool_mode is not None and getattr(self.kv_pool, "landed_after_h2d", False):
            self._verdict_loads.append(prefix_load.transfers.request_id)
        self._load_queue.put(
            (
                prefix_load.reservation_id,
                prefix_load.transfers,
                ready,
                time.monotonic(),
                getattr(prefix_load, "landing", None),
            )
        )

    def _raise_load_error(self) -> None:
        """Surface a loader-thread failure on the executor thread.

        A parked request whose pages did not all land can neither run nor be
        reported done, and under tensor parallelism the ranks cannot agree to
        restart it, so the failure is fatal, as on the synchronous path.
        """
        with self._load_lock:
            error = self._load_error
        if error is not None:
            raise RuntimeError(
                f"mooncake-store: an asynchronous prefix load failed on rank {self._rank}"
            ) from error

    def _drain_loads(self, index: int, started: threading.Event) -> None:
        """A loader thread: one parked request at a time, on its own stream and staging."""
        try:
            if self._device_index is not None:
                # A new thread starts on device 0; see `_drain_saves`.
                torch.cuda.set_device(self._device_index)
            staging = self._async_load_stagings[index] if self._async_load_stagings else None
            stream = (
                torch.cuda.Stream() if staging is not None and torch.cuda.is_available() else None
            )
            handle = _stream_handle(stream)
            if stream is not None:
                self._loader_streams[index] = stream
                logger.info(f"mooncake-store rank {self._rank} loader {index}: stream {handle:#x}")
        except Exception as exc:
            logger.error(
                f"mooncake-store load thread failed to start on rank {self._rank}: "
                f"{type(exc).__name__}: {exc}"
            )
            with self._load_lock:
                if self._load_startup_error is None:
                    self._load_startup_error = exc
            return
        finally:
            started.set()
        stats = _LoadStats()
        want_split = stream is not None and os.environ.get(LOAD_SPLIT_ENV, "0") == "1"
        while True:
            self._loader_steps[index] = ("idle", time.monotonic(), None, None)
            item = self._load_queue.get()
            if item is None:
                return
            reservation_id, transfers, ready, queued_at, ticket = item
            began = time.monotonic()
            pass_no = getattr(ticket, "pass_no", None)

            def step(name, reservation_id=reservation_id, pass_no=pass_no):
                self._loader_steps[index] = (name, time.monotonic(), reservation_id, pass_no)

            step("page waits")
            cpu_began = time.thread_time()
            gate = self._landing_gate if ticket is not None else None
            diag = self._mem_diag
            window = [None]  # MEM_DIAG_ENV: the counters when the load's window opened

            def claim(gate=gate, ticket=ticket, diag=diag, window=window):
                owned = gate.claim(ticket)
                if owned and diag is not None:
                    window[0] = _memory_counters(self._device_index)
                return owned

            page_wait = isinstance(ready, _PageWaits)
            split = {"stream": stream, "get_s": 0.0, "h2d": []} if want_split else None
            if split is not None:
                e0 = torch.cuda.Event(enable_timing=True)
                e0.record(stream)
            try:
                if page_wait:
                    # LOAD_WAIT_PAGES_ENV: only the previous users of the request's pages, on this stream (a load
                    # with page waits always has staging, so a stream); the store may still run ahead.
                    ready.queue_on(handle)
                    stats.page_waits += 1
                elif ready is not None:
                    if stream is not None:
                        # The store fills host slots and may run ahead; only
                        # the scatters onto the pages wait for their release.
                        stream.wait_event(ready)
                    else:
                        ready.synchronize()
                if split is not None:
                    er = torch.cuda.Event(enable_timing=True)
                    er.record(stream)
                trailers: list = []
                if diag is not None and gate is None:
                    window[0] = _memory_counters(self._device_index)
                loaded_bytes = self._load_pages(
                    [transfers],
                    staging,
                    handle,
                    split,
                    trailers=trailers,
                    claim=claim if gate is not None else None,
                    step=step,
                    sync_last=gate is None,
                )
                if gate is not None:
                    # In-pass: every copy is enqueued -- record the completion event after them and let the forward
                    # go (its stream waits on that event); the last copies overlap its launch. Then this thread waits
                    # for its own stream only, which waits for nothing of the forward's.
                    step("issued")
                    gate.issued_after(ticket, stream)
                    _sync_stream(handle)
                step("scan")
                bad = self._scan_load([transfers], stream, trailers=trailers if self._checksum else None)
                if bad:
                    raise RuntimeError(
                        f"the loaded pages failed verification ({bad} non-finite elements + checksum-mismatched "
                        f"(no receipt) + unverified pages; {NONFINITE_SCAN_ENV} / {CHECKSUM_ENV})"
                    )
                if gate is not None:
                    gate.landed(ticket)
                    stats.landed += 1
                if window[0] is not None:
                    diag.window("in-pass" if gate is not None else "parked", window[0],
                                _memory_counters(self._device_index))
            except _LostClaim:
                # The watchdog or the waiting executor failed this load before its first copy: nothing to undo.
                self._release([transfers], "load")
                self._l1_load_ended(transfers, False)
                stats.lost_claims += 1
                continue
            except Exception as exc:
                if gate is not None:
                    # Whatever this load enqueued has finished before it is reported failed: before its issue the
                    # forward goes on without it, after it the forward ran over it; either way its request restarts.
                    _sync_stream(handle)
                    gate.loader_failed(ticket)
                if window[0] is not None:
                    diag.window("in-pass" if gate is not None else "parked", window[0],
                                _memory_counters(self._device_index))
                self._release([transfers], "load")
                self._l1_load_ended(transfers, False)
                # Thread boundary: the executor thread raises it on its next
                # call, rather than leaving the request parked forever.
                logger.error(
                    f"mooncake-store rank {self._rank} failed the asynchronous load "
                    f"of reservation {reservation_id}: {type(exc).__name__}: {exc}"
                )
                with self._load_lock:
                    if self._restart_failed_loads or ticket is not None:
                        # The load has ended (nothing of it is still in flight),
                        # so the runtime may drop the pages and recompute (an
                        # in-pass load's request always restarts: its forward
                        # computed without its bytes).
                        self._failed_prefix_loads.append(reservation_id)
                    elif self._load_error is None:
                        self._load_error = exc
                continue
            step("landed")
            self._release([transfers], "load")
            self._l1_load_ended(transfers, True)
            with self._load_lock:
                self._finished_prefix_loads.append(reservation_id)
            if split is not None:
                # Every event completed: the stream was synchronized after the last batch (here or in _load_pages).
                stats.add_split(
                    e0.elapsed_time(er),
                    1000.0 * split["get_s"],
                    sum(a.elapsed_time(b) for a, b in split["h2d"]),
                    page_wait=page_wait,
                )
            cpu = time.thread_time() - cpu_began
            stats.cpu_s += cpu
            stats.cpu_max_s = max(stats.cpu_max_s, cpu)
            report = stats.add(
                len(transfers.pages), loaded_bytes, began - queued_at, time.monotonic() - began
            )
            if report:
                fallbacks = self._page_wait_fallback_report() if self._load_wait_pages and index == 0 else ""
                logger.info(
                    f"mooncake-store rank {self._rank} loader {index}: {report}, "
                    f"{self._load_queue.qsize()} queued{fallbacks}"
                )

    def _peer_load_done(self, reservation_id: int, peer_load: PeerLoad, error: Optional[BaseException]) -> None:
        """A peer load ended (TRTLLM_KV_L1_PEER; called on the shared L1's loader thread, or here when it is off).

        Never fatal and never stuck: any failure -- the donor declined, no grant in time, a window page the donor
        does not hold, a copy error, shutdown -- reports the reservation failed and re-offerable, so the runtime
        drops the request's pages and restarts it with the store offered again (the route is released either way).
        """
        if error is not None:
            exc = error
            reason = exc.reason if isinstance(exc, PeerLoadError) else "copy_error"
            with self._load_lock:
                self._peer_failed.add(reservation_id)
                self._failed_prefix_loads.append(reservation_id)
                self._peer_load_failures += 1
                count = self._peer_load_failures
            if count <= 20 or count % 1000 == 0 or reason == "copy_error":
                logger.warning(
                    f"kv-l1-peer rank {self._rank}: peer load {reservation_id} of request {peer_load.request_id} "
                    f"[{peer_load.start}, {peer_load.end}) from rank {peer_load.donor} failed ({reason}): "
                    f"{type(exc).__name__}: {exc}; the request restarts with the store offered ({count} so far)"
                )
            return
        with self._load_lock:
            self._finished_prefix_loads.append(reservation_id)

    def _l1_load_ended(self, transfers: RequestTransfers, landed: bool) -> None:
        """L1-exclusive: tell the pre-saver an asynchronous load ended (loader thread; evictor demotion)."""
        presaver = self.l1_presaver
        if presaver is not None:
            presaver.on_load_landed(transfers, landed)

    def _load_pages(
        self,
        transfers: Sequence[RequestTransfers],
        staging: Optional[HostStagingPool],
        handle: int,
        split: Optional[dict] = None,
        trailers: Optional[list] = None,
        claim: Optional[Callable[[], bool]] = None,
        step: Optional[Callable[[str], None]] = None,
        sync_last: bool = True,
    ) -> int:
        """Fetch pages batch by batch and land them on the device before returning.

        `claim` (a landing-gate load): asked once, right before the first write to a device page; False (the
        watchdog or the waiting executor failed the load) raises `_LostClaim` with nothing written. Without
        `sync_last` the last batch's copies are only enqueued (an in-pass load: its completion event orders them).

        Shared by the executor thread (synchronous loads, on its stream) and the
        loader thread (on its own stream and staging pool).

        Returns:
            The bytes loaded.
        """
        if getattr(self, "_kv_pool_mode", None) is not None:
            # Pool loads copy straight from the host arena and are read back (`_drain_pool_loads`); the pool makes
            # no synchronous offer, so nothing reaches the store's staged path.
            raise RuntimeError(f"mooncake-store: a store load with {KV_POOL_ENV}={self._kv_pool_mode}")
        keys, addresses, sizes, total_pages = self._resolve(transfers)
        if not keys:
            return 0
        meta = self._dg2_meta(transfers) if self._dg2 is not None else None
        chosen = (
            [self._dg2_selected(m[1], k) for k, m in zip(keys, meta)] if meta is not None else None
        )

        for start, batch in zip(
            range(0, len(keys), self._batch_size),
            zip(
                _batched(keys, self._batch_size),
                _batched(addresses, self._batch_size),
                _batched(sizes, self._batch_size),
            ),
        ):
            batch_keys, batch_addresses, batch_sizes = batch
            if step is not None:
                step(f"get, batch at page {start} of {len(keys)}")
            trailer = self._trailer_bytes
            if staging is None:
                if trailer:
                    raise RuntimeError(
                        f"{CHECKSUM_ENV}: a load without host staging cannot receive the page trailers"
                    )
                if claim is not None:  # the store writes the device pages itself
                    if not claim():
                        raise _LostClaim()
                    claim = None
                target_addresses, target_sizes = list(batch_addresses), list(batch_sizes)
            else:
                # With the checksum each object is the page plus its trailer; the trailer stays in the slot.
                target_addresses, target_sizes = describe_batch_for_get(
                    staging, [list(z) + [trailer] for z in batch_sizes] if trailer else batch_sizes
                )
            t_get = time.monotonic()
            results = list(
                self._store.batch_get_into_multi_buffers(
                    list(batch_keys), target_addresses, target_sizes
                )
            )
            for attempt in range(self._load_retries):
                if len(results) != len(batch_keys):
                    break
                again = [
                    i for i, result in enumerate(results) if not isinstance(result, int) or result < 0
                ]
                if not again:
                    break
                time.sleep(LOAD_RETRY_BACKOFF_S * (attempt + 1))
                retried = self._store.batch_get_into_multi_buffers(
                    [batch_keys[i] for i in again],
                    [target_addresses[i] for i in again],
                    [target_sizes[i] for i in again],
                )
                for i, result in zip(again, retried):
                    results[i] = result
                logger.warning(
                    f"mooncake-store rank {self._rank} retried {len(again)} failed page loads "
                    f"(attempt {attempt + 1} of {self._load_retries})"
                )
            if split is not None:
                split["get_s"] += time.monotonic() - t_get
            failed = [
                key
                for key, result in zip(batch_keys, results)
                if not isinstance(result, int) or result < 0
            ]
            if failed or len(results) != len(batch_keys):
                # The runtime already counted these tokens as computed, so a
                # partial load would leave the forward pass reading
                # uninitialized KV and silently producing wrong tokens.
                raise RuntimeError(
                    f"mooncake-store failed to load {len(failed) or len(batch_keys)} of "
                    f"{len(batch_keys)} pages; the affected KV slots were already "
                    f"reported as computed. First failure: {failed[:1]}"
                )
            picked = (
                [i for i in range(len(batch_keys)) if chosen[start + i]] if meta is not None else []
            )
            if getattr(self, "_evidence", None) is not None and staging is not None:
                self._evidence_get(transfers, start, batch_keys, target_addresses, batch_sizes)
            if picked and staging is not None:
                # What the pool returned, before it touches the device.
                self._dg2_host(
                    "LG",
                    # payload only (the trailer excluded), comparable with SS / LD / LE
                    [(batch_keys[i], target_addresses[i][0], sum(batch_sizes[i]), meta[start + i]) for i in picked],
                )
            if trailers is not None and trailer and staging is not None:
                # The trailers sit right after each page's payload in its slot; read them before the next batch
                # reuses the slots (host memory the get just filled).
                for i, page_sizes in enumerate(batch_sizes):
                    raw = ctypes.string_at(int(target_addresses[i][0]) + sum(page_sizes), trailer)
                    trailers.append(unpack_trailer(raw, self._trailer_regions))
            if staging is not None:
                # Only reached once every page in the batch landed, so no slot
                # holding a failed read is copied over a device page.
                if claim is not None:  # the first write to a device page
                    if not claim():
                        raise _LostClaim()
                    claim = None
                if step is not None:
                    step(f"host-to-device, batch at page {start} of {len(keys)}")
                if split is not None:
                    h0 = torch.cuda.Event(enable_timing=True)
                    h0.record(split["stream"])
                unstage_batch_after_get(staging, batch_addresses, batch_sizes, handle)
                if split is not None:
                    h1 = torch.cuda.Event(enable_timing=True)
                    h1.record(split["stream"])
                    split["h2d"].append((h0, h1))
                # The next batch reuses the slots and the forward pass reads
                # these pages, so the scatter has to complete before either
                # (an in-pass load's forward waits on its completion event).
                if sync_last or meta is not None or start + len(batch_keys) < len(keys):
                    if step is not None:
                        step(f"stream sync, batch at page {start} of {len(keys)}")
                    _sync_stream(handle)
            if picked:
                self._dg2_device(
                    "LD",
                    [(batch_keys[i], batch_addresses[i], batch_sizes[i], meta[start + i]) for i in picked],
                )

        if self._digest_file is not None:
            _sync_stream(handle)
            self._write_digests("L", keys, addresses, sizes)
        if meta is not None:
            # Again just before the request is released: a page changed since its scatter had another writer.
            self._dg2_device(
                "LE", [(k, a, z, m) for k, a, z, m, c in zip(keys, addresses, sizes, meta, chosen) if c]
            )
        logger.debug(f"mooncake-store rank {self._rank} loaded {total_pages} pages")
        return sum(sum(page_sizes) for page_sizes in sizes)

    def _write_digests(
        self, op: str, keys: Sequence[str], addresses: Sequence[List[int]], sizes: Sequence[List[int]]
    ) -> None:
        """Append "<op> <key> <sha256>" per page of device bytes (DIGEST_DIR_ENV, tests only)."""
        if torch.cuda.is_available() and self._device_index is not None:
            torch.cuda.set_device(self._device_index)
        lines = [
            f"{op} {key} {_device_page_digest(page_addresses, page_sizes)}\n"
            for key, page_addresses, page_sizes in zip(keys, addresses, sizes)
        ]
        with self._digest_lock:
            self._digest_file.writelines(lines)

    # ---- DIGEST2 diagnostic (s8mcdg) ----

    @staticmethod
    def _dg2_meta(transfers: Sequence[RequestTransfers]) -> List[Tuple[int, int, int, bytes]]:
        """(request, layer group, page index, block hash) per page, in `_resolve`'s order."""
        return [
            (entry.request_id, page.layer_group_id, page.page_index, page.block_hash)
            for entry in transfers
            for page in entry.pages
        ]

    def _dg2_selected(self, layer_group_id: int, key: str) -> bool:
        if layer_group_id in self._life_cycles:
            return True
        try:
            return int(key[-8:], 16) % self._dg2_sample == 0
        except ValueError:
            return False

    def _dg2_write(self, lines: List[str]) -> None:
        if lines:
            with self._dg2_lock:
                self._dg2.writelines(lines)

    def _dg2_device(self, op, items) -> None:
        """Digest device pages now: items of (key, addresses, sizes, (request, group, page, hash))."""
        if torch.cuda.is_available() and self._device_index is not None:
            torch.cuda.set_device(self._device_index)
        now = time.time()
        self._dg2_write(
            [
                f"{op} {key} {_device_page_digest(a, z)} {now:.6f} {self._rank} {m[0]} {m[1]} {m[2]}\n"
                for key, a, z, m in items
            ]
        )

    def _dg2_host(self, op, items) -> None:
        """Digest host staging slots now: items of (key, slot address, size, meta)."""
        now = time.time()
        self._dg2_write(
            [
                f"{op} {key} {hashlib.sha256(ctypes.string_at(int(a), int(z))).hexdigest()} {now:.6f} "
                f"{self._rank} {m[0]} {m[1]} {m[2]}\n"
                for key, a, z, m in items
            ]
        )

    def _dg2_mark(self, op, items, values) -> None:
        now = time.time()
        self._dg2_write(
            [f"{op} {key} {v} {now:.6f} {self._rank} {m[0]} {m[1]} {m[2]}\n" for (key, m), v in zip(items, values)]
        )

    def _claim(self, transfers: Sequence[RequestTransfers], kind: str) -> None:
        """Record the pages a save or load now owns; report a page another request's save or load still owns."""
        claims = getattr(self, "_evidence_claims", None)
        if claims is not None:
            claims.note(transfers, kind)
        if self._dg2 is None:
            return
        now = time.time()
        aliases = []
        with self._dg2_lock:
            for entry in transfers:
                for page in entry.pages:
                    slot = (page.layer_group_id, page.page_index)
                    holders = self._claims[slot]
                    for rid, other_kind, block_hash, _t in holders:
                        if rid != entry.request_id and block_hash != page.block_hash:
                            aliases.append(
                                f"A {slot[0]} {slot[1]} {now:.6f} {self._rank} {entry.request_id} {kind} "
                                f"{page.block_hash.hex()} {rid} {other_kind} {block_hash.hex()}\n"
                            )
                    holders.append((entry.request_id, kind, page.block_hash, now))
            if aliases:
                self._dg2.writelines(aliases)
                self._alias_count += len(aliases)
                count = self._alias_count
        if aliases and (count <= 20 or count % 1000 < len(aliases)):
            logger.warning(
                f"mooncake-store rank {self._rank} DIGEST2 alias: {len(aliases)} page(s) of request "
                f"{transfers[0].request_id if transfers else '?'} ({kind}) still owned by another request's save or "
                f"load ({count} so far): {aliases[0].strip()}"
            )

    def _release(self, transfers: Sequence[RequestTransfers], kind: str) -> None:
        if self._dg2 is None:
            return
        with self._dg2_lock:
            for entry in transfers:
                for page in entry.pages:
                    slot = (page.layer_group_id, page.page_index)
                    holders = self._claims.get(slot)
                    if not holders:
                        continue
                    for i, (rid, other_kind, block_hash, _t) in enumerate(holders):
                        if rid == entry.request_id and other_kind == kind and block_hash == page.block_hash:
                            del holders[i]
                            break
                    if not holders:
                        del self._claims[slot]

    def wait_for_layer_load(self, layer_idx: int, stream: torch.cuda.Stream):
        """No-op: loads complete in `start_load_kv`.

        Transfers are whole pages, so every layer of a group lands in one
        store call and nothing is outstanding when the first layer runs.
        """

    def save_kv_layer(self, layer_idx: int, stream: torch.cuda.Stream):
        """No-op: saves are submitted once per pass in `wait_for_save`.

        A page is only complete when every layer of its group has written its
        slice, so there is no correct per-layer submission point.
        """

    # ---- save path ----

    def wait_for_save(self, stream: torch.cuda.Stream):
        """Hand this pass's saves to the background thread, gated on an event."""
        self._poll_l1_peer()
        metadata: Optional[MooncakeStoreMetadata] = self.get_connector_meta()
        held_removals = None
        saves = list(metadata.saves) if metadata is not None else []
        if metadata is not None and self._gc_thread is not None:
            removals = getattr(metadata, "window_removals", None)
            if removals:
                if self._gc_lease_aware and self._config.role.saves and saves:
                    # Queued by the save thread once this pass's saves, the new
                    # windows among them, have landed.
                    held_removals = list(removals)
                else:
                    self._queue_window_removals(removals)
        if metadata is None or not self._config.role.saves:
            return
        if not saves:
            return
        # In-pass loads: a save of a request whose passes computed over a load still in flight carries that load's
        # ticket; the save thread drops it if the load failed (its bytes were never on the pages it read).
        landing = {
            entry.request_id: self._landing_by_request[entry.request_id]
            for entry in saves
            if entry.request_id in self._landing_by_request
        } or None
        if self._copy_on_save:
            self._snapshot_and_queue(saves, stream, held_removals, landing)
            return

        # The pages are written by kernels still queued on this stream, so the
        # event is the handoff: the thread reads GPU memory only after the
        # pass retires, without the executor loop waiting for it.
        event = torch.cuda.Event(blocking=self._blocking_save_wait)
        event.record(stream)

        with self._save_lock:
            for transfers in saves:
                self._outstanding_saves[transfers.request_id] += 1
        self._claim(saves, "save")
        self._save_queue.put((event, saves, time.monotonic(), held_removals, None, None, landing))

    @property
    def requires_execution_stream_wait(self) -> bool:
        """Whether the executor must order its execution stream after `wait_for_save`'s stream (copy-on-save).

        The copies are ordered on the stream `wait_for_save` is given, and the KV cache manager reuses pages on the
        executor's execution stream (resumes, the next forward), which has to come after them.
        """
        return self._copy_on_save

    def _snapshot_and_queue(
        self, saves: List[RequestTransfers], stream: torch.cuda.Stream, held_removals, landing=None
    ) -> None:
        """Copy-on-save: copy this pass's pages into the ring now, ordered on `stream`, and queue their put.

        `stream` follows the pass's forward, so the copy reads the pages as the pass left them; it is issued on a stream
        of the worker's own (the batched copy API refuses the legacy default stream) that waits for `stream`, and
        `stream` then waits for the copy, so everything later on it -- and on the execution stream, which the executor
        orders after it (`requires_execution_stream_wait`) -- comes after the copy. Pages that do not fit the ring's
        free space are dropped from the end of the pass; with COPY_ON_SAVE_WAIT_ENV the executor thread first waits
        for the save threads to free one range for the whole pass, and with COPY_ON_SAVE_SPLIT_ENV a pass larger than
        the whole ring goes out in pieces (`_queue_in_pieces`).
        """
        if getattr(self, "kv_pool", None) is not None:
            self._snapshot_to_pool(saves, stream, **({"landing": landing} if landing else {}))
            if not getattr(self, "_reference_arm", False):
                return
            # The reference arm: the same pages go through the store as well (the copy-on-save ring below).
        began = time.monotonic()
        keys, addresses, sizes, _ = self._resolve(saves)
        meta = self._dg2_meta(saves) if self._dg2 is not None else None
        totals = [sum(page_sizes) for page_sizes in sizes]
        # Ring bytes after each page (the trailer, or the receipt's source).
        trailer = self._ring_tail
        ring = self._snapshot_ring
        waited = 0.0
        if self._copy_on_save_wait and keys:
            if self._copy_on_save_split and sum(totals) + trailer * len(totals) > ring.capacity:
                self._queue_in_pieces(
                    saves, keys, addresses, sizes, totals, meta, stream, held_removals, began, landing
                )
                return
            waited = self._wait_for_ring_room(ring, sum(totals) + trailer * len(totals))
        room = ring.largest()
        kept = need = 0
        for total in totals:
            if need + total + trailer > room:
                break
            need += total + trailer
            kept += 1
        dropped = len(keys) - kept
        dropped_bytes = sum(totals[kept:])
        if dropped:
            trimmed, left = [], kept
            short_requests = set()
            for entry in saves:
                take = min(left, len(entry.pages))
                left -= take
                if take < len(entry.pages):
                    short_requests.add(entry.request_id)
                    if self._ledger:
                        self._count_ledger_drops(entry, take)
                trimmed.append(
                    entry
                    if take == len(entry.pages)
                    else RequestTransfers(
                        entry.request_id,
                        entry.pages[:take],
                        end_block=entry.end_block,
                        end_hash=entry.end_hash,
                        skipped=entry.skipped,
                    )
                )
            if held_removals:
                # A request whose pages were cut keeps the end it resumed from: its new end may be the part that was
                # not saved, and removing the old one too would leave the next turn neither (CODE_REVIEW 1109 H2).
                kept_removals = [
                    removal
                    for removal in held_removals
                    if getattr(removal, "request_id", None) is not None
                    and removal.request_id not in short_requests
                ]
                for request_id in short_requests & {getattr(r, "request_id", None) for r in held_removals}:
                    counts = self._ledger_drops.get(request_id)
                    if counts is not None:
                        counts[4] = 1
                self._withhold_removals(len(held_removals) - len(kept_removals), "its pass's pages did not fit the ring")
                held_removals = kept_removals or None
            if self._snapshot_stats.dropped_pages == 0:
                logger.warning(
                    f"mooncake-store rank {self._rank} copy-on-save: the ring had {room} B free, so {dropped} of "
                    f"{len(keys)} pages of this pass ({dropped_bytes} B) are not saved"
                )
        else:
            trimmed = saves
        need = self._queue_snapshot(
            trimmed, keys[:kept], addresses[:kept], sizes[:kept], totals[:kept],
            meta[:kept] if meta is not None else None, stream, held_removals, landing=landing,
        )
        if self._snapshot_stats.add(kept, need, dropped, dropped_bytes, time.monotonic() - began, waited):
            logger.info(
                f"mooncake-store rank {self._rank} copy-on-save: "
                f"{self._snapshot_stats.report(ring.take_peak(), ring.capacity)}"
            )

    def _snapshot_to_pool(self, saves: List[RequestTransfers], stream: torch.cuda.Stream, landing=None) -> None:
        """Pool mode's copy-on-save: the pass's pages go into the arena -- full attention into this rank's signing
        ring (and, under copy, into the grains the directory gave the request's new blocks), window snapshot and
        rewind tail pages into the request's window write target -- on the copy stream after `stream`, and `stream`
        after the copies (kv_pool/ctx_side.CtxPool.snapshot); the mover signs them once the copies ran. Nothing is
        put anywhere. `landing`: {request id: landing ticket} of the pass's requests that computed over their in-pass
        load (only behind the pool's landed-after-H2D guards, `in_pass_load_refusals`): the pool gets each one's
        outcome as a callable (the landing gate's `outcome`: True landed, False failed, None pending; it calls it under
        its lock, and it never blocks) and keeps their saves invisible until it is True and their read-back verdict is
        good, and drops them otherwise."""
        copy_stream = self._snapshot_stream
        if getattr(self.kv_pool, "save_async", False):
            # SAVE_ASYNC_ENV: the pool runs the pass on its planner thread, later. The copies read the pages as this
            # pass left them: after the event recorded on `stream` now (not after whatever `stream` holds by then);
            # their own event is kept for the executor's join (`join_async_saves`) before it frees, slides or
            # allocates pages again.
            pass_event = torch.cuda.Event()
            pass_event.record(stream)

            def order_after():
                copy_stream.wait_event(pass_event)

            def order_before():
                event = torch.cuda.Event()
                event.record(copy_stream)
                with self._async_save_lock:
                    self._async_save_events.append(event)
        else:

            def order_after():
                copy_stream.wait_stream(stream)

            def order_before():
                event = torch.cuda.Event()
                event.record(copy_stream)
                stream.wait_event(event)

        kwargs = {}
        gate = self._landing_gate
        if landing and gate is not None:
            kwargs["landing"] = {rid: (lambda t=ticket: gate.outcome(t)) for rid, ticket in landing.items()}
        self.kv_pool.snapshot(saves, order_after=order_after, order_before=order_before, **kwargs)

    def _queue_snapshot(
        self, entries, keys, addresses, sizes, totals, meta, stream, removals, pieces=None, landing=None
    ) -> int:
        """Copy-on-save: copy `keys`' pages -- exactly the pages of `entries`, in order -- into one ring range, on the
        worker's copy stream after `stream` (and `stream` after the copy), and queue their put with `removals`; the ring
        bytes taken (0 with no pages). The caller has seen the range fit the ring's largest free one. `pieces`: the
        _PassPieces of a pass that goes out in pieces (COPY_ON_SAVE_SPLIT_ENV), whose last item carries its removals."""
        # Ring bytes after each page (the trailer, or the receipt's source) and how many of them belong to the object.
        trailer = self._ring_tail
        in_object = self._trailer_bytes
        ring = self._snapshot_ring
        kept = len(keys)
        need = sum(totals) + trailer * kept
        with self._save_lock:
            for entry in entries:
                self._outstanding_saves[entry.request_id] += 1
        # Recorded for the alias diagnostic at the moment the pages are read, and released once the copy is ordered:
        # a page reassigned after this is reassigned after the copy.
        self._claim(entries, "save")
        snapshot = None
        event: object = _Retired()
        if kept:
            offset = ring.take(need)
            if offset is None:  # cannot happen: the caller saw `need` fit the largest free range; only it takes
                raise RuntimeError("copy-on-save ring refused a range it reported free")
            base = ring.address(offset)
            dsts: List[int] = []
            srcs: List[int] = []
            lens: List[int] = []
            slot_addresses: List[int] = []
            position = 0
            for index in range(kept):
                slot_addresses.append(base + position)
                for address, size in zip(addresses[index], sizes[index]):
                    dsts.append(base + position)
                    srcs.append(int(address))
                    lens.append(int(size))
                    position += int(size)
                position += trailer
            if self._snapshot_stream is None:
                self._snapshot_stream = torch.cuda.Stream()
            copy_stream = self._snapshot_stream
            # REFERENCE_EVIDENCE_ENV: marked on `stream` at the point the copy waits for, before the wait.
            witness = (self._evidence_mark(entries, keys, kept, stream, copy_stream)
                       if getattr(self, "_evidence", None) is not None else None)
            copy_stream.wait_stream(stream)
            snapshot = _Snapshot(offset, list(keys), slot_addresses, [t + in_object for t in totals], meta or None)
            snapshot.evidence = witness
            snapshot.payload = tuple(totals)
            snapshot.region_sizes = tuple(tuple(int(z) for z in sizes[i]) for i in range(kept))
            if self._receipts:
                snapshot.page_ids = tuple(
                    (page.layer_group_id, page.block_hash) for entry in entries for page in entry.pages
                )
            if (self._nonfinite_scan or self._checksum) and self._device_index is not None:
                fork_indices, fork_owners, page_requests, index = [], [], [], 0
                for entry in entries:
                    take = min(len(entry.pages), kept - index)
                    if take <= 0:
                        break
                    page_requests.extend([entry.request_id] * take)
                    if getattr(entry, "fork", False):
                        fork_indices.extend(range(index, index + take))
                        fork_owners.append((entry.request_id, getattr(entry.branch, "end_block", None)))
                    index += take
                page_groups = [page.layer_group_id for entry in entries for page in entry.pages]
                regions = self._checksum_regions(page_groups, addresses, sizes, kept)
                scan_pages = [i for i in range(kept) for _ in sizes[i]]
                device = torch.device("cuda", self._device_index)
                # On the copy stream: zero-filled before the kernel there, and freed back to that stream's pool, so
                # no allocation on the executor's stream reuses them while the kernel still writes them (they were
                # on the executor's stream before: fills unordered with the kernel, and blocks free for the next step
                # while the kernel ran).
                with torch.cuda.stream(copy_stream):
                    counts = torch.zeros(2, dtype=torch.int64, device=device)
                    per = torch.zeros(len(regions), dtype=torch.int32, device=device)
                    sums = (
                        torch.zeros(kept * self._trailer_regions, dtype=torch.int64, device=device)
                        if self._checksum
                        else None
                    )
                # Same stream as the copy, after the pass: exactly the bytes the copy is about to read.
                scan_nonfinite(regions, counts, self._kv_element_size, copy_stream, per, sums=sums,
                               scan=self._nonfinite_scan)
                if self._nonfinite_scan:
                    host = torch.zeros(len(regions), dtype=torch.int32, pin_memory=True)
                    with torch.cuda.stream(copy_stream):
                        host.copy_(per, non_blocking=True)
                    snapshot.scan_pages = tuple(scan_pages)
                    snapshot.scan_counts = host
                if sums is not None:
                    host_sums = torch.zeros(sums.numel(), dtype=torch.int64, pin_memory=True)
                    with torch.cuda.stream(copy_stream):
                        host_sums.copy_(sums, non_blocking=True)
                    snapshot.checksums = host_sums
                snapshot.page_requests = tuple(page_requests)
                snapshot.fork_indices = tuple(fork_indices)
                snapshot.fork_owners = tuple(fork_owners)
            if landing and not snapshot.page_requests:
                # In-pass loads: the save thread drops the pages of a request whose load failed (`_without_requests`).
                snapshot.page_requests = tuple(entry.request_id for entry in entries for _ in entry.pages)[:kept]
            picked = (
                [i for i in range(kept) if self._dg2_selected(meta[i][1], keys[i])] if meta is not None else []
            )
            with torch.cuda.stream(copy_stream):
                for i in picked:
                    snapshot.before[i] = self._device_copy(addresses[i], sizes[i])
                snapshot.started = torch.cuda.Event(enable_timing=True)
                snapshot.finished = torch.cuda.Event(enable_timing=True)
                snapshot.started.record(copy_stream)
                handle = _stream_handle(copy_stream)
                if not _memcpy_batch(dsts, srcs, lens, handle):
                    for dst, src, size in zip(dsts, srcs, lens):
                        _memcpy_async(dst, src, size, _DEVICE_TO_HOST, handle)
                from ...kv_pool import note_d2h  # (here: no line above this file's Triton kernel moves)

                note_d2h("save", sum(lens))
                snapshot.finished.record(copy_stream)
                for i in picked:
                    snapshot.after[i] = self._device_copy(addresses[i], sizes[i])
            event = torch.cuda.Event(blocking=self._blocking_save_wait)
            event.record(copy_stream)
            stream.wait_event(event)
            if snapshot.evidence is not None and snapshot.evidence["truth"]:
                self._evidence_truth(snapshot.evidence, keys, addresses, sizes, kept)
        self._release(entries, "save")
        if pieces is not None:
            pieces.queued()
        self._save_queue.put((event, entries, time.monotonic(), removals, snapshot, pieces, landing))
        return need if kept else 0

    def _queue_in_pieces(
        self, saves, keys, addresses, sizes, totals, meta, stream, held_removals, began: float, landing=None
    ) -> None:
        """COPY_ON_SAVE_SPLIT_ENV: a pass larger than the whole ring goes out in pieces of whole pages, each at most
        1 / COPY_ON_SAVE_PIECE_SHARE of the ring, in page order. Each piece waits for its room like a pass and is a save
        item of its own (`_slice_entries`: a request cut across pieces keeps its end, endpoint and branch on the piece
        with its last page). The pass's held removals and its ends' ledger lines go with a last item queued after the
        pieces (`_finish_pieces`), so they are recorded once, when every piece is done. The executor thread returns
        once every piece's copy is ordered, before the next forward can reuse a page."""
        ring = self._snapshot_ring
        trailer = self._ring_tail
        budget = max(1, ring.capacity // COPY_ON_SAVE_PIECE_SHARE)
        plan, first, used = [], 0, 0
        for index, total in enumerate(totals):
            if index > first and used + total + trailer > budget:
                plan.append((first, index))
                first, used = index, 0
            used += total + trailer
        plan.append((first, len(totals)))
        pieces = _PassPieces(saves, held_removals)
        waited = 0.0
        taken = sent = 0
        for start, stop in plan:
            need = sum(totals[start:stop]) + trailer * (stop - start)
            waited += self._wait_for_ring_room(ring, need)
            if ring.largest() < need:  # the save threads freed no room in time: the rest of the pass drops
                break
            taken += self._queue_snapshot(
                self._slice_entries(saves, start, stop), keys[start:stop], addresses[start:stop], sizes[start:stop],
                totals[start:stop], meta[start:stop] if meta is not None else None, stream, None, pieces,
                landing=landing,
            )
            sent = stop
        dropped = len(keys) - sent
        if dropped:
            pieces.fail()
            if self._ledger:
                first = 0
                for entry in saves:
                    if first + len(entry.pages) > sent:
                        self._count_ledger_drops(entry, max(0, sent - first))
                    first += len(entry.pages)
        self._save_queue.put((_Retired(), None, time.monotonic(), None, None, pieces))
        if self._snapshot_stats.add(
            sent, taken, dropped, sum(totals[sent:]), time.monotonic() - began, waited, pieces=len(plan)
        ):
            logger.info(
                f"mooncake-store rank {self._rank} copy-on-save: "
                f"{self._snapshot_stats.report(ring.take_peak(), ring.capacity)}"
            )

    @staticmethod
    def _slice_entries(saves: Sequence[RequestTransfers], start: int, stop: int) -> List[RequestTransfers]:
        """A pass's entries cut to its pages [start, stop), pages counted across the entries in order. An entry whose
        last page is in the range keeps all its fields (its end, endpoint and branch go out with its last page); one cut
        before its last page keeps only its request id, its pages and its fork flag. Entries without pages go with the
        range that ends the pass."""
        total = sum(len(entry.pages) for entry in saves)
        parts, first = [], 0
        for entry in saves:
            last = first + len(entry.pages)
            if not entry.pages:
                if stop == total:
                    parts.append(entry)
            elif first < stop and last > start:
                lo, hi = max(start, first) - first, min(stop, last) - first
                if hi == len(entry.pages):
                    parts.append(entry if lo == 0 else replace(entry, pages=entry.pages[lo:hi]))
                else:
                    parts.append(RequestTransfers(entry.request_id, entry.pages[lo:hi], fork=entry.fork))
            first = last
        return parts

    def _wait_for_ring_room(self, ring: HostSnapshotRing, need: int) -> float:
        """COPY_ON_SAVE_WAIT_ENV: wait (executor thread) until the ring has one free range of `need` bytes, the whole
        pass; the seconds waited. The save threads give the room back as their puts land. A pass larger than the ring,
        or no room within COPY_ON_SAVE_WAIT_TIMEOUT_S, returns with what is free (the caller drops the rest), with an
        ERROR (the first ten and then every hundredth)."""
        if ring.largest() >= need:
            return 0.0
        waited = 0.0
        if need > ring.capacity:
            why = (f"a {need} B pass is larger than the {ring.capacity} B ring; raise {COPY_ON_SAVE_GIB_ENV} or set "
                   f"{COPY_ON_SAVE_SPLIT_ENV}=1")
        elif not any(thread.is_alive() for thread in self._save_threads):
            why = "no save thread is running to free the ring"
        else:
            began = time.monotonic()
            room = ring.wait_for_room(need, COPY_ON_SAVE_WAIT_TIMEOUT_S)
            waited = time.monotonic() - began
            if room:
                return waited
            why = f"the save threads freed no room for {COPY_ON_SAVE_WAIT_TIMEOUT_S:g} s"
        self._wait_failures += 1
        if self._wait_failures <= 10 or self._wait_failures % 100 == 0:
            logger.error(
                f"mooncake-store rank {self._rank} copy-on-save: {why}; this pass drops what does not fit "
                f"({self._wait_failures} such passes)"
            )
        return waited

    def _count_ledger_drops(self, entry: RequestTransfers, take: int) -> None:
        """Pool ledger: count the pages of `entry` the ring cut, `entry.pages[take:]`, by kind (drop path only)."""
        cut = entry.pages[take:]
        windowed = sum(1 for page in cut if page.layer_group_id in self._life_cycles)
        counts = self._ledger_drops.get(entry.request_id)
        if counts is None:
            if len(self._ledger_drops) >= LEDGER_DROPS_CAP:
                self._ledger_drops.clear()
            counts = self._ledger_drops[entry.request_id] = [0, 0, 0, 0, 0]
        base = 0 if entry.end_block is not None else 2
        counts[base] += windowed
        counts[base + 1] += len(cut) - windowed

    def _log_end_saves(self, ends, transfers, landed: bool, written: int, present: int, removals, stored: bool) -> None:
        """Pool ledger: one line per prompt-end save in a retired save item (save thread).

        window = window-group pages of the end's pass that reached the put / that the pass listed; pages = the same
        for all its pages; dropped / fa_dropped = pages the ring cut over all the request's passes / of them
        full-attention; put_missing = pages of the whole item neither written nor found stored (a failed put or
        batch; not attributable to one request); gc = what became of the removals of the end it resumed from;
        skipped = full-attention pages the save dedupe left out over all the request's passes (stored already).
        """
        listed = sum(len(entry.pages) for entry in transfers)
        missing = max(0, listed - written - present) if landed else listed
        removing = {getattr(removal, "request_id", None) for removal in removals} if removals else ()
        now = time.time()
        for entry in ends:
            counts = self._ledger_drops.pop(entry.request_id, None) or (0, 0, 0, 0, 0)
            window = sum(1 for page in entry.pages if page.layer_group_id in self._life_cycles)
            if entry.request_id in removing:
                gc = "queued" if stored else "withheld"
            else:
                gc = "withheld" if counts[4] else "-"
            logger.info(
                f"mooncake-store ledger save: rank={self._rank} req={entry.request_id} end_block={entry.end_block} "
                f"end_hash={entry.end_hash.hex()[:12]} window={window}/{window + counts[0]} "
                f"pages={len(entry.pages)}/{len(entry.pages) + counts[0] + counts[1]} "
                f"dropped={sum(counts[:4])} fa_dropped={counts[1] + counts[3]} put_missing={missing} gc={gc} "
                f"skipped={entry.skipped} t={now:.3f}"
            )

    @staticmethod
    def _device_copy(addresses: Sequence[int], sizes: Sequence[int]) -> torch.Tensor:
        """A device copy of one page's bytes on the current stream (DIGEST2 under copy-on-save)."""
        parts = [torch.as_tensor(_DeviceBytes(int(a), int(z)), device="cuda") for a, z in zip(addresses, sizes)]
        return torch.cat(parts) if len(parts) > 1 else parts[0].clone()

    def get_finished(
        self, finished_gen_req_ids: List[int], started_loading_req_ids: List[int]
    ) -> Tuple[List[int], List[int]]:
        """Report which requests' saves have landed.

        Args:
            finished_gen_req_ids: Requests that will produce no further KV.
            started_loading_req_ids: Requests loading asynchronously. Always
                empty here, since `get_num_new_matched_tokens` only offers
                synchronous loads; echoed back so the runtime does not wait on
                something that already happened.

        Returns:
            Requests that have finished saving, and requests that have finished
            loading.
        """
        if self._hbm_lender is not None:
            # Rate-limited free-memory sample for the HBM lend watch line, on the executor thread between steps.
            self._hbm_lender.maybe_report()
        self._poll_l1_peer()
        with self._save_lock:
            self._closed_requests.update(finished_gen_req_ids)
            finished_saving = [
                request_id
                for request_id in self._closed_requests
                if self._outstanding_saves.get(request_id, 0) == 0
            ]
            for request_id in finished_saving:
                self._closed_requests.discard(request_id)
                self._outstanding_saves.pop(request_id, None)
                self._endpoint_unclean.discard(request_id)
        return finished_saving, list(started_loading_req_ids)

    def _retire_save_item(
        self, transfers: Sequence[RequestTransfers], landed: bool, written: int, present: int
    ) -> None:
        """End one save queue item's bookkeeping (save thread): its requests' outstanding saves, and the pool
        evictor's endpoint descriptors, published once their request's last save is done, flagged unclean if any of
        its items did not store every page it carried (a failed batch, a failed put, a copy-on-save ring drop). A fork
        snapshot's endpoint (`RequestTransfers.branch`, fork_snapshot.py), whose pages are all in its own entry, is
        published as soon as that entry's item is done (a ring cut drops it with the entry's other fields)."""
        publish = []
        with self._save_lock:
            if not landed or written + present < sum(len(entry.pages) for entry in transfers):
                self._endpoint_unclean.update(entry.request_id for entry in transfers)
            for entry in transfers:
                branch = getattr(entry, "branch", None)
                if branch is not None:
                    publish.append((branch, entry.request_id not in self._endpoint_unclean))
                remaining = self._outstanding_saves.get(entry.request_id, 0) - 1
                if remaining <= 0:
                    self._outstanding_saves.pop(entry.request_id, None)
                else:
                    self._outstanding_saves[entry.request_id] = remaining
                endpoint = getattr(entry, "endpoint", None)
                if endpoint is not None:
                    self._endpoints_waiting[entry.request_id] = endpoint
                if remaining <= 0 and entry.request_id in self._endpoints_waiting:
                    publish.append((
                        self._endpoints_waiting.pop(entry.request_id),
                        entry.request_id not in self._endpoint_unclean,
                    ))
                    self._endpoint_unclean.discard(entry.request_id)
        for endpoint, clean in publish:
            self._publish_endpoint(endpoint, clean)

    def _publish_endpoint(self, endpoint: object, clean: bool) -> None:
        """Hand a request's saved endpoint to the pool evictor (save thread; never the executor thread)."""
        publisher = self.endpoint_publisher
        if publisher is None:
            return
        try:
            publisher(endpoint, clean)
        except Exception as exc:  # noqa: BLE001 - the evictor is advisory; a save must not fail on it
            logger.warning(f"mooncake-store: endpoint publish failed: {type(exc).__name__}: {exc}")

    def _drain_saves(self, index: int = 0, started: Optional[threading.Event] = None) -> None:
        staging = self._save_stagings[index] if index < len(self._save_stagings) else None
        stream: Optional[torch.cuda.Stream] = None
        probe: Optional[torch.cuda.Stream] = None
        try:
            # A new thread starts on device 0, so adopt the device captured on
            # the executor thread. Otherwise the stream below belongs to
            # device 0 while the KV pointers belong to the rank's device, and
            # the copy fails with cudaErrorInvalidValue on every rank but 0.
            if self._device_index is not None:
                torch.cuda.set_device(self._device_index)
            if staging is not None and torch.cuda.is_available():
                # Owned by this thread so the gather never queues behind the
                # executor's work.
                stream = torch.cuda.Stream()
                if index == 0:
                    self._save_stream = stream
            if self._copy_on_save and torch.cuda.is_available():
                # Idle: an event recorded here completes at once, so it timestamps "now" on the GPU clock (_SaveStats).
                probe = torch.cuda.Stream()
        except Exception as exc:
            # Fatal, unlike a failure in the transfer loop below: a thread that
            # died here leaves every later save outstanding against nothing, so
            # the requests holding those pages never retire and the worker
            # looks merely slow.
            logger.error(
                f"mooncake-store save thread failed to start on rank {self._rank}: "
                f"{type(exc).__name__}: {exc}"
            )
            with self._save_lock:
                if self._save_startup_error is None:
                    self._save_startup_error = exc
            return
        finally:
            if started is not None:
                started.set()
        handle = _stream_handle(stream) if staging is not None else 0
        label = f"saves (thread {index})" if self._num_save_threads > 1 else "saves"
        stats = _SaveStats()
        while True:
            item = self._save_queue.get()
            if item is None:
                return
            event, transfers, queued_at = item[:3]
            removals = item[3] if len(item) > 3 else None
            snapshot: Optional[_Snapshot] = item[4] if len(item) > 4 else None
            pieces: Optional[_PassPieces] = item[5] if len(item) > 5 else None
            landing: Optional[Dict[int, object]] = item[6] if len(item) > 6 else None
            doomed: Set[int] = set()
            all_transfers = transfers
            if transfers is None:
                try:
                    self._finish_pieces(pieces)
                except Exception as exc:  # the thread boundary, as for a save batch below
                    logger.error(
                        f"mooncake-store rank {self._rank} failed to finish a pass saved in pieces: "
                        f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                    )
                continue
            began = time.monotonic()
            began_cpu = time.thread_time()
            written = present = written_bytes = 0
            landed = False
            done_at = None
            timed = probe is not None and snapshot is not None and snapshot.finished is not None
            try:
                if timed:
                    done_at = self._copy_done_at(snapshot.finished, probe)
                event.synchronize()
                if timed and done_at is None:
                    done_at = time.monotonic()  # it was still running: it just completed
                if landing:
                    # The pass these pages came from has completed, so each in-pass load it computed over has its
                    # outcome: a request whose load failed computed over pages its prefix never reached.
                    doomed = self._landing_doomed(landing)
                    if doomed:
                        transfers = [entry for entry in all_transfers if entry.request_id not in doomed]
                        if removals:
                            # Their new windows are not stored: their old ones stay.
                            removals = [r for r in removals if getattr(r, "request_id", None) not in doomed] or None
                        if snapshot is None:
                            self._note_landing_drop(sum(len(e.pages) for e in all_transfers) - sum(
                                len(e.pages) for e in transfers), doomed)
                if snapshot is not None:
                    if snapshot.checksums is not None:
                        if self._receipts:
                            self._write_receipts(snapshot)
                        else:
                            self._write_trailers(snapshot)
                    if snapshot.verify is not None:
                        snapshot = snapshot.verify(snapshot)
                    if snapshot.scan_counts is not None:
                        snapshot = self._refuse_nonfinite(snapshot)
                    if doomed:
                        # Last, once trailers / receipts are in the ring and the other refusals are done.
                        snapshot = self._without_requests(snapshot, doomed)
                    written, present, written_bytes = self._put_snapshot(snapshot)
                else:
                    written, present, written_bytes = self._put(transfers, staging, handle)
                landed = True
            except Exception as exc:
                # Broad on purpose: this is the thread boundary. The batch is
                # dropped and the request retired by the `finally` below, the
                # same policy `_put` applies to a negative store status.
                logger.error(
                    f"mooncake-store dropped a save batch on rank {self._rank}: "
                    f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                )
            finally:
                if snapshot is not None:
                    if landed and snapshot.started is not None:
                        self._snapshot_stats.gpu_ms.append(snapshot.started.elapsed_time(snapshot.finished))
                    self._snapshot_ring.give_back(snapshot.offset)
                    if snapshot.on_put is not None:
                        snapshot.on_put(landed, written, present, written_bytes)
                self._retire_save_item(transfers, landed, written, present)
                if doomed:
                    # Retired unclean: nothing of theirs was stored.
                    self._retire_save_item(
                        [entry for entry in all_transfers if entry.request_id in doomed], False, 0, 0
                    )
                if snapshot is None:
                    # (Copy-on-save released its claims when the copy was ordered.)
                    self._release(all_transfers, "save")
            # Copy-on-save: every page the snapshot carried is either written or found present, else a put failed.
            stored = landed and (snapshot is None or written + present >= len(snapshot.keys))
            if pieces is not None:
                # Its pass's removals and ends' ledger lines wait for the pass's last item (`_finish_pieces`).
                pieces.piece_done(landed, stored, written, present, doomed)
            if removals and stored:
                # Lease-aware GC: the delay runs from now, when the windows that
                # supersede these are in the pool. A pass whose saves were
                # dropped keeps its old windows, the newest ones stored.
                self._queue_window_removals(removals)
            elif removals:
                self._withhold_removals(
                    len(removals), "its pass's put failed" if landed else "its pass's save batch was dropped"
                )
            if self._ledger and pieces is None:
                ends = [entry for entry in transfers if getattr(entry, "end_block", None) is not None]
                if ends:
                    self._log_end_saves(ends, transfers, landed, written, present, removals, stored)
            ended = time.monotonic()
            split = None
            if done_at is not None:
                split = (max(0.0, done_at - queued_at), max(0.0, began - done_at), ended - max(began, done_at))
            report = stats.add(
                written, present, written_bytes, began - queued_at, ended - began, time.thread_time() - began_cpu, split
            )
            if report:
                logger.info(
                    f"mooncake-store rank {self._rank} {label}: {report}, {self._save_queue.qsize()} queued"
                )

    def _finish_pieces(self, pieces: _PassPieces) -> None:
        """Save thread: the last item of a pass handed over in pieces (COPY_ON_SAVE_SPLIT_ENV). Waits for its pieces
        still in flight on other save threads, then queues or withholds the pass's window removals and writes its ends'
        ledger lines, on whether every piece landed and stored all its pages -- what one save item of the whole pass
        would have done."""
        pieces.wait()
        removals = pieces.removals
        if removals and pieces.doomed:
            # Their new windows are not stored: their old ones stay.
            removals = [r for r in removals if getattr(r, "request_id", None) not in pieces.doomed] or None
        if removals and pieces.stored:
            self._queue_window_removals(removals)
        elif removals:
            self._withhold_removals(len(removals), "a piece of its pass was not stored")
        if self._ledger:
            ends = [entry for entry in pieces.entries if getattr(entry, "end_block", None) is not None]
            if ends:
                self._log_end_saves(
                    ends, pieces.entries, pieces.landed, pieces.written, pieces.present, removals, pieces.stored
                )

    @staticmethod
    def _copy_done_at(finished: torch.cuda.Event, probe: torch.cuda.Stream) -> Optional[float]:
        """When (time.monotonic) a copy-on-save copy that has already completed did, from its timing event and one
        recorded now on the idle `probe` stream; None while it is still running, or if it cannot be told (stats only:
        never fails the save)."""
        try:
            if not finished.query():
                return None
            mark = torch.cuda.Event(enable_timing=True)
            now = time.monotonic()
            mark.record(probe)
            mark.synchronize()
            return now - finished.elapsed_time(mark) / 1e3
        except Exception:  # noqa: BLE001 - a diagnostic
            return None

    def _put(
        self,
        transfers: Sequence[RequestTransfers],
        staging: Optional[HostStagingPool] = None,
        handle: Optional[int] = None,
    ) -> Tuple[int, int, int]:
        """Write the pages the pool does not hold yet.

        Args:
            transfers: The pass's pages.
            staging: The calling save thread's slots; the first thread's by default.
            handle: The calling save thread's stream handle; the first thread's by default.

        Returns:
            Pages written, pages already stored, and the bytes written.
        """
        if getattr(self, "_kv_pool_mode", None) is not None and not getattr(self, "_reference_arm", False):
            # Pool mode stores nothing: a pass's pages are copied into the arena in the pass and signed by the mover
            # (`_snapshot_to_pool`); no save thread runs, so nothing reaches this put.
            raise RuntimeError(f"mooncake-store: a store put with {KV_POOL_ENV}={self._kv_pool_mode}")
        keys, addresses, sizes, _ = self._resolve(transfers)
        written = present_count = written_bytes = 0
        if not keys:
            return written, present_count, written_bytes
        if self._copy_on_save:
            # No staging pools under copy-on-save: copy into the ring here and put that (a direct call; the save
            # thread only reaches `_put` with pages already copied).
            return self._put_through_ring(transfers, keys, addresses, sizes)
        if self._digest_file is not None:
            # The producing pass has retired (the caller waited on its event).
            self._write_digests("S", keys, addresses, sizes)
        meta = self._dg2_meta(transfers) if self._dg2 is not None else None
        chosen = (
            [self._dg2_selected(m[1], k) for k, m in zip(keys, meta)] if meta is not None else None
        )
        if meta is not None:
            self._dg2_device(
                "S0", [(k, a, z, m) for k, a, z, m, c in zip(keys, addresses, sizes, meta, chosen) if c]
            )

        if staging is None:
            staging = self._save_staging
        if handle is None:
            handle = _stream_handle(self._save_stream) if staging is not None else 0

        for start, batch in zip(
            range(0, len(keys), self._batch_size),
            zip(
                _batched(keys, self._batch_size),
                _batched(addresses, self._batch_size),
                _batched(sizes, self._batch_size),
            ),
        ):
            batch_keys, batch_addresses, batch_sizes = batch
            # Skip pages another rank or another instance already wrote. The
            # scheduler holds no store handle, and the answer changes between
            # the time it builds metadata and now.
            present = self._store.batch_is_exist(list(batch_keys))
            pending = [
                index
                for index, status in enumerate(present)
                if status != 1  # absent, or a failed probe we retry as a write
            ]
            present_count += len(batch_keys) - len(pending)
            if meta is not None:
                skipped = set(range(len(batch_keys))) - set(pending)
                self._dg2_mark(
                    "SP",
                    [(batch_keys[i], meta[start + i]) for i in sorted(skipped) if chosen[start + i]],
                    ["-"] * len(skipped),
                )
            if not pending:
                continue
            source_addresses = [batch_addresses[i] for i in pending]
            source_sizes = [batch_sizes[i] for i in pending]
            from ...kv_pool import note_d2h  # (here: no line above this file's Triton kernel moves)

            note_d2h("save", sum(sum(int(z) for z in page_sizes) for page_sizes in source_sizes))
            if staging is not None:
                # Gathered after the existence filter, so a page already in the
                # pool costs no copy.
                source_addresses, source_sizes = stage_batch_for_put(
                    staging, source_addresses, source_sizes, handle
                )
                # The store reads the slots on this thread, so fill them first.
                _sync_stream(handle)
            picked = (
                [(j, i) for j, i in enumerate(pending) if chosen[start + i]] if meta is not None else []
            )
            if picked and staging is not None:
                # What the pool is handed, and the device page at the same instant.
                self._dg2_host(
                    "SS",
                    [(batch_keys[i], source_addresses[j][0], source_sizes[j][0], meta[start + i]) for j, i in picked],
                )
                self._dg2_device(
                    "SD",
                    [(batch_keys[i], batch_addresses[i], batch_sizes[i], meta[start + i]) for j, i in picked],
                )
            results = self._store.batch_put_from_multi_buffers(
                [batch_keys[i] for i in pending],
                source_addresses,
                source_sizes,
            )
            if picked:
                self._dg2_mark(
                    "SR",
                    [(batch_keys[i], meta[start + i]) for j, i in picked],
                    [results[j] if j < len(results) else "missing" for j, i in picked],
                )
            failed = [
                i for i, result in enumerate(results) if not isinstance(result, int) or result < 0
            ]
            if failed and self._num_save_threads > 1:
                # Two save threads can race on a page two passes share (same
                # content hash); the loser's write is refused because the key
                # is already stored, which is a page present, not a failure.
                again = self._store.batch_is_exist([batch_keys[pending[i]] for i in failed])
                stored = {i for i, status in zip(failed, again) if status == 1}
                present_count += len(stored)
                failed = [i for i in failed if i not in stored]
                pending = [p for i, p in enumerate(pending) if i not in stored]
                results = [r for i, r in enumerate(results) if i not in stored]
                source_sizes = [z for i, z in enumerate(source_sizes) if i not in stored]
            failures = len(failed)
            written += len(pending) - failures
            written_bytes += sum(
                sum(source_sizes[i])
                for i, result in enumerate(results)
                if isinstance(result, int) and result >= 0
            )
            if failures:
                # A dropped write only costs a future cache miss, which is not
                # worth failing a request that already answered.
                logger.warning(
                    f"mooncake-store rank {self._rank} failed to save {failures} of "
                    f"{len(pending)} pages"
                )
        return written, present_count, written_bytes

    def _put_through_ring(self, transfers, keys, addresses, sizes) -> Tuple[int, int, int]:
        """`_put` under copy-on-save: copy the pages into the ring now, wait for the copy, and put those bytes."""
        totals = [sum(page_sizes) for page_sizes in sizes]
        trailer = self._ring_tail
        offset = self._snapshot_ring.take(sum(totals) + trailer * len(totals))
        if offset is None:
            raise RuntimeError(f"copy-on-save ring has no {sum(totals)} B free for a direct put")
        try:
            base = self._snapshot_ring.address(offset)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            handle = _stream_handle(stream)
            meta = self._dg2_meta(transfers) if self._dg2 is not None else None
            snapshot = _Snapshot(offset, keys, [], [t + self._trailer_bytes for t in totals], meta)
            snapshot.payload = tuple(totals)
            snapshot.region_sizes = tuple(tuple(int(z) for z in page_sizes) for page_sizes in sizes)
            if self._receipts:
                snapshot.page_ids = tuple((page.layer_group_id, page.block_hash)
                                          for entry in transfers for page in entry.pages)
                snapshot.page_requests = tuple(entry.request_id for entry in transfers for _ in entry.pages)
            picked = [i for i in range(len(keys)) if self._dg2_selected(meta[i][1], keys[i])] if meta else []
            position = 0
            if self._checksum and self._device_index is not None:
                groups = [page.layer_group_id for entry in transfers for page in entry.pages]
                with torch.cuda.stream(stream):  # zero-filled on the stream the kernel runs on
                    sums = torch.zeros(len(keys) * self._trailer_regions, dtype=torch.int64,
                                       device=torch.device("cuda", self._device_index))
                scan_nonfinite(self._checksum_regions(groups, addresses, sizes, len(keys)), sums, 0, stream,
                               sums=sums, scan=False)
                snapshot.checksums = torch.zeros(sums.numel(), dtype=torch.int64, pin_memory=True)
                with torch.cuda.stream(stream):
                    snapshot.checksums.copy_(sums, non_blocking=True)
            with torch.cuda.stream(stream):
                for i in picked:
                    snapshot.before[i] = self._device_copy(addresses[i], sizes[i])
                for page_addresses, page_sizes in zip(addresses, sizes):
                    snapshot.addresses.append(base + position)
                    for address, size in zip(page_addresses, page_sizes):
                        _memcpy_async(base + position, int(address), int(size), _DEVICE_TO_HOST, handle)
                        position += int(size)
                    position += trailer
                from ...kv_pool import note_d2h  # (here: no line above this file's Triton kernel moves)

                note_d2h("save", sum(totals))
                for i in picked:
                    snapshot.after[i] = self._device_copy(addresses[i], sizes[i])
            stream.synchronize()
            if snapshot.checksums is not None:
                if self._receipts:
                    self._write_receipts(snapshot)
                else:
                    self._write_trailers(snapshot)
            return self._put_snapshot(snapshot)
        finally:
            self._snapshot_ring.give_back(offset)

    def _landing_doomed(self, landing: Dict[int, object]) -> Set[int]:
        """Save thread, after the pass's event: the requests among `landing` (request id -> in-pass load ticket, as
        queued) whose load failed, or has no outcome yet once its loader had LANDING_SAVE_WAIT_S to judge its scan
        (the forward's wait covers the copies, not that host-side judgment). Their pages of this item are not stored
        (counted, and logged)."""
        gate = self._landing_gate
        doomed = set()
        for request_id, ticket in landing.items():
            outcome = gate.wait_outcome(ticket, LANDING_SAVE_WAIT_S) if gate is not None else None
            if outcome is not True:
                doomed.add(request_id)
                if outcome is None:
                    logger.error(
                        f"mooncake-store rank {self._rank}: a save of request {request_id} reached the save thread "
                        f"before its in-pass load was judged ({LANDING_SAVE_WAIT_S:g} s); it is not stored"
                    )
        return doomed

    def _note_landing_drop(self, pages: int, doomed: Set[int]) -> None:
        with self._save_lock:
            self._landing_dropped[0] += 1
            self._landing_dropped[1] += pages
            self._landing_dropped[2] += len(doomed)
        logger.warning(
            f"mooncake-store rank {self._rank}: {pages} pages of a pass are not stored: their requests "
            f"{sorted(doomed)[:4]} computed over an in-pass load that failed"
        )

    def _without_requests(self, snapshot: _Snapshot, doomed: Set[int]) -> _Snapshot:
        """Copy-on-save, right before the put: `snapshot` without the pages of the requests in `doomed`
        (`page_requests` names each page's request; `_queue_snapshot` fills it for every item that carries in-pass
        tickets, and the earlier refusals keep it aligned)."""
        owners = snapshot.page_requests
        if len(owners) != len(snapshot.keys):
            raise RuntimeError(
                f"mooncake-store rank {self._rank}: a copy-on-save item names the requests of {len(owners)} of its "
                f"{len(snapshot.keys)} pages; none of it is stored (requests {sorted(doomed)[:4]} must not be)"
            )
        drop = {i for i, owner in enumerate(owners) if owner in doomed}
        self._note_landing_drop(len(drop), doomed)
        if not drop:
            return snapshot
        keep = [i for i in range(len(snapshot.keys)) if i not in drop]
        moved = {old: new for new, old in enumerate(keep)}

        def pick(values):
            return tuple(values[i] for i in keep if i < len(values))

        return replace(
            snapshot,
            keys=[snapshot.keys[i] for i in keep],
            addresses=[snapshot.addresses[i] for i in keep],
            sizes=[snapshot.sizes[i] for i in keep],
            meta=[snapshot.meta[i] for i in keep] if snapshot.meta else snapshot.meta,
            before={moved[i]: t for i, t in snapshot.before.items() if i in moved},
            after={moved[i]: t for i, t in snapshot.after.items() if i in moved},
            scan_pages=(),
            scan_counts=None,
            page_requests=pick(owners),
            fork_indices=tuple(moved[i] for i in snapshot.fork_indices if i in moved),
            payload=pick(snapshot.payload),
            region_sizes=pick(snapshot.region_sizes),
            checksums=None,  # the trailers / receipt sources are already in the ring
            folds=pick(snapshot.folds),
            page_ids=pick(snapshot.page_ids),
            page_sums=pick(snapshot.page_sums),
        )

    def _refuse_nonfinite(self, snapshot: _Snapshot) -> _Snapshot:
        """Save thread, after the copy completed: never store a page that held a non-finite KV byte right before its
        copy (the per-region counts reached pinned memory on the copy stream, before the event waited on), and refuse
        a fork snapshot whole if any of its pages did. A stored NaN page poisons every later request that restores it,
        and that request's own saves then carry it on (N7G 1993468); the save dedupe would keep it forever."""
        per = snapshot.scan_counts.tolist()
        bad: Dict[int, int] = {}
        for page, count in zip(snapshot.scan_pages, per):
            if count:
                bad[page] = bad.get(page, 0) + int(count)
        fork = set(snapshot.fork_indices)
        refuse_fork = bool(fork) and any(page in fork for page in bad)
        with self._scan_lock:
            totals = self._scan_totals
            totals["saves"] += 1
            totals["forks"] += len(snapshot.fork_owners)
            if bad:
                totals["saves_bad"] += 1
                totals["save_pages_bad"] += len(bad)
                totals["save_bytes"] += sum(bad.values())
            if refuse_fork:
                totals["forks_refused"] += len(snapshot.fork_owners)
        if not bad:
            return replace(snapshot, scan_counts=None)
        drop = set(bad) | (fork if refuse_fork else set())
        requests = sorted({snapshot.page_requests[i] for i in bad if i < len(snapshot.page_requests)})
        logger.warning(
            f"mooncake-store rank {self._rank} non-finite scan: {len(bad)} of {len(snapshot.keys)} pages of this "
            f"pass held {sum(bad.values())} non-finite KV elements (requests {requests}); they are not stored"
            + (
                f", nor the fork snapshot of {', '.join(f'request {r} end_block {e}' for r, e in snapshot.fork_owners)}"
                if refuse_fork
                else ""
            )
        )
        keep = [i for i in range(len(snapshot.keys)) if i not in drop]
        moved = {old: new for new, old in enumerate(keep)}
        return replace(
            snapshot,
            keys=[snapshot.keys[i] for i in keep],
            addresses=[snapshot.addresses[i] for i in keep],
            sizes=[snapshot.sizes[i] for i in keep],
            meta=[snapshot.meta[i] for i in keep] if snapshot.meta else snapshot.meta,
            before={moved[i]: t for i, t in snapshot.before.items() if i in moved},
            after={moved[i]: t for i, t in snapshot.after.items() if i in moved},
            scan_pages=(),
            scan_counts=None,
            page_requests=tuple(snapshot.page_requests[i] for i in keep if i < len(snapshot.page_requests)),
            fork_indices=tuple(moved[i] for i in snapshot.fork_indices if i in moved),
            payload=tuple(snapshot.payload[i] for i in keep if i < len(snapshot.payload)),
            region_sizes=tuple(snapshot.region_sizes[i] for i in keep if i < len(snapshot.region_sizes)),
            checksums=None,  # the trailers / receipt sources are already in the ring
            folds=tuple(snapshot.folds[i] for i in keep if i < len(snapshot.folds)),
            page_ids=tuple(snapshot.page_ids[i] for i in keep if i < len(snapshot.page_ids)),
            page_sums=tuple(snapshot.page_sums[i] for i in keep if i < len(snapshot.page_sums)),
        )

    def _scan_load(
        self,
        transfers: Sequence[RequestTransfers],
        stream: Optional[torch.cuda.Stream],
        trailers: Optional[list] = None,
    ) -> int:
        """After a load landed (its stream synchronized): count the non-finite elements of every loaded page
        (full-attention and sliding-window), and with the checksum recompute each page's region sums on the device and
        check them (`_judge_load`). Synchronizes `stream` once more; returns the number of non-finite elements plus
        failed pages (0: clean)."""
        verify_receipts = bool(self._checksum and getattr(self, "_receipts", False))
        verify = verify_receipts or bool(self._checksum and trailers is not None)
        if (not (self._nonfinite_scan or verify)
                or self._device_index is None or not torch.cuda.is_available()):
            return 0
        keys, addresses, sizes, _ = self._resolve(transfers)
        if not keys:
            return 0
        page_groups = [page.layer_group_id for entry in transfers for page in entry.pages]
        regions = self._checksum_regions(page_groups, addresses, sizes, len(keys))
        scan_pages = [i for i in range(len(keys)) for _ in sizes[i]]
        device = torch.device("cuda", self._device_index)
        # The zero-fills, the kernel and the reads all on `stream`. Allocated on the thread's current (default) stream,
        # as before, the fills were unordered with the kernel on the loader's non-blocking stream: a fill that ran after
        # the kernel zeroed its sums (every page of the load "mismatched", C8h 2002015) and counts (non-finite pages
        # missed).
        with torch.cuda.stream(stream) if stream is not None else _nullcontext():
            counts = torch.zeros(2, dtype=torch.int64, device=device)
            per = torch.zeros(len(regions), dtype=torch.int32, device=device)
            sums = (
                torch.zeros(len(keys) * self._trailer_regions, dtype=torch.int64, device=device) if verify else None
            )
            scan_nonfinite(regions, counts, self._kv_element_size, stream, per, sums=sums, scan=self._nonfinite_scan)
            (stream or torch.cuda.current_stream()).synchronize()
            elements = int(counts[0].item()) if self._nonfinite_scan else 0
            per_host = per.tolist() if elements else []
            sums_host = sums.tolist() if verify else []
        return self._judge_load(transfers, keys, addresses, sizes, page_groups, scan_pages, per_host, elements,
                                sums_host, trailers if verify and not verify_receipts else None, verify_receipts)

    def _judge_load(self, transfers, keys, addresses, sizes, page_groups, scan_pages, per_host, elements, sums_host,
                    trailers, verify_receipts) -> int:
        """The host side of `_scan_load`, given the device results: the non-finite counts per region (`per_host`,
        `elements`) and the region sums (`sums_host`, `_trailer_regions` per page; [] without the checksum).

        * Trailer (`trailers`, in key order; None entries: no valid trailer): a mismatch is corruption.
        * Receipts: a page whose receipt exists is verified; one without is CORRUPT only with positive evidence
          (`_receipt_evidence`), else UNVERIFIABLE.
        Corrupt and non-finite pages: keys removed (best effort), tombstoned, the breaker counts the load. Unverifiable
        pages: keys removed best effort, rewritten by this rank's next save of them, no tombstone, no breaker count.
        Every key of those pages is skipped by this rank's lookups for LOAD_COOLDOWN_ENV seconds. Returns the
        non-finite elements plus every page that failed or could not be verified (0: clean)."""
        verify = verify_receipts or trailers is not None
        requests = sorted({entry.request_id for entry in transfers})
        bad = set()
        if elements:
            bad.update(page for page, count in zip(scan_pages, per_host) if count)
        #: Pages proven wrong: a trailer mismatch, or a missing receipt with evidence (page -> regions).
        mismatched: Dict[int, List[int]] = {}
        unverifiable: List[int] = []
        unverified = 0
        got: List[int] = []
        folds: List[int] = []
        evidence = ""
        if verify_receipts:
            got = [v & _U64 for v in sums_host]
            folds, missing, unverified = self._check_receipts(keys, sizes, got)
            if missing:
                mismatched, evidence = self._receipt_evidence(keys, sizes, got, folds, missing)
                # A non-finite page is proven bad already (removed and tombstoned below as such).
                unverifiable = sorted(i for i in missing if i not in mismatched and i not in bad)
            bad.update(mismatched)
        elif verify:
            got = [v & _U64 for v in sums_host]
            regions_per = self._trailer_regions
            for i in range(len(keys)):
                expected = trailers[i] if i < len(trailers) else None
                n_regions = len(sizes[i])
                if expected is None:
                    if i < len(trailers):
                        mismatched[i] = list(range(n_regions))  # a fetched object without a valid trailer
                    else:
                        unverified += 1
                    continue
                bound = bind_sums(keys[i], got[i * regions_per:i * regions_per + n_regions], sizes[i])
                wrong = [j for j in range(n_regions) if bound[j] != expected[j]]
                if wrong:
                    mismatched[i] = wrong
            bad.update(mismatched)
        bad_pages = sorted(bad)
        bad_keys = [keys[i] for i in bad_pages]
        breaker = getattr(self, "_breaker", None)
        if breaker is not None:
            # With the checksum a load counts as bad when a page was proven wrong (an unverifiable page is not: its
            # receipt may be what went missing; a non-finite one is, and with receipts it need not have the evidence a
            # trailer mismatch gave); without it, on a non-finite hit.
            breaker.note_load(
                (bool(mismatched) or (verify_receipts and bool(elements))) if verify else bool(elements),
                f"rank {self._rank} request(s) {requests}: "
                f"{len(mismatched)} mismatched, {elements} non-finite of {len(keys)} pages",
            )
        with self._scan_lock:
            totals = self._scan_totals
            totals["loads"] += 1
            if elements:
                totals["loads_bad"] += 1
                totals["load_bytes"] += elements
                totals["load_pages_bad"] += len({p for p in bad_pages if p not in mismatched})
            if verify:
                totals["ck_pages"] += len(keys) - unverified - len(unverifiable)
                totals["ck_unverified"] += unverified
                if mismatched:
                    totals["ck_mismatch_pages"] += len(mismatched)
                    totals["ck_mismatch_loads"] += 1
                if verify_receipts and unverified:
                    totals["rc_probe_failed"] += 1
                if unverifiable:
                    totals["unverified_receipt"] = totals.get("unverified_receipt", 0) + len(unverifiable)
                    totals["unverified_receipt_loads"] = totals.get("unverified_receipt_loads", 0) + 1
        if verify_receipts and unverified:
            logger.warning(
                f"mooncake-store rank {self._rank} load verification: the receipt check of {unverified} of {len(keys)} "
                f"pages of request(s) {requests} did not answer; the load fails unverified (nothing removed)"
            )
        if unverifiable:
            unverifiable_keys = [keys[i] for i in unverifiable]
            removed = self._drop_failed_keys(unverifiable_keys)
            self._cool_down(unverifiable_keys)
            first = unverifiable[0]
            per = self._trailer_regions
            logger.warning(
                f"mooncake-store rank {self._rank} load verification: {len(unverifiable)} of {len(keys)} pages of "
                f"request(s) {requests} have no receipt for the bytes they brought and nothing shows them wrong "
                f"(unverifiable: the receipt may be what went missing); the load fails and the request recomputes; "
                f"{removed} of those keys removed (the rest are rewritten by this rank's next save of them), none "
                f"tombstoned, not counted by the breaker; this rank's lookups skip them for "
                f"{getattr(self, '_cooldown_s', 0.0):g} s; "
                f"first: key {keys[first]} lg{page_groups[first] if first < len(page_groups) else -1} fold "
                f"{folds[first]:#018x} computed {[hex(v) for v in got[first * per:first * per + len(sizes[first])]]}"
                + (f"; {evidence}" if evidence else "")
            )
        if bad_keys:
            removed = self._drop_failed_keys(bad_keys)
            self._cool_down(bad_keys)
            tombstones = self._put_tombstones(bad_keys)
            placement = self._describe_placement(bad_keys)
            if verify_receipts:
                detail = "; ".join(
                    f"key {keys[i]} lg{page_groups[i] if i < len(page_groups) else -1} has no receipt for the bytes "
                    f"it brought (fold {folds[i]:#018x}, region bytes {[int(z) for z in sizes[i]]}; regions in doubt "
                    f"{mismatched[i]})"
                    for i in sorted(mismatched)[:4]
                )
                if mismatched and evidence:
                    detail += "; " + evidence
            else:
                detail = "; ".join(
                    f"key {keys[i]} lg{page_groups[i] if i < len(page_groups) else -1} checksum mismatch in regions "
                    f"{mismatched[i]} (region bytes {[int(z) for z in sizes[i]]})"
                    for i in sorted(mismatched)[:4]
                )
                if mismatched and got:
                    detail += "; " + self._describe_mismatches(keys, sizes, trailers, got, mismatched)
            logger.warning(
                f"mooncake-store rank {self._rank} load verification: the load of request(s) "
                f"{requests} brought {len(mismatched)} pages whose checksum "
                f"did not match their {'receipt (with evidence of corruption)' if verify_receipts else 'trailer'} and "
                f"{elements} non-finite KV elements, in {len(bad_keys)} of {len(keys)} pages; {removed} of those keys "
                f"removed from the store, {tombstones} tombstoned for every rank"
                + (f"; {placement}" if placement else "")
                + (f"; {detail}" if detail else "")
                + ("; " + self._describe_nonfinite_pages(keys, addresses, sizes, page_groups,
                                                         [p for p in bad_pages if p not in mismatched])
                   if elements else "")
            )
        return elements + len(mismatched) + len(unverifiable) + (unverified if verify_receipts else 0)

    def _drop_failed_keys(self, keys: Sequence[str]) -> int:
        """Keys a load failed (best effort): removed now -- or, when a read lease (often the load's own) refuses it,
        again once the lease should have lapsed (`_retry_failed_removals`) -- and remembered so this rank's next save
        of any of them removes and rewrites it. Returns the removed."""
        removed = 0
        queue = getattr(self, "_failed_removals", None)
        for key in keys:
            result = None
            try:
                result = self._store.remove(key)
                removed += int(isinstance(result, int) and result >= 0)
            except Exception:  # noqa: BLE001 - best effort; the load fails either way
                pass
            if queue is not None and result in _REMOVE_IN_USE:
                with self._cooldown_lock:
                    queue.append((time.monotonic() + FAILED_REMOVAL_DELAY_S, key, 0))
                    while len(queue) > LOAD_COOLDOWN_CAP:
                        queue.popleft()
            with self._scan_lock:
                self._bad_keys[key] = None
                self._bad_keys.move_to_end(key)
                while len(self._bad_keys) > 65536:
                    self._bad_keys.popitem(last=False)
        return removed

    def _cool_down(self, keys: Sequence[str]) -> None:
        """LOAD_COOLDOWN_ENV: this rank's lookups treat `keys` as absent for a while (`_probe`)."""
        seconds = getattr(self, "_cooldown_s", 0.0)
        if seconds <= 0 or not keys:
            return
        until = time.monotonic() + seconds
        with self._cooldown_lock:
            cool = self._load_cooldown
            for key in keys:
                cool[key] = until
                cool.move_to_end(key)
            while len(cool) > LOAD_COOLDOWN_CAP:
                cool.popitem(last=False)

    def _cooling(self, keys: Sequence[str]) -> Optional[Set[int]]:
        """Indices of `keys` in their LOAD_COOLDOWN_ENV cool-down (lookups answer them absent without asking the
        pool), or None; drops expired entries."""
        cool = getattr(self, "_load_cooldown", None)
        if not cool:
            return None
        now = time.monotonic()
        with self._cooldown_lock:
            while cool:
                key, until = next(iter(cool.items()))
                if until > now:
                    break
                cool.popitem(last=False)
            if not cool:
                return None
            hits = {index for index, key in enumerate(keys) if cool.get(key, 0.0) > now}
            self._cooldown_skips += len(hits)
        return hits or None

    def _retry_failed_removals(self) -> None:
        """Save thread: remove the keys of failed loads whose removal a read lease refused, once it should have lapsed
        (FAILED_REMOVAL_DELAY_S; a few tries), so the next save of any of them writes it afresh."""
        queue = getattr(self, "_failed_removals", None)
        if not queue or queue[0][0] > time.monotonic():
            return
        now = time.monotonic()
        due = []
        with self._cooldown_lock:
            while queue and queue[0][0] <= now and len(due) < 4096:
                due.append(queue.popleft())
        for _, key, tries in due:
            try:
                result = self._store.remove(key)
            except Exception:  # noqa: BLE001 - best effort
                result = None
            if isinstance(result, int) and result >= 0:
                with self._scan_lock:
                    self._bad_keys.pop(key, None)
                    self._scan_totals["failed_keys_removed"] = self._scan_totals.get("failed_keys_removed", 0) + 1
            elif result in _REMOVE_IN_USE and tries + 1 < FAILED_REMOVAL_TRIES:
                with self._cooldown_lock:
                    queue.append((time.monotonic() + FAILED_REMOVAL_DELAY_S, key, tries + 1))

    def _check_receipts(self, keys, sizes, got) -> Tuple[List[int], Dict[int, List[int]], int]:
        """RECEIPTS_ENV load verification, given the device sums `got` (u64, `_trailer_regions` per page): each page's
        fold, the pages with no receipt for their bytes (page -> all its regions), and how many pages the existence
        call could not answer for."""
        per = self._trailer_regions
        folds = [fold_checksum(got[i * per:i * per + len(sizes[i])]) for i in range(len(keys))]
        found = self._receipts_present([receipt_key(key, fold) for key, fold in zip(keys, folds)])
        missing: Dict[int, List[int]] = {}
        if found is None:
            return folds, missing, len(keys)
        unverified = 0
        for i, status in enumerate(found):
            if status == 0:
                missing[i] = list(range(len(sizes[i])))  # no receipt names these bytes under this key
            elif status != 1:
                unverified += 1
        return folds, missing, unverified

    def _receipts_present(self, names: Sequence[str]) -> Optional[List[int]]:
        """`batch_is_exist` over receipt names, in PROBE_CHUNK_ENV chunks on the probe pool when there is one: 1 / 0 /
        negative per name, or None when a call failed or answered the wrong number of names."""
        names = list(names)
        if not names:
            return []
        chunk = getattr(self, "_probe_chunk", 0) or 0
        pool = getattr(self, "_probe_pool", None)
        parts = [names] if chunk <= 0 or len(names) <= chunk else [
            names[start:start + chunk] for start in range(0, len(names), chunk)
        ]
        try:
            if len(parts) == 1 or pool is None:
                answers = [list(self._store.batch_is_exist(part)) for part in parts]
            else:
                answers = [list(future.result()) for future in
                           [pool.submit(self._store.batch_is_exist, part) for part in parts]]
        except Exception as exc:  # noqa: BLE001 - the caller fails the load unverified
            logger.warning(f"mooncake-store rank {self._rank} receipt check failed: {type(exc).__name__}: {exc}")
            return None
        found: List[int] = []
        for part, answer in zip(parts, answers):
            if len(answer) != len(part):
                return None
            found.extend(int(a) for a in answer)
        return found

    def _receipt_evidence(self, keys, sizes, got, folds, missing, limit: int = 4,
                          probes: int = 512) -> Tuple[Dict[int, List[int]], str]:
        """Pages without a receipt (`missing`) that are provably wrong, in one existence call (rare path):
        * a permutation: the page holds bytes saved under another page's key of this load -- the receipt of its fold
          exists under that key (distinct keys never hold the same KV; at most `probes` names);
        * this rank saved the key recently (`_saved_sums`) and the receipt of what it saved is there, while none names
          these bytes: the regions that differ from what it saved are named.
        Returns (page -> regions in doubt, a diagnosis line). A missing page with neither is unverifiable."""
        per = self._trailer_regions
        names: List[str] = []
        owners: List[Tuple[str, int, int]] = []
        for i in sorted(missing):
            for j in range(len(keys)):
                if len(names) >= probes:
                    break
                if j != i:
                    names.append(receipt_key(keys[j], folds[i]))
                    owners.append(("moved", i, j))
        saved: Dict[int, Tuple[int, ...]] = {}
        memory = getattr(self, "_saved_sums", None)
        if memory:
            with self._scan_lock:
                prior_of = {i: memory.get(hash(keys[i])) for i in missing}
            for i, prior in prior_of.items():
                if prior is None or len(prior) != len(sizes[i]):
                    continue
                fold = fold_checksum(prior)
                if fold != folds[i]:
                    saved[i] = prior
                    names.append(receipt_key(keys[i], fold))
                    owners.append(("saved", i, -1))
        corrupt: Dict[int, List[int]] = {}
        moved: List[Tuple[int, int]] = []
        differs: List[int] = []
        found = self._receipts_present(names) if names else []
        if found is not None:
            for (kind, i, j), status in zip(owners, found):
                if status != 1:
                    continue
                if kind == "moved":
                    corrupt.setdefault(i, list(range(len(sizes[i]))))
                    moved.append((i, j))
                else:
                    prior = saved[i]
                    regions = [r for r in range(len(prior)) if got[i * per + r] != prior[r]]
                    corrupt[i] = regions or list(range(len(sizes[i])))
                    differs.append(i)
        zero = sum(1 for i in missing if not any(got[i * per:i * per + len(sizes[i])]))
        examples = ", ".join(f"page {i} ({keys[i]}) holds page {j}'s bytes ({keys[j]})" for i, j in moved[:limit])
        regions_seen = ", ".join(f"page {i}: regions {corrupt[i]}" for i in differs[:limit])
        checked = len(names) - len(saved)
        return corrupt, (
            f"receipt diagnosis: {zero} of {len(missing)} with all-zero computed sums, {len(moved)} holding another "
            f"page of this load (permutation, {checked} names checked){': ' + examples if examples else ''}"
            f", {len(differs)} of {len(saved)} that this rank saved differ from what it saved"
            f"{' (' + regions_seen + ')' if regions_seen else ''}"
            + ("" if found is not None else " (the evidence check did not answer)")
        )

    def _describe_placement(self, bad_keys: Sequence[str], limit: int = 6) -> str:
        """Where the bad objects live (rare path): replica endpoint counts over all of `bad_keys`, and endpoint@address
        of the first few. The endpoint is the owning process's transfer-engine endpoint; lenders log theirs with
        TRTLLM_MOONCAKE_STORE_PUT_VERIFY."""
        try:
            places = replica_places(self._store, list(bad_keys))
        except Exception:  # noqa: BLE001 - diagnostics only
            return ""
        if not places:
            return "replicas: unknown"
        counts = {}
        for endpoint, _ in places.values():
            counts[endpoint] = counts.get(endpoint, 0) + 1
        first = [f"{key.rsplit('/', 1)[-1][:12]}@{places[key][0]}+{places[key][1]:#x}" for key in bad_keys
                 if key in places][:limit]
        return f"replicas by endpoint {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}; first {first}"

    def _describe_mismatches(self, keys, sizes, trailers, got, mismatched, limit: int = 4) -> str:
        """Why pages mismatched (rare path, host only): how many computed sums are all zero (the old buffer race), how
        many carry a trailer at all, and whether a page holds exactly the bytes another page of this load was saved
        with (a permutation: its content sums equal that page's trailer minus that key's binding)."""
        per = self._trailer_regions
        content = {}
        for j, key in enumerate(keys):
            expected = trailers[j] if j < len(trailers) else None
            if expected is None:
                continue
            n = len(sizes[j])
            content[tuple((int(v) - key_term(key, r, int(sizes[j][r]))) & _U64 for r, v in
                          enumerate(expected[:n]))] = j
        zero = no_trailer = 0
        moved = []
        for i in sorted(mismatched):
            n = len(sizes[i])
            mine = tuple(got[i * per:i * per + n])
            zero += int(not any(mine))
            no_trailer += int(i >= len(trailers) or trailers[i] is None)
            j = content.get(mine)
            if j is not None and j != i:
                moved.append((i, j))
        examples = ", ".join(f"page {i} ({keys[i]}) holds page {j}'s bytes ({keys[j]})" for i, j in moved[:limit])
        first = sorted(mismatched)[0]
        return (
            f"mismatch diagnosis: {zero} of {len(mismatched)} with all-zero computed sums, {no_trailer} without a "
            f"valid trailer, {len(moved)} holding another page of this load (permutation)"
            f"{': ' + examples if examples else ''}"
            f"; page {first}: computed {[hex(v) for v in got[first * per:first * per + len(sizes[first])]]} trailer "
            f"{[hex(v) for v in trailers[first]] if first < len(trailers) and trailers[first] else None}"
        )

    def _describe_nonfinite_pages(self, keys, addresses, sizes, page_groups, bad_pages, limit: int = 4) -> str:
        """Where the non-finite elements sit in the first `limit` bad pages (rare path; one device-to-host copy per
        region): key, layer group, and per region its element size, count, first / last byte offset and the 4 KiB
        chunks hit -- a fixed offset or size points at a specific writer."""
        parts = []
        for page in bad_pages[:limit]:
            group = page_groups[page] if page < len(page_groups) else -1
            elements = self._region_elements.get(group, ())
            regions = []
            for j, (address, size) in enumerate(zip(addresses[page], sizes[page])):
                element = elements[j] if j < len(elements) else 0
                if element not in _NONFINITE_BITS:
                    regions.append(f"r{j}:skipped")
                    continue
                try:
                    host = _device_bytes(int(address), int(size))
                except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the load path
                    regions.append(f"r{j}:unread({type(exc).__name__})")
                    continue
                words = host.view(torch.int16 if element == 2 else torch.uint8).to(torch.int32)
                mask = (words & _NONFINITE_BITS[element]) == _NONFINITE_BITS[element]
                hits = torch.nonzero(mask).flatten() * element
                if hits.numel() == 0:
                    regions.append(f"r{j}(e{element}):0")
                    continue
                chunks = torch.unique(hits // 4096)
                regions.append(
                    f"r{j}(e{element},{int(size)}B):{hits.numel()} at [{int(hits[0])},{int(hits[-1])}] "
                    f"in {chunks.numel()} 4KiB chunks [{int(chunks[0])}..{int(chunks[-1])}]"
                )
            parts.append(f"key {keys[page]} lg{group} {' '.join(regions)}")
        return "; ".join(parts)

    def _maybe_report_scans(self) -> None:
        """Executor thread, at most once a minute: the scan totals when they changed."""
        if not (self._nonfinite_scan or self._checksum):
            return
        now = time.monotonic()
        if now - self._scan_report_at < 60.0:
            return
        self._scan_report_at = now
        with self._scan_lock:
            totals = dict(self._scan_totals)
        values = tuple(totals.values())
        if values == self._scan_reported or not any(values):
            return
        self._scan_reported = values
        logger.info(
            f"mooncake-store rank {self._rank} non-finite scan: saves {totals['saves']} passes, {totals['saves_bad']} "
            f"with non-finite pages ({totals['save_pages_bad']} pages, {totals['save_bytes']} elements, not stored); "
            f"fork snapshots {totals['forks']}, {totals['forks_refused']} refused; loads {totals['loads']}, "
            f"{totals['loads_bad']} with non-finite pages ({totals['load_pages_bad']} pages, {totals['load_bytes']} "
            f"elements; failed and recomputed when asynchronous); checksum: {totals['ck_pages']} pages verified, "
            f"{totals['ck_mismatch_pages']} mismatched in {totals['ck_mismatch_loads']} loads, "
            f"{totals['ck_unverified']} unverified"
            + (f" ({totals['rc_probe_failed']} receipt checks failed), unverified_receipt "
               f"{totals['unverified_receipt']} pages in {totals['unverified_receipt_loads']} loads (no receipt, no "
               f"evidence of corruption: failed and recomputed, not tombstoned); receipts put {totals['rc_written']}, "
               f"failed {totals['rc_put_failed']}, put again after a page batch {totals['rc_reput']} (failed "
               f"{totals['rc_reput_failed']}, checks failed {totals['rc_confirm_failed']}), pages refused for lack of "
               f"sums {totals['rc_unsummed']}; lookups skipped {self._cooldown_skips} keys in cool-down, failed "
               f"loads' keys removed once their lease lapsed {totals.get('failed_keys_removed', 0)}"
               if getattr(self, "_receipts", False) else "")
            + (f"; STORE LOADS DISABLED by the circuit breaker ({self._breaker.reason})"
               if self._breaker is not None and self._breaker.tripped else "")
        )

    def _put_tombstones(self, keys: Sequence[str]) -> int:
        """Mark `keys` bad for every rank of the job: one small "<key>#bad" object each (best effort). Returns the
        tombstones written."""
        if not self._tombstones or not keys:
            return 0
        try:
            with self._tombstone_lock:
                if self._tombstone_buffer is None:
                    buffer = torch.ones(_TOMBSTONE_BYTES, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
                    if self._store.register_buffer(int(buffer.data_ptr()), _TOMBSTONE_BYTES) != 0:
                        raise RuntimeError("register_buffer refused the tombstone source")
                    self._tombstone_buffer = buffer
                address = int(self._tombstone_buffer.data_ptr())
            # The marker rides along (refused as already present after the first time, or rewritten if evicted).
            results = self._store.batch_put_from_multi_buffers(
                [key + TOMBSTONE_SUFFIX for key in keys] + [TOMBSTONE_MARKER],
                [[address] for _ in range(len(keys) + 1)],
                [[_TOMBSTONE_BYTES] for _ in range(len(keys) + 1)],
            )
        except Exception as exc:  # noqa: BLE001 - the local bad-key set still covers this rank
            logger.warning(f"mooncake-store rank {self._rank}: tombstone put failed: {type(exc).__name__}: {exc}")
            return 0
        self._tombstones_seen = True
        written = sum(1 for result in list(results)[: len(keys)] if isinstance(result, int) and result >= 0)
        with self._scan_lock:
            self._scan_totals["tombstones"] = self._scan_totals.get("tombstones", 0) + written
        return written

    def _tombstones_live(self) -> bool:
        """Save thread: whether any rank of the job has written a tombstone yet (TOMBSTONE_MARKER; latched once seen,
        polled at most once per TOMBSTONE_POLL_S until then)."""
        if not self._tombstones:
            return False
        if self._tombstones_seen:
            return True
        now = time.monotonic()
        if now < self._tombstone_poll_at:
            return False
        self._tombstone_poll_at = now + TOMBSTONE_POLL_S
        try:
            self._tombstones_seen = list(self._store.batch_is_exist([TOMBSTONE_MARKER]))[0] == 1
        except Exception:  # noqa: BLE001 - poll again next time
            pass
        if self._tombstones_seen:
            logger.warning(
                f"mooncake-store rank {self._rank}: another rank tombstoned a bad store key; this rank's save dedupe "
                "now checks tombstones before keeping a stored key"
            )
        return self._tombstones_seen

    def _rewrite_bad_keys(self, batch_keys: List[str], present: List[int]) -> List[int]:
        """Save thread, copy-on-save: a key the pool still holds that a load found bad -- on this rank (the local
        set) or on any rank (its tombstone) -- is removed now, so the scanned bytes of this pass replace it (the dedupe
        would otherwise keep the bad object for good). Returns `present` with those keys marked absent when their
        removal went through; the tombstones of keys rewritten this way are dropped after the put
        (`_drop_tombstones`)."""
        held = [i for i, status in enumerate(present) if status == 1]
        if not held:
            return present
        with self._scan_lock:
            stale = {i for i in held if batch_keys[i] in self._bad_keys}
        tombstoned = set()
        if self._tombstones and self._tombstones_seen:
            try:
                marks = self._store.batch_is_exist([batch_keys[i] + TOMBSTONE_SUFFIX for i in held])
                tombstoned = {i for i, mark in zip(held, marks) if mark == 1}
            except Exception:  # noqa: BLE001 - without the check, the local set still applies
                tombstoned = set()
        for i in sorted(stale | tombstoned):
            try:
                result = self._store.remove(batch_keys[i])
            except Exception:  # noqa: BLE001 - leave it present; a later save retries
                continue
            if isinstance(result, int) and result >= 0:
                present[i] = 0
                with self._scan_lock:
                    self._bad_keys.pop(batch_keys[i], None)
                    self._scan_totals["rewritten"] = self._scan_totals.get("rewritten", 0) + 1
                    if i in tombstoned:
                        self._rewritten_tombstones.add(batch_keys[i])
        return present

    def _drop_tombstones(self, written_keys: Sequence[str]) -> None:
        """After a put landed: the tombstones of keys this rank just rewrote are no longer needed (best effort)."""
        with self._scan_lock:
            done = [key for key in written_keys if key in self._rewritten_tombstones]
            self._rewritten_tombstones.difference_update(done)
        for key in done:
            try:
                self._store.remove(key + TOMBSTONE_SUFFIX)
            except Exception:  # noqa: BLE001 - a stale tombstone only costs one more rewrite
                pass

    def _receipt_names(self, snapshot: _Snapshot, indices: Sequence[int]) -> List[str]:
        return [receipt_key(snapshot.keys[i], snapshot.folds[i]) for i in indices]

    def _put_receipts(self, snapshot: _Snapshot, pending: Sequence[int],
                      again: bool = False) -> Tuple[List[int], List[int]]:
        """Save thread (RECEIPTS_ENV): put the receipts of `pending` pages (their 8 bytes sit right after each payload
        in the ring), hard-pinned unless RECEIPT_PIN_ENV=0. Returns (pages whose receipt is in the pool -- written now,
        or already there with the same name --, pages whose receipt put failed). `again`: the confirmation's re-put."""
        if not pending:
            return [], []
        names = self._receipt_names(snapshot, pending)
        sources = [
            [int(snapshot.addresses[i]) + int(snapshot.payload[i] if i < len(snapshot.payload) else snapshot.sizes[i])]
            for i in pending
        ]
        sizes = [[RECEIPT_BYTES] for _ in pending]
        try:
            if self._receipt_config is not None:
                results = list(self._store.batch_put_from_multi_buffers(names, sources, sizes, self._receipt_config))
            else:
                results = list(self._store.batch_put_from_multi_buffers(names, sources, sizes))
        except Exception as exc:  # noqa: BLE001 - those pages are not saved; the save goes on
            logger.warning(f"mooncake-store rank {self._rank} receipt put failed: {type(exc).__name__}: {exc}")
            results = []
        ok = [i for i, result in zip(pending, results) if isinstance(result, int) and result >= 0]
        landed = set(ok)
        refused = [i for i in pending if i not in landed]
        with self._scan_lock:
            self._scan_totals["rc_reput" if again else "rc_written"] += len(ok)
            self._scan_totals["rc_reput_failed" if again else "rc_put_failed"] += len(refused)
        return ok, refused

    def _confirm_receipts(self, snapshot: _Snapshot, stored: Sequence[int]) -> None:
        """Save thread, after a page batch landed: one existence call over the receipts of the pages this rank just
        stored, and a put of any that went missing in between (the evictor removes a page's receipts once the page has
        been absent for its grace; a page put again with the same bytes found the old receipt name, so its receipt put
        did nothing). A receipt is never removed by a writer: its name is shared by every writer of these bytes."""
        if not stored:
            return
        names = self._receipt_names(snapshot, stored)
        try:
            found = list(self._store.batch_is_exist(names))
        except Exception:  # noqa: BLE001 - the evictor's put-back and the loads' cool-down cover the rare loss
            found = []
        if len(found) != len(names):
            with self._scan_lock:
                self._scan_totals["rc_confirm_failed"] += 1
            return
        missing = [i for i, status in zip(stored, found) if status == 0]
        if not missing:
            return
        _, refused = self._put_receipts(snapshot, missing, again=True)
        if refused:
            logger.warning(
                f"mooncake-store rank {self._rank}: the receipts of {len(refused)} just-stored pages went missing and "
                "could not be put again; their loads fail unverifiable (recomputed) until the pages are rewritten"
            )

    def _publish_receipts(self, snapshot: _Snapshot, indices: Sequence[int], stored: bool = True) -> None:
        """Save thread: tell the pool evictor which receipts this rank landed, and whether their pages were stored
        (eviction.EndpointPublisher.receipts), so it removes them once their pages are gone."""
        publisher = self.endpoint_publisher
        send = getattr(publisher, "receipts", None) if publisher is not None else None
        if send is None or not indices or len(snapshot.page_ids) != len(snapshot.keys):
            return
        entries = [(snapshot.page_ids[i][0], snapshot.page_ids[i][1], snapshot.folds[i]) for i in indices]
        try:
            if stored:
                send(entries)
            else:
                send(entries, stored=False)
        except Exception as exc:  # noqa: BLE001 - the evictor is advisory; a save must not fail on it
            logger.warning(f"mooncake-store: receipt publish failed: {type(exc).__name__}: {exc}")

    def _remember_saved(self, snapshot: _Snapshot, indices: Sequence[int]) -> None:
        """Save thread: the region sums of pages this rank stored, by hash(key) (`_receipt_evidence`)."""
        memory = getattr(self, "_saved_sums", None)
        if memory is None or not indices or len(snapshot.page_sums) != len(snapshot.keys):
            return
        with self._scan_lock:
            for i in indices:
                key = hash(snapshot.keys[i])
                memory[key] = snapshot.page_sums[i]
                memory.move_to_end(key)
            while len(memory) > SAVED_SUMS_CAP:
                memory.popitem(last=False)

    def _put_snapshot(self, snapshot: _Snapshot) -> Tuple[int, int, int]:
        """`_put` for copy-on-save: write the pass's host copies the pool does not hold yet.

        DIGEST2 under copy-on-save: S0 and SD are the device page copied right before and right after the snapshot (on
        the copy's stream), SS the ring bytes handed to the pool.
        """
        keys, meta = snapshot.keys, snapshot.meta
        written = present_count = written_bytes = 0
        receipts = bool(getattr(self, "_receipts", False))
        if receipts and keys and (len(snapshot.folds) != len(keys) or len(snapshot.page_ids) != len(keys)):
            # A page without its receipt could never verify, and a receipt the evictor never hears of is never
            # reclaimed: nothing of this snapshot is stored (no path that sums its pages should get here).
            with self._scan_lock:
                self._scan_totals["rc_unsummed"] += len(keys)
                first = self._scan_totals["rc_unsummed"] == len(keys)
            if first:
                logger.warning(
                    f"mooncake-store rank {self._rank}: a save of {len(keys)} pages came without their checksum sums "
                    f"({len(snapshot.folds)} folds, {len(snapshot.page_ids)} page ids); with receipts on such pages "
                    "are not stored (counted as 'refused for lack of sums')"
                )
            return 0, 0, 0
        if getattr(self, "_failed_removals", None):
            self._retry_failed_removals()
        if self._digest_file is not None:
            # DIGEST_DIR_ENV (tests only): the bytes this put hands the pool, the pass's copy.
            lines = [
                f"S {key} {hashlib.sha256(ctypes.string_at(int(a), int(z))).hexdigest()}\n"
                for key, a, z in zip(keys, snapshot.addresses, snapshot.sizes)
            ]
            with self._digest_lock:
                self._digest_file.writelines(lines)
        if meta is not None and snapshot.before:
            self._dg2_copy("S0", [(keys[i], snapshot.before[i], meta[i]) for i in sorted(snapshot.before)])
        witness = (self._evidence_ring(snapshot)
                   if snapshot.evidence is not None and self._evidence is not None else None)
        for start in range(0, len(keys), self._batch_size):
            batch = list(range(start, min(start + self._batch_size, len(keys))))
            if self._bad_keys:
                # Before this batch's existence probe: Mooncake's ExistKey grants a read lease, which would refuse
                # the removal of a key a load failed (remove(force=False) -> OBJECT_HAS_LEASE).
                with self._scan_lock:
                    stale = [keys[i] for i in batch if keys[i] in self._bad_keys]
                for key in stale:
                    try:
                        result = self._store.remove(key)
                    except Exception:  # noqa: BLE001 - left for a later save
                        continue
                    if isinstance(result, int) and result >= 0:
                        with self._scan_lock:
                            self._bad_keys.pop(key, None)
                            self._scan_totals["rewritten"] = self._scan_totals.get("rewritten", 0) + 1
            present = list(self._store.batch_is_exist([keys[i] for i in batch]))
            if receipts and self._bad_keys:
                # A failed load's key the pool still holds (others' leases refused its removal): the receipt of this
                # rank's bytes, so a page holding them verifies again (idempotent; announced like any receipt).
                with self._scan_lock:
                    heal = [i for i, status in zip(batch, present) if status == 1 and keys[i] in self._bad_keys]
                if heal:
                    healed, _ = self._put_receipts(snapshot, heal)
                    self._publish_receipts(snapshot, healed)
            if self._bad_keys or self._tombstones_live():
                present = self._rewrite_bad_keys([keys[i] for i in batch], present)
            pending = [i for i, status in zip(batch, present) if status != 1]
            present_count += len(batch) - len(pending)
            if witness:
                for i, status in zip(batch, present):
                    if i in witness and status == 1:
                        witness[i]["put"] = "present"
            if meta is not None:
                skipped = [i for i in sorted(set(batch) - set(pending)) if i in snapshot.before]
                self._dg2_mark("SP", [(keys[i], meta[i]) for i in skipped], ["-"] * len(skipped))
            if not pending:
                continue
            if receipts:
                # Receipts first, in a call of their own: a page is put only once the receipt of its bytes is in the
                # pool, so no reader can find the page without it.
                pending, refused = self._put_receipts(snapshot, pending)
                if refused:
                    logger.warning(
                        f"mooncake-store rank {self._rank} failed to put the receipts of {len(refused)} pages; those "
                        "pages are not saved"
                    )
                if not pending:
                    continue
            try:
                # DIGEST2: only pages that are put now (after the receipt filter), each looked up in this put's results.
                picked = [i for i in pending if i in snapshot.before]
                if picked:
                    # Payload only (not the checksum trailer), so SS compares with S0 / SD / LG / LD / LE byte for byte.
                    self._dg2_host("SS", [
                        (keys[i], snapshot.addresses[i],
                         snapshot.payload[i] if i < len(snapshot.payload) else snapshot.sizes[i], meta[i])
                        for i in picked
                    ])
                    self._dg2_copy("SD", [(keys[i], snapshot.after[i], meta[i]) for i in picked])
                verify_token = None
                if self._put_verifier is not None:
                    try:
                        verify_token = self._put_verifier.before_put(
                            [keys[i] for i in pending],
                            [snapshot.addresses[i] for i in pending],
                            [snapshot.sizes[i] for i in pending],
                        )
                    except Exception:  # noqa: BLE001 - diagnostics must not fail a save
                        verify_token = None
                results = list(self._store.batch_put_from_multi_buffers(
                    [keys[i] for i in pending],
                    [[snapshot.addresses[i]] for i in pending],
                    [[snapshot.sizes[i]] for i in pending],
                ))
            except Exception:
                if receipts:
                    # The receipts of `pending` are already in the pool: announce them (page not stored) so the evictor
                    # reclaims them instead of leaking pinned receipts (review r2 finding 3).
                    try:
                        self._publish_receipts(snapshot, pending, stored=False)
                    except Exception:  # noqa: BLE001 - the original error matters more
                        pass
                raise
            # Every outcome by page index (not by position in `pending`, which the recheck below may shrink).
            outcome = {i: (results[j] if j < len(results) else "missing") for j, i in enumerate(pending)}
            if witness:
                for i in pending:
                    if i in witness:
                        witness[i]["put"] = outcome[i]
            if picked:
                self._dg2_mark("SR", [(keys[i], meta[i]) for i in picked], [outcome[i] for i in picked])
            ok = [i for i in pending if isinstance(outcome[i], int) and outcome[i] >= 0]
            failed = [i for i in pending if not (isinstance(outcome[i], int) and outcome[i] >= 0)]
            if failed and self._num_save_threads > 1:
                # As in `_put`: a page two passes share, written by the other thread first, is present.
                again = list(self._store.batch_is_exist([keys[i] for i in failed]))
                stored = {i for i, status in zip(failed, again) if status == 1}
                present_count += len(stored)
                failed = [i for i in failed if i not in stored]
            if receipts:
                failed_set = set(failed)
                self._confirm_receipts(snapshot, ok)
                # Every receipt that landed is announced, so the evictor reclaims it once its page is gone -- also
                # those of pages whose put failed (their receipt stays: another writer may hold the same name).
                self._publish_receipts(snapshot, [i for i in pending if i not in failed_set])
                if failed:
                    self._publish_receipts(snapshot, failed, stored=False)
                self._remember_saved(snapshot, ok)
            written += len(ok)
            written_bytes += sum(snapshot.sizes[i] for i in ok)
            if self._rewritten_tombstones:
                self._drop_tombstones([keys[i] for i in ok])
            if self._put_verifier is not None:
                try:
                    self._put_verifier.after_put(
                        [keys[i] for i in ok],
                        [snapshot.addresses[i] for i in ok],
                        [snapshot.sizes[i] for i in ok],
                        verify_token,
                    )
                except Exception as exc:  # noqa: BLE001 - diagnostics must not fail a save
                    logger.warning(f"mooncake-store rank {self._rank} put-verify failed: {type(exc).__name__}: {exc}")
            if failed:
                logger.warning(
                    f"mooncake-store rank {self._rank} failed to save {len(failed)} of {len(pending)} pages"
                )
        if witness:
            self._evidence_put(snapshot, witness)
        return written, present_count, written_bytes

    def _dg2_copy(self, op, items) -> None:
        """Digest device copies taken at the snapshot: items of (key, device tensor, meta)."""
        if torch.cuda.is_available() and self._device_index is not None:
            torch.cuda.set_device(self._device_index)
        now = time.time()
        self._dg2_write(
            [
                f"{op} {key} {hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()} {now:.6f} {self._rank} "
                f"{m[0]} {m[1]} {m[2]}\n"
                for key, tensor, m in items
            ]
        )

    # ---- endpoint GC ----

    def _queue_window_removals(self, removals) -> None:
        """Schedule superseded window pages for removal once their leases lapse."""
        keys = []
        owners = []
        for removal in removals:
            namespace = self._namespaces.get(removal.layer_group_id)
            if namespace is None or removal.layer_group_id not in self._life_cycles:
                # Only sliding-window pages are ever removed.
                continue
            keys.append(namespace.key(removal.block_hash))
            owners.append(getattr(removal, "request_id", None))
        if not keys:
            return
        due = time.monotonic() + self._endpoint_gc_delay
        with self._gc_cond:
            self._gc_seq += 1
            heapq.heappush(self._gc_heap, (due, self._gc_seq, keys, 0, owners))
            self._gc_stats["queued"] += len(keys)
            self._gc_cond.notify()

    def _withhold_removals(self, count: int, why: str) -> None:
        """Count superseded-window removals kept back because the new end may not be stored (H2), and log the first."""
        if count <= 0:
            return
        with self._gc_cond:
            self._gc_stats["withheld"] += count
            first = not self._gc_withheld_logged
            self._gc_withheld_logged = True
        if first:
            logger.warning(
                f"mooncake-store rank {self._rank} endpoint GC: kept {count} superseded window page(s) in the pool "
                f"because {why}: a window is removed only once its request's new end is stored"
            )

    def _drain_gc(self) -> None:
        """The GC thread: remove each batch of keys once it is due."""
        remove_batch = getattr(self._store, "batch_remove", None)
        while True:
            with self._gc_cond:
                while not self._gc_stop and (
                    not self._gc_heap or self._gc_heap[0][0] > time.monotonic()
                ):
                    timeout = (
                        None if not self._gc_heap else max(0.0, self._gc_heap[0][0] - time.monotonic())
                    )
                    self._gc_cond.wait(timeout)
                if self._gc_stop:
                    return
                _, _, keys, attempt, owners = heapq.heappop(self._gc_heap)
            removed = refused = errors = retried = gone = gave_up = 0
            # Pool ledger: per superseding request, [removed, refused, gone, retried, gave up].
            tally: Dict[Optional[int], List[int]] = {}
            try:
                if remove_batch is not None:
                    results = list(remove_batch(keys))
                else:
                    results = [self._store.remove(key) for key in keys]
                refused_keys = []
                refused_owners = []
                for key, owner, result in zip(keys, owners, results):
                    counts = tally.setdefault(owner, [0, 0, 0, 0, 0])
                    if isinstance(result, int) and result >= 0:
                        removed += 1
                        counts[0] += 1
                    else:
                        # Leased (someone looked it up since), already gone, or
                        # an RPC error: a removal is only ever an optimisation.
                        refused += 1
                        counts[1] += 1
                        refused_keys.append(key)
                        refused_owners.append(owner)
                if refused_keys and self._gc_lease_aware:
                    # Still stored means leased again (or a transient error):
                    # try once more after another delay. Gone is gone.
                    status = self._store.batch_is_exist(refused_keys)
                    still = [
                        (key, owner) for key, owner, state in zip(refused_keys, refused_owners, status) if state == 1
                    ]
                    gone = len(refused_keys) - len(still)
                    for owner, state in zip(refused_owners, status):
                        if state != 1:
                            tally[owner][2] += 1
                    if still and attempt < self._gc_retries:
                        retried = len(still)
                        with self._gc_cond:
                            self._gc_seq += 1
                            heapq.heappush(
                                self._gc_heap,
                                (
                                    time.monotonic() + self._endpoint_gc_delay,
                                    self._gc_seq,
                                    [key for key, _ in still],
                                    attempt + 1,
                                    [owner for _, owner in still],
                                ),
                            )
                    else:
                        gave_up = len(still)
                    for _, owner in still:
                        tally[owner][3 if retried else 4] += 1
            except Exception as exc:  # noqa: BLE001 - thread boundary, best effort
                errors += len(keys)
                logger.warning(
                    f"mooncake-store rank {self._rank} endpoint GC failed for {len(keys)} keys: "
                    f"{type(exc).__name__}: {exc}"
                )
            now = time.time()
            for owner, (owner_removed, owner_refused, owner_gone, owner_retry, owner_gave_up) in (
                tally.items() if self._ledger else ()
            ):
                logger.info(
                    f"mooncake-store ledger gc: rank={self._rank} req={owner} removed={owner_removed} "
                    f"refused={owner_refused} gone={owner_gone} retry={owner_retry} gave_up={owner_gave_up} "
                    f"attempt={attempt} t={now:.3f}"
                )
            with self._gc_cond:
                self._gc_stats["removed"] += removed
                self._gc_stats["refused"] += refused
                self._gc_stats["errors"] += errors
                self._gc_stats["retried"] += retried
                self._gc_stats["gone"] += gone
                self._gc_stats["gave_up"] += gave_up
                now = time.monotonic()
                if now - self._gc_last_report >= LOAD_STATS_INTERVAL:
                    stats = dict(self._gc_stats)
                    pending = sum(len(item[2]) for item in self._gc_heap)
                    self._gc_last_report = now
                else:
                    stats = None
            if stats is not None:
                logger.info(
                    f"mooncake-store rank {self._rank} endpoint GC: queued {stats['queued']}, "
                    f"removed {stats['removed']}, refused {stats['refused']}, errors {stats['errors']}, "
                    + (
                        f"retried {stats['retried']}, gone {stats['gone']}, gave up {stats['gave_up']}, "
                        if self._gc_lease_aware
                        else ""
                    )
                    + f"withheld {stats['withheld']}, {pending} pending (cumulative)"
                )

    # ---- shared ----

    def _resolve(
        self, transfers: Sequence[RequestTransfers]
    ) -> Tuple[List[str], List[List[int]], List[List[int]], int]:
        """Expand per-request page transfers into parallel store call arguments."""
        if self._addressing is None:
            raise RuntimeError("KV cache layout has not been registered")
        keys: List[str] = []
        addresses: List[List[int]] = []
        sizes: List[List[int]] = []
        pages = 0
        for entry in transfers:
            for page in entry.pages:
                namespace = self._namespaces.get(page.layer_group_id)
                if namespace is None:
                    raise KeyError(
                        f"layer group {page.layer_group_id} is not in the registered "
                        "layout; the scheduler and worker disagree about the model"
                    )
                page_addresses, page_sizes = self._addressing.buffers(
                    page.layer_group_id, page.page_index
                )
                keys.append(namespace.key(page.block_hash))
                addresses.append(page_addresses)
                sizes.append(page_sizes)
                pages += 1
        return keys, addresses, sizes, pages

    def shutdown(self) -> None:
        """Stop the save and load threads, then release what they used. Idempotent.

        With the shared L1 attached: its waiting loads are failed first, and once this worker's loader threads have
        stopped it stops its own loader, closes this rank's pins, unmaps the peers' pools and waits (bounded)
        for every peer to unmap this rank's -- before the KV cache manager, shut down after the connector, frees them.
        """
        peer = getattr(self, "_l1_peer", None)
        if peer is not None:
            peer.begin_shutdown()
        selftest = getattr(self, "_selftest", None)
        if selftest is not None:
            selftest.stop()
            self._selftest = None
        if self._gc_thread is not None:
            with self._gc_cond:
                self._gc_stop = True
                self._gc_cond.notify()
            self._gc_thread.join(timeout=SAVE_DRAIN_TIMEOUT)
            self._gc_thread = None
        watchdog = getattr(self, "_landing_watchdog", None)
        if watchdog is not None:
            self._landing_watchdog_stop.set()
            watchdog.join(timeout=SAVE_DRAIN_TIMEOUT)
            self._landing_watchdog = None
        threads = [("save thread", thread, self._save_queue) for thread in self._save_threads]
        threads += [("load thread", thread, self._load_queue) for thread in self._load_threads]
        # One sentinel per thread: a loader stops at the first one it takes,
        # after the loads queued ahead of it.
        for _, _, queue in threads:
            queue.put(None)
        for label, thread, _ in threads:
            thread.join(timeout=SAVE_DRAIN_TIMEOUT)
            if thread.is_alive():
                # The thread reads the KV pools through the store handle and
                # the staging slots below, so releasing either takes the memory
                # out from under a transfer in flight. Leaking both is the safer
                # end: the process is going down anyway, the thread is a daemon
                # and does not hold it open, and a later call retries the join.
                logger.error(
                    f"mooncake-store rank {self._rank}: the {label} "
                    f"did not stop within {SAVE_DRAIN_TIMEOUT:g}s, so the store handle and its "
                    "staging buffers are left in place rather than freed under a "
                    "transfer still reading them."
                )
                if peer is not None:
                    self._l1_peer = None
                    peer.shutdown(loaders_stopped=not any(t.is_alive() for t in self._load_threads))
                return
        self._save_threads = []
        self._load_threads = []
        pool, self.kv_pool = getattr(self, "kv_pool", None), None
        if pool is not None:
            # Every loader has stopped: no copy of this rank reads or writes an arena any more.
            self.kv_pool_closed = True
            pool.close()
        if peer is not None:
            # Every loader has stopped: no copy reads a peer's pool any more.
            self._l1_peer = None
            peer.shutdown(loaders_stopped=True)
        publisher, self.endpoint_publisher = self.endpoint_publisher, None
        if publisher is not None:
            # Its only callers, the save threads, are gone.
            publisher.close()
        if self._probe_pool is not None:
            # Lookups run on the scheduler thread, which is done by now.
            self._probe_pool.shutdown(wait=True)
            self._probe_pool = None
        # Lent HBM leaves the pool through the store handle, so before it closes. Every thread of this worker that
        # read the pool has stopped above; a peer reading the segment at this moment sees a failed get, exactly as it
        # would for this rank's host segment when `close` below unmounts it.
        hbm_lender, self._hbm_lender = getattr(self, "_hbm_lender", None), None
        if hbm_lender is not None:
            hbm_lender.unmount()
        store, self._store = self._store, None
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                logger.warning(
                    f"mooncake-store close failed: {type(exc).__name__}: {exc}\n"
                    f"{traceback.format_exc()}"
                )
        if hbm_lender is not None:
            # Like the staging buffers below: freed once the store, which may hold a registration of it, is closed.
            # Not at all when the unmount failed.
            hbm_lender.free()
        # Released only after the store is closed, since it holds registrations
        # against this memory.
        self._load_staging = None
        self._async_load_stagings = []
        self._save_stagings = []
        self._save_staging = None
        self._save_stream = None
        self._snapshot_ring = None
        evidence, self._evidence = self._evidence, None
        if evidence is not None:  # the loader and save threads have stopped above
            evidence.close()
        global _LOCAL_WORKER
        if _LOCAL_WORKER is self:
            _LOCAL_WORKER = None
            _LOCAL_WORKER_READY.clear()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:  # noqa: S110 - interpreter teardown, nothing left to report to
            pass
