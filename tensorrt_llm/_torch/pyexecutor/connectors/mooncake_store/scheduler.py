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
"""Leader side of the Mooncake store KV cache connector.

Runs only on rank 0, deciding what to load and what to save while the workers
do the moving. That needs two pieces of per-request bookkeeping:

* a hash chain, since `KVCacheManagerV2` reports `RequestData.block_hashes`
  empty and a block has no content identity otherwise;
* the page slot index per block ordinal, accumulated across iterations. The
  manager reports only newly allocated indices each step, but a block is
  allocated before it is full and is savable only once it is full.

A sliding-window layer group keeps only the blocks its window still reads, so
its pages are saved once per prompt, in the prompt's last chunk: the blocks the
window still reads where the prompt ends. That is what the next turn of a
conversation resumes from, so a lookup resumes only at a prompt end whose
window is stored, searching back up to `swa_endpoint_rewind_tokens` from the
longest full-attention hit. Full-attention groups are saved block by block.
"""

import os
import time
import dataclasses
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.bindings.internal.batch_manager import LlmRequest
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

from ..kv_cache_connector import KvCacheConnectorScheduler, PrefixLoad, RequestData, SchedulerOutput
from ..l1_peer import get_service as get_l1_peer_service
from ..l1_peer import l1_peer_enabled
from ..l1_peer.protocol import PeerLoad
from .config import MooncakeStoreConnectorConfig
from .fork_snapshot import ForkSnapshots
from .gen_relay import gen_relay_enabled, lease_floor_blocks
from .keys import BlockHashChain, ReuseScope
from .metadata import (
    EndpointRef,
    MooncakeStoreMetadata,
    PageRemoval,
    PageTransfer,
    PrefixLoadTransfers,
    RequestTransfers,
)
from .validation import validate_llm_args
from .worker import (
    ENDPOINT_GC_ENV,
    LEDGER_ENV,
    RESAVE_MIN_TOKENS_ENV,
    SYNC_LOAD_ENV,
    MooncakeStoreConnectorWorker,
    PrefixHit,
    copy_on_save_enabled,
    kv_pool_mode,
    resolve_local_worker,
)

__all__ = ["MooncakeStoreConnectorScheduler"]

#: Set to 1 to count, and log as warnings, saves whose page the request no longer holds when next observed (s8mcfix
#: detector; logs only, changes no transfer). After each emission, the pages the saves were addressed with are checked
#: against the cache manager's current indices at the next metadata and at `request_finished`: a different page means
#: a commit rebased the block after its save was addressed -- without copy-on-save, the save may have
#: staged a page another request now owns. Also counts page indices that changed between observations at all.
REBASE_DETECT_ENV = "TRTLLM_MOONCAKE_STORE_REBASE_DETECT"
#: Seconds between the detector's totals lines (and a line at start when it is on).
REBASE_REPORT_INTERVAL_S = 60.0

#: Set to 1 for ONE store lookup per request (s8mcp P1; DEP_MOONCAKE_DESIGN 11.5): the first lookup of a request -- the
#: pool-aware ADP router's, the admission estimate's or the reservation's -- is remembered with the block it started
#: from, its absolute end and its windows' first stored blocks, and every later lookup of that request from the same
#: block or a later one, within LOOKUP_CACHE_TTL_ENV seconds, is answered from it without asking the master. Sound
#: because a lookup leases every key it found (Mooncake ExistKey grants default_kv_lease_ttl; the master refuses to
#: evict or remove a leased object), so a remembered hit stays stored for the lease; the TTL here must stay below the
#: master's lease (deployment: 60 s). A lookup from an earlier block (the local match shrank) asks the master again, and
#: so does a request hashed in another scope. A remembered answer can only be smaller than a fresh one (a save that
#: landed since), never larger. Default off.
LOOKUP_CACHE_ENV = "TRTLLM_MOONCAKE_STORE_LOOKUP_CACHE"
LOOKUP_CACHE_TTL_ENV = "TRTLLM_MOONCAKE_STORE_LOOKUP_CACHE_S"
DEFAULT_LOOKUP_CACHE_TTL_S = 20.0
#: Seconds between lookup report lines: the lookup cache's counters (LOOKUP_CACHE_ENV on) and the claim lookup's
#: part timers (ADMISSION_DIAG_ENV on).
LOOKUP_REPORT_INTERVAL_S = 60.0
#: The V2 scheduler's admission diagnostics switch; with it on, the claim lookup's parts are timed too.
ADMISSION_DIAG_ENV = "TRTLLM_SCHED_ADMISSION_DIAG"

#: Whether a prompt's window pages go to the save thread ahead of its full-attention blocks (on by default; 0 queues
#: the full-attention blocks first). A lookup that lands between the two then finds the previous prompt end intact
#: instead of full-attention blocks with no window.
WINDOW_FIRST_ENV = "TRTLLM_MOONCAKE_STORE_WINDOW_FIRST"

#: Set to 1 to store, with each prompt end's sliding window, the window's rewind tail: the blocks the windows of every
#: resume point in [E - T, E] read, T = swa_endpoint_rewind_tokens (A7; V/s8mcs/A7_REWIND_TAIL_DESIGN.md). A later
#: turn that resumes up to T tokens below the stored end (a "shrink" turn) then finds its window stored, through the
#: lookup's existing rewind, instead of missing. The tail's blocks leave the device window chunk by chunk, so each is
#: saved in the pass that computes it; only copy-on-save copies a pass's pages before its commit releases them, so the
#: knob is refused without it. Default off.
WINDOW_REWIND_TAIL_ENV = "TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL"
#: The tail's length in tokens (rounded down to whole blocks, at most swa_endpoint_rewind_tokens, which bounds how far
#: back the lookup looks). 512 by default: shrink turns step back a median 372 / p90 575 tokens, and a longer tail costs
#: pool bytes the other turns' hits need (system analyst's replay, SYSTEM_BOTTLENECKS.md 9.5).
WINDOW_REWIND_TAIL_TOKENS_ENV = "TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL_TOKENS"
DEFAULT_WINDOW_REWIND_TAIL_TOKENS = 512
#: The pool evictor's address (its own knob, read here only to decide whether endpoint descriptors are attached).
EVICTOR_ENV = "TRTLLM_MOONCAKE_STORE_EVICTOR"
#: Set to 1 for the exact-end endpoint GC (N = 1 only; r18p's "n1t", V/oci1109/HANDOFF_R18E.md). The window a request
#: resumed from is retired only when its resume point p is a whole stored prompt end: every window page of p's endpoint
#: unit [unit_from(p), p) is in the store, as the lookup that served p found it (its stored run reaches unit_from(p)) or,
#: for what that lookup did not cover (a local-cache resume, or blocks below its first block), as one existence probe
#: finds it. A resume inside another end E's rewind tail (p in [E - T, E)) or at a local block that is no stored end
#: otherwise removes [unit_from(p), p): E's commit page and most of its unit, while the evictor keeps E indexed (its
#: gc_end is p, not E) -- a zombie end that no lookup can use. A per-minute INFO line counts the decisions. Default off:
#: the endpoint GC exactly as before.
ENDPOINT_GC_EXACT_ENV = "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_EXACT"

#: Set to 1 to leave out of a request's saves the full-attention pages already known to be stored (V/oci1109/ROUND1.md
#: A): the blocks [from, fa_end) its own lookup found stored -- a request that resumes below them (recovered,
#: window_miss) recomputes them and would list them again; after a seeded router lookup, which reports only the stored
#: end, [0, end) and the leading stored run past it (one full-attention probe at the first listing) -- and the leading
#: stored run of a local-cache prefix it is about to list again (no store offer beyond the local match), found with one
#: existence probe of its full-attention keys at the first listing. Under copy-on-save every listed page is copied into the ring before the save thread checks
#: what the pool holds (S2 1697262: 81 % of the pages put were stored already, 11 % of the listed pages dropped). Only
#: saves are left out, so a missing page is a later miss, never other bytes; the probes lease what they find, and
#: everything after the first absent block of a local prefix is still listed (an evicted chain head is written back).
#: Window pages and the rewind tail stay on the save thread's exact check. Default off.
SAVE_DEDUPE_ENV = "TRTLLM_MOONCAKE_STORE_SAVE_DEDUPE"
#: Requests with a master-probe count kept for the ledger at once, at most (a router probe on a rank that does not own
#: the request is never finished there); past this many the counts are cleared (a gap in the ledger, never a leak).
PROBE_COUNTS_CAP = 4096
#: ENDPOINT_GC_EXACT_ENV decision counters: retired at a whole end the lookup showed / a probe confirmed; kept because the
#: lookup showed a gap in p's unit (a rewind-tail point, a run cut short) / a probe found one missing / the probe failed;
#: probes made.
_GC_EXACT_KEYS = ("retired_lookup", "retired_probe", "kept_lookup", "kept_probe", "kept_probe_failed", "probes")

#: Pool ledger: the outcome recorded for a lookup answered from an entry another rank's probe seeded.
_SEEDED = PrefixHit(0, outcome="seeded")


def _save_progress(state: "_RequestState") -> tuple:
    """What a pass's save listing advances on a request (revert_unforwarded_saves restores it)."""
    return (
        state.saved_upto,
        state.saved_window,
        dict(state.window_saved_upto),
        state.resaved,
        state.emitted_saves,
        state.skipped,
        state.fork,
    )


def _restore_save_progress(state: "_RequestState", progress: tuple) -> None:
    (
        state.saved_upto,
        state.saved_window,
        state.window_saved_upto,
        state.resaved,
        state.emitted_saves,
        state.skipped,
        state.fork,
    ) = progress

#: The one entry type `_int_list` copies as is: `int(i)` returns `i` itself for an exact int.
_EXACT_INT = frozenset((int,))
#: Ordinals `_changed_indices` compares per slice before walking them one by one.
_CHANGED_SCAN_CHUNK = 256


def _int_list(indices: Sequence[int]) -> List[int]:
    """`[int(i) for i in indices]`, as a plain copy when `indices` is a list of ints.

    Refresh-at-emit and the rebase detector read every scheduled request's page indices on every pass, thousands per
    layer group, and the call per index was most of that host time (s8host). `int(i)` returns `i` itself for an exact
    int, so for a list of them the copy holds the very objects the comprehension would. Anything else -- another
    sequence type, or a bool or NumPy integer among the entries -- takes the comprehension. Either way the result is a
    new list.
    """
    if type(indices) is list and set(map(type, indices)) <= _EXACT_INT:
        return indices.copy()
    return [int(i) for i in indices]


def _changed_indices(view: List[int], indices: Sequence[int]) -> int:
    """Ordinals below both lengths where the page index differs and neither side is BAD_PAGE_INDEX.

    The common prefix is compared a slice at a time, and only a slice that differs -- the stretch a sliding window just
    masked, a rebased block -- is walked index by index; a slice that compares equal holds no such ordinal. `view` is a
    list of ints (`_int_list`), so the count is the per-index walk's over the whole prefix, ordinal for ordinal.
    """
    n = min(len(view), len(indices))
    changed = 0
    for lo in range(0, n, _CHANGED_SCAN_CHUNK):
        hi = min(lo + _CHANGED_SCAN_CHUNK, n)
        old_slice, new_slice = view[lo:hi], list(indices[lo:hi])
        if old_slice != new_slice:
            changed += sum(
                1
                for old, new in zip(old_slice, new_slice)
                if old != new and old != BAD_PAGE_INDEX and new != BAD_PAGE_INDEX
            )
    return changed


def _multimodal_item_digests(request: LlmRequest) -> Optional[Tuple[bytes, ...]]:
    """Content digest per multimodal item of *request*, in prompt order.

    Returns:
        An empty tuple for a text-only request, one digest per item for a
        multimodal one, and None when the request carries media the digests do
        not describe. The placeholder tokens of such a request say nothing
        about its content, so no key names its pages without naming someone
        else's; the caller leaves it alone.
    """
    # The same three fields `KVCacheManagerV2` reads to decide whether a
    # request is multimodal, so local reuse and the store agree.
    hashes = request.multimodal_hashes
    if hashes:
        # 8 int32 chunks per item, most significant byte first, matching
        # `_hash_to_digest` in kv_cache_manager_v2 and C++ `getNthByte`.
        return tuple(
            b"".join(int(chunk).to_bytes(4, "big", signed=True) for chunk in item_hash)
            for item_hash in hashes
        )
    if request.multimodal_positions or request.multimodal_lengths:
        return None
    return ()


def _reuse_scope(request: LlmRequest) -> Optional[ReuseScope]:
    """The scope *request*'s block hashes belong in, or None to leave it alone.

    None for a request whose pages no key can name without naming someone
    else's. The caller gives such a request neither a lookup nor a save.
    """
    if request.lora_task_id is not None:
        logger.warning_once(
            "mooncake-store is bypassing requests that carry a LoRA adapter: an "
            "adapter id is assigned by whoever submitted the request, so the "
            "same id names different weights on two servers sharing a pool and "
            "a page keyed by it would be served against the wrong weights.",
            key="mooncake-store-lora",
        )
        return None
    digests = _multimodal_item_digests(request)
    if digests is None:
        logger.warning_once(
            "mooncake-store is bypassing requests whose multimodal content "
            "carries no hashes: their prompt tokens do not identify the media "
            "behind them, so a stored page could be served to a different "
            "request.",
            key="mooncake-store-unhashed-multimodal",
        )
        return None
    return ReuseScope(cache_salt=request.cache_salt, multimodal_digests=digests)


def _disagg_id(request: LlmRequest) -> Optional[int]:
    """The disaggregated request id both servers know a request by (None outside disaggregated serving)."""
    params = getattr(request, "py_disaggregated_params", None)
    rid = getattr(params, "disagg_request_id", None) if params is not None else None
    return None if rid is None else int(rid)


def _end_reason(request: LlmRequest) -> str:
    """Which page-freeing path (spec 2.7) frees a request's pages, as far as the request itself tells (the
    coordinator names send failures and timeouts on its own, `CtxPool.note_end`)."""
    if getattr(request, "is_finished_due_to_cancellation", False):
        return "cancelled"
    if getattr(request, "py_kv_transfer_timed_out", False):
        return "timeout"
    name = getattr(getattr(request, "state", None), "name", "")
    if name == "DISAGG_TRANS_ERROR":
        return "send_failed"
    if getattr(request, "py_pool_restart", False) is True:
        return "restart"  # the executor restarts it with the pool (an in-pass load's failure): whatever its state now
    if name == "CONTEXT_INIT":
        return "restart"  # a failed prefix load drops the allocation and restarts the request from its first chunk
    return "freed"


@dataclass
class _CachedLookup:
    """A store lookup of one request, remembered for LOOKUP_CACHE_ENV."""

    at: float
    #: The request's reuse-scope seed: an entry answers only a request hashed the same way.
    seed: bytes
    #: Block ordinal the lookup started from; it verified nothing below it.
    from_block: int
    #: Absolute block ordinal the stored prefix ends at (exclusive).
    end_block: int
    #: Per sliding-window group, the first block of the stored run ending at `end_block`.
    present_from: Dict[int, int]
    #: The request's hash chain, when the lookup that filled the entry built one.
    chain: Optional[BlockHashChain] = None
    #: The probe that filled the entry (pool ledger); None for an entry another rank's probe seeded.
    found: Optional[PrefixHit] = None


@dataclass
class _Reservation:
    """What `reserve_prefix` promised, in tokens, and the windows it verified."""

    start: int
    end: int
    #: Per sliding-window group, the first block from which the store held every
    #: page up to the promised end.
    window_present_from: Dict[int, int] = field(default_factory=dict)
    #: TRTLLM_KV_L1_PEER: the route (`l1_peer.protocol.Route`) when the promise is served by another rank of this
    #: worker over NVLink rather than by the store.
    peer: Optional[object] = None


class _RequestState:
    """Per-request bookkeeping that has to outlive a single iteration."""

    __slots__ = (
        "chain",
        "fork",
        "tokens",
        "pages",
        "saved_upto",
        "load_first_block",
        "load_blocks",
        "emitted_saves",
        "request",
        "window_present_from",
        "saved_window",
        "prompt_blocks",
        "reservations",
        "resume_block",
        "resaved",
        "recent_saves",
        "page_view",
        "window_saved_upto",
        "prompt_len",
        "local_tokens",
        "resume_tokens",
        "found",
        "fa_stored",
        "promoted",
        "fa_end_exact",
        "local_stored_end",
        "skipped",
        "resume_window",
        "peer_tokens",
        "peer_donor",
        "pool_noted",
        "pool_unit",
        "pool_tail",
        "bind_at",
        "book_pages",
        "rebased",
    )

    def __init__(self, chain: BlockHashChain, request: LlmRequest, prompt_blocks: int):
        self.chain = chain
        #: Fork snapshot (fork_snapshot.py, TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT): the plan for this request, decided at
        #: its first scheduled chunk (None until then). Immutable, so the save progress can carry it.
        self.fork = None
        #: The request itself, read for where this iteration's chunk starts and
        #: whether it finishes the prompt.
        self.request = request
        #: Full blocks of the prompt, the only blocks saved under speculative
        #: decoding.
        self.prompt_blocks = prompt_blocks
        #: Per sliding-window group, the first block of the offer's window the
        #: store was found to hold.
        self.window_present_from: Dict[int, int] = {}
        #: Whether the window pages the prompt ends with were handed over.
        self.saved_window = False
        #: The request's tokens, accumulated from the per-step deltas.
        self.tokens: List[int] = []
        #: Page slot index per block ordinal, per layer group.
        self.pages: Dict[int, List[int]] = {}
        #: First block ordinal not yet considered for saving.
        self.saved_upto = 0
        #: The offer made by `get_num_new_matched_tokens`, in block ordinals.
        self.load_first_block = 0
        self.load_blocks = 0
        self.emitted_saves = False
        #: Open prefix reservations by id, until released.
        self.reservations: Dict[int, _Reservation] = {}
        #: The block the request's computation started at (the prefix the local cache
        #: and the store gave it), read at its first scheduled chunk.
        self.resume_block: Optional[int] = None
        #: Whether its whole prompt was listed again at the last chunk (long prefills only).
        self.resaved = False
        #: REBASE_DETECT_ENV: (layer group, block ordinal, page index) of the saves last addressed, checked at the next
        #: observation of the request's pages; and the page indices last observed, per layer group.
        self.recent_saves: List[Tuple[int, int, int]] = []
        self.page_view: Dict[int, List[int]] = {}
        #: WINDOW_REWIND_TAIL_ENV: per sliding-window group, the first tail block not yet handed to a save.
        self.window_saved_upto: Dict[int, int] = {}
        #: Pool ledger: the prompt's tokens, the local cache's match at the last lookup, where the first chunk started
        #: (local cache plus store), and that lookup's outcome ("seeded": another rank probed; "none": no probe).
        self.prompt_len = 0
        self.local_tokens = 0
        self.resume_tokens: Optional[int] = None
        self.found: Optional[PrefixHit] = None
        #: Save dedupe (SAVE_DEDUPE_ENV): the block range [from, end) whose full-attention pages the last lookup found
        #: stored (None: no lookup answered), and whether `end` is where they stop (a probe of this rank) or only the
        #: stored prompt end a seeded router lookup reported (they may reach further: probed at the first listing);
        #: the end of the stored leading run of the local prefix below `from`, once probed at the first listing (None:
        #: not probed); full-attention pages left out of the saves so far.
        self.fa_stored: Optional[Tuple[int, int]] = None
        #: L1-exclusive: the blocks [first, end) of an asynchronous load whose store copy the evictor was told to demote
        #: (None: no such load). The rest of `fa_stored` counts as in the store for the pre-saver.
        self.promoted: Optional[Tuple[int, int]] = None
        self.fa_end_exact = False
        self.local_stored_end: Optional[int] = None
        self.skipped = 0
        #: ENDPOINT_GC_EXACT_ENV: the store hit the request resumed from -- (the lookup's first block, its hit end
        #: block, its window_present_from) -- recorded with the offer the first chunk used (synchronous loads) or the
        #: confirmed prefix load (asynchronous); None: no store load.
        self.resume_window: Optional[Tuple[int, int, Dict[int, int]]] = None
        #: TRTLLM_KV_L1_PEER (pool ledger): tokens a confirmed load takes from another rank of the worker, and that
        #: rank (-1: none).
        self.peer_tokens = 0
        self.peer_donor = -1
        #: TRTLLM_KV_POOL: whether the pool knows the request's new end unit and its window snapshot (`note_unit`).
        self.pool_noted = False
        #: TRTLLM_KV_POOL: (the deeper end whose window its resume reads -- None at an exact end --, that end's block,
        #: the resume point, that end's own tail -- None: the connector's) from the lookup (LookupAnswer.end_unit)
        self.pool_unit: Optional[Tuple[Optional[int], int, int, Optional[int]]] = None
        #: TRTLLM_KV_POOL: its new end's own rewind tail (ctx_side.end_tail: at most what it computes past its resume
        #: point), its snapshot's; None until noted
        self.pool_tail: Optional[int] = None
        #: (monotonic s, pass) when its prefix load was confirmed: `bind_to_start_ms` once it computes a later pass.
        self.bind_at: Optional[Tuple[float, int]] = None
        #: TRTLLM_KV_POOL: per full-attention block booked since the last check, the page the pool's books name -- the
        #: one its load wrote (the first pass's view of its prefix) or its save copied: a commit (at the end of the
        #: pass that booked it) may rebase it once, so the next view checks it and lets it go -- and the blocks a commit
        #: rebased onto another page (KVCM's own reuse tree: another byte version of the same tokens), told the pool
        self.book_pages: Dict[int, int] = {}
        self.rebased: Set[int] = set()


#: Ledger discards kept for requests still to finish (the oldest dropped first).
DISCARDED_CAP = 65536


def _discarded_fields(discarded: Optional[Tuple[int, Dict[str, int]]]) -> str:
    """A ledger line's computed_discarded= (and discard_causes=cause:tokens,...) -- 0 when no run was thrown away."""
    if not discarded:
        return " computed_discarded=0"
    total, causes = discarded
    return f" computed_discarded={int(total)} discard_causes=" + ",".join(f"{k}:{v}" for k, v in sorted(causes.items()))


def _context_reached(request: LlmRequest, prompt_len: int) -> int:
    """Where a request's prefill had got to (its context cursor; the end of its last chunk once it left the context
    phase, the cursor then unreadable), at most its prompt."""
    try:
        reached = int(request.context_current_position)
    except (RuntimeError, AttributeError, TypeError, ValueError):
        last = getattr(request, "py_last_context_chunk", None)
        reached = int(last[1]) if last and last[1] is not None else 0
    return max(0, min(reached, int(prompt_len)))


class MooncakeStoreConnectorScheduler(KvCacheConnectorScheduler):
    """Chooses which pages the Mooncake pool serves and which it receives.

    Under tensor parallelism it runs on rank 0 for the whole server. Under
    attention DP one runs on every rank, for the requests that rank owns, next to
    that rank's worker (`resolve_local_worker` is per process).
    """

    supports_attention_dp = True
    #: The unified KV pool's mode (worker.kv_pool_mode): set by `__init__`; class-level so a leader assembled without
    #: it is off.
    _kv_pool = None

    def __init__(self, llm_args: TorchLlmArgs):
        super().__init__(llm_args)

        validate_llm_args(llm_args)
        self._config = MooncakeStoreConnectorConfig.resolve(llm_args)
        self._tokens_per_block = int(llm_args.kv_cache_config.tokens_per_block)
        # How far back from the longest full-attention hit a lookup searches for
        # a prompt end whose window is stored.
        reuse_config = getattr(llm_args.kv_cache_config, "block_reuse_config", None)
        self._window_rewind_tokens = int(
            getattr(reuse_config, "swa_endpoint_rewind_tokens", 0) or 0
        )
        # Rejected draft tokens shrink a request's page list during generation,
        # and the freed slot goes to whichever request allocates next, while the
        # page indices here only ever grow. Prompt blocks are allocated and
        # filled before the first draft, so saving only those never names a
        # slot another request owns. A disaggregated context server, which never
        # generates, loses nothing by it.
        spec_config = getattr(llm_args, "speculative_config", None)
        self._prompt_blocks_only = bool(
            spec_config is not None and (getattr(spec_config, "max_draft_len", 0) or 0) > 0
        )
        self._async_loads = os.environ.get(SYNC_LOAD_ENV, "0") != "1"
        #: TRTLLM_KV_L1_PEER: reservations may be served by another rank of the worker (its service, once started,
        #: is looked up per call). Peer loads are asynchronous only: a synchronous one would wait for a grant on the
        #: executor thread.
        self._l1_peer_on = l1_peer_enabled() and self._async_loads
        self._window_first = os.environ.get(WINDOW_FIRST_ENV, "1") != "0"
        #: WINDOW_REWIND_TAIL_ENV: the tail length in blocks (0 = off); checked against copy-on-save below.
        self._tail_blocks = 0
        self._tail_logged = False
        self._attach_endpoints = bool(os.environ.get(EVICTOR_ENV, ""))
        #: Gen relay (gen_relay.py): a context-only request's endpoint carries a lease on its prompt blocks above the
        #: floor, which a generation server holds while it decodes. Needs the pool evictor.
        self._gen_relay = gen_relay_enabled() and self._attach_endpoints
        self._lease_floor = lease_floor_blocks(self._tokens_per_block) if self._gen_relay else 0
        self._lease_l1x_logged = False
        if gen_relay_enabled() and not self._attach_endpoints:
            logger.warning(f"mooncake-store gen relay: no leases without the pool evictor ({EVICTOR_ENV} unset)")
        elif self._gen_relay:
            logger.info(
                f"mooncake-store gen relay: context-only requests lease their full-attention blocks from block "
                f"{self._lease_floor} ({self._lease_floor * self._tokens_per_block} tokens) to the evictor"
            )
        self._resave_min_tokens = int(os.environ.get(RESAVE_MIN_TOKENS_ENV, "0"))
        self._endpoint_gc = os.environ.get(ENDPOINT_GC_ENV, "0") == "1"
        #: ENDPOINT_GC_EXACT_ENV: retire the resumed-from window only at a whole stored end; decision counts since the
        #: last report, in all, and the report clock.
        exact = os.environ.get(ENDPOINT_GC_EXACT_ENV, "0") == "1"
        self._gc_exact = exact and self._endpoint_gc
        if exact and not self._gc_exact:
            logger.error(
                f"{ENDPOINT_GC_EXACT_ENV}=1 ignored: it refines the rank-side endpoint GC, which needs "
                f"{ENDPOINT_GC_ENV}=1 (now {int(self._endpoint_gc)})"
            )
        elif self._gc_exact:
            logger.info(
                f"mooncake-store endpoint GC exact-end check on ({ENDPOINT_GC_EXACT_ENV}=1): the window a request "
                "resumed from is retired only when its resume point is a whole stored prompt end (the lookup's stored "
                "run, else one existence probe of the missing window pages)"
            )
        self.gc_exact_stats = {key: 0 for key in _GC_EXACT_KEYS}
        self._gc_exact_reported_counts = dict(self.gc_exact_stats)
        self._gc_exact_probe_s = 0.0
        self._gc_exact_reported = time.monotonic()
        self._gc_exact_kept_logged = False
        self._ledger = os.environ.get(LEDGER_ENV, "1") != "0"
        #: Per request id, the context tokens its thrown-away runs computed and by cause (request_reset), until its
        #: final ledger line (computed_discarded=): every context token computed is in computed= or there.
        self._discarded: "OrderedDict[int, Tuple[int, Dict[str, int]]]" = OrderedDict()
        #: TRTLLM_KV_POOL: the request ids whose owned-but-computed blocks this run were counted (note_recomputed), until
        #: the run ends -- its finish, or a reset that threw computed tokens away (a held claim's reset does not)
        self._recompute_noted: "OrderedDict[int, None]" = OrderedDict()
        self._save_dedupe = os.environ.get(SAVE_DEDUPE_ENV, "0") == "1"
        #: Whether the first dedupe that left pages out was logged (engagement).
        self._dedupe_logged = False
        #: The last metadata's save listing until its pass runs (V/oci1109/ROOT_CAUSE_NEU.md F1): per listed request the
        #: save progress before the listing, and the GC removals pending before it; None once confirmed or reverted.
        self._save_undo: Optional[Tuple[List[Tuple[_RequestState, tuple]], List[PageRemoval], list]] = None
        #: Passes whose save listing was reverted (vetoed forwards), since the last report, and in all; report clock.
        self._reverted = self._reverted_total = 0
        self._reverted_reported = time.monotonic()
        #: Pool ledger: master probes made on this rank per request (the req line's probes=), and whether the first
        #: one was logged (engagement).
        self._probes: Dict[int, int] = {}
        self._probe_logged = False
        #: Copy-on-save (worker COPY_ON_SAVE_ENV): a pass's saves are addressed with the page indices it runs on and
        #: handed over in the same pass, whose wait_for_save copies them before its commit.
        self._copy_on_save = copy_on_save_enabled()
        #: The unified KV pool (worker.kv_pool_mode, kv_pool/ctx_side.py): its mode, None while off.
        self._kv_pool = kv_pool_mode()
        if getattr(self, "_kv_pool", None) is not None:
            # The pool copies a pass's pages into its arena in the pass, before the pass commits: saves are addressed
            # with the pass's page indices (copy-on-save), and no request's pages wait for a save.
            self._copy_on_save = True
        #: Whether the first release of a saving request's pages without waiting for its puts was logged (engagement).
        self._cos_release_logged = False
        if self._copy_on_save:
            if self._resave_min_tokens:
                # Under copy-on-save every listed page is first copied into the ring, before the put checks what the
                # pool holds. A long prompt's re-save lists its whole chain again (~4k pages for 130k tokens), so the
                # pass outgrows the ring and the pages cut off its end -- this request's newest blocks and every later
                # request's new pages -- are never saved (run 1006687: 13.4 % of ring pages dropped, 82 % of the
                # copied pages already stored). Refused here, as the rewind tail is refused without copy-on-save.
                logger.warning(
                    f"mooncake-store: {RESAVE_MIN_TOKENS_ENV}={self._resave_min_tokens} ignored under copy-on-save: "
                    "a re-save copies pages the pool already holds into the ring and crowds out new ones"
                )
                self._resave_min_tokens = 0
        logger.info(
            "mooncake-store re-save of long prompts: "
            + (
                f"on at >= {self._resave_min_tokens} computed tokens"
                if self._resave_min_tokens
                else f"off ({RESAVE_MIN_TOKENS_ENV}={os.environ.get(RESAVE_MIN_TOKENS_ENV, '0')}, "
                f"copy-on-save {'on' if self._copy_on_save else 'off'})"
            )
        )
        if self._save_dedupe:
            logger.info(
                "mooncake-store save dedupe on: full-attention pages a request's lookup found stored, and the stored "
                f"leading run of a local prefix listed again, are not saved again ({SAVE_DEDUPE_ENV})"
            )
        if os.environ.get(WINDOW_REWIND_TAIL_ENV, "0") == "1":
            if not self._copy_on_save:
                logger.warning(
                    f"mooncake-store: {WINDOW_REWIND_TAIL_ENV}=1 ignored: the rewind tail is saved pass by pass as it "
                    "leaves the window, which is correct only under copy-on-save (TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE=1)"
                )
            elif self._window_rewind_tokens < self._tokens_per_block:
                logger.warning(
                    f"mooncake-store: {WINDOW_REWIND_TAIL_ENV}=1 ignored: swa_endpoint_rewind_tokens "
                    f"({self._window_rewind_tokens}) is shorter than a block, so there is no tail"
                )
            else:
                tail_tokens = min(
                    int(os.environ.get(WINDOW_REWIND_TAIL_TOKENS_ENV, DEFAULT_WINDOW_REWIND_TAIL_TOKENS)),
                    self._window_rewind_tokens,
                )
                self._tail_blocks = max(0, tail_tokens) // self._tokens_per_block
                logger.info(
                    f"mooncake-store: window rewind tail on: each prompt end stores the windows of every resume "
                    f"point within {self._tail_blocks} blocks ({self._tail_blocks * self._tokens_per_block} tokens) "
                    f"below it (lookup rewind {self._window_rewind_tokens} tokens)"
                )
        #: Fork snapshots (fork_snapshot.py, FORK_SNAPSHOT_ENV): the window at a request's fork point; None when off.
        self._fork = ForkSnapshots.from_env(self)
        self._rebase_detect = os.environ.get(REBASE_DETECT_ENV, "0") == "1"
        #: REBASE_DETECT_ENV totals: saves whose page moved after they were addressed, page indices that changed
        #: between observations, observations made.
        self.rebase_stats = {"save_page_moved": 0, "changed_indices": 0, "observations": 0}
        self._rebase_reported = time.monotonic()
        if self._rebase_detect:
            # The engagement line: the counts below are only ever logged when something moved, or once a minute.
            logger.warning(
                f"mooncake-store REBASE DETECT on ({self._save_mode()})"
            )
        #: Pages for the worker's endpoint GC, collected while building metadata.
        self._pending_removals: List[PageRemoval] = []
        #: The last build's output, metadata and what it listed (requests, reservations), for `narrow_connector_meta`;
        #: and how many times re-bound metadata was narrowed (the leader's 8138385; counter line).
        self._last_output: Optional[SchedulerOutput] = None
        self._last_meta: Optional[MooncakeStoreMetadata] = None
        self._last_listed: frozenset = frozenset()
        self._last_reservations: frozenset = frozenset()
        self._narrowed = 0
        self._requests: Dict[int, _RequestState] = {}
        self._worker: Optional[MooncakeStoreConnectorWorker] = None
        self._lookup_cache_on = os.environ.get(LOOKUP_CACHE_ENV, "0") == "1"
        self._lookup_cache_ttl = float(
            os.environ.get(LOOKUP_CACHE_TTL_ENV, DEFAULT_LOOKUP_CACHE_TTL_S)
        )
        self._lookup_cache: Dict[int, _CachedLookup] = {}
        self._lookup_cache_purged = 0.0
        #: Lookups answered from the cache / sent to the master (report and tests).
        self.lookup_cache_stats = {"hit": 0, "probe": 0, "seeded": 0}
        #: Why remembered lookups did not answer.
        self.lookup_cache_detail = {"miss_shallower": 0, "miss_expired": 0}
        #: Host seconds of the claim lookup's parts (ADMISSION_DIAG_ENV): prompt read, hash chain, master probe.
        self.lookup_parts: Optional[Dict[str, float]] = (
            {"lookups": 0, "tokens_s": 0.0, "hash_s": 0.0, "master_s": 0.0, "master_calls": 0}
            if os.environ.get(ADMISSION_DIAG_ENV, "0") == "1"
            else None
        )
        self._lookup_reported = time.monotonic()
        self._lookup_reported_counts: Dict[str, int] = {}
        if self._lookup_cache_on:
            logger.info(
                f"mooncake-store lookup cache on (TTL {self._lookup_cache_ttl:g} s)"
            )

        if getattr(self, "_kv_pool", None) is not None:
            self._init_kv_pool()
        logger.warning(
            f"mooncake-store leader ready (role={self._config.role.value}, "
            f"tokens_per_block={self._tokens_per_block}, "
            f"reserved prefixes load {'asynchronously' if self._async_loads else 'synchronously'})"
        )

    # ---- the unified KV pool (TRTLLM_KV_POOL; kv_pool/ctx_side.py) ----

    def _init_kv_pool(self) -> None:
        """TRTLLM_KV_POOL on: what the store's own lookups, leases, endpoints and removals did is the pool's now."""
        if not self._async_loads:
            raise ValueError(f"TRTLLM_KV_POOL={self._kv_pool} loads asynchronously only ({SYNC_LOAD_ENV}=1 is refused)")
        # Every answer is the directory's, asked once per request ahead of its admission.
        self._lookup_cache_on = False
        self._l1_peer_on = False
        self._gen_relay = False
        # No pool evictor: the directory evicts by end unit (spec I7) and retires superseded ones (I13).
        self._attach_endpoints = False
        self._gc_exact = False
        self._fork = None
        self._resave_min_tokens = 0
        # Blocks the pool owns (from block 0, local prefix included) are never listed again: their writer's signature
        # is the pool's, and no one signs bytes it read (I12).
        self._save_dedupe = True
        logger.info(
            f"mooncake-store: unified KV pool on (TRTLLM_KV_POOL={self._kv_pool}): lookups ahead of admission go to "
            "the directory, loads copy from the host arena and are read back, saves are copied into the arena in "
            "the pass and signed by the mover; no Mooncake lookup, lease or removal from this leader"
        )

    def _pool(self):
        """This rank's context pool (kv_pool/ctx_side.CtxPool), which the worker starts at layout registration. The
        first time it is used it learns this connector's rewind tail (its lookups carry it: a resume may land inside
        a deeper end's tail, as mainline's lookup does)."""
        pool = getattr(self._require_worker(), "kv_pool", None)
        if pool is None:
            raise RuntimeError(
                f"TRTLLM_KV_POOL={self._kv_pool}, but this rank's worker has no pool (its layout is not registered)"
            )
        if getattr(self, "_pool_tail_told", None) is not pool:
            tell = getattr(pool, "set_rewind_tail", None)
            if tell is not None:
                tell(int(getattr(self, "_tail_blocks", 0) or 0), self._pool_window_below())
            self._pool_tail_told = pool
        return pool

    def _pool_window_below(self) -> int:
        """TRTLLM_KV_POOL: the blocks below a point its window reads, sinks aside, far from the chain's start (the
        pool's rollback_union_needed readout; 0 when that cannot be told)."""
        windowed = self._windowed_groups() if getattr(self, "_tail_blocks", 0) else ()
        if not windowed:
            return 0
        far = 1 << 20
        try:
            _, stale_from = self._require_worker().stale_blocks(windowed[0], far * self._tokens_per_block)
        except Exception:  # noqa: BLE001 - a readout only
            return 0
        return max(0, far - int(stale_from))

    def note_prefix_load_applied(self, request: LlmRequest) -> None:
        """The connector resumed `request` after its prefix load (KvCacheConnectorManager.finish_prefix_loads): with
        the pool's request timeline on (TRTLLM_KV_POOL_REQ_TIMELINE), its `schedulable` time
        (kv_pool/ctx_side.CtxPool.note_schedulable). Nothing otherwise."""
        if getattr(self, "_kv_pool", None) is None:
            return
        pool = getattr(getattr(self, "_worker", None), "kv_pool", None)
        if pool is not None and getattr(pool, "timeline", False):
            pool.note_schedulable(request.request_id)

    def _pool_to_release(self):
        """This rank's pool for `request_reset`, or None while there is nothing of it to give back: a request freed
        before the worker registered its layout -- the engine's warmup and CUDA-graph dummy requests, which the
        executor runs before it registers the connector -- never held pool resources (read counts, pins and binds
        live in the pool), so it releases nothing (the worker's `pre_pool_resets`); nor does one after the pool
        closed (`closed_pool_resets`). Admission, lookup, bind and load go through `_pool` and still raise without a
        pool, and so does this once the pool started and is missing without having closed."""
        worker = self._require_worker()
        pool = getattr(worker, "kv_pool", None)
        if pool is not None:
            return pool
        if not getattr(worker, "kv_pool_registered", False):
            worker.pre_pool_resets = getattr(worker, "pre_pool_resets", 0) + 1
            return None
        if getattr(worker, "kv_pool_closed", False):
            worker.closed_pool_resets = getattr(worker, "closed_pool_resets", 0) + 1
            return None
        return self._pool()

    def pool_pending_answers(self, requests: Sequence[LlmRequest]) -> List[LlmRequest]:
        """TRTLLM_KV_POOL: the V2 scheduler's gate, once per pass for the first chunks without an allocation. Queues the
        directory lookup of each one not asked yet (its chain hashed here, once) and returns those whose answer is
        still not in after the pool's bounded wait: they are admitted one round later, never as a miss (spec I5). An
        empty list with the pool off."""
        if getattr(self, "_kv_pool", None) is None or self._config.capacity_only or not self._config.role.loads:
            return []
        items = []
        by_id = {}
        for request in requests:
            scope = _reuse_scope(request)
            if scope is None:
                continue  # no key names its pages: no lookup, no saves, nothing to wait for

            def ask(request=request, scope=scope):
                tokens = request.get_tokens(0)
                return self._state_for(request, tokens, scope).chain.hashes, (len(tokens) - 1) // self._tokens_per_block

            items.append((request.request_id, _disagg_id(request), ask))
            by_id[request.request_id] = request
        if not items:
            return []
        return [by_id[rid] for rid in self._pool().pending(items) if rid in by_id]

    def _pool_hit(self, answer, first_block: int, last_block: int):
        """(hit blocks, windows' first stored blocks, outcome, full-attention end, end window) from the directory's
        answer: it resumes at whole end units, or (the rewind tail on) at a point inside a deeper end's tail
        (kv_pool/ctx_side.pool_resume: mainline's window rule, an end at most swa_endpoint_rewind_tokens below the
        full-attention reach, an earlier one only with the fallback), and an end unit's window snapshot holds that
        end's sinks and the run from `_unit_from` (endpoint_unit_blocks) -- the windows of every point of its tail."""
        from ...kv_pool.ctx_side import pool_resume

        fa_end = min(int(answer.fa_blocks), last_block)
        if fa_end <= first_block:
            return 0, {}, "fa_miss", first_block, (0, 0)  # nothing past the local match (the worker's labels)
        worker = self._require_worker()
        pool = self._pool()
        # the bind's wait rule on the lookup's side (CtxPool.resume_wait_budget: by cost with the pool's cost rule or
        # its egress schedule on, else the fixed budget) -- so a lookup never resumes where its bind would give up
        budget = getattr(pool, "resume_wait_budget", None)
        end, outcome = pool_resume(
            answer,
            last_block,
            rewind_blocks=-(-int(self._window_rewind_tokens) // self._tokens_per_block),
            fallback=bool(getattr(worker, "_window_fallback", True)),
            wait_budget_s=budget(answer) if callable(budget) else pool.tun.bind_wait_s,
        )
        if end <= first_block:
            return 0, {}, "window_miss", fa_end, (0, 0)
        present = {group: self._unit_from(group, end) for group in self._windowed_groups()}
        return end - first_block, present, outcome, fa_end, (0, 0)

    def _pool_window_blocks(self, end_block: int, tail_blocks: Optional[int] = None) -> List[int]:
        """TRTLLM_KV_POOL: the blocks of the window snapshot of end unit `end_block`, in snapshot order (the pool has
        one window group); `tail_blocks`: that end's own rewind tail (None: this connector's)."""
        windowed = self._windowed_groups()
        return list(self.endpoint_unit_blocks(end_block, tail_blocks).get(windowed[0], ())) if windowed else []

    def _pool_note_unit(self, state: "_RequestState", request_id: int, bind: bool = True,
                        computed_from: int = 0) -> None:
        """TRTLLM_KV_POOL, once per request state: its new end unit (the prompt's last whole block), that end's window
        snapshot and the request's maximum new tokens (every bind carries them); with `bind`, a request without a
        bind binds for its write targets. `computed_from`: the first block it computes (its resume point): its end's
        own tail is at most the blocks it computes from there (ctx_side.end_tail) -- it holds the window it resumes
        with and what it computes, so that snapshot is whole however short the turn."""
        if not state.pool_noted:
            from ...kv_pool import ctx_side

            state.pool_noted = True
            end = min(state.prompt_blocks, len(state.chain.hashes))
            state.pool_tail = ctx_side.end_tail(int(getattr(self, "_tail_blocks", 0) or 0), end, computed_from)
            self._pool().note_unit(
                request_id,
                end,
                self._pool_window_blocks(end, state.pool_tail),
                bind=bind,
                max_new=getattr(state.request, "py_max_new_tokens", None),
                tail=state.pool_tail,
                computed_from=computed_from,  # (the hand-off's `local`: below it, this rank's own reuse tree)
            )

    def _pool_lookup(
        self, request: LlmRequest, state: "_RequestState", first_block: int, last_block: int
    ) -> Optional[Tuple["_RequestState", int, int, Dict[int, int]]]:
        """`_lookup` with the pool on: the directory's cached answer, never a probe. The V2 scheduler's gate admits
        only requests whose answer is in; one that comes without (an admission path past the gate) waits as the gate
        would, and is counted (`admit_unanswered`)."""
        pool = self._pool()
        answer = pool.answer(request.request_id)
        if answer is None:
            pool.lookup_ahead(request.request_id, _disagg_id(request), state.chain.hashes, last_block)
            answer = pool.answer_now(request.request_id)
            if answer is None:
                return None
        hit, present, outcome, fa_end, end_window = self._pool_hit(answer, first_block, last_block)
        state.found = PrefixHit(hit, dict(present), outcome=outcome, fa_end=fa_end, end_window=end_window)
        end = max(first_block + hit, first_block)
        unit, unit_end, unit_tail = answer.end_unit(end) if hit else (None, end, None)
        state.pool_unit = (unit, unit_end, end, unit_tail)  # the end whose snapshot its resume reads, its own tail
        if fa_end > end and request.request_id not in self._recompute_noted:  # owned blocks it computes anyway, by
            # why (G1b): no end unit there, a late landing, the rule -- once per run, not per lookup (a first chunk held
            # N passes is looked up N times, its state reset between them: `_recompute_noted` outlives that)
            self._remember_id(self._recompute_noted, request.request_id, None)
            resume = min(int(answer.resume), last_block)
            if end < resume:
                reason = "landing_late" if outcome != "window_miss" else "window_rule"
                pool.note_recomputed(resume - end, reason, answer.on_gen(end, resume))
            pool.note_recomputed(fa_end - max(end, resume), "no_end_unit", 0)
        # Owned from block 0: the save dedupe leaves out every block the pool owns, the local prefix's included.
        state.fa_stored = (0, min(int(answer.fa_blocks), len(state.chain.hashes)))
        state.fa_end_exact = True
        if hit == 0:
            return None
        return state, first_block, hit, dict(present)

    def wait_for_initialization(self):
        """Bind to the process-local worker, which owns the store handle."""
        self._worker = resolve_local_worker()

    # ---- lookup ----

    def get_num_new_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """Offer the longest stored prefix beyond what the device already has.

        Args:
            request: The request being scheduled.
            num_computed_tokens: Tokens already matched in the local KV cache.

        Returns:
            Tokens the store can supply, and `False` for a synchronous load.
        """
        found = self._lookup(request, num_computed_tokens)
        if found is None:
            return 0, False
        if self._sync_offers_refused():
            # Checksum receipts (worker.RECEIPTS_ENV): a page may come without its receipt, and a synchronous load
            # cannot fail its request softly. The lookup above still set up the request's saves.
            return 0, False
        state, first_block, hit_blocks, window_present_from = found
        state.load_first_block = first_block
        state.load_blocks = hit_blocks
        state.window_present_from = window_present_from
        return hit_blocks * self._tokens_per_block, False

    def _sync_offers_refused(self) -> bool:
        """Whether this process's worker verifies loads with checksum receipts, which only asynchronous loads that
        restart their request can honour: no synchronous offer is made then (logged once)."""
        if getattr(self, "_kv_pool", None) is not None:
            # Pool loads are asynchronous only: each is read back and verified before its request is sent.
            return True
        worker = self._worker
        if worker is None or not getattr(worker, "_receipts", False):
            return False
        if not getattr(self, "_sync_refusal_logged", False):
            self._sync_refusal_logged = True
            logger.warning(
                "mooncake-store: checksum receipts are on, so synchronous prefix offers (get_num_new_matched_tokens, "
                "without prefix reservations) are refused: such a load could not fail its request when a page's "
                "receipt is missing; reserved prefixes load asynchronously as usual"
            )
        return True

    def reserve_prefix(
        self, request: LlmRequest, num_computed_tokens: int, reservation_id: int
    ) -> Tuple[int, bool]:
        """Promise the longest stored prefix beyond the local match, loaded later.

        The runtime confirms all or part of the promise when it admits the
        request, and the pages move only then, from `SchedulerOutput.prefix_loads`.
        Nothing is pinned in the pool: a page evicted in between fails its load,
        which is fatal under tensor parallelism, as on the synchronous path.

        Returns:
            Tokens promised from `num_computed_tokens`, and whether they load
            asynchronously, with the request parked outside the batch meanwhile.

        With TRTLLM_KV_L1_PEER the promise may instead be the prefix another
        rank of this worker holds (the router's route for the request), loaded
        from that rank's KV cache over NVLink: taken when it reaches at least
        as far as the store's hit, otherwise given back.
        """
        found = self._lookup(request, num_computed_tokens)
        if self._l1_peer_on:
            peer = self._reserve_from_peer(request, num_computed_tokens, reservation_id, found)
            if peer is not None:
                return peer
        if found is None:
            return 0, False
        state, first_block, hit_blocks, window_present_from = found
        start = first_block * self._tokens_per_block
        end = start + hit_blocks * self._tokens_per_block
        state.reservations[reservation_id] = _Reservation(start, end, window_present_from)
        return end - start, self._async_loads

    def _reserve_from_peer(
        self, request: LlmRequest, num_computed_tokens: int, reservation_id: int, found
    ) -> Optional[Tuple[int, bool]]:
        """(tokens, True) when a peer route serves the reservation, else None (the store's answer stands)."""
        service = get_l1_peer_service()
        if service is None:
            return None
        offer = service.offer(request.request_id, int(num_computed_tokens))
        if offer is None:
            return None
        route, end = offer
        state = self._requests.get(request.request_id)
        store_end = 0 if found is None else (found[1] + found[2]) * self._tokens_per_block
        if state is None or not self._config.role.loads:
            # No key names this request's pages (LoRA, unhashed media) or this role loads nothing: no saves either.
            service.release_route(request.request_id, "released_unused")
            return None
        if end < store_end:
            # The store resumes further: the route is of no use to this request any more.
            service.release_route(request.request_id, "store_longer")
            return None
        if not service.claim(request.request_id):
            return None
        state.reservations[reservation_id] = _Reservation(int(num_computed_tokens), end, peer=route)
        return end - int(num_computed_tokens), True

    def release_prefix_reservation(
        self, request: LlmRequest, reservation_id: int, start: int, end: int
    ) -> None:
        """Forget the released part of a reservation.

        The pool holds no pin for it, so there is nothing to hand back: the
        record only serves to check a confirmed load against the windows its
        lookup verified. A peer route released whole before its load started
        waits for the request's next reservation (or its TTL).
        """
        state = self._requests.get(request.request_id)
        reservation = None if state is None else state.reservations.get(reservation_id)
        if reservation is None:
            return
        if start <= reservation.start and end >= reservation.end:
            del state.reservations[reservation_id]
            if reservation.peer is not None:
                service = get_l1_peer_service()
                if service is not None:
                    service.unclaim(request.request_id)
        elif end >= reservation.end:
            reservation.end = min(reservation.end, start)
        elif start <= reservation.start:
            reservation.start = max(reservation.start, end)

    # ---- one lookup per request (LOOKUP_CACHE_ENV) ----

    def _cached_hit(
        self, request_id: int, seed: bytes, first_block: int
    ) -> Optional[Tuple[int, Dict[int, int]]]:
        """(blocks from `first_block`, windows' first stored blocks) from a remembered lookup, or None."""
        if not self._lookup_cache_on:
            return None
        entry = self._lookup_cache.get(request_id)
        if entry is None or entry.seed != seed:
            return None
        if first_block < entry.from_block:
            self.lookup_cache_detail["miss_shallower"] += 1
            return None
        if time.monotonic() - entry.at > self._lookup_cache_ttl:
            self.lookup_cache_detail["miss_expired"] += 1
            return None
        hit = max(0, entry.end_block - first_block)
        present = {g: max(b, first_block) for g, b in entry.present_from.items()} if hit else {}
        self.lookup_cache_stats["hit"] += 1
        return hit, present

    def _cached_chain(self, request_id: int, seed: bytes) -> Optional[BlockHashChain]:
        entry = self._lookup_cache.get(request_id)
        return entry.chain if entry is not None and entry.seed == seed else None

    def _remember(
        self,
        request_id: int,
        seed: bytes,
        from_block: int,
        end_block: int,
        present_from: Dict[int, int],
        chain: Optional[BlockHashChain] = None,
        *,
        seeded: bool = False,
        found: Optional[PrefixHit] = None,
    ) -> None:
        if not self._lookup_cache_on:
            return
        now = time.monotonic()
        if chain is None:
            chain = self._cached_chain(request_id, seed)
        self._lookup_cache[request_id] = _CachedLookup(
            now, seed, int(from_block), int(end_block), dict(present_from), chain, found
        )
        self.lookup_cache_stats["seeded" if seeded else "probe"] += 1
        if now - self._lookup_cache_purged > self._lookup_cache_ttl:
            self._lookup_cache_purged = now
            for rid in [r for r, e in self._lookup_cache.items() if now - e.at > self._lookup_cache_ttl]:
                del self._lookup_cache[rid]

    def seed_lookup(self, request: LlmRequest, end_tokens: int, present_from: Dict[int, int]) -> None:
        """Remember the pool-aware router's lookup of `request`, made from block 0 on whichever rank probed it.

        `request` need only carry the request id and what the reuse scope reads (salt, LoRA, multimodal fields); a
        negative window entry means the probing rank reported none, and such a hit is not remembered.
        """
        if (
            getattr(self, "_kv_pool", None) is not None
            or not self._lookup_cache_on
            or self._config.capacity_only
            or not self._config.role.loads
        ):
            return
        scope = _reuse_scope(request)
        if scope is None:
            return
        end_block = int(end_tokens) // self._tokens_per_block
        present = {int(g): int(b) for g, b in present_from.items() if int(b) >= 0}
        if end_block and set(self._windowed_groups()) - set(present):
            return
        self._remember(request.request_id, scope.seed(), 0, end_block, present, seeded=True)

    def lookup_detail(self, request: LlmRequest, num_computed_tokens: int) -> Tuple[int, Dict[int, int]]:
        """(stored prefix end in tokens, windows' first stored blocks) for the router; (0, {}) when none."""
        if self._config.capacity_only or not self._config.role.loads:
            return 0, {}
        scope = _reuse_scope(request)
        if scope is None:
            return 0, {}
        first_block = int(num_computed_tokens) // self._tokens_per_block
        hit, present = self._probe_from(request, scope, first_block)
        return ((first_block + hit) * self._tokens_per_block, present) if hit else (0, {})

    def _probe_from(
        self, request: LlmRequest, scope: ReuseScope, first_block: int
    ) -> Tuple[int, Dict[int, int]]:
        """Side-effect-free lookup from `first_block`: (hit blocks, windows' first stored blocks), cache-aware.

        Records lookup statistics only with the lookup cache on, when it is the request's one lookup.
        """
        tokens = request.get_tokens(0)
        last_block = (len(tokens) - 1) // self._tokens_per_block
        if last_block <= first_block:
            return 0, {}
        if getattr(self, "_kv_pool", None) is not None:
            # An estimate only: the directory's answer if it is in, else its lookup is queued and the estimate is the
            # local match (the admission itself waits for the answer at the V2 scheduler's gate).
            pool = self._pool()
            answer = pool.answer(request.request_id)
            if answer is None:
                pool.lookup_ahead(
                    request.request_id,
                    _disagg_id(request),
                    self._state_for(request, tokens, scope).chain.hashes,
                    last_block,
                )
                return 0, {}
            hit, present = self._pool_hit(answer, first_block, last_block)[:2]
            return hit, (dict(present) if hit else {})
        seed = scope.seed()
        cached = self._cached_hit(request.request_id, seed, first_block)
        if cached is not None:
            hit = min(cached[0], last_block - first_block)
            return hit, (cached[1] if hit else {})
        state = self._requests.get(request.request_id)
        chain = self._cached_chain(request.request_id, seed)
        if state is not None and len(state.chain.hashes) >= last_block:
            chain = state.chain
        elif chain is None or len(chain.hashes) < last_block:
            chain = BlockHashChain(self._tokens_per_block, scope=scope)
            chain.extend(tokens)
        candidates = chain.hashes[first_block:last_block]
        worker = self._require_worker()
        present: Dict[int, int] = {}
        found = None
        self._count_probe(request.request_id)
        if self._windowed_groups():
            found = worker.find_prefix_hit(
                candidates, first_block, self._window_rewind_tokens, record_stats=self._lookup_cache_on
            )
            hit, present = found.blocks, dict(found.window_present_from)
        else:
            hit = worker.count_prefix_hit(candidates)
        self._remember(request.request_id, seed, first_block, first_block + hit, present, chain, found=found)
        return hit, present

    def _count_probe(self, request_id: int) -> None:
        """Pool ledger: one master probe for `request_id` on this rank (the req line's probes=)."""
        if not self._ledger:
            return
        if len(self._probes) >= PROBE_COUNTS_CAP and request_id not in self._probes:
            self._probes.clear()
        self._probes[request_id] = self._probes.get(request_id, 0) + 1
        if not self._probe_logged:
            self._probe_logged = True
            logger.info(
                f"mooncake-store lookup: request {request_id} probed the pool on rank {mpi_rank()} (first use; master "
                "probes per request and rank are on the ledger req line, probes=)"
            )

    def _lookup(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Optional[Tuple[_RequestState, int, int, Dict[int, int]]]:
        """The stored prefix after the local match: state, first block, blocks, windows.

        None when there is nothing to offer, including for a request whose pages
        no key can name; such a request gets no state and so no saves either.
        """
        if self._config.capacity_only:
            # Neither a lookup nor a save will read the hash chain this would
            # otherwise build, which costs a SHA-256 over the whole prompt of
            # every request.
            return None

        scope = _reuse_scope(request)
        if scope is None:
            # Leaving it without a `_RequestState` suppresses its saves too,
            # since `build_connector_meta` skips requests it has no state for.
            return None

        self._maybe_report_lookups()
        parts = self.lookup_parts
        started = time.perf_counter() if parts is not None else 0.0
        tokens = request.get_tokens(0)
        if parts is not None:
            read = time.perf_counter()
            parts["tokens_s"] += read - started
        state = self._state_for(request, tokens, scope)
        if parts is not None:
            parts["hash_s"] += time.perf_counter() - read
            parts["lookups"] += 1
        state.load_first_block = 0
        state.load_blocks = 0
        state.window_present_from = {}
        state.local_tokens = int(num_computed_tokens)
        state.found = None
        state.fa_stored = None

        if not self._config.role.loads:
            return None
        if self._store_loads_disabled():
            # The load circuit breaker (store_health.py) tripped: offer nothing; the state above keeps the saves.
            return None

        # A partial local match means the boundary block is half computed on
        # device. Overwriting it with a stored page would discard tokens the
        # runtime already counted, so only whole-block offers are made.
        if num_computed_tokens % self._tokens_per_block:
            return None

        first_block = num_computed_tokens // self._tokens_per_block
        # Stop one token short of the prompt: the runtime still has to run a
        # forward pass for this request, and it cannot do that with nothing left
        # to compute.
        last_block = (len(tokens) - 1) // self._tokens_per_block
        candidates = state.chain.hashes[first_block:last_block]
        if not candidates:
            return None
        if getattr(self, "_kv_pool", None) is not None:
            return self._pool_lookup(request, state, first_block, last_block)

        window_present_from: Dict[int, int] = {}
        seed = scope.seed()
        cached = self._cached_hit(request.request_id, seed, first_block)
        probe_started = time.perf_counter() if parts is not None and cached is None else 0.0
        if cached is not None:
            hit_blocks = min(cached[0], len(candidates))
            window_present_from = cached[1] if hit_blocks else {}
            entry = self._lookup_cache[request.request_id]
            state.found = entry.found or _SEEDED
            # A seeded entry knows the stored end (window complete there, so every full-attention page below it too),
            # not where the full-attention pages stop.
            state.fa_end_exact = entry.found is not None and entry.found.fa_end >= 0
            state.fa_stored = (entry.from_block, entry.found.fa_end if state.fa_end_exact else entry.end_block)
        else:
            self._count_probe(request.request_id)
            if self._windowed_groups():
                hit = self._require_worker().find_prefix_hit(
                    candidates, first_block, self._window_rewind_tokens
                )
                hit_blocks = hit.blocks
                window_present_from = dict(hit.window_present_from)
                state.found = hit
                self._remember(
                    request.request_id, seed, first_block, first_block + hit_blocks, window_present_from, found=hit
                )
            else:
                hit_blocks = self._require_worker().count_prefix_hit(candidates)
                state.found = PrefixHit(
                    hit_blocks, outcome="full" if hit_blocks else "fa_miss", fa_end=first_block + hit_blocks
                )
                self._remember(request.request_id, seed, first_block, first_block + hit_blocks, {}, found=state.found)
            state.fa_stored = (first_block, max(first_block, state.found.fa_end))
            state.fa_end_exact = True
        if parts is not None and cached is None:
            parts["master_s"] += time.perf_counter() - probe_started
            parts["master_calls"] += 1
        if hit_blocks == 0:
            return None

        logger.debug(
            f"mooncake-store matched {hit_blocks} blocks "
            f"({hit_blocks * self._tokens_per_block} tokens) "
            f"for request {request.request_id}"
        )
        return state, first_block, hit_blocks, window_present_from

    def estimate_prefix_tokens(self, request: LlmRequest, num_computed_tokens: int) -> int:
        """Tokens the store could supply beyond `num_computed_tokens`, reserving nothing.

        For admission heuristics only: no request state is created or changed
        (a temporary hash chain is built when the request has none yet), and the
        probe does not count in the lookup statistics. The answer can be stale
        by the time the request is scheduled; the reservation re-checks. With
        LOOKUP_CACHE_ENV on, the probe is remembered (and counted) instead, and
        the reservation reuses it.
        """
        if self._config.capacity_only or not self._config.role.loads:
            return 0
        scope = _reuse_scope(request)
        if scope is None:
            return 0
        tokens_per_block = self._tokens_per_block
        # Offers start at a whole block (see `_lookup`), so estimate from the block start.
        first_block = int(num_computed_tokens) // tokens_per_block
        if self._store_loads_disabled():
            hit = 0  # the load circuit breaker tripped (store_health.py)
        else:
            hit, _ = self._probe_from(request, scope, first_block)
        estimate = first_block * tokens_per_block + hit * tokens_per_block - int(num_computed_tokens)
        if self._l1_peer_on:
            service = get_l1_peer_service()
            if service is not None:
                estimate = max(estimate, service.peek(request.request_id) - int(num_computed_tokens))
        return estimate

    def update_state_after_alloc(self, request: LlmRequest, block_ids: List[int]):
        """No-op: page indices are read from the scheduler output instead.

        The flat `block_ids` here are a single space, but a V2 page index is
        scoped to a layer group, so this connector reads only
        `RequestData.new_block_ids_by_layer_group`.
        """

    def update_state_after_alloc_by_layer_group(
        self, request: LlmRequest, block_ids_by_layer_group: List[List[int]]
    ):
        """No-op, as `update_state_after_alloc`: the scheduler output carries these."""

    # ---- work lists ----

    #: The MooncakeStoreMetadata fields `narrow_connector_meta` filters by request / reservation.
    NARROWED_FIELDS = ("loads", "saves", "prefix_loads", "window_removals")

    def narrow_connector_meta(self, scheduler_output: SchedulerOutput) -> MooncakeStoreMetadata:
        """The metadata last built for `scheduler_output`, minus what the output no longer lists (the leader's 8138385).

        `KvCacheConnectorManager.release_unstarted_prefix_loads` trims the bound output (an abandoned reservation and its
        request) and asks for metadata again. `build_connector_meta` is stateful -- every listed request's new tokens are
        appended to its chain, its page map recorded, its save progress advanced, its superseded windows queued -- so a
        second build of the same output would replay those deltas for every co-listed request: doubled tokens (wrong
        block hashes and ordinals for its later saves and the endpoint) and empty load / save lists for this pass (the
        offers were consumed and the progress advanced by the first build). The pages this pass already named do not
        change, so the first metadata is kept minus the requests and reservations the output dropped: their loads,
        saves and superseded-window removals (their new end is not saved, so the old window must stay).
        Entries of requests the output never listed stay. A different output
        object is built normally.
        """
        if self._last_meta is None or self._last_output is not scheduler_output:
            return self.build_connector_meta(scheduler_output)
        listed = frozenset(
            data.request_id for data in (*scheduler_output.new_requests, *scheduler_output.cached_requests)
        )
        reservations = frozenset(load.reservation_id for load in scheduler_output.prefix_loads)
        dropped = self._last_listed - listed
        dropped_res = self._last_reservations - reservations
        last = self._last_meta
        # dataclasses.replace: a field added to MooncakeStoreMetadata later is carried over, not silently dropped (main's
        # review); NARROWED_FIELDS lists the per-request / per-reservation ones this method filters (a test pins the set).
        narrowed = dataclasses.replace(
            last,
            loads=[entry for entry in last.loads if entry.request_id not in dropped],
            saves=[entry for entry in last.saves if entry.request_id not in dropped],
            prefix_loads=[item for item in last.prefix_loads if item.reservation_id not in dropped_res],
            window_removals=[item for item in last.window_removals if item.request_id not in dropped],
        )
        self._last_meta, self._last_listed, self._last_reservations = narrowed, listed, reservations
        self._narrowed += 1
        logger.info(
            f"mooncake-store metadata narrowed after a released reservation: requests {sorted(dropped)}, reservations "
            f"{sorted(dropped_res)} dropped; {len(narrowed.saves)} saves, {len(narrowed.loads)} loads, "
            f"{len(narrowed.prefix_loads)} prefix loads kept; narrowed {self._narrowed} times so far (no rebuild)"
        )
        return narrowed

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> MooncakeStoreMetadata:
        """Turn this iteration's scheduled requests into load and save lists."""
        self._passes = getattr(self, "_passes", 0) + 1
        metadata = MooncakeStoreMetadata()
        self._last_output, self._last_meta = scheduler_output, metadata
        self._last_listed = frozenset(
            data.request_id for data in (*scheduler_output.new_requests, *scheduler_output.cached_requests)
        )
        self._last_reservations = frozenset(load.reservation_id for load in scheduler_output.prefix_loads)
        undo: List[Tuple[_RequestState, tuple]] = []
        pending_before = list(self._pending_removals)
        #: Fork snapshot entries (fork_snapshot.py), listed after every request's own saves.
        fork_saves: List[RequestTransfers] = []
        # Confirmed reservations, each listed once; an asynchronous one's
        # request is parked outside the batch until its pages are reported.
        for load in scheduler_output.prefix_loads:
            metadata.prefix_loads.append(self._prefix_load_transfers(load))
        for request_data in (*scheduler_output.new_requests, *scheduler_output.cached_requests):
            state = self._requests.get(request_data.request_id)
            if state is None:
                # Only requests that went through get_num_new_matched_tokens
                # have a hash chain.
                continue

            state.tokens.extend(request_data.new_tokens)
            state.chain.extend(state.tokens)
            current = getattr(request_data, "current_block_ids_by_layer_group", None)
            if self._rebase_detect and current:
                self._observe_pages(state, current)
            if self._copy_on_save and current:
                # The pages this pass runs on, all of them: its saves are copied at its wait_for_save, before its
                # commit or anything after it can move one.
                state.pages = {group: _int_list(indices) for group, indices in enumerate(current)}
            else:
                self._record_pages(state, request_data)
            if self._pool_books() and current:
                self._check_books(state, current)
            if state.resume_block is None:
                # The first chunk starts where the local cache and the store left off. Unlike
                # `computed_position`, this counts the store's tokens too.
                position = int(getattr(state.request, "context_current_position", 0) or 0)
                state.resume_block = position // self._tokens_per_block
                state.resume_tokens = position
                if self._pool_books() and current:  # the prefix it starts from: the pages its load wrote, as now
                    self._book(state, current, range(state.resume_block))
                if state.resume_window is None and state.load_blocks:
                    # The synchronous offer this chunk runs with (a confirmed prefix load recorded its own).
                    state.resume_window = (
                        state.load_first_block,
                        state.load_first_block + state.load_blocks,
                        dict(state.window_present_from),
                    )

            loads = self._loads_for(state, request_data)
            if loads.pages:
                metadata.loads.append(loads)

            # Whatever the store just supplied, and whatever the local cache
            # matched, is not ours to write back: the store already has the
            # former, and the latter was never allocated during this run.
            state.saved_upto = max(state.saved_upto, state.load_first_block + state.load_blocks)
            # An offer is consumed once. The load is issued in exactly the
            # iteration the runtime allocated pages to hold it.
            state.load_blocks = 0

            if self._config.role.saves:
                undo.append((state, _save_progress(state)))
                ordinals = [] if self._rebase_detect or self._pool_books() else None
                saves = self._saves_for(state, request_data, ordinals)
                if saves.pages:
                    state.emitted_saves = True
                    metadata.saves.append(saves)
                    if ordinals is not None and self._rebase_detect:
                        state.recent_saves = [
                            (page.layer_group_id, block, page.page_index)
                            for page, block in zip(saves.pages, ordinals)
                        ]
                    if ordinals is not None and self._pool_books():  # the pages its saves copy (and sign)
                        windowed = self._windowed_groups()
                        for page, block in zip(saves.pages, ordinals):
                            if page.layer_group_id not in windowed:
                                state.book_pages[int(block)] = int(page.page_index)
                if self._fork is not None:
                    snapshot = self._fork.list_for(state, saves)
                    if snapshot is not None:
                        state.emitted_saves = True
                        fork_saves.append(snapshot)
        if fork_saves:
            # Last in the pass: a copy-on-save ring too full for the whole pass cuts the snapshots first.
            metadata.saves.extend(fork_saves)
        if self._pending_removals:
            metadata.window_removals, self._pending_removals = self._pending_removals, []
        listed = undo or metadata.window_removals
        self._save_undo = (undo, pending_before) if listed else None
        if self._rebase_detect and time.monotonic() - self._rebase_reported >= REBASE_REPORT_INTERVAL_S:
            self._rebase_reported = time.monotonic()
            stats = self.rebase_stats
            logger.info(
                f"mooncake-store REBASE DETECT totals: save_page_moved={stats['save_page_moved']}, "
                f"changed_indices={stats['changed_indices']}, observations={stats['observations']} "
                f"({self._save_mode()})"
            )
        return metadata

    def confirm_forwarded_saves(self) -> None:
        """The pass of the last metadata ran (its `wait_for_save` was called): its save listing stands."""
        self._save_undo = None

    def revert_unforwarded_saves(self) -> None:
        """The last metadata's pass was vetoed after it was built (ROOT_CAUSE_NEU F1): undo its save listing.

        Under attention DP the executor builds and binds a pass's metadata, then removes the requests parked on an
        asynchronous prefix load; a rank left empty vetoes every rank's forward, so no `wait_for_save` copies or puts
        that metadata's saves and the next pass's metadata replaces it. The vetoed requests did not compute and are
        scheduled again with the same chunk; with their save progress (`saved_upto`, `saved_window`, the rewind tail,
        the dedupe count) restored and the GC removals that were pending put back, that pass lists the same pages, the
        prompt end and its removals again (diag 1699942: 30.9 % of prompt ends were never saved). Loads are not
        reverted: they were dispatched before the veto. Nothing is saved from the vetoed pass, whose pages hold no new KV.
        """
        if self._save_undo is None:
            return
        undo, pending_before = self._save_undo
        self._save_undo = None
        for state, progress in undo:
            if self._requests.get(state.request.request_id) is state:
                _restore_save_progress(state, progress)
        self._pending_removals = pending_before + self._pending_removals
        self._reverted += 1
        self._reverted_total += 1
        if self._reverted_total == 1:
            logger.info(
                f"mooncake-store: reverted the save listing of a vetoed pass ({len(undo)} request(s), "
                f"{len(pending_before)} pending GC removal(s) put back); the requests list those saves again when their "
                "chunk runs (first use; a per-minute count follows when it recurs)"
            )
        now = time.monotonic()
        if now - self._reverted_reported >= LOOKUP_REPORT_INTERVAL_S:
            logger.info(
                f"mooncake-store: reverted the save listing of {self._reverted} vetoed pass(es) in "
                f"{now - self._reverted_reported:.0f}s ({self._reverted_total} in all)"
            )
            self._reverted, self._reverted_reported = 0, now

    def request_finished(self, request: LlmRequest, cache_block_ids: List[int]) -> bool:
        """Report whether pages must stay pinned for in-flight saves.

        Whether a write has landed is known per rank and this runs only on the
        leader, so the answer is "any save was emitted" rather than "a save is
        in flight". A request whose writes already retired is reported done by
        the next `get_finished`, costing one iteration; the exact answer would
        cost a per-rank report back to the leader.

        Returns:
            True when this request handed any page to the background save
            thread, so freeing its pages now could let a later request
            overwrite bytes mid-transfer.
        """
        state = self._requests.pop(request.request_id, None)
        self._lookup_cache.pop(request.request_id, None)
        probes = self._probes.pop(request.request_id, 0)
        discarded = None
        if (state is not None and state.resume_tokens is not None
                and getattr(getattr(request, "state", None), "name", "") == "CONTEXT_INIT"):
            # Not a finish: KVCMv2's preempt_request (KV pressure: the request re-prefills from its prompt) or a
            # cancellation mid-prefill. What this run computed is thrown away -- a `ledger discard`, no ledger line.
            cause = "cancelled" if getattr(request, "is_finished_due_to_cancellation", False) else "paused"
            tagged = getattr(request, "py_reset_cause", None)
            if not tagged:
                request.py_reset_cause = cause
            try:
                noted = self._note_discarded(request, state)
            finally:
                if not tagged:
                    request.py_reset_cause = None
            pool = self._pool_to_release() if self._pool_books() else None
            if noted is not None and pool is not None and callable(getattr(pool, "note_discarded", None)):
                pool.note_discarded(*noted)
            state = None
        else:
            discarded = self._discarded.pop(request.request_id, None)
            self._recompute_noted.pop(request.request_id, None)
        if self._l1_peer_on:
            service = get_l1_peer_service()
            if service is not None:
                # A route this request never used holds a pin on its donor until released.
                service.forget(request.request_id)
        l1x = self._l1x()
        if l1x is not None:
            l1x.release(request.request_id)
        if state is not None and self._ledger:
            self._log_ledger(state, probes, discarded)
        elif discarded is not None and self._ledger:
            self._log_stateless_ledger(request, probes, discarded)
        if self._copy_on_save:
            # Copy-on-save: every page a save reads was copied in its pass, before the pass committed, and anything that
            # reuses a page is ordered after that copy on the GPU. So no page waits for a put: finishing and preemption
            # release at once, and a slow or stuck put holds only its ring range, never KV.
            if state is not None and state.emitted_saves and not self._cos_release_logged:
                self._cos_release_logged = True
                logger.info(
                    f"mooncake-store copy-on-save: released request {request.request_id}'s pages without waiting for "
                    "its puts (first use; its saves were copied in their passes)"
                )
            return False
        return bool(state is not None and state.emitted_saves)

    def _log_ledger(self, state: _RequestState, probes: int,
                    discarded: Optional[Tuple[int, Dict[str, int]]] = None) -> None:
        """Pool ledger: one line per finished request (tools/pool_ledger.py joins it with the save and GC lines).

        Tokens: isl (prompt), local (the device cache's match at the last lookup), resume (where the first chunk
        started: local cache plus store; -1 if never scheduled), pool = resume - local, computed = isl - resume.
        Blocks: end_block (the prompt end its window save stores), fa_end_block (where the lookup's full-attention hit
        ended; -1 unknown). Hashes (12 hex of the block hash, which covers the whole prefix): root (blocks 0..3),
        end_hash (block end_block - 1), resume_hash (the block before resume). reason: the lookup's outcome -- full,
        rewound, recovered, window_miss, fa_miss, probe_failed; seeded (another rank probed: outcome unknown here) or
        none (no probe: a partial-block local match, nothing beyond it, or a role that does not load). end_window:
        window pages stored / needed at fa_end_block, beyond the local match. probes: master probes this rank made for
        the request (its own lookups and, under the pool-aware router, its routing probe; a seeded answer is none).
        skipped: full-attention pages the save dedupe left out (SAVE_DEDUPE_ENV). computed_discarded (after t=): the
        context tokens its earlier runs computed and threw away (request_reset: a bad verdict, a pause for recompute, an
        in-pass failure; discard_causes by cause, `ledger discard` lines one each) -- computed= keeps its meaning, this
        run's; the request's ctx work is their sum. With TRTLLM_KV_L1_PEER, a request
        whose prefix came from another rank of the worker has reason=peer, peer= its tokens from that rank and donor=
        the rank (pool= then counts only what the store supplied: resume - local - peer); the store lookup's
        fa_end_block / end_window are kept.
        """
        hashes = state.chain.hashes
        resume = -1 if state.resume_tokens is None else state.resume_tokens
        resume_block = max(0, resume) // self._tokens_per_block
        end_block = min(state.prompt_len // self._tokens_per_block, len(hashes))
        found = state.found
        reason = (found.outcome or "unknown") if found is not None else "none"
        known = found is not None and found.fa_end >= 0
        peer_tokens = state.peer_tokens
        if peer_tokens:
            reason = "peer"
        logger.info(
            f"mooncake-store ledger req: rank={mpi_rank()} req={state.request.request_id} "
            f"root={hashes[min(3, len(hashes) - 1)].hex()[:12] if hashes else '-'} isl={state.prompt_len} "
            f"local={state.local_tokens} resume={resume} pool={max(0, resume - state.local_tokens - peer_tokens)} "
            f"computed={state.prompt_len - resume if resume >= 0 else -1} end_block={end_block} "
            f"end_hash={hashes[end_block - 1].hex()[:12] if 0 < end_block <= len(hashes) else '-'} "
            f"resume_hash={hashes[resume_block - 1].hex()[:12] if 0 < resume_block <= len(hashes) else '-'} "
            f"reason={reason} fa_end_block={found.fa_end if known else -1} "
            f"end_window={f'{found.end_window[0]}/{found.end_window[1]}' if known else '-'} probes={probes} "
            f"skipped={state.skipped}"
            + (f" peer={peer_tokens} donor={state.peer_donor}" if peer_tokens else "")
            + f" t={time.time():.3f}"
            + _discarded_fields(discarded)
        )

    def _log_stateless_ledger(self, request: LlmRequest, probes: int, discarded: Tuple[int, Dict[str, int]]) -> None:
        """The ledger line of a request's final run that had no state here: it ran again off the connector (no offer
        after a bad verdict, an in-pass failure or a load that cannot be offered again: no lookup, no saves), so it
        computed its prompt from its own reuse match (cached_tokens) -- reason=no_offer, with what its thrown-away runs
        computed."""
        isl = int(getattr(request, "prompt_len", 0) or len(request.get_tokens(0)))
        local = max(0, min(isl, int(getattr(request, "cached_tokens", 0) or 0)))
        logger.info(
            f"mooncake-store ledger req: rank={mpi_rank()} req={request.request_id} root=- isl={isl} local={local} "
            f"resume={local} pool=0 computed={isl - local} end_block=-1 end_hash=- resume_hash=- reason=no_offer "
            f"fa_end_block=-1 end_window=- probes={probes} skipped=0 t={time.time():.3f}" + _discarded_fields(discarded)
        )

    def _note_discarded(self, request: LlmRequest, state: _RequestState) -> Optional[Tuple[int, str]]:
        """request_reset of a run whose first chunk ran: the context tokens it computed -- from where that chunk
        started (resume) to where its prefill got (for in_pass, the failed pass's chunk too: a pass that computed and
        was reset before its update and copy-on-save, the cursor kept) -- are thrown away (it runs again), by
        `py_reset_cause` (the executor's: verdict / paused / in_pass; else restart: any other reset after a chunk ran). Kept per request for its final ledger line, logged as a
        `ledger discard` line; (tokens, cause), None when it computed nothing. A reset before its first chunk (a claim
        that did not fit the pass, a parked load) computed nothing and does not end the run."""
        if state.resume_tokens is None:
            return None
        self._recompute_noted.pop(request.request_id, None)  # the run ended: the next one counts its own
        cause = str(getattr(request, "py_reset_cause", None) or "restart")
        reached = _context_reached(request, state.prompt_len)
        if cause == "in_pass":  # the failed pass computed its chunk but its update kept the cursor (positions kept)
            chunk = getattr(request, "context_chunk_size", 0)
            reached = min(int(state.prompt_len), reached + max(0, int(chunk or 0)))
        tokens = reached - int(state.resume_tokens)
        if tokens <= 0:
            return None
        total, causes = self._discarded.pop(request.request_id, (0, {}))
        causes = dict(causes)
        causes[cause] = causes.get(cause, 0) + tokens
        self._remember_id(self._discarded, request.request_id, (total + tokens, causes))
        if self._ledger:
            logger.info(
                f"mooncake-store ledger discard: rank={mpi_rank()} req={request.request_id} isl={state.prompt_len} "
                f"resume={state.resume_tokens} reached={reached} computed_discarded={tokens} cause={cause} "
                f"t={time.time():.3f}"
            )
        return tokens, cause

    @staticmethod
    def _remember_id(table: "OrderedDict", key: int, value) -> None:
        """table[key] = value, the newest last; past DISCARDED_CAP entries the oldest goes (a request that never
        finished)."""
        table.pop(key, None)
        table[key] = value
        while len(table) > DISCARDED_CAP:
            table.popitem(last=False)

    def request_finished_by_layer_group(
        self, request: LlmRequest, cache_block_ids_by_layer_group: List[List[int]]
    ) -> bool:
        """`request_finished` for a cache of several layer groups, a sliding window's.

        The answer does not depend on the page indices, so it is the same. Under REBASE_DETECT_ENV the indices are the
        request's final pages, the last observation of its saves.
        """
        if self._rebase_detect and cache_block_ids_by_layer_group:
            state = self._requests.get(request.request_id)
            if state is not None:
                self._observe_pages(state, cache_block_ids_by_layer_group)
        if self._pool_books() and cache_block_ids_by_layer_group:  # its final pages: the last commit's rebases
            state = self._requests.get(request.request_id)
            if state is not None:
                self._check_books(state, cache_block_ids_by_layer_group)
        l1x = self._l1x()
        if l1x is not None:
            # Its blocks go back to the cold order, with the pages it ends on as the expected ones.
            l1x.release(request.request_id, cache_block_ids_by_layer_group)
        return self.request_finished(request, [])

    def request_reset(self, request: LlmRequest) -> None:
        """Forget a request whose pages were released for it to run again.

        `pages` and `saved_upto` describe the allocation that was just freed,
        and the lookup preceding the next attempt rebuilds the rest.
        """
        state = self._requests.pop(request.request_id, None)
        self._lookup_cache.pop(request.request_id, None)
        discarded = self._note_discarded(request, state) if state is not None else None
        l1x = self._l1x()
        if l1x is not None:
            l1x.release(request.request_id)
        if getattr(self, "_kv_pool", None) is not None and not self._config.capacity_only:
            # Every path that frees a request's pages before its hand-off ends here (spec 2.7): the read counts and
            # pins its bind holds go back; in M1 the host copy is pinned to the hand-off, so nothing is lost. A request
            # that runs again (a claim that did not fit the pass, a failed load's restart) keeps its lookup answer.
            # One freed before the pool started (warmup) holds nothing of it (`_pool_to_release`).
            pool = self._pool_to_release()
            if pool is not None:
                if discarded is not None and callable(getattr(pool, "note_discarded", None)):
                    pool.note_discarded(*discarded)  # tokens_computed_discarded_<cause> on the stats line
                reason = _end_reason(request)
                pool.release(request.request_id, reason, keep=reason == "restart")

    def bind_to_start_p50_ms(self) -> Optional[float]:
        """G1b-8, both arms: the median time from a prefix load's confirmation to its request's first pass (the last
        4096 such loads), None before any."""
        samples = sorted(getattr(self, "bind_to_start_ms", None) or ())
        return round(samples[len(samples) // 2], 3) if samples else None

    def _maybe_report_lookups(self) -> None:
        """Once per LOOKUP_REPORT_INTERVAL_S: the lookup cache's counters and the claim lookup's part timers."""
        parts = self.lookup_parts
        p50 = self.bind_to_start_p50_ms()
        if p50 is not None and time.monotonic() - getattr(self, "_bind_reported", 0.0) >= LOOKUP_REPORT_INTERVAL_S:
            self._bind_reported = time.monotonic()
            logger.info(f"mooncake-store rank lookups: bind_to_start_p50_ms {p50} over "
                        f"{len(self.bind_to_start_ms)} prefix loads")
        if not self._lookup_cache_on and parts is None:
            return
        now = time.monotonic()
        elapsed = now - self._lookup_reported
        if elapsed < LOOKUP_REPORT_INTERVAL_S:
            return
        self._lookup_reported = now
        fields = []
        if self._lookup_cache_on:
            counts = {**self.lookup_cache_stats, **self.lookup_cache_detail}
            last = self._lookup_reported_counts
            d = {key: value - last.get(key, 0) for key, value in counts.items()}
            self._lookup_reported_counts = counts
            asked = d["hit"] + d["probe"]
            fields.append(
                f"cache hit {d['hit']}, probe {d['probe']}, seeded {d['seeded']}, "
                f"miss shallower {d['miss_shallower']}, miss expired {d['miss_expired']}, "
                f"hit rate {100.0 * d['hit'] / max(1, asked):.1f} %"
            )
        if parts is not None:
            n = max(1, int(parts["lookups"]))
            m = max(1, int(parts["master_calls"]))
            fields.append(
                f"claim lookups {int(parts['lookups'])}: prompt read {parts['tokens_s'] * 1e3:.0f} ms "
                f"({parts['tokens_s'] * 1e3 / n:.2f} ms each), hash {parts['hash_s'] * 1e3:.0f} ms "
                f"({parts['hash_s'] * 1e3 / n:.2f} ms each), master {int(parts['master_calls'])} calls "
                f"{parts['master_s'] * 1e3:.0f} ms ({parts['master_s'] * 1e3 / m:.2f} ms each)"
            )
            for key in parts:
                parts[key] = 0 if key in ("lookups", "master_calls") else 0.0
        logger.info(f"mooncake-store lookup report over {elapsed:.0f}s: " + "; ".join(fields))

    def _save_mode(self) -> str:
        """How saves are addressed, for the detector's lines: under copy-on-save a page moving after its pass's copy
        is harmless (the copy holds the pass's bytes), so the counts there describe the runtime, not the saves."""
        return f"copy-on-save {'on' if self._copy_on_save else 'off'}"

    def _observe_pages(self, state: _RequestState, current: Sequence[Sequence[int]]) -> None:
        """REBASE_DETECT_ENV: compare the request's current page indices with its last addressed saves and view."""
        moved = 0
        for group, block, page_index in state.recent_saves:
            indices = current[group] if group < len(current) else ()
            now = int(indices[block]) if block < len(indices) else BAD_PAGE_INDEX
            if now != page_index and now != BAD_PAGE_INDEX:
                moved += 1
        state.recent_saves = []
        changed = 0
        for group, indices in enumerate(current):
            view = state.page_view.get(group)
            if view is not None:
                changed += _changed_indices(view, indices)
            state.page_view[group] = _int_list(indices)
        stats = self.rebase_stats
        stats["observations"] += 1
        stats["changed_indices"] += changed
        if moved:
            stats["save_page_moved"] += moved
            stats["events"] = stats.get("events", 0) + 1
            if stats["events"] <= 50 or stats["events"] % 100 == 0:
                logger.warning(
                    f"mooncake-store REBASE DETECT: {moved} page(s) that saves of request "
                    f"{state.request.request_id} were addressed with now belong to another block or request (a commit "
                    f"rebased them; {self._save_mode()}); totals {stats}"
                )

    def _pool_books(self) -> bool:
        """TRTLLM_KV_POOL on a role that loads or saves: the pool's books name pages (book_pages)."""
        return getattr(self, "_kv_pool", None) is not None and not self._config.capacity_only

    def _book(self, state: _RequestState, current: Sequence[Sequence[int]], blocks) -> None:
        """The pages of `blocks` in the full-attention groups' `current` view, as the pool's books name them."""
        windowed = self._windowed_groups()
        for group, indices in enumerate(current):
            if group in windowed:
                continue
            for block in blocks:
                if block < len(indices) and int(indices[block]) != BAD_PAGE_INDEX:
                    state.book_pages.setdefault(int(block), int(indices[block]))

    def _check_books(self, state: _RequestState, current: Sequence[Sequence[int]]) -> None:
        """The blocks whose full-attention page is no longer the one the pool's books name: a commit rebased them onto
        another page (KVCM's reuse tree -- another byte version of the same tokens), so the pool's loaded or signed
        version is not what this request hands to its generation rank. Told to the pool once each
        (`CtxPool.note_rebased`: they leave the hand-off's `used` and are named in its `rebased`)."""
        if not state.book_pages:
            return
        windowed = self._windowed_groups()
        fa = [indices for group, indices in enumerate(current) if group not in windowed]
        if not fa:
            return
        indices = fa[0]
        new = []
        for block, page in state.book_pages.items():  # (only what the last pass booked: O(its blocks) a pass)
            if block in state.rebased or block >= len(indices):
                continue
            now = int(indices[block])
            if now != page and now != BAD_PAGE_INDEX:
                new.append(block)
        state.book_pages.clear()  # each booked block is checked once, after the commit that could rebase it
        if new:
            state.rebased.update(new)
            pool = self._pool_to_release()
            note = getattr(pool, "note_rebased", None) if pool is not None else None
            if callable(note):
                note(state.request.request_id, sorted(new))

    def pool_window_groups(self) -> Tuple[int, ...]:
        """Sliding-window layer groups, in the order lookup details carry them."""
        return tuple(sorted(self._windowed_groups()))

    # ---- internals ----

    def _store_loads_disabled(self) -> bool:
        """Whether the worker's load circuit breaker (store_health.py) turned store loads off for this job."""
        check = getattr(self._require_worker(), "store_loads_disabled", None)
        return bool(check()) if check is not None else False

    def _require_worker(self) -> MooncakeStoreConnectorWorker:
        if self._worker is None:
            self._worker = resolve_local_worker()
        return self._worker

    def _l1x(self):
        """The worker's L1-exclusive pre-saver once engaged (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE), else None."""
        presaver = getattr(self._worker, "l1_presaver", None)
        return presaver if presaver is not None and presaver.engaged else None

    def _windowed_groups(self) -> Tuple[int, ...]:
        """Sliding-window layer groups of the registered layout."""
        return tuple(getattr(self._require_worker(), "windowed_group_ids", ()))

    def _prefix_load_transfers(self, load: PrefixLoad) -> PrefixLoadTransfers:
        """The pages a confirmed reservation fills, into the pages the runtime allocated.

        A sliding-window group has pages only for the blocks its window reads at
        the load's end, and each of those has to be one the lookup found
        stored, or the replay would read a page nothing wrote.
        """
        state = self._requests.get(load.request_id)
        reservation = None if state is None else state.reservations.get(load.reservation_id)
        if reservation is None:
            raise RuntimeError(
                f"mooncake-store: prefix load {load.reservation_id} of request "
                f"{load.request_id} has no reservation behind it"
            )
        if reservation.peer is not None:
            return self._peer_load_transfers(load, state, reservation)
        tokens_per_block = self._tokens_per_block
        first, end = load.start // tokens_per_block, load.end // tokens_per_block
        # ENDPOINT_GC_EXACT_ENV: the lookup behind this load (its first block bounds the stored run it reported).
        state.resume_window = (
            reservation.start // tokens_per_block,
            reservation.end // tokens_per_block,
            dict(reservation.window_present_from),
        )
        windowed = self._windowed_groups()
        worker = self._require_worker()
        transfers = RequestTransfers(load.request_id)
        #: TRTLLM_KV_POOL: the window blocks the load reads, per window group (the bind's).
        bound_windows: Dict[int, List[int]] = {}
        for layer_group_id, indices in enumerate(load.block_ids_by_layer_group):
            is_window = layer_group_id in windowed
            # Sinks sit below the window's tail and every lookup requires them.
            sinks = worker.sink_blocks(layer_group_id) if is_window else 0
            present_from = reservation.window_present_from.get(layer_group_id, end)
            for block in range(first, end):
                page_index = indices[block] if block < len(indices) else BAD_PAGE_INDEX
                if page_index == BAD_PAGE_INDEX and is_window:
                    # The window has passed this block, so nothing reads it.
                    continue
                if page_index == BAD_PAGE_INDEX or (is_window and sinks <= block < present_from):
                    raise RuntimeError(
                        f"mooncake-store: request {load.request_id} loads blocks "
                        f"[{first}, {end}) and layer group {layer_group_id} would read "
                        f"block {block}, which the store was not found to hold. Loading "
                        "the rest would leave that page unwritten."
                    )
                transfers.pages.append(
                    PageTransfer(state.chain.hashes[block], layer_group_id, page_index)
                )
                if is_window and getattr(self, "_kv_pool", None) is not None:
                    bound_windows.setdefault(layer_group_id, []).append(block)
        if getattr(self, "_kv_pool", None) is not None and end > first:
            # Queued, not waited for (the loader thread takes the answer): read counts on the grains, move or copy,
            # and the new end's write target (its window snapshot's pages are known first).
            self._pool_note_unit(state, load.request_id, bind=False, computed_from=end)
            # The window snapshot of the end its resume reads -- a deeper end's when the point is inside that end's
            # rewind tail (its own window is a subset), with that end's own tail.
            unit, unit_end, point, unit_tail = state.pool_unit or (None, end, end, None)
            if point != end:
                unit, unit_end, unit_tail = None, end, None
            self._pool().bind(
                load.request_id, first, end, bound_windows, snapshot=self._pool_window_blocks(unit_end, unit_tail),
                unit=unit, unit_end=unit_end if unit is not None else None,
            )
        # The store already has what it supplies, so none of it is written back.
        state.saved_upto = max(state.saved_upto, end)
        if end > first and state.bind_at is None:
            state.bind_at = (time.monotonic(), getattr(self, "_passes", 0))  # G1b-8: from here to its first pass
        l1x = self._l1x()
        if l1x is not None and load.is_async and end > first and l1x.covers(state.chain):
            # L1-exclusive: once the load lands, the end it read lives in this rank's KV cache (evictor demotion).
            if l1x.note_promotion(load.request_id, state.chain.hashes[end - 1], end - first):
                state.promoted = (first, end)
        return PrefixLoadTransfers(load.reservation_id, load.is_async, transfers)

    def _peer_load_transfers(
        self, load: PrefixLoad, state: _RequestState, reservation: _Reservation
    ) -> PrefixLoadTransfers:
        """A confirmed peer reservation: the pages of this rank the load writes, by block, per layer group.

        Which donor page backs each block is known only from the grant, so the loader pairs them. A block a window
        group has no page for is not read here (the window passed it); a full-attention block without a page cannot
        be filled, so the load is marked doomed and fails at once (the request restarts) instead of leaving it
        unwritten.
        """
        tokens_per_block = self._tokens_per_block
        first, end = load.start // tokens_per_block, load.end // tokens_per_block
        windowed = set(self._windowed_groups())
        route = reservation.peer
        pages: Dict[int, List[Tuple[int, int]]] = {}
        doomed = ""
        for layer_group_id, indices in enumerate(load.block_ids_by_layer_group):
            entries = []
            for block in range(first, end):
                page_index = indices[block] if block < len(indices) else BAD_PAGE_INDEX
                if page_index == BAD_PAGE_INDEX:
                    if layer_group_id not in windowed and not doomed:
                        doomed = f"layer group {layer_group_id} has no page for block {block}"
                    continue
                entries.append((block, int(page_index)))
            pages[layer_group_id] = entries
        peer_load = PeerLoad(load.request_id, int(route.donor), int(load.start), int(load.end), pages)
        if doomed:
            peer_load.pages = {}
            peer_load.doomed = doomed
        # Like a store load: what another rank's cache supplies is not written back from here (it was written
        # through where it was computed).
        state.saved_upto = max(state.saved_upto, end)
        state.resume_window = None
        state.peer_tokens = int(load.end) - int(load.start)
        state.peer_donor = int(route.donor)
        return PrefixLoadTransfers(load.reservation_id, True, RequestTransfers(load.request_id), peer=peer_load)

    def _state_for(
        self, request: LlmRequest, tokens: List[int], scope: ReuseScope
    ) -> _RequestState:
        state = self._requests.get(request.request_id)
        if state is None:
            # Looked up before the request is scheduled, so `tokens` is its prompt.
            # The lookup cache may hold this request's chain already (LOOKUP_CACHE_ENV): hash the prompt once.
            chain = self._cached_chain(request.request_id, scope.seed())
            state = _RequestState(
                chain if chain is not None else BlockHashChain(self._tokens_per_block, scope=scope),
                request,
                len(tokens) // self._tokens_per_block,
            )
            state.prompt_len = len(tokens)
            self._requests[request.request_id] = state
        # The lookup runs before the request is scheduled, so the chain has to
        # be ready before any scheduler output exists.
        state.chain.extend(tokens)
        return state

    def _record_pages(self, state: _RequestState, request_data: RequestData) -> None:
        """Append this step's newly allocated page indices, by block ordinal."""
        by_group = request_data.new_block_ids_by_layer_group
        if not by_group:
            # The flat `new_block_ids` the manager also fills does not say
            # which layer group its indices belong to, so it is unusable here.
            return
        for layer_group_id, indices in enumerate(by_group):
            state.pages.setdefault(layer_group_id, []).extend(int(index) for index in indices)

    def _addressable_blocks(self, state: _RequestState) -> int:
        """Block ordinals that are both hashed and backed by a page everywhere."""
        if not state.pages:
            return 0
        return min(len(state.chain.hashes), min(len(indices) for indices in state.pages.values()))

    def _loads_for(self, state: _RequestState, request_data: RequestData) -> RequestTransfers:
        transfers = RequestTransfers(request_data.request_id)
        if state.load_blocks:
            windowed = self._windowed_groups()
            if windowed:
                self._append_window_loads(state, transfers, windowed)
                return transfers
        limit = self._addressable_blocks(state)
        for offset in range(state.load_blocks):
            block = state.load_first_block + offset
            if block >= limit:
                # The runtime allocated fewer pages than it accepted tokens
                # for, so the tail of the offer has nowhere to land. Dropping
                # it here leaves the runtime to recompute it.
                break
            self._append_pages(state, transfers, block)
        return transfers

    def _saves_for(
        self, state: _RequestState, request_data: RequestData, ordinals: Optional[List[int]] = None
    ) -> RequestTransfers:
        """This pass's saves; `ordinals`, when given, receives each page's block ordinal."""
        transfers = RequestTransfers(request_data.request_id)
        windowed = self._windowed_groups()
        if state.bind_at is not None and getattr(self, "_passes", 0) > state.bind_at[1]:
            # G1b-8, both arms: a confirmed prefix load's request computes its first pass now.
            started = getattr(self, "bind_to_start_ms", None)
            if started is None:
                started = self.bind_to_start_ms = deque(maxlen=4096)
            started.append((time.monotonic() - state.bind_at[0]) * 1e3)
            state.bind_at = None
        if getattr(self, "_kv_pool", None) is not None:
            # The request's new end unit and its window snapshot; one without a load binds for the window's write
            # target (it computes from where it starts: its own tail at most that far). The directory retires the end
            # it resumed from itself (I13).
            self._pool_note_unit(
                state, request_data.request_id,
                computed_from=int(getattr(request_data, "computed_position", 0) or 0) // self._tokens_per_block,
            )
        limit = self._addressable_blocks(state)
        if self._prompt_blocks_only:
            limit = min(limit, state.prompt_blocks)
        request = state.request
        chunk_size = getattr(request, "context_chunk_size", None)
        if getattr(request, "is_context_init_state", False) and chunk_size is not None:
            # The cache allocates a little past the chunk (a drafter's extra KV tokens), so a page can exist for a
            # block only the next chunk computes. Save just the blocks this forward completes.
            completed = int(request.context_current_position) + int(chunk_size)
            limit = min(limit, completed // self._tokens_per_block)
        save_window = bool(windowed) and not state.saved_window and self._finishes_prompt(state)
        if self._tail_blocks and windowed and getattr(request, "is_context_init_state", False):
            self._append_tail_pages(state, transfers, windowed, limit, ordinals)
        if save_window and self._window_first:
            self._append_window_pages(state, transfers, windowed, ordinals)
        first = state.saved_upto
        resaving = False
        if self._resave_min_tokens and not state.resaved and self._finishes_prompt(state):
            computed = len(state.tokens) - (state.resume_block or 0) * self._tokens_per_block
            if computed >= self._resave_min_tokens:
                # A long prefill wrote its first blocks minutes ago and never touched them again, so the pool can
                # evict the head of the chain before the conversation's next turn arrives. Listing the whole prompt
                # once more makes `_put` refresh what the pool still holds and rewrite what it evicted, from pages
                # this request still holds.
                first = 0
                state.resaved = True
                resaving = True
        l1x = self._l1x()
        if l1x is not None and l1x.covers(state.chain):
            # L1-exclusive (l1_exclusive.py): the full-attention pages stay in this rank's KV cache, which holds
            # blocks [0, limit) for the request; the worker's pre-saver writes them to the store when they are cold.
            # With the request's page table (its pages are the tree's: the blocks resolve at store time, no lookup)
            # and what its lookup found in the store (never pre-saved; a promoted load's blocks rescued last).
            l1x.hold(
                request_data.request_id,
                state.chain.hashes,
                limit,
                pages=state.pages,
                stored=state.fa_stored,
                promoted=state.promoted,
                first_tokens=state.tokens[: self._tokens_per_block],
            )
        if l1x is not None and l1x.covers(state.chain) and not getattr(l1x, "write_through", False):
            stored = []
            first = limit
        else:
            # A re-save lists stored pages on purpose (it refreshes them), so the dedupe stays out of that pass. (The slot
            # engine's write-through mode keeps this path: only promoted copies are exclusive.)
            stored = self._stored_ranges(state, first, limit) if self._save_dedupe and not resaving else []
        start = first
        for lo, hi in (*stored, (limit, limit)):
            for block in range(start, lo):
                self._append_pages(state, transfers, block, skip=windowed, ordinals=ordinals)
            start = hi
        if stored:
            self._count_skipped(state, stored, windowed)
        state.saved_upto = max(state.saved_upto, limit)
        if save_window:
            if not self._window_first:
                self._append_window_pages(state, transfers, windowed, ordinals)
            state.saved_window = True
            transfers.skipped = state.skipped
            transfers.end_block = self._prompt_end(state)
            if transfers.end_block > 0:
                transfers.end_hash = state.chain.hashes[transfers.end_block - 1]
            gc_end = 0
            if self._endpoint_gc:
                removals, gc_end = self._retire_windows(state, windowed, request_data.request_id)
                self._pending_removals.extend(removals)
            if self._attach_endpoints:
                end = self._prompt_end(state)
                transfers.endpoint = EndpointRef(
                    end, int(state.resume_block or 0), state.chain, self.endpoint_unit_blocks(end), gc_end,
                    lease=self._lease_for(state, request_data.request_id, end),
                )
        return transfers

    def _lease_for(self, state: _RequestState, request_id: int, end: int) -> Optional[Tuple[int, int]]:
        """Gen relay: (lease id, first leasable block) for a context-only request's prompt end, or None.

        The lease id is the request id a generation server knows the request by (the disaggregated request id both
        roles use). Under L1-exclusive the request's full-attention blocks are in this rank's KV cache, not the pool:
        nothing of it is leased.
        """
        if not self._gen_relay or end <= self._lease_floor:
            return None
        request = state.request
        if not getattr(request, "is_context_only_request", False):
            return None
        l1x = self._l1x()
        if l1x is not None and l1x.covers(state.chain):
            if not self._lease_l1x_logged:
                self._lease_l1x_logged = True
                logger.warning(
                    "mooncake-store gen relay: L1-exclusive keeps this request's full-attention blocks out of the "
                    "pool, so it is not leased (the two are alternatives; turn one off)"
                )
            return None
        return int(getattr(request, "py_request_id", request_id)), int(self._lease_floor)

    def _stored_ranges(self, state: _RequestState, first: int, limit: int) -> List[Tuple[int, int]]:
        """Disjoint, ascending block ranges within [first, limit) whose full-attention pages are known to be stored
        (SAVE_DEDUPE_ENV): the leading stored run of a local prefix this request lists again, and what its lookup
        found stored (for a seeded lookup, extended by one probe of the leading stored run past its end).

        The local prefix [first, from) is listed again only when the store offered nothing beyond the local match
        (an offer moves `saved_upto` past it); its full-attention keys are probed once, at the first listing, and only
        the leading stored run is left out, so a chain with an evicted block is written back from that block on.
        """
        if state.fa_stored is None or first >= limit:
            return []
        if not state.fa_end_exact:
            # A seeded lookup: a request that resumes below a lost end recomputes blocks whose full-attention pages
            # may still be stored past the end it reported; their leading stored run is probed once.
            lookup_from, lookup_end = state.fa_stored
            hashes = state.chain.hashes[lookup_end:min(len(state.chain.hashes), state.prompt_blocks)]
            state.fa_stored = (lookup_from, lookup_end + self._require_worker().count_stored_full_attention(hashes))
            state.fa_end_exact = True
        lookup_from, lookup_end = state.fa_stored
        ranges = []
        if first < lookup_from:
            if state.local_stored_end is None:
                hashes = state.chain.hashes[first:lookup_from]
                state.local_stored_end = first + self._require_worker().count_stored_full_attention(hashes)
            ranges.append((first, min(state.local_stored_end, limit)))
        ranges.append((max(first, lookup_from), min(lookup_end, limit)))
        merged: List[Tuple[int, int]] = []
        for lo, hi in ranges:
            if lo >= hi:
                continue
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged

    def _count_skipped(
        self, state: _RequestState, stored: List[Tuple[int, int]], windowed: Tuple[int, ...]
    ) -> None:
        """Count the full-attention pages `stored` left out of this pass (ledger) and log the first such pass."""
        groups = sum(1 for layer_group_id in state.pages if layer_group_id not in windowed)
        pages = groups * sum(hi - lo for lo, hi in stored)
        state.skipped += pages
        if pages and not self._dedupe_logged:
            self._dedupe_logged = True
            logger.info(
                f"mooncake-store save dedupe: request {state.request.request_id} leaves out {pages} full-attention "
                f"pages already stored, blocks {stored} (lookup found [{state.fa_stored[0]}, {state.fa_stored[1]}), "
                f"local prefix stored up to {state.local_stored_end}) (first use; {SAVE_DEDUPE_ENV})"
            )

    # ---- endpoint units (WINDOW_REWIND_TAIL_ENV; the pool evictor's unit) ----

    def _prompt_end(self, state: _RequestState) -> int:
        """The prompt's last whole block (exclusive), as `_append_window_pages` stores it."""
        return min(len(state.tokens) // self._tokens_per_block, len(state.chain.hashes))

    def _unit_from(self, layer_group_id: int, end_block: int, tail_blocks: Optional[int] = None) -> int:
        """First non-sink block of `end_block`'s endpoint unit in a sliding-window group.

        The windows of every resume point p in [end - T, end] (T the tail, 0 when off): [stale_from(end - T), end).
        `tail_blocks` overrides T (a fork snapshot stores no tail).
        """
        worker = self._require_worker()
        lowest = max(0, end_block - (self._tail_blocks if tail_blocks is None else tail_blocks))
        _, stale_from = worker.stale_blocks(layer_group_id, lowest * self._tokens_per_block)
        return max(int(stale_from), int(worker.sink_blocks(layer_group_id)))

    def endpoint_unit_blocks(self, end_block: int, tail_blocks: Optional[int] = None) -> Dict[int, List[int]]:
        """Per sliding-window group, the blocks a prompt end at `end_block` stores: its sinks, its window and (with
        WINDOW_REWIND_TAIL_ENV) the windows of the resume points up to T blocks below it. The one definition of the
        endpoint unit: what the last passes save, what the endpoint GC removes when a later end supersedes it, and
        what the pool evictor keeps or evicts together. `tail_blocks` overrides T (0: a fork snapshot's unit)."""
        worker = self._require_worker()
        units: Dict[int, List[int]] = {}
        for layer_group_id in self._windowed_groups():
            sinks = min(int(worker.sink_blocks(layer_group_id)), end_block)
            unit_from = self._unit_from(layer_group_id, end_block, tail_blocks)
            units[layer_group_id] = [*range(sinks), *range(unit_from, end_block)]
        return units

    def _append_tail_pages(
        self,
        state: _RequestState,
        transfers: RequestTransfers,
        windowed: Tuple[int, ...],
        limit: int,
        ordinals: Optional[List[int]] = None,
    ) -> None:
        """The rewind tail's blocks this pass completes, while the window still holds them (WINDOW_REWIND_TAIL_ENV).

        The tail is [unit_from(E), window_from(E)) per sliding-window group: the window at E itself is saved by the
        prompt's last pass as always (it is held there), the tail below it leaves the device window chunk by chunk.
        A block is handed over in the pass that computes it (or, below the resume point, the first pass that still
        holds it); copy-on-save copies the pass's pages before its commit, so the bytes are this pass's.
        """
        end = min(state.prompt_blocks, len(state.chain.hashes))
        worker = self._require_worker()
        logged = False
        for layer_group_id in windowed:
            indices = state.pages.get(layer_group_id, [])
            tail_from = self._unit_from(layer_group_id, end, getattr(state, "pool_tail", None))  # (the pool: its own)
            _, window_from = worker.stale_blocks(layer_group_id, end * self._tokens_per_block)
            tail_end = min(int(window_from), end)
            start = max(tail_from, state.window_saved_upto.get(layer_group_id, tail_from))
            stop = min(tail_end, limit)
            for block in range(start, stop):
                page_index = indices[block] if block < len(indices) else BAD_PAGE_INDEX
                if page_index == BAD_PAGE_INDEX:
                    continue
                transfers.pages.append(PageTransfer(state.chain.hashes[block], layer_group_id, page_index))
                if ordinals is not None:
                    ordinals.append(block)
                logged = True
            if stop > start:
                state.window_saved_upto[layer_group_id] = stop
        if logged and not self._tail_logged:
            self._tail_logged = True
            logger.info(
                f"mooncake-store window rewind tail saved: request {state.request.request_id}, end block {end}, "
                f"tail blocks from {min(self._unit_from(g, end) for g in windowed)} "
                f"({WINDOW_REWIND_TAIL_ENV})"
            )

    def _retire_windows(
        self, state: _RequestState, windowed: Tuple[int, ...], request_id: Optional[int] = None
    ) -> Tuple[List[PageRemoval], int]:
        """The superseded-window removals this prompt end queues now, and the end block they belong to (0: none):
        the window this request resumed from (`_superseded_window`)."""
        if getattr(self, "_kv_pool", None) is not None:
            # The directory deletes the old end unit once the new one's FA and window all landed (I13).
            return [], 0
        removals = self._superseded_window(state, windowed, request_id)
        if removals and self._gc_exact and not self._resume_unit_whole(state, windowed):
            return [], 0
        return removals, (int(state.resume_block or 0) if removals else 0)

    def _resume_unit_whole(self, state: _RequestState, windowed: Tuple[int, ...]) -> bool:
        """ENDPOINT_GC_EXACT_ENV: whether the store holds every window page of the resume point's endpoint unit
        [unit_from(g, p), p), i.e. p is a whole stored prompt end whose window this request now supersedes.

        Where the store hit the request resumed from covers p (its first block < p <= its end), that lookup's stored
        run decides: reaching unit_from(p) means whole; stopping above it means a gap (p is a point in another end's
        rewind tail, or the run was cut where the lookup stopped probing): not whole, nothing removed. A run that
        stops exactly at the lookup's first block says nothing below it (those blocks were on device), so that part is
        probed. Without a covering hit (a local-cache resume) the unit is probed. One existence call for all groups;
        a failed probe keeps the window."""
        resume = int(state.resume_block or 0)
        hit = state.resume_window
        stats = self.gc_exact_stats
        to_probe: Dict[int, List[int]] = {}
        verdict: Optional[bool] = None
        for layer_group_id in windowed:
            unit_from = self._unit_from(layer_group_id, resume)
            if unit_from >= resume:
                continue
            present_from = None
            if hit is not None and hit[0] < resume <= hit[1]:
                present_from = hit[2].get(layer_group_id)
            if present_from is None:
                to_probe[layer_group_id] = list(range(unit_from, resume))
            elif present_from <= unit_from:
                continue
            elif present_from == hit[0]:
                to_probe[layer_group_id] = list(range(unit_from, present_from))
            else:
                verdict = False
                stats["kept_lookup"] += 1
                self._gc_exact_kept(state, resume, f"layer group {layer_group_id}'s stored run starts at block "
                                    f"{present_from}, above the unit's {unit_from} (the lookup's)")
                break
        if verdict is None and not to_probe:
            verdict = True
            stats["retired_lookup"] += 1
        elif verdict is None:
            stats["probes"] += 1
            started = time.perf_counter()
            stored = self._require_worker().window_blocks_stored(state.chain.hashes, to_probe)
            self._gc_exact_probe_s += time.perf_counter() - started
            if stored is None:
                verdict = False
                stats["kept_probe_failed"] += 1
            else:
                missing = {g: [b for b in blocks if b not in stored.get(g, ())] for g, blocks in to_probe.items()}
                missing = {g: blocks for g, blocks in missing.items() if blocks}
                verdict = not missing
                stats["retired_probe" if verdict else "kept_probe"] += 1
                if missing:
                    g, blocks = next(iter(missing.items()))
                    self._gc_exact_kept(state, resume, f"layer group {g} misses {len(blocks)} of the probed window "
                                        f"pages from block {blocks[0]} (probe)")
        self._maybe_report_gc_exact()
        return verdict

    def _gc_exact_kept(self, state: _RequestState, resume: int, why: str) -> None:
        """The first window kept by the exact-end check, logged once (engagement)."""
        if self._gc_exact_kept_logged:
            return
        self._gc_exact_kept_logged = True
        logger.info(
            f"mooncake-store endpoint GC exact-end check: request {state.request.request_id} resumed at block {resume}, "
            f"which is no whole stored prompt end ({why}): its window is kept, nothing removed, gc_end 0 (first use; "
            f"per-minute counts follow)"
        )

    def _maybe_report_gc_exact(self) -> None:
        """Once per LOOKUP_REPORT_INTERVAL_S with decisions: the exact-end check's counts since the last report."""
        now = time.monotonic()
        elapsed = now - self._gc_exact_reported
        if elapsed < LOOKUP_REPORT_INTERVAL_S:
            return
        counts = dict(self.gc_exact_stats)
        d = {key: counts[key] - self._gc_exact_reported_counts.get(key, 0) for key in _GC_EXACT_KEYS}
        self._gc_exact_reported, self._gc_exact_reported_counts = now, counts
        probe_ms, self._gc_exact_probe_s = self._gc_exact_probe_s * 1e3, 0.0
        logger.info(
            f"mooncake-store endpoint GC exact-end check, last {elapsed:.0f}s: retired {d['retired_lookup']} "
            f"(lookup) + {d['retired_probe']} (probe); kept {d['kept_lookup']} (lookup gap) + {d['kept_probe']} "
            f"(probe gap) + {d['kept_probe_failed']} (probe failed); probes {d['probes']}, {probe_ms:.0f} ms "
            f"({probe_ms / max(1, d['probes']):.1f} ms each); in all retired "
            f"{counts['retired_lookup'] + counts['retired_probe']}, kept "
            f"{counts['kept_lookup'] + counts['kept_probe'] + counts['kept_probe_failed']}"
        )

    def _superseded_window(
        self, state: _RequestState, windowed: Tuple[int, ...], request_id: Optional[int] = None
    ) -> List[PageRemoval]:
        """Window pages of the prompt end this request resumed from that its new end no longer reads.

        The request resumed at block `resume_block` (local cache plus store) and
        has just handed over the window its own prompt ends with. The window
        that resumption read, [resume - W, resume), minus the sinks and minus
        what the new window keeps, is a superseded endpoint: nothing later in
        this conversation reads it, so it only occupies the pool. Another
        conversation resuming at exactly that end would lose a pool hit, never
        correctness (a missing window page makes the lookup fall back).
        """
        resume = state.resume_block or 0
        if resume <= 0 or getattr(self, "_kv_pool", None) is not None:
            return []
        prompt_end = self._prompt_end(state)
        removals: List[PageRemoval] = []
        for layer_group_id in windowed:
            # unit(resume) - unit(prompt_end) - sinks: the old end's window (and tail, WINDOW_REWIND_TAIL_ENV) that
            # the new end's unit does not keep. With the tail off this is [stale_from(resume), resume) below the new
            # window, as before.
            old_from = self._unit_from(layer_group_id, resume)
            new_from = self._unit_from(layer_group_id, prompt_end)
            for block in range(old_from, min(resume, prompt_end)):
                if block >= new_from:
                    # Still in the new endpoint's unit.
                    continue
                removals.append(PageRemoval(state.chain.hashes[block], layer_group_id, request_id))
        return removals

    def _append_pages(
        self,
        state: _RequestState,
        transfers: RequestTransfers,
        block: int,
        skip: Tuple[int, ...] = (),
        ordinals: Optional[List[int]] = None,
    ) -> None:
        """Add one block's page from every layer group but `skip`, or none of them."""
        block_hash = state.chain.hashes[block]
        pages: List[PageTransfer] = []
        for layer_group_id, indices in state.pages.items():
            if layer_group_id in skip:
                continue
            page_index = indices[block]
            if page_index == BAD_PAGE_INDEX:
                # A sliding window dropped the block in this group, and a
                # partial block is not a usable cache entry.
                return
            pages.append(PageTransfer(block_hash, layer_group_id, page_index))
        transfers.pages.extend(pages)
        if ordinals is not None:
            ordinals.extend([block] * len(pages))

    @staticmethod
    def _finishes_prompt(state: _RequestState) -> bool:
        """Whether this iteration computes the last chunk of the request's prompt."""
        request = state.request
        return bool(request.is_context_init_state and request.is_last_context_chunk)

    def _append_window_pages(
        self,
        state: _RequestState,
        transfers: RequestTransfers,
        windowed: Tuple[int, ...],
        ordinals: Optional[List[int]] = None,
        end_block: Optional[int] = None,
    ) -> None:
        """Add the window pages a later turn resumes from: the ones this prompt ends with.

        Only the blocks the window still reads at the prompt's end. The commit
        that closes the last chunk releases every block below that window in
        the same iteration, before the save thread copies anything, so a page
        further back (the rewind margin) may already hold another request's KV.
        A lookup therefore resumes exactly at a stored prompt end, or through
        the fallback at an earlier one.

        `end_block` lists the window at that block instead of the prompt's end
        (a fork snapshot, fork_snapshot.py): the very blocks a prompt ending
        there would list, from a pass that holds the window at that end.
        """
        worker = self._require_worker()
        tokens_per_block = self._tokens_per_block
        chunk_start = int(state.request.context_current_position)
        prompt_end = min(len(state.tokens) // tokens_per_block, len(state.chain.hashes))
        if end_block is not None:
            prompt_end = min(int(end_block), prompt_end)
        earliest_resume = prompt_end * tokens_per_block
        for layer_group_id in windowed:
            indices = state.pages.get(layer_group_id, [])
            sinks = worker.sink_blocks(layer_group_id)
            _, needed_from = worker.stale_blocks(layer_group_id, earliest_resume)
            _, held_from = worker.stale_blocks(layer_group_id, chunk_start)
            first = max(needed_from, held_from, sinks)
            for block in (*range(min(sinks, prompt_end)), *range(first, prompt_end)):
                page_index = indices[block] if block < len(indices) else BAD_PAGE_INDEX
                if page_index == BAD_PAGE_INDEX:
                    continue
                transfers.pages.append(
                    PageTransfer(state.chain.hashes[block], layer_group_id, page_index)
                )
                if ordinals is not None:
                    ordinals.append(block)

    def _append_window_loads(
        self, state: _RequestState, transfers: RequestTransfers, windowed: Tuple[int, ...]
    ) -> None:
        """Loads for a layout with sliding windows, up to where the runtime resumes.

        The runtime may honour less of the offer than was made. It resumes at
        this chunk's start and gives a window group pages only for the blocks
        it reads from there, so those are what is loaded, with every honoured
        full-attention block. A window block the lookup did not find stored
        means the replay would read a page nothing wrote, which is refused.
        """
        worker = self._require_worker()
        resume = int(state.request.context_current_position) // self._tokens_per_block
        end = min(state.load_first_block + state.load_blocks, resume)
        end = min(end, self._addressable_blocks(state))
        for layer_group_id, indices in state.pages.items():
            is_window = layer_group_id in windowed
            # Sinks sit below the window's tail and every lookup requires them.
            sinks = worker.sink_blocks(layer_group_id) if is_window else 0
            present_from = state.window_present_from.get(layer_group_id, end)
            for block in range(state.load_first_block, end):
                page_index = indices[block]
                if page_index == BAD_PAGE_INDEX and is_window:
                    # The window has passed this block, so nothing reads it.
                    continue
                if page_index == BAD_PAGE_INDEX or (is_window and sinks <= block < present_from):
                    raise RuntimeError(
                        f"mooncake-store: request {transfers.request_id} resumes at "
                        f"block {resume} of the {state.load_first_block + state.load_blocks} "
                        f"offered, and layer group {layer_group_id} would read block "
                        f"{block}, which the store was not found to hold. Loading the "
                        "rest would leave that page unwritten."
                    )
                transfers.pages.append(
                    PageTransfer(state.chain.hashes[block], layer_group_id, page_index)
                )
