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
"""Fork snapshots: a request stores its sliding window where its prompt leaves the stored chain.

TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT=1 (fix R of analysis_kv_reuse/window_miss_fa_partial/REPORT.txt).

A sliding-window group's pages are stored only at prompt ends (scheduler.py, module docstring), and a lookup resumes
only where a window is stored. A request whose full-attention match ends at a block P where no prompt end sits -- a
subagent forking from its siblings' shared system/tool prefix, a flat subagent forking from its parent's context, an
edited history -- finds no window there; the lookup then offers nothing (outcome window_miss) and the whole prompt is
computed again. So does every later request forking at P.

With this on, the first such request stores the window at P itself, in the first pass that runs after every token below
P is computed and still holds the window at P: the pass whose chunk crosses P (chunk start <= P < chunk end, in
tokens), which is the pass starting at P when P falls on a chunk boundary -- so a layer whose KV at a position also
reads the token after it (a drafter's shifted input) has the page of block P - 1 complete as well. It lists
the very pages a prompt ending at P lists at its last chunk -- `MooncakeStoreConnectorScheduler._append_window_pages`
with `end_block=P`: per sliding-window group the sinks and [stale_from(P), P), keyed by the request's own hash chain,
whose first P hashes are those of any prompt with the same first P blocks -- as one more save entry of that pass. A
later request forking at P then finds a complete window at P through the lookup as it is and resumes there.

* Bytes: copy-on-save is required (as for the rewind tail). The pass's pages, the snapshot's with them, are copied in
  its `wait_for_save`, before its commit releases a block the window passed, so the pages below the chunk start that
  the window at P still reads are this pass's. They are addressed with the page indices the pass runs on, and a page
  the request does not hold (masked) makes the snapshot skip ("unheld") rather than list a partial window. The entry
  goes last in the pass, so a ring too full for the pass cuts the snapshot before any prompt's pages; a page the
  request's own entry lists in the same pass (its prompt end's window or rewind tail just above P) is left out of it,
  so one put never names a key twice.
* No rewind tail: the snapshot serves resumes at exactly P, so its endpoint unit is the window alone
  (`endpoint_unit_blocks(P, tail_blocks=0)`, commit page P - 1). With the exact-end endpoint GC and the rewind tail on,
  a request resumed from it does not find [unit_from(P), P) whole when it saves its own end, so the snapshot is kept
  (`_resume_unit_whole`: kept_lookup / kept_probe); without either, the GC removes it after its first use (warned at
  start).
* Evictor: the entry carries the unit as `RequestTransfers.branch` (fork=True, gc_end 0); the worker publishes it once
  that save item is done. The evictor indexes it like a prompt end -- least recently used, re-aged by every later end
  saved on a path through P, its full-attention prefix kept while it is retained -- except that it is never demoted
  as a small unit.

A request takes one when (decided at its first scheduled chunk) its lookup's outcome is window_miss, rewound or
recovered (the full-attention hit ends at P past any stored window), P is at least MIN_TOKENS deep and at least
MIN_GAIN tokens above where the request resumed, and P lies below the request's own prompt end and rewind tail (an end
at or just above P stores the window at P anyway); and when, in the pass that computes P, every window page is held,
no other request on this rank listed the same snapshot in the last 60 s (a sibling forking at P in the same pass), the
store does not hold that whole window already (SKIP_EXISTING, one existence probe), and fewer than PER_MIN snapshots
were listed on this rank in the last 60 s. A per-minute INFO line counts what happened, and with the pool
ledger on each snapshot logs a "ledger fork" line (end_block / end_hash as on the save line, so a later request's
resume_hash joins it). Default off: nothing here is built and no save changes.
"""

import os
import time
from collections import OrderedDict, deque
from typing import TYPE_CHECKING, Deque, Dict, List, NamedTuple, Optional, Tuple

from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.logger import logger

from .metadata import EndpointRef, RequestTransfers

if TYPE_CHECKING:
    from .scheduler import MooncakeStoreConnectorScheduler

__all__ = [
    "FORK_SNAPSHOT_ENV",
    "ForkPlan",
    "ForkSnapshots",
]

#: Set to 1 to store the window at a request's fork point (this module). Default off.
FORK_SNAPSHOT_ENV = "TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT"
#: Shallowest fork point that takes a snapshot, in tokens. 16384 by default: a snapshot costs its window's pool bytes
#: for as long as it is retained whatever its depth, while a hit saves at most P tokens. In run 1972120 (8192)
#: snapshots at 8-16 k saved 8.5 k tokens each against ~13 k of pool cost; every deeper bucket 20-90 k (net positive).
FORK_SNAPSHOT_MIN_TOKENS_ENV = "TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT_MIN_TOKENS"
DEFAULT_FORK_SNAPSHOT_MIN_TOKENS = 16384
#: Fewest tokens between where the request resumed and its fork point (what a later fork at P recomputes without the
#: snapshot when it resumes where this request did, e.g. a rewound hit); at least one.
FORK_SNAPSHOT_MIN_GAIN_ENV = "TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT_MIN_GAIN_TOKENS"
DEFAULT_FORK_SNAPSHOT_MIN_GAIN = 640
#: Most snapshots listed per rank in any 60 s (0: no limit).
FORK_SNAPSHOT_PER_MIN_ENV = "TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT_PER_MIN"
DEFAULT_FORK_SNAPSHOT_PER_MIN = 30
#: 1 (default) to skip a snapshot whose every window page the store already holds (one existence probe).
FORK_SNAPSHOT_SKIP_EXISTING_ENV = "TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT_SKIP_EXISTING"

#: Lookup outcomes (worker `_LookupStats.OUTCOMES`) whose full-attention hit ends past every stored window.
TRIGGER_OUTCOMES = frozenset(("window_miss", "rewound", "recovered"))
RATE_WINDOW_S = 60.0
#: A snapshot this rank listed less than this long ago is not listed again (its put may still be in flight).
RECENT_S = 60.0
REPORT_INTERVAL_S = 60.0
#: Snapshot ends this rank listed, remembered for the hit count (oldest forgotten first).
REMEMBERED_ENDS = 4096

PENDING = "pending"
LISTED = "listed"
#: Why a planned or eligible snapshot was not taken, in report order.
SKIP_REASONS = ("existing", "rate_limited", "unheld", "missed", "shallow", "no_gain", "covered")
_STAT_KEYS = ("eligible", "listed", "pages", "bytes", "hits", "hit_tokens", *SKIP_REASONS)


class ForkPlan(NamedTuple):
    """A request's snapshot plan: the block P its window is stored at (0: none), and where that stands.

    status: "none" (the lookup gives no fork point), PENDING (waiting for the pass that computes P), LISTED, or one of
    SKIP_REASONS. Immutable: `_RequestState.fork` holds one, and the save progress a vetoed pass restores carries it.
    """

    point: int
    status: str


_NO_PLAN = ForkPlan(0, "none")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


class ForkSnapshots:
    """The leader side of fork snapshots: one per `MooncakeStoreConnectorScheduler`, i.e. per rank under attention DP.

    Reads the scheduler's settings and calls two of its listing helpers (`_append_window_pages`,
    `endpoint_unit_blocks`), so a snapshot is listed by the code that lists a prompt end.
    """

    def __init__(
        self,
        scheduler: "MooncakeStoreConnectorScheduler",
        *,
        min_tokens: int = DEFAULT_FORK_SNAPSHOT_MIN_TOKENS,
        min_gain_tokens: int = DEFAULT_FORK_SNAPSHOT_MIN_GAIN,
        per_minute: int = DEFAULT_FORK_SNAPSHOT_PER_MIN,
        skip_existing: bool = True,
        clock=time.monotonic,
    ):
        self._scheduler = scheduler
        self._tokens_per_block = int(scheduler._tokens_per_block)
        self.min_tokens = max(0, int(min_tokens))
        self.min_gain_tokens = max(1, int(min_gain_tokens))
        self.per_minute = max(0, int(per_minute))
        self.skip_existing = bool(skip_existing)
        self._clock = clock
        #: When this rank listed its snapshots of the last RATE_WINDOW_S (rate limit).
        self._listed_at: Deque[float] = deque()
        #: Chain hash of each listed snapshot's last block (the end's identity) -> when and by which request it was
        #: listed: the hit count, and another request's repeat of a recent one is skipped.
        self._ends: "OrderedDict[bytes, Tuple[float, int]]" = OrderedDict()
        self.stats: Dict[str, int] = {key: 0 for key in _STAT_KEYS}
        self._reported = dict(self.stats)
        self._reported_at = clock()
        self._engaged = False

    @classmethod
    def from_env(cls, scheduler: "MooncakeStoreConnectorScheduler") -> Optional["ForkSnapshots"]:
        """The snapshots FORK_SNAPSHOT_ENV asks for, or None (off, or refused without copy-on-save)."""
        if os.environ.get(FORK_SNAPSHOT_ENV, "0") != "1":
            return None
        if not scheduler._copy_on_save:
            logger.warning(
                f"mooncake-store: {FORK_SNAPSHOT_ENV}=1 ignored: a fork snapshot lists window pages the request's "
                "commit releases in the same pass, which is correct only under copy-on-save "
                "(TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE=1)"
            )
            return None
        snapshots = cls(
            scheduler,
            min_tokens=_env_int(FORK_SNAPSHOT_MIN_TOKENS_ENV, DEFAULT_FORK_SNAPSHOT_MIN_TOKENS),
            min_gain_tokens=_env_int(FORK_SNAPSHOT_MIN_GAIN_ENV, DEFAULT_FORK_SNAPSHOT_MIN_GAIN),
            per_minute=_env_int(FORK_SNAPSHOT_PER_MIN_ENV, DEFAULT_FORK_SNAPSHOT_PER_MIN),
            skip_existing=os.environ.get(FORK_SNAPSHOT_SKIP_EXISTING_ENV, "1") != "0",
        )
        if scheduler._endpoint_gc and not (scheduler._gc_exact and scheduler._tail_blocks > 0):
            logger.warning(
                "mooncake-store fork snapshots: the endpoint GC removes a snapshot's window once the first request "
                "resumed from it saves its own end (a snapshot stores no rewind tail, so it reads as a whole prompt "
                "end only when the tail is off or the exact-end check is off); set "
                "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC_EXACT=1 and TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL=1 for "
                "snapshots that outlive their first use"
            )
        existing = (
            "skipped when the store holds that window"
            if snapshots.skip_existing
            else "taken without probing the store"
        )
        logger.info(
            f"mooncake-store fork snapshots on ({FORK_SNAPSHOT_ENV}=1): a request whose lookup misses the window at "
            f"its full-attention end P stores the window at P in the pass that computes P; P >= "
            f"{snapshots.min_tokens} tokens and >= {snapshots.min_gain_tokens} above its resume, at most "
            f"{snapshots.per_minute or 'unlimited'} per minute on this rank, {existing}; evictor unit "
            f"{'attached' if scheduler._attach_endpoints else 'not attached (no evictor)'}"
        )
        return snapshots

    # ---- per pass ----

    def list_for(self, state, own: Optional[RequestTransfers] = None) -> Optional[RequestTransfers]:
        """The snapshot entry this pass saves for `state`'s request, or None.

        Called once per pass for each request the pass lists for saving, after that request's own saves `own` (whose
        progress, `state.fork` with it, a vetoed pass restores). A page `own` lists already -- the prompt end's window
        or rewind tail when P lies just below them -- is left out of the entry, so one put never carries a key twice;
        it is stored all the same, and a ring cut that reaches it cuts the snapshot entry (listed after) too.
        """
        plan = state.fork
        if plan is None:
            plan = state.fork = self._decide(state)
        if plan.status != PENDING:
            return None
        request = state.request
        point = plan.point
        point_tokens = point * self._tokens_per_block
        chunk_size = getattr(request, "context_chunk_size", None)
        if not getattr(request, "is_context_init_state", False) or chunk_size is None:
            return self._skip(state, "missed")
        chunk_start = int(request.context_current_position)
        if point_tokens >= chunk_start + int(chunk_size):
            return None  # P is past this chunk, or at its end: a later pass (at the latest the one starting at P)
        if point_tokens < chunk_start:
            return self._skip(state, "missed")
        # chunk start <= P < chunk end: every token below P is computed once this pass runs, and the pass holds every
        # window page at P, since it holds the window from its chunk start on and stale_from(start) <= stale_from(P).
        scheduler = self._scheduler
        transfers = RequestTransfers(request.request_id, fork=True)
        ordinals: List[int] = []
        scheduler._append_window_pages(
            state, transfers, scheduler._windowed_groups(), ordinals, end_block=point
        )
        unit = scheduler.endpoint_unit_blocks(point, tail_blocks=0)
        listed: Dict[int, List[int]] = {layer_group_id: [] for layer_group_id in unit}
        for page, block in zip(transfers.pages, ordinals):
            listed.setdefault(page.layer_group_id, []).append(block)
        if not transfers.pages or listed != unit:
            # A window page the request does not hold (masked): a partial window serves no lookup.
            return self._skip(state, "unheld")
        now = self._clock()
        end_hash = state.chain.hashes[point - 1]
        recent = self._ends.get(end_hash)
        if recent is not None and now - recent[0] < RECENT_S and recent[1] != request.request_id:
            # Another request on this rank listed the same end moments ago (a sibling forking at P in this pass, or
            # one whose put may still be in flight, which a probe does not see). The same request lists it again
            # only when the pass that listed it was vetoed.
            return self._skip(state, "existing")
        if not self._rate_ok(now):
            return self._skip(state, "rate_limited")
        if self.skip_existing and self._stored(state, unit):
            return self._skip(state, "existing")
        self._listed_at.append(now)
        if own is not None and own.pages:
            keys = {(page.layer_group_id, page.block_hash) for page in own.pages}
            transfers.pages = [
                page
                for page in transfers.pages
                if (page.layer_group_id, page.block_hash) not in keys
            ]
        if scheduler._attach_endpoints:
            transfers.branch = EndpointRef(
                point, int(state.resume_block or 0), state.chain, unit, 0, fork=True
            )
        state.fork = plan._replace(status=LISTED)
        self._remember(end_hash, now, request.request_id)
        nbytes = self._page_bytes(transfers)
        stats = self.stats
        stats["listed"] += 1
        stats["pages"] += len(transfers.pages)
        stats["bytes"] += nbytes
        self._log_listed(state, point, len(transfers.pages), nbytes)
        self._maybe_report()
        return transfers

    # ---- internals ----

    def _decide(self, state) -> ForkPlan:
        """The request's plan, at its first scheduled chunk (its lookup and resume point are known by then)."""
        tokens_per_block = self._tokens_per_block
        resume = max(0, int(state.resume_tokens or 0))
        self._count_hit(state, resume)
        found = state.found
        if found is None or found.outcome not in TRIGGER_OUTCOMES or found.fa_end <= 0:
            plan = _NO_PLAN
        else:
            point = int(found.fa_end)
            self.stats["eligible"] += 1
            end = min(int(state.prompt_blocks), len(state.chain.hashes))
            if point * tokens_per_block < self.min_tokens:
                plan = ForkPlan(point, "shallow")
            elif point * tokens_per_block - resume < self.min_gain_tokens:
                plan = ForkPlan(point, "no_gain")
            elif point + self._scheduler._tail_blocks >= end:
                # The prompt's own end (with its rewind tail) stores the window at P.
                plan = ForkPlan(point, "covered")
            else:
                plan = ForkPlan(point, PENDING)
            if plan.status != PENDING:
                self.stats[plan.status] += 1
        self._maybe_report()
        return plan

    def _skip(self, state, reason: str) -> None:
        state.fork = state.fork._replace(status=reason)
        self.stats[reason] += 1
        self._maybe_report()
        return None

    def _rate_ok(self, now: float) -> bool:
        if not self.per_minute:
            return True
        listed_at = self._listed_at
        while listed_at and now - listed_at[0] >= RATE_WINDOW_S:
            listed_at.popleft()
        return len(listed_at) < self.per_minute

    def _stored(self, state, unit: Dict[int, List[int]]) -> bool:
        """Whether the store holds every page of the snapshot already (a failed probe says no: the put checks too)."""
        stored = self._scheduler._require_worker().window_blocks_stored(state.chain.hashes, unit)
        if stored is None:
            return False
        return all(
            set(blocks) <= stored.get(layer_group_id, set())
            for layer_group_id, blocks in unit.items()
        )

    def _remember(self, end_hash: bytes, now: float, request_id: int) -> None:
        ends = self._ends
        ends[end_hash] = (now, request_id)
        ends.move_to_end(end_hash)
        while len(ends) > REMEMBERED_ENDS:
            ends.popitem(last=False)

    def _count_hit(self, state, resume: int) -> None:
        """A request whose store hit ends at a snapshot this rank listed (other ranks' snapshots: the ledger join)."""
        if not self._ends:
            return
        block = resume // self._tokens_per_block
        hashes = state.chain.hashes
        if (
            0 < block <= len(hashes)
            and resume > int(state.local_tokens)
            and hashes[block - 1] in self._ends
        ):
            self.stats["hits"] += 1
            self.stats["hit_tokens"] += resume - int(state.local_tokens)

    def _page_bytes(self, transfers: RequestTransfers) -> int:
        namespaces = getattr(self._scheduler._require_worker(), "_namespaces", None) or {}
        return sum(
            int(getattr(namespaces.get(page.layer_group_id), "bytes_per_page", 0) or 0)
            for page in transfers.pages
        )

    def _log_listed(self, state, point: int, pages: int, nbytes: int) -> None:
        request_id = state.request.request_id
        end_hash = state.chain.hashes[point - 1].hex()[:12]
        if not self._engaged:
            self._engaged = True
            logger.info(
                f"mooncake-store fork snapshot: request {request_id} stores the window at block {point} "
                f"({point * self._tokens_per_block} tokens, {pages} pages) where its lookup "
                f"({state.found.outcome}) found none (first use; per-minute counts follow)"
            )
        if self._scheduler._ledger:
            logger.info(
                f"mooncake-store ledger fork: rank={mpi_rank()} req={request_id} end_block={point} end_hash={end_hash} "
                f"isl={state.prompt_len} resume={state.resume_tokens} reason={state.found.outcome} window={pages} "
                f"bytes={nbytes} t={time.time():.3f}"
            )

    def _maybe_report(self) -> None:
        """Once per REPORT_INTERVAL_S with anything new: the counts since the last line, and totals."""
        now = self._clock()
        elapsed = now - self._reported_at
        if elapsed < REPORT_INTERVAL_S:
            return
        counts = dict(self.stats)
        d = {key: counts[key] - self._reported.get(key, 0) for key in counts}
        self._reported, self._reported_at = counts, now
        if not any(d.values()):
            return
        gib = float(1 << 30)
        logger.info(
            f"mooncake-store fork snapshots, last {elapsed:.0f}s: listed {d['listed']} ({d['pages']} pages, "
            f"{d['bytes'] / gib:.2f} GiB) of {d['eligible']} window misses; skipped: existing {d['existing']}, "
            f"rate-limited {d['rate_limited']}, unheld {d['unheld']}, missed {d['missed']}, shallow {d['shallow']}, "
            f"no gain {d['no_gain']}, covered {d['covered']}; hits on this rank's snapshots {d['hits']} "
            f"({d['hit_tokens']} tokens); in all listed {counts['listed']} ({counts['bytes'] / gib:.2f} GiB), "
            f"existing {counts['existing']}, rate-limited {counts['rate_limited']}, hits {counts['hits']}"
        )
