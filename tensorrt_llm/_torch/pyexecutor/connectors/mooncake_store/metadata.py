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
"""The per-iteration work list the scheduler hands the workers.

Instances are broadcast from rank 0 to every worker, so these carry only plain
data: a page's identity (its block hash) and where that page currently lives on
this rank (a layer group and a page slot index). Deliberately no store keys:
each worker prefixes its own rank namespace, so one broadcast serves all shards.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = [
    "EndpointRef",
    "MooncakeStoreMetadata",
    "PageRemoval",
    "PageTransfer",
    "PrefixLoadTransfers",
    "RequestTransfers",
]


@dataclass
class PageTransfer:
    """One page of one layer group, to move in either direction."""

    #: Content identity from `BlockHashChain`; names the key, not the location.
    block_hash: bytes
    layer_group_id: int
    #: Page slot index within `layer_group_id`, as reported by
    #: `RequestData.new_block_ids_by_layer_group`.
    page_index: int


@dataclass
class PageRemoval:
    """A stored sliding-window page a conversation no longer resumes from.

    Superseded endpoint window (DEP_MOONCAKE_DESIGN 2.7): removed from the pool
    once its lease has lapsed, by the worker's endpoint GC (best effort).
    """

    block_hash: bytes
    layer_group_id: int
    #: The request whose new prompt end supersedes this page. Under copy-on-save the worker removes the page only when
    #: that request's pass stored every page it listed (the new end landed); None: not attributed, the pass decides.
    request_id: Optional[int] = None


@dataclass
class EndpointRef:
    """A prompt end whose window (and, under the rewind-tail knob, its tail) this request's last pass saved.

    For the pool evictor (TRTLLM_MOONCAKE_STORE_EVICTOR): the request's hash chain by reference (append-only; slice
    [0, end_block) when used, never copy it on the executor thread), the block the request resumed from, and the
    endpoint unit's sliding-window blocks per layer group (`MooncakeStoreConnectorScheduler.endpoint_unit_blocks`).
    """

    end_block: int
    resume_block: int
    chain: object
    unit_blocks: Dict[int, List[int]]
    #: The end whose superseded window the endpoint GC queued with this save (0: none), so the evictor drops it from its
    #: index (the end the request resumed from).
    gc_end: int = 0
    #: A fork snapshot (fork_snapshot.py): the window at a point inside the request's prompt, not at its end. The
    #: evictor does not demote it as a small unit.
    fork: bool = False
    #: Gen relay (gen_relay.py): (disaggregated request id, first leasable block) of a context-only request whose prompt
    #: KV a generation server holds while it decodes; None: no lease.
    lease: Optional[Tuple[int, int]] = None


@dataclass
class RequestTransfers:
    """Pages belonging to one request, kept together for save bookkeeping.

    The worker owes `get_finished` an answer per request, so a save's owner has
    to survive the trip from scheduler to worker.
    """

    request_id: int
    pages: List[PageTransfer] = field(default_factory=list)
    #: The prompt end this pass's window save completes, for the pool evictor (set only with it configured).
    endpoint: Optional[EndpointRef] = None
    #: On the pass that saves the request's prompt-end window: that end (exclusive block ordinal) and its block hash,
    #: for the pool ledger's save line. None on every other pass.
    end_block: Optional[int] = None
    end_hash: bytes = b""
    #: On the same pass: full-attention pages the save dedupe left out over all the request's passes (stored already).
    skipped: int = 0
    #: A fork snapshot's endpoint (fork_snapshot.py), set only on the entry that carries the snapshot's pages and only
    #: with the pool evictor configured; published once this entry's save item is done.
    branch: Optional[EndpointRef] = None
    #: True on the entry that carries a fork snapshot's pages (fork_snapshot.py), whether or not the pool evictor is
    #: configured: the worker scans those pages for non-finite bytes before it stores them (NONFINITE_SCAN_ENV).
    fork: bool = False


@dataclass
class PrefixLoadTransfers:
    """The pages of one confirmed prefix reservation.

    Reported back through `get_finished_prefix_loads` once they are on the
    device. An asynchronous one is moved off the executor thread while its
    request waits outside the batch.
    """

    reservation_id: int
    is_async: bool
    transfers: RequestTransfers
    #: A load from another rank of this worker over NVLink instead of the store (`l1_peer.protocol.PeerLoad`,
    #: TRTLLM_KV_L1_PEER); `transfers` is then empty. None for every store load.
    peer: Optional[object] = None
    #: The landing-gate ticket (`connectors.landing_gate.LoadTicket`) of a load whose pass computes over it while it is
    #: in flight: the loader claims it before its first copy and reports it landed or failed. None for a parked load.
    landing: Optional[object] = None


@dataclass
class MooncakeStoreMetadata:
    """Loads to perform before the next forward pass, saves to start after it."""

    loads: List[RequestTransfers] = field(default_factory=list)
    saves: List[RequestTransfers] = field(default_factory=list)
    prefix_loads: List[PrefixLoadTransfers] = field(default_factory=list)
    #: Superseded window pages for the endpoint GC (empty unless it is on).
    window_removals: List[PageRemoval] = field(default_factory=list)

    def __bool__(self) -> bool:
        """Whether there is any work at all this iteration."""
        return bool(self.loads or self.saves or self.prefix_loads or self.window_removals)
