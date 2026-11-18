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
"""The rank's full-attention KV cache LRU as Python can see it (L1/L2 exclusivity, l1_exclusive.py).

KVCacheManagerV2 (KVCM) keeps its eviction order private (evictionController.h): per pool group, priority-sorted LRU
lists of committed pages that nobody holds. This module rebuilds the part the pre-saver needs from three signals:

* KVCM's native streaming event sink on one full-attention life cycle (`StreamingEventSink`): a block is *stored* when
  its page is committed to the radix tree, *removed* when the block leaves the tree (`NodeBase::detachNext`). Dropping a
  full-attention page removes its block and every descendant (`Block::clearStaleBlocksAfterPageUnlink` ->
  `removeSubtree`), and the sink reports each of them, leaves first.
* Holds, from the connector's scheduler: a running request holds blocks [0, n) of its prompt; KVCM holds or locks
  those pages, which takes them out of the eviction queue.
* Releases, from the scheduler when a request ends: KVCM drops a request's last block first
  (`KvCache::_clearBlocks`), and a page whose last holder goes is pushed at the most-recent end
  (`PageHolder::~PageHolder` -> `LRUEvictionPolicy::push`), so a released chain lands with block 0 most recent and its
  deepest block least recent.

Priorities: every full-attention page has the same priority, 35 (`kPriorityDefault`, common.h; and 35 for every
full-attention page under the sliding-window endpoint callback, kv_cache_manager_v2.py `_swa_endpoint_priority`), so
full-attention pages leave in plain LRU order among themselves and one recency order is the whole mirror.

A block's identity is the event's 64-bit wire hash (the first 8 bytes of KVCM's block key, `StreamingEventSink::
wireHash`); its store key is the connector's own chain hash (`keys.BlockHashChain`), recomputed here from the
event's tokens and the parent's chain hash. Only chains rooted in the default reuse scope are tracked (no cache salt,
no LoRA, no multimodal digests): a root-level block is accepted only if KVCM's key for its tokens under the default
scope is the wire hash the event carries. Anything else is *untracked*: never pre-saved, counted when it leaves.

Bounded: a block is a node only while the tree holds its full-attention page, so nodes <= the full-attention pool's
slots; a cap (twice that by default) guards against a lost removal event.
"""

import struct
import time
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .keys import ReuseScope, _digest

__all__ = ["L1Mirror", "MirrorNode", "DEFAULT_SEED", "wire_hash"]

#: The chain seed of a request in the default reuse scope: the only chains the mirror tracks.
DEFAULT_SEED = ReuseScope().seed()

#: Iterations a block waits after a failed pre-save attempt before the next one, doubling per attempt up to the max.
RETRY_BASE_ITERS = 8
RETRY_MAX_ITERS = 1024

#: Why a pre-save attempt skipped a block (the loss breakdown names the last one): the match did not reach it (its
#: chain's sliding-window endpoint is gone from the device, or it left the tree), its page is not a whole block, or
#: the page KVCM reports is not the one the releasing request reported.
SKIP_REASONS = ("unreachable", "partial", "stale")


def wire_hash(block_key: bytes) -> int:
    """The streaming event sink's 64-bit block hash: the key's first 8 bytes, big endian, two's complement."""
    return int.from_bytes(bytes(block_key[:8]), "big", signed=True)


class MirrorNode:
    """One block whose full-attention page is in the rank's KV cache."""

    __slots__ = (
        "wire",
        "parent",
        "children",
        "depth",
        "tokens",
        "conn",
        "saved_at",
        "expected",
        "ready_iter",
        "attempts",
        "retry_at",
        "last_skip",
    )

    def __init__(self, wire: int):
        self.wire = wire
        self.parent: Optional["MirrorNode"] = None
        self.children: Optional[List["MirrorNode"]] = None
        #: Block ordinal (0 = first block of the prompt); -1 when the chain above is unknown.
        self.depth = -1
        #: The block's token ids, int32 little endian (concatenated along a path for the slot lookup).
        self.tokens = b""
        #: Connector chain hash (the store key's block hash); None for an untracked block.
        self.conn: Optional[bytes] = None
        #: Monotonic time the block's bytes were handed to the store (None: never).
        self.saved_at: Optional[float] = None
        #: The page index per full-attention group the last releasing request reported for this block, if any.
        self.expected: Optional[Tuple[int, ...]] = None
        #: The pre-saver iteration whose start saw the block stored: its producing writes were queued before then.
        self.ready_iter = 0
        self.attempts = 0
        self.retry_at = 0
        self.last_skip: Optional[str] = None

    def __repr__(self) -> str:
        return (
            f"MirrorNode(wire={self.wire:#x}, depth={self.depth}, tracked={self.conn is not None})"
        )


class _Hold:
    __slots__ = ("hashes", "upto", "since")

    def __init__(self, hashes: Sequence[bytes], since: float):
        self.hashes = hashes
        self.upto = 0
        self.since = since


class L1Mirror:
    """Full-attention blocks in the rank's KV cache, in the order KVCM would evict them.

    Two recency-ordered dicts, oldest first: `cold_saved`, blocks the pre-saver handed to the store while they sat at
    the cold end and nobody touched since; `lru`, every other unheld tracked block. `cold_saved` is entirely older
    than `lru`, so KVCM's next victim is the first of `cold_saved`, or of `lru` when that is empty -- a block lost
    without a copy in the store.

    Not thread-safe: every call is made on the executor thread.
    """

    def __init__(
        self,
        tokens_per_block: int,
        block_bytes: int,
        *,
        root_wire: Optional[Callable[[Sequence[int]], Optional[int]]],
        cap: int,
        trust_s: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        if tokens_per_block <= 0 or block_bytes <= 0 or cap <= 0:
            raise ValueError(
                f"need positive tokens_per_block, block_bytes and cap, got {tokens_per_block}, {block_bytes}, {cap}"
            )
        self.tokens_per_block = int(tokens_per_block)
        self.block_bytes = int(block_bytes)
        self.cap = int(cap)
        self.trust_s = float(trust_s)
        self._root_wire = root_wire
        self._clock = clock
        self._pack_q = struct.Struct(f"<{self.tokens_per_block}q").pack
        self._pack_i = struct.Struct(f"<{self.tokens_per_block}i").pack
        self.nodes: Dict[int, MirrorNode] = {}
        self.by_conn: Dict[bytes, MirrorNode] = {}
        self.cold_saved: "OrderedDict[int, MirrorNode]" = OrderedDict()
        self.lru: "OrderedDict[int, MirrorNode]" = OrderedDict()
        #: Running requests' holds: chain hash -> holders, and per request the chain and how far it holds.
        self.holds: Dict[bytes, int] = {}
        self.requests: Dict[int, _Hold] = {}
        self.counts: Dict[str, int] = dict.fromkeys(
            (
                "stored",
                "stored_untracked",
                "removed",
                "removed_presaved",
                "removed_untracked",
                "removed_unknown",
                "removed_held",
                "lost",
                "lost_never_tried",
                *(f"lost_{reason}" for reason in SKIP_REASONS),
                *(f"skip_{reason}" for reason in SKIP_REASONS),
                "presaved",
                "restored",
                "overflow",
                "holds_expired",
                "trust_expired",
            ),
            0,
        )

    # ---- sizes ----

    @property
    def tracked(self) -> int:
        """Tracked blocks: unheld (`lru` + `cold_saved`) and held."""
        return len(self.by_conn)

    @property
    def held(self) -> int:
        return len(self.by_conn) - len(self.lru) - len(self.cold_saved)

    @property
    def untracked(self) -> int:
        return len(self.nodes) - len(self.by_conn)

    # ---- KV events ----

    def apply(self, events: Iterable, iteration: int) -> None:
        """Apply one drain of the event sink, in order (stored data carries `token_ids`; removed data does not).

        A block removed and stored again in the same drain (KVCM detaches and re-attaches a chain when it rebases a
        sequence, kvCache.cpp) keeps its node and its history, and is not counted as having left.
        """
        removed: Dict[int, MirrorNode] = {}
        for event in events:
            token_ids = getattr(event, "token_ids", None)
            if token_ids is None:
                for wire in event.block_hashes:
                    node = self.nodes.pop(int(wire), None)
                    if node is None:
                        self.counts["removed_unknown"] += 1
                        continue
                    self._unlink(node)
                    removed[node.wire] = node
            else:
                self._store_run(event, token_ids, iteration, removed)
        for node in removed.values():
            self._account_removal(node)
        while len(self.nodes) > self.cap:
            victim = next(iter(self.cold_saved.values()), None) or next(
                iter(self.lru.values()), None
            )
            if victim is None:
                victim = next(iter(self.nodes.values()))
            del self.nodes[victim.wire]
            self._unlink(victim)
            self.counts["overflow"] += 1

    def _store_run(self, event, token_ids, iteration: int, removed: Dict[int, MirrorNode]) -> None:
        tpb = self.tokens_per_block
        hashes = [int(h) for h in event.block_hashes]
        tokens = list(token_ids)
        whole = len(tokens) == len(hashes) * tpb
        parent_wire = getattr(event, "parent_block_hash", None)
        parent = self.nodes.get(int(parent_wire)) if parent_wire is not None else None
        tracked_scope = getattr(event, "lora_id", None) is None and whole
        for index, wire in enumerate(hashes):
            if wire in self.nodes:
                # Published once per stay in the tree; a repeat names the same block.
                parent = self.nodes[wire]
                continue
            node = removed.pop(wire, None)
            if node is not None:
                self.counts["restored"] += 1
            else:
                node = MirrorNode(wire)
            block = tokens[index * tpb : (index + 1) * tpb] if whole else ()
            conn = None
            packed_i = b""
            if tracked_scope:
                try:
                    packed_q = self._pack_q(*block)
                    packed_i = self._pack_i(*block)
                except (struct.error, TypeError):
                    packed_q = None  # a multimodal digest token, or an id past int32: not the default scope
                if packed_q is not None:
                    if parent_wire is None and index == 0:
                        if self._root_wire is not None and self._root_wire(block) == wire:
                            conn = _digest(DEFAULT_SEED, packed_q)
                    elif parent is not None and parent.conn is not None:
                        conn = _digest(parent.conn, packed_q)
            node.parent = parent
            node.children = (
                None
                if node.children is None
                else [c for c in node.children if c.wire in self.nodes]
            )
            node.depth = (
                0
                if parent_wire is None and index == 0
                else (parent.depth + 1 if parent is not None else -1)
            )
            if node.depth < 0:
                conn = None
            node.conn = conn
            node.tokens = packed_i if conn is not None else b""
            node.ready_iter = iteration
            self.nodes[wire] = node
            if parent is not None:
                if parent.children is None:
                    parent.children = []
                parent.children.append(node)
            self.counts["stored"] += 1
            if conn is None:
                self.counts["stored_untracked"] += 1
            else:
                self.by_conn[conn] = node
                if self.holds.get(conn, 0) == 0:
                    self.lru[wire] = node
            parent = node

    def _unlink(self, node: MirrorNode) -> None:
        """Take `node` out of every index (its children keep their parent link, for their paths)."""
        self.lru.pop(node.wire, None)
        self.cold_saved.pop(node.wire, None)
        if node.conn is not None and self.by_conn.get(node.conn) is node:
            del self.by_conn[node.conn]
        parent = node.parent
        if parent is not None and parent.children:
            parent.children = [c for c in parent.children if c is not node]

    def _account_removal(self, node: MirrorNode) -> None:
        self.counts["removed"] += 1
        if node.conn is None:
            self.counts["removed_untracked"] += 1
            return
        if self.holds.get(node.conn, 0) > 0:
            self.counts["removed_held"] += 1
        if node.saved_at is not None:
            self.counts["removed_presaved"] += 1
        else:
            self.counts["lost"] += 1
            self.counts[f"lost_{node.last_skip}" if node.last_skip else "lost_never_tried"] += 1

    # ---- holds (scheduler) ----

    def hold(self, request_id: int, hashes: Sequence[bytes], upto: int) -> None:
        """Request `request_id` holds blocks [0, upto) of its chain `hashes` (a growing list, kept by reference)."""
        entry = self.requests.get(request_id)
        if entry is None:
            entry = self.requests[request_id] = _Hold(hashes, self._clock())
        entry.hashes = hashes
        upto = min(int(upto), len(hashes))
        for block in range(entry.upto, upto):
            conn = hashes[block]
            count = self.holds.get(conn, 0)
            self.holds[conn] = count + 1
            if count == 0:
                node = self.by_conn.get(conn)
                if node is not None:
                    self.lru.pop(node.wire, None)
                    self.cold_saved.pop(node.wire, None)
        entry.upto = max(entry.upto, upto)

    def release(
        self,
        request_id: int,
        slots: Optional[Sequence[Optional[Sequence[int]]]] = None,
        bad: int = -1,
    ) -> None:
        """Request `request_id` ended: its blocks go back to the cold order, deepest first, block 0 most recent.

        Args:
            slots: Per full-attention group (in the pre-saver's group order), the request's page index by block
                ordinal, as KVCM reported it at the end; None when unknown. Recorded as the page each block is
                expected at, which the pre-saver checks the tree's answer against.
            bad: The page index that means "no page".
        """
        entry = self.requests.pop(request_id, None)
        if entry is None:
            return
        now = self._clock()
        for block in range(entry.upto - 1, -1, -1):
            conn = entry.hashes[block]
            count = self.holds.get(conn, 0) - 1
            if count > 0:
                self.holds[conn] = count
                continue
            self.holds.pop(conn, None)
            node = self.by_conn.get(conn)
            if node is None:
                continue
            if slots is not None:
                expected = []
                for indices in slots:
                    page = indices[block] if indices is not None and block < len(indices) else bad
                    if page == bad:
                        expected = None
                        break
                    expected.append(int(page))
                node.expected = tuple(expected) if expected else None
            self._touch(node, now)

    def _touch(self, node: MirrorNode, now: float) -> None:
        self.cold_saved.pop(node.wire, None)
        self.lru.pop(node.wire, None)
        if node.saved_at is not None and now - node.saved_at > self.trust_s:
            # The store may have aged its copy out by the time this one is cold again: save it again then.
            node.saved_at = None
            self.counts["trust_expired"] += 1
        node.last_skip = None
        node.attempts = 0
        node.retry_at = 0
        self.lru[node.wire] = node

    def expire_holds(self, ttl_s: float) -> None:
        """Release holds of requests the scheduler never reported ended within `ttl_s` (a leak guard)."""
        now = self._clock()
        for request_id in [
            rid for rid, entry in self.requests.items() if now - entry.since > ttl_s
        ]:
            self.release(request_id)
            self.counts["holds_expired"] += 1

    # ---- pre-save ----

    def in_store(self, node: MirrorNode, now: Optional[float] = None) -> bool:
        """Whether the block's bytes went to the store recently enough to count on them."""
        if node.saved_at is None:
            return False
        return (self._clock() if now is None else now) - node.saved_at <= self.trust_s

    def select(self, window_bytes: int, budget_bytes: int, iteration: int) -> List[MirrorNode]:
        """The coldest blocks within the cold `window_bytes` the store does not hold, oldest first, at most
        `budget_bytes` of them.

        The window counts `cold_saved` first (all of it is colder than `lru`), then `lru` from its cold end; a block
        that waits for a retry, or whose copy the store already holds, takes its place in the window but is not
        picked.
        """
        window = int(window_bytes) // self.block_bytes
        budget = int(budget_bytes) // self.block_bytes
        rank = len(self.cold_saved)
        picked: List[MirrorNode] = []
        if rank >= window or budget <= 0:
            return picked
        now = self._clock()
        for node in self.lru.values():
            if rank >= window or len(picked) >= budget:
                break
            rank += 1
            if node.retry_at > iteration or self.in_store(node, now):
                continue
            picked.append(node)
        return picked

    def path(self, node: MirrorNode) -> List[MirrorNode]:
        """The chain through `node`: root to `node`, then down to a leaf (KVCM's match is pruned back to the last
        sliding-window endpoint it covers, and a released chain's leaf is its prompt end). A repeated attempt takes
        another child where the chain branches. Empty when the chain above `node` is not whole."""
        up: List[MirrorNode] = []
        cursor: Optional[MirrorNode] = node
        while cursor is not None:
            up.append(cursor)
            cursor = cursor.parent
        up.reverse()
        if any(n.depth != i or n.conn is None for i, n in enumerate(up)):
            return []
        path = up
        cursor = node
        while cursor.children:
            live = [
                c for c in cursor.children if c.conn is not None and self.nodes.get(c.wire) is c
            ]
            if not live:
                break
            cursor = live[node.attempts % len(live)]
            path.append(cursor)
        return path

    def mark_saved(self, nodes: Sequence[MirrorNode]) -> None:
        """`nodes` (oldest first) were handed to the store: they become the newest part of the saved cold end."""
        now = self._clock()
        for node in nodes:
            node.saved_at = now
            node.last_skip = None
            node.attempts = 0
            node.retry_at = 0
            if self.lru.pop(node.wire, None) is not None:
                self.cold_saved[node.wire] = node
            self.counts["presaved"] += 1

    def mark_skipped(self, node: MirrorNode, reason: str, iteration: int) -> None:
        """A pre-save attempt could not use `node`; try again after a backoff."""
        node.last_skip = reason
        node.attempts += 1
        node.retry_at = iteration + min(
            RETRY_MAX_ITERS, RETRY_BASE_ITERS << min(node.attempts - 1, 16)
        )
        self.counts[f"skip_{reason}"] += 1
