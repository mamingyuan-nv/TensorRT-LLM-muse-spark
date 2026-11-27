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
"""Where a rank's KV blocks are: layer groups, GPU pools, slot ids, and byte extents for a copy.

KVCM v2 stores the pages of one layer group (one lifecycle: full attention, or a sliding window) in the pools of one
pool group. A pool is one virtual-address reservation; slot ``s`` of a pool is the ``slot_bytes`` bytes at
``base + s * slot_bytes``. A block of a layer group occupies the same slot id in every pool of its pool group, and that
slot id is the block's base page index (``KvCache.get_base_page_indices``). So a block is (layer group, slot id), and
moving it means moving one range per pool.

A ``SlotStore`` describes any memory laid out like that: this rank's GPU pools, a peer's GPU pools mapped into this
process, or a host segment carved into slots of the same sizes. ``extents`` turns two slot lists into (destination
address, source address, bytes) triples, merging runs of slots that are consecutive on both sides into one range.
"""

import dataclasses
import hashlib
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "BAD_SLOT",
    "GroupLayout",
    "KvLayout",
    "PoolSpan",
    "SlotStore",
    "chain_slots",
    "extents",
    "merge_runs",
]

#: The base page index of a block that holds no page of a layer group (KVCM v2 ``BAD_PAGE_INDEX``).
BAD_SLOT = -1
#: KVCM v2 ``GPU_LEVEL``: the cache level of the GPU tier.
GPU_LEVEL = 0


@dataclasses.dataclass(frozen=True)
class PoolSpan:
    """One KVCM v2 GPU pool: slot ``s`` is ``[base + s * slot_bytes, base + (s + 1) * slot_bytes)``."""

    pool_group: int
    pool: int
    base: int
    slot_bytes: int
    num_slots: int


@dataclasses.dataclass(frozen=True)
class GroupLayout:
    """One layer group (lifecycle) of the manager."""

    layer_group_id: int
    #: Sliding-window size in tokens; None for full attention.
    window: Optional[int]
    pool_group: int
    pools: Tuple[PoolSpan, ...]
    layer_ids: Tuple[int, ...]

    @property
    def page_bytes(self) -> int:
        """Bytes of one block of this layer group, over all its pools."""
        return sum(p.slot_bytes for p in self.pools)

    @property
    def num_slots(self) -> int:
        return min(p.num_slots for p in self.pools)

    def window_blocks(self, tokens_per_block: int, rewind_tokens: int = 0) -> int:
        """Blocks a resume point needs of this group, for a window group: the live window of KVCM v2
        (``AttnLifeCycle.getStaleRange``: tokens ``[P + 1 - window, P]`` at history P), plus a rewind tail that makes
        every point in ``[P - rewind_tokens, P]`` resumable. Assumes P is a multiple of ``tokens_per_block``."""
        if self.window is None:
            raise ValueError(f"layer group {self.layer_group_id} is full attention")
        reach = self.window - 1 + int(rewind_tokens)
        return -(-reach // tokens_per_block)


@dataclasses.dataclass(frozen=True)
class KvLayout:
    """The layer groups of one KVCM v2 manager, as a mover and the atrium core need them."""

    tokens_per_block: int
    device: int
    groups: Tuple[GroupLayout, ...]

    @classmethod
    def from_manager(cls, mgr, device: int) -> "KvLayout":
        """Read the layout of a live ``KVCacheManager`` (constant for its life unless the GPU quota is resized)."""
        cfg = mgr.init_config
        windows: Dict[int, Optional[int]] = {}
        layers: Dict[int, List[int]] = {}
        for layer in cfg.layers:
            lg = int(mgr.get_layer_group_id(layer.layer_id))
            window = getattr(layer, "sliding_window_size", None)
            window = None if window is None else int(window)
            if lg in windows and windows[lg] != window:
                raise ValueError(f"layer group {lg} mixes windows {windows[lg]} and {window}")
            windows[lg] = window
            layers.setdefault(lg, []).append(int(layer.layer_id))
        pool_group_of = [int(x) for x in mgr.get_life_cycle_pool_group_indices(GPU_LEVEL)]
        descs = {int(d.pool_group_index): d for d in mgr.pool_group_descs}
        groups = []
        for lg in sorted(windows):
            pg = pool_group_of[lg]
            desc = descs[pg]
            pools = tuple(
                PoolSpan(
                    pg,
                    int(p.pool_index),
                    int(p.base_address),
                    int(p.slot_bytes),
                    int(desc.num_slots),
                )
                for p in desc.pools
            )
            groups.append(GroupLayout(lg, windows[lg], pg, pools, tuple(layers[lg])))
        return cls(int(mgr.tokens_per_block), int(device), tuple(groups))

    @property
    def fa_groups(self) -> Tuple[int, ...]:
        return tuple(g.layer_group_id for g in self.groups if g.window is None)

    @property
    def window_groups(self) -> Tuple[int, ...]:
        return tuple(g.layer_group_id for g in self.groups if g.window is not None)

    def group(self, layer_group_id: int) -> GroupLayout:
        for g in self.groups:
            if g.layer_group_id == layer_group_id:
                return g
        raise KeyError(f"no layer group {layer_group_id}")

    def fingerprint(self) -> str:
        """Equal on two ranks exactly when their blocks can be copied slot to slot (pool bases and slot counts may
        differ)."""
        doc = {
            "tpb": self.tokens_per_block,
            "groups": [
                [g.layer_group_id, g.window, [p.slot_bytes for p in g.pools]] for g in self.groups
            ],
        }
        return hashlib.blake2b(json.dumps(doc, sort_keys=True).encode(), digest_size=16).hexdigest()

    def chain_bytes(self, num_blocks: int, rewind_tokens: int = 0) -> Dict[int, int]:
        """Bytes per layer group of a resume point at ``num_blocks`` blocks (FA: all blocks; window: its window)."""
        out = {}
        for g in self.groups:
            n = (
                num_blocks
                if g.window is None
                else min(num_blocks, g.window_blocks(self.tokens_per_block, rewind_tokens))
            )
            out[g.layer_group_id] = n * g.page_bytes
        return out

    def describe(self) -> dict:
        """Plain data for a mover or the core: per group window, page bytes and the pools."""
        return {
            "tokens_per_block": self.tokens_per_block,
            "device": self.device,
            "fingerprint": self.fingerprint(),
            "groups": [
                {
                    "layer_group_id": g.layer_group_id,
                    "window": g.window,
                    "page_bytes": g.page_bytes,
                    "num_slots": g.num_slots,
                    "num_layers": len(g.layer_ids),
                    "pools": [dataclasses.asdict(p) for p in g.pools],
                }
                for g in self.groups
            ],
        }

    def gpu_store(self) -> "SlotStore":
        """This manager's GPU pools as a ``SlotStore``."""
        return SlotStore(
            kind="gpu",
            device=self.device,
            groups={
                g.layer_group_id: tuple((p.base, p.slot_bytes) for p in g.pools)
                for g in self.groups
            },
            num_slots={g.layer_group_id: g.num_slots for g in self.groups},
        )


@dataclasses.dataclass(frozen=True)
class SlotStore:
    """Memory laid out in slots per layer group: ``groups[lg]`` is ``(base, slot_bytes)`` per pool, in pool order."""

    kind: str  # "gpu" (own pools), "peer" (a peer's GPU pools mapped here), "host"
    device: int
    groups: Dict[int, Tuple[Tuple[int, int], ...]]
    num_slots: Dict[int, int]
    owner: str = ""

    def compatible(self, other: "SlotStore") -> bool:
        return all(
            tuple(sb for _, sb in self.groups[lg])
            == tuple(sb for _, sb in other.groups.get(lg, ()))
            for lg in self.groups
        )

    @staticmethod
    def host_like(
        layout: KvLayout, base: int, num_slots: Dict[int, int], owner: str = "", kind: str = "host"
    ) -> Tuple["SlotStore", int]:
        """A host (or any flat) segment from ``base`` carved like ``layout``: per group, per pool, ``num_slots[lg]``
        slots one after the other. Returns (store, bytes used)."""
        groups, off = {}, 0
        for g in layout.groups:
            n = int(num_slots.get(g.layer_group_id, 0))
            pools = []
            for p in g.pools:
                pools.append((int(base) + off, p.slot_bytes))
                off += p.slot_bytes * n
            groups[g.layer_group_id] = tuple(pools)
        return SlotStore(kind, 0, groups, {lg: int(n) for lg, n in num_slots.items()}, owner), off


def chain_slots(
    kv_cache, layout: KvLayout, num_blocks: Optional[int] = None
) -> Dict[int, np.ndarray]:
    """The slot id of every block of a request cache, per layer group (``BAD_SLOT`` where it holds no page: window
    blocks that slid out, pages released). Copies out of the cache's index buffers, so it stays valid after the cache
    changes; read it at commit time, while the cache is open."""
    out = {}
    for g in layout.groups:
        idx = np.asarray(kv_cache.get_base_page_indices(g.layer_group_id), dtype=np.int64)
        if num_blocks is not None:
            idx = idx[:num_blocks]
        out[g.layer_group_id] = idx.copy()
    return out


def merge_runs(dst: Sequence[int], src: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of blocks whose slots are consecutive on both sides, in the same direction.

    Returns (first destination slot, first source slot, length) per run, the first slot being the lowest of the run,
    so each run is one byte range per pool on both sides. KVCM v2 hands out slots in descending order, so a fresh
    chain is mostly descending runs.
    """
    d = np.asarray(dst, np.int64)
    s = np.asarray(src, np.int64)
    if d.size != s.size:
        raise ValueError(f"slot lists differ in length: {d.size} and {s.size}")
    if not d.size:
        empty = np.empty(0, np.int64)
        return empty, empty, empty
    dd, ds = np.diff(d), np.diff(s)
    joined = (dd == ds) & (np.abs(dd) == 1)
    if joined.size > 1:
        # A change of direction starts a new run.
        joined[1:] &= ~(joined[:-1] & (dd[1:] != dd[:-1]))
    starts = np.concatenate(([0], np.flatnonzero(~joined) + 1))
    ends = np.concatenate((starts[1:], [d.size])) - 1
    lengths = ends - starts + 1
    return np.minimum(d[starts], d[ends]), np.minimum(s[starts], s[ends]), lengths


def extents(
    dst: SlotStore,
    dst_slots: Dict[int, Sequence[int]],
    src: SlotStore,
    src_slots: Dict[int, Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(destination address, source address, bytes) of every range that copies blocks ``src_slots[lg][i]`` of
    ``src`` into ``dst_slots[lg][i]`` of ``dst``, for every layer group named. Slots must be valid (no ``BAD_SLOT``)."""
    da: List[np.ndarray] = []
    sa: List[np.ndarray] = []
    nb: List[np.ndarray] = []
    for lg, ds in dst_slots.items():
        ss = src_slots[lg]
        d0, s0, n = merge_runs(ds, ss)
        if not n.size:
            continue
        if (d0 < 0).any() or (s0 < 0).any():
            raise ValueError(f"layer group {lg}: a slot is BAD_SLOT")
        dpools, spools = dst.groups[lg], src.groups[lg]
        if len(dpools) != len(spools):
            raise ValueError(
                f"layer group {lg}: {len(dpools)} pools here, {len(spools)} at the source"
            )
        for (dbase, dsb), (sbase, ssb) in zip(dpools, spools):
            if dsb != ssb:
                raise ValueError(f"layer group {lg}: slot bytes {dsb} here, {ssb} at the source")
            da.append(dbase + dsb * d0)
            sa.append(sbase + ssb * s0)
            nb.append(dsb * n)
    if not nb:
        empty = np.empty(0, np.int64)
        return empty, empty, empty
    return np.concatenate(da), np.concatenate(sa), np.concatenate(nb)
