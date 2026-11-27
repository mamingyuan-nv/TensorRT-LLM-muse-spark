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
"""Holding KV pages on a rank for atrium, with the KVCM v2 calls the engine already uses.

How KVCM v2 keeps a page: a request cache (``KvCache``) holds or locks the pages of its blocks; a committed page that
no cache holds sits in the reuse tree as droppable and LRU eviction may drop it; a held page is never dropped on a
GPU-only manager (``StorageManager::isEvictable``: HELD pages are evictable only to a lower cache level, and a GPU-only
manager has none). A reuse match (``create_kv_cache`` with tokens) holds, per layer group, the pages a resume at the
match end needs: every block of a full-attention group, and for a window group only the live window
``[P + 1 - window, P]`` (``_setupForReuse``, ``AttnLifeCycle::getStaleRange``). The match itself is cut back to the
deepest point where all of those pages exist (``BlockRadixTree::pruneMatch``).

What this module builds on that:

``ChainKeeper``     a resume point P of a committed chain (FA blocks [0, P) + the window at P), optionally with a
                    rewind tail R (a second match at P - R, so every point in [P - R, P] stays resumable). Suspended
                    caches that never run; shorten = make the shorter keeper, then close the longer one.
``WindowKeeper``    only the window snapshot at P (+ R) while the FA pages are let go (the context rank after the
                    hand-off). Two ways: ``from_tree`` (match, resume, release the FA pages: the window stays in the
                    reuse tree, so the rank can still match P while its FA pages survive) and ``copy_of`` (lend fresh
                    window slots as external pages and copy the window into them: no match, no resume).
``ReceiveSlots``    fresh slots for a chain pulled from elsewhere: a cache that matches what the rank already has,
                    then allocates FA blocks [M, P) and the window at P (+ R) without touching the tree; ``publish``
                    commits the landed blocks so the next request on the rank matches them; until closed the cache is
                    a keeper of the chain with its rewind tail.
``RequestHold``     a finished request's own cache kept as the holder of its prompt's FA pages on a rank with block
                    reuse off (the generation rank after decode): window pages and generated-token pages released,
                    nothing hashed; ``release_some`` lets the chain go in slices.

Every manager call takes the manager's exclusive lock for its whole duration, whatever thread makes it, so another
thread's manager calls (the executor's) wait for it; prefer the variants that bound one call (sliced commits and
releases, an active cache instead of a suspend over every page).

Every cache made here is excluded from the manager's statistics and closed by its owner. A ``Seam`` (one per
manager) hands out cache ids above ``ID_BASE`` so they never collide with request ids.
"""

import itertools
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .layout import BAD_SLOT, KvLayout

__all__ = ["ChainKeeper", "ID_BASE", "ReceiveSlots", "RequestHold", "Seam", "WindowKeeper"]

#: Ids of the caches made here: far above any request id.
ID_BASE = 1 << 62
#: Highest KVCM v2 page priority (``kPriorityMax``); a floor above it lets a borrow take any droppable page.
PRIORITY_MAX = 100


class Seam:
    """The atrium seam over one KVCM v2 manager: its layout, a CUDA stream for the caches made here, and ids."""

    def __init__(self, mgr, layout: KvLayout, stream: int):
        self.mgr = mgr
        self.layout = layout
        self.stream = int(stream)
        self.tpb = layout.tokens_per_block
        self._ids = itertools.count(ID_BASE)
        self._lock = threading.Lock()
        self._tls = threading.local()
        #: Calls made and seconds spent, per operation (on whatever thread called them).
        self.timing: Dict[str, List[float]] = {}

    def bind_thread(self) -> None:
        """Make the manager's device current on the calling thread. KVCM v2 records CUDA events with the driver API;
        a thread without a current context fails there, and the manager then refuses every later call
        (``CorruptedError``). Every operation here that touches a stream calls this first."""
        if getattr(self._tls, "bound", False):
            return
        from cuda.bindings import runtime as cudart

        _check(cudart.cudaSetDevice(self.layout.device), "cudaSetDevice")
        self._tls.bound = True

    def next_id(self) -> int:
        with self._lock:
            return next(self._ids)

    def _t(self, name: str, t0: float) -> None:
        self.timing.setdefault(name, []).append(time.perf_counter() - t0)

    def new_cache(self, scope, tokens):
        """A suspended request cache excluded from statistics: matched against the tree when ``tokens`` is given."""
        kid = self.next_id()
        self.mgr.mark_stats_excluded(kid)
        try:
            cache = self.mgr.create_kv_cache(scope, tokens, id=kid)
        except Exception:
            self.mgr.clear_stats_excluded(kid)
            raise
        return cache, kid

    def close_cache(self, cache, kid: int) -> None:
        self.bind_thread()
        cache.close()
        self.mgr.clear_stats_excluded(kid)

    def free_slots(self) -> Dict[int, int]:
        """Free (not evictable) GPU slots per layer group, from the manager's storage statistics."""
        stats = self.mgr.get_storage_statistics(0)
        return {g.layer_group_id: int(stats[g.pool_group].free) for g in self.layout.groups}

    def prefree(self, layer_group_id: int, count: int, slice_pages: int = 256) -> int:
        """Evict up to ``count`` droppable pages of a layer group's pool, ``slice_pages`` per manager call, so that a
        later allocation of that many slots finds them free instead of evicting them in one long call. The slots are
        lent as external pages slice by slice (each borrow takes free slots first, then evicts lowest priority, least
        recently used first) and all given back at the end, also slice by slice. Returns the slots freed. GPU-only
        managers only (external pages)."""
        self.bind_thread()
        free = self.free_slots()[layer_group_id]
        want = int(count) + free
        tags: List[int] = []
        while len(tags) < want:
            got = list(
                self.mgr.borrow_external_pages(
                    layer_group_id,
                    min(int(slice_pages), want - len(tags)),
                    0,
                    PRIORITY_MAX + 1,
                    self.stream,
                )
            )
            if not got:
                break
            tags += got
        for a in range(0, len(tags), int(slice_pages)):
            self.mgr.release_external_pages(tags[a : a + int(slice_pages)], self.stream)
        return max(0, len(tags) - free)

    def held_slots(self, cache, num_blocks: int) -> Dict[int, np.ndarray]:
        """Slot of each of the first ``num_blocks`` blocks of a cache in any state, per layer group (BAD_SLOT where
        the cache has no page). Reads the pages under the manager's shared lock."""
        out = {}
        for g in self.layout.groups:
            idx = np.fromiter(
                cache.get_aggregated_page_indices(g.layer_group_id, 0, False), dtype=np.int64
            )
            out[g.layer_group_id] = idx[:num_blocks]
        return out


def _cudart():
    from cuda.bindings import runtime as cudart

    return cudart


def _check(res, what: str):
    rt = _cudart()
    err = res[0] if isinstance(res, tuple) else res
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{what} failed: {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None


def record_event(stream: int):
    """A new CUDA event (no timing) recorded on ``stream``; destroy it with ``destroy_event``."""
    rt = _cudart()
    ev = _check(rt.cudaEventCreateWithFlags(rt.cudaEventDisableTiming), "cudaEventCreateWithFlags")
    _check(rt.cudaEventRecord(ev, stream), "cudaEventRecord")
    return ev


def wait_event(stream: int, event) -> None:
    _check(_cudart().cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent")


def destroy_event(event) -> None:
    _check(_cudart().cudaEventDestroy(event), "cudaEventDestroy")


def _as_tokens(tokens) -> np.ndarray:
    """int32, contiguous: the zero-copy token path of the KVCM v2 bindings."""
    arr = np.asarray(tokens, dtype=np.int32)
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)


def _points(end: int, rewind: int, tpb: int) -> List[int]:
    if end % tpb:
        raise ValueError(f"a resume point must be whole blocks: {end} tokens, {tpb} per block")
    pts = [end]
    if rewind > 0:
        back = (end - int(rewind)) // tpb * tpb
        if back > 0:
            pts.append(back)
    return pts


class ChainKeeper:
    """Holds resume points of a committed chain: FA blocks [0, P) and the window at P (and at P - R)."""

    def __init__(self, seam: Seam, scope, tokens, end: int, rewind: int = 0):
        t0 = time.perf_counter()
        self.seam = seam
        self.scope = scope
        self.tokens = _as_tokens(tokens)
        self.end = int(end)
        self.rewind = int(rewind)
        #: [(requested tokens, matched tokens, cache, id)], deepest first.
        self.points: List[Tuple[int, int, object, int]] = []
        try:
            for p in _points(self.end, self.rewind, seam.tpb):
                cache, kid = seam.new_cache(scope, self.tokens[:p])
                self.points.append((p, int(cache.num_committed_tokens), cache, kid))
        except Exception:
            self.close()
            raise
        seam._t("keeper_create", t0)

    @property
    def held_end(self) -> int:
        """Tokens of the deepest point the tree matched (``end`` unless something was evicted before)."""
        return self.points[0][1] if self.points else 0

    @property
    def complete(self) -> bool:
        return all(p == got for p, got, _, _ in self.points)

    def slots(self) -> Dict[int, np.ndarray]:
        """Slot per block of [0, held_end) blocks, per layer group; window groups have slots only in the windows
        held (union over the points), BAD_SLOT elsewhere."""
        nb = self.held_end // self.seam.tpb
        out = {g.layer_group_id: np.full(nb, BAD_SLOT, np.int64) for g in self.seam.layout.groups}
        for _, _, cache, _ in self.points:
            for lg, idx in self.seam.held_slots(cache, nb).items():
                cur = out[lg][: idx.size]
                fill = (cur == BAD_SLOT) & (idx >= 0)
                cur[fill] = idx[fill]
        return out

    def shorten(self, end: int, rewind: Optional[int] = None) -> "ChainKeeper":
        """A keeper of the shorter point(s), made before this one is closed so the shared pages never become
        droppable in between. Returns the new keeper; this one is closed."""
        t0 = time.perf_counter()
        shorter = ChainKeeper(
            self.seam, self.scope, self.tokens, end, self.rewind if rewind is None else rewind
        )
        self.close()
        self.seam._t("keeper_shorten", t0)
        return shorter

    def close(self) -> None:
        t0 = time.perf_counter()
        while self.points:
            _, _, cache, kid = self.points.pop()
            self.seam.close_cache(cache, kid)
        self.seam._t("keeper_close", t0)


class WindowKeeper:
    """Holds only the window snapshot of a resume point (window groups); the FA pages are not held."""

    def __init__(self, seam: Seam):
        self.seam = seam
        #: from_tree: [(cache, id)] of active caches whose FA pages were released.
        self._caches: List[Tuple[object, int]] = []
        #: copy_of: external page tags per window group.
        self._tags: Dict[int, List[int]] = {}
        self.window_slots: Dict[int, np.ndarray] = {}
        self.end = 0
        self.how = ""

    @classmethod
    def from_tree(
        cls, seam: Seam, scope, tokens, end: int, rewind: int = 0
    ) -> Optional["WindowKeeper"]:
        """Match the point(s), resume, release the FA pages. The window pages stay committed tree pages, held here;
        the FA pages go back to the tree as droppable, so a later request can still match P while they survive.
        Returns None when a point does not match whole or the manager refuses the resume (GPU above
        ``max_util_for_resume``); nothing is held then."""
        t0 = time.perf_counter()
        wk = cls(seam)
        seam.bind_thread()
        wk.how = "from_tree"
        wk.end = int(end)
        tokens = _as_tokens(tokens)
        lay = seam.layout
        nb = wk.end // seam.tpb
        slots = {lg: np.full(nb, BAD_SLOT, np.int64) for lg in lay.window_groups}
        try:
            for p in _points(wk.end, int(rewind), seam.tpb):
                cache, kid = seam.new_cache(scope, tokens[:p])
                wk._caches.append((cache, kid))
                if int(cache.num_committed_tokens) != p or not cache.resume(seam.stream):
                    wk.close()
                    seam._t("window_from_tree_failed", t0)
                    return None
                cache.stop_committing()
                pb = p // seam.tpb
                for lg in lay.fa_groups:
                    cache.release_block_pages(lg, 0, pb)
                for lg in lay.window_groups:
                    idx = np.asarray(cache.get_base_page_indices(lg), dtype=np.int64)[:pb]
                    have = (idx >= 0) & (slots[lg][:pb] == BAD_SLOT)
                    slots[lg][:pb][have] = idx[have]
        except Exception:
            wk.close()
            raise
        wk.window_slots = slots
        seam._t("window_from_tree", t0)
        return wk

    @classmethod
    def copy_of(
        cls, seam: Seam, src_slots: Dict[int, Sequence[int]], end: int, copier, priority: int = 35
    ) -> Optional["WindowKeeper"]:
        """Lend fresh slots of each window group as external pages (HELD) and copy the window there from
        ``src_slots[lg]`` (slots of this rank, one per window block, oldest first; e.g. read at commit time). The copy
        is queued on the seam's stream after the slots' previous users. Returns None when the manager cannot lend
        the slots."""
        t0 = time.perf_counter()
        wk = cls(seam)
        seam.bind_thread()
        wk.how = "copy_of"
        wk.end = int(end)
        mgr = seam.mgr
        dst = {}
        for lg, src in src_slots.items():
            n = len(src)
            tags = list(mgr.borrow_external_pages(lg, n, priority, PRIORITY_MAX + 1, seam.stream))
            if len(tags) != n:
                if tags:
                    mgr.release_external_pages(tags, 0)
                wk.close()
                seam._t("window_copy_failed", t0)
                return None
            wk._tags[lg] = tags
            dst[lg] = np.asarray(mgr.external_page_slot_ids(tags), dtype=np.int64)
        store = seam.layout.gpu_store()
        copier.copy_slots(
            store,
            dst,
            store,
            {lg: np.asarray(s, np.int64) for lg, s in src_slots.items()},
            seam.stream,
        )
        wk.window_slots = dst
        seam._t("window_copy_of", t0)
        return wk

    @property
    def num_pages(self) -> int:
        return sum(int((s >= 0).sum()) for s in self.window_slots.values())

    def close(self) -> None:
        t0 = time.perf_counter()
        while self._caches:
            cache, kid = self._caches.pop()
            self.seam.close_cache(cache, kid)
        for lg in list(self._tags):
            self.seam.mgr.release_external_pages(self._tags.pop(lg), self.seam.stream)
        self.seam._t("window_close", t0)


class ReceiveSlots:
    """Fresh slots to land a chain pulled from elsewhere, in a cache of its own (not a request)."""

    def __init__(self, seam: Seam):
        self.seam = seam
        self.cache = None
        self.kid = 0
        self.end = 0
        self.rewind = 0
        #: Tokens of the chain this rank already had (matched, not to be landed).
        self.local = 0
        #: Landing slots: FA groups for blocks [local / tpb, end / tpb), window groups for the window blocks; keyed by
        #: layer group, with ``first_block[lg]`` the block of the first entry.
        self.slots: Dict[int, np.ndarray] = {}
        self.first_block: Dict[int, int] = {}
        self.published = False
        self.tokens: Optional[np.ndarray] = None
        #: Recorded on the seam's stream after the allocation: the fresh slots' previous users are done when it is.
        self._ready = None

    @classmethod
    def alloc(
        cls,
        seam: Seam,
        scope,
        tokens,
        end: int,
        rewind: int = 0,
        match_local: bool = True,
        prefree_slice: int = 0,
        match_end: Optional[int] = None,
    ) -> Optional["ReceiveSlots"]:
        """Allocate FA slots for the blocks this rank lacks and window slots for the window at ``end`` (+ rewind).

        With ``match_local`` the cache first matches ``tokens[:end]`` against this rank's tree, and only the blocks
        past the match get fresh slots (a match needs the window at its end, so FA blocks the rank has past its
        deepest window are allocated again; ``publish`` then rebases onto them). Returns None if the GPU cannot give
        the slots now. ``match_end`` caps the local match (tokens), e.g. so that a window tail the tree has only partly
        is landed whole. The slots are ready for writing once ``wait_ready`` orders the landing stream after them. With
        ``prefree_slice`` the slots the allocation lacks are first freed by ``Seam.prefree`` in slices of that many
        pages, so the allocation's own call does not evict thousands of pages at once.
        """
        t0 = time.perf_counter()
        seam.bind_thread()
        rs = cls(seam)
        rs.tokens = _as_tokens(tokens)
        rs.end, rs.rewind = int(end), int(rewind)
        tpb = seam.tpb
        if rs.end % tpb or rs.end <= 0:
            raise ValueError(f"end must be a positive multiple of {tpb}: {rs.end}")
        limit = rs.end if match_end is None else max(0, min(rs.end, int(match_end)))
        rs.cache, rs.kid = seam.new_cache(scope, rs.tokens[:limit] if match_local else None)
        cache = rs.cache
        try:
            rs.local = int(cache.num_committed_tokens) // tpb * tpb
            cache.enable_swa_scratch_reuse = False
            if not cache.resume(seam.stream):
                rs.close()
                seam._t("receive_alloc_failed", t0)
                return None
            hist = max(rs.local, rs.end - rs.rewind)
            if prefree_slice:
                nb, free = rs.end // tpb, seam.free_slots()
                for g in seam.layout.groups:
                    first = rs.local // tpb
                    if g.window is not None:
                        first = max(first, (hist + 1 - g.window) // tpb)
                    short = (nb + 1 - first) - free[g.layer_group_id]
                    if short > 0:
                        seam.prefree(g.layer_group_id, short, prefree_slice)
            if not cache.resize(rs.end, hist):
                rs.close()
                seam._t("receive_alloc_failed", t0)
                return None
            nb = rs.end // tpb
            for g in seam.layout.groups:
                idx = np.asarray(cache.get_base_page_indices(g.layer_group_id), dtype=np.int64)[:nb]
                first = rs.local // tpb
                if g.window is not None:
                    # The live window at history ``hist`` (AttnLifeCycle::getStaleRange); window blocks before
                    # ``local`` are the matched tree pages, which hold their bytes already.
                    first = max(first, (hist + 1 - g.window) // tpb)
                rs.slots[g.layer_group_id] = idx[first:].copy()
                rs.first_block[g.layer_group_id] = first
                if (rs.slots[g.layer_group_id] < 0).any():
                    raise RuntimeError(
                        f"layer group {g.layer_group_id}: no page for a block to land"
                    )
            rs._ready = record_event(seam.stream)
        except Exception:
            rs.close()
            raise
        seam._t("receive_alloc", t0)
        return rs

    def wait_ready(self, stream: int) -> None:
        """Order ``stream`` (the stream that lands the bytes) after the previous users of the fresh slots."""
        if int(stream) != self.seam.stream:
            wait_event(int(stream), self._ready)

    @property
    def num_new_blocks(self) -> Dict[int, int]:
        return {lg: int(s.size) for lg, s in self.slots.items()}

    def publish(self, landed_event=None, slice_blocks: int = 0, suspend: bool = True) -> None:
        """Commit blocks [local, end) into the reuse tree once the bytes have landed. ``landed_event`` (a CUDA event
        handle, e.g. recorded after the copy on the mover's stream) is waited for on the cache's stream first, so the
        pages' ready events cover the copy; without it the caller has already synchronised. With ``slice_blocks`` the
        commit is made in slices of that many blocks, each its own call (the manager's lock is taken per call, so a
        thread waiting for it waits for one slice at most). The cache stays open, suspended unless ``suspend`` is
        False (an active cache locks the same pages; it skips one call over every page): it now holds the chain like
        a ``ChainKeeper`` with its rewind tail, until ``close``."""
        t0 = time.perf_counter()
        if landed_event is not None:
            wait_event(self.seam.stream, landed_event)
        step = (int(slice_blocks) * self.seam.tpb) if slice_blocks else (self.end - self.local)
        for a in range(self.local, self.end, max(step, self.seam.tpb)):
            self.cache.commit(self.tokens[a : min(a + step, self.end)])
        if suspend:
            self.cache.suspend()
        self.published = True
        self.seam._t("receive_publish", t0)

    def close(self) -> None:
        t0 = time.perf_counter()
        if self.cache is not None:
            self.seam.close_cache(self.cache, self.kid)
            self.cache = None
        if self._ready is not None:
            destroy_event(self._ready)
            self._ready = None
        self.seam._t("receive_close", t0)


class RequestHold:
    """A finished request's own cache kept open as the holder of its prompt's FA pages (a rank with block reuse off,
    e.g. the generation rank after decode): its window pages and the FA pages past the prompt are released, nothing
    is committed or hashed. The engine hands the cache over instead of closing it; ``close`` ends it.

    The cache must be active and past ``stop_committing`` (a reuse-off cache is from its creation). Afterwards KVCM v2
    only allows ``close`` (``releaseBlockPages``: resize and resume raise).
    """

    def __init__(self, seam: Seam, cache, prompt_tokens: int):
        t0 = time.perf_counter()
        seam.bind_thread()
        self.seam = seam
        self.cache = cache
        lay = seam.layout
        n = int(cache.num_blocks)
        self.prompt_blocks = -(-int(prompt_tokens) // seam.tpb)
        self.released = 0
        for lg in lay.window_groups:
            self.released += int(cache.release_block_pages(lg, 0, n))
        for lg in lay.fa_groups:
            self.released += int(cache.release_block_pages(lg, self.prompt_blocks, n))
        #: FA slots of the prompt's blocks, read once (the pages cannot move while held on a GPU-only manager).
        self.fa_slots = {
            lg: np.asarray(cache.get_base_page_indices(lg), dtype=np.int64)[
                : self.prompt_blocks
            ].copy()
            for lg in lay.fa_groups
        }
        #: FA blocks [0, kept) still held; ``release_some`` lowers it from the end.
        self.kept = self.prompt_blocks
        seam._t("request_hold", t0)

    def release_some(self, max_blocks: int) -> int:
        """Release up to ``max_blocks`` FA pages from the end of what is held, one manager call: a caller with a per
        step budget lets a chain go over several steps instead of in one ``close``. Returns the FA blocks still
        held; at 0 the cache is closed."""
        t0 = time.perf_counter()
        self.seam.bind_thread()
        if self.cache is not None and self.kept > 0:
            lo = max(0, self.kept - int(max_blocks))
            for lg in self.seam.layout.fa_groups:
                self.cache.release_block_pages(lg, lo, self.kept)
            self.kept = lo
        if self.kept == 0:
            self.close()
        self.seam._t("request_hold_release_some", t0)
        return self.kept

    def close(self) -> None:
        t0 = time.perf_counter()
        if self.cache is not None:
            self.cache.close()
            self.cache = None
        self.seam._t("request_hold_close", t0)
