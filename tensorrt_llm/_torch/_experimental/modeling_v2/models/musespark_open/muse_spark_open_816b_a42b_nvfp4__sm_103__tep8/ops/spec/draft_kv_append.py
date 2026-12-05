# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter's paged context-K/V append of every layer in one launch.

``DFlashWorker._store_context_kv_paged`` (``speculative/dflash.py``) stores a decode step's
``K + 1`` projected target rows per request into the drafter's paged context (the KV cache
manager's pages, HND) with, per drafter layer, ``k[:, layer].contiguous()``,
``v[:, layer].contiguous()`` and flashinfer's ``append_paged_kv_cache``
(``AppendPagedKVCacheKernel``), after casting the rows and positions to int32: two casts plus
three launches per layer, seventeen launches for the five layers of the MuseSpark drafter, on the
``context_kv_fork`` side chain the drafter waits for.

``DraftKvAppend`` writes the same elements to the same addresses in one launch, one program per
(token, layer): token ``i`` of layer ``l`` goes, for every head ``h``, to
``pool_l[kv_indices[p // page], 0 / 1, h, p % page, :]`` with
``p = kv_indptr[int32(rows[i])] * page + int32(positions[i])`` -- flashinfer's
``paged_kv.page_size.divmod(indptr[batch_indices[i]] * page_size + positions[i])`` and
``get_k_ptr`` / ``get_v_ptr`` (HND), the K and V rows read in place from ``k`` / ``v`` instead of
from their contiguous copies. Copies only (no arithmetic on the values), so the bytes are the
built-in's. As in the built-in, tokens that share a destination (columns clamped to a request's
last allocated slot) overwrite it in an unspecified order.

Default off (``ENV``). ``CHECK_ENV`` keeps the built-in store and then reads back, with the
launch's own addressing, every element the launch would have written, and counts on the device
the steps (and elements) that differ; tokens sharing a destination with another token are not
compared (their winner is unspecified on both paths) and counted apart.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
import types
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper
from tensorrt_llm.logger import logger

from .drafter_step_prep import MAX_LAYERS, pool_geometry

#: ``1`` runs the drafter's paged context-K/V append of a decode step's side chain as one launch.
ENV = "MUSESPARK_OPEN_TEP8_DRAFT_KV_APPEND_FUSED"
ENABLED = os.environ.get(ENV, "0") == "1"
#: ``1`` (with ``ENV``) keeps the built-in append and compares the launch's addressing and bytes to it.
CHECK_ENV = "MUSESPARK_OPEN_TEP8_DRAFT_KV_APPEND_FUSED_CHECK"
CHECK = ENABLED and os.environ.get(CHECK_ENV, "0") == "1"
#: Seconds between two reads of the check counters (logged when they change).
CHECK_LOG_S = 30.0
#: Tokens one call takes (the CHECK duplicate scan holds them in one block).
MAX_TOKENS = 1024


@triton.jit
def _layer_offset(layer, o0, o1, o2, o3, o4, o5, o6, o7):
    offset = o0
    offset = tl.where(layer == 1, o1, offset)
    offset = tl.where(layer == 2, o2, offset)
    offset = tl.where(layer == 3, o3, offset)
    offset = tl.where(layer == 4, o4, offset)
    offset = tl.where(layer == 5, o5, offset)
    offset = tl.where(layer == 6, o6, offset)
    offset = tl.where(layer == 7, o7, offset)
    return offset


@triton.jit
def _bits(x, ELEM_BITS: tl.constexpr):
    """``x``'s bits as an integer of its width (a NaN compares by its payload)."""
    if ELEM_BITS == 8:
        return x.to(tl.int8, bitcast=True)
    elif ELEM_BITS == 16:
        return x.to(tl.int16, bitcast=True)
    else:
        return x.to(tl.int32, bitcast=True)


@triton.jit
def _draft_kv_append_kernel(
    k_ptr,
    v_ptr,
    k_token,
    k_layer,
    k_head,
    v_token,
    v_layer,
    v_head,
    rows_ptr,
    rows_stride,
    positions_ptr,
    positions_stride,
    indices_ptr,
    indptr_ptr,
    pool_ptr,
    pool_page,
    pool_kv,
    pool_head,
    pool_entry,
    page_size,
    tokens,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    stats_ptr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS_P2: tl.constexpr,
    DIM_P2: tl.constexpr,
    CHECK: tl.constexpr,
    TOKENS_P2: tl.constexpr,
    ELEM_BITS: tl.constexpr,
):
    """Token ``t``, layer ``l``: ``pool_l[page, 0 / 1, h, entry, :] = k / v[t, l, h, :]``.

    ``CHECK``: instead of storing, compare ``pool_l`` at those addresses with ``k`` / ``v``;
    ``stats[0] +=`` differing elements, ``stats[1] +=`` tokens skipped for a shared destination.
    """
    t = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    # append_paged_kv_cache(batch_indices=rows.to(int32), positions=positions.to(int32), ...).
    batch = tl.load(rows_ptr + t * rows_stride).to(tl.int32)
    position = tl.load(positions_ptr + t * positions_stride).to(tl.int32)
    # page_size.divmod(indptr[batch] * page_size + position): page_iter, entry_idx.
    linear = tl.load(indptr_ptr + batch).to(tl.int64) * page_size + position.to(tl.int64)
    page = tl.load(indices_ptr + linear // page_size).to(tl.int64)
    entry = linear % page_size
    dest = pool_ptr + _layer_offset(layer, o0, o1, o2, o3, o4, o5, o6, o7)
    dest = dest + page * pool_page + entry * pool_entry
    h = tl.arange(0, HEADS_P2)[:, None]
    d = tl.arange(0, DIM_P2)[None, :]
    inside = (h < HEADS) & (d < HEAD_DIM)
    k = tl.load(k_ptr + t * k_token + layer * k_layer + h * k_head + d, mask=inside)
    v = tl.load(v_ptr + t * v_token + layer * v_layer + h * v_head + d, mask=inside)
    if CHECK:
        # A token whose (row, position) another token of the call shares: the winner is unspecified.
        others = tl.arange(0, TOKENS_P2)
        live = others < tokens
        other_rows = tl.load(rows_ptr + others * rows_stride, mask=live, other=0).to(tl.int32)
        other_pos = tl.load(positions_ptr + others * positions_stride, mask=live, other=0).to(
            tl.int32
        )
        shared = tl.sum(
            (live & (other_rows == batch) & (other_pos == position) & (others != t)).to(tl.int32),
            axis=0,
        )
        if shared == 0:
            got_k = tl.load(dest + h * pool_head + d, mask=inside)
            got_v = tl.load(dest + pool_kv + h * pool_head + d, mask=inside)
            bad = (_bits(got_k, ELEM_BITS) != _bits(k, ELEM_BITS)) & inside
            bad = bad | ((_bits(got_v, ELEM_BITS) != _bits(v, ELEM_BITS)) & inside)
            tl.atomic_add(stats_ptr, tl.sum(tl.sum(bad.to(tl.int32), axis=1), axis=0))
        else:
            tl.atomic_add(stats_ptr + 1, 1)
    else:
        tl.store(dest + h * pool_head + d, k, mask=inside)
        tl.store(dest + pool_kv + h * pool_head + d, v, mask=inside)


def _p2(n: int) -> int:
    return triton.next_power_of_2(max(int(n), 1))


class DraftKvAppend(OpWrapper):
    """``DFlashWorker._store_context_kv_paged``'s per-layer paged appends (K and V) in one launch.

    ``k`` / ``v``: ``[tokens, layers, heads, head_dim]`` (unit stride along ``head_dim``);
    ``rows`` / ``positions``: ``[tokens]`` integers, any stride (the built-in's ``batch_indices`` /
    ``positions`` before their int32 cast, which also makes them contiguous); ``kv_indices`` /
    ``kv_indptr``: the int32 page list and its per-row offsets (``_ctx_paged_index_args``);
    ``pool``: the per-layer ``[pages, 2, heads, page, head_dim]`` views (HND). ``stats`` (the
    check's read-back only): an int32 ``[2]`` it adds to.
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: the drafter context's page list and offsets (read). One program per
    (token, layer); a ``[heads, head_dim]`` tile each for K and V. JIT-compiled per (heads,
    head_dim, check). No programmatic-dependent-launch attributes.

    Call site: ``ContextKvFork.side_chain`` (``kernels/context_kv_fork/fork.py``) under
    ``MUSESPARK_OPEN_TEP8_DRAFT_KV_APPEND_FUSED``: the worker's ``_store_context_kv_paged`` while the
    side chain stores a decode step's context (``store_context_kv_paged``).

    Numerics: copies only, bitwise the built-in appends (the reference).

    Hard limits
      at most 8 layers sharing one geometry (``drafter_step_prep.pool_geometry``); tokens <= 1024.

    Not certified: torch.compile.
    """

    def __call__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_indptr: torch.Tensor,
        pool,
        stats: Optional[torch.Tensor] = None,
    ) -> None:
        geometry = pool_geometry(pool)
        first, offsets, s_page, s_kv, s_head, s_entry, heads, head_dim = geometry
        tokens, layers = k.shape[0], k.shape[1]
        if tokens == 0:
            return
        check = stats is not None
        _draft_kv_append_kernel[(tokens, layers)](
            k,
            v,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            rows,
            rows.stride(0),
            positions,
            positions.stride(0),
            kv_indices,
            kv_indptr,
            first,
            s_page,
            s_kv,
            s_head,
            s_entry,
            int(first.shape[3]),
            tokens,
            *offsets,
            stats if check else rows,
            HEADS=heads,
            HEAD_DIM=head_dim,
            HEADS_P2=_p2(heads),
            DIM_P2=_p2(head_dim),
            CHECK=check,
            TOKENS_P2=_p2(tokens) if check else 1,
            ELEM_BITS=8 * first.element_size(),
            num_warps=1 if heads * head_dim <= 256 else 4,
        )

    def reference(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_indptr: torch.Tensor,
        pool,
        stats: Optional[torch.Tensor] = None,
    ) -> None:
        """flashinfer's ``AppendPagedKVCacheKernel`` element for element, per layer (HND); ``stats``
        is ignored. Destinations shared by several tokens take the last token's row here."""
        layers = list(pool.unbind(0)) if isinstance(pool, torch.Tensor) else list(pool)
        rows_i32 = rows.to(torch.int32)
        positions_i32 = positions.to(torch.int32)
        page_size = layers[0].shape[3]
        linear = kv_indptr.long()[rows_i32.long()] * page_size + positions_i32.long()
        pages = kv_indices.long()[linear // page_size]
        entries = linear % page_size
        for layer_idx, cache in enumerate(layers):
            append_key = k[:, layer_idx].contiguous()
            append_value = v[:, layer_idx].contiguous()
            for i in range(append_key.shape[0]):
                cache[pages[i], 0, :, entries[i], :] = append_key[i]
                cache[pages[i], 1, :, entries[i], :] = append_value[i]

    def is_valid(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_indptr: torch.Tensor,
        pool,
        stats: Optional[torch.Tensor] = None,
    ) -> None:
        assert unsupported_reason(k, v, rows, positions, kv_indices, kv_indptr, pool) is None


draft_kv_append = DraftKvAppend()


def unsupported_reason(k, v, rows, positions, kv_indices, kv_indptr, pool) -> Optional[str]:
    """Why the launch does not reproduce the built-in appends for these operands, or None."""
    if v is None:
        return "a single-latent (K only) context"
    geometry = pool_geometry(pool)
    if geometry is None:
        return "the context pool's layers do not share one geometry"
    first, _, _, _, _, _, heads, head_dim = geometry
    if not (isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        return "K / V are not tensors"
    if k.dim() != 4 or tuple(k.shape) != tuple(v.shape):
        return "K / V are not [tokens, layers, heads, head_dim] of one shape"
    tokens, layers = k.shape[0], k.shape[1]
    if not 1 <= tokens <= MAX_TOKENS:
        return f"{tokens} tokens, outside 1..{MAX_TOKENS}"
    count = pool.shape[0] if isinstance(pool, torch.Tensor) else len(pool)
    if layers != count or layers > MAX_LAYERS:
        return f"{layers} K/V layers for {count} pool layers"
    if (k.shape[2], k.shape[3]) != (heads, head_dim):
        return "K / V heads or head dim differ from the pool's"
    if k.dtype != first.dtype or v.dtype != first.dtype:
        return "K / V are not the pool's dtype"
    if first.element_size() not in (1, 2, 4):
        return f"{first.element_size()}-byte pool elements"
    if k.stride(3) != 1 or v.stride(3) != 1:
        return "K / V rows are not unit-stride along head_dim"
    if k.device != first.device or v.device != first.device:
        return "K / V are not on the pool's device"
    for name, t in (("rows", rows), ("positions", positions)):
        if not (
            isinstance(t, torch.Tensor)
            and t.dim() == 1
            and t.numel() == tokens
            and t.dtype in (torch.int32, torch.int64)
            and t.device == first.device
        ):
            return f"{name} is not a [tokens] integer vector on the pool's device"
    for name, t in (("kv_indices", kv_indices), ("kv_indptr", kv_indptr)):
        if not (
            isinstance(t, torch.Tensor)
            and t.dim() == 1
            and t.dtype == torch.int32
            and t.is_contiguous()
            and t.device == first.device
        ):
            return f"{name} is not a contiguous int32 vector on the pool's device"
    return None


class Check:
    """``CHECK_ENV``: device counters (steps, differing steps, differing elements, skipped tokens) mirrored
    to pinned host memory without a sync; a daemon thread logs them every ``CHECK_LOG_S`` when they change.
    Built outside any capture (a capture would replay the zero fill)."""

    def __init__(self, device: torch.device) -> None:
        self.dev = torch.zeros(4, dtype=torch.int64, device=device)
        self.host = torch.zeros(4, dtype=torch.int64, pin_memory=True)
        threading.Thread(target=self._loop, name="draft-kv-append-check", daemon=True).start()

    def _loop(self) -> None:
        seen = None
        while True:
            time.sleep(CHECK_LOG_S)
            values = tuple(self.host.tolist())
            if values != seen:
                seen = values
                logger.info(
                    f"[musespark_open] draft_kv_append check: {values[1]} of {values[0]} steps differ from the "
                    f"built-in appends ({values[2]} elements; {values[3]} tokens sharing a destination not compared)"
                )

    def count(self, stats: torch.Tensor) -> None:
        self.dev[0] += 1
        self.dev[1] += (stats[0] > 0).long()
        self.dev[2:4] += stats.long()
        self.host.copy_(self.dev, non_blocking=True)


_CHECKER: Optional[Check] = None
_LOGGED: set = set()


def checker(device: Optional[torch.device] = None) -> Optional[Check]:
    """The process's ``Check`` (built on the first call with a device, outside a capture), or None."""
    global _CHECKER
    if (
        _CHECKER is None
        and CHECK
        and device is not None
        and not torch.cuda.is_current_stream_capturing()
    ):
        _CHECKER = Check(device)
    return _CHECKER


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[musespark_open] draft_kv_append: {message}")


def _builtin_store(worker):
    """The worker class's ``_store_context_kv_paged`` (the built-in unless a class overrides it)."""
    return types.MethodType(type(worker)._store_context_kv_paged, worker)


def store_context_kv_paged(worker, k, v, rows, positions) -> None:
    """``DFlashWorker._store_context_kv_paged`` with its per-layer appends as one launch.

    The built-in method when the worker's own is not ``DFlashWorker``'s, its append is not
    flashinfer's, or the operands are not ones the launch reproduces (``unsupported_reason``).
    """
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    builtin = _builtin_store(worker)
    reason = None
    if type(worker)._store_context_kv_paged is not DFlashWorker._store_context_kv_paged:
        reason = f"the worker class {type(worker).__name__} overrides _store_context_kv_paged"
    elif type(worker)._ctx_paged_index_args is not DFlashWorker._ctx_paged_index_args:
        reason = f"the worker class {type(worker).__name__} overrides _ctx_paged_index_args"
    else:
        append = worker._get_ctx_paged_append()
        if getattr(append, "__name__", None) != "append_paged_kv_cache" or not getattr(
            append, "__module__", ""
        ).startswith("flashinfer"):
            reason = "the paged append is not flashinfer's append_paged_kv_cache"
    kv_indices = kv_indptr = None
    if reason is None:
        # The built-in's index arguments, as it takes them (a flatten copy only if the table is not
        # contiguous, as there).
        kv_indices, kv_indptr = worker._ctx_paged_index_args()
        reason = unsupported_reason(
            k, v, rows, positions, kv_indices, kv_indptr, worker._ctx_kv_buf
        )
    if reason is not None:
        _log_once(reason, f"the built-in appends on this step: {reason}")
        return builtin(k, v, rows, positions)
    if CHECK:
        check = checker()
        builtin(k, v, rows, positions)
        if check is None:
            _log_once("nochecker", "no check counters (first step under a capture); not compared")
            return None
        stats = torch.zeros(2, dtype=torch.int32, device=k.device)
        draft_kv_append(k, v, rows, positions, kv_indices, kv_indptr, worker._ctx_kv_buf, stats)
        check.count(stats)
        _log_once("check", "the built-in appends, compared with the one-launch addressing")
        return None
    draft_kv_append(k, v, rows, positions, kv_indices, kv_indptr, worker._ctx_kv_buf)
    _log_once(
        "on",
        f"the paged context-K/V append of {k.shape[1]} layers in one launch (side chain)",
    )
    return None


@contextlib.contextmanager
def scope(worker):
    """``worker._store_context_kv_paged`` is ``store_context_kv_paged`` for the duration.

    An instance attribute set and removed around one call on the host: nothing else observes it
    (``drafter_step_prep``'s method checks run at the fork point, before the side chain).
    """
    name = "_store_context_kv_paged"
    had = name in worker.__dict__
    previous = worker.__dict__.get(name)
    if CHECK and _CHECKER is None and not torch.cuda.is_current_stream_capturing():
        checker(torch.device("cuda", torch.cuda.current_device()))
    worker.__dict__[name] = types.MethodType(store_context_kv_paged, worker)
    try:
        yield
    finally:
        if had:
            worker.__dict__[name] = previous
        else:
            worker.__dict__.pop(name, None)
