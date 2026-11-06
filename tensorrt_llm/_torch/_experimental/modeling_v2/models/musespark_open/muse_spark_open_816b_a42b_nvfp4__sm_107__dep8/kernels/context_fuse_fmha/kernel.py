# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FUSE kernel choice of the context route: its per-call decision, device tables, ``prepare`` and
``attend``.

A kernel choice of ``kernels/context_gen_fmha`` is an object with ``name``, ``prepare(lib, params)``
and ``attend(lib, params, prepared)``, run by ``library.Dep8ContextFmha.run_context`` between the
engine's context preprocess and postprocess calls. ``BoundFuse`` is that object for one call's
lengths:

* ``prepare``: the engine's own context preprocess (``library.engine_context_preprocess``: the K/V
  append into the paged cache, the e4m3 queries, the scale words ``{s, c}``, the layer's pool view
  and page table -- every byte it writes is the built-in's), then ``fold_q8`` from the same fused
  BF16 operand: ``e4m3(Q * c)`` and ``{s / c, 1}``, reading ``c`` from the preprocess's device word;
* ``attend``: ``context_fuse_fmha`` on the folded queries, the preprocess's pool view and page table,
  the call's request and unit tables, into the engine's output rows.

The request and unit tables depend on the call's lengths only. ``FuseKernel.decide`` builds them on
the host once per length tuple (the 16 global layers of a step share them), copies them to the device
from pinned memory without a sync, and keeps the last few in a small cache.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Any, Optional, Tuple

import torch

from ...dispatch import TAG
from ..context_gen_fmha.library import Prepared, engine_context_preprocess
from . import route as _route

#: Length tuples whose decision (and tables) are kept.
CACHE_ENTRIES = 8


@dataclasses.dataclass
class FusePrepared:
    """What ``BoundFuse.prepare`` hands ``attend``: the engine preprocess's operands, the folded queries
    and their scale words."""

    base: Prepared
    q: torch.Tensor
    bmm1: torch.Tensor


class BoundFuse:
    """FUSE for one call's lengths (the kernel choice the context route arms)."""

    def __init__(self, kernel: "FuseKernel", tokens: int, reqs: torch.Tensor, units: torch.Tensor) -> None:
        self.kernel = kernel
        self.name = kernel.name
        self.tokens = tokens
        self.reqs = reqs
        self.units = units

    def prepare(self, lib: Any, params: Any) -> FusePrepared:
        base = engine_context_preprocess(lib, params)
        if not base.fp8_context_fmha or base.bmm1_scale is None or base.bmm2_scale is None or base.window_left != -1:
            raise RuntimeError(
                f"{TAG} dep8 context_fuse_fmha: FUSE takes FP8 context attention without a window "
                f"(fp8 {base.fp8_context_fmha}, window_left {base.window_left})"
            )
        if params.num_tokens != self.tokens:
            raise RuntimeError(
                f"{TAG} dep8 context_fuse_fmha: the call has {params.num_tokens} tokens, its lengths {self.tokens}"
            )
        source = params.qkv_input if params.qkv_input is not None else params.query_input
        q = torch.empty(self.tokens, _route.HEADS, 64, dtype=torch.float8_e4m3fn, device=source.device)
        words = torch.empty(2, dtype=torch.float32, device=source.device)
        self.kernel.fold(source, self.tokens, base.bmm1_scale, q, words, self.kernel.mma_k)
        return FusePrepared(base=base, q=q, bmm1=words)

    def attend(self, lib: Any, params: Any, prepared: FusePrepared) -> None:
        out = params.output
        rows = out.view(out.shape[0], -1)
        base = prepared.base
        layout_refusal = operand_layout_refusal(base.kv_pool, base.block_tables, rows)
        if layout_refusal is not None:
            raise RuntimeError(f"{TAG} dep8 context_fuse_fmha: {layout_refusal}")
        table = base.block_tables if base.block_tables.is_contiguous() else base.block_tables.contiguous()
        self.kernel.attend_op(
            prepared.q,
            base.kv_pool,
            table,
            self.reqs,
            self.units,
            prepared.bmm1,
            base.bmm2_scale,
            rows,
            self.kernel.mma_k,
        )


def operand_layout_refusal(kv_pool: torch.Tensor, block_tables: torch.Tensor, rows: torch.Tensor) -> Optional[str]:
    """Why the engine's operands are not the layout the kernel addresses, or None (host attributes only).

    The kernel's tensor map reads the pool as contiguous 32 KiB sub-pages ``[sub-pages, 16, 32, 64]`` from its base
    pointer, and the page table as int32 ``[B, 2, pages]`` rows of ``2 * pages`` entries (``attend`` hands it a contiguous
    copy if the engine's view is strided); a pool view of another stride would be read silently wrong, so an armed call
    with one raises instead.
    """
    sub_page = _route.KV_HEADS * 32 * 64
    if (
        kv_pool.element_size() != 1
        or kv_pool.dim() != 4
        or tuple(kv_pool.shape[1:]) != (_route.KV_HEADS, 32, 64)
        or tuple(kv_pool.stride()) != (sub_page, 32 * 64, 64, 1)
    ):
        return f"the pool view is {kv_pool.dtype} {tuple(kv_pool.shape)} strides {tuple(kv_pool.stride())}, not [n, 16, 32, 64] contiguous"
    if block_tables.dtype != torch.int32 or block_tables.dim() != 3 or block_tables.shape[1] != 2:
        return f"the page table is {block_tables.dtype} {tuple(block_tables.shape)}, not int32 [B, 2, pages]"
    if rows.dtype != torch.bfloat16 or rows.shape[1] != _route.HEADS * 64 or rows.stride(1) != 1:
        return f"the output rows are {rows.dtype} {tuple(rows.shape)}, not BF16 rows of 8,192 contiguous values"
    return None


class FuseKernel:
    """The FUSE kernel choice of every global layer of a rank: the op entries, the served MMA K, the
    device's SM count and the per-length-tuple decision cache."""

    def __init__(self, attend_op: Any, fold_op: Any, mma_k: int, sms: int) -> None:
        self.attend_op = attend_op
        self.fold = fold_op
        self.mma_k = mma_k
        self.sms = sms
        self.name = "fuse_k64" if mma_k == 64 else "fuse"
        self._cache: "collections.OrderedDict[Tuple, Optional[BoundFuse]]" = collections.OrderedDict()

    def decide(self, q_lens: Tuple[int, ...], kv_lens: Tuple[int, ...], tokens: int) -> Optional[BoundFuse]:
        """The bound choice for a call with these lengths, or None (the cost model declines)."""
        key = (q_lens, kv_lens)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        bound = None
        if sum(q_lens) == tokens and _route.prefers_fuse(q_lens, kv_lens, self.sms, self.mma_k):
            from ...ops.attention.context_fuse_fmha import tables

            reqs, units = tables(q_lens, kv_lens)
            device = torch.device("cuda", torch.cuda.current_device())
            bound = BoundFuse(
                self,
                tokens,
                reqs.pin_memory().to(device, non_blocking=True),
                units.pin_memory().to(device, non_blocking=True),
            )
        self._cache[key] = bound
        while len(self._cache) > CACHE_ENTRIES:
            self._cache.popitem(last=False)
        return bound


def warm_up(attend_op: Any, fold_op: Any, mma_k: int) -> None:
    """One call of each kernel on a tiny synthetic layer (one request of 32 new tokens on 32 cached
    ones), so the first served call does not load the module, set the kernel's shared-memory limit or
    find the tensor-map encoder; synchronizes the device. The output is checked to be finite.

    Runs with the current torch dispatch modes disabled: the engine constructs the model under
    ``MetaInitMode`` (``pyexecutor/model_loader.py``), a ``TorchDispatchMode`` that turns every
    ``torch.empty`` / ``empty_like`` into a meta tensor. The launches below go through ``ctypes`` with
    raw data pointers, and a meta tensor's is null: the kernels would write through it (a CUDA illegal
    address on every rank at construction, as the served build of this path showed). The synthetic tensors
    are this call's own and freed on return, so the model's construction mode is unaffected.
    """
    from torch.utils._python_dispatch import _disable_current_modes

    with _disable_current_modes():
        _warm_up(attend_op, fold_op, mma_k)


def _warm_up(attend_op: Any, fold_op: Any, mma_k: int) -> None:
    from ...ops.attention.context_fuse_fmha import tables

    device = torch.device("cuda", torch.cuda.current_device())
    tokens = 32
    qkv = torch.zeros(tokens, (_route.HEADS + 2 * _route.KV_HEADS) * 64, dtype=torch.bfloat16, device=device)
    words = torch.tensor([0.125, 0.125 * 1.4426950408889634], dtype=torch.float32, device=device)
    q = torch.empty(tokens, _route.HEADS, 64, dtype=torch.float8_e4m3fn, device=device)
    fold_words = torch.empty(2, dtype=torch.float32, device=device)
    fold_op(qkv, tokens, words, q, fold_words, mma_k)
    pool = torch.zeros(4, _route.KV_HEADS, 32, 64, dtype=torch.float8_e4m3fn, device=device)
    table = torch.tensor([[[0, 2], [1, 3]]], dtype=torch.int32, device=device)
    reqs, units = tables([tokens], [2 * tokens])
    out = torch.full((tokens, _route.HEADS * 64), float("nan"), dtype=torch.bfloat16, device=device)
    attend_op(q, pool, table, reqs.to(device), units.to(device), fold_words,
              torch.ones(1, dtype=torch.float32, device=device), out, mma_k)
    torch.cuda.synchronize(device)
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError(f"{TAG} dep8 context_fuse_fmha: the warm-up call left non-finite rows")
