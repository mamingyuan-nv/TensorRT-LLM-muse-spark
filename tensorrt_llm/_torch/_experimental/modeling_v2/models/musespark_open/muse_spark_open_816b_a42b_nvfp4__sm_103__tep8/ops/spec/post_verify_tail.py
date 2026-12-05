# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash rejection verify: the step's integer bookkeeping after the chain kernel in one launch.

On a decode step that verifies the drafts by rejection sampling, the built-in worker spends about
twenty torch launches on a handful of integers between the chain kernel
(``flashinfer.sampling.chain_speculative_sampling``) and the drafter's input preparation:

* ``rejection_sampling_one_model`` (``speculative/interface.py``): ``emitted + 1``;
* ``SpecWorkerBase._sample_and_accept_draft_tokens_rejection``: the ``torch.ones`` count fill, the
  forced-acceptance draft copy ``gen_accepted[:, 1:K + 1].copy_(drafts)`` and the two row copies
  ``accepted_tokens[0:] = gen_accepted`` / ``num_accepted_tokens[0:] = gen_num_accepted``;
* ``SpecWorkerBase._apply_force_accepted_tokens`` under a fractional forced rate: the counter bump,
  ``arange``, two multiplies, the add, the mask, the pool gather, the fp32 compare, the cast, the
  add, the clamp and the row copy;
* ``DFlashWorker._prepare_attn_metadata_for_dflash``: ``prepare_for_spec_dec``'s clone of
  ``_seq_lens_cuda``;
* ``DFlashWorker._prepare_kv_for_draft_forward``: ``1 - num_accepted`` (the KV-length rewind) and
  ``kv_lens_cuda[0:g] += 1``.

``PostVerifyTail`` writes every one of those values in one single-program launch, each after the
values it depends on. ``PostVerifyKvPrep`` is its last part alone (the ``_seq_lens_cuda`` copy, the
rewind and the bump) for a step whose counts another kernel produced (the sharded verify, which
folds the forced acceptance into its own kernels). Integer arithmetic plus the forced override's one
fp32 comparison of a pool value against the fractional rate (as torch compares an fp32 tensor with a
Python float), so every output is bitwise the built-in one.

Default off (``ENV``); ``CHECK_ENV`` also runs the built-in statements and counts on the device the
steps whose outputs differ (``Check``).
"""

from __future__ import annotations

import os
import threading
import time
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper
from tensorrt_llm.logger import logger

from .dflash_accept import COUNTER_STRIDE, FORCE_FIXED, FORCE_FRACTIONAL, FORCE_NONE, SLOT_STRIDE

#: ``1`` runs the rejection verify's bookkeeping as ``post_verify_tail`` / ``post_verify_kv_prep``.
ENV = "MUSESPARK_OPEN_TEP8_POST_VERIFY_FUSED"
ENABLED = os.environ.get(ENV, "0") == "1"
#: ``1`` (with ``ENV``) also runs the built-in statements and counts, on the device, the differing steps.
CHECK_ENV = "MUSESPARK_OPEN_TEP8_POST_VERIFY_FUSED_CHECK"
CHECK = ENABLED and os.environ.get(CHECK_ENV, "0") == "1"
#: Seconds between two reads of the check counters (logged when they change).
CHECK_LOG_S = 30.0

#: Generation requests one launch takes (one ``[requests, K + 1]`` tile).
MAX_REQUESTS = 64
#: Largest draft length (one block of ``K + 1`` columns).
MAX_DRAFT_LEN = 63
#: Elements of ``_seq_lens_cuda`` copied per loop iteration.
SEQ_BLOCK = 512


@triton.jit
def _post_verify_kernel(
    verify_ptr,
    emitted_ptr,
    draft_ptr,
    draft_row_stride,
    accepted_ptr,
    num_accepted_ptr,
    pool_ptr,
    counter_ptr,
    num_gens,
    base_total,
    max_total,
    frac,
    seq_lens_ptr,
    seq_lens_copy_ptr,
    seq_lens_numel,
    rewind_ptr,
    kv_lens_ptr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    GENS: tl.constexpr,
    TAIL: tl.constexpr,
    COPY_DRAFTS: tl.constexpr,
    FORCE: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POOL_MASK: tl.constexpr,
    COPY_SEQ_LENS: tl.constexpr,
    HAS_KV: tl.constexpr,
    SEQ_BLOCK: tl.constexpr,
):
    gens = tl.arange(0, GENS)
    in_gen = gens < num_gens
    # prepare_for_spec_dec's clone of _seq_lens_cuda: a graph input, read only.
    if COPY_SEQ_LENS:
        for start in range(0, seq_lens_numel, SEQ_BLOCK):
            idx = start + tl.arange(0, SEQ_BLOCK)
            keep = idx < seq_lens_numel
            tl.store(seq_lens_copy_ptr + idx, tl.load(seq_lens_ptr + idx, mask=keep), mask=keep)
    if TAIL:
        cols = tl.arange(0, BLOCK)
        row_width = K + 1
        in_row = cols < row_width
        tile = in_gen[:, None] & in_row[None, :]
        offsets = gens[:, None] * row_width + cols[None, :]
        # gen_accepted: the chain kernel's [g, K + 1] tokens.
        tokens = tl.load(verify_ptr + offsets, mask=tile, other=0)
        if COPY_DRAFTS:
            # gen_accepted[:, 1:K + 1].copy_(draft_tokens.to(torch.int32)).
            drafts = tl.load(
                draft_ptr + gens[:, None] * draft_row_stride + (cols[None, :] - 1),
                mask=in_gen[:, None] & (cols >= 1)[None, :] & in_row[None, :],
                other=0,
            )
            tokens = tl.where((cols >= 1)[None, :], drafts.to(tl.int32), tokens)
        # accepted_tokens[0:] = gen_accepted.
        tl.store(accepted_ptr + offsets, tokens.to(tl.int32), mask=tile)
        if FORCE == 0:
            # num_accepted_tokens[0:] = emitted + 1.
            emitted = tl.load(emitted_ptr + gens, mask=in_gen, other=0)
            accepted = emitted + 1
        elif FORCE == 1:
            accepted = tl.zeros([GENS], dtype=tl.int32) + base_total
        else:
            # One bump per call, before any request reads it: every warp reads the counter
            # before any writes it back.
            counter = tl.load(counter_ptr).to(tl.int64) + 1
            tl.debug_barrier()
            tl.store(counter_ptr, counter)
            index = (counter * COUNTER_STRIDE + gens.to(tl.int64) * SLOT_STRIDE) & POOL_MASK
            draw = tl.load(pool_ptr + index, mask=in_gen, other=1.0)
            accepted = tl.minimum(base_total + (draw < frac).to(tl.int32), max_total)
        accepted = accepted.to(tl.int32)
        tl.store(num_accepted_ptr + gens, accepted, mask=in_gen)
    else:
        accepted = tl.load(num_accepted_ptr + gens, mask=in_gen, other=0)
    if HAS_KV:
        # _prepare_kv_for_draft_forward: the rewind, then kv_lens_cuda[0:g] += 1.
        tl.store(rewind_ptr + gens, 1 - accepted, mask=in_gen)
        kv = tl.load(kv_lens_ptr + gens, mask=in_gen, other=0)
        tl.store(kv_lens_ptr + gens, kv + 1, mask=in_gen)


def _p2(n: int) -> int:
    return triton.next_power_of_2(max(int(n), 1))


def _warps(gens: int, block: int) -> int:
    return 1 if gens * block <= 256 else 4


class PostVerify(NamedTuple):
    """What one ``post_verify_tail`` launch writes (``g`` generation requests, ``K`` drafts)."""

    #: ``[g, K + 1]`` int32, the built-in ``accepted_tokens``.
    accepted: torch.Tensor
    #: ``[g]`` int32, the built-in ``num_accepted_tokens``.
    num_accepted: torch.Tensor
    #: ``_seq_lens_cuda``'s saved copy (``prepare_for_spec_dec``), or None if not asked for.
    seq_lens_copy: Optional[torch.Tensor]
    #: ``[g]`` int32, ``1 - num_accepted`` (``_kv_rewind_amount``), or None without ``kv_lens``.
    rewind: Optional[torch.Tensor]


def _check_force(force_mode: int, pool, counter) -> None:
    assert force_mode in (FORCE_NONE, FORCE_FIXED, FORCE_FRACTIONAL), (
        f"unknown force_mode {force_mode}"
    )
    if force_mode == FORCE_FRACTIONAL:
        assert pool is not None and pool.dtype == torch.float32 and pool.dim() == 1
        assert pool.numel() & (pool.numel() - 1) == 0, "the pool length must be a power of two"
        assert counter is not None and counter.dtype == torch.int64 and counter.numel() == 1


def _check_prep(seq_lens, kv_lens, gens: int) -> None:
    if seq_lens is not None:
        assert seq_lens.is_contiguous(), "seq_lens is copied as a flat buffer"
    if kv_lens is not None:
        assert not kv_lens.dtype.is_floating_point and kv_lens.is_contiguous()
        assert kv_lens.numel() >= gens


class PostVerifyTail(OpWrapper):
    """The rejection verify's bookkeeping after the chain kernel, for a generation-only step.

    Inputs: the chain kernel's ``[g, K + 1]`` int32 tokens and ``[g]`` int32 emitted-draft counts,
    the ``[g, K]`` drafts, ``copy_drafts`` (the built-in's ``force_num_accepted_tokens != 0``), the
    forced-acceptance plan (``dflash_accept``'s modes: ``FORCE_FIXED`` sets every count to
    ``base_total``; ``FORCE_FRACTIONAL`` bumps ``counter`` once and sets request ``i``'s count to
    ``min(base_total + (pool[(counter * 6007 + i * 1009) & (len(pool) - 1)] < frac), max_total)``,
    ``frac`` compared in fp32), and optionally the attention metadata's ``_seq_lens_cuda`` (copied)
    and ``kv_lens_cuda`` (the rewind ``1 - count`` computed, ``+= 1`` on its first ``g`` entries in
    place). Returns a ``PostVerify``.
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: the attention metadata's ``_seq_lens_cuda`` (read) and ``kv_lens_cuda``
    (read-modify-write); the forced-acceptance counter (read-modify-write) and pool (read). One
    Triton program (grid 1), one ``[requests, K + 1]`` tile, JIT-compiled per (K, request block,
    force mode, buffer flags). No programmatic-dependent-launch attributes.

    Call site: ``SpecLoopFoldDFlashWorker._sample_and_accept_draft_tokens_rejection``
    (``kernels/verify_fold/post_verify.py``) under ``MUSESPARK_OPEN_TEP8_POST_VERIFY_FUSED``, right
    after the chain kernel, on generation-only uniform verify blocks outside the eager CUDA-graph
    warmup. The worker's ``_prepare_attn_metadata_for_dflash`` / ``_prepare_kv_for_draft_forward``
    take its copy and rewind instead of recomputing them.

    Numerics: integer results, bitwise the built-in statements (the reference), including the
    fractional override's fp32 ``pool[i] < frac`` (pass ``frac`` rounded to fp32).

    Hard limits
      1 <= g <= 64; 1 <= K <= 63; the pool length is a power of two.

    Not certified: torch.compile. CUDA-graph capture and replay are exercised by the test.
    """

    def __call__(
        self,
        verify_tokens: torch.Tensor,
        emitted: torch.Tensor,
        draft_tokens: torch.Tensor,
        copy_drafts: bool,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
        kv_lens: Optional[torch.Tensor],
    ) -> PostVerify:
        num_gens, k = draft_tokens.shape
        device = verify_tokens.device
        accepted = torch.empty((num_gens, k + 1), dtype=torch.int32, device=device)
        num_accepted = torch.empty((num_gens,), dtype=torch.int32, device=device)
        seq_lens_copy = None if seq_lens is None else torch.empty_like(seq_lens)
        rewind = (
            None if kv_lens is None else torch.empty((num_gens,), dtype=torch.int32, device=device)
        )
        fractional = force_mode == FORCE_FRACTIONAL
        block = _p2(k + 1)
        gens = _p2(num_gens)
        dummy = num_accepted
        _post_verify_kernel[(1,)](
            verify_tokens,
            emitted,
            draft_tokens,
            draft_tokens.stride(0),
            accepted,
            num_accepted,
            pool if fractional else dummy,
            counter if fractional else dummy,
            num_gens,
            base_total,
            max_total,
            frac,
            dummy if seq_lens is None else seq_lens,
            dummy if seq_lens is None else seq_lens_copy,
            0 if seq_lens is None else seq_lens.numel(),
            dummy if kv_lens is None else rewind,
            dummy if kv_lens is None else kv_lens,
            K=k,
            BLOCK=block,
            GENS=gens,
            TAIL=True,
            COPY_DRAFTS=bool(copy_drafts),
            FORCE=force_mode,
            COUNTER_STRIDE=COUNTER_STRIDE,
            SLOT_STRIDE=SLOT_STRIDE,
            POOL_MASK=(pool.numel() - 1) if fractional else 0,
            COPY_SEQ_LENS=seq_lens is not None,
            HAS_KV=kv_lens is not None,
            SEQ_BLOCK=SEQ_BLOCK,
            num_warps=_warps(gens, block),
        )
        return PostVerify(accepted, num_accepted, seq_lens_copy, rewind)

    def reference(
        self,
        verify_tokens: torch.Tensor,
        emitted: torch.Tensor,
        draft_tokens: torch.Tensor,
        copy_drafts: bool,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
        kv_lens: Optional[torch.Tensor],
    ) -> PostVerify:
        """The built-in statements on a batch with no context rows; bumps ``counter`` and ``kv_lens``
        in place like the op. ``verify_tokens`` is not modified (the built-in copies the drafts into
        the chain kernel's output, which nothing reads afterwards; here into a clone)."""
        num_contexts, batch_size = 0, draft_tokens.shape[0]
        runtime_draft_len = draft_tokens.shape[1]
        device = verify_tokens.device
        # _sample_and_accept_draft_tokens_rejection
        accepted_tokens = torch.empty(
            (batch_size, runtime_draft_len + 1), dtype=torch.int, device=device
        )
        num_accepted_tokens = torch.ones(batch_size, dtype=torch.int, device=device)
        gen_accepted = verify_tokens.clone()
        gen_num_accepted = emitted + 1  # rejection_sampling_one_model
        full_draft_tokens = draft_tokens.to(torch.int32).contiguous()
        if copy_drafts:
            gen_accepted[:, 1 : runtime_draft_len + 1].copy_(full_draft_tokens)
        accepted_tokens[num_contexts:] = gen_accepted
        num_accepted_tokens[num_contexts:] = gen_num_accepted
        # _apply_force_accepted_tokens
        if force_mode == FORCE_FIXED:
            num_accepted_tokens[num_contexts:] = base_total
        elif force_mode == FORCE_FRACTIONAL:
            num_gens = num_accepted_tokens.shape[0] - num_contexts
            counter += 1
            slot_ids = torch.arange(num_gens, device=device, dtype=torch.int64)
            indices = (counter * COUNTER_STRIDE + slot_ids * SLOT_STRIDE) & (pool.numel() - 1)
            rand = pool[indices]
            extra = (rand < frac).to(num_accepted_tokens.dtype)
            force_total_tokens = (base_total + extra).clamp_(max=max_total)
            num_accepted_tokens[num_contexts:] = force_total_tokens
        # _prepare_attn_metadata_for_dflash, _prepare_kv_for_draft_forward
        seq_lens_copy = None if seq_lens is None else seq_lens.clone()
        rewind = None
        if kv_lens is not None:
            rewind = 1 - num_accepted_tokens[num_contexts:batch_size]
            kv_lens[num_contexts:batch_size] += 1
        return PostVerify(accepted_tokens, num_accepted_tokens, seq_lens_copy, rewind)

    def is_valid(
        self,
        verify_tokens: torch.Tensor,
        emitted: torch.Tensor,
        draft_tokens: torch.Tensor,
        copy_drafts: bool,
        force_mode: int,
        base_total: int,
        max_total: int,
        frac: float,
        pool: Optional[torch.Tensor],
        counter: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
        kv_lens: Optional[torch.Tensor],
    ) -> None:
        assert draft_tokens.dim() == 2 and not draft_tokens.dtype.is_floating_point
        assert draft_tokens.stride(-1) == 1, "the drafts must have unit column stride"
        num_gens, k = draft_tokens.shape
        assert 1 <= num_gens <= MAX_REQUESTS, f"1..{MAX_REQUESTS} requests, got {num_gens}"
        assert 1 <= k <= MAX_DRAFT_LEN, f"K must be in [1, {MAX_DRAFT_LEN}], got {k}"
        assert verify_tokens.dtype == torch.int32 and verify_tokens.is_contiguous()
        assert tuple(verify_tokens.shape) == (num_gens, k + 1)
        assert (
            emitted.dtype == torch.int32 and emitted.is_contiguous() and emitted.numel() == num_gens
        )
        _check_force(force_mode, pool, counter)
        _check_prep(seq_lens, kv_lens, num_gens)


class PostVerifyKvPrep(OpWrapper):
    """``post_verify_tail``'s last part alone, on counts another kernel produced.

    Writes ``seq_lens`` into ``seq_lens_copy`` (``prepare_for_spec_dec``'s clone, allocated by the
    caller), returns the rewind ``1 - num_accepted`` (``num_accepted``'s dtype) and bumps
    ``kv_lens[0:g]`` by one in place.
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: the attention metadata's ``_seq_lens_cuda`` (read) and ``kv_lens_cuda``
    (read-modify-write). One Triton program (grid 1).

    Call site: ``SpecLoopFoldDFlashWorker._prepare_kv_for_draft_forward``
    (``kernels/verify_fold/post_verify.py``) under ``MUSESPARK_OPEN_TEP8_POST_VERIFY_FUSED``, on a
    generation-only step whose counts the sharded verify produced; its
    ``_prepare_attn_metadata_for_dflash`` swapped in the uncopied ``seq_lens_copy`` and nothing
    reads it before this launch.

    Numerics: integer results, bitwise the built-in statements (the reference).

    Hard limits
      1 <= g <= 64.

    Not certified: torch.compile.
    """

    def __call__(
        self,
        num_accepted: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_copy: torch.Tensor,
        kv_lens: torch.Tensor,
    ) -> torch.Tensor:
        num_gens = num_accepted.numel()
        rewind = torch.empty_like(num_accepted)
        gens = _p2(num_gens)
        _post_verify_kernel[(1,)](
            num_accepted,
            num_accepted,
            num_accepted,
            0,
            num_accepted,
            num_accepted,
            num_accepted,
            num_accepted,
            num_gens,
            0,
            0,
            0.0,
            seq_lens,
            seq_lens_copy,
            seq_lens.numel(),
            rewind,
            kv_lens,
            K=1,
            BLOCK=2,
            GENS=gens,
            TAIL=False,
            COPY_DRAFTS=False,
            FORCE=FORCE_NONE,
            COUNTER_STRIDE=COUNTER_STRIDE,
            SLOT_STRIDE=SLOT_STRIDE,
            POOL_MASK=0,
            COPY_SEQ_LENS=True,
            HAS_KV=True,
            SEQ_BLOCK=SEQ_BLOCK,
            num_warps=1,
        )
        return rewind

    def reference(
        self,
        num_accepted: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_copy: torch.Tensor,
        kv_lens: torch.Tensor,
    ) -> torch.Tensor:
        """The built-in statements (``num_contexts`` 0); writes ``seq_lens_copy`` and bumps ``kv_lens``."""
        num_contexts, batch_size = 0, num_accepted.numel()
        seq_lens_copy.copy_(seq_lens.clone())
        rewind = 1 - num_accepted[num_contexts:batch_size]
        kv_lens[num_contexts:batch_size] += 1
        return rewind

    def is_valid(
        self,
        num_accepted: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_copy: torch.Tensor,
        kv_lens: torch.Tensor,
    ) -> None:
        assert num_accepted.dim() == 1 and num_accepted.is_contiguous()
        assert not num_accepted.dtype.is_floating_point
        assert 1 <= num_accepted.numel() <= MAX_REQUESTS
        assert seq_lens.is_contiguous() and seq_lens_copy.is_contiguous()
        assert seq_lens_copy.dtype == seq_lens.dtype and seq_lens_copy.shape == seq_lens.shape
        _check_prep(seq_lens, kv_lens, num_accepted.numel())


post_verify_tail = PostVerifyTail()
post_verify_kv_prep = PostVerifyKvPrep()


def overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether the storage ranges two tensors span intersect (host-side pointer arithmetic)."""
    a0, b0 = a.data_ptr(), b.data_ptr()
    a1 = a0 + max(a.numel(), 1) * a.element_size()
    b1 = b0 + max(b.numel(), 1) * b.element_size()
    return a0 < b1 and b0 < a1


class Check:
    """``CHECK_ENV``: per-step comparison with the built-in statements, counted on the device.

    Counters (int64, device, mirrored to pinned host memory without a sync): tail steps, tail
    steps that differ, KV-prep steps, KV-prep steps that differ. A daemon thread logs them every
    ``CHECK_LOG_S`` when they change. Built eagerly (at install, outside any capture): a capture
    would replay the counters' zero fill.
    """

    def __init__(self, device: torch.device) -> None:
        self.dev = torch.zeros(4, dtype=torch.int64, device=device)
        self.host = torch.zeros(4, dtype=torch.int64, pin_memory=True)
        threading.Thread(target=self._loop, name="post-verify-check", daemon=True).start()

    def _loop(self) -> None:
        seen = None
        while True:
            time.sleep(CHECK_LOG_S)
            values = tuple(self.host.tolist())
            if values != seen:
                seen = values
                logger.info(
                    f"[musespark_open] post_verify_fused check: {values[1]} of {values[0]} tail steps and "
                    f"{values[3]} of {values[2]} KV-prep steps differ from the built-in statements"
                )

    def count(self, slot: int, bad: torch.Tensor) -> None:
        self.dev[2 * slot] += 1
        self.dev[2 * slot + 1] += bad.long()
        self.host.copy_(self.dev, non_blocking=True)


_CHECKER: Optional[Check] = None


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
