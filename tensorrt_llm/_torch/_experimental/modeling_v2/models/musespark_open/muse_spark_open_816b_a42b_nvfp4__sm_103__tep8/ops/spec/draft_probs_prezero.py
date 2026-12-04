# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sampled draft walk's ``draft_probs`` zeroing, issued at the prepare on a side stream.

A sampled DFlash 2 draft step zeroes the rows its walk writes, ``draft_probs[slots, :K, :vocab]
= 0`` (``DFlashWorker._sample_dflash2_block``; ``draft_probs_zero`` on the draft head's path),
right before the walk, at the end of the step: 45 / 90 / 135 / 175 MB of stores at 8 / 16 / 24 /
31 requests (K = 7, 202048 FP32 entries per row) on the critical path.

Nothing reads or writes those rows between this step's verify and the walk: the verify is their
last reader (it runs before the prepare), the drafter's layers and the draft head's lattice do
not touch them. So the forked prepare (``ContextKvForkDFlashWorker._fork_prepare``) issues the
same zeroing right after the verify on a side stream of its own (``fork``) and the walk waits for
it (``join``) instead of zeroing; the stores run under the drafter's layers. A program count of
``PROGRAMS`` keeps the side kernel to a few SMs' worth of resident threads, so the drafter's
kernels keep their SMs. The stores are the built-in's: +0.0 to exactly the elements
``draft_probs[slots, :K, :vocab]``; every other element untouched.

Default off (``ENV``). A step whose walk is not the zeroing this covers (another slots view,
another K or vocabulary) still waits for the side stream and then zeroes as before.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

#: ``1`` issues the zeroing at the forked prepare (``fork``) and has the walk wait for it (``join``).
ENV = "MUSESPARK_OPEN_TEP8_DRAFT_PROBS_PREZERO"
ENABLED = os.environ.get(ENV, "0") == "1"
#: Programs of the zeroing launch (each loops over its rows).
PROGRAMS = int(os.environ.get("MUSESPARK_OPEN_TEP8_DRAFT_PROBS_PREZERO_PROGRAMS", "16"))
#: FP32 entries one program stores per iteration (16 per thread at 4 warps).
BLOCK = 2048
#: The worker attribute holding the pending zeroing.
ATTR = "_draft_probs_prezero"


@triton.jit
def _prezero_kernel(
    probs_ptr,
    slots_ptr,
    stride_slot,
    stride_step,
    rows,
    steps,
    vocab,
    BLOCK: tl.constexpr,
    PROGRAMS: tl.constexpr,
):
    program = tl.program_id(0)
    zeros = tl.zeros([BLOCK], dtype=tl.float32)
    for row in range(program, rows, PROGRAMS):
        request = row // steps
        step = row - request * steps
        slot = tl.load(slots_ptr + request).to(tl.int64)
        base = probs_ptr + slot * stride_slot + step.to(tl.int64) * stride_step
        for start in range(0, vocab, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            tl.store(base + cols, zeros, mask=cols < vocab)


def launch(draft_probs: torch.Tensor, slots: torch.Tensor, steps: int, vocab: int) -> None:
    """``draft_probs[slots, :steps, :vocab] = 0`` in place (FP32, unit vocabulary stride)."""
    requests = slots.shape[0]
    if requests == 0 or steps == 0 or vocab == 0:
        return
    _prezero_kernel[(PROGRAMS,)](
        draft_probs,
        slots,
        draft_probs.stride(0),
        draft_probs.stride(1),
        requests * steps,
        steps,
        vocab,
        BLOCK=BLOCK,
        PROGRAMS=PROGRAMS,
        num_warps=4,
    )


@dataclass
class Pending:
    """A zeroing issued on the side stream, until the walk (or the next prepare) joins it."""

    draft_probs: torch.Tensor
    slots_ptr: int
    requests: int
    steps: int
    vocab: int
    event: torch.cuda.Event
    main: torch.cuda.Stream
    capture: Optional[int]


_STREAMS: dict = {}
_LOGGED: set = set()


def _stream(device: torch.device):
    from ...kernels.context_kv_fork.fork import dedicated_stream

    stream = _STREAMS.get(device)
    if stream is None:
        with torch.cuda.device(device):
            stream = dedicated_stream()
        _STREAMS[device] = stream
    return stream


def _region_reason(draft_probs, slots, steps: int, vocab: int) -> Optional[str]:
    if draft_probs is None:
        return "no draft_probs"
    if draft_probs.dtype != torch.float32 or draft_probs.dim() != 3 or draft_probs.stride(2) != 1:
        return "draft_probs is not FP32 [slots, steps, vocab] of unit vocabulary stride"
    if draft_probs.shape[1] < steps or draft_probs.shape[2] < vocab:
        return "draft_probs is narrower than the walk's rows"
    if slots.dtype != torch.int64 or slots.dim() != 1 or slots.stride(0) != 1:
        return "the slots are not a contiguous int64 vector"
    if slots.device != draft_probs.device:
        return "the slots and draft_probs are on different devices"
    return None


def settle(worker) -> None:
    """Join a pending zeroing of the current capture state (a step that did not reach its walk)."""
    from ...kernels.context_kv_fork.fork import current_capture_id

    pending = worker.__dict__.pop(ATTR, None)
    if pending is not None and pending.capture == current_capture_id():
        torch.cuda.current_stream().wait_event(pending.event)


def fork(worker, draft_probs, slots, steps: int, vocab: int) -> bool:
    """Issue ``draft_probs[slots, :steps, :vocab] = 0`` on the side stream after the main stream's
    work so far; True when issued (``ENV`` on and the operands taken)."""
    from ...kernels.context_kv_fork.fork import current_capture_id

    settle(worker)
    if not ENABLED:
        return False
    reason = _region_reason(draft_probs, slots, steps, vocab)
    if reason is not None:
        if reason not in _LOGGED:
            _LOGGED.add(reason)
            logger.info(f"[musespark_open] draft_probs_prezero: the walk zeroes on this step: {reason}")
        return False
    main = torch.cuda.current_stream()
    side = _stream(draft_probs.device)
    side.wait_stream(main)
    event = torch.cuda.Event()
    with torch.cuda.stream(side):
        launch(draft_probs, slots, steps, vocab)
        event.record(side)
    worker.__dict__[ATTR] = Pending(
        draft_probs, slots.data_ptr(), slots.shape[0], steps, vocab, event, main, current_capture_id()
    )
    if "on" not in _LOGGED:
        _LOGGED.add("on")
        logger.info(
            f"[musespark_open] draft_probs_prezero: the walk's draft_probs zeroing issued at the prepare on a "
            f"side stream ({PROGRAMS} programs)"
        )
    return True


def join(worker, draft_probs, slots, steps: int, vocab: int) -> bool:
    """Make the main stream wait for a pending zeroing; True when it zeroed exactly
    ``draft_probs[slots, :steps, :vocab]`` (the caller then skips its own zeroing)."""
    from ...kernels.context_kv_fork.fork import current_capture_id

    pending = worker.__dict__.pop(ATTR, None)
    if pending is None:
        return False
    capture = current_capture_id()
    if pending.capture != capture:
        return False
    main = torch.cuda.current_stream()
    main.wait_event(pending.event)
    return (
        main == pending.main
        and pending.draft_probs is draft_probs
        and slots is not None
        and slots.data_ptr() == pending.slots_ptr
        and slots.shape[0] == pending.requests
        and slots.dtype == torch.int64
        and steps == pending.steps
        and vocab == pending.vocab
    )
