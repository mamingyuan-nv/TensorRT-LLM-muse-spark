# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_VERIFY_DUMP=<dir>: a debug dump of the target model's next-token distribution at every committed position of a
speculative-decoding generation server. Off unless the variable is set; a diagnostic, never part of a served config.

A model head that supports it (the musespark_open sm103 TEP8 ``TargetHead``) registers device buffers with ``register``
and, on each verify step it produces, writes per row of its own vocabulary shard: the ``TOPK`` largest soft-capped logits
(FP32), their global token ids and the shard's log-sum-exp, plus the row count. These are device operations only, so a
captured CUDA graph records them and every replay refreshes the buffers.

The sampler (``SpecSampler``) then, per step:
- ``copy_step`` (``sample_async``, after the forward): copies the rows to pinned host memory (a ring of buffers: the
  overlap loop can issue the next step's copy before this step's ``update_requests``) and resets the row count, so a
  step that did not go through the head (a mixed step, the built-in path) copies no rows;
- ``write_step`` (``update_requests``, after the step's event): for each request in batch order, the rows of its accepted
  tokens (row i of the request's verify window predicts the token at position base + i of the committed sequence) go to
  a background writer as one JSON line each: rank, request id, prompt hash and length, position, committed token, top-K
  ids, top-K logits, shard log-sum-exp, and the step's place: the rank's dumped-step counter, the step's batch size (the
  requests the forward ran), the row in the request's verify window and the tokens the request committed in the step.
``TLLM_VERIFY_DUMP_MAX_POS=N`` keeps only positions up to N past the prompt (long outputs, where the gate compares only
the first positions).
Each rank writes ``<dir>/rank<global rank>.jsonl``; the TF-KL gate's tools merge the shards of a position offline (global
log-softmax from the shards' log-sum-exps, global top-K from the shards' top-K) and compare arms on the positions they
share before their first divergence (opt/tools/tfkl_gate.md, gen-dump mode)."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import torch

ENV = "TLLM_VERIFY_DUMP"
MAX_POS_ENV = "TLLM_VERIFY_DUMP_MAX_POS"
TOPK = 20
RING = 4
FLUSH_S = 2.0

DIR: Optional[str] = os.environ.get(ENV) or None
ARMED: bool = DIR is not None
MAX_POS: Optional[int] = int(os.environ[MAX_POS_ENV]) if os.environ.get(MAX_POS_ENV) else None


@dataclass
class _Buffers:
    vals: torch.Tensor   # FP32 [max_rows, TOPK]
    ids: torch.Tensor    # int64 [max_rows, TOPK]
    lse: torch.Tensor    # FP32 [max_rows]
    rows: torch.Tensor   # int32 [1]: rows the head wrote this step (0 when it did not run)


_BUF: Optional[_Buffers] = None
_RANK: int = 0
_HOST: List[tuple] = []
_NEXT = 0
_WRITER: Optional["_Writer"] = None
_PROMPTS = {}
_STEP = 0


class _Writer(threading.Thread):
    def __init__(self, path: str):
        super().__init__(name="verify-dump-writer", daemon=True)
        self.q: "queue.Queue[Optional[List[str]]]" = queue.Queue()
        self.f = open(path, "a", buffering=1 << 20)

    def run(self):
        last = time.monotonic()
        while True:
            try:
                lines = self.q.get(timeout=FLUSH_S)
            except queue.Empty:
                lines = []
            if lines is None:
                break
            if lines:
                self.f.write("".join(lines))
            if time.monotonic() - last >= FLUSH_S:
                self.f.flush()
                last = time.monotonic()
        self.f.flush()
        self.f.close()


def register(max_rows: int, device: torch.device, rank: int) -> _Buffers:
    """The device buffers a head writes (allocated once, before any CUDA graph capture)."""
    global _BUF, _RANK, _HOST, _WRITER
    if not ARMED:
        raise RuntimeError(f"{ENV} is not set")
    if _BUF is not None:
        if _BUF.vals.shape[0] < max_rows:
            raise RuntimeError("verify dump: registered twice with a larger row count")
        return _BUF
    _RANK = int(rank)
    _BUF = _Buffers(vals=torch.zeros(max_rows, TOPK, dtype=torch.float32, device=device),
                    ids=torch.zeros(max_rows, TOPK, dtype=torch.int64, device=device),
                    lse=torch.zeros(max_rows, dtype=torch.float32, device=device),
                    rows=torch.zeros(1, dtype=torch.int32, device=device))
    _HOST = [(torch.empty(max_rows, TOPK, dtype=torch.float32, pin_memory=True),
              torch.empty(max_rows, TOPK, dtype=torch.int64, pin_memory=True),
              torch.empty(max_rows, dtype=torch.float32, pin_memory=True),
              torch.empty(1, dtype=torch.int32, pin_memory=True)) for _ in range(RING)]
    os.makedirs(DIR, exist_ok=True)
    _WRITER = _Writer(os.path.join(DIR, f"rank{_RANK}.jsonl"))
    _WRITER.start()
    return _BUF


def fill(buf: _Buffers, shard_logits: torch.Tensor, offset: int, multiplier: float, soft_cap: float) -> None:
    """The head's device writes for one verify step: ``shard_logits`` [rows, shard] (BF16, uncapped) of this rank's
    vocabulary range starting at ``offset``."""
    rows = int(shard_logits.shape[0])
    capped = soft_cap * torch.tanh(shard_logits.float() * multiplier / soft_cap)
    vals, idx = torch.topk(capped, TOPK, dim=-1)
    buf.vals[:rows].copy_(vals)
    buf.ids[:rows].copy_(idx)
    buf.ids[:rows].add_(int(offset))
    buf.lse[:rows].copy_(torch.logsumexp(capped, dim=-1))
    buf.rows.fill_(rows)


def copy_step() -> Optional[tuple]:
    """``sample_async``: the step's rows to the next pinned ring slot (asynchronous), then the row count reset."""
    global _NEXT
    if _BUF is None:
        return None
    slot = _HOST[_NEXT % RING]
    _NEXT += 1
    slot[0].copy_(_BUF.vals, non_blocking=True)
    slot[1].copy_(_BUF.ids, non_blocking=True)
    slot[2].copy_(_BUF.lse, non_blocking=True)
    slot[3].copy_(_BUF.rows, non_blocking=True)
    _BUF.rows.zero_()
    return slot


def _prompt_hash(req) -> tuple:
    rid = int(req.py_request_id)
    got = _PROMPTS.get(rid)
    if got is None:
        n = int(getattr(req, "py_orig_prompt_len", None) or req.py_prompt_len)
        toks = list(req.get_tokens(0))[:n]
        got = (hashlib.sha1(json.dumps(toks).encode()).hexdigest()[:16], n)
        _PROMPTS[rid] = got
        if len(_PROMPTS) > 65536:
            _PROMPTS.pop(next(iter(_PROMPTS)))
    return got


def write_step(slot: tuple, steps: list, width: int, windows: Optional[list] = None) -> None:
    """``update_requests``, after the step's event: ``steps`` = [(request, base, tokens)] in batch order (``base`` the
    committed length before this step, ``tokens`` the tokens it committed); ``width`` rows a request's verify window;
    ``windows`` the executed windows per request when the worker chose them (their rows are packed when the head wrote
    exactly their sum, else every request holds ``width`` rows)."""
    if slot is None or _WRITER is None:
        return
    rows = int(slot[3][0])
    if rows == 0:
        return
    if windows is not None and len(windows) == len(steps) and rows == sum(int(w) for w in windows):
        starts, sizes = [], []
        acc = 0
        for w in windows:
            starts.append(acc)
            sizes.append(int(w))
            acc += int(w)
    elif rows % width == 0:
        starts, sizes = [k * width for k in range(len(steps))], [width] * len(steps)
    else:
        return
    global _STEP
    _STEP += 1
    vals, ids, lse = slot[0], slot[1], slot[2]
    lines = []
    for k, (req, base, toks) in enumerate(steps):
        if starts[k] + sizes[k] > rows:
            break
        ph, plen = _prompt_hash(req)
        n = min(len(toks), sizes[k])
        for i, tok in enumerate(toks[:sizes[k]]):
            if MAX_POS is not None and base + i - plen > MAX_POS:
                break
            r = starts[k] + i
            lines.append(json.dumps({"rank": _RANK, "rid": int(req.py_request_id), "ph": ph, "plen": plen, "pos": base + i,
                                     "tok": int(tok), "ids": ids[r].tolist(),
                                     "lv": vals[r].tolist(), "lse": float(lse[r]),
                                     "st": _STEP, "bs": len(steps), "row": i, "n": n}) + "\n")
    if lines:
        _WRITER.q.put(lines)
