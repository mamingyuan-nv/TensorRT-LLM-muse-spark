# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MUSESPARK_OPEN_TEP8_POST_VERIFY_FUSED``: the rejection verify's bookkeeping in one launch.

A decode step that verifies the drafts by rejection sampling (``use_rejection_sampling``, a
non-greedy batch) runs ``SpecWorkerBase._sample_and_accept_draft_tokens_rejection``, then
``DFlashWorker._prepare_attn_metadata_for_dflash`` and ``_prepare_kv_for_draft_forward``. Between
the chain kernel and the drafter's input preparation those issue about twenty torch launches on the
main stream, all on a handful of integers (``ops/spec/post_verify_tail.py`` lists them):
``emitted + 1``, the count fill, the forced-acceptance draft copy, the two row copies, the forced
override's chain (counter bump, ``arange``, two multiplies, add, mask, pool gather, compare, cast,
add, clamp, row copy), the ``_seq_lens_cuda`` clone, the rewind ``1 - count`` and
``kv_lens_cuda += 1``.

With the switch, ``SpecLoopFoldDFlashWorker`` (``fold.py``) runs, on a covered step:

* ``_sample_and_accept_draft_tokens_rejection``: the built-in method's statements up to and
  including the chain kernel (``_written_out``: its generation-only, uniform, equal-vocabulary
  branch with the NaN guard off), the chain kernel called as ``rejection_sampling_one_model`` calls
  it but without the ``+ 1``, then ``post_verify_tail``: one launch writing the accepted tokens and
  counts (forced or not), the counter bump, the ``_seq_lens_cuda`` copy, the rewind and the
  ``kv_lens_cuda`` bump. The rewind state is set right away, as the built-in sets it once the
  bump is applied, so a forward that fails before the draft still gets the rewind.
* ``_prepare_attn_metadata_for_dflash`` / ``_prepare_kv_for_draft_forward``: the host-side parts of
  the built-in methods (``prepare_for_spec_dec`` of ``_seq_lens``, the saved tensors, the rewind
  state, ``update_for_spec_dec``) with the launch's copy and rewind.

On a step whose counts the sharded verify produced (``split_sampler``'s ``_sv_accept``, which
folds the forced acceptance into its own kernels), the two methods instead run the built-in's three
launches as one (``post_verify_kv_prep``): ``_prepare_attn_metadata_for_dflash`` swaps in an
uncopied ``_seq_lens_cuda`` buffer and ``_prepare_kv_for_draft_forward``, called right after it,
writes it together with the rewind and the bump. Nothing reads the buffer in between.

Bitwise by construction: the launches are integer arithmetic and copies plus the forced override's
one fp32 comparison, on the values the built-in statements read. Moving the copy, the rewind and
the bump from the two prepare methods to the end of the acceptance moves them past nothing that
touches ``_seq_lens_cuda``, ``kv_lens_cuda`` or the counts' consumers: between the two the worker
runs only host code, the occurrence-penalty count update (which reads the accepted tokens and
counts) and, on an eager step, the acceptance recorder. The built-in bodies written out are pinned
by their source digest (``BUILTIN_SOURCES``): a tree where any of them changed keeps the built-in
path, and says so.

Once a step's launch has bumped ``kv_lens_cuda``, the two methods must take it (the built-in would
bump again): a step whose record reached neither raises ``PostVerifyStateError``.

``MUSESPARK_OPEN_TEP8_POST_VERIFY_FUSED_CHECK=1`` also runs the built-in statements on every covered
step (on the same inputs, with the counter and ``kv_lens_cuda`` restored in between) and counts on
the device the steps whose values differ; the launch's values are the ones the step keeps.
"""

from __future__ import annotations

import ast
import hashlib
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
from packaging.version import Version

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.speculative import rs_guard
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm._torch.speculative.rs_fused import probs as rs_fused_probs
from tensorrt_llm.logger import logger

from ...ops.spec import post_verify_tail as _op
from ...ops.spec.dflash_accept import (
    COUNTER_STRIDE,
    FORCE_FIXED,
    FORCE_FRACTIONAL,
    FORCE_NONE,
    SLOT_STRIDE,
)

ENABLED = _op.ENABLED
CHECK = _op.CHECK
checker = _op.checker

#: The built-in bodies this path writes out or stands in for: (module, qualified name).
BUILTIN_SOURCES = (
    ("tensorrt_llm._torch.speculative.interface", "rejection_sampling_one_model"),
    ("tensorrt_llm._torch.speculative.interface", "SpecWorkerBase._apply_force_accepted_tokens"),
    (
        "tensorrt_llm._torch.speculative.interface",
        "SpecWorkerBase._sample_and_accept_draft_tokens_rejection",
    ),
    ("tensorrt_llm._torch.speculative.dflash", "DFlashWorker._prepare_attn_metadata_for_dflash"),
    ("tensorrt_llm._torch.speculative.dflash", "DFlashWorker._prepare_kv_for_draft_forward"),
    ("tensorrt_llm._torch.attention.backends.interface", "AttentionMetadata.prepare_for_spec_dec"),
)
#: ``source_digest()`` of the tree the written-out statements were taken from.
BUILTIN_DIGEST = "9a34815af2180c8e"

#: The worker methods that take a step's record; once a launch bumped ``kv_lens_cuda``, both must.
CONSUMERS = ("_prepare_attn_metadata_for_dflash", "_prepare_kv_for_draft_forward")


class PostVerifyStateError(RuntimeError):
    """A step's post-verify launch has applied state a built-in method would apply again."""


def _node(tree: ast.Module, qualname: str):
    body = tree.body
    found = None
    for name in qualname.split("."):
        found = next(
            (
                n
                for n in body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name
            ),
            None,
        )
        if found is None:
            return None
        body = found.body
    return found


def source_digest(texts: Optional[dict] = None) -> str:
    """16 hex digits of SHA-256 over the source segments of ``BUILTIN_SOURCES``.

    ``texts`` maps a module name to its source text; by default each module's file is read
    (``sys.modules``: the modules are imported by the time a worker runs). A missing body
    contributes its name only, so the digest changes.
    """
    digest = hashlib.sha256()
    cache: dict = {}
    for module_name, qualname in BUILTIN_SOURCES:
        if module_name not in cache:
            if texts is not None:
                text = texts[module_name]
            else:
                with open(sys.modules[module_name].__file__, encoding="utf-8") as handle:
                    text = handle.read()
            cache[module_name] = (text, ast.parse(text))
        text, tree = cache[module_name]
        node = _node(tree, qualname)
        segment = "" if node is None else ast.get_source_segment(text, node) or ""
        digest.update(qualname.encode() + b"\0" + segment.encode() + b"\0")
    return digest.hexdigest()[:16]


@dataclass
class Record:
    """A step's post-verify state, from the launch (or the deferred copy) until both methods take it."""

    attn_metadata: object
    #: ``_seq_lens_cuda`` before ``prepare_for_spec_dec`` and its copy.
    seq_lens_source: torch.Tensor
    seq_lens_copy: torch.Tensor
    #: True: the tail launch wrote the copy, the rewind and the bump. False: the copy is deferred to
    #: ``_prepare_kv_for_draft_forward``'s ``post_verify_kv_prep`` launch.
    written: bool
    #: The tail launch's counts and rewind (None for a deferred copy).
    num_accepted: Optional[torch.Tensor] = None
    rewind: Optional[torch.Tensor] = None
    consumed: set = field(default_factory=set)


@dataclass
class Plan:
    """A covered rejection step: the forced-acceptance branch and the launch's optional prep part."""

    mode: int
    base_total: int
    max_total: int
    #: The fractional rate as the built-in holds it (a Python float) and rounded to fp32.
    frac: float
    frac32: float
    copy_drafts: bool
    #: The step's attention-metadata buffers for the prep part, or None (the built-in methods).
    seq_lens: Optional[torch.Tensor]
    kv_lens: Optional[torch.Tensor]


_CLASS_REASONS: dict = {}
_LOGGED: set = set()
_DIGEST: list = []


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[musespark_open] post_verify_fused: {message}")


def _next_owner(cls: type, after: type, name: str) -> Optional[type]:
    """The class that defines ``name`` next after ``after`` in ``cls``'s MRO."""
    mro = cls.__mro__
    if after not in mro:
        return None
    for klass in mro[mro.index(after) + 1 :]:
        if name in vars(klass):
            return klass
    return None


def _digest_reason() -> Optional[str]:
    if not _DIGEST:
        try:
            _DIGEST.append(source_digest())
        except (OSError, KeyError, SyntaxError, AttributeError) as error:
            _DIGEST.append(f"unreadable ({type(error).__name__}: {error})")
    if _DIGEST[0] != BUILTIN_DIGEST:
        return (
            f"the built-in bodies it writes out are not the ones it was written from (source digest "
            f"{_DIGEST[0]}, expected {BUILTIN_DIGEST})"
        )
    return None


def class_reason(worker, fold_cls: type) -> Optional[str]:
    """Why the worker's class keeps the built-in path (an override in the way, another tree), or None."""
    cls = type(worker)
    if cls in _CLASS_REASONS:
        return _CLASS_REASONS[cls]
    reason = _digest_reason()
    if reason is None:
        owner = _next_owner(cls, fold_cls, "_sample_and_accept_draft_tokens_rejection")
        if owner is not SpecWorkerBase:
            reason = (
                f"{getattr(owner, '__name__', owner)} overrides _sample_and_accept_draft_tokens_rejection "
                "behind the fold"
            )
    if reason is None:
        for name in ("_prepare_attn_metadata_for_dflash", "_prepare_kv_for_draft_forward"):
            owner = _next_owner(cls, fold_cls, name)
            if owner is not DFlashWorker:
                reason = f"{getattr(owner, '__name__', owner)} overrides {name} behind the fold"
                break
    if reason is None:
        for name in ("_apply_force_accepted_tokens", "_ensure_force_accept_rng_state"):
            if getattr(cls, name) is not getattr(SpecWorkerBase, name):
                reason = f"the worker class overrides {name}"
                break
    if reason is None:
        builtin = (
            _spec_interface._FORCE_ACCEPT_RNG_COUNTER_STRIDE,
            _spec_interface._FORCE_ACCEPT_RNG_SLOT_STRIDE,
        )
        if builtin != (COUNTER_STRIDE, SLOT_STRIDE):
            reason = f"the built-in forced-acceptance strides are {builtin}"
    if reason is None:
        flashinfer = getattr(_spec_interface, "flashinfer", None)
        if not _spec_interface.IS_FLASHINFER_AVAILABLE or flashinfer is None:
            reason = "no flashinfer"
        elif Version(flashinfer.__version__) < Version("0.6.4"):
            reason = (
                f"flashinfer {flashinfer.__version__} has no chain_speculative_sampling outputs"
            )
    _CLASS_REASONS[cls] = reason
    if reason is not None:
        logger.warning(
            f"[musespark_open] post_verify_fused: the built-in path on every step: {reason}"
        )
    return reason


def _instance_reason(worker) -> Optional[str]:
    for name in (
        "_sample_and_accept_draft_tokens_rejection",
        "_apply_force_accepted_tokens",
        "_ensure_force_accept_rng_state",
        "_prepare_attn_metadata_for_dflash",
        "_prepare_kv_for_draft_forward",
    ):
        if name in vars(worker):
            return f"{name} is replaced on the worker instance"
    return None


def _force_plan(worker, runtime_draft_len: int, spec_metadata) -> tuple:
    """``_apply_force_accepted_tokens``' branches: ``(mode, base, max, frac, copy_drafts)``."""
    rate = worker.force_num_accepted_tokens
    copy_drafts = rate != 0.0
    if rate == 0.0:
        return FORCE_NONE, 0, 0, 0.0, copy_drafts
    if spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing():
        return FORCE_NONE, 0, 0, 0.0, copy_drafts
    int_part = int(rate)
    frac_part = rate - int_part
    max_total = runtime_draft_len + 1
    base_total = min(int_part + 1, max_total)
    if frac_part > 0.0 and base_total < max_total:
        return FORCE_FRACTIONAL, base_total, max_total, frac_part, copy_drafts
    return FORCE_FIXED, base_total, max_total, 0.0, copy_drafts


def _prep_buffers(attn_metadata, num_gens: int) -> Optional[tuple]:
    """``(seq_lens, kv_lens)`` when the step's ``prepare_for_spec_dec`` / KV bump can be written by a
    launch (``kv_lens`` None: the metadata has no ``kv_lens_cuda``), else None."""
    if attn_metadata is None or getattr(attn_metadata, "num_contexts", None) != 0:
        return None
    if getattr(attn_metadata, "num_seqs", None) != num_gens:
        return None
    if type(attn_metadata).prepare_for_spec_dec is not AttentionMetadata.prepare_for_spec_dec:
        return None
    if attn_metadata.has_spec_dec_saved_state:
        return None
    seq_lens = getattr(attn_metadata, "_seq_lens_cuda", None)
    if not (
        isinstance(seq_lens, torch.Tensor)
        and seq_lens.is_cuda
        and seq_lens.is_contiguous()
        and not seq_lens.dtype.is_floating_point
        and seq_lens.numel() >= 1
    ):
        return None
    if not hasattr(attn_metadata, "kv_lens_cuda"):
        return seq_lens, None
    kv_lens = attn_metadata.kv_lens_cuda
    if not (
        isinstance(kv_lens, torch.Tensor)
        and kv_lens.is_cuda
        and kv_lens.dim() == 1
        and kv_lens.is_contiguous()
        and not kv_lens.dtype.is_floating_point
        and kv_lens.numel() >= num_gens
        and kv_lens.device == seq_lens.device
        and not _op.overlaps(kv_lens, seq_lens)
    ):
        return None
    return seq_lens, kv_lens


def rejection_plan(
    worker,
    fold_cls,
    step,
    logits,
    draft_tokens,
    draft_probs,
    num_contexts,
    batch_size,
    spec_metadata,
) -> Optional[Plan]:
    """The plan of a rejection step the launch covers, or None (the built-in method).

    Host-side facts only (shapes, dtypes, classes, the environment): every rank decides alike, and
    a CUDA graph captures the branch its key selects.
    """
    if not ENABLED or step is None or spec_metadata is None:
        return None
    if class_reason(worker, fold_cls) is not None:
        return None
    reason = _instance_reason(worker)
    if reason is None and rs_guard.enabled():
        reason = "the RS NaN guard is on"
    if reason is None and step.spec_metadata is not spec_metadata:
        reason = "another spec metadata than the step's"
    if reason is not None:
        _log_once(reason, f"the built-in rejection path: {reason}")
        return None
    if spec_metadata.is_ragged_verify or num_contexts != 0:
        return None
    if not 1 <= batch_size <= _op.MAX_REQUESTS:
        _log_once(
            "requests", f"the built-in rejection path on steps above {_op.MAX_REQUESTS} requests"
        )
        return None
    if not (isinstance(logits, torch.Tensor) and logits.is_cuda and logits.dim() == 2):
        return None
    if not (
        draft_tokens.dim() == 2
        and draft_tokens.shape[0] == batch_size
        and 1 <= draft_tokens.shape[1] <= _op.MAX_DRAFT_LEN
        and not draft_tokens.dtype.is_floating_point
    ):
        return None
    runtime_draft_len = draft_tokens.shape[1]
    if not (
        isinstance(draft_probs, torch.Tensor)
        and draft_probs.dim() == 3
        and tuple(draft_probs.shape) == (batch_size, runtime_draft_len, logits.shape[-1])
    ):
        # A slot-chain view, a d2t expansion or another layout: the built-in.
        _log_once(
            "probs",
            "the built-in rejection path: the draft probabilities are not a [requests, K, vocab] tensor of "
            f"the target's vocabulary ({type(draft_probs).__name__} {tuple(draft_probs.shape)})",
        )
        return None
    mode, base_total, max_total, frac, copy_drafts = _force_plan(
        worker, runtime_draft_len, spec_metadata
    )
    frac32 = float(torch.tensor(frac, dtype=torch.float32)) if mode == FORCE_FRACTIONAL else 0.0
    seq_lens = kv_lens = None
    if step.post_verify is None:
        buffers = _prep_buffers(step.attn_metadata, batch_size)
        if buffers is not None:
            seq_lens, kv_lens = buffers
    return Plan(mode, base_total, max_total, frac, frac32, copy_drafts, seq_lens, kv_lens)


def _chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed, offset):
    """``rejection_sampling_one_model``'s statements without its last one, ``emitted + 1``."""
    batch_size = draft_token_ids.shape[0]
    device = draft_token_ids.device
    output_accepted_token_num = torch.zeros(batch_size, dtype=torch.int32, device=device)
    output_emitted_draft_token_num = torch.zeros(batch_size, dtype=torch.int32, device=device)
    accepted_tokens, _, output_emitted_draft_token_num = (
        _spec_interface.flashinfer.sampling.chain_speculative_sampling(
            draft_probs,
            draft_token_ids,
            target_probs,
            maybe_output_accepted_token_num=output_accepted_token_num,
            maybe_output_emitted_draft_token_num=output_emitted_draft_token_num,
            deterministic=True,
            generator=None,
            seed=seed,
            offset=offset,
        )
    )
    return accepted_tokens, output_emitted_draft_token_num


def _written_out(worker, logits, draft_tokens, draft_probs, batch_size, spec_metadata):
    """``SpecWorkerBase._sample_and_accept_draft_tokens_rejection`` up to and including its chain
    kernel, on the branch a covered step takes: no context rows, uniform verification, the draft
    probabilities a ``[g, K, vocab]`` tensor of the target's vocabulary (``full_draft_probs =
    draft_probs``), the NaN guard off (``sanitize_target_probs`` returns its input). Returns the
    chain kernel's tokens and emitted-draft counts, and the int32 drafts."""
    num_contexts = 0
    vocab_size = logits.shape[-1]
    num_gens = batch_size - num_contexts
    runtime_draft_len = draft_tokens.shape[1]
    num_gen_logits = num_gens * (runtime_draft_len + 1)
    gen_logits = logits[num_contexts : num_contexts + num_gen_logits]
    gen_start = num_contexts
    gen_end = num_contexts + num_gen_logits
    temperatures = spec_metadata.temperatures[gen_start:gen_end]
    fused = (
        spec_metadata.advanced_sampling_mode.is_fused
        and rs_fused_probs.usable(gen_logits)
        and runtime_draft_len >= 1
        and worker._stock_methods("_zero_padding_rows", "_compute_probs_from_logits")
    )
    if fused:
        full_draft_tokens = draft_tokens.to(torch.int32).contiguous()
        pad_rows = worker._padding_row_mask(
            gen_logits,
            spec_metadata,
            num_contexts,
            batch_size,
            runtime_draft_len + 1,
            packed_verify=True,
        )
        target_probs_flat, _ = rs_fused_probs.fused_probs(
            gen_logits,
            temperatures,
            spec_metadata.top_ks[gen_start:gen_end],
            spec_metadata.top_ps[gen_start:gen_end],
            spec_metadata.min_ps[gen_start:gen_end],
            pad_rows.contiguous() if pad_rows is not None else None,
            full_draft_tokens,
            sanitize=rs_guard.enabled(),
        )
    else:
        gen_logits = worker._zero_padding_rows(
            gen_logits,
            spec_metadata,
            num_contexts,
            batch_size,
            runtime_draft_len + 1,
            packed_verify=True,
            inplace=True,
        )
        target_probs_flat = worker._compute_probs_from_logits(
            spec_metadata.advanced_sampling_mode,
            gen_logits,
            temperatures,
            spec_metadata.top_ks[gen_start:gen_end],
            spec_metadata.top_ps[gen_start:gen_end],
            spec_metadata.min_ps[gen_start:gen_end],
        )
    target_probs = target_probs_flat.reshape(num_gens, runtime_draft_len + 1, vocab_size)
    full_draft_probs = draft_probs
    if not fused:
        full_draft_tokens = draft_tokens.to(torch.int32).contiguous()
    seed, offset = worker._rng_state_per_request(
        spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_accept_slot
    )
    verify_tokens, emitted = _chain_speculative_sampling(
        full_draft_probs, full_draft_tokens, target_probs, seed, offset
    )
    return verify_tokens, emitted, full_draft_tokens


def _builtin_tail(
    worker, spec_metadata, verify_tokens, emitted, full_draft_tokens, seq_lens, kv_lens
):
    """The built-in statements after the chain kernel (CHECK's reference): bumps the counter and
    ``kv_lens`` like them; ``verify_tokens`` is copied first, the launch read it."""
    num_contexts, batch_size = 0, full_draft_tokens.shape[0]
    runtime_draft_len = full_draft_tokens.shape[1]
    device = verify_tokens.device
    accepted_tokens = torch.empty(
        (batch_size, runtime_draft_len + 1), dtype=torch.int, device=device
    )
    num_accepted_tokens = torch.ones(batch_size, dtype=torch.int, device=device)
    gen_accepted, gen_num_accepted = verify_tokens.clone(), emitted + 1
    if worker.force_num_accepted_tokens != 0.0:
        gen_accepted[:, 1 : runtime_draft_len + 1].copy_(full_draft_tokens)
    accepted_tokens[num_contexts:] = gen_accepted
    num_accepted_tokens[num_contexts:] = gen_num_accepted
    num_accepted_tokens = worker._apply_force_accepted_tokens(
        num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
    )
    seq_lens_copy = rewind = None
    if seq_lens is not None:
        seq_lens_copy = seq_lens.clone()
    if kv_lens is not None:
        rewind = 1 - num_accepted_tokens[num_contexts:batch_size]
        kv_lens[num_contexts:batch_size] += 1
    return accepted_tokens, num_accepted_tokens, seq_lens_copy, rewind


def _differ(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> torch.Tensor:
    if a is None or b is None:
        return torch.zeros((), dtype=torch.bool, device=(a if a is not None else b).device)
    if a.dtype != b.dtype or a.shape != b.shape:
        return torch.ones((), dtype=torch.bool, device=a.device)
    return (a != b).any()


def fused_rejection(
    worker, step, plan: Plan, logits, draft_tokens, draft_probs, batch_size, spec_metadata
):
    """The covered step's rejection verify: the written-out statements, the chain kernel, one launch."""
    verify_tokens, emitted, full_draft_tokens = _written_out(
        worker, logits, draft_tokens, draft_probs, batch_size, spec_metadata
    )
    pool = counter = None
    if plan.mode == FORCE_FRACTIONAL:
        worker._ensure_force_accept_rng_state(logits.device)
        pool, counter = worker._force_accept_rng_pool, worker._force_accept_rng_counter
    seq_lens, kv_lens = plan.seq_lens, plan.kv_lens
    if not (
        verify_tokens.dtype == torch.int32
        and verify_tokens.is_contiguous()
        and tuple(verify_tokens.shape) == (batch_size, draft_tokens.shape[1] + 1)
        and emitted.dtype == torch.int32
        and emitted.is_contiguous()
        and emitted.numel() == batch_size
    ):
        # Not the chain kernel's documented outputs: the built-in statements on them.
        _log_once(
            "outputs", "the chain kernel's outputs are not int32 [g, K + 1] / [g]; built-in tail"
        )
        accepted, num_accepted, _, _ = _builtin_tail(
            worker, spec_metadata, verify_tokens, emitted, full_draft_tokens, None, None
        )
        return accepted, num_accepted
    check = checker() if CHECK else None
    saved = None
    if check is not None:
        saved = (
            None if counter is None else counter.clone(),
            None if kv_lens is None else kv_lens[:batch_size].clone(),
        )
    out = _op.post_verify_tail(
        verify_tokens,
        emitted,
        full_draft_tokens,
        plan.copy_drafts,
        plan.mode,
        plan.base_total,
        plan.max_total,
        plan.frac32,
        pool,
        counter,
        seq_lens,
        kv_lens,
    )
    if check is not None:
        _check_tail(
            check, worker, spec_metadata, out, saved, verify_tokens, emitted, full_draft_tokens,
            counter, seq_lens, kv_lens,
        )  # fmt: skip
    if seq_lens is not None:
        step.post_verify = Record(
            attn_metadata=step.attn_metadata,
            seq_lens_source=seq_lens,
            seq_lens_copy=out.seq_lens_copy,
            written=True,
            num_accepted=out.num_accepted,
            rewind=out.rewind,
        )
        if kv_lens is not None:
            # _prepare_kv_for_draft_forward's state, owed from the bump on (as verify_fold's).
            worker._kv_rewind_amount = out.rewind
            worker._kv_rewind_nc = 0
            worker._kv_rewind_bs = batch_size
            worker._kv_rewind_pending = True
    _log_once(
        "tail",
        "the rejection verify's bookkeeping after the chain kernel in one launch"
        + (" (with the KV-length prep)" if seq_lens is not None else "")
        + (" (with the built-in comparison)" if check is not None else ""),
    )
    return out.accepted, out.num_accepted


def _check_tail(
    check, worker, spec_metadata, out, saved, verify_tokens, emitted, full_draft_tokens, counter,
    seq_lens, kv_lens,
):  # fmt: skip
    """CHECK: the built-in statements on the same inputs (the counter and ``kv_lens`` restored to
    their values before the launch first), compared on the device; the launch's state is kept."""
    batch_size = full_draft_tokens.shape[0]
    saved_counter, saved_kv = saved
    ours_counter = None if counter is None else counter.clone()
    ours_kv = None if kv_lens is None else kv_lens[:batch_size].clone()
    if saved_counter is not None:
        counter.copy_(saved_counter)
    if saved_kv is not None:
        kv_lens[:batch_size].copy_(saved_kv)
    ref = _builtin_tail(
        worker, spec_metadata, verify_tokens, emitted, full_draft_tokens, seq_lens, kv_lens
    )
    bad = _differ(out.accepted, ref[0]) | _differ(out.num_accepted, ref[1])
    if seq_lens is not None:
        bad = bad | _differ(out.seq_lens_copy, ref[2])
    if kv_lens is not None:
        bad = bad | _differ(out.rewind, ref[3]) | _differ(ours_kv, kv_lens[:batch_size])
    # The forced override's counter: the built-in bumps it whenever it is allocated and the rate is fractional.
    live = getattr(worker, "_force_accept_rng_counter", None)
    if ours_counter is not None and live is not None:
        bad = bad | _differ(ours_counter, live)
    check.count(0, bad)
    if ours_counter is not None:
        counter.copy_(ours_counter)
    if ours_kv is not None:
        kv_lens[:batch_size].copy_(ours_kv)


def _kv_prep_applies(worker, fold_cls, attn_metadata) -> Optional[tuple]:
    if (
        not ENABLED
        or class_reason(worker, fold_cls) is not None
        or _instance_reason(worker) is not None
    ):
        return None
    num_seqs = getattr(attn_metadata, "num_seqs", None)
    if not isinstance(num_seqs, int) or not 1 <= num_seqs <= _op.MAX_REQUESTS:
        return None
    buffers = _prep_buffers(attn_metadata, num_seqs)
    if buffers is None or buffers[1] is None:
        return None
    return buffers


def take_attn_metadata(worker, fold_cls, step, attn_metadata, spec_metadata) -> bool:
    """``_prepare_attn_metadata_for_dflash`` on a step this path covers; False: run the built-in.

    The built-in's branch outside the eager warmup, ``prepare_for_spec_dec("_seq_lens",
    "_seq_lens_cuda")``, with the ``_seq_lens_cuda`` copy the tail launch wrote, or with a buffer
    ``_prepare_kv_for_draft_forward``'s launch writes.
    """
    method = "_prepare_attn_metadata_for_dflash"
    if step is None:
        return False
    record = step.post_verify
    if record is None:
        if spec_metadata is not step.spec_metadata or attn_metadata is not step.attn_metadata:
            return False
        buffers = _kv_prep_applies(worker, fold_cls, attn_metadata)
        if buffers is None:
            return False
        seq_lens = buffers[0]
        record = Record(attn_metadata, seq_lens, torch.empty_like(seq_lens), written=False)
        step.post_verify = record
    if attn_metadata is not record.attn_metadata:
        raise PostVerifyStateError(
            f"[musespark_open] post_verify_fused: {method} got another attention metadata than the step's"
        )
    if attn_metadata._seq_lens_cuda is not record.seq_lens_source or method in record.consumed:
        raise PostVerifyStateError(
            f"[musespark_open] post_verify_fused: {method} got a _seq_lens_cuda other than the one the "
            "launch copies, or ran twice in the step"
        )
    attn_metadata.prepare_for_spec_dec("_seq_lens")
    attn_metadata._saved_tensors["_seq_lens_cuda"] = record.seq_lens_source
    attn_metadata._seq_lens_cuda = record.seq_lens_copy
    record.consumed.add(method)
    return True


def take_kv(worker, step, attn_metadata, num_accepted_tokens, num_contexts, batch_size) -> bool:
    """``_prepare_kv_for_draft_forward`` on a step with a record; False: run the built-in."""
    method = "_prepare_kv_for_draft_forward"
    record = None if step is None else step.post_verify
    if record is None:
        return False
    if (
        attn_metadata is not record.attn_metadata
        or "_prepare_attn_metadata_for_dflash" not in record.consumed
        or method in record.consumed
    ):
        raise PostVerifyStateError(
            f"[musespark_open] post_verify_fused: {method} got another attention metadata than the step's, "
            "or ran out of DFlashWorker._forward_impl's order"
        )
    if num_contexts != 0 or batch_size != attn_metadata.num_seqs:
        raise PostVerifyStateError(
            f"[musespark_open] post_verify_fused: {method} got rows [{num_contexts}, {batch_size}), not the "
            f"step's [0, {attn_metadata.num_seqs})"
        )
    record.consumed.add(method)
    if record.written:
        if record.rewind is not None:
            if num_accepted_tokens is not record.num_accepted:
                # Counts other than the launch's (the sharded verify's comparison mode ran the rejection
                # path as its reference): the bump and the copy do not depend on them; the rewind does.
                worker._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            attn_metadata.update_for_spec_dec()
        return True
    kv_lens = attn_metadata.kv_lens_cuda
    counts = num_accepted_tokens[num_contexts:batch_size]
    if not (
        isinstance(counts, torch.Tensor)
        and counts.is_cuda
        and counts.dim() == 1
        and counts.is_contiguous()
        and not counts.dtype.is_floating_point
        and counts.numel() == batch_size
    ):
        # The deferred copy first (the built-in's clone), then the built-in's statements.
        record.seq_lens_copy.copy_(record.seq_lens_source)
        record.written = True
        return False
    check = checker() if CHECK else None
    saved = None if check is None else kv_lens[:batch_size].clone()
    rewind = _op.post_verify_kv_prep(counts, record.seq_lens_source, record.seq_lens_copy, kv_lens)
    if check is not None:
        ours_kv = kv_lens[:batch_size].clone()
        kv_lens[:batch_size].copy_(saved)
        ref_copy = record.seq_lens_source.clone()
        ref_rewind = 1 - num_accepted_tokens[num_contexts:batch_size]
        kv_lens[num_contexts:batch_size] += 1
        bad = (
            _differ(record.seq_lens_copy, ref_copy)
            | _differ(rewind, ref_rewind)
            | _differ(ours_kv, kv_lens[:batch_size])
        )
        check.count(1, bad)
        kv_lens[:batch_size].copy_(ours_kv)
    record.written = True
    record.num_accepted, record.rewind = num_accepted_tokens, rewind
    worker._kv_rewind_amount = rewind
    worker._kv_rewind_nc = num_contexts
    worker._kv_rewind_bs = batch_size
    worker._kv_rewind_pending = True
    attn_metadata.update_for_spec_dec()
    _log_once(
        "kv_prep",
        "the _seq_lens_cuda copy, the KV-length rewind and kv_lens_cuda += 1 in one launch"
        + (" (with the built-in comparison)" if check is not None else ""),
    )
    return True


def finish(record: Optional[Record]) -> None:
    """At the end of a forward: a record must have been taken by both ``CONSUMERS``."""
    if record is not None and record.consumed != set(CONSUMERS):
        missing = ", ".join(name for name in CONSUMERS if name not in record.consumed)
        raise PostVerifyStateError(
            f"[musespark_open] post_verify_fused: the step's launch was not taken by {missing}; the step "
            "does not follow DFlashWorker._forward_impl's order the launch relies on"
        )
