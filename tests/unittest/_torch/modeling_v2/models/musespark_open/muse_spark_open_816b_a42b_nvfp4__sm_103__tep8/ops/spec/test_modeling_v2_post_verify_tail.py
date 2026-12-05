# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for ``post_verify_tail`` / ``post_verify_kv_prep`` and the worker path around them.

* The ops against their references (the built-in statements), bitwise: every forced-acceptance
  mode, with and without the ``_seq_lens_cuda`` copy and the ``kv_lens_cuda`` bump, eager and under
  CUDA-graph replay with new inputs (the counter and the KV lengths advance per replay).
* The worker path (``kernels/verify_fold/post_verify.py`` through ``SpecLoopFoldDFlashWorker``) against
  the built-in methods (``SpecWorkerBase._sample_and_accept_draft_tokens_rejection``, then
  ``DFlashWorker._prepare_attn_metadata_for_dflash`` / ``_prepare_kv_for_draft_forward``) on a stub
  worker and attention metadata: accepted tokens and counts, the target logits (the padding rows
  zeroed in place), the saved and swapped ``_seq_lens_cuda``, ``kv_lens_cuda``, the rewind state,
  the forced-acceptance counter; also with the counts produced elsewhere (the KV prep alone).
* The source digest of the built-in bodies the path writes out matches this tree.
"""

import types

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.kernels.verify_fold import (  # noqa: E501
    fold as F,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.kernels.verify_fold import (  # noqa: E501
    post_verify as PV,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.spec import (  # noqa: E501
    post_verify_tail as op_mod,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

POOL = 1 << 16
FORCE_NONE, FORCE_FIXED, FORCE_FRACTIONAL = 0, 1, 2


def _pool():
    g = torch.Generator(device="cpu").manual_seed(0xACCE9D)
    return torch.rand(POOL, dtype=torch.float32, generator=g).cuda()


def _plan(rate, k):
    if rate == 0.0:
        return FORCE_NONE, 0, 0, 0.0
    int_part = int(rate)
    frac = rate - int_part
    max_total = k + 1
    base = min(int_part + 1, max_total)
    if frac > 0.0 and base < max_total:
        return FORCE_FRACTIONAL, base, max_total, frac
    return FORCE_FIXED, base, max_total, 0.0


def _inputs(g, gens, k, seq_n, has_kv, draft_dtype=torch.int32):
    verify = torch.randint(-1, 202048, (gens, k + 1), generator=g, device="cuda", dtype=torch.int32)
    emitted = torch.randint(0, k + 1, (gens,), generator=g, device="cuda", dtype=torch.int32)
    drafts = torch.randint(0, 202048, (gens, k), generator=g, device="cuda").to(draft_dtype)
    seq = (
        torch.randint(0, 1 << 20, (seq_n,), generator=g, device="cuda", dtype=torch.int32)
        if seq_n
        else None
    )
    kv = (
        torch.randint(0, 1 << 20, (gens + 3,), generator=g, device="cuda", dtype=torch.int32)
        if has_kv
        else None
    )
    return verify, emitted, drafts, seq, kv


def _eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))


RATES = (0.0, 3.0, 3.05, 2.6, 0.5, 9.0)
SHAPES = ((1, 1), (2, 7), (3, 7), (8, 7), (16, 7), (31, 7), (64, 7), (5, 3), (2, 15), (7, 63))


def test_tail_bitwise_the_builtin_statements():
    pool = _pool()
    case = 0
    for gens, k in SHAPES:
        for rate in RATES:
            mode, base, max_total, frac = _plan(rate, k)
            frac32 = float(torch.tensor(frac, dtype=torch.float32))
            for seq_n, has_kv in ((0, False), (gens, True), (2048, True), (513, False)):
                g = torch.Generator(device="cuda").manual_seed(case)
                verify, emitted, drafts, seq, kv = _inputs(g, gens, k, seq_n, has_kv)
                counter = torch.randint(0, 1 << 40, (1,), generator=g, device="cuda")
                c1, c2 = counter.clone(), counter.clone()
                kv1 = None if kv is None else kv.clone()
                kv2 = None if kv is None else kv.clone()
                args = (verify, emitted, drafts, rate != 0.0, mode, base, max_total)
                op_mod.post_verify_tail.is_valid(*args, frac32, pool, c1, seq, kv1)
                ours = op_mod.post_verify_tail(*args, frac32, pool, c1, seq, kv1)
                ref = op_mod.post_verify_tail.reference(*args, frac, pool, c2, seq, kv2)
                torch.cuda.synchronize()
                where = (gens, k, rate, seq_n, has_kv)
                assert _eq(ours.accepted, ref.accepted), where
                assert _eq(ours.num_accepted, ref.num_accepted), where
                assert _eq(ours.seq_lens_copy, ref.seq_lens_copy), where
                assert _eq(ours.rewind, ref.rewind), where
                assert _eq(c1, c2) and _eq(kv1, kv2), where
                if seq is not None:
                    assert ours.seq_lens_copy.data_ptr() != seq.data_ptr()
                case += 1


def test_tail_int64_drafts():
    pool = _pool()
    g = torch.Generator(device="cuda").manual_seed(7)
    verify, emitted, drafts, seq, kv = _inputs(g, 4, 7, 9, True, torch.int64)
    c1 = torch.zeros(1, dtype=torch.int64, device="cuda")
    c2 = c1.clone()
    kv2 = kv.clone()
    frac = 3.05 - 3
    frac32 = float(torch.tensor(frac, dtype=torch.float32))
    ours = op_mod.post_verify_tail(
        verify, emitted, drafts, True, 2, 4, 8, frac32, pool, c1, seq, kv
    )
    ref = op_mod.post_verify_tail.reference(
        verify, emitted, drafts, True, 2, 4, 8, frac, pool, c2, seq, kv2
    )
    assert _eq(ours.accepted, ref.accepted) and _eq(ours.num_accepted, ref.num_accepted)
    assert _eq(c1, c2) and _eq(kv, kv2) and _eq(ours.rewind, ref.rewind)


def test_kv_prep_bitwise_the_builtin_statements():
    for gens in (1, 2, 16, 31, 64):
        for dtype in (torch.int32, torch.int64):
            g = torch.Generator(device="cuda").manual_seed(gens)
            num = torch.randint(1, 9, (gens,), generator=g, device="cuda").to(dtype)
            seq = torch.randint(
                0, 1 << 20, (3 * gens + 1,), generator=g, device="cuda", dtype=torch.int32
            )
            kv = torch.randint(
                0, 1 << 20, (gens + 2,), generator=g, device="cuda", dtype=torch.int32
            )
            kv2 = kv.clone()
            c1, c2 = torch.empty_like(seq), torch.empty_like(seq)
            op_mod.post_verify_kv_prep.is_valid(num, seq, c1, kv)
            r1 = op_mod.post_verify_kv_prep(num, seq, c1, kv)
            r2 = op_mod.post_verify_kv_prep.reference(num, seq, c2, kv2)
            assert _eq(r1, r2) and _eq(c1, c2) and _eq(kv, kv2), (gens, dtype)


def test_tail_captured_in_a_graph_follows_new_inputs():
    pool = _pool()
    gens, k = 2, 7
    mode, base, max_total, frac = _plan(3.05, k)
    frac32 = float(torch.tensor(frac, dtype=torch.float32))
    g = torch.Generator(device="cuda").manual_seed(11)
    verify, emitted, drafts, seq, kv = _inputs(g, gens, k, 16, True)
    counter = torch.zeros(1, dtype=torch.int64, device="cuda")
    ref_counter, ref_kv = counter.clone(), kv.clone()

    def args():
        return (
            verify,
            emitted,
            drafts,
            True,
            mode,
            base,
            max_total,
            frac32,
            pool,
            counter,
            seq,
            kv,
        )

    op_mod.post_verify_tail(*args())  # compile outside the capture
    op_mod.post_verify_tail.reference(
        verify, emitted, drafts, True, mode, base, max_total, frac, pool, ref_counter, seq, ref_kv
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op_mod.post_verify_tail(*args())
    for step in range(6):
        new = _inputs(torch.Generator(device="cuda").manual_seed(100 + step), gens, k, 16, True)
        verify.copy_(new[0])
        emitted.copy_(new[1])
        drafts.copy_(new[2])
        seq.copy_(new[3])
        graph.replay()
        ref = op_mod.post_verify_tail.reference(
            verify,
            emitted,
            drafts,
            True,
            mode,
            base,
            max_total,
            frac,
            pool,
            ref_counter,
            seq,
            ref_kv,
        )
        torch.cuda.synchronize()
        assert _eq(out.accepted, ref.accepted) and _eq(out.num_accepted, ref.num_accepted), step
        assert _eq(out.seq_lens_copy, ref.seq_lens_copy) and _eq(out.rewind, ref.rewind), step
        assert _eq(counter, ref_counter) and _eq(kv, ref_kv), step


def test_source_digest_matches_this_tree():
    assert PV.source_digest() == PV.BUILTIN_DIGEST


# ----------------------------------------------------------------------------------------------
# The worker path against the built-in methods, on a stub worker and attention metadata
# ----------------------------------------------------------------------------------------------
class _Attn:
    """The attention-metadata members the two DFlash prepare methods touch."""

    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata as _AM

    prepare_for_spec_dec = _AM.prepare_for_spec_dec
    restore_from_spec_dec = _AM.restore_from_spec_dec
    has_spec_dec_saved_state = _AM.has_spec_dec_saved_state

    def __init__(self, gens, seq_cuda, kv_lens):
        self._saved_tensors = {}
        self._seq_lens = torch.full((seq_cuda.numel(),), 8, dtype=torch.int32)
        self._seq_lens_cuda = seq_cuda
        self.kv_lens_cuda = kv_lens
        self.num_contexts = 0
        self.num_seqs = gens
        self.updates = 0

    def update_for_spec_dec(self):
        self.updates += 1


def _spec_metadata(gens, k, dummy_padding, graph):
    from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

    rows = gens * (k + 1)
    slots = torch.arange(1, gens + 1, dtype=torch.int64, device="cuda")
    dummy = 0
    if dummy_padding:
        dummy = gens + 5
        slots[-1] = dummy
    return types.SimpleNamespace(
        is_ragged_verify=False,
        is_cuda_graph=graph,
        temperatures=torch.full((rows,), 0.8, device="cuda"),
        top_ks=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        top_ps=torch.ones(rows, device="cuda"),
        min_ps=torch.zeros(rows, device="cuda"),
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        batch_slot_ids=slots,
        dummy_slot_row=dummy,
        rng_accept_slot=1,
        request_seeds=torch.arange(7, 7 + gens, dtype=torch.int64, device="cuda"),
        request_offsets=torch.arange(gens, dtype=torch.int64, device="cuda") * 1000,
    )


def _worker(rate):
    w = F.SpecLoopFoldDFlashWorker.__new__(F.SpecLoopFoldDFlashWorker)
    torch.nn.Module.__init__(w)
    w.force_num_accepted_tokens = rate
    w._force_accept_rng_pool = None
    w._force_accept_rng_counter = None
    w._d2t = None
    w._kv_rewind_pending = False
    w._kv_rewind_amount = None
    w._kv_rewind_nc = None
    w._kv_rewind_bs = None
    return w


def _case(g, gens, k, vocab):
    logits = torch.randn((gens * (k + 1), vocab), generator=g, device="cuda") * 3
    drafts = torch.randint(0, vocab, (gens, k), generator=g, device="cuda", dtype=torch.int32)
    probs = torch.softmax(torch.randn((gens, k, vocab), generator=g, device="cuda") * 3, dim=-1)
    # Let some drafts carry the target's argmax so that acceptance runs past position 0.
    take = torch.rand((gens, k), generator=g, device="cuda") < 0.5
    drafts = torch.where(take, logits.view(gens, k + 1, vocab)[:, :k].argmax(-1).int(), drafts)
    return logits, drafts, probs.contiguous()


def _builtin_step(w, attn, sm, logits, drafts, probs, gens):
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

    acc, num = SpecWorkerBase._sample_and_accept_draft_tokens_rejection(
        w, logits, drafts, probs, 0, gens, sm
    )
    DFlashWorker._prepare_attn_metadata_for_dflash(w, attn, sm)
    DFlashWorker._prepare_kv_for_draft_forward(w, attn, num, 0, gens)
    return acc, num


def _fused_step(w, attn, sm, logits, drafts, probs, gens):
    step = F._Step(attn_metadata=attn, spec_metadata=sm, draft_model=None, warmup=False)
    w.__dict__["_fold_step"] = step
    try:
        acc, num = w._sample_and_accept_draft_tokens_rejection(logits, drafts, probs, 0, gens, sm)
        w._prepare_attn_metadata_for_dflash(attn, sm)
        w._prepare_kv_for_draft_forward(attn, num, 0, gens)
        PV.finish(step.post_verify)
    finally:
        w.__dict__["_fold_step"] = None
    return acc, num, step


def _compare_state(wb, wf, ab, af, accb, numb, accf, numf, logits_b, logits_f, where):
    assert _eq(accb, accf) and _eq(numb, numf), where
    assert _eq(logits_b, logits_f), where
    assert list(ab._saved_tensors) == list(af._saved_tensors), where
    assert _eq(ab._saved_tensors["_seq_lens_cuda"], af._saved_tensors["_seq_lens_cuda"]), where
    assert _eq(ab._seq_lens_cuda, af._seq_lens_cuda), where
    assert af._seq_lens_cuda.data_ptr() != af._saved_tensors["_seq_lens_cuda"].data_ptr(), where
    assert _eq(ab.kv_lens_cuda, af.kv_lens_cuda), where
    assert _eq(wb._kv_rewind_amount, wf._kv_rewind_amount), where
    assert (wb._kv_rewind_nc, wb._kv_rewind_bs, wb._kv_rewind_pending) == (
        wf._kv_rewind_nc,
        wf._kv_rewind_bs,
        wf._kv_rewind_pending,
    ), where
    assert ab.updates == af.updates, where
    assert _eq(wb._force_accept_rng_counter, wf._force_accept_rng_counter), where


@pytest.mark.parametrize("rate", [0.0, 3.0, 3.05])
def test_worker_path_matches_the_builtin_methods(monkeypatch, rate):
    pytest.importorskip("flashinfer")
    monkeypatch.setattr(PV, "ENABLED", True)
    vocab, k = 4096, 7
    for gens, padding in ((1, False), (2, False), (2, True), (8, True), (31, False)):
        g = torch.Generator(device="cuda").manual_seed(gens * 10 + padding)
        wb, wf = _worker(rate), _worker(rate)
        seq = torch.randint(1, 1 << 16, (gens + 2,), generator=g, device="cuda", dtype=torch.int32)
        kv = torch.randint(1, 1 << 16, (gens + 2,), generator=g, device="cuda", dtype=torch.int32)
        ab, af = _Attn(gens, seq.clone(), kv.clone()), _Attn(gens, seq.clone(), kv.clone())
        sm = _spec_metadata(gens, k, padding, graph=False)
        for step in range(3):
            logits, drafts, probs = _case(g, gens, k, vocab)
            lb, lf = logits.clone(), logits.clone()
            accb, numb = _builtin_step(wb, ab, sm, lb, drafts, probs, gens)
            accf, numf, rec = _fused_step(wf, af, sm, lf, drafts, probs, gens)
            torch.cuda.synchronize()
            where = (rate, gens, padding, step)
            assert rec.post_verify is not None and rec.post_verify.written, where
            _compare_state(wb, wf, ab, af, accb, numb, accf, numf, lb, lf, where)
            for a in (ab, af):
                a.restore_from_spec_dec()


def test_worker_kv_prep_alone(monkeypatch):
    """Counts another kernel produced (the sharded verify): the three KV launches as one."""
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    monkeypatch.setattr(PV, "ENABLED", True)
    for gens in (1, 2, 16):
        g = torch.Generator(device="cuda").manual_seed(gens)
        wb, wf = _worker(3.05), _worker(3.05)
        seq = torch.randint(1, 1 << 16, (gens + 1,), generator=g, device="cuda", dtype=torch.int32)
        kv = torch.randint(1, 1 << 16, (gens + 2,), generator=g, device="cuda", dtype=torch.int32)
        ab, af = _Attn(gens, seq.clone(), kv.clone()), _Attn(gens, seq.clone(), kv.clone())
        sm = _spec_metadata(gens, 7, False, graph=False)
        num = torch.randint(1, 9, (gens,), generator=g, device="cuda", dtype=torch.int32)
        DFlashWorker._prepare_attn_metadata_for_dflash(wb, ab, sm)
        DFlashWorker._prepare_kv_for_draft_forward(wb, ab, num, 0, gens)
        step = F._Step(attn_metadata=af, spec_metadata=sm, draft_model=None, warmup=False)
        wf.__dict__["_fold_step"] = step
        wf._prepare_attn_metadata_for_dflash(af, sm)
        assert not step.post_verify.written
        wf._prepare_kv_for_draft_forward(af, num, 0, gens)
        PV.finish(step.post_verify)
        wf.__dict__["_fold_step"] = None
        torch.cuda.synchronize()
        assert _eq(ab._seq_lens_cuda, af._seq_lens_cuda) and _eq(ab.kv_lens_cuda, af.kv_lens_cuda)
        assert _eq(wb._kv_rewind_amount, wf._kv_rewind_amount) and ab.updates == af.updates
        assert list(ab._saved_tensors) == list(af._saved_tensors)


def test_worker_path_captured_in_a_graph(monkeypatch):
    """The fused step captured once and replayed with new logits / drafts; the built-in eagerly."""
    pytest.importorskip("flashinfer")
    monkeypatch.setattr(PV, "ENABLED", True)
    vocab, k, gens = 4096, 7, 2
    g = torch.Generator(device="cuda").manual_seed(3)
    wb, wf = _worker(3.05), _worker(3.05)
    seq = torch.randint(1, 1 << 16, (gens + 2,), generator=g, device="cuda", dtype=torch.int32)
    kv = torch.randint(1, 1 << 16, (gens + 2,), generator=g, device="cuda", dtype=torch.int32)
    ab, af = _Attn(gens, seq.clone(), kv.clone()), _Attn(gens, seq.clone(), kv.clone())
    sm_eager = _spec_metadata(gens, k, True, graph=False)
    sm_graph = _spec_metadata(gens, k, True, graph=True)
    logits, drafts, probs = _case(g, gens, k, vocab)
    # One eager step of each first: JIT builds and the forced-acceptance pool outside the capture.
    lb, lf = logits.clone(), logits.clone()
    accb, numb = _builtin_step(wb, ab, sm_eager, lb, drafts, probs, gens)
    accf, numf, _ = _fused_step(wf, af, sm_eager, lf, drafts, probs, gens)
    torch.cuda.synchronize()
    _compare_state(wb, wf, ab, af, accb, numb, accf, numf, lb, lf, "eager")
    for a in (ab, af):
        a.restore_from_spec_dec()
    s_logits, s_drafts, s_probs = logits.clone(), drafts.clone(), probs.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        accf, numf, rec = _fused_step(wf, af, sm_graph, s_logits, s_drafts, s_probs, gens)
    swapped = af._seq_lens_cuda
    af.restore_from_spec_dec()
    for step in range(4):
        logits, drafts, probs = _case(g, gens, k, vocab)
        s_logits.copy_(logits)
        s_drafts.copy_(drafts)
        s_probs.copy_(probs)
        graph.replay()
        lb = logits.clone()
        accb, numb = _builtin_step(wb, ab, sm_eager, lb, drafts, probs, gens)
        torch.cuda.synchronize()
        where = ("replay", step)
        assert _eq(accb, accf) and _eq(numb, numf) and _eq(lb, s_logits), where
        assert _eq(ab._seq_lens_cuda, swapped) and _eq(ab.kv_lens_cuda, af.kv_lens_cuda), where
        assert _eq(wb._kv_rewind_amount, rec.post_verify.rewind), where
        assert _eq(wb._force_accept_rng_counter, wf._force_accept_rng_counter), where
        ab.restore_from_spec_dec()
