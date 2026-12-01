# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen levers ``gen_pad_route`` / ``a2a_stack_pad_route``: the drafter-side and sampler kernels of the served DFlash 2
step on CUDA-graph padding requests (one GPU).

With the levers a padding row's MoE output is 0 instead of its experts' sum, so everything downstream of the target's
MoE layers sees other values in the padding requests' rows. The engine appends its CUDA-graph padding after the real
requests (``cuda_graph_runner``: dummy rows are tail-only); attention-DP dummies and graph dummies share the drafter's
dummy slot and the sampler's scratch row. Each test runs one step of ``R`` real requests followed by ``P`` padding
requests (8 rows each: the token and its 7 drafts) with the padding requests' inputs set to several values (as
generated -- copies of one dummy request --, zeros, the dtype's extremes, NaN, +-inf, random; valid ids where a kernel
indexes by them) and asserts every real request's outputs bitwise identical across the variants:

1. DFlash 2 block convolution: the torch chain (``modeling_dflash.dflash2_grouped_conv``) and the fused Triton op
   (gen lever ``drafter_conv_fused``), directly and through ``DFlash2BlockConv.prepare`` / ``finish`` (its projection
   GEMM included). Row ``8 b`` reads the previous request's last row times 0.0; padding is after every real row.
2. The selector's top-16 (``DFlashWorker._dflash2_global_top_k``): the logit fold (``drafter_logit_fold``, on the
   head's BF16 output), the fused top-k on the transformed logits (``drafter_topk_fused``: the fold's decline) and
   ``torch.topk`` (neither lever).
3. The draft path: greedy (``_apply_dflash2_selector`` with a real ``DFlash2CandidateSelector`` and the walk, then
   ``sample_draft_tokens``) and sampled (``_sample_dflash2_block``, seeded per request, storing each request's
   proposal into ``draft_probs`` at its slot; padding requests at the scratch row): tokens, block logits and the real
   slots' proposal rows; the sampled path stock and with the served gen role's fused launches
   (``TRTLLM_DFLASH_PATH_SAMPLE_FUSED``, ``TRTLLM_DFLASH_PROPOSAL_STORE_FUSED``).
4. Forced acceptance (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=3.05``): ``_apply_force_accepted_tokens`` over
   several steps.
5. Verification (``_accept_draft_tokens``): greedy (``_sample_and_accept_draft_tokens_base``) and rejection sampling
   (seeded per request; the padding rows zeroed through the scratch row, or not), forced acceptance off and 3.05;
   rejection stock and with the served gen role's fused launches (``TRTLLM_RS_SLOT_CHAIN``, ``TRTLLM_RS_FUSED_PROBS``,
   ``TRTLLM_RS_CHAIN_SPLIT=10``).
6. The dummy slot: the drafter context store and commit on the paged context arena (the served drafter attention
   backend TRTLLM: the batch row keys the block table, every padding row maps the padding request's pages, the dummy
   slot's length is emptied) through the step's built-in order (acceptance with forced 3.05, the KV bump,
   ``prepare_1st_drafter_inputs`` with the context hoist of ``drafter_ctx_hoist``, the restore): the real requests'
   drafter inputs, context lengths and context pages.
7. The drafter attention's block fixup (each query's later block keys merged into the causal paged-FMHA result):
   ``block_upper_triangle_fixup`` (compiled) and ``dflash_fixup_fast.fixup`` (``TRTLLM_DFLASH_FIXUP_FAST``, served), on
   the served layout (q / k / v column slices of one qkv row per token).

Not isolated here: the rest of the drafter's forward (its layers and the paged-context TRTLLM-Gen FMHA) and the target
forward need the full models; their per-request reads are keyed by the batch row / slot that piece 6 checks is each
real request's own. ``step_staging`` only moves host-to-device copies; ``prep_rows`` / ``prep_append_fold`` are
target-side and write padding rows into the padding request's own pages (guarded by the lever).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.models import modeling_dflash as _md
from tensorrt_llm._torch.speculative import dflash as _dflash
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec import (  # noqa: E501
    dflash2_block_conv as conv_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec import (  # noqa: E501
    vocab_topk as topk_module,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the served drafter / sampler kernels need a GPU")

DEV = torch.device("cuda")
#: Drafts per request, rows per request, real and padding requests of the step.
K, BLOCK, R, P = 7, 8, 3, 3
B = R + P
#: The Muse Spark Open drafter: hidden 8192, conv group 16, vocabulary 202,048, selector top-16, its logit transform.
H_DRAFT, GROUP, VOCAB, TOPK = 8192, 16, 202048, 16
MULTIPLIER, SOFTCAP = 0.1767766952966369, 20.0
#: Slots of the sampler / drafter state: the real requests' slots, the dummy slot (the scratch row) last.
SLOTS = 9
DUMMY = SLOTS - 1
REAL_SLOTS = (4, 0, 3)
DFLASH7 = SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=K))

FLOAT_KINDS = ("as_generated", "zeros", "extreme", "nan", "inf", "random")
ID_KINDS = ("as_generated", "zeros", "last", "random")


@pytest.fixture(autouse=True)
def _no_grad():
    """The served step runs without autograd (the modules' weights are parameters)."""
    with torch.no_grad():
        yield


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(seed)


def requests_rows(first, last, per_request):
    """The row slice of requests [first, last) in a request-major tensor of ``per_request`` rows each."""
    return slice(first * per_request, last * per_request)


def with_padding(t, rows, kind, seed=0):
    """``t`` (float) with ``rows`` of its first dimension set to ``kind`` (``FLOAT_KINDS``)."""
    t = t.clone()
    p = t[rows]
    if kind == "as_generated":
        pass
    elif kind == "zeros":
        p.zero_()
    elif kind == "extreme":
        big = torch.finfo(t.dtype).max
        p.fill_(big)
        p[..., 1::2] = -big
    elif kind == "nan":
        p.fill_(float("nan"))
    elif kind == "inf":
        p.fill_(float("inf"))
        p[..., 1::2] = float("-inf")
    elif kind == "random":
        p.copy_((torch.randn(p.shape, generator=gen(seed + 7), device=DEV) * 1e3).to(t.dtype))
    else:
        raise ValueError(kind)
    return t


def with_padding_ids(t, rows, kind, high, seed=0):
    """``t`` (integer ids in [0, high)) with ``rows`` set to ``kind`` (``ID_KINDS``)."""
    t = t.clone()
    p = t[rows]
    if kind == "zeros":
        p.zero_()
    elif kind == "last":
        p.fill_(high - 1)
    elif kind == "random":
        p.copy_(torch.randint(0, high, p.shape, generator=gen(seed + 11), device=DEV).to(t.dtype))
    elif kind != "as_generated":
        raise ValueError(kind)
    return t


def as_dummies(t, per_request):
    """``t`` (request-major, ``per_request`` rows each) with every padding request a copy of one dummy request."""
    t = t.clone()
    dummy = t[requests_rows(R, R + 1, per_request)].clone()
    for q in range(R, B):
        t[requests_rows(q, q + 1, per_request)] = dummy
    return t


def same_bits(a, b):
    if a.dtype.is_floating_point:
        width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return a.shape == b.shape and torch.equal(a.contiguous().view(width), b.contiguous().view(width))
    return torch.equal(a, b)


def assert_same_real(outs, what, pads=None):
    """Every variant's real-request outputs are the first variant's, bit for bit. ``pads`` (control): the padding
    requests' outputs per variant, of which some must differ from the first's (the variants reached the kernel)."""
    (k0, ref), *rest = outs.items()
    for kind, got in rest:
        for name in ref:
            assert same_bits(got[name], ref[name]), f"{what}: {name} differs between padding {k0} and {kind}"
    if pads is not None:
        (_, p0), *others = pads.items()
        assert any(not same_bits(p, p0) for _, p in others), f"{what}: no padding variant changed the padding outputs"


# ----------------------------------------------------------------------------------------------- 1. block conv


def _conv_inputs(seed):
    g = gen(seed)
    t = B * BLOCK
    hidden = as_dummies((torch.randn(t, H_DRAFT, generator=g, device=DEV) * 2).to(torch.bfloat16), BLOCK)
    coeff = as_dummies((torch.randn(t, 2, 2, H_DRAFT // GROUP, generator=g, device=DEV) * 0.3).to(torch.bfloat16),
                       BLOCK)
    base = (torch.randn(2, H_DRAFT, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    return hidden, coeff, base


@pytest.mark.parametrize("path", ["torch", "fused"])
def test_block_conv_real_rows_ignore_padding_rows(path):
    """The served call: ``hidden [8 B, 8192]``, ``delta`` = ``coefficients[:, 0]`` of ``[8 B, 2, 2, 512]`` (strided)."""
    hidden, coeff, base = _conv_inputs(1)
    pad, real = requests_rows(R, B, BLOCK), requests_rows(0, R, BLOCK)
    original = getattr(_md.dflash2_grouped_conv, "_d8_original", _md.dflash2_grouped_conv)
    outs, pads = {}, {}
    for kind in FLOAT_KINDS:
        x = with_padding(hidden, pad, kind, 1)
        delta = with_padding(coeff, pad, kind, 2)[:, 0]
        if path == "fused":
            conv_module.dflash2_block_conv.is_valid(x, delta, base, BLOCK, GROUP)  # the lever's wrapper takes it
            out = conv_module.dflash2_block_conv(x, delta, base, BLOCK, GROUP)
        else:
            out = original(x, delta, base, BLOCK, GROUP)
        outs[kind] = dict(out=out[real])
        pads[kind] = out[pad]
    assert_same_real(outs, f"block conv {path}", pads)


@pytest.mark.parametrize("fused", [False, True], ids=["torch", "drafter_conv_fused"])
def test_block_conv_module_real_rows_ignore_padding_rows(fused, monkeypatch):
    """``DFlash2BlockConv.prepare`` (projection GEMM + side-0 conv) and ``finish`` (side-1 conv), with the module
    function the lever installs (``gen_levers.install_drafter_conv_fused``) or the image's."""
    monkeypatch.setattr(_md, "dflash2_grouped_conv", getattr(_md.dflash2_grouped_conv, "_d8_original",
                                                             _md.dflash2_grouped_conv))
    if fused:
        gen_levers.install_drafter_conv_fused(DFLASH7)
        assert getattr(_md.dflash2_grouped_conv, "_d8_original", None) is not None
    g = gen(3)
    groups = H_DRAFT // GROUP
    conv = _md.DFlash2BlockConv(
        base_kernel=(torch.randn(2, 2, H_DRAFT, generator=g, device=DEV) * 0.5).to(torch.bfloat16),
        kernel_projection_weight=(torch.randn(2 * 2 * groups, H_DRAFT, generator=g, device=DEV) * 0.01).to(
            torch.bfloat16),
        taps=2, group_size=GROUP, hidden_size=H_DRAFT).to(DEV)
    t = B * BLOCK
    x0 = as_dummies((torch.randn(t, H_DRAFT, generator=g, device=DEV) * 2).to(torch.bfloat16), BLOCK)
    y0 = as_dummies((torch.randn(t, H_DRAFT, generator=g, device=DEV) * 2).to(torch.bfloat16), BLOCK)
    pad, real = requests_rows(R, B, BLOCK), requests_rows(0, R, BLOCK)
    outs, pads = {}, {}
    for kind in FLOAT_KINDS:
        x, y = with_padding(x0, pad, kind, 4), with_padding(y0, pad, kind, 5)
        if fused:  # the fused op takes the module's calls (else the wrapper falls back to the torch chain)
            coefficients = conv.kernel_projection(x).view(t, 2, 2, groups)
            conv_module.dflash2_block_conv.is_valid(x, coefficients[:, 0], conv.base_kernel[0], BLOCK, GROUP)
            conv_module.dflash2_block_conv.is_valid(y, coefficients[:, 1], conv.base_kernel[1], BLOCK, GROUP)
        convolved, coefficients = conv.prepare(x, BLOCK)
        finished = conv.finish(y, coefficients, BLOCK)
        outs[kind] = dict(convolved=convolved[real], coefficients=coefficients[real], finished=finished[real])
        pads[kind] = finished[pad]
    assert_same_real(outs, f"DFlash2BlockConv fused={fused}", pads)


# ----------------------------------------------------------------------------------------------- 2. / 3. drafter


class Drafter(_md.DFlashForCausalLM):
    """Stand-in DFlash 2 drafter: the served transform (multiplier, soft cap) and a real candidate selector."""

    def __init__(self, rank=32, hidden=H_DRAFT, seed=5):
        torch.nn.Module.__init__(self)
        g = torch.Generator().manual_seed(seed)
        pred = (torch.randn(VOCAB, rank, generator=g) / 4).to(torch.bfloat16)
        succ = (torch.randn(VOCAB, rank, generator=g) / 4).to(torch.bfloat16)
        proj = (torch.randn(rank, hidden, generator=g) / 64).to(torch.bfloat16)
        self.candidate_selector = _md.DFlash2CandidateSelector(pred, succ, proj, TOPK, VOCAB, rank).to(DEV)
        self.logit_multiplier, self.logit_softcap = MULTIPLIER, SOFTCAP


def bare_worker(force=0.0):
    w = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    torch.nn.Module.__init__(w)
    w.spec_config = SimpleNamespace(max_draft_len=K, mask_token_id=None)
    w.force_num_accepted_tokens = force
    w._force_accept_rng_pool = None
    w._force_accept_rng_counter = None
    w.guided_decoder = None
    w.mapping = None
    w._d2t = None
    w._fold_draft_model = None
    w._kv_rewind_pending = False
    w._kv_rewind_amount = None
    w._kv_rewind_nc = None
    w._kv_rewind_bs = None
    return w


def install_selector_levers(monkeypatch, fold=True, topk=True):
    """The served drafter top-k levers (``drafter_topk_fused``, ``drafter_logit_fold``), restored after the test.
    Returns the list each fold call's outcome is appended to (False: the fold declined)."""
    for name in ("_DRAFT_TOPK", "_DRAFT_TOPK_SOURCE", "_DRAFT_LOGIT_FOLD", "_DRAFT_LOGIT_FOLD_SOURCE"):
        monkeypatch.setattr(_dflash, name, None if not name.endswith("SOURCE") else getattr(_dflash, name, ""))
    calls = []
    if topk:
        gen_levers.install_drafter_topk_fused(DFLASH7)
    if fold:
        monkeypatch.setattr(gen_levers, "_LOGIT_FOLD", None)
        gen_levers.install_drafter_logit_fold(DFLASH7)
        inner = _dflash._DRAFT_LOGIT_FOLD

        def recorded(logits, k, model):
            out = inner(logits, k, model)
            calls.append(out is not None)
            return out

        monkeypatch.setattr(_dflash, "_DRAFT_LOGIT_FOLD", recorded)
    return calls


def head_logits(seed):
    """The drafter head's BF16 output ``[B, K, V]``, padding requests copies of one dummy request."""
    x = (torch.randn(B * K, VOCAB, generator=gen(seed), device=DEV) * 12).to(torch.bfloat16)
    return as_dummies(x, K).view(B, K, VOCAB)


@pytest.mark.parametrize("path", ["drafter_logit_fold", "drafter_topk_fused", "torch_topk"])
def test_selector_top_k_real_requests_ignore_padding(path, monkeypatch):
    calls = install_selector_levers(monkeypatch, fold=path == "drafter_logit_fold", topk=path != "torch_topk")
    drafter = Drafter()
    worker = bare_worker()
    x0 = head_logits(21)
    pad = slice(R, B)
    outs, pads = {}, {}
    for kind in FLOAT_KINDS:
        x = with_padding(x0, pad, kind, 21)
        if path == "drafter_logit_fold":
            assert worker._logit_fold_applies(drafter, drafter.apply_draft_logit_transform, x)
            object.__setattr__(worker, "_fold_draft_model", drafter)
        else:  # the worker transforms before the top-k when the fold does not apply
            x = drafter.apply_draft_logit_transform(x)
            if path == "drafter_topk_fused":
                topk_module.vocab_topk.is_valid(x, TOPK)  # the lever's wrapper takes it (else torch.topk)
        ids, unary, _block = _dflash.DFlashWorker._dflash2_global_top_k(worker, x, None, TOPK, VOCAB)
        outs[kind] = dict(ids=ids[:R], unary=unary[:R])
        pads[kind] = ids[R:]
    if path == "drafter_logit_fold":
        assert calls == [True] * len(FLOAT_KINDS), f"the fold declined: {calls}"
    assert_same_real(outs, f"selector top-k {path}", pads)


def selector_inputs(seed):
    g = gen(seed)
    hidden = as_dummies(torch.randn(B * K, H_DRAFT, generator=g, device=DEV).to(torch.bfloat16), K)
    hidden = hidden.view(B, K, H_DRAFT)
    anchor = torch.randint(0, VOCAB, (B,), generator=g, device=DEV)
    anchor[R:] = anchor[R]
    return head_logits(seed + 1), hidden, anchor


def walk_spec():
    return SimpleNamespace(is_cuda_graph=False, is_ragged_verify=False, wants_advanced_draft_sampling=False,
                           runtime_draft_len=K, draft_vocab_size=VOCAB,
                           batch_indices_cuda=torch.arange(64, dtype=torch.int32, device=DEV))


def test_greedy_draft_path_real_requests_ignore_padding(monkeypatch):
    """The served greedy drafting chain from the head output: fold top-16, the selector's edge scores, the walk, the
    block logits, the argmax tokens."""
    calls = install_selector_levers(monkeypatch)
    drafter = Drafter()
    worker = bare_worker()
    spec = walk_spec()
    logits0, hidden0, anchor0 = selector_inputs(31)
    pad = slice(R, B)
    outs, pads = {}, {}
    for i, kind in enumerate(FLOAT_KINDS):
        logits = with_padding(logits0, pad, kind, 31)
        hidden = with_padding(hidden0, pad, kind, 32)
        anchor = with_padding_ids(anchor0, pad, ID_KINDS[i % len(ID_KINDS)], VOCAB, 33)
        object.__setattr__(worker, "_fold_draft_model", drafter if worker._logit_fold_applies(
            drafter, drafter.apply_draft_logit_transform, logits) else None)
        block = worker._apply_dflash2_selector(drafter, logits, hidden, anchor, spec)
        tokens = worker.sample_draft_tokens(block, spec, B, num_contexts=0)
        outs[kind] = dict(tokens=tokens.view(B, K)[:R], block=block[:R])
        pads[kind] = block[R:]
    assert calls == [True] * len(FLOAT_KINDS), f"the fold declined: {calls}"
    assert_same_real(outs, "greedy draft path", pads)


def sampling_spec(seeds, draft_probs, slot_ids):
    return SimpleNamespace(
        request_temperatures=torch.full((B,), 0.8, device=DEV),
        request_top_ks=torch.zeros(B, dtype=torch.int32, device=DEV),
        request_top_ps=torch.ones(B, device=DEV),
        request_min_ps=torch.zeros(B, device=DEV),
        request_seeds=seeds, request_offsets=torch.full((B,), 4096, dtype=torch.int64, device=DEV),
        rng_draft_slot=lambda step: K + 1 + step,
        advanced_sampling_mode=AdvancedSamplingMode.FULL, batch_slot_ids=slot_ids, draft_probs=draft_probs,
        draft_probs_last_dim=0, wants_advanced_draft_sampling=True, is_cuda_graph=False, is_ragged_verify=False)


#: The served gen role's fused sampler launches (its env), per piece.
SERVED_DRAFT_ENV = {"TRTLLM_DFLASH_PATH_SAMPLE_FUSED": "1", "TRTLLM_DFLASH_PROPOSAL_STORE_FUSED": "1"}
SERVED_VERIFY_ENV = {"TRTLLM_RS_SLOT_CHAIN": "1", "TRTLLM_RS_FUSED_PROBS": "1", "TRTLLM_RS_CHAIN_SPLIT": "10"}


def counting(monkeypatch, module, name, counts):
    """Wrap ``module.name`` to count its calls in ``counts[name]``."""
    inner = getattr(module, name)

    def wrapped(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return inner(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapped)


@pytest.mark.parametrize("env", ["stock", "served_fused"])
def test_sampled_draft_path_real_requests_ignore_padding(env, monkeypatch):
    """``_sample_dflash2_block`` (rejection-sampling deployments): the fold top-16, the selector, the ancestral draws
    seeded per request, and the proposal store into ``draft_probs`` -- the real requests' slots, the padding requests'
    scratch row. Real tokens and real slots' rows bitwise; slots outside the step untouched."""
    from tensorrt_llm._torch.speculative.rs_fused import draft_store, path_sample

    for name in SERVED_DRAFT_ENV:
        monkeypatch.delenv(name, raising=False)
    counts = {}
    if env == "served_fused":
        for name, value in SERVED_DRAFT_ENV.items():
            monkeypatch.setenv(name, value)
        counting(monkeypatch, path_sample, "sample_paths", counts)
        counting(monkeypatch, draft_store, "store_proposals", counts)
    calls = install_selector_levers(monkeypatch)
    drafter = Drafter()
    worker = bare_worker()
    logits0, hidden0, anchor0 = selector_inputs(41)
    slot_ids = torch.tensor(list(REAL_SLOTS) + [DUMMY] * P, dtype=torch.long, device=DEV)
    seeds0 = torch.tensor([1001, 1002, 1003] + [7] * P, dtype=torch.int64, device=DEV)
    pad = slice(R, B)
    untouched = [s for s in range(SLOTS + 1) if s not in REAL_SLOTS and s != DUMMY]
    outs, pads = {}, {}
    for i, kind in enumerate(FLOAT_KINDS):
        logits = with_padding(logits0, pad, kind, 41)
        hidden = with_padding(hidden0, pad, kind, 42)
        anchor = with_padding_ids(anchor0, pad, ID_KINDS[i % len(ID_KINDS)], VOCAB, 43)
        seeds = with_padding_ids(seeds0, pad, ID_KINDS[i % len(ID_KINDS)], 1 << 30, 44)
        draft_probs = torch.full((SLOTS + 1, K, VOCAB), 7.0, device=DEV)
        spec = sampling_spec(seeds, draft_probs, slot_ids)
        object.__setattr__(worker, "_fold_draft_model", drafter if worker._logit_fold_applies(
            drafter, drafter.apply_draft_logit_transform, logits) else None)
        tokens, vocab = worker._sample_dflash2_block(drafter, logits, hidden, anchor, spec, 0, B)
        assert vocab == VOCAB and spec.draft_probs_last_dim == VOCAB
        assert bool((draft_probs[untouched] == 7.0).all()), "a slot outside the step was written"
        outs[kind] = dict(tokens=tokens[:R], proposals=draft_probs[list(REAL_SLOTS)].clone())
        pads[kind] = draft_probs[DUMMY].clone()
    assert calls == [True] * len(FLOAT_KINDS), f"the fold declined: {calls}"
    if env == "served_fused":
        assert counts == {"sample_paths": len(FLOAT_KINDS), "store_proposals": len(FLOAT_KINDS)}, counts
    assert_same_real(outs, f"sampled draft path ({env})", pads)


# ----------------------------------------------------------------------------------------------- 4. / 5. sampler


def test_forced_acceptance_real_requests_ignore_padding():
    """3.05: 4 accepted, 5 with probability 0.05, per batch position and step (the fixed pool and the step counter);
    the padding requests' incoming counts change nothing of the real requests'."""
    w = bare_worker(3.05)
    spec = SimpleNamespace(is_cuda_graph=False)
    base = torch.tensor([3, 8, 1] + [1] * P, dtype=torch.int32, device=DEV)
    outs = {}
    for kind, pad_value in (("as_generated", None), ("zeros", 0), ("large", 1 << 30), ("negative", -5), ("eight", 8)):
        if w._force_accept_rng_counter is not None:
            w._force_accept_rng_counter.zero_()
        steps = []
        for _ in range(40):  # enough steps for some 5s at 0.05 over the real positions
            n = base.clone()
            if pad_value is not None:
                n[R:] = pad_value
            steps.append(w._apply_force_accepted_tokens(n, 0, K, spec_metadata=spec)[:R].clone())
        outs[kind] = dict(num_accepted=torch.stack(steps))
    ref = outs["as_generated"]["num_accepted"]
    assert set(ref.unique().tolist()) <= {4, 5}
    assert_same_real(outs, "forced acceptance")


def verify_inputs(seed, vocab):
    """Target logits ``[B * 8, V]`` with a spike at each position's target token and drafts that follow the targets up
    to a random cut, padding requests copies of one dummy request."""
    g = torch.Generator().manual_seed(seed)
    tgt = torch.randint(0, vocab, (B, K + 1), generator=g)
    logits = torch.randn((B * (K + 1), vocab), generator=g) * 2
    logits[torch.arange(B * (K + 1)), tgt.reshape(-1)] += 12.0
    drafts = tgt[:, :K].clone()
    cut = torch.randint(0, K + 1, (B,), generator=g)
    for i in range(B):
        if cut[i] < K:
            drafts[i, cut[i]] = (drafts[i, cut[i]] + 1) % vocab
    logits = as_dummies(logits.to(DEV), K + 1)
    drafts = drafts.to(torch.int32).to(DEV)
    drafts[R:] = drafts[R]
    return logits, drafts


def verify_spec(mode, seeds, draft_probs, zero_padding):
    """The spec metadata ``_accept_draft_tokens`` reads; ``mode`` greedy (an all-greedy batch) or rejection."""
    rows = B * (K + 1)
    return SimpleNamespace(
        is_cuda_graph=False, is_ragged_verify=False, runtime_draft_len=K,
        use_rejection_sampling=mode == "rejection", is_all_greedy_sample=mode == "greedy",
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
        temperatures=torch.full((rows,), 0.9, device=DEV), top_ks=torch.zeros(rows, dtype=torch.int32, device=DEV),
        top_ps=torch.ones(rows, device=DEV), min_ps=torch.zeros(rows, device=DEV),
        batch_slot_ids=torch.tensor(list(REAL_SLOTS) + [DUMMY] * P, dtype=torch.long, device=DEV),
        dummy_slot_row=DUMMY if zero_padding else 0,
        draft_probs=draft_probs, draft_probs_last_dim=draft_probs.shape[-1],
        draft_probs_vocab_size=draft_probs.shape[-1],
        full_draft_probs=None, request_seeds=seeds,
        request_offsets=torch.full((B,), 8192, dtype=torch.int64, device=DEV), rng_accept_slot=2 * K + 1,
        total_verify_tokens=None, verify_lens=None, qo_indptr=None, d2t_target_indices=None, enable_penalty=False)


@pytest.mark.parametrize("env", ["stock", "served_fused"])
@pytest.mark.parametrize("force", [0.0, 3.05])
@pytest.mark.parametrize("mode", ["greedy", "rejection_zeroed", "rejection"])
def test_verification_real_requests_ignore_padding(mode, force, env, monkeypatch):
    """``_accept_draft_tokens`` on a step whose padding requests' target logits, drafts, draft proposals (the scratch
    row) and seeds take every variant: the real requests' accepted tokens and counts bitwise."""
    from tensorrt_llm._torch.speculative.rs_fused import chain, probs

    if mode == "greedy" and env != "stock":
        pytest.skip("the strict acceptance has no fused launch")
    for name in SERVED_VERIFY_ENV:
        monkeypatch.delenv(name, raising=False)
    counts = {}
    if env == "served_fused":
        for name, value in SERVED_VERIFY_ENV.items():
            monkeypatch.setenv(name, value)
        chain.prepare(DEV)
        counting(monkeypatch, probs, "fused_probs", counts)
        counting(monkeypatch, chain, "rejection_sampling_slots_split", counts)
    vocab = 32000
    w = bare_worker(force)
    logits0, drafts0 = verify_inputs(51, vocab)
    g = gen(52)
    probs0 = torch.softmax(torch.randn((SLOTS + 1, K, vocab), generator=g, device=DEV) * 3, dim=-1)
    seeds0 = torch.tensor([2001, 2002, 2003] + [7] * P, dtype=torch.int64, device=DEV)
    pad_rows = requests_rows(R, B, K + 1)
    outs, pads = {}, {}
    for i, kind in enumerate(FLOAT_KINDS):
        if w._force_accept_rng_counter is not None:
            w._force_accept_rng_counter.zero_()
        logits = with_padding(logits0, pad_rows, kind, 53)
        id_kind = ID_KINDS[i % len(ID_KINDS)]
        drafts = with_padding_ids(drafts0, slice(R, B), id_kind, vocab, 54)
        probs = with_padding(probs0, slice(DUMMY, DUMMY + 1), kind, 55)
        seeds = with_padding_ids(seeds0, slice(R, B), id_kind, 1 << 30, 56)
        spec = verify_spec("greedy" if mode == "greedy" else "rejection", seeds, probs, mode == "rejection_zeroed")
        if mode != "greedy":
            assert w._can_use_rejection_sampling(spec)
        accepted, num_accepted = w._accept_draft_tokens(logits, drafts, 0, B, spec)
        outs[kind] = dict(accepted=accepted[:R], num_accepted=num_accepted[:R])
        pads[kind] = accepted[R:]
    ref = outs["as_generated"]["num_accepted"]
    assert bool(((ref >= 1) & (ref <= K + 1)).all())
    if env == "served_fused":
        n = len(FLOAT_KINDS)
        assert counts == {"fused_probs": n, "rejection_sampling_slots_split": n}, counts
    assert_same_real(outs, f"verification {mode} force {force} ({env})", pads)


# ----------------------------------------------------------------------------------------------- 6. dummy slot

#: The drafter-context stand-in's geometry (small: the store and commit are per row) and the paged arena's.
TH, PROJ, LAYERS, NKV, HD, SMALL_VOCAB, MASK_ID = 64, 32, 2, 2, 128, 500, 7
PAGE, PAGES_PER_ROW = 32, 8
MAXCTX = 10_000


class ContextDrafter(torch.nn.Module):
    """The drafter methods the context store calls (deterministic, row-local: projection, K / V with RoPE-like
    position scaling) and the embedding ``prepare_1st_drafter_inputs`` reads."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.fc = torch.nn.Parameter((torch.randn(PROJ, TH, generator=g) / 8).to(torch.bfloat16).to(DEV),
                                     requires_grad=False)
        self.hidden_norm = torch.nn.Identity()
        self.wk = (torch.randn(LAYERS, NKV * HD, PROJ, generator=g) / 4).to(DEV)
        self.wv = (torch.randn(LAYERS, NKV * HD, PROJ, generator=g) / 4).to(DEV)
        embed = torch.nn.Embedding(SMALL_VOCAB, TH).to(DEV)
        self.draft_model_full = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
        self.mask_token_id = MASK_ID

    def project_target_hidden(self, hs):
        return torch.nn.functional.linear(hs, self.fc)

    def precompute_context_kv(self, proj, pos):
        rope = torch.cos(pos.float())[:, None, None, None]
        k = torch.einsum("np,lkp->nlk", proj.float(), self.wk).reshape(-1, LAYERS, NKV, HD) * rope
        v = torch.einsum("np,lkp->nlk", proj.float(), self.wv).reshape(-1, LAYERS, NKV, HD)
        return k.to(proj.dtype), v.to(proj.dtype)


class Meta(AttentionMetadata):
    """The built-in AttentionMetadata's spec-dec save / restore, without its constructor."""


def make_meta():
    m = object.__new__(Meta)
    m._saved_tensors = {}
    m._num_contexts = 0
    m._num_ctx_tokens = 0
    m.cross = None
    m._seq_lens = torch.full((B,), K + 1, dtype=torch.int32)
    m._seq_lens_cuda = torch.full((B,), K + 1, dtype=torch.int32, device=DEV)
    m.kv_lens_cuda = torch.arange(100, 100 + B + 3, dtype=torch.int32, device=DEV)
    return m


def paged_worker(force):
    """A ``DFlashWorker`` over the paged drafter context (the TRTLLM drafter attention backend): the manager's block
    table keyed by batch row -- each real request its own pages, every padding row the padding request's pages --, the
    real requests on their slots, the padding requests on the dummy slot (emptied after every length update)."""
    w = bare_worker(force)
    w._resolved_mask_token_id = None
    w._compute_block_size = BLOCK
    w._ctx_buf_inited = True
    w._max_ctx = MAXCTX
    w._ctx_len = torch.tensor([60, 3, 0, 44, 51, 9, 70, 12, 0], dtype=torch.long, device=DEV)
    w._ctx_base = None
    w._batch_to_slot = torch.tensor(list(REAL_SLOTS) + [DUMMY] * P, dtype=torch.long, device=DEV)
    w._dummy_slot = DUMMY
    w._ctx_keep = 0
    w._ctx_off = None
    w._ctx_k_buf = w._ctx_v_buf = None
    w._ctx_hoist = None
    w._ctx_paged = True
    w._ctx_page_size = PAGE
    pages = (R + 2) * PAGES_PER_ROW  # the real requests', the padding request's, untouched ones
    w._ctx_kv_buf = torch.zeros((LAYERS, pages, 2, NKV, PAGE, HD), dtype=torch.bfloat16, device=DEV)
    table = torch.zeros((SLOTS, PAGES_PER_ROW), dtype=torch.int32)
    for row in range(SLOTS):
        owner = row if row < R else R  # rows past the real requests: the padding request's pages
        table[row] = torch.arange(owner * PAGES_PER_ROW, (owner + 1) * PAGES_PER_ROW, dtype=torch.int32)
    w._ctx_block_tables = table.to(DEV)
    w._ctx_block_indptr = torch.arange(0, (SLOTS + 1) * PAGES_PER_ROW, PAGES_PER_ROW, dtype=torch.int32, device=DEV)
    w._ctx_block_counts = torch.full((SLOTS,), PAGES_PER_ROW, dtype=torch.long, device=DEV)
    w._ctx_page_table = None
    w._ctx_kv_last_page_len = torch.full((SLOTS,), PAGE, dtype=torch.int32, device=DEV)
    w._ctx_paged_append = None
    w._ctx_unified_cache = False
    w._ctx_refused_rows = torch.zeros(1, dtype=torch.long, device=DEV)
    return w


def paged_step(w, drafter, logits, drafts, captured, attn):
    """``_forward_impl``'s order on a generation-only step, from the acceptance to the restore, with the context
    hoist."""
    spec = SimpleNamespace(is_cuda_graph=False, is_ragged_verify=False, is_all_greedy_sample=True, runtime_draft_len=K,
                           hidden_size=TH, draft_tokens=drafts.reshape(-1), use_rejection_sampling=False,
                           enable_penalty=False, get_hidden_states=lambda n: captured[:n])
    w._ctx_hoist = w._launch_ctx_hoist(drafter, spec, attn, B * (K + 1), 0, B)
    assert w._ctx_hoist is not None, "the context hoist did not launch"
    accepted, num_accepted = w._accept_draft_tokens(logits, drafts, 0, B, spec)
    w._prepare_attn_metadata_for_dflash(attn, spec)
    w._prepare_kv_for_draft_forward(attn, num_accepted, 0, B)
    inputs = w.prepare_1st_drafter_inputs(None, None, None, accepted, num_accepted, attn, spec, drafter, B * (K + 1))
    w._join_ctx_hoist()
    w._restore_attn_metadata_from_spec_dec(attn)
    return accepted, num_accepted, inputs


def test_dummy_slot_paged_context_real_requests_ignore_padding(monkeypatch):
    """Two steps per variant (the dummy slot emptied in between): the padding requests' target logits, drafts and
    captured hidden rows take every variant; the real requests' accepted tokens, drafter inputs, slot lengths, KV
    bump and context pages bitwise, the dummy slot empty, the pages of no request untouched."""
    monkeypatch.setattr(_dflash, "_DRAFT_CTX_HOIST_SOURCE", "test")
    drafter = ContextDrafter()
    pad_rows = requests_rows(R, B, K + 1)
    real_pages = slice(0, R * PAGES_PER_ROW)
    free_pages = slice((R + 1) * PAGES_PER_ROW, (R + 2) * PAGES_PER_ROW)
    others = [s for s in range(SLOTS) if s != DUMMY]
    pad_pages = slice(R * PAGES_PER_ROW, (R + 1) * PAGES_PER_ROW)
    outs, pads = {}, {}
    for i, kind in enumerate(FLOAT_KINDS):
        w = paged_worker(3.05)
        attn = make_meta()
        got = {}
        for step in range(2):
            logits0, drafts0 = verify_inputs(60 + step, SMALL_VOCAB)
            captured0 = as_dummies((torch.randn(B * (K + 1), TH, generator=gen(70 + step), device=DEV)).to(
                torch.bfloat16), K + 1)
            logits = with_padding(logits0, pad_rows, kind, 61 + step)
            drafts = with_padding_ids(drafts0, slice(R, B), ID_KINDS[i % len(ID_KINDS)], SMALL_VOCAB, 62 + step)
            captured = with_padding(captured0, pad_rows, kind, 63 + step)
            accepted, num_accepted, inputs = paged_step(w, drafter, logits, drafts, captured, attn)
            torch.cuda.synchronize()
            assert int(w._ctx_len[DUMMY]) == 0, "the dummy slot was not emptied"
            got[f"accepted{step}"] = accepted[:R].clone()
            got[f"num_accepted{step}"] = num_accepted[:R].clone()
            for key in ("noise_embedding", "query_positions", "num_ctx_per_req", "ctx_cache_batch_idx",
                        "first_prev_tokens"):
                got[f"{key}{step}"] = inputs[key][:R].clone()
            got[f"ctx_len{step}"] = w._ctx_len[others].clone()
            got[f"kv_lens{step}"] = attn.kv_lens_cuda[:R].clone()
        got["real_pages"] = w._ctx_kv_buf[:, real_pages].clone()
        pads[kind] = w._ctx_kv_buf[:, pad_pages].clone()
        assert int(w._ctx_kv_buf[:, free_pages].abs().sum()) == 0, "a page of no request was written"
        outs[kind] = got
    assert_same_real(outs, "dummy slot / paged context", pads)


# ----------------------------------------------------------------------------------------------- 7. block fixup

#: The served drafter attention: block 8, 8 KV heads, 4 query heads per KV head, head dim 128.
FIX_BS, FIX_H, FIX_G, FIX_D = 8, 8, 4, 128


@pytest.mark.parametrize("window", [FIX_BS - 1, 2])
@pytest.mark.parametrize("fast", [False, True], ids=["compiled", "fixup_fast"])
def test_drafter_block_fixup_real_requests_ignore_padding(fast, window):
    """Each query's later block keys folded into the causal block result, per request: the real requests' rows of
    the result bitwise whatever the padding requests' q / k / v (one qkv row per token), causal output and LSE hold."""
    from tensorrt_llm._torch.models import dflash_fixup_fast

    off = torch.arange(FIX_BS, device=DEV)
    later = (off[None, :] > off[:, None]).tril(window)
    width = (FIX_H * FIX_G + 2 * FIX_H) * FIX_D
    g = gen(81)
    with torch.inference_mode():
        qkv0 = as_dummies((torch.randn(B * FIX_BS, width, generator=g, device=DEV) * 2).to(torch.bfloat16), FIX_BS)
        out0 = as_dummies(torch.randn(B * FIX_BS, FIX_H * FIX_G * FIX_D, generator=g, device=DEV).to(torch.bfloat16),
                          FIX_BS)
        lse0 = as_dummies(torch.randn(B * FIX_BS, FIX_H * FIX_G, generator=g, device=DEV) * 3 + 4, FIX_BS)
        pad = requests_rows(R, B, FIX_BS)
        outs, pads = {}, {}
        for kind in FLOAT_KINDS:
            qkv, out, lse = (with_padding(x, pad, kind, 82 + i) for i, x in enumerate((qkv0, out0, lse0)))
            q = qkv[:, :FIX_H * FIX_G * FIX_D].view(B, FIX_BS, FIX_H, FIX_G, FIX_D)
            k = qkv[:, FIX_H * FIX_G * FIX_D:(FIX_H * FIX_G + FIX_H) * FIX_D].view(B, FIX_BS, FIX_H, FIX_D)
            v = qkv[:, (FIX_H * FIX_G + FIX_H) * FIX_D:].reshape(B, FIX_BS, FIX_H, FIX_D)
            o = out.view(B, FIX_BS, FIX_H, FIX_G, FIX_D)
            lse_log2 = lse.view(B, FIX_BS, FIX_H, FIX_G)
            if fast:
                assert dflash_fixup_fast.usable(o, lse_log2, q, k, v, later)
                res = dflash_fixup_fast.fixup(o, lse_log2, q, k, v, FIX_D**-0.5, later)
            else:
                res = _md.block_upper_triangle_fixup(o, lse_log2, q, k, v, FIX_D**-0.5, later)
            outs[kind] = dict(out=res[:R].clone())
            pads[kind] = res[R:].clone()
    assert_same_real(outs, f"block fixup fast={fast} window={window}", pads)
