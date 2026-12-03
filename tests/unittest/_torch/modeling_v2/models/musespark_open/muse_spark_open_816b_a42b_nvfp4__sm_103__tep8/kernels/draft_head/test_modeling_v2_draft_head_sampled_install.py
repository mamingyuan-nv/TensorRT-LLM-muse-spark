# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The draft head's sampled-draft install (lever ``draft_head_sampled``) on stubs, without a device.

* Without the install (the lever off, its default), a sampled step reaches the built-in
  ``DFlashWorker._sample_dflash2_block`` with the very logits tensor and arguments the worker
  passed: the step runs what this target ran before the lever existed.
* With it, the sharded selector takes sampled steps of the fused sampling mode only.
* ``install_sampled`` needs the draft head, refuses a worker or drafter class that samples its
  walk otherwise than the built-in classes, loads the head sampler library once and is
  idempotent; a refusal changes nothing.
"""

import types

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.kernels.draft_head import (  # noqa: E501
    head as draft_head,
)
from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.cpu_only

VOCAB, TP, K = 202048, 8, 7
SHARD = VOCAB // TP


def _worker(cls=draft_head.ShardedDraftHeadDFlashWorker, transform=None):
    """A worker of ``cls`` holding only what the sampled path reads (no constructor, no device)."""
    worker = cls.__new__(cls)
    worker.__dict__.update(mapping=types.SimpleNamespace(tp_size=TP, tp_rank=0), _d2t=None)
    if transform is not None:
        worker.__dict__[draft_head.TRANSFORM_ATTR] = transform
    return worker


def _drafter(cls=DFlashForCausalLM):
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.candidate_selector = types.SimpleNamespace(
        predecessor_codebook=torch.empty(VOCAB, 0), top_k=16
    )
    return model


def _metadata(mode=AdvancedSamplingMode.FULL):
    return types.SimpleNamespace(wants_advanced_draft_sampling=True, advanced_sampling_mode=mode)


class _Transform:
    """A stand-in for the drafter's transform tables: it must never be consulted here."""

    def matches(self, draft_model):
        raise AssertionError("the off path reads no table")


@pytest.fixture
def builtin_calls(monkeypatch):
    calls = []

    def spy(self, *args):
        calls.append(args)
        return "built-in", VOCAB

    monkeypatch.setattr(DFlashWorker, "_sample_dflash2_block", spy)
    return calls


@pytest.mark.parametrize(
    "dtype, transform",
    [(torch.bfloat16, None), (torch.float32, None), (torch.float32, _Transform())],
    ids=["bf16 shard", "fp32 shard", "transformed fp32 shard"],
)
def test_without_the_install_the_builtin_method_gets_the_very_tensor(
    dtype, transform, builtin_calls
):
    worker, drafter = _worker(transform=transform), _drafter()
    logits = torch.zeros(3, K, SHARD, dtype=dtype)
    hidden, anchor, md = torch.zeros(3, K, 4), torch.zeros(3, dtype=torch.int64), _metadata()
    want = draft_head.SAMPLED_DRAFTS if dtype == torch.bfloat16 else f"{dtype} draft logits"
    assert worker._shard_reason(logits, md, VOCAB) == want
    out =worker._sample_dflash2_block(drafter, logits, hidden, anchor, md, 1, 4)
    assert out == ("built-in", VOCAB)
    assert len(builtin_calls) == 1
    passed = builtin_calls[0]
    assert passed[0] is drafter and passed[1] is logits and passed[2] is hidden
    assert passed[3] is anchor and passed[4] is md and passed[5:] == (1, 4)


def test_a_full_vocab_step_takes_the_builtin_method_even_installed(builtin_calls):
    worker, drafter = _worker(), _drafter()
    worker.__dict__[draft_head.SAMPLED_ATTR] = True
    logits = torch.zeros(2, K, VOCAB, dtype=torch.float32)
    worker._sample_dflash2_block(drafter, logits, None, None, _metadata(), 0, 2)
    assert len(builtin_calls) == 1 and builtin_calls[0][1] is logits


@pytest.mark.parametrize("mode", list(AdvancedSamplingMode))
def test_installed_the_selector_takes_fused_mode_sampled_steps_only(mode):
    worker = _worker()
    worker.__dict__[draft_head.SAMPLED_ATTR] = True
    logits = torch.zeros(2, K, SHARD, dtype=torch.bfloat16)
    reason = worker._shard_reason(logits, _metadata(mode), VOCAB)
    if mode.is_fused:
        assert reason is None
    else:
        assert reason == "sampled drafts in a sampling mode other than the fused one"


@pytest.fixture
def single_process(monkeypatch):
    monkeypatch.setattr(draft_head, "agreed_refusal", lambda mapping, reason: reason)


def _llm(worker=None, drafter=None):
    return types.SimpleNamespace(
        spec_worker=_worker() if worker is None else worker,
        draft_model=_drafter() if drafter is None else drafter,
    )


def test_install_sampled_needs_the_draft_head(single_process):
    llm = _llm(worker=_worker(cls=DFlashWorker))
    with pytest.raises(ValueError, match="the draft head is not installed"):
        draft_head.install_sampled(llm, load=lambda mapping: pytest.fail("loaded"))
    assert draft_head.SAMPLED_ATTR not in llm.spec_worker.__dict__


def test_install_sampled_loads_once_and_is_idempotent(single_process):
    llm, loads = _llm(), []
    assert draft_head.install_sampled(llm, load=lambda mapping: loads.append(mapping) or "lib")
    assert loads == [llm.spec_worker.mapping]
    assert llm.spec_worker.__dict__[draft_head.SAMPLED_ATTR] is True
    assert draft_head.install_sampled(llm, load=lambda mapping: pytest.fail("loaded twice"))


class _OwnWalk(draft_head.ShardedDraftHeadDFlashWorker):
    def _sample_dflash2_block(self, *args):
        return super()._sample_dflash2_block(*args)


class _OwnRng(draft_head.ShardedDraftHeadDFlashWorker):
    def _rng_state_per_request(self, *args, **kwargs):
        return super()._rng_state_per_request(*args, **kwargs)


class _OwnSampler(draft_head.ShardedDraftHeadDFlashWorker):
    def _sample_from_logits_with_probs(self, *args, **kwargs):
        return super()._sample_from_logits_with_probs(*args, **kwargs)


class _OwnPathDrafter(DFlashForCausalLM):
    def sample_candidate_path(self, *args, **kwargs):
        return super().sample_candidate_path(*args, **kwargs)


def _instance_path():
    drafter = _drafter()
    drafter.__dict__["sample_candidate_path"] = lambda *args: None
    return drafter


@pytest.mark.parametrize(
    "llm, why",
    [
        (lambda: _llm(worker=_worker(cls=_OwnWalk)), "overrides the sampled walk"),
        (lambda: _llm(worker=_worker(cls=_OwnRng)), "overrides _rng_state_per_request"),
        (lambda: _llm(worker=_worker(cls=_OwnSampler)), "overrides _sample_from_logits_with_probs"),
        (lambda: _llm(drafter=_drafter(cls=_OwnPathDrafter)), "overrides sample_candidate_path"),
        (lambda: _llm(drafter=_instance_path()), "sample_candidate_path is replaced"),
    ],
    ids=["walk", "rng", "sampler", "drafter class", "drafter instance"],
)
def test_install_sampled_refuses_another_sampled_walk(llm, why, single_process):
    llm = llm()
    with pytest.raises(ValueError, match=why):
        draft_head.install_sampled(llm, load=lambda mapping: pytest.fail("loaded"))
    assert draft_head.SAMPLED_ATTR not in llm.spec_worker.__dict__


def test_a_refusal_is_agreed_over_the_group(monkeypatch):
    """A rank whose own classes pass still refuses when the group's agreement refuses."""
    monkeypatch.setattr(draft_head, "agreed_refusal", lambda mapping, reason: "rank 3 refused")
    llm = _llm()
    with pytest.raises(ValueError, match="rank 3 refused"):
        draft_head.install_sampled(llm, load=lambda mapping: pytest.fail("loaded"))
    assert draft_head.SAMPLED_ATTR not in llm.spec_worker.__dict__
