# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 core's two targets against the built-in text-model forward they stand for.

``DecodeTarget`` is the built-in ``MuseSparkOpenModel.forward`` decode path written out.
Proven here as a function, on a stand-in core with real torch modules (an embedding,
norms, decoder layers that record every call): for a decode step both forwards make
the same calls with the same arguments in the same order and return the same bits,
with ``input_ids`` or ``inputs_embeds``, with ``m_emb`` 1 or not, and with every extra
keyword passed through. ``PrefillTarget`` calls the built-in forward itself.

The real-model identity (62 layers, eight ranks, CUDA graphs and breakable prefill
graphs) is a lab test on two nodes; this one runs anywhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2._router_index import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel

pytestmark = pytest.mark.cpu_only

_HIDDEN = 32
_VOCAB = 64
_LAYERS = 5


class _Norm(torch.nn.Module):
    """An RMS-style norm with a gain: enough arithmetic that a skipped or doubled call shows."""

    def __init__(self, gain: float):
        super().__init__()
        self.gain = gain

    def forward(self, x):
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain
        return y.to(x.dtype)


class _Layer(torch.nn.Module):
    """A decoder layer with the built-in signature that records each call."""

    def __init__(self, index: int, log: list):
        super().__init__()
        generator = torch.Generator().manual_seed(index)
        self.index = index
        self.log = log
        self.pre_qkv_proj_norm = _Norm(1.0 + index / 8)
        self.weight = torch.randn(_HIDDEN, _HIDDEN, generator=generator, dtype=torch.bfloat16)

    def forward(
        self,
        position_ids,
        hidden_states,
        attn_metadata,
        precomputed_attn_input=None,
        next_layer_norm=None,
        sp_num_tokens=None,
        **kwargs,
    ):
        self.log.append(
            (
                self.index,
                hidden_states.dtype,
                precomputed_attn_input is None,
                next_layer_norm,
                sp_num_tokens,
                attn_metadata,
                tuple(sorted(kwargs.items(), key=lambda item: item[0])),
            )
        )
        attn_input = (
            precomputed_attn_input
            if precomputed_attn_input is not None
            else self.pre_qkv_proj_norm(hidden_states.to(torch.bfloat16))
        )
        branch = (attn_input @ self.weight).float() * 0.125 + position_ids[:, None].float() * 1e-3
        hidden_states = hidden_states + branch
        if next_layer_norm is None:
            return hidden_states
        return hidden_states, next_layer_norm(hidden_states.to(torch.bfloat16))


def _core(m_emb: float):
    """A stand-in for the adopted core: the attributes the built-in forward reads."""
    log: list = []
    generator = torch.Generator().manual_seed(1234)
    embed = torch.nn.Embedding(_VOCAB, _HIDDEN, dtype=torch.bfloat16)
    with torch.no_grad():
        embed.weight.copy_(torch.randn(_VOCAB, _HIDDEN, generator=generator))
    core = SimpleNamespace(
        embed_tokens=embed,
        embed_norm=_Norm(1.0),
        m_emb=m_emb,
        layers=torch.nn.ModuleList([_Layer(i, log) for i in range(_LAYERS)]),
        norm=_Norm(0.5),
        dtype=torch.bfloat16,
        _prefill_sp_enabled=False,
        _sp_mapping=None,
    )
    return core, log


def _decode_metadata():
    return SimpleNamespace(num_contexts=0, num_ctx_tokens=0, all_rank_num_tokens=[3] * 8)


@pytest.mark.parametrize("m_emb", [1.0, 0.75])
@pytest.mark.parametrize("by_embeds", [False, True], ids=["input_ids", "inputs_embeds"])
def test_decode_target_is_the_builtin_forward_on_a_decode_step(m_emb, by_embeds):
    core, log = _core(m_emb)
    md = _decode_metadata()
    ids = torch.tensor([3, 17, 42], dtype=torch.int32)
    positions = torch.tensor([140000, 9, 2047], dtype=torch.int32)
    extra = dict(spec_metadata=None, lora_params=None, marker="passed-through")
    inputs = (
        dict(inputs_embeds=core.embed_tokens(ids)) if by_embeds else dict(input_ids=ids)
    )

    builtin = MuseSparkOpenModel.forward(core, md, position_ids=positions, **inputs, **extra)
    builtin_calls = list(log)
    log.clear()
    target = modeling.DecodeTarget(core).forward(md, position_ids=positions, **inputs, **extra)

    assert target.dtype == builtin.dtype == torch.bfloat16
    assert torch.equal(target.view(torch.int16), builtin.view(torch.int16))
    assert len(log) == len(builtin_calls) == _LAYERS
    for got, want in zip(log, builtin_calls):
        assert got[:3] == want[:3]
        assert got[3] is want[3]  # the same next-layer norm module, or both None
        assert got[4] is None and want[4] is None  # no sequence-parallel split on decode
        assert got[5] is want[5] is md
        assert got[6] == want[6]


def test_decode_target_takes_exactly_one_input():
    core, _ = _core(1.0)
    ids = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="exactly one"):
        modeling.DecodeTarget(core).forward(
            _decode_metadata(), input_ids=ids, inputs_embeds=core.embed_tokens(ids)
        )


def test_prefill_target_is_the_builtin_forward():
    core, log = _core(0.75)
    md = SimpleNamespace(num_contexts=1, num_ctx_tokens=4, all_rank_num_tokens=[4] * 8)
    ids = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    positions = torch.arange(4, dtype=torch.int32)
    builtin = MuseSparkOpenModel.forward(core, md, input_ids=ids, position_ids=positions)
    log.clear()
    target = modeling.PrefillTarget(core).forward(md, input_ids=ids, position_ids=positions)
    assert torch.equal(target.view(torch.int16), builtin.view(torch.int16))


def test_the_core_routes_on_the_context_count_alone():
    core = SimpleNamespace(_decode="decode", _prefill="prefill")
    pick = modeling.Dep8Core._select_target
    assert pick(core, SimpleNamespace(num_contexts=0)) == "decode"
    assert pick(core, SimpleNamespace(num_contexts=1)) == "prefill"
    assert pick(core, SimpleNamespace(num_contexts=7)) == "prefill"


def test_decode_step_args_state_the_zeros():
    core, _ = _core(1.0)
    md = SimpleNamespace(num_contexts=5, num_ctx_tokens=99, all_rank_num_tokens=[1] * 8)
    step = modeling.DecodeTarget(core).step_args(md)
    assert step == dict(num_contexts=0, num_ctx_tokens=0, all_rank_num_tokens=[1] * 8)
    step = modeling.PrefillTarget(core).step_args(md)
    assert step == dict(num_contexts=5, num_ctx_tokens=99, all_rank_num_tokens=[1] * 8)


@pytest.mark.parametrize("target_class", ["DecodeTarget", "PrefillTarget"])
def test_the_step_contract_names_a_drifted_field(monkeypatch, target_class):
    monkeypatch.setenv(MODELING_V2_VALIDATE_ENV, "1")
    core, _ = _core(1.0)
    target = getattr(modeling, target_class)(core)
    with pytest.raises(AssertionError, match="all_rank_num_tokens"):
        target._check_step_contract(SimpleNamespace(num_contexts=0, num_ctx_tokens=0))
    target._check_step_contract(_decode_metadata())
    assert target._contract_pending is False


def test_adopt_refuses_anything_but_the_builtin_text_model():
    with pytest.raises(TypeError, match="MuseSparkOpenModel"):
        modeling.Dep8Core.adopt(torch.nn.Module())


# --------------------------------------------------------------------------
# DFlash: the target-hidden-state capture survives the targets
# --------------------------------------------------------------------------
class _CaptureRecorder:
    """A stand-in for ``DFlashSpecMetadata``: records what the decoder layers hand its capture hook."""

    def __init__(self, layer_ids):
        self.layer_ids = frozenset(layer_ids)
        self.captured: list = []

    def maybe_capture_hidden_states(self, layer_id, hidden_states, residual=None):
        if layer_id in self.layer_ids:
            to_save = hidden_states + residual if residual is not None else hidden_states
            self.captured.append((layer_id, to_save.detach().clone()))


class _CapturingLayer(_Layer):
    """``_Layer`` that calls the capture hook as the built-in decoder layer does
    (``MuseSparkOpenDecoderLayer.forward``: ``spec_metadata.maybe_capture_hidden_states(self.layer_idx,
    hidden_states, None)`` after the FFN residual add)."""

    def forward(self, position_ids, hidden_states, attn_metadata, precomputed_attn_input=None,
                next_layer_norm=None, sp_num_tokens=None, **kwargs):
        out = super().forward(position_ids, hidden_states, attn_metadata, precomputed_attn_input,
                              next_layer_norm, sp_num_tokens, **kwargs)
        hidden = out if next_layer_norm is None else out[0]
        spec_metadata = kwargs.get("spec_metadata")
        if spec_metadata is not None:
            spec_metadata.maybe_capture_hidden_states(self.index, hidden, None)
        return out


def _capturing_core(m_emb: float):
    core, log = _core(m_emb)
    core.layers = torch.nn.ModuleList([_CapturingLayer(i, log) for i in range(_LAYERS)])
    return core, log


#: Stand-in for the DFlash drafter's ``target_layer_ids`` [1, 16, 30, 44, 59] on the 5-layer stand-in.
_CAPTURE_LAYERS = (1, 3, 4)


@pytest.mark.parametrize("step", ["decode", "mixed"])
def test_the_targets_hand_the_dflash_capture_the_builtin_tensors(step):
    """With spec_metadata set, each target captures, layer by layer and in order, the bit-exact tensors the
    built-in forward captures: neither target skips, repeats or reorders the hook."""
    core, _ = _capturing_core(0.75)
    if step == "decode":
        md = _decode_metadata()
        ids = torch.tensor([3, 17, 42], dtype=torch.int32)
        positions = torch.tensor([140000, 9, 2047], dtype=torch.int32)
        target = modeling.DecodeTarget(core)
    else:  # a mixed AGG step: a context chunk and verify rows in one forward goes to the prefill target
        md = SimpleNamespace(num_contexts=1, num_ctx_tokens=4, all_rank_num_tokens=[12] * 8)
        ids = torch.arange(12, dtype=torch.int32) % _VOCAB
        positions = torch.arange(12, dtype=torch.int32)
        target = modeling.PrefillTarget(core)
    want = _CaptureRecorder(_CAPTURE_LAYERS)
    builtin = MuseSparkOpenModel.forward(core, md, input_ids=ids, position_ids=positions, spec_metadata=want)
    got = _CaptureRecorder(_CAPTURE_LAYERS)
    out = target.forward(md, input_ids=ids, position_ids=positions, spec_metadata=got)
    assert torch.equal(out.view(torch.int16), builtin.view(torch.int16))
    assert [i for i, _ in got.captured] == [i for i, _ in want.captured] == list(_CAPTURE_LAYERS)
    for (_, a), (_, b) in zip(got.captured, want.captured):
        assert a.dtype == b.dtype and torch.equal(a.view(torch.int32), b.view(torch.int32))


def test_the_core_routes_a_mixed_dflash_step_to_the_prefill_target():
    core = SimpleNamespace(_decode="decode", _prefill="prefill")
    assert modeling.Dep8Core._select_target(core, SimpleNamespace(num_contexts=1)) == "prefill"
    assert modeling.Dep8Core._select_target(core, SimpleNamespace(num_contexts=0)) == "decode"
