# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 lossy lever l061_experts_nvfp4 (``levers``): BF16-expert layers built NVFP4, quantized at load.

CPU part: the un-exclusion on the checkpoint's own ``exclude_modules`` (normalized as the built-in
constructor does; only the whole-layer entries go, attention stays excluded; idempotent; an
entry that also excludes some attention refuses); the construct-time switch (nothing without
the knob; the layers and FC2 amax table; a refusal restores the config); the FC2 amax knob;
the FC1 bound; the unplaced loader refuses.

GPU part: the NVFP4 weight quantization round trip against an independent E2M1 / E4M3
dequantizer; the entries of a layer in the built-in quantized layout; the placed loader branch
takes each new expert from its old checkpoint expert.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    levers,
    weights,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

CHECKPOINT_EXCLUDES = ["layers.0.", "layers.61.", "self_attn", "lm_head"]  # hf_quant_config.json


def _quant_config(excludes=None):
    return QuantConfig(quant_algo=QuantAlgo.NVFP4, exclude_modules=list(excludes or CHECKPOINT_EXCLUDES))


def _model_config(quant_config, layers=62):
    return SimpleNamespace(quant_config=quant_config, pretrained_config=SimpleNamespace(num_hidden_layers=layers))


ON = {levers.ENV: "l061_experts_nvfp4"}


def test_unexclude_drops_only_the_whole_layer_entries():
    qc = _quant_config()
    assert levers.unexclude_layer_experts(qc, 62) == [0, 61]
    assert qc.exclude_modules == ["*self_attn*", "lm_head"]
    for index in range(62):
        assert qc.is_module_excluded_from_quantization(f"model.layers.{index}.self_attn")
        assert not qc.is_module_excluded_from_quantization(f"model.layers.{index}.feed_forward.experts")
    assert not qc.is_module_excluded_from_quantization("model.layers.0")  # the constructor's own test
    assert levers.unexclude_layer_experts(qc, 62) == []  # idempotent


def test_unexclude_refuses_when_attention_would_change():
    qc = _quant_config(["model.layers.3.*", "lm_head"])  # the same entry excludes layer 3's attention
    with pytest.raises(ValueError, match="attention"):
        levers.unexclude_layer_experts(qc, 8)


def test_construct_levers():
    qc = _quant_config()
    assert levers.construct_levers(_model_config(qc), {}) == {}
    assert qc.exclude_modules == CHECKPOINT_EXCLUDES  # untouched without the knob
    assert levers.l061_layers(qc) is None
    assert levers.construct_levers(_model_config(qc), ON) == {"l061_experts_nvfp4": [0, 61]}
    assert levers.l061_layers(qc) == [0, 61] and qc.exclude_modules == ["*self_attn*", "lm_head"]
    assert levers.construct_levers(_model_config(qc), ON) == {"l061_experts_nvfp4": [0, 61]}  # idempotent
    missing = _quant_config()
    with pytest.raises(ValueError, match=r"no FC2 amax for \[61\]"):
        levers.construct_levers(_model_config(missing), dict(ON, **{levers.L061_FC2_AMAX_ENV: "0=2345"}))
    assert missing.exclude_modules == CHECKPOINT_EXCLUDES and levers.l061_layers(missing) is None  # restored
    with pytest.raises(ValueError, match="needs an NVFP4 checkpoint"):
        levers.construct_levers(_model_config(None), ON)
    with pytest.raises(ValueError, match="needs an NVFP4 checkpoint"):
        levers.construct_levers(_model_config(QuantConfig(quant_algo=QuantAlgo.NVFP4)), ON)


def test_a_lever_knob_without_its_lever_raises():
    """Nothing is silently ignored: a knob of a lever that is not named refuses at construction and at load."""
    qc = _quant_config()
    for knob, value in ((levers.L061_FC2_AMAX_ENV, "0=1,61=2"), (levers.CONTEXT_MXFP8_MIN_ROWS_ENV, "2048"),
                        (levers.CONTEXT_MXFP8_SITES_ENV, "qkv")):
        for env in ({knob: value}, {levers.ENV: "decode_qkv_mxfp8", knob: value}):
            with pytest.raises(ValueError, match="without their lever"):
                levers.construct_levers(_model_config(qc), env)
            with pytest.raises(ValueError, match="without their lever"):
                levers.install_loaded_levers(None, None, env)
        levers.check_knobs((levers.KNOB_LEVER[knob],), {knob: value})  # with its lever: accepted
        assert levers.construct_levers(_model_config(qc), {knob: " "}) == {}  # blank = unset
    assert qc.exclude_modules == CHECKPOINT_EXCLUDES


def test_the_fc2_amax_knob_and_the_fc1_bound():
    assert levers.l061_fc2_amax({}) == {0: 2345.0, 61: 279.0}
    assert levers.l061_fc2_amax({levers.L061_FC2_AMAX_ENV: "0=1.5, 61=2"}) == {0: 1.5, 61: 2.0}
    for bad in ("0:1", "x=1", "0=-1", "0=0"):
        with pytest.raises(ValueError):
            levers.l061_fc2_amax({levers.L061_FC2_AMAX_ENV: bad})
    assert levers.pre_expert_norm_amax(torch.zeros(4096), 4096) == 64.0
    weight = torch.zeros(4096)
    weight[7] = -3.0  # gain -2
    assert levers.pre_expert_norm_amax(weight, 4096) == 128.0


def test_the_unplaced_loader_refuses(monkeypatch):
    monkeypatch.setenv(levers.ENV, "l061_experts_nvfp4")
    with pytest.raises(ValueError, match="no static_expert_placement"):
        weights.load(SimpleNamespace(), {}, None, dispatch.NO_PATHS)


def test_a_layer_built_nvfp4_without_the_lever_refuses(monkeypatch):
    monkeypatch.delenv(levers.ENV, raising=False)
    with pytest.raises(ValueError, match="BF16 in the checkpoint but were built NVFP4"):
        weights._l061_expert_weights_placed({}, "p", None, 0, 0, 1, None, None, None)


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU with trtllm::fp4_quantize")

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _dequantize(packed, block_scale, weight_scale_2):
    """E2M1 nibbles (lower column in the low nibble, bit 3 the sign) x E4M3 block scale x global."""
    packed = packed.cpu()
    nibbles = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    values = _E2M1[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    scales = block_scale.cpu().float().repeat_interleave(16, dim=1)
    return values * scales * float(weight_scale_2)


def _cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm()))


@needs_gpu
def test_the_nvfp4_round_trip():
    torch.manual_seed(0)
    source = (torch.randn(256, 512) * 0.02).to(torch.bfloat16)
    source[3, 17] = 0.5  # one outlier sets the global scale
    packed, block_scale, weight_scale_2 = levers.nvfp4_quantize_weight(source)
    assert packed.dtype == torch.uint8 and tuple(packed.shape) == (256, 256)
    assert block_scale.dtype == torch.float8_e4m3fn and tuple(block_scale.shape) == (256, 32)
    assert weight_scale_2.dim() == 0 and abs(float(weight_scale_2) - 0.5 / 2688) < 1e-9
    back = _dequantize(packed, block_scale, weight_scale_2)
    assert _cos(back, source.float()) > 0.99
    assert abs(float(back[3, 17]) - 0.5) < 0.5 * 0.05


@needs_gpu
def test_the_entries_and_the_placed_loader(monkeypatch):
    monkeypatch.setenv(levers.ENV, "l061_experts_nvfp4")
    torch.manual_seed(1)
    experts, inter, hidden = 8, 128, 256
    w13 = (torch.randn(experts, 2 * inter, hidden) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(experts, hidden, inter) * 0.02).to(torch.bfloat16)
    prefix = "model.layers.0.feed_forward.experts"
    checkpoint = {f"{prefix}.w13_weight": w13, f"{prefix}.w2_weight": w2}
    accounting = SimpleNamespace(consumed=set())
    moe = SimpleNamespace(pre_expert_norm=SimpleNamespace(weight=torch.zeros(hidden)))
    config = SimpleNamespace(expert_hidden_size=hidden, num_experts=experts, intermediate_size=inter)
    new_to_old = torch.tensor([5, 2, 7, 0, 1, 3, 4, 6])
    entries = weights._l061_expert_weights_placed(checkpoint, prefix, moe, 0, 2, 5, config, accounting, new_to_old)
    assert accounting.consumed == {f"{prefix}.w13_weight", f"{prefix}.w2_weight"}
    for j in range(2, 5):
        old = int(new_to_old[j])
        for name, source in (("w1", w13[old, :inter]), ("w3", w13[old, inter:]), ("w2", w2[old])):
            packed, block_scale, weight_scale_2 = levers.nvfp4_quantize_weight(source)
            assert torch.equal(entries[f"{j}.{name}.weight"], packed), (j, name)
            assert torch.equal(entries[f"{j}.{name}.weight_scale"].view(torch.uint8), block_scale.view(torch.uint8))
            assert float(entries[f"{j}.{name}.weight_scale_2"]) == float(weight_scale_2)
    assert not any(k.startswith(("0.w1.weight", "1.w1.weight", "5.w1.weight")) for k in entries)
    fc1 = (hidden**0.5) / 2688
    for e in range(experts):
        assert abs(float(entries[f"{e}.w1.input_scale"]) - fc1) < 1e-7
        assert entries[f"{e}.w3.input_scale"] is entries[f"{e}.w1.input_scale"]
        assert abs(float(entries[f"{e}.w2.input_scale"]) - 2345.0 / 2688) < 1e-6
