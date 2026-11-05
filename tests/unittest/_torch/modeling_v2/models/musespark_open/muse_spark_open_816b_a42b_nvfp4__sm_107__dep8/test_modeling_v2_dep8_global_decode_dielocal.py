# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path global_decode_dielocal on real built-in attention modules, one GPU.

* The installer wraps each global layer's split-KV path (installed first) in the die-local path, after
  building the JIT library and checking the loaded kernel is the measured build; without the split-KV
  path it refuses before any layer changes.
* Every call the die-local path does not take runs the split-KV path it holds: a manager without the
  co-located order, a batch outside ``ENGAGED_BATCHES``, a step that is not pure decode, and a 0-row
  step (no request) all reach the fallback with no die-local launch.
Its decode steps on a real co-located KV cache manager are the lab job's (against the split-KV path and
the attention study's kernel, one process); its kernels are the op test's.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    attention as d8_attention,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_decode_dielocal import (  # noqa: E501
    decode as dielocal,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_decode_splitkv import (  # noqa: E501
    decode as splitkv,
)

assert torch.cuda.is_available(), "the dep8 die-local decode path needs a CUDA device"


def builtin_attention(rope: bool):
    from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    config = MuseSparkOpenConfig(num_hidden_layers=4, max_position_embeddings=1 << 18)
    layer = next(i for i, uses in enumerate(config.use_rope_per_layer) if uses == rope)
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        attn_backend="TRTLLM",
        skip_create_weights_in_init=True,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
    )
    with torch.device("cuda"):
        attention = MuseSparkOpenAttention(model_config, layer)
    return attention.cuda()


def stand_in_model(*attentions):
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=a) for a in attentions],
        model_config=SimpleNamespace(mapping=None),
    )


def test_the_installer_wraps_the_split_kv_path_of_the_global_layers():
    nope, rope = builtin_attention(False), builtin_attention(True)
    model = stand_in_model(rope, nope)
    plan = dispatch.plan_of("global_decode_dielocal")
    layers.install_global_decode_splitkv(model, plan)
    inner = nope._d8_decode
    described = layers.install_global_decode_dielocal(model, plan)
    assert "96 registers, 0 B local" in described
    assert isinstance(nope._d8_decode, dielocal.LayerDecodeDielocal)
    assert nope._d8_decode.fallback is inner and isinstance(inner, splitkv.LayerDecode)
    assert type(rope) is not d8_attention.Dep8Attention


def test_the_installer_refuses_without_the_split_kv_path():
    nope = builtin_attention(False)
    with pytest.raises(ValueError, match="without the split-KV path"):
        layers.install_global_decode_dielocal(stand_in_model(nope), dispatch.plan_of("global_decode_dielocal"))
    assert getattr(nope, "_d8_decode", None) is None


def test_the_engaged_batches():
    assert dielocal.ENGAGED_BATCHES == frozenset(range(16, 33))


class _Fallback:
    """A split-KV path stand-in that records the calls handed to it."""

    sm_scale = 0.125
    kv_scale = 1.0

    def __init__(self):
        self.calls = 0

    def forward(self, attention, q, md, output):
        self.calls += 1
        return "fallback"

    def _kv_view(self, attention, manager):  # pragma: no cover - reached only on a co-located manager
        raise AssertionError("the die-local path asked for a view it should not need")


class _Op:
    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1


def _metadata(num_seqs, num_contexts=0, manager=None):
    """A ``TrtllmAttentionMetadata`` stand-in: a subclass whose class attributes shadow the fields the
    decode paths read (the real class computes several of them as properties)."""
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    lens = torch.ones(32, dtype=torch.int32)
    fields = dict(
        num_seqs=num_seqs, num_contexts=num_contexts, num_tokens=num_seqs, kv_cache_manager=manager,
        kv_cache_block_offsets=torch.zeros(1, 32, 2, 8, dtype=torch.int32), beam_width=1, is_cross=False,
        enable_helix=False, use_spec_decoding=False, kv_cache_params=SimpleNamespace(num_extra_kv_tokens=0),
        max_context_q_len_override=None, kv_lens_cuda=lens, kv_lens_cuda_runtime=lens, max_seq_len=147456,
    )
    stand_in = type("StandInMetadata", (TrtllmAttentionMetadata,), dict(fields))
    return object.__new__(stand_in)


@pytest.mark.parametrize(
    "batch, contexts, colocated",
    [(32, 0, False), (8, 0, True), (32, 1, True), (0, 0, True)],
    ids=["not-colocated", "batch-outside-the-band", "a-context-step", "zero-rows"],
)
def test_every_declined_call_runs_the_split_kv_path(batch, contexts, colocated):
    nope = builtin_attention(False)
    nope.create_weights()
    manager = SimpleNamespace(tokens_per_block=32)
    if colocated:
        manager.kv_colocated_pools = lambda: {0: 4}
    fallback, append, attn = _Fallback(), _Op(), _Op()
    path = dielocal.LayerDecodeDielocal(nope, fallback, append, attn, library=None)
    q = torch.zeros(max(batch, 1), (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
    out = path.forward(nope, q, _metadata(batch, contexts, manager), None)
    assert out == "fallback" and fallback.calls == 1
    assert append.calls == 0 and attn.calls == 0 and path.calls == 0
