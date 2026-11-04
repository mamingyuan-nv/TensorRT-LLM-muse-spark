# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 attention fast paths on real built-in attention modules, one GPU.

Every module here is a built-in ``MuseSparkOpenAttention`` of the checkpoint's attention
geometry (128 query and 16 key-value heads of width 64, every rank's heads under attention
data parallelism), built through its own constructor without weights, on a NoPE
(full-attention) and a GPT-J RoPE (sliding-window) layer. A fast path is installed on one
copy with the target's own installer (``layers``) and compared with an untouched copy.

What is proven, per fast path:

* ``preattn_prep``: the installer re-classes every layer or none and agrees its refusal;
  the re-classed ``preprocess_qkv`` + ``convert_qkv`` is bitwise the built-in prep at
  decode and context row counts; above its row bound the built-in prep runs; a prefill
  CUDA-graph bucket captured and replayed equals eager (T-BCG-1, single GPU: the bucket's
  body captured with ``torch.cuda.CUDAGraph``, not the engine's breakable runner); decode
  rows inside a prefill bucket equal the same rows through a decode-sized graph (T-BCG-2).
"""

from __future__ import annotations

import zlib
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

assert torch.cuda.is_available(), "the dep8 attention fast paths need a CUDA device"

HEADS, KV_HEADS, HEAD_DIM = 128, 16, 64
WIDTH = 2 * (HEADS + KV_HEADS) * HEAD_DIM
#: Positions of a decode step at the workload's KV length (141,632 tokens).
LONG = 141_600


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


def builtin_attention(rope: bool):
    """A fresh built-in ``MuseSparkOpenAttention`` (no weights) of the checkpoint geometry."""
    from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
    from tensorrt_llm.mapping import Mapping

    config = MuseSparkOpenConfig(num_hidden_layers=4, max_position_embeddings=1 << 18)
    layer = next(i for i, uses in enumerate(config.use_rope_per_layer) if uses == rope)
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        attn_backend="TRTLLM",
        skip_create_weights_in_init=True,
    )
    with torch.device("cuda"):
        attention = MuseSparkOpenAttention(model_config, layer)
    return attention.cuda()


def stand_in_model(*attentions):
    """What the construct installers read of the text model: its layers' attention modules
    and the model config's mapping (None: one rank, refusals agreed with itself)."""
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=a) for a in attentions],
        model_config=SimpleNamespace(mapping=None),
    )


def projection(rows: int, seed: int) -> torch.Tensor:
    """A BF16 QKV projection with per-head magnitudes over three decades and zero heads."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, WIDTH // HEAD_DIM, HEAD_DIM, generator=g, device="cuda")
    scale = torch.pow(
        10.0, torch.empty(rows, WIDTH // HEAD_DIM, device="cuda").uniform_(-1.5, 1.5, generator=g)
    )
    scale = torch.where(torch.rand(scale.shape, generator=g, device="cuda") < 0.01, 0.0, scale)
    return (x * scale[..., None]).reshape(rows, WIDTH).to(torch.bfloat16)


def positions(rows: int, base: int = LONG) -> torch.Tensor:
    return torch.arange(base, base + rows, dtype=torch.int32, device="cuda")


def prep(attention, qkv, pos):
    """What ``Attention.forward`` runs between the QKV projection and the attention op."""
    q, k, v, gate = attention.preprocess_qkv(qkv, pos)
    q, k, v = attention.convert_qkv(q, k, v)
    assert k is None and v is None
    return q, gate.reshape(qkv.shape[0], -1)


def _builtin_kernels_or_skip():
    why = d8_attention.builtin_prep_kernel_mismatch()
    if why is not None:
        pytest.skip(why)


_PAIRS: dict = {}


def prep_pair(rope: bool):
    """(built-in, dep8 preattn_prep) attention modules of one layer kind."""
    if rope not in _PAIRS:
        builtin, ours = builtin_attention(rope), builtin_attention(rope)
        layers.install_preattn_prep(stand_in_model(ours), dispatch.plan_of("preattn_prep"))
        _PAIRS[rope] = (builtin, ours)
    return _PAIRS[rope]


# --------------------------------------------------------------------------
# preattn_prep
# --------------------------------------------------------------------------


def test_preattn_prep_install_refuses_before_changing_any_layer():
    _builtin_kernels_or_skip()
    good, bad = builtin_attention(False), builtin_attention(True)
    bad._fuse_qk_norm_rope_gate = True
    with pytest.raises(ValueError, match="MUSESPARK_OPEN_FUSED_PREATTN"):
        layers.install_preattn_prep(stand_in_model(good, bad), dispatch.plan_of("preattn_prep"))
    assert type(good) is not d8_attention.Dep8Attention
    assert getattr(good, "_d8_prep", None) is None
    bad._fuse_qk_norm_rope_gate = False
    bad._qkv_weight_layout = True
    with pytest.raises(ValueError, match="low-latency layout"):
        layers.install_preattn_prep(stand_in_model(good, bad), dispatch.plan_of("preattn_prep"))
    assert type(good) is not d8_attention.Dep8Attention


def test_preattn_prep_install_reclasses_every_layer():
    _builtin_kernels_or_skip()
    attentions = [builtin_attention(rope) for rope in (False, True, True)]
    op = layers.install_preattn_prep(stand_in_model(*attentions), dispatch.plan_of("preattn_prep"))
    for attention in attentions:
        assert type(attention) is d8_attention.Dep8Attention
        assert attention._d8_prep is op
    # Idempotent: a second install keeps the class and the op.
    layers.install_preattn_prep(stand_in_model(*attentions), dispatch.plan_of("preattn_prep"))
    assert all(type(a) is d8_attention.Dep8Attention for a in attentions)


@pytest.mark.parametrize("rope", (False, True), ids=("NoPE", "RoPE"))
@pytest.mark.parametrize("rows", (1, 32, 128, 129, 1600, 8000))
def test_preattn_prep_is_bitwise_the_builtin_prep(rope, rows):
    """The module-level parity of DESIGN 6.3 for the prep, whose oracle is the built-in prep."""
    _builtin_kernels_or_skip()
    builtin, ours = prep_pair(rope)
    qkv, pos = projection(rows, _seed(f"prep {rope} {rows}")), positions(rows)
    expected = prep(builtin, qkv.clone(), pos.clone())
    got = prep(ours, qkv.clone(), pos.clone())
    assert torch.equal(got[0], expected[0]), f"{int((got[0] != expected[0]).sum())} differ"
    assert torch.equal(got[1], expected[1])


def test_preattn_prep_above_its_row_bound_runs_the_builtin_prep(monkeypatch):
    _builtin_kernels_or_skip()
    builtin, ours = prep_pair(True)
    rows = d8_attention.PREP_MAX_ROWS + 1
    calls = []
    real = ours._d8_prep
    monkeypatch.setattr(ours, "_d8_prep", lambda *a: calls.append(a) or real(*a))
    qkv, pos = projection(rows, 7), positions(rows, 0)
    got = prep(ours, qkv.clone(), pos.clone())
    expected = prep(builtin, qkv.clone(), pos.clone())
    assert not calls
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


def _graph(fn, *static):
    """Capture ``fn(*static)`` in a CUDA graph after a warm-up on a side stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(*static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*static)
    return graph, out


@pytest.mark.parametrize("rope", (False, True), ids=("NoPE", "RoPE"))
@pytest.mark.parametrize("bucket", (256, 1792))
def test_preattn_prep_bucket_replay_equals_eager(rope, bucket):
    """T-BCG-1 for the prep: a bucket's prep captured once, replayed on new rows, equals eager."""
    _builtin_kernels_or_skip()
    _, ours = prep_pair(rope)
    qkv_s, pos_s = projection(bucket, 1), positions(bucket)
    graph, (out_s, gate_s) = _graph(lambda q, p: prep(ours, q, p), qkv_s, pos_s)
    for step in range(3):
        qkv, pos = projection(bucket, _seed(f"replay {bucket} {step}")), positions(bucket, 1000 * step)
        qkv_s.copy_(qkv)
        pos_s.copy_(pos)
        graph.replay()
        eager = prep(ours, qkv, pos)
        assert torch.equal(out_s, eager[0]) and torch.equal(gate_s, eager[1]), f"step {step}"


@pytest.mark.parametrize("rope", (False, True), ids=("NoPE", "RoPE"))
@pytest.mark.parametrize("bucket", (256, 1792))
def test_preattn_prep_decode_rows_in_a_bucket_equal_the_decode_graph(rope, bucket):
    """T-BCG-2 for the prep: a decode-only rank's 32 rows replayed inside a prefill bucket
    (the other rows padding) are the same bits as through the 32-row decode graph."""
    _builtin_kernels_or_skip()
    _, ours = prep_pair(rope)
    rows = projection(32, _seed(f"decode rows {bucket}"))
    pos = positions(32)
    decode_qkv, decode_pos = rows.clone(), pos.clone()
    decode_graph, (decode_out, decode_gate) = _graph(
        lambda q, p: prep(ours, q, p), decode_qkv, decode_pos
    )
    bucket_qkv = torch.zeros(bucket, WIDTH, dtype=torch.bfloat16, device="cuda")
    bucket_pos = torch.zeros(bucket, dtype=torch.int32, device="cuda")
    bucket_graph, (bucket_out, bucket_gate) = _graph(
        lambda q, p: prep(ours, q, p), bucket_qkv, bucket_pos
    )
    bucket_qkv[:32].copy_(rows)
    bucket_pos[:32].copy_(pos)
    decode_graph.replay()
    bucket_graph.replay()
    assert torch.equal(bucket_out[:32], decode_out)
    assert torch.equal(bucket_gate[:32], decode_gate)
