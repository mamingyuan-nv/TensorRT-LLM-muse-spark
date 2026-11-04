# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the preattn_prep catalog entry.

The entry was owned by the musespark_open TEP target and is shared since a second target
(the musespark_open DEP8 target) calls it. Three things are proven per cell, one GPU:

* the op against its own ``reference`` (float64 between the three BF16 rounding points the
  op shares with the built-in chain), the pass-through halves (value heads, gate) exactly;
* the op against the built-in chain it replaces, **bitwise**: a real
  ``MuseSparkOpenAttention`` of the cell's head counts, built through its own constructor,
  run through ``preprocess_qkv`` + ``convert_qkv`` (the split copies, the two weightless
  RMSNorms on two streams, the query pre-scale, the cos/sin-cache RoPE on sliding-window
  layers, the concat) -- the property the entry's docstring claims;
* batch invariance: every row of a step of T rows equals the same row computed in steps of
  at most 128 rows, of 32 rows (a decode step of 32 requests) and of one row, bitwise --
  across the 128-row boundary, where the built-in model switches its output-gate kernel
  and a prefill CUDA-graph bucket puts decode rows into a larger step, and across the
  op's own switch to its 16-rows-per-program kernel above 512 rows.

The cells are the TEP target's head counts per rank (16 query / 2 key-value heads at TEP8,
32 / 4 at TEP4) and the DEP8 target's (128 / 16: attention data parallel, every rank holds
every head), on a NoPE and a GPT-J RoPE layer, at the row counts each target runs.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
    HEAD_DIM,
)
from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
    preattn_prep as op,
)

__extra_import_path__ = [".."]
from _validating import certifying  # noqa: E402,F401 -- needs the path declared above

assert torch.cuda.is_available(), "preattn_prep requires a CUDA device"

#: Largest position the RoPE table of the test modules holds: above the 142k positions the
#: DEP8 workload decodes at, below the checkpoint's own 1M (the values per position do not
#: depend on the table length).
_MAX_POSITIONS = 1 << 18
#: Positions of a decode step at the DEP8 workload's KV length.
_LONG = 141_600


def _cell(heads, kv_heads, rope, rows, base, why):
    return dict(why=why, heads=heads, kv_heads=kv_heads, rope=rope, rows=rows, base=base)


#: TEP: 16 / 2 heads per rank (TEP8) and 32 / 4 (TEP4), at its decode row counts (up to 128
#: requests x 8 rows of a DFlash verify block), across the 512-row kernel switch, and a
#: context step of 8192 rows.
_TEP_CELLS = [
    _cell(h, g, rope, rows, 0, f"TEP {h}/{g} heads, {'RoPE' if rope else 'NoPE'}, {rows} rows")
    for h, g in ((16, 2), (32, 4))
    for rope in (False, True)
    for rows in (1, 8, 512, 513, 8192)
]
#: DEP8: 128 / 16 heads, NoPE and GPT-J RoPE layers; one decode row, a decode step of 32
#: requests, the 128 / 129 boundary, a 1,600-token context chunk and the 8,000-token step
#: (5 x 1,600 per rank); positions from 0 and from the workload's 142k.
_DEP8_CELLS = [
    _cell(
        128,
        16,
        rope,
        rows,
        base,
        f"DEP8 128/16 heads, {'RoPE' if rope else 'NoPE'}, {rows} rows from position {base}",
    )
    for rope in (False, True)
    for rows in (1, 32, 128, 129, 1600, 8000)
    for base in (0, _LONG)
]
CELLS = _TEP_CELLS + _DEP8_CELLS


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


def _projection(rows: int, heads: int, kv_heads: int, seed: int) -> torch.Tensor:
    """A BF16 QKV projection ``[rows, 2 * (H + G) * 64]`` in checkpoint order.

    Per (row, head) magnitudes over three decades, and on 2 % / 1 % / 1 % of heads an
    eps-dominated head (1e-4), an all-zero head and a x300 head; 0.5 % channel outliers.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = 2 * (heads + kv_heads) * HEAD_DIM
    count = width // HEAD_DIM
    x = torch.randn(rows, count, HEAD_DIM, generator=g, device="cuda")
    scale = torch.pow(10.0, torch.empty(rows, count, device="cuda").uniform_(-1.5, 1.5, generator=g))
    r = torch.rand(rows, count, generator=g, device="cuda")
    scale = torch.where(r < 0.02, torch.full_like(scale, 1e-4), scale)
    scale = torch.where((r >= 0.02) & (r < 0.03), torch.zeros_like(scale), scale)
    scale = torch.where((r >= 0.03) & (r < 0.04), torch.full_like(scale, 300.0), scale)
    x = x * scale[..., None]
    x = torch.where(torch.rand(x.shape, generator=g, device="cuda") < 0.005, x * 40.0, x)
    return x.reshape(rows, width).to(torch.bfloat16)


_MODULES: dict = {}


def builtin_attention(heads: int, kv_heads: int, rope: bool):
    """A real built-in ``MuseSparkOpenAttention`` with ``heads`` / ``kv_heads`` heads.

    Built through its own constructor (TP1 mapping, TRTLLM backend, no weights), so every
    attribute its pre-attention prep reads is the production one: the weightless Q/K
    RMSNorms at the checkpoint's epsilon, the query pre-scale, the GPT-J cos/sin table of
    the sliding-window layers. The unfused prep is the default (``MUSESPARK_OPEN_FUSED_PREATTN``
    unset). Cached per (heads, kv_heads, layer kind).
    """
    key = (heads, kv_heads, rope)
    if key not in _MODULES:
        from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
        from tensorrt_llm.mapping import Mapping

        config = MuseSparkOpenConfig(
            num_hidden_layers=4,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            max_position_embeddings=_MAX_POSITIONS,
        )
        layer = next(i for i, uses in enumerate(config.use_rope_per_layer) if uses == rope)
        model_config = ModelConfig(
            pretrained_config=config,
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            attn_backend="TRTLLM",
            skip_create_weights_in_init=True,
        )
        with torch.device("cuda"):
            attention = MuseSparkOpenAttention(model_config, layer)
        assert not attention._fuse_qk_norm_rope_gate, "MUSESPARK_OPEN_FUSED_PREATTN is set"
        _MODULES[key] = attention.cuda()
    return _MODULES[key]


def _builtin_prep(attention, qkv: torch.Tensor, positions: torch.Tensor):
    """What ``Attention.forward`` runs between the QKV projection and the attention op."""
    q, k, v, gate = attention.preprocess_qkv(qkv, positions)
    q, k, v = attention.convert_qkv(q, k, v)
    assert k is None and v is None, "the TRTLLM backend takes the fused QKV operand"
    return q, gate.reshape(qkv.shape[0], -1)


def _builtin_kernels_or_skip() -> None:
    """The op reproduces flashinfer's CuTe-DSL RMSNorm and cos/sin-cache RoPE; without them
    the built-in chain rounds differently and the bitwise claim does not apply."""
    from tensorrt_llm._torch import flashinfer_utils

    if not flashinfer_utils.IS_FLASHINFER_AVAILABLE:
        pytest.skip("flashinfer unavailable: the built-in norm and RoPE run torch fallbacks")
    import flashinfer.norm

    uses_cuda_norm = getattr(flashinfer.norm, "_use_cuda_norm", None)
    if uses_cuda_norm is None or uses_cuda_norm(torch.device("cuda", torch.cuda.current_device())):
        pytest.skip("the built-in RMSNorm is not flashinfer's CuTe-DSL kernel here")


def _inputs(spec):
    qkv = _projection(spec["rows"], spec["heads"], spec["kv_heads"], _seed(spec["why"]))
    positions = torch.arange(
        spec["base"], spec["base"] + spec["rows"], dtype=torch.int32, device="cuda"
    )
    return qkv, positions


def _op_args(attention, qkv, positions):
    rope = not attention.skip_rope
    return (
        qkv,
        attention.rotary_emb.rotary_cos_sin if rope else None,
        positions if rope else None,
        attention.num_heads,
        attention.num_key_value_heads,
        attention.q_norm.variance_epsilon,
        attention.scale_query_by,
        False,
    )


@pytest.mark.parametrize("spec", CELLS, ids=[c["why"] for c in CELLS])
def test_cell_against_reference(spec, certifying):
    """q and k within 2 ulp of the row scale of the float64 chain (1 ulp RMS); the value
    heads and the gate exactly. The two differ only where an intermediate BF16 rounding
    flips: the op sums the RMS in the norm kernel's order with an approximate reciprocal
    square root, the reference in float64."""
    from _validating import assert_within_ulp

    certifying(op)
    attention = builtin_attention(spec["heads"], spec["kv_heads"], spec["rope"])
    qkv, positions = _inputs(spec)
    args = _op_args(attention, qkv, positions)
    out, gate = op(*args)
    ref_out, ref_gate = op.reference(*args)
    qk = (spec["heads"] + spec["kv_heads"]) * HEAD_DIM
    assert torch.equal(out[:, qk:], ref_out[:, qk:]), "value heads are not passed through"
    assert torch.equal(gate, ref_gate), "the gate is not passed through"
    assert_within_ulp(out[:, :qk], ref_out[:, :qk], element_ulp=2.0, rms_ulp=1.0)


@pytest.mark.parametrize("spec", CELLS, ids=[c["why"] for c in CELLS])
def test_cell_is_bitwise_the_builtin_chain(spec):
    """Band 0 against the built-in attention's own prep, on the same projection and positions."""
    _builtin_kernels_or_skip()
    attention = builtin_attention(spec["heads"], spec["kv_heads"], spec["rope"])
    qkv, positions = _inputs(spec)
    out, gate = op(*_op_args(attention, qkv, positions))
    builtin_out, builtin_gate = _builtin_prep(attention, qkv.clone(), positions.clone())
    assert torch.equal(out, builtin_out), (
        f"{int((out != builtin_out).sum())} of {out.numel()} fused-QKV elements differ"
    )
    assert torch.equal(gate, builtin_gate), "the gate differs from the built-in split"


#: Step sizes whose rows the invariance test recomputes in smaller steps: above the 128-row
#: boundary (129), the default prefill CUDA-graph buckets 256, 1792 and 3072, the op's
#: kernel switch (513), a 1,600-token chunk and the 8,000-token step.
_INVARIANCE_ROWS = (129, 256, 513, 1600, 1792, 3072, 8000)


@pytest.mark.parametrize("rope", (False, True), ids=("NoPE", "RoPE"))
@pytest.mark.parametrize("rows", _INVARIANCE_ROWS)
def test_rows_are_batch_invariant(rows, rope):
    """Each row of a ``rows``-row step equals the same row from steps of 128, 32 and 1 rows."""
    attention = builtin_attention(128, 16, rope)
    spec = _cell(128, 16, rope, rows, _LONG, f"invariance {rows} {rope}")
    qkv, positions = _inputs(spec)
    whole_out, whole_gate = op(*_op_args(attention, qkv, positions))
    for step in (128, 32):
        for start in range(0, rows, step):
            part = slice(start, min(start + step, rows))
            out, gate = op(*_op_args(attention, qkv[part], positions[part]))
            assert torch.equal(out, whole_out[part]), f"rows {part} in steps of {step}"
            assert torch.equal(gate, whole_gate[part]), f"gate rows {part} in steps of {step}"
    for row in (0, 1, rows // 2, rows - 2, rows - 1):
        part = slice(row, row + 1)
        out, gate = op(*_op_args(attention, qkv[part], positions[part]))
        assert torch.equal(out, whole_out[part]), f"row {row} alone"
        assert torch.equal(gate, whole_gate[part]), f"gate row {row} alone"
