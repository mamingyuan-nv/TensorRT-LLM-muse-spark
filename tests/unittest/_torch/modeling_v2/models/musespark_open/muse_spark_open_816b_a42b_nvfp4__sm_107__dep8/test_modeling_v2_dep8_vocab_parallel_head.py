# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path vocab_parallel_head, one rank (the eight-rank collective: ``ops/head/test_modeling_v2_lm_head_vp.py``).

* The round plan (``Dep8VocabParallelHead.plan``): one round without a host collective when
  ``max(all_rank_num_tokens) <= 32``; otherwise the all-gathered row counts in rounds of 32;
  0 rows everywhere -> no round; more rows than tokens refused.
* The configuration refusals (the preconditions) and the built head's refusal (the load install).
* The epilogue table equals the epilogue (the ``fused_softcap`` op) on all 65,536 BF16 values.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    head as d8_head,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.vocab_parallel_head import (  # noqa: E501
    head as vp,
)
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor

MULT, CAP = 32**-0.5, 20.0


class _Comm:
    def __init__(self, counts):
        self.counts, self.calls = counts, 0

    def allgather(self, value):
        self.calls += 1
        return [value if c is None else c for c in self.counts]


def _head(counts=(None,) * 8):
    head = object.__new__(vp.Dep8VocabParallelHead)
    head.__dict__.update(cap=vp.ROWS_PER_ROUND, _comm=_Comm(list(counts)))
    return head


@pytest.mark.parametrize(
    "rows, tokens, counts, expected, gathers",
    [
        (32, [32] * 8, None, (32, 1), 0),  # a decode graph
        (5, [7, 1, 32, 3, 0, 9, 2, 2], None, (32, 1), 0),  # ragged, fits one round
        (0, [8, 0, 0, 0, 0, 0, 0, 0], None, (8, 1), 0),  # a 0-row rank takes part
        (0, [0] * 8, None, (1, 0), 0),  # nobody has rows: no round, no collective
        (3, [1792] * 8, [3, 40, 5, 1, 0, 0, 2, 9], (32, 2), 1),  # a BCG bucket of 1792 tokens: 40 rows -> R = 2
        (100, [8000] + [32] * 7, [100, 32, 32, 32, 32, 32, 32, 32], (32, 4), 1),  # context logits: R = 4
    ],
)
def test_the_round_plan(rows, tokens, counts, expected, gathers):
    head = _head(counts or (None,) * 8)
    assert head.plan(rows, tokens) == expected
    assert head._comm.calls == gathers


def test_the_round_plan_refuses_more_rows_than_tokens():
    with pytest.raises(RuntimeError, match="all_rank_num_tokens"):
        _head().plan(9, [8] * 8)


@pytest.mark.parametrize(
    "pretrained, lora, why",
    [
        (dict(vocab_size=202048), None, None),
        (dict(vocab_size=202048, tie_word_embeddings=True), None, "tied"),
        (dict(vocab_size=202049), None, "multiple of 64"),
        (dict(vocab_size=202048), object(), "LoRA"),
    ],
)
def test_the_configuration_refusal(pretrained, lora, why):
    config = SimpleNamespace(pretrained_config=SimpleNamespace(**pretrained), lora_config=lora)
    refusal = d8_head.vocab_parallel_config_refusal(config)
    assert (refusal is None) if why is None else (why in refusal), refusal


def test_the_built_head_refusal():
    from tensorrt_llm.mapping import Mapping

    dep8 = SimpleNamespace(mapping=Mapping(world_size=8, tp_size=8, moe_ep_size=8, enable_attention_dp=True,
                                           gpus_per_node=4), pretrained_config=SimpleNamespace())
    head = SimpleNamespace(tp_mode=None, quant_config=None, dtype=torch.bfloat16, num_embeddings=202048, lora=None)
    assert vp.refusal(head, dep8) is None
    assert "attention-DP" in vp.refusal(head, SimpleNamespace(mapping=Mapping(), pretrained_config=None))
    assert "dtype" in vp.refusal(SimpleNamespace(**dict(vars(head), dtype=torch.float16)), dep8)
    assert "multiple of 64" in vp.refusal(SimpleNamespace(**dict(vars(head), num_embeddings=1000)), dep8)


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an sm107 GPU")


def bits(t):
    return t.contiguous().view(torch.int32)


@needs_gpu
def test_the_epilogue_table_is_the_epilogue_on_every_bf16_value():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.softcap import (  # noqa: E501
        softcap,
    )

    processor = d8_head.Dep8LogitsProcessor.adopt(MuseSparkOpenLogitsProcessor(MULT, CAP))
    processor._d8_softcap = softcap
    lut = vp.epilogue_table(processor.epilogue, torch.device("cuda"))
    every = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)
    direct = processor.epilogue(every)
    index = every.view(torch.int16).long() & 0xFFFF
    nan = torch.isnan(direct)
    assert torch.equal(torch.isnan(lut[index]), nan)
    assert torch.equal(bits(lut[index])[~nan], bits(direct)[~nan])
