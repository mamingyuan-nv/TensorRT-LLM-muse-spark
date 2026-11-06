# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path fused_softcap: ``head.Dep8LogitsProcessor``, one rank.

Adopts only the built-in processor (idempotent); with the ``softcap`` op installed its forward is
bit for bit the built-in forward (decode rows, the no-metadata case, context logits), with no op
it is the built-in forward; a vocab-parallel head handed in gets the hidden states and the
metadata (``vocab_parallel_head``). The op itself: ``ops/head/test_modeling_v2_softcap.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    head as d8_head,
)
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor

MULT, CAP = 32**-0.5, 20.0


def test_adopt_takes_only_the_builtin_processor():
    processor = MuseSparkOpenLogitsProcessor(MULT, CAP)
    assert d8_head.Dep8LogitsProcessor.adopt(processor) is processor
    assert type(processor) is d8_head.Dep8LogitsProcessor
    assert d8_head.Dep8LogitsProcessor.adopt(processor) is processor  # idempotent
    with pytest.raises(TypeError, match="MuseSparkOpenLogitsProcessor"):
        d8_head.Dep8LogitsProcessor.adopt(torch.nn.Module())


def test_a_vocab_parallel_head_gets_the_hidden_states_and_the_metadata():
    processor = d8_head.Dep8LogitsProcessor.adopt(MuseSparkOpenLogitsProcessor(MULT, CAP))
    calls = []
    fake = SimpleNamespace(dep8_vocab_parallel=True, logits=lambda *a: calls.append(a) or "out")
    assert processor.forward("h", fake, "md", True) == "out" and calls == [("h", "md", True)]


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an sm107 GPU")


def bits(t):
    return t.contiguous().view(torch.int32)


@needs_gpu
@pytest.mark.parametrize("case", ["decode", "no_metadata", "context_logits"])
def test_fused_softcap_forward_is_the_builtin_forward(case):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.head.softcap import (  # noqa: E501
        softcap,
    )

    g = torch.Generator(device="cuda").manual_seed(9)
    head = torch.nn.Linear(1024, 4096, bias=False).cuda().to(torch.bfloat16)
    hidden = torch.randn(40, 1024, generator=g, device="cuda").to(torch.bfloat16)
    lens = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 1], dtype=torch.int32, device="cuda")
    md = SimpleNamespace(seq_lens_cuda=lens)
    args = {"decode": (md, False), "no_metadata": (None, False), "context_logits": (md, True)}[case]
    builtin = MuseSparkOpenLogitsProcessor(MULT, CAP)
    ours = d8_head.Dep8LogitsProcessor.adopt(MuseSparkOpenLogitsProcessor(MULT, CAP))
    with torch.inference_mode():
        expected = builtin.forward(hidden, head, *args)
        assert torch.equal(bits(ours.forward(hidden, head, *args)), bits(expected))  # no op: built-in
        ours._d8_softcap = softcap
        assert torch.equal(bits(ours.forward(hidden, head, *args)), bits(expected))
