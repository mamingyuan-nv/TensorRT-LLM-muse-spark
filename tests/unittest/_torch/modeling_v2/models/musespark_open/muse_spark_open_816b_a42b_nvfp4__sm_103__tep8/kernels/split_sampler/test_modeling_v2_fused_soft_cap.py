# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MUSESPARK_OPEN_TEP8_FUSED_SOFT_CAP: the fused soft cap ``materialize`` runs under the switch equals
``head_sampler.reference_capped`` (the torch chain it runs without it) byte for byte, and the switch is off by default.
"""

import importlib
import os

import pytest
import torch

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
)
#: The full vocabulary (a gathered row) and one TP8 shard of it (a vocab-parallel row).
VOCABS = (202048, 202048 // 8)
ROWS = (1, 72, 128, 136, 192, 248, 256)


def _modules():
    head_sampler = importlib.import_module(f"{TARGET}.ops.spec.head_sampler")
    soft_cap = importlib.import_module("tensorrt_llm._torch.modules.logit_soft_cap")
    return head_sampler, soft_cap


def _logits(rows: int, vocab: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Normal logits with every special value the chain treats on its own: +-0, the smallest
    subnormals of the input type, values whose product underflows to an FP32 subnormal, values that
    saturate tanh, +-inf and NaN."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, vocab, generator=g, device="cuda") * 8.0
    flat = x.view(-1)
    n = flat.numel()
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            1e-40,
            -1e-40,
            9.2e-41,
            2.0**-126,
            -(2.0**-126),
            1e-30,
            3e4,
            -3e4,
            1e6,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        device="cuda",
    )
    idx = torch.randint(0, n, (min(n, 4096),), generator=g, device="cuda")
    flat[idx] = specials[torch.arange(idx.numel(), device="cuda") % specials.numel()]
    return x.to(dtype)


def test_switch_off_by_default():
    if os.environ.get("MUSESPARK_OPEN_TEP8_FUSED_SOFT_CAP") is not None:
        pytest.skip("the switch is set in this environment")
    head = importlib.import_module(f"{TARGET}.kernels.split_sampler.target_head")
    assert head.FUSED_SOFT_CAP is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab", VOCABS)
@pytest.mark.parametrize("multiplier,cap", [(1.0, 30.0), (0.0883883476, 20.0), (0.3, 15.0)])
def test_fused_soft_cap_bitwise(dtype, vocab, multiplier, cap):
    head_sampler, soft_cap = _modules()
    for i, rows in enumerate(ROWS):
        x = _logits(rows, vocab, dtype, seed=1000 * rows + i)
        expected = head_sampler.reference_capped(x, multiplier, cap)
        actual = soft_cap.soft_capped_logits(x, multiplier, cap)
        assert actual.dtype == torch.float32 and actual.shape == expected.shape
        diff = (actual.view(torch.int32) != expected.view(torch.int32)).nonzero()
        assert diff.numel() == 0, (
            f"{rows} rows: {diff.shape[0]} words differ, first at {diff[0].tolist()}: "
            f"{actual[tuple(diff[0])].item()!r} vs {expected[tuple(diff[0])].item()!r}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_soft_cap_in_graph():
    """Warmed by ``warm_fused_soft_cap`` (as ``install`` does), the kernel captures into a CUDA graph and its replays
    on new rows equal the chain."""
    head_sampler, soft_cap = _modules()
    head = importlib.import_module(f"{TARGET}.kernels.split_sampler.target_head")
    multiplier, cap = 0.0883883476, 20.0
    head.warm_fused_soft_cap(torch.device("cuda", torch.cuda.current_device()), multiplier, cap)
    x = _logits(136, VOCABS[0], torch.bfloat16, seed=7)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = soft_cap.soft_capped_logits(x, multiplier, cap)
    for seed in (8, 9):
        x.copy_(_logits(136, VOCABS[0], torch.bfloat16, seed=seed))
        graph.replay()
        expected = head_sampler.reference_capped(x, multiplier, cap)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
