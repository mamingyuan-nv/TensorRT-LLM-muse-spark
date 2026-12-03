# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ``draft_probs_zero``: the whole buffer bitwise the built-in zeroing statement's.

The buffer is prefilled with values the zeroing must replace or leave alone (random, -0.0, NaN,
+-inf); the rows of the given slots, positions and columns become +0.0, every other element
(other slots, positions past ``steps``, columns past ``vocab``, a wider parent's padding) keeps
its bits.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.spec import (  # noqa: E501
    draft_probs_zero as dpz,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

op = dpz.DraftProbsZero()


def _buffer(slots, positions, width, g, parent_width=None):
    parent = torch.randn(slots, positions, parent_width or width, generator=g, device="cuda")
    flat = parent.view(-1)
    n = flat.numel()
    for value in (-0.0, float("nan"), float("inf"), float("-inf")):
        flat[torch.randint(0, n, (max(1, n // 1000),), generator=g, device="cuda")] = value
    return parent[:, :, :width] if parent_width else parent


def _same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@pytest.mark.parametrize("requests", [1, 4, 16, 129])
@pytest.mark.parametrize("steps, positions", [(7, 7), (5, 8)])
@pytest.mark.parametrize("vocab, width", [(202048, 202048), (4096, 5000), (1000, 1000)])
def test_bitwise_the_builtin_statement(requests, steps, positions, vocab, width):
    g = torch.Generator(device="cuda").manual_seed(requests * 31 + steps + vocab)
    num_slots = requests + 3
    if requests > 32 and vocab > 100000:
        vocab = width = 20000
    probs = _buffer(num_slots, positions, width, g)
    want = probs.clone()
    slots = torch.randperm(num_slots, generator=g, device="cuda")[: requests + 2]
    op.is_valid(probs, slots, requests, steps, vocab)
    op(probs, slots, requests, steps, vocab)
    op.reference(want, slots, requests, steps, vocab)
    torch.cuda.synchronize()
    assert _same_bits(probs, want)
    zeroed = probs[slots[:requests], :steps, :vocab]
    assert (zeroed.view(torch.int32) == 0).all()


def test_a_strided_view_of_a_wider_parent():
    g = torch.Generator(device="cuda").manual_seed(5)
    probs = _buffer(6, 8, 3000, g, parent_width=3100)
    want = probs.clone()
    parent_before = probs._base.clone()
    slots = torch.tensor([4, 0, 2], device="cuda")
    op(probs, slots, 3, 7, 2900)
    op.reference(want, slots, 3, 7, 2900)
    torch.cuda.synchronize()
    assert _same_bits(probs, want)
    # The parent's columns past the view are untouched.
    assert _same_bits(probs._base[:, :, 3000:], parent_before[:, :, 3000:])


def test_nothing_to_do_launches_nothing():
    probs = torch.ones(2, 7, 16, device="cuda")
    op(probs, torch.tensor([0, 1], device="cuda"), 0, 7, 16)
    assert bool((probs == 1).all())


def test_captured_in_a_graph_follows_new_slots():
    g = torch.Generator(device="cuda").manual_seed(9)
    probs = _buffer(10, 7, 4096, g)
    slots = torch.tensor([3, 7, 1], device="cuda")
    graph = torch.cuda.CUDAGraph()
    op(probs, slots, 3, 7, 4096)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        op(probs, slots, 3, 7, 4096)
    for new in ([0, 9, 5], [2, 4, 6]):
        fill = _buffer(10, 7, 4096, g)
        probs.copy_(fill)
        slots.copy_(torch.tensor(new, device="cuda"))
        want = fill.clone()
        op.reference(want, slots, 3, 7, 4096)
        graph.replay()
        torch.cuda.synchronize()
        assert _same_bits(probs, want)
