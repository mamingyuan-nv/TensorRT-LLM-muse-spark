# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 gen lever ``route_fused``: the image routing method's fused Torch-order path above
128 rows returns the same expert ids, in the same order, and the same weights, bit for bit, as its
sigmoid + bias / ``torch.topk(sorted=False)`` / ``_routing_weights`` path, on random, tie-heavy and
near-tie logits at DFlash verify row counts (17..32 requests x 8 rows)."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="routing kernels run on CUDA")


def _methods():
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenRoutingMethod

    g = torch.Generator(device="cuda").manual_seed(11)
    bias = (torch.randn(256, generator=g, device="cuda") * 0.05).float()

    def make(fused):
        m = MuseSparkOpenRoutingMethod(
            top_k=8, num_experts=256, callable_e_score_correction_bias=lambda: bias, renorm_eps=1e-20
        )
        m._memo_enabled = False
        m._full_routing_all_batches = fused
        m._full_routing_torch_order = fused
        return m

    return make(False), make(True)


@pytest.mark.parametrize("rows", (129, 136, 160, 208, 224, 256))
@pytest.mark.parametrize("kind", ("random", "ties", "near_ties"))
def test_fused_torch_order_routing_is_bitwise_the_torch_path(rows, kind):
    torch_path, fused = _methods()
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + len(kind))
    for _ in range(20):
        if kind == "random":
            logits = torch.randn(rows, 256, generator=g, device="cuda") * 2
        elif kind == "ties":
            logits = torch.randint(-3, 4, (rows, 256), generator=g, device="cuda").float() * 0.5
        else:
            logits = torch.randn(rows, 256, generator=g, device="cuda") * 1e-3
        logits = logits.contiguous()
        ids_a, w_a = torch_path.apply(logits)
        ids_b, w_b = fused.apply(logits)
        assert torch.equal(ids_a.int(), ids_b.int())
        assert torch.equal(w_a.view(torch.int32), w_b.view(torch.int32))
