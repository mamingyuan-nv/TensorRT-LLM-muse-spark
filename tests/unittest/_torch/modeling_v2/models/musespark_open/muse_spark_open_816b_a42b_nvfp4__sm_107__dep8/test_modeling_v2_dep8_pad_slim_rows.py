# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pad_slim``'s one cross-rank effect, on one GPU: the pad's rows change, the real rows' expert outputs do not.

With ``MUSESPARK_OPEN_DEP8_PAD_SLIM=1`` a pad rank sends the same number of rows into every MoE round (its token
count is unchanged) but other values, routed to other experts (its MoE input is its normalized embedding, not the
output of its attention). On the rank that owns those experts, the expert runner then sees the real rows of the
working rank beside different pad rows. This test runs the served NVFP4 expert runner (``fp4_block_scale_moe_runner``,
pre-routed, the shapes of one EP rank's local experts) on the same real rows next to three different sets of pad rows
-- random values on random experts, values on the real rows' busiest experts, zeros on the first experts -- at the same
row count, and requires every real row's output to be bitwise equal across the three.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="the NVFP4 TRTLLM-Gen expert runner runs on sm100 / sm103",
)

EXPERTS, HIDDEN, INTER, TOPK = 64, 512, 256, 8  # one EP4 rank's 64 local experts of 256, top 8
REAL, PAD = 40, 8


def _helpers():
    import importlib
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    for rel in ("../../..", "../../../moe"):  # modeling_v2 (``_validating``) and its moe tests
        d = os.path.normpath(os.path.join(here, rel))
        if d not in sys.path:
            sys.path.insert(0, d)
    return importlib.import_module("test_modeling_v2_fp4_block_scale_moe_runner")


def test_real_rows_do_not_see_the_pad_rows():
    h = _helpers()
    args, ref = h._build(EXPERTS, HIDDEN, INTER, seed=2026)
    gen = ref["gen"]
    g1 = 71.0
    data, sf, x = h._rand_activation(REAL, HIDDEN, g1, gen)
    ids, wts = h._routing(REAL, EXPERTS, TOPK, gen)
    g2 = h._calibrate_g2(x, ids, ref)  # one set of scalars for every variant (agreed facts)
    s1, sg, s2 = h._scalars(EXPERTS, g1, g2)

    busiest = torch.bincount(ids.reshape(-1).long(), minlength=EXPERTS).argsort(descending=True)[:TOPK]
    pads = []
    p_data, p_sf, _ = h._rand_activation(PAD, HIDDEN, g1, gen)
    p_ids, p_wts = h._routing(PAD, EXPERTS, TOPK, gen)
    pads.append((p_data, p_sf, p_ids, p_wts))                                   # random values, random experts
    p_data, p_sf, _ = h._rand_activation(PAD, HIDDEN, g1, gen)
    pads.append((p_data, p_sf, busiest.to(torch.int32).expand(PAD, TOPK).contiguous(), p_wts))  # the busiest experts
    pads.append((torch.zeros_like(p_data), torch.zeros_like(p_sf),
                 torch.arange(TOPK, dtype=torch.int32, device=ids.device).expand(PAD, TOPK).contiguous(),
                 torch.zeros_like(p_wts)))                                      # zeros on the first experts

    outs = []
    for p_data, p_sf, p_ids, p_wts in pads:
        y = h._call(
            torch.cat([data, p_data]),
            torch.cat([sf, p_sf]),
            args,
            EXPERTS,
            TOPK,
            topk_ids=torch.cat([ids, p_ids]),
            topk_weights=torch.cat([wts, p_wts]),
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=sg,
            output2_scale_scalar=s2,
        )[0]
        assert y.shape == (REAL + PAD, HIDDEN), y.shape
        outs.append(y[:REAL].clone())
    for y in outs[1:]:
        assert torch.equal(y, outs[0]), "a real row's expert output changed with the pad rows beside it"
