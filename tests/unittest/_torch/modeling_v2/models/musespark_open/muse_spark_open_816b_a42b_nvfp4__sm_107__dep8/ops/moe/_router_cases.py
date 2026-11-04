# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs and the error bound shared by the dep8 router op tests."""

from __future__ import annotations

import torch

HIDDEN = 8192
EXPERTS = 256
#: The checkpoint's metap multiplier is a positive scalar; any finite value exercises the multiply.
SCALE = 1.4142135
#: Error bound against the FP64 product, relative to ``sum_k |x_k w_k|`` (times the scale): every
#: BF16 x BF16-term product is exact in FP32, so only the FP32 sums round -- at most a few dozen
#: roundings deep (64-wide MMA slices, three terms, 128 partials). A TF32 product or a dropped
#: residual term errs at 2^-11 or 2^-9 and fails it by two orders of magnitude.
REL_BOUND = 2.0**-18


def make_inputs(rows: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
    w = torch.randn(EXPERTS, HIDDEN, generator=gen, device="cuda") * 0.02
    return x, w


def assert_within_bound(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> None:
    ref = (x.double() @ w.double().t()) * SCALE
    mag = (x.double().abs() @ w.double().abs().t()) * SCALE
    err = (out.double() - ref).abs()
    worst = (err / mag.clamp_min(1e-300)).max().item()
    assert worst <= REL_BOUND, f"worst error {worst:.3e} of sum|xw| exceeds {REL_BOUND:.3e}"
