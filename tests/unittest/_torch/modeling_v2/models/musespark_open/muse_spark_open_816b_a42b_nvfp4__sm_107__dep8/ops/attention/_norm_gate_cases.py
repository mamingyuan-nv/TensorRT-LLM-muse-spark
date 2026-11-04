# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the dep8 output norm-gate entries' cells (norm_gate_retiled, rmsnorm_gate)."""

from __future__ import annotations

import torch

HEADS, HEAD_DIM, EPS = 128, 64, 1e-5


def make_inputs(spec, seed):
    """Attention output and gate of ``spec['rows']`` rows; with ``special`` a few heads hold
    NaN, infinities, zeros and values near the BF16 maximum; with ``gate_3d`` the gate is a
    ``[rows, heads, 64]`` view with a padded head stride."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    x = torch.randn(rows, HEADS, HEAD_DIM, generator=g, device="cuda")
    x = x * torch.pow(10.0, torch.empty(rows, HEADS, 1, device="cuda").uniform_(-2, 2, generator=g))
    gate = torch.randn(rows, HEADS, HEAD_DIM, generator=g, device="cuda") * 3.0
    if spec.get("special"):
        x[:, 0] = 0.0
        x[:, 1, 5] = float("nan")
        x[:, 2, 7] = float("inf")
        x[:, 3] = 3.0e38
        gate[:, 4, 9] = float("nan")
        gate[:, 5] = float("-inf")
        gate[:, 6] = float("inf")
    x = x.reshape(rows, HEADS * HEAD_DIM).to(torch.bfloat16)
    gate = gate.to(torch.bfloat16)
    if spec.get("gate_3d"):
        padded = torch.zeros(rows, HEADS, HEAD_DIM + 8, dtype=torch.bfloat16, device="cuda")
        padded[..., :HEAD_DIM] = gate
        gate = padded[..., :HEAD_DIM]
    else:
        gate = gate.reshape(rows, HEADS * HEAD_DIM)
    return x, gate
