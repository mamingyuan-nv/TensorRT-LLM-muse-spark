# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs for the dep8 ``cute_experts`` entry test: one rank's 32 NVFP4 experts in the TRTLLM-Gen leaf's
served layout (rows shuffled in 32-row blocks, FC1 up / gate interleaved, block scales 128x4-swizzled:
the layout the catalog ``fp4_block_scale_moe_runner`` test builds in torch) and the dispatched rows of
eight ranks, in two kinds:

* ``realistic``: expert weights and activations quantized from Gaussian rows by ``fp4_quantize`` (weight
  rows with a log-normal scale, activation channels log-normal with 0.1 % outliers x8), per-expert
  weight global scales and the activation global scale from the amax, the FC2 input scale from the
  FP64 SwiGLU amax of a sample;
* ``wide``: random e2m1 codes with e4m3 block scales over 2^-9 .. 2^8 (random mantissas), on which the
  K = 64 and K = 128 MMA instructions round differently -- a wrong K form is caught here.
"""

from __future__ import annotations

import torch

DEV = torch.device("cuda")
E, TOPK, PER, EP = 256, 8, 32, 8
H = I = 4096
SV = 16

E2M1 = None


def _e2m1():
    global E2M1
    if E2M1 is None:
        E2M1 = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float64,
            device=DEV,
        )
    return E2M1


def _blk32_perm(m):
    j = torch.arange(32)
    dst = (j % 4) * 8 + j // 4
    idx = torch.empty(32, dtype=torch.long)
    idx[dst] = j
    return (idx.repeat(m // 32) + torch.arange(m // 32).repeat_interleave(32) * 32).to(DEV)


def _gate_interleave_perm(m):
    p = torch.empty(m, dtype=torch.long)
    p[0::2] = torch.arange(0, m // 2)
    p[1::2] = torch.arange(m // 2, m)
    return p.to(DEV)


def _swizzle_scales(s):
    e, m, c = s.shape
    v = s.reshape(e, m // 128, 4, 32, c // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return v.reshape(e, m, c).contiguous()


def dequant(packed, sf_lin, k):
    """fp64 [rows, k] of packed e2m1 [rows, k/2] with linear e4m3 scales [rows, k/16]."""
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(*packed.shape[:-1], k).long()
    sf = sf_lin.view(torch.float8_e4m3fn).to(torch.float64)
    return _e2m1()[codes] * sf.repeat_interleave(SV, dim=-1)


def quant_rows(x_bf16, gscale):
    gs = torch.tensor([gscale], dtype=torch.float32, device=DEV)
    q, sf = torch.ops.trtllm.fp4_quantize(x_bf16.contiguous(), gs, SV, False, False)
    return q.view(torch.uint8), sf.view(torch.uint8).reshape(x_bf16.shape[0], -1)


class Experts:
    """32 local experts in the leaf's served layout (``w1``, ``s1``, ``w2``, ``s2``), the unshuffled FC1
    operands (``raw1``) and the per-expert weight global scales."""

    def __init__(self, seed, wide=False):
        g = torch.Generator(device=DEV).manual_seed(seed)
        if wide:
            def wide_sf(*shape):
                ex = torch.randint(-9, 9, shape, device=DEV, generator=g).float()
                man = 1.0 + torch.randint(0, 8, shape, device=DEV, generator=g).float() / 8.0
                return (torch.exp2(ex) * man).to(torch.float8_e4m3fn).view(torch.uint8)

            w1 = torch.randint(0, 256, (PER, 2 * I, H // 2), dtype=torch.uint8, device=DEV, generator=g)
            s1 = wide_sf(PER, 2 * I, H // SV)
            w2 = torch.randint(0, 256, (PER, H, I // 2), dtype=torch.uint8, device=DEV, generator=g)
            s2 = wide_sf(PER, H, I // SV)
            self.gw1 = torch.ones(PER, device=DEV)
            self.gw2 = torch.ones(PER, device=DEV)
        else:
            w1l, s1l, w2l, s2l, gw1, gw2 = [], [], [], [], [], []
            for _ in range(PER):
                rs = torch.exp(torch.randn(2 * I, 1, device=DEV, generator=g) * 0.3)
                w = (torch.randn(2 * I, H, device=DEV, generator=g) * 0.02 * rs).to(torch.bfloat16)
                gs = 448.0 * 6.0 / float(w.float().abs().max())
                q, sf = quant_rows(w, gs)
                w1l.append(q), s1l.append(sf), gw1.append(gs)
                rs2 = torch.exp(torch.randn(H, 1, device=DEV, generator=g) * 0.3)
                w2_ = (torch.randn(H, I, device=DEV, generator=g) * 0.02 * rs2).to(torch.bfloat16)
                gs2 = 448.0 * 6.0 / float(w2_.float().abs().max())
                q2, sf2 = quant_rows(w2_, gs2)
                w2l.append(q2), s2l.append(sf2), gw2.append(gs2)
            w1, s1, w2, s2 = torch.stack(w1l), torch.stack(s1l), torch.stack(w2l), torch.stack(s2l)
            self.gw1 = torch.tensor(gw1, device=DEV)
            self.gw2 = torch.tensor(gw2, device=DEV)
        self.raw1 = [(w1[e], s1[e]) for e in range(PER)]
        perm = _gate_interleave_perm(2 * I)[_blk32_perm(2 * I)]
        self.w1 = torch.index_select(w1, 1, perm).contiguous()
        self.s1 = _swizzle_scales(torch.index_select(s1, 1, perm)).contiguous()
        p2 = _blk32_perm(H)
        self.w2 = torch.index_select(w2, 1, p2).contiguous()
        self.s2 = _swizzle_scales(torch.index_select(s2, 1, p2)).contiguous()
        self.wide = wide


def routing(rows, off, seed, hot=1.0, sanitize=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.ones(rows, E, device=DEV)
    if hot != 1.0:
        w[:, off:off + PER] = (E - PER) * hot / (PER * (TOPK - hot))
    ids = torch.multinomial(w, TOPK, replacement=False, generator=g).to(torch.int32)
    if sanitize > 0:
        loc = ((ids >= off) & (ids < off + PER)).any(1)
        pick = (~loc) & (torch.rand(rows, device=DEV, generator=g) < sanitize)
        ids[pick] = -1
    wts = torch.rand(rows, TOPK, device=DEV, generator=g)
    return ids.contiguous(), (wts / wts.sum(1, keepdim=True)).to(torch.bfloat16).contiguous()


def case(experts, tpr, off=96, seed=0, hot=1.0, zero_rank=False, sanitize=0.0):
    """One dispatched round: ``dict(x, x_sf, ids, wts, fc1_alpha, fc2_alpha, off, rows)``."""
    rows = EP * tpr
    ids, wts = routing(rows, off, seed, hot, sanitize)
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    if experts.wide:
        x = torch.randint(0, 256, (rows, H // 2), dtype=torch.uint8, device=DEV, generator=g)
        ex = torch.randint(-9, 9, (rows, H // SV), device=DEV, generator=g).float()
        man = 1.0 + torch.randint(0, 8, (rows, H // SV), device=DEV, generator=g).float() / 8.0
        x_sf = (torch.exp2(ex) * man).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        fc1_alpha = torch.cat([torch.full((PER,), 2.0 ** -20, device=DEV), torch.full((PER,), 2.0 ** -17, device=DEV)])
        fc2_alpha = torch.full((PER,), 2.0 ** -18, device=DEV)
        return dict(x=x, x_sf=x_sf, ids=ids, wts=wts, fc1_alpha=fc1_alpha.float().contiguous(),
                    fc2_alpha=fc2_alpha.float().contiguous(), off=off, rows=rows)
    chan = torch.exp(torch.randn(1, H, device=DEV, generator=g) * 0.5)
    xb = torch.randn(rows, H, device=DEV, generator=g) * chan
    xb = torch.where(torch.rand(rows, H, device=DEV, generator=g) < 1e-3, xb * 8.0, xb).to(torch.bfloat16)
    gx = 448.0 * 6.0 / float(xb.float().abs().max())
    x, x_sf = quant_rows(xb, gx)
    if zero_rank:
        z0 = 7 * tpr
        ids[z0:] = torch.tensor([off + 3, off + 17, 5, 40, 77, 130, 200, 251], dtype=torch.int32, device=DEV)
        zq, zsf = quant_rows(torch.zeros(tpr, H, dtype=torch.bfloat16, device=DEV), gx)
        x[z0:], x_sf[z0:] = zq, zsf
    # FC2 input global scale from the FP64 SwiGLU amax of a sample of local rows
    n = min(rows, 2048)
    xs = dequant(x[:n], x_sf[:n], H) / gx
    amax = 1e-30
    for e in range(0, PER, 4):
        sel = (ids[:n] == off + e).any(1).nonzero().flatten()
        if sel.numel() == 0:
            continue
        q, sf = experts.raw1[e]
        y = xs[sel] @ (dequant(q, sf, H) / float(experts.gw1[e])).t()
        up, gate = y[:, :I], y[:, I:]
        amax = max(amax, float((up * gate * torch.sigmoid(gate)).abs().max()))
    g2 = 448.0 * 6.0 / (amax * 1.25)
    a1 = 1.0 / (gx * experts.gw1)
    fc1_alpha = torch.cat([a1, a1 * g2]).float().contiguous()
    fc2_alpha = (1.0 / (g2 * experts.gw2)).float().contiguous()
    return dict(x=x, x_sf=x_sf.reshape(-1).contiguous(), ids=ids, wts=wts, fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha, off=off, rows=rows)


def by_slot(gemm2, index, rows):
    """``(local mask [rows, 8], gemm2 rows of the local slots in (token, slot) order)``."""
    idx = index.reshape(rows, TOPK).long()
    local = (idx >= 0) & (idx < gemm2.shape[0])
    return local, gemm2[idx[local]]
