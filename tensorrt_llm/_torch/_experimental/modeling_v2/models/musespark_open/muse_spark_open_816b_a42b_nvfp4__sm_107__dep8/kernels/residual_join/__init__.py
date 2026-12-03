# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``residual_join_hoist``: the decoder layer's gated residual joins with their loads issued up front.

Every layer runs two joins (``MuseSparkOpenGatedResidual._add_after_rmsnorm_and_norm``: after attention, after the
MoE), each ``alpha * residual + beta * rmsnorm(branch)`` fused with the next prenorm. Above 32 rows (the cluster
boundary kernel's band ends there) they are the built-in Triton ``_gated_residual_after_rmsnorm_kernel``: one program a
token, 16 warps, 5.2-5.3 us at 40-48 rows on GB300 for about 4 MB of traffic -- latency bound. Its compiled form
(Triton 3.8, the production cache) loads the residual and the ``alpha`` / ``beta`` coefficients only after the branch's
variance reduction, issues no programmatic dependent launch, and then reduces again for the next prenorm.

``_gated_residual_join_kernel`` is that kernel's body expression for expression -- the same tensors, the same blocked
layout (16 warps), the same casts in the same places, the same two ``tl.sum`` reductions -- with two scheduling changes
only:

* every load is issued at the top: the constant parameters (``gain``, ``alpha``, ``beta``, the next norm's weight) and
  then the producer's outputs (``branch``, ``residual``), so the residual's DRAM latency overlaps the first reduction
  instead of following it;
* with ``PDL`` the constant parameters are read before ``griddepcontrol.wait`` (they are written once, at weight load:
  the lever only takes calls whose ``alpha`` / ``beta`` / ``gain`` are the modules' cached tensors), and the kernel
  triggers its dependents after its last store.

No arithmetic moves, so the stored residual and next-norm input are the built-in kernel's bit for bit (the lever's
tests check it against the built-in kernel on every variant, edge values included). Rows outside the band, a
non-cached coefficient, a call the built-in would not fuse, and the <= 32-row cluster-boundary path all run the
built-in code unchanged.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import triton
import triton.language as tl

#: The built-in's threads per program (``modeling_musespark_open._RESIDUAL_NUM_WARPS``): the layout, and so the
#: reduction tree, depends on it.
NUM_WARPS = 16
#: Rows at or below this take the built-in's cluster boundary kernel (``musespark_open_boundary``): left alone.
CLUSTER_MAX_ROWS = 32
HIDDEN = 8192


@triton.jit
def _gated_residual_join_kernel(
    out_ptr,
    residual_ptr,
    branch_ptr,
    gain_ptr,
    alpha_ptr,
    beta_ptr,
    eps,
    next_out_ptr,
    next_weight_ptr,
    next_eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    FUSE_NEXT_NORM: tl.constexpr,
    NORM_FP32_RESIDUAL: tl.constexpr,
    PDL: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    base = token * HIDDEN + offs

    # Constant parameters first: independent of the producer, read before the dependency wait under PDL.
    if HAS_GAIN:
        gain = tl.load(gain_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
    if FUSE_NEXT_NORM:
        next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
    branch = tl.load(branch_ptr + base, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + base, mask=mask, other=0.0).to(tl.float32)

    # The built-in's arithmetic, unchanged (modeling_musespark_open._gated_residual_after_rmsnorm_kernel).
    scaled = branch.to(tl.float32)
    if HAS_GAIN:
        scaled = (scaled * gain).to(branch.dtype).to(tl.float32)
    variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
    normed = (scaled * tl.rsqrt(variance + eps)).to(branch.dtype).to(tl.float32)
    updated = alpha * residual + beta * normed
    tl.store(out_ptr + base, updated, mask=mask)
    if FUSE_NEXT_NORM:
        if NORM_FP32_RESIDUAL:
            next_input = updated
        else:
            next_input = updated.to(branch.dtype).to(tl.float32)
        next_variance = tl.sum(next_input * next_input, axis=0) / HIDDEN
        next_output = next_input * tl.rsqrt(next_variance + next_eps)
        next_output = next_output * (next_weight + 1.0)
        tl.store(next_out_ptr + base, next_output, mask=mask)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()


def gated_residual_join(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gain: Optional[torch.Tensor],
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    next_weight: Optional[torch.Tensor],
    next_eps: float,
    norm_fp32_residual: bool,
    pdl: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The join (and, with ``next_weight``, the next prenorm) on contiguous ``[T, 8192]`` FP32 residual / BF16 branch
    rows. Returns ``(updated residual, next input or None)``."""
    updated = torch.empty_like(residual)
    fuse = next_weight is not None
    next_input = torch.empty_like(branch) if fuse else updated
    _gated_residual_join_kernel[(residual.shape[0],)](
        updated,
        residual,
        branch,
        gain if gain is not None else alpha,
        alpha,
        beta,
        eps,
        next_input,
        next_weight if fuse else alpha,
        next_eps if fuse else eps,
        HIDDEN=HIDDEN,
        BLOCK_H=HIDDEN,
        HAS_GAIN=gain is not None,
        FUSE_NEXT_NORM=fuse,
        NORM_FP32_RESIDUAL=bool(norm_fp32_residual) if fuse else False,
        PDL=bool(pdl),
        num_warps=NUM_WARPS,
        launch_pdl=bool(pdl),
    )
    return updated, (next_input if fuse else None)


def _takes(join: Any, residual: torch.Tensor, branch: torch.Tensor, gain: Optional[torch.Tensor], next_weight) -> bool:
    """The built-in's fused-path conditions, plus this lever's band (> 32 rows, 8192 wide) and cached coefficients."""
    alpha_cached = getattr(join, "_alpha", None)
    return (
        getattr(join, "_fused_enabled", False)
        and getattr(join, "_cache_enabled", False)
        and alpha_cached is not None
        and residual.is_cuda
        and residual.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape == branch.shape
        and residual.shape[1] == HIDDEN
        and residual.shape[0] > CLUSTER_MAX_ROWS
        and residual.is_contiguous()
        and branch.is_contiguous()
        and (gain is None or (gain.dtype == branch.dtype and gain.is_contiguous()))
        and (next_weight is None or (next_weight.dtype == branch.dtype and next_weight.is_contiguous()))
        and not torch.compiler.is_compiling()
    )


class JoinHook:
    """One ``MuseSparkOpenGatedResidual``'s two entries replaced: ``_add_after_rmsnorm_and_norm`` and
    ``add_after_rmsnorm`` run ``gated_residual_join`` on the calls it takes, the original bound methods otherwise.
    ``gain_norm``: the layer's ``post_ffn_norm`` (``MuseSparkOpenRMSNormWeightFirst``); a gain that is not its cached
    ``_weight_plus_one`` (recomputed per call) sends the call to the original, since under PDL the gain is read before
    the dependency wait."""

    def __init__(self, join: Any, gain_norm: Any, pdl: bool) -> None:
        self.join = join
        self.gain_norm = gain_norm
        self.pdl = pdl
        self.orig_norm = join._add_after_rmsnorm_and_norm
        self.orig_add = join.add_after_rmsnorm
        self.calls = 0

    def gain_ok(self, gain: Optional[torch.Tensor]) -> bool:
        if gain is None:
            return True
        cached = getattr(self.gain_norm, "_weight_plus_one", None)
        return cached is not None and getattr(self.gain_norm, "_cache_enabled", False) and gain is cached

    def add_and_norm(self, residual, branch, eps, next_norm, gain=None):
        weight = getattr(next_norm, "weight", None)
        if (
            getattr(next_norm, "use_gemma", False)
            and weight is not None
            and self.gain_ok(gain)
            and _takes(self.join, residual, branch, gain, weight)
        ):
            alpha, beta = self.join.coefficients()
            self.calls += 1
            return gated_residual_join(residual, branch, gain, alpha, beta, eps, weight, next_norm.variance_epsilon,
                                       self.join._preqkv_norm_fp32, self.pdl)
        return self.orig_norm(residual, branch, eps, next_norm, gain)

    def add(self, residual, branch, eps, gain=None):
        if self.gain_ok(gain) and _takes(self.join, residual, branch, gain, None):
            alpha, beta = self.join.coefficients()
            self.calls += 1
            return gated_residual_join(residual, branch, gain, alpha, beta, eps, None, eps, False, self.pdl)[0]
        return self.orig_add(residual, branch, eps, gain)


def install(text_model: Any, pdl: bool = True) -> int:
    """Hook every decoder layer's ``add_attn`` / ``add_ffn`` joins (idempotent). Returns how many joins are hooked.

    Raises:
        ValueError: no layer carries the gated residual joins.
    """
    count = 0
    for layer in getattr(text_model, "layers", ()):
        norm = getattr(layer, "post_ffn_norm", None)
        for name in ("add_attn", "add_ffn"):
            join = getattr(layer, name, None)
            if join is None or not hasattr(join, "_add_after_rmsnorm_and_norm"):
                continue
            if not isinstance(getattr(join, "_g16_join_hook", None), JoinHook):
                hook = JoinHook(join, norm, pdl)
                join._g16_join_hook = hook
                join._add_after_rmsnorm_and_norm = hook.add_and_norm
                join.add_after_rmsnorm = hook.add
            count += 1
    if not count:
        raise ValueError("residual_join_hoist: no decoder layer carries MuseSparkOpenGatedResidual joins")
    return count
