# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention class ``layers.adopt_model`` re-classes every built-in attention as.

``Dep8Attention`` is the built-in ``MuseSparkOpenAttention`` with one plain attribute per
attention fast path, set by that fast path's installer (``layers``) on the layers it
applies to. The attribute is a construction fact; nothing is armed per step and no target
passes anything. Each method decides from what it is handed:

* ``preprocess_qkv`` (``preattn_prep``) from the rows of the projection it is given --
  under breakable prefill CUDA graphs the bucket's rows, a constant of the capture -- and
  runs the catalog ``preattn_prep``, bitwise the built-in prep at every row count.

A call a fast path does not take runs the built-in method and is logged once.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

import torch

from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
from tensorrt_llm.logger import logger

from .dispatch import TAG

#: Head width the catalog ``preattn_prep`` is written for (its ``HEAD_DIM``).
PREP_HEAD_DIM = 64
#: Most rows a projection may carry for ``preattn_prep`` to run: the largest step a
#: ``max_num_tokens`` of 8192 admits (the eager 8,000-token context step of this workload
#: and every prefill CUDA-graph bucket are below it). The op's certified cells go to 8,000
#: rows here and to 8,192 for the TEP target; above this the built-in prep runs.
PREP_MAX_ROWS = 8192


def builtin_prep_kernel_mismatch() -> Optional[str]:
    """Why the built-in prep would not run the kernels ``preattn_prep`` reproduces, or None.

    ``preattn_prep`` reproduces flashinfer's CuTe-DSL RMSNorm (its summation order) and
    flashinfer's cos/sin-cache RoPE. Without flashinfer the built-in norm and RoPE take
    torch fallbacks; with flashinfer's CUDA-JIT norm kernel the sum runs in another order.
    Either way the bits would differ. Which norm kernel runs is read from flashinfer's
    ``_use_cuda_norm``; when that is absent the answer is unknown, which counts as a
    mismatch.
    """
    from tensorrt_llm._torch import flashinfer_utils

    if not flashinfer_utils.IS_FLASHINFER_AVAILABLE:
        return "flashinfer is not available, so the built-in norm and RoPE run torch fallbacks"
    try:
        flashinfer_norm = importlib.import_module("flashinfer.norm")
    except ImportError as error:
        return f"flashinfer.norm does not import ({error})"
    uses_cuda_norm = getattr(flashinfer_norm, "_use_cuda_norm", None)
    if uses_cuda_norm is None:
        return "flashinfer.norm has no _use_cuda_norm, so its RMSNorm kernel is unknown"
    if not torch.cuda.is_available():
        return "no CUDA device to ask which RMSNorm kernel flashinfer runs"
    if uses_cuda_norm(torch.device("cuda", torch.cuda.current_device())):
        return (
            "the built-in RMSNorm runs flashinfer's CUDA-JIT kernel, not the CuTe-DSL one "
            "(FLASHINFER_USE_CUDA_NORM=1 or an arch the CuTe DSL cannot target)"
        )
    return None


class Dep8Attention(MuseSparkOpenAttention):
    """The built-in attention with the dep8 attention fast paths a plan installs.

    Never constructed directly: ``adopt`` re-classes a built-in ``MuseSparkOpenAttention``
    in place; the installers set the class attributes below on the instance. With every
    attribute at its default the class runs the built-in methods.
    """

    #: ``preattn_prep``: the catalog op the pre-attention prep runs as (``preprocess_qkv``).
    _d8_prep: Any = None

    @classmethod
    def adopt(cls, attention: MuseSparkOpenAttention) -> "Dep8Attention":
        """Re-class one built-in attention module (idempotent).

        Raises:
            TypeError: if ``attention`` is neither the built-in ``MuseSparkOpenAttention``
                nor already this class.
        """
        if type(attention) is cls:
            return attention
        if type(attention) is not MuseSparkOpenAttention:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenAttention, "
                f"got {type(attention).__name__}"
            )
        attention.__class__ = cls
        return attention

    # ------------------------------------------------------------------
    # preattn_prep
    # ------------------------------------------------------------------

    @staticmethod
    def prep_refusal(attention: MuseSparkOpenAttention) -> Optional[str]:
        """Why ``preattn_prep`` cannot replace this module's prep, or None. Changes nothing.

        The op is the built-in unfused chain, bitwise, only for the chain it was written
        against: weightless per-head RMSNorms on Q and K at one epsilon, the query
        pre-scale, the plain interleaved (GPT-J) cos/sin-cache rotation on the
        sliding-window layers and none on the NoPE layers, the fused-QKV operand, head
        width 64, the checkpoint's QKV weight layout and the built-in fused prep off.
        """
        if type(attention) not in (MuseSparkOpenAttention, Dep8Attention):
            return f"not the built-in MuseSparkOpenAttention ({type(attention).__name__})"
        rotary = attention.rotary_emb
        norms = (attention.q_norm, attention.k_norm)
        gptj = (
            type(rotary) is RotaryEmbedding
            and not getattr(rotary, "is_neox", True)
            and not getattr(rotary, "inverse", False)
        )
        reasons = [
            reason
            for failed, reason in (
                (
                    attention._fuse_qk_norm_rope_gate,
                    "MUSESPARK_OPEN_FUSED_PREATTN selects a prep with other rounding",
                ),
                (
                    getattr(attention, "_qkv_weight_layout", False)
                    or getattr(attention, "_qkv_layout_inverse", None) is not None,
                    "the QKV weights are in the low-latency layout",
                ),
                (attention.fuse_qk_norm_rope, "the C++ fused qk-norm+RoPE op is selected"),
                (attention.is_qk_norm, "the Q/K norms carry weights"),
                (any(norm.use_gemma for norm in norms), "Gemma-style norm"),
                (
                    any(norm.use_cuda_tile or norm.is_nvfp4 for norm in norms),
                    "the Q/K norms run a cuda-tile or NVFP4 kernel",
                ),
                (
                    attention.q_norm.variance_epsilon != attention.k_norm.variance_epsilon,
                    "the Q and K norms use different epsilons",
                ),
                (attention.rope_fusion, "RoPE runs inside the attention op"),
                (not attention.support_fused_qkv, "the attention backend takes split Q/K/V"),
                (attention.head_dim != PREP_HEAD_DIM, f"head_dim is not {PREP_HEAD_DIM}"),
                (
                    not attention.skip_rope and not gptj,
                    "RoPE is not the plain interleaved (GPT-J) cos/sin-cache rotation",
                ),
                (
                    not attention.skip_rope
                    and gptj
                    and not _is_rope_table(rotary.rotary_cos_sin),
                    f"the RoPE table is not a contiguous fp32 [positions, 2, {PREP_HEAD_DIM // 2}]"
                    " tensor",
                ),
            )
            if failed
        ]
        return "; ".join(reasons) if reasons else None

    def preprocess_qkv(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]):
        op = self._d8_prep
        if op is None or not self._fits_prep(qkv, position_ids):
            return super().preprocess_qkv(qkv, position_ids)
        rope = not self.skip_rope
        qkv_out, gate = op(
            qkv,
            self.rotary_emb.rotary_cos_sin if rope else None,
            position_ids if rope else None,
            self.num_heads,
            self.num_key_value_heads,
            self.q_norm.variance_epsilon,
            self.scale_query_by,
            False,
            self._d8_pdl,
        )
        return qkv_out, None, None, gate

    #: ``preattn_prep``'s launch with programmatic dependent launch (``TRTLLM_ENABLE_PDL``,
    #: read once by the installer, as the built-in flashinfer kernels follow it).
    _d8_pdl: bool = False

    def _fits_prep(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]) -> bool:
        """Whether this projection is one the op takes; a pure function of its shape.

        Under a prefill CUDA graph the rows are the bucket's, so the decision is a
        constant of the capture.
        """
        rows = qkv.shape[0] if qkv.dim() == 2 else -1
        if rows < 1 or rows > PREP_MAX_ROWS or torch.compiler.is_compiling():
            fits = False
        else:
            fits = (
                qkv.is_cuda
                and qkv.dtype == torch.bfloat16
                and qkv.stride(-1) == 1
                and qkv.shape[1] == 2 * (self.q_size + self.kv_size)
                and (self.skip_rope or (position_ids is not None and position_ids.numel() == rows))
            )
        if not fits:
            logger.warning_once(
                f"{TAG} dep8 preattn_prep: a projection the op does not take "
                f"(layer {self.layer_idx}, {qkv.dtype} {tuple(qkv.shape)}); running the "
                "built-in prep (the same bits)",
                key="musespark_open.dep8.preattn_prep.decline",
            )
        return fits


def _is_rope_table(cos_sin: Optional[torch.Tensor]) -> bool:
    """Whether ``cos_sin`` is a contiguous fp32 ``[positions, 2, 32]`` table (the op's check)."""
    return (
        cos_sin is not None
        and cos_sin.dtype == torch.float32
        and cos_sin.dim() == 3
        and tuple(cos_sin.shape[1:]) == (2, PREP_HEAD_DIM // 2)
        and cos_sin.is_contiguous()
    )
