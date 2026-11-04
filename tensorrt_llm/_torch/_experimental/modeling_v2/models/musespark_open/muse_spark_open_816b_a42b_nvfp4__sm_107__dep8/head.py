# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The logits processor class ``layers.adopt_head`` re-classes the built-in processor as.

``Dep8LogitsProcessor`` is the built-in ``MuseSparkOpenLogitsProcessor`` (the metap
multiplier, then the tanh soft cap, both FP32, on the head's BF16 logits) with:

* ``fused_softcap``: the head input selection and the head call of the base
  ``LogitsProcessor`` verbatim, then the five-op epilogue (the base processor's FP32 cast,
  ``* multiplier``, ``/ soft_cap``, ``tanh``, ``soft_cap *``) as one kernel
  (``ops/head/softcap``), bitwise the built-in on every BF16 value;
* ``vocab_parallel_head``: when the head handed in is the vocab-parallel head
  (``kernels/vocab_parallel_head``, swapped in at load by ``weights``), the processor hands it
  the hidden states and the metadata; it selects the same rows in its gather kernel and
  returns the same FP32 values through the epilogue tabulated from the same ``softcap`` op.

The LM head runs eagerly after a breakable prefill graph's body (it is outside the captured
module), and in every decode graph after the body.
"""

from __future__ import annotations

from typing import Any

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor
from tensorrt_llm._utils import nvtx_range


class Dep8LogitsProcessor(MuseSparkOpenLogitsProcessor):
    """The built-in Muse Spark Open logits processor with the dep8 head fast paths.

    Never constructed directly: ``adopt`` re-classes the built-in processor in place and sets
    ``_d8_softcap`` (the ``softcap`` op).
    """

    _d8_softcap: Any = None

    @classmethod
    def adopt(cls, processor: Any) -> "Dep8LogitsProcessor":
        """Re-class the built-in processor (idempotent).

        Raises:
            TypeError: if ``processor`` is neither the built-in ``MuseSparkOpenLogitsProcessor``
                nor already this class.
        """
        if type(processor) is cls:
            return processor
        if type(processor) is not MuseSparkOpenLogitsProcessor:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenLogitsProcessor, got {type(processor).__name__}"
            )
        processor.__class__ = cls
        return processor

    def epilogue(self, logits: torch.Tensor) -> torch.Tensor:
        """The built-in epilogue on BF16 head logits, as the installed ``softcap`` op (FP32 out)."""
        return self._d8_softcap(logits, self.logit_multiplier, self.soft_cap)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        if getattr(lm_head, "dep8_vocab_parallel", False):
            return lm_head.logits(hidden_states, attn_metadata, return_context_logits)
        if self._d8_softcap is None:
            return MuseSparkOpenLogitsProcessor.forward(
                self, hidden_states, lm_head, attn_metadata, return_context_logits
            )
        # The base LogitsProcessor's selection and head call, without its FP32 cast (folded
        # into the softcap kernel).
        with nvtx_range("LogitsProcessor"):
            if not return_context_logits:
                if attn_metadata is not None:
                    last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                    hidden_states = hidden_states[last_tokens]
                else:
                    hidden_states = hidden_states[-1]
            logits = lm_head(hidden_states)
        return self._d8_softcap(logits, self.logit_multiplier, self.soft_cap)

