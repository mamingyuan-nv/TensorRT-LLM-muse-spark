# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``vocab_parallel_embed`` (a gen lever, ``gen_levers`` / ``mem_levers``): the token embedding table split over
the eight attention-DP ranks, read in place over NVLink.

Under attention DP every rank of the built-in model holds the whole table (202,048 x 8,192 BF16, 3.31 GB).
Here rank ``r`` keeps vocab rows ``[r*V/8, (r+1)*V/8)`` (25,256 x 8,192, 414 MB) in its segment of a symmetric
MNNVL allocation, which every rank maps; a lookup reads each id's row straight from its owner's segment (an
NVLink load for the 7/8 of ids another rank owns). The table is read-only after the load-time install (every
rank writes its shard, synchronizes, then the group barriers), so a lookup needs no collective, no flag and
no epoch: ranks look up independently, inside or outside CUDA graphs, with any number of rows.

Numerics: a copy. Ids outside ``[0, V)`` give zero rows, as the built-in ``pre_comm_embedding_ops`` does
for a full local table (``get_masked_input_and_mask(input, 0, V)``, ``F.embedding``, ``masked_fill_``), so
the output is bit for bit the built-in ``Embedding`` under attention DP.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...dispatch import TAG


def lookup(table: torch.Tensor, ids: torch.Tensor, vocab: int) -> torch.Tensor:
    """``ids``' rows of ``table`` (``[tp, Vs, H]``, rank ``r``'s vocab rows ``[r*Vs, (r+1)*Vs)`` at ``[r]``);
    zero rows for ids outside ``[0, vocab)``. Any strides; a pure gather (CPU or CUDA)."""
    vs = table.shape[1]
    valid = (ids >= 0) & (ids < vocab)
    safe = torch.where(valid, ids, torch.zeros_like(ids)).long()
    owner = torch.div(safe, vs, rounding_mode="floor")
    out = table[owner, safe - owner * vs]
    out.masked_fill_(~valid.unsqueeze(-1), 0)
    return out


class Dep8VocabParallelEmbedding(nn.Module):
    """The token embedding, vocab shard resident per rank in symmetric MNNVL memory; lookups read in place."""

    dep8_vocab_parallel_embed = True

    def __init__(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype, mapping: Any,
                 device: torch.device) -> None:
        super().__init__()
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        tp, me = int(mapping.tp_size), int(mapping.tp_rank)
        if num_embeddings % tp:
            raise ValueError(f"{TAG} dep8 vocab_parallel_embed: vocab {num_embeddings} does not split over {tp} ranks")
        self.mapping = mapping
        self.tp, self.me = tp, me
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.dtype = dtype
        self.vocab_per_rank = num_embeddings // tp
        self.vocab_start = me * self.vocab_per_rank
        elem = torch.empty((), dtype=dtype).element_size()
        self.shard_bytes = self.vocab_per_rank * embedding_dim * elem
        MnnvlMemory.initialize()
        self._mem = MnnvlMemory(mapping, self.shard_bytes)
        ws = self._mem.as_torch_strided_tensor(dtype)  # [tp, segment elements], rank stride
        if ws.shape[0] != tp or ws.stride(1) != 1:
            raise RuntimeError(f"{TAG} dep8 vocab_parallel_embed: MNNVL workspace {tuple(ws.shape)} "
                               f"{tuple(ws.stride())} is not {tp} unit-stride segments")
        if ws.shape[1] < self.vocab_per_rank * embedding_dim:
            raise RuntimeError(f"{TAG} dep8 vocab_parallel_embed: segment of {ws.shape[1]} elements < the shard")
        # The base tensor owns the DLPack capsule every view's storage releases through: keep it.
        self._ws = ws
        self.table = ws.as_strided((tp, self.vocab_per_rank, embedding_dim), (ws.stride(0), embedding_dim, 1),
                                   ws.storage_offset())
        self._comm = MnnvlMemory.get_comm(mapping)

    @property
    def weight(self) -> torch.Tensor:
        """This rank's shard ``[V/tp, H]`` (dtype / device for callers that read them; NOT the full table)."""
        return self.table[self.me]

    def load_shard(self, full_weight: torch.Tensor) -> None:
        """Copy this rank's rows of ``full_weight`` into its segment, then make every rank's visible (collective)."""
        with torch.no_grad():
            self.table[self.me].copy_(full_weight[self.vocab_start:self.vocab_start + self.vocab_per_rank])
        torch.cuda.synchronize(full_weight.device)
        self._comm.barrier()  # every shard written before any rank's first lookup

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return lookup(self.table, input, self.num_embeddings)

    def skip_forward(self, input: torch.Tensor) -> torch.Tensor:
        return input.new_empty(tuple(input.shape) + (self.embedding_dim,), dtype=self.dtype)


def refusal(embed: Any, model_config: Any) -> Any:
    """Why the built model's token embedding cannot become vocab-parallel, or None (construction facts)."""
    from tensorrt_llm._torch.modules.embedding import Embedding

    mapping = model_config.mapping
    if not mapping.enable_attention_dp or mapping.tp_size <= 1:
        return "the embedding is vocab-parallel over attention-DP ranks"
    if type(embed) is not Embedding:
        return f"not the built-in Embedding ({type(embed).__name__})"
    if getattr(embed, "tp_mode", None) is not None:
        return "the embedding is already tensor-parallel"
    if getattr(getattr(model_config, "pretrained_config", None), "tie_word_embeddings", False):
        return "the word embeddings are tied to the head"
    weight = getattr(embed, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
        return "the embedding weight is not a 2-D BF16 table"
    if int(weight.shape[0]) % mapping.tp_size:
        return f"vocab {int(weight.shape[0])} does not split over {mapping.tp_size} ranks"
    return None
