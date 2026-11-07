# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``drafter_tp8`` (a gen lever, ``gen_levers`` / ``mem_levers``): DFlash drafter ``Linear`` layers column-split over
the eight attention-DP ranks, as the vocab-parallel head splits the LM head.

Under attention DP every rank holds the whole DFlash2 drafter (9.75 GiB BF16) and streams it for its own B x 8 rows
per verify step. Here rank ``r`` keeps output rows ``[r*N/8, (r+1)*N/8)`` of each adopted projection's weight, and a
call becomes the head's collective (``ops/head/lm_head_gather`` -> ``catalog/gemm/cublas_mm`` ->
``ops/head/lm_head_exchange`` push, raw BF16 out) over one MNNVL workspace shared by every adopted projection of the
drafter (sized for the widest input and the widest shard), with up to ``ROWS_PER_ROUND`` (256) slot rows per rank per
round, so a verify step's call (B x 8 <= 256 rows) is one round. Every output element is one rank's cuBLAS GEMM over
the whole K, without split-K: bitwise the built-in projection wherever the built-in GEMM has no split-K either
(certified per site and row count by ``test_modeling_v2_dep8_mem_levers.py`` / the drafter shard bench; a site whose
built-in GEMM splits K is not adopted).

The collective needs every rank to call every adopted projection in the same order: the DFlash worker makes a rank
with no generation request take part with 0 rows in each of them (``collective_modules_in_order``, then the head).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ..vocab_parallel_head.head import GATHER_CHUNKS, PUSH_CHUNKS, TIMEOUT_S, _align

#: Slot rows per rank per round: a DFlash verify step's B x 8 rows at B <= 32.
ROWS_PER_ROUND = 256


class AdpColumnWorkspace:
    """One MNNVL workspace for a group of column-split projections (collective allocation over the TP group)."""

    def __init__(self, mapping: Any, library: Any, max_k: int, max_ns: int, device: torch.device,
                 cap: int = ROWS_PER_ROUND) -> None:
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        tp, me = int(mapping.tp_size), int(mapping.tp_rank)
        if tp > library.max_tp:
            raise ValueError(f"{TAG} dep8 drafter_tp8: tp {tp} > {library.max_tp}")
        self.tp, self.me, self.cap, self.lib = tp, me, cap, library
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        gchunks = max(1, min(GATHER_CHUNKS, library.max_chunks, cap, sms // tp))
        while (cap + gchunks - 1) // gchunks > library.max_rows_per_chunk:
            gchunks += 1
        if gchunks * tp > sms or gchunks > library.max_chunks:
            raise ValueError(f"{TAG} dep8 drafter_tp8: {gchunks} gather chunks per peer exceed {sms} SMs")
        pchunks = max(1, min(PUSH_CHUNKS, library.max_chunks, sms // tp))
        self.x_off = _align(library.header, 4096)
        self.z_off = self.x_off + _align(tp * cap * max_k * 2, 4096)
        self.bytes = self.z_off + _align(tp * cap * max_ns * 2, 4096)
        self.max_k, self.max_ns = max_k, max_ns
        MnnvlMemory.initialize()
        self._mem = MnnvlMemory(mapping, self.bytes)
        ws = self._mem.as_torch_strided_tensor(torch.uint8)
        if ws.shape[0] != tp:
            raise RuntimeError(f"{TAG} dep8 drafter_tp8: MNNVL workspace has {ws.shape[0]} segments")
        self._ws = ws  # owns the DLPack capsule every view releases through
        mine = ws[me]
        mine.zero_()
        self._mine = mine
        self._segment = ws.data_ptr() + me * ws.stride(0)
        self._x: Dict[int, torch.Tensor] = {}
        self.base = SimpleNamespace(
            lib=library, ws0=ws.data_ptr(), ws_stride=ws.stride(0), x_off=self.x_off, y_off=0, z_off=self.z_off,
            tp=tp, me=me, gather_chunks=gchunks, push_chunks=pchunks, vocab_per_rank=0,
            timeout=int(TIMEOUT_S * 2.0e9), x=None, bytes=self.bytes,
        )
        torch.cuda.synchronize(device)
        self._comm = MnnvlMemory.get_comm(mapping)
        self._comm.barrier()  # every segment zero before the first epoch

    def x_view(self, k: int) -> torch.Tensor:
        """This rank's X region as ``[tp * cap, k]`` BF16 (slot ``j`` = rows ``[j*S, j*S + rows)`` of a round)."""
        if k not in self._x:
            if k > self.max_k:
                raise ValueError(f"{TAG} dep8 drafter_tp8: K {k} > workspace {self.max_k}")
            n = self.tp * self.cap * k * 2
            self._x[k] = self._mine[self.x_off:self.x_off + n].view(torch.bfloat16).view(self.tp * self.cap, k)
        return self._x[k]

    def plan(self, n_rows: int) -> Tuple[int, int]:
        """``(S slot rows per rank per round, rounds)``, identical on every rank (the head's rule, cap 256)."""
        if torch.cuda.is_current_stream_capturing():
            mx = n_rows  # decode graphs: every rank pads to the same batch, so the local count is the common one
        else:
            mx = max(int(v) for v in self._comm.allgather(int(n_rows)))
        s = max(1, min(self.cap, mx))
        return s, ((mx + s - 1) // s if mx > 0 else 0)

    def run(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``x [n, K] @ W^T`` for the full ``[N, K]`` weight whose rows ``[me*Ns, (me+1)*Ns)`` are ``weight``
        (``[Ns, K]``); raw BF16 ``[n, N]``. A collective: every rank calls it with its own ``n`` (0 allowed)."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

        from ...ops.head.lm_head_exchange import lm_head_exchange
        from ...ops.head.lm_head_gather import MODE_ROWS, lm_head_gather

        n, k = int(x.shape[0]), int(x.shape[-1])
        ns = int(weight.shape[0])
        if ns > self.max_ns:
            raise ValueError(f"{TAG} dep8 drafter_tp8: shard {ns} > workspace {self.max_ns}")
        out = torch.empty((n, self.tp * ns), dtype=torch.bfloat16, device=x.device)
        s, rounds = self.plan(n)
        ws = SimpleNamespace(**vars(self.base))
        ws.x = self.x_view(k)
        ws.vocab_per_rank = ns
        weight_t = weight.t()
        for r in range(rounds):
            first = r * s
            rows = max(0, min(s, n - first))
            xg = lm_head_gather(x, MODE_ROWS, None, None, first, rows, s, ws)
            y = cublas_mm(xg, weight_t)
            ws.y_off = y.data_ptr() - self._segment
            lm_head_exchange(out[first:], None, rows, s, ws)
        return out


class Dep8AdpColumnLinear(Linear):
    """A built-in ``Linear`` (BF16, no bias) whose weight is this rank's column shard and whose call is the collective.

    Never constructed directly: ``adopt`` re-classes a loaded built-in ``Linear`` in place."""

    collective_over_tp = True
    _d8_ws: Optional[AdpColumnWorkspace] = None
    _d8_full_out: int = 0

    @staticmethod
    def refusal(linear: Any, tp: int) -> Optional[str]:
        # A LoraLayer attribute alone is not LoRA in use: the built-in Linear applies it only when a call passes
        # lora_params, so a split projection refuses such a call (forward) and install refuses a LoRA deployment.
        if type(linear) is not Linear:
            return f"not the built-in Linear ({type(linear).__name__})"
        if getattr(linear, "bias", None) is not None:
            return "carries a bias"
        if type(getattr(linear, "quant_method", None)).__name__ != "UnquantizedLinearMethod":
            return "is quantized"
        if getattr(linear, "tp_size", 1) != 1 and getattr(linear, "tp_mode", None) is not None:
            return "is already tensor-parallel"
        w = getattr(linear, "weight", None)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            return "the weight is not 2-D BF16"
        if w.shape[0] % (tp * 8) or w.shape[1] % 8:
            return f"weight {tuple(w.shape)} does not split into {tp} shards of whole 8-element vectors"
        return None

    @classmethod
    def adopt(cls, linear: Linear, ws: AdpColumnWorkspace) -> int:
        """Re-class ``linear``, keep this rank's rows of its weight; the full weight's bytes (freed by the caller)."""
        w = linear.weight
        n = int(w.shape[0])
        ns = n // ws.tp
        shard = torch.nn.Parameter(w.data[ws.me * ns:(ws.me + 1) * ns].clone(), requires_grad=False)
        full = w.numel() * w.element_size()
        linear.__class__ = cls
        linear.weight = shard
        linear._d8_ws = ws
        linear._d8_full_out = n
        return full

    def forward(self, input, *args, **kwargs):  # noqa: D401 - the built-in signature's extras are not used here
        if getattr(self, "lora", None) is not None and kwargs.get("lora_params"):
            raise ValueError(
                "[musespark_open] dep8 gen lever drafter_tp8: LoRA parameters reached a column-split drafter projection; "
                "the split has no LoRA path (drafter_tp8 refuses LoRA deployments at install)"
            )
        k = int(self.weight.shape[1])
        x = input.reshape(-1, k)
        if x.stride(-1) != 1 or (x.dim() == 2 and x.shape[0] > 1 and x.stride(0) != k):
            x = x.contiguous()
        out = self._d8_ws.run(x, self.weight)
        return out.view(*input.shape[:-1], self._d8_full_out)


def drafter_sites(draft_model: Any, names: Sequence[str]) -> List[Tuple[str, Any]]:
    """``(path, Linear)`` of the drafter's projections ``names`` (``qkv_proj``, ``o_proj``, ``gate_up_proj``,
    ``down_proj``) in forward order, layer by layer."""
    out = []
    layers = draft_model.draft_model_full.model.layers
    for i, layer in enumerate(layers):
        for name in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
            if name not in names:
                continue
            owner = layer.self_attn if name in ("qkv_proj", "o_proj") else layer.mlp
            out.append((f"draft_model_full.model.layers.{i}.{'self_attn' if owner is layer.self_attn else 'mlp'}.{name}",
                        getattr(owner, name, None)))
    return out


def describe(ws: AdpColumnWorkspace, sites: Sequence[Tuple[str, Any]]) -> str:
    return (f"{len(sites)} drafter projections column-split over {ws.tp} ranks (rank {ws.me}), {ws.cap} slot rows per "
            f"round, MNNVL workspace {ws.bytes / 2**20:.1f} MiB/rank (K <= {ws.max_k}, shard <= {ws.max_ns})")
