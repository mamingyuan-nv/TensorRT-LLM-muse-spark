# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ``Dep8MoE`` whose steps are recording torch stand-ins, and a recording communication object,
shared by the dep8 flat-MoE tests (CPU structure, GPU stream placement)."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    moe,
)

H, E_H, TOPK = 8, 4, 8


class _Comm:
    """A recording stand-in for the one-sided communication: ``dispatch`` returns its payloads
    as the dispatched rows (one rank's view), ``combine`` the first ``max`` rows."""

    def __init__(self, ep_size=8, raise_in_combine=False):
        self.ep_size = ep_size
        self.payload_in_workspace = False
        self.calls = []
        self.raise_in_combine = raise_in_combine

    def dispatch(self, **kwargs):
        self.calls.append(("dispatch", kwargs))
        return (
            kwargs["hidden_states"],
            kwargs["hidden_states_sf"],
            kwargs["token_selected_slots"],
            kwargs["token_final_scales"],
        )

    def combine(self, payload, all_rank_max_num_tokens):
        self.calls.append(("combine", payload, all_rank_max_num_tokens, self.payload_in_workspace))
        if self.raise_in_combine:
            raise RuntimeError("combine failed")
        return payload[:all_rank_max_num_tokens]


def _stand_in(art, rank=0, chunks=1, comm=None, device="cpu"):
    """A ``Dep8MoE`` whose steps are recording torch stand-ins on the CPU."""
    calls = []
    comm = comm or _Comm(ep_size=len(art))

    class _Routing:
        def apply(self, logits):
            calls.append(("route", logits.shape[0], logits.clone(), torch.cuda.current_stream() if logits.is_cuda else None))
            ids = torch.arange(TOPK, dtype=torch.int64, device=logits.device).repeat(logits.shape[0], 1)
            return ids, torch.full((logits.shape[0], TOPK), 0.125, device=logits.device)

        def clear_routing_memo(self):
            calls.append(("clear_memo",))

    def quantize_input(x):
        calls.append(("quantize", x.shape[0], x.clone()))
        return x.to(torch.uint8), torch.zeros(x.shape[0], 1, device=x.device)

    backend = SimpleNamespace(
        quantize_input=quantize_input,
        input_requirement=SimpleNamespace(
            routing_scales_dtype=torch.bfloat16, requires_sanitized_expert_ids=True
        ),
    )
    experts = SimpleNamespace(
        backend=backend,
        comm=comm,
        routing_method=_Routing(),
        num_slots=256,
        mapping=SimpleNamespace(tp_rank=rank),
        enable_dummy_allreduce=False,
        moe_max_num_tokens=8192,
        calculate_num_chunks=lambda counts: chunks,
    )
    m = object.__new__(moe.Dep8MoE)
    m.__dict__.update(
        experts=experts,
        layer_idx=7,
        nvtx=lambda name: nullcontext(),
        pooler="pooler",
        unpooler="unpooler",
        _pool_gather_workspace=None,
        _unpool_gather_workspace=None,
    )

    def stream():
        return torch.cuda.current_stream() if device != "cpu" else None

    def router_logits(h):
        calls.append(("router", h.shape[0], stream()))
        return h[:, :1].float().repeat(1, 256) + 1.0

    def replicated_projection(module, h, workspace):
        calls.append((module, h.shape[0], stream()))
        return h[:, :E_H] if module == "pooler" else h.repeat(1, H // E_H)

    def pre_expert_norm(pooled):
        calls.append(("norm", pooled.shape[0]))
        return pooled + 1.0

    def experts_call(x_fp4, x_sf, ids, scales):
        calls.append(("experts", x_fp4.shape[0], ids.dtype, scales.dtype))
        return [x_fp4.float(), None, torch.zeros(ids.shape, dtype=torch.int32, device=ids.device)]

    def finalize(gemm2, index, weights, num_tokens, slots=None):
        calls.append(("finalize", num_tokens))
        return gemm2[:, :E_H] * 2.0

    m.__dict__.update(
        router_logits=router_logits,
        _replicated_projection=replicated_projection,
        pre_expert_norm=pre_expert_norm,
        _d8_experts=experts_call,
        finalize=finalize,
    )
    return m, calls, comm


def _hidden(rows, value=3.0, device="cpu"):
    return torch.full((rows, H), value, dtype=torch.bfloat16, device=device)


def _md(art):
    return SimpleNamespace(all_rank_num_tokens=list(art))
