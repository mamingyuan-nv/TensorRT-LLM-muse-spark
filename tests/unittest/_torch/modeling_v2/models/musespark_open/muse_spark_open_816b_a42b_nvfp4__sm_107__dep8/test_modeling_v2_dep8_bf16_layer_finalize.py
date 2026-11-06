# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``finalize_in_workspace`` on the BF16-expert layers (``moe.WorkspaceFinalize``, the built-in
scheduler's finalize hook of layers 0 and 61).

* ``workspace_round`` (CPU): the in-place decision reads only agreed facts -- the dispatched rows
  are exactly ``ep x`` the dispatch's recorded round maximum, no low-precision and no CFT combine.
* GPU, one device, a stand-in communication whose combine region is a view of a caller buffer:
  at 8,000 tokens per rank (64,000 dispatched rows, sparse band), with routing skew (most slots of
  the rows on this rank's experts), with a zero-token rank's pad rows (every slot -1), and at the
  band edges (rows of rounds of 1, 32, 128, 129 tokens per rank at EP 8), the hook's BF16 payload
  is bit for bit the module's own finalize (FP32) followed by the scheduler's cast, written into
  the combine region, with ``payload_in_workspace`` set; a CFT or low-precision round, a round
  whose rows are not ``ep x`` the recorded maximum, or a CPU tensor runs the module's own finalize
  (FP32 out, flag untouched). Both band switches of the module (``_large_finalize_sparse``,
  ``_large_finalize_4warps``) are exercised.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    moe as d8moe,
)

H = 4096
EP = 8


class _Comm:
    """The facts the hook reads off ``NVLinkOneSided``, and a combine region in a caller buffer."""

    def __init__(self, runtime_max, cft=False, low_precision=False, device="cpu"):
        self.ep_size = EP
        self._dispatch_state = {"runtime_max_tokens_per_rank": runtime_max}
        self.use_low_precision_combine = low_precision
        self._cft = cft
        self.payload_in_workspace = False
        self.region = None
        self.device = device

    def use_cft_for_combine(self, runtime_max):
        return self._cft

    def get_combine_payload_tensor_in_workspace(self, runtime_max, hidden, dtype):
        self.region = torch.full((self.ep_size, runtime_max, hidden), float("nan"), dtype=dtype, device=self.device)
        return self.region


@pytest.mark.parametrize(
    "rows, recorded, cft, low, expected",
    [
        (8 * 8000, 8000, False, False, 8000),
        (8 * 129, 129, False, False, 129),
        (8 * 128, 128, True, False, 0),
        (8 * 128, 128, False, False, 128),
        (8 * 32, 32, False, True, 0),
        (8 * 32 + 8, 32, False, False, 0),
        (8 * 32, 33, False, False, 0),
        (0, 0, False, False, 0),
    ],
)
def test_the_in_place_decision_reads_agreed_facts_only(rows, recorded, cft, low, expected):
    comm = _Comm(recorded, cft=cft, low_precision=low)
    assert d8moe.workspace_round(comm, rows) == expected


def _module(sparse, four_warps, gen):
    """The attributes the built-in finalize reads, with the built-in ``MuseSparkOpenMoE.finalize``."""
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE

    m = SimpleNamespace(
        mapping=SimpleNamespace(moe_tp_size=1),
        post_expert_norm_weight=(0.1 * torch.randn(H, generator=gen, device="cuda")).to(torch.bfloat16),
        post_expert_norm_eps=1e-6,
        top_k=8,
        expert_hidden_size=H,
        _large_finalize_sparse=sparse,
        _large_finalize_4warps=four_warps,
    )
    m.finalize = lambda *a: MuseSparkOpenMoE.finalize(m, *a)
    return m


def _rows(rows, gen, *, skew=False, pad_from=None):
    """Dispatched rows of one EP-8 rank: each slot local with probability 1/8 (3/4 with skew), an
    index into a permuted gemm2 buffer; pad rows (a zero-token rank's) have every slot -1."""
    p = 0.75 if skew else 0.125
    local = torch.rand(rows, 8, generator=gen, device="cuda") < p
    if pad_from is not None:
        local[pad_from:] = False
    n = int(local.sum().item())
    index = torch.full((rows, 8), -1, dtype=torch.int32, device="cuda")
    index[local] = torch.randperm(n + 5, generator=gen, device="cuda")[:n].to(torch.int32)
    gemm2 = torch.randn(n + 5, H, generator=gen, device="cuda").to(torch.bfloat16)
    weights = torch.rand(rows, 8, generator=gen, device="cuda").to(torch.bfloat16)
    return gemm2, index, weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the finalize kernels need a GPU")
@pytest.mark.parametrize(
    "case, per_rank, sparse, four_warps, skew, pad",
    [
        ("ctx8000", 8000, True, False, False, False),
        ("ctx8000_skew", 8000, True, False, True, False),
        ("ctx8000_zero_rank_pad", 8000, True, False, False, True),
        ("ctx8000_4warps_tile", 8000, False, True, False, False),
        ("rmax1", 1, True, False, False, False),
        ("rmax32", 32, True, False, False, False),
        ("rmax128", 128, True, False, False, False),
        ("rmax129", 129, True, False, False, False),
        ("rmax1024_4warps", 1024, False, True, False, False),
    ],
)
def test_the_hook_is_bitwise_the_builtin_finalize_cast_and_staging(case, per_rank, sparse, four_warps, skew, pad):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
        finalize_bf16,
    )

    gen = torch.Generator(device="cuda").manual_seed(20261105 + sum(map(ord, case)))
    module = _module(sparse, four_warps, gen)
    rows = EP * per_rank
    gemm2, index, weights = _rows(rows, gen, skew=skew, pad_from=rows // 2 if pad else None)
    module.experts = SimpleNamespace(comm=_Comm(per_rank, device="cuda"))
    hook = d8moe.WorkspaceFinalize(module, finalize_bf16, pdl=False)
    staged = module.finalize(gemm2, index, weights, rows, None).to(torch.bfloat16)
    payload = hook(gemm2_output=gemm2, expanded_idx_to_permuted_idx=index, routing_weights=weights,
                   num_tokens=rows, token_selected_slots=None)
    comm = module.experts.comm
    assert hook.in_workspace == 1 and comm.payload_in_workspace is True
    assert payload.dtype == torch.bfloat16 and payload.data_ptr() == comm.region.data_ptr()
    assert torch.equal(payload.view(torch.int16), staged.view(torch.int16)), case
    assert torch.equal(comm.region.view(rows, H).view(torch.int16), staged.view(torch.int16))
    if pad:
        assert not payload[rows // 2:].view(torch.int16).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the finalize kernels need a GPU")
@pytest.mark.parametrize("why", ["cft", "low_precision", "rows_not_ep_x_max", "cpu"])
def test_every_other_call_is_the_modules_own_finalize(why):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
        finalize_bf16,
    )

    gen = torch.Generator(device="cuda").manual_seed(20261105)
    module = _module(True, False, gen)
    rows = EP * 32
    gemm2, index, weights = _rows(rows, gen)
    comm = _Comm(33 if why == "rows_not_ep_x_max" else 32, cft=why == "cft", low_precision=why == "low_precision",
                 device="cuda")
    module.experts = SimpleNamespace(comm=comm)
    if why == "cpu":
        gemm2, index, weights = gemm2.cpu(), index.cpu(), weights.cpu()
        module.post_expert_norm_weight = module.post_expert_norm_weight.cpu()
    hook = d8moe.WorkspaceFinalize(module, finalize_bf16, pdl=False)
    out = hook(gemm2, index, weights, rows, None)
    assert hook.builtin == 1 and hook.in_workspace == 0
    assert comm.payload_in_workspace is False and comm.region is None
    assert out.dtype == torch.float32
    assert torch.equal(out, module.finalize(gemm2, index, weights, rows, None))
