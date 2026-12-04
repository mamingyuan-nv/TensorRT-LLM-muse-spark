# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ctx lever ``dense_lt``: off unless named; the policy; bitwise against the built-in method on GB300."""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (
    ctx_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (
    dense_lt,
)

SERVED = ("finalize_c14,finalize_skip,ctx_cute_experts,prep_vec,prep_gate_inplace,router_tiles,router_tail_ctx,"
          "ctx_head_split,bf16_expert_tactics,context_mi_fmha,mi_head_split")


def _gb300():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def test_off_unless_named():
    assert "dense_lt" in ctx_levers.LEVERS
    assert "dense_lt" not in ctx_levers.requested({ctx_levers.ENV: SERVED})
    assert ctx_levers.requested({}) == ()
    assert ctx_levers.requested({ctx_levers.ENV: SERVED + ",dense_lt"})[-1] == "dense_lt"


def test_policy():
    assert dense_lt.parse_policy(dense_lt.DEFAULT_POLICY) == {(18432, 8192): 2048, (4096, 8192): 2048,
                                                              (8192, 8192): 8192}
    assert dense_lt.policy_from_env({dense_lt.POLICY_ENV: "8192x4096:4096"}) == {(8192, 4096): 4096}
    assert dense_lt.policy_from_env({}) == dense_lt.parse_policy(dense_lt.DEFAULT_POLICY)


@pytest.mark.skipif(not _gb300(), reason="GB300 (sm103) only")
@pytest.mark.parametrize("n,k", [(18432, 8192), (4096, 8192), (8192, 8192)])
@pytest.mark.parametrize("rows", [2048, 3000, 4096, 7001, 8191, 8192])
def test_bitwise_vs_builtin(n, k, rows):
    from tensorrt_llm._torch.modules.linear import Linear

    torch.manual_seed(rows + n)
    linear = Linear(k, n, bias=False, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        linear.weight.copy_((torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16))
    x = torch.randn(rows, k, device="cuda").to(torch.bfloat16)
    ref = linear(x)
    count, shapes = dense_lt.install(torch.nn.ModuleDict({"p": linear}), 103)
    assert count == 1 and shapes == [(n, k)]
    assert type(linear.quant_method) is dense_lt.DenseLtMethod
    calls = dense_lt.DenseLtMethod.calls
    out = linear(x)
    if rows >= dense_lt.DenseLtMethod.policy[(n, k)]:
        assert dense_lt.DenseLtMethod.calls == calls + 1, "the call did not take the 256x256 tile"
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert (n, k) not in dense_lt.DenseLtMethod.refused
