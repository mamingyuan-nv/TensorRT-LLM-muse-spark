# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry rowk_gemm (the row-balanced one-wave low-M kernel).

Every cell of ``RowKGemm.CELLS``:

* the split-1 cells (the qkv+gate tactics the dep8 table ships) bit for bit equal to the
  flashinfer split-K kernel with split_k 1 that the built-in dispatcher picks at the same
  bucket (``(64, 8, 1, 12)`` at 8 rows, ``(64, 16, 1, 11)`` at 9..16, ``(64, 32, 1, 9)`` at
  17..32): both accumulate each output's whole K in one fp32 accumulator in the same order;
* every cell within 4 ulp of the row scale (2 ulp RMS) of ``reference``;
* deterministic; no NaN in an output pre-filled with NaN (every element written);
* a CUDA graph replay with new activations equals eager.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.gemm import (  # noqa: E501
    rowk_gemm as rowk_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.gemm.rowk_gemm import (  # noqa: E501
    rowk_gemm as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "rowk_gemm requires a CUDA device"

#: The built-in dispatcher's split-K pick for qkv+gate at each bucket (split_k 1).
SPLITK_SAME_ORDER = {8: (64, 8, 1, 12), 16: (64, 16, 1, 11), 32: (64, 32, 1, 9)}


def _tactic(spec, x):
    if spec["tactic"] != "split2":
        return spec["tactic"]
    kern = rowk_module._kernel()
    sms = rowk_module.num_sms(x.device)
    cands = kern._dep8_candidate_tactics(spec["m"], spec["n"], spec["k"], sms)
    split2 = [kern._dep8_dataclasses.astuple(t) for t in cands if t.split == 2]
    assert split2, cands
    return split2[0]


def _operands(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(spec["m"], spec["k"], generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(spec["n"], spec["k"], generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    return x, w


def bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    spec = cell.spec
    x, w = _operands(spec, zlib.crc32(cell.why.encode()))
    tactic = _tactic(spec, x)
    out = op(x, w, tactic, True)
    assert out.shape == (spec["m"], spec["n"]) and not torch.isnan(out.float()).any()
    assert torch.equal(bits(out), bits(op(x, w, tactic, True)))
    assert_within_ulp(out, op.reference(x, w, tactic, True), element_ulp=4.0, rms_ulp=2.0)
    if tactic[0] == 1 and spec["n"] == 18432:
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic, run_splitk_dense

        m = spec["m"]
        bucket = 8 if m <= 8 else (16 if m <= 16 else 32)
        ref = torch.empty_like(out)
        run_splitk_dense(x, w.t(), None, ref, True, SplitKTactic(*SPLITK_SAME_ORDER[bucket]))
        assert torch.equal(bits(out), bits(ref)), (
            f"{int((bits(out) != bits(ref)).sum())} of {out.numel()} elements differ from split-K "
            f"{SPLITK_SAME_ORDER[bucket]}"
        )


def test_capture_replays_new_activations():
    spec = dict(n=18432, k=8192, m=32)
    x, w = _operands(spec, 3)
    tactic = (1, 11, 212)
    op(x, w, tactic, True)  # eager first: the tensor maps and the compile
    static_x = x.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(static_x, w, tactic, True)
    for seed in (11, 12):
        fresh, _ = _operands(spec, seed)
        static_x.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(captured), bits(op(fresh, w, tactic, True)))


def test_guard_refuses():
    x, w = _operands(dict(n=18432, k=8192, m=8), 1)
    with pytest.raises(ValueError, match="rowk_gemm tactic"):
        op.is_valid(x, w, (3, 11, 212), True)
    x2, w2 = _operands(dict(n=1024, k=8192, m=8), 1)
    with pytest.raises(ValueError, match="rowk_gemm takes"):
        op.is_valid(x2, w2, (1, 11, 212), True)
