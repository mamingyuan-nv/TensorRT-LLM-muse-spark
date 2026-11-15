# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 ctx lever finalize_c14 (``ops/moe/finalize_c14``): bit for bit ``finalize_bf16``.

Every cell of ``FinalizeC14.CELLS`` with the kernel the target picks for its rows (``kernel_for``, the sparse band on):
the output equals ``finalize_bf16``'s bit for bit, written into a caller buffer poisoned with NaN (every row is written:
the zero rows of tokens without a local slot too) and into a fresh one; repeated calls are bitwise equal; a CUDA-graph
replay equals the eager call; the loaded kernel is the measured build (``check_kernel``); a call the kernel does not
take (FP32 weights) falls back to ``finalize_bf16``.

``skip_unrouted`` (the ctx lever finalize_skip): the SKIP kernel leaves exactly the rows without a local slot untouched
(still NaN) and stores every other row bit for bit as ``finalize_bf16``; it is the measured build's resources; a graph
replay equals the eager call. The read-set proof (no combine reads such a row) is the GPU-free
test_modeling_v2_dep8_finalize_skip.py and the multi-rank lab ``_a2a_op_matrix.py --finalize-skip``.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    finalize_c14 as mod,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe._finalize_c14 import (  # noqa: E501
    library,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
    finalize_bf16,
    kernel_for,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "finalize_c14 requires a CUDA device"

op = mod.finalize_c14
EPS = 1e-8
H = 4096


def make_inputs(spec, seed, hot=False):
    """Dispatched rows of an EP-8 rank: each slot local with probability 1/8 (1.42/8 with ``hot``), index into a
    permuted gemm2 buffer, else -1; optional pad rows with every slot -1."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = spec["rows"]
    local = torch.rand(rows, 8, generator=gen, device="cuda") < (0.1775 if hot else 0.125)
    permuted = int(local.sum().item()) + 3
    index = torch.full((rows, 8), -1, dtype=torch.int32, device="cuda")
    index[local] = torch.randperm(permuted, generator=gen, device="cuda")[: int(local.sum())].to(torch.int32)
    if spec.get("pad_rows"):
        index[rows // 2 :] = -1
    gemm2 = (3 * torch.randn(permuted, H, generator=gen, device="cuda")).to(torch.bfloat16)
    weights = torch.rand(rows, 8, generator=gen, device="cuda").to(torch.bfloat16)
    gain = (0.1 * torch.randn(H, generator=gen, device="cuda")).to(torch.bfloat16)
    return gemm2, index, weights, gain


def bits(t):
    return t.view(torch.int16)


def test_the_loaded_kernel_is_the_measured_build():
    assert library.check_kernel(library.library()) is None


@pytest.mark.parametrize("hot", [False, True], ids=["uniform", "hot"])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell_is_finalize_bf16_bit_for_bit(cell, hot, certifying):
    certifying(op)
    rows = cell.spec["rows"]
    gemm2, index, weights, gain = make_inputs(cell.spec, zlib.crc32(cell.why.encode()) + hot, hot)
    kernel, warps = kernel_for(rows, True, False)
    ref = finalize_bf16(gemm2, index, weights, gain, EPS, None, kernel, warps, False)
    # the entry's own reference (the certification runs it): finalize_bf16 itself
    assert torch.equal(bits(op.reference(gemm2, index, weights, gain, EPS, None, kernel, warps, False)), bits(ref))
    poisoned = torch.full((rows, H), float("nan"), dtype=torch.bfloat16, device="cuda")
    out = op(gemm2, index, weights, gain, EPS, poisoned, kernel, warps, False)
    assert out.data_ptr() == poisoned.data_ptr()
    assert torch.equal(bits(out), bits(ref)), f"{int((bits(out) != bits(ref)).sum())} elements differ ({kernel})"
    fresh = op(gemm2, index, weights, gain, EPS, None, kernel, warps, False)
    assert torch.equal(bits(fresh), bits(ref))
    for _ in range(3):
        assert torch.equal(bits(op(gemm2, index, weights, gain, EPS, None, kernel, warps, False)), bits(ref))


def test_a_graph_replay_is_the_eager_call():
    gemm2, index, weights, gain = make_inputs({"rows": 65536}, 5)
    kernel, warps = kernel_for(65536, True, False)
    eager = op(gemm2, index, weights, gain, EPS, None, kernel, warps, False)
    out = torch.full_like(eager, float("nan"))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(gemm2, index, weights, gain, EPS, out, kernel, warps, False)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    out.fill_(float("nan"))
    with torch.cuda.graph(g):
        op(gemm2, index, weights, gain, EPS, out, kernel, warps, False)
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out), bits(eager))


def test_a_call_the_kernel_does_not_take_is_finalize_bf16(monkeypatch):
    gemm2, index, weights, gain = make_inputs({"rows": 4096}, 9)
    kernel, warps = kernel_for(4096, True, False)
    w32 = weights.float()
    assert not mod.takes(gemm2, index.reshape(-1), w32.reshape(-1), gain, torch.empty(4096, H, dtype=torch.bfloat16, device="cuda"), kernel)
    called = []
    monkeypatch.setattr(library, "library", lambda: called.append(1))
    out = op(gemm2, index, w32, gain, EPS, None, kernel, warps, False)
    assert called == []
    assert torch.equal(bits(out), bits(finalize_bf16(gemm2, index, w32, gain, EPS, None, kernel, warps, False)))


# ------------------------------------------------------------------------------------- skip_unrouted (finalize_skip)


def test_the_skip_kernel_is_the_measured_build():
    assert library.check_kernel(library.library(), skip=True) is None


@pytest.mark.parametrize("rows", [65536, 56832, 32768, 1032], ids=lambda r: f"rows{r}")
@pytest.mark.parametrize("hot", [False, True], ids=["uniform", "hot"])
def test_skip_leaves_exactly_the_unrouted_rows_untouched(rows, hot):
    gemm2, index, weights, gain = make_inputs({"rows": rows, "pad_rows": True}, rows + hot, hot)
    kernel, warps = kernel_for(rows, True, False)
    assert kernel == "sparse"
    ref = finalize_bf16(gemm2, index, weights, gain, EPS, None, kernel, warps, False)
    unrouted = mod.unrouted_rows(index, gemm2.shape[0])
    assert 0 < int(unrouted.sum()) < rows
    out = torch.full((rows, H), float("nan"), dtype=torch.bfloat16, device="cuda")
    got = op(gemm2, index, weights, gain, EPS, out, kernel, warps, False, skip_unrouted=True)
    assert got.data_ptr() == out.data_ptr()
    stored = ~torch.isnan(out.float()).all(dim=1)
    assert torch.equal(stored, ~unrouted), "the stored rows are not exactly the rows with a local slot"
    assert torch.equal(bits(out[~unrouted]), bits(ref[~unrouted]))
    for _ in range(3):
        again = torch.full_like(out, float("nan"))
        op(gemm2, index, weights, gain, EPS, again, kernel, warps, False, skip_unrouted=True)
        assert torch.equal(bits(again[~unrouted]), bits(out[~unrouted]))


def test_a_skip_graph_replay_is_the_eager_call():
    gemm2, index, weights, gain = make_inputs({"rows": 65536, "pad_rows": True}, 21)
    kernel, warps = kernel_for(65536, True, False)
    unrouted = mod.unrouted_rows(index, gemm2.shape[0])
    eager = torch.full((65536, H), float("nan"), dtype=torch.bfloat16, device="cuda")
    op(gemm2, index, weights, gain, EPS, eager, kernel, warps, False, skip_unrouted=True)
    out = torch.full_like(eager, float("nan"))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(gemm2, index, weights, gain, EPS, out, kernel, warps, False, skip_unrouted=True)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        op(gemm2, index, weights, gain, EPS, out, kernel, warps, False, skip_unrouted=True)
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out[~unrouted]), bits(eager[~unrouted]))
    assert bool(torch.isnan(out[unrouted].float()).all())
