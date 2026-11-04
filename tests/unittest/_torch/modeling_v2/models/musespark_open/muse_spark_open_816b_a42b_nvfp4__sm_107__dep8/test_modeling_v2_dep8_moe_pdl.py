# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Delayed-producer and delayed-reader arms for the PDL kernels of the flat MoE chain.

Every kernel the chain launches with programmatic dependent launch (``router_bf16x3``, ``fast_route``,
``preexpert_quant``, ``finalize_bf16``'s hoisted kernel) may start while its predecessor still runs. Each may read
only constant parameters before its ``griddepcontrol.wait`` and may store nothing before it. This drives that
contract instead of reading it off the source:

* delayed producer: a kernel triggers its dependents at entry, spins, and only then writes the op's input (poisoned
  until then); the op is launched right behind it with PDL. An op that read produced data before its wait would
  see the poison, so its output must equal the op's output on the written input without PDL, bit for bit;
* delayed reader: a kernel triggers its dependents at entry, spins, and only then copies the caller buffer the
  finalize is about to write (the chain points it at the one-sided combine workspace). A finalize that stored
  before its wait would leak its values into the copy;
* the arm itself can fail: a probe that loads before its wait sees the poison, the same probe loading after its
  wait does not.
"""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.fast_route import (  # noqa: E501
    fast_route,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.finalize_bf16 import (  # noqa: E501
    finalize_bf16,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.preexpert_quant import (  # noqa: E501
    preexpert_quant,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe.router_bf16x3 import (  # noqa: E501
    router_bf16x3,
)

assert torch.cuda.is_available(), "the PDL arms require a CUDA device"

DEV = "cuda"
BLOCK = 1024
#: Dependent FMAs the producer spins before it writes: about 0.7 ms on one VR SM, far longer than any op here
#: takes to reach its first load.
SPIN = 200_000


@triton.jit
def _delayed_copy(src, dst, n, spin, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tl.extra.cuda.gdc_launch_dependents()
    acc = pid.to(tl.float32)
    for _ in range(spin):
        acc = acc * 0.9999999 + 1.0
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(src + offs, mask=m)
    tl.store(dst + offs, tl.where(acc == -1.0, 0, v), mask=m)


@triton.jit
def _probe(x, out, n, READ_FIRST: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    if READ_FIRST:
        v = tl.load(x + offs, mask=m)
        tl.extra.cuda.gdc_wait()
    else:
        tl.extra.cuda.gdc_wait()
        v = tl.load(x + offs, mask=m)
    tl.store(out + offs, v, mask=m)


def _words(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8).view(torch.int32)


def _delayed(src: torch.Tensor, dst: torch.Tensor) -> None:
    s, d = _words(src), _words(dst)
    _delayed_copy[(triton.cdiv(s.numel(), BLOCK),)](s, d, s.numel(), SPIN, BLOCK=BLOCK, num_warps=4)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def _same(a, b) -> bool:
    return all(x.shape == y.shape and x.dtype == y.dtype and torch.equal(_bits(x), _bits(y)) for x, y in zip(a, b))


def _poison(t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    if t.dtype.is_floating_point:
        return (torch.randn(t.shape, generator=gen, device=DEV) * 3).to(t.dtype)
    return torch.randint(-1, 2, t.shape, generator=gen, device=DEV).to(t.dtype)


@pytest.mark.parametrize("read_first", [True, False])
def test_the_arm_can_fail(read_first):
    true = torch.randint(-(2**30), 2**30, (1 << 16,), device=DEV, dtype=torch.int32)
    grid = (triton.cdiv(true.numel(), BLOCK),)
    _probe[grid](true, torch.empty_like(true), true.numel(), READ_FIRST=read_first, BLOCK=BLOCK, num_warps=4,
                 launch_pdl=True)
    torch.cuda.synchronize()
    seen = []
    for _ in range(3):
        buf = torch.full_like(true, 0x7F7F7F7F)
        out = torch.empty_like(true)
        torch.cuda.synchronize()
        _delayed(true, buf)
        _probe[grid](buf, out, true.numel(), READ_FIRST=read_first, BLOCK=BLOCK, num_warps=4, launch_pdl=True)
        torch.cuda.synchronize()
        seen.append(int((out != true).sum().item()))
    if read_first:
        assert all(s > 0 for s in seen), f"a load before the wait did not see the poison {seen}: the arm cannot fail"
    else:
        assert seen == [0, 0, 0], seen


def _arm(run, inputs, produced):
    gen = torch.Generator(device=DEV).manual_seed(11)
    ref = run(inputs, False)
    assert _same(run(inputs, True), ref)
    torch.cuda.synchronize()
    for key in produced:
        for _ in range(2):
            bufs = {k: v.clone() for k, v in inputs.items()}
            bufs[key] = _poison(inputs[key], gen)
            torch.cuda.synchronize()
            _delayed(inputs[key], bufs[key])
            out = run(bufs, True)
            torch.cuda.synchronize()
            assert _same(out, ref), f"{key} was read before the wait"


@pytest.mark.parametrize("rows", [3, 16, 32])
def test_router_bf16x3_reads_the_rows_after_its_wait(rows):
    gen = torch.Generator(device=DEV).manual_seed(rows)
    weight = torch.randn(256, 8192, generator=gen, device=DEV) * 0.02
    x = (torch.randn(rows, 8192, generator=gen, device=DEV) * 1.5).to(torch.bfloat16)
    _arm(lambda b, pdl: (router_bf16x3(b["x"], weight, 1.25, pdl),), {"x": x}, ["x"])


@pytest.mark.parametrize("rows", [1, 32, 128])
def test_fast_route_reads_the_logits_after_its_wait(rows):
    gen = torch.Generator(device=DEV).manual_seed(rows)
    bias = torch.randn(256, generator=gen, device=DEV) * 0.1
    logits = torch.randn(rows, 256, generator=gen, device=DEV) * 2
    _arm(lambda b, pdl: fast_route(b["logits"], bias, 1e-20, pdl), {"logits": logits}, ["logits"])


@pytest.mark.parametrize("rows", [1, 32, 256])
def test_preexpert_quant_reads_the_rows_after_its_wait(rows):
    gen = torch.Generator(device=DEV).manual_seed(rows)
    gain = (torch.randn(4096, generator=gen, device=DEV) * 0.1 + 1).to(torch.bfloat16)
    scale = torch.tensor([37.0], device=DEV)
    x = (torch.randn(rows, 4096, generator=gen, device=DEV) * 2).to(torch.bfloat16)
    _arm(lambda b, pdl: preexpert_quant(b["x"], gain, 1e-6, scale, pdl), {"x": x}, ["x"])


def _finalize_inputs(rows: int):
    gen = torch.Generator(device=DEV).manual_seed(rows)
    gemm2 = torch.randn(2 * rows, 4096, generator=gen, device=DEV).to(torch.bfloat16)
    index = torch.randint(-1, 2 * rows, (rows, 8), generator=gen, device=DEV).to(torch.int32)
    weights = torch.rand(rows, 8, generator=gen, device=DEV).to(torch.bfloat16)
    norm = (torch.randn(4096, generator=gen, device=DEV) * 0.1).to(torch.bfloat16)
    return {"gemm2": gemm2, "index": index, "weights": weights}, norm


@pytest.mark.parametrize("rows", [160, 256, 512])
def test_hoisted_finalize_reads_its_inputs_after_its_wait(rows):
    inputs, norm = _finalize_inputs(rows)

    def run(b, pdl):
        return (finalize_bf16(b["gemm2"], b["index"], b["weights"], norm, 1e-6, None, "hoisted", 4, pdl),)

    _arm(run, inputs, ["gemm2", "index", "weights"])


@pytest.mark.parametrize("rows", [160, 512])
def test_hoisted_finalize_stores_nothing_before_its_wait(rows):
    inputs, norm = _finalize_inputs(rows)
    ref = finalize_bf16(inputs["gemm2"], inputs["index"], inputs["weights"], norm, 1e-6, None, "hoisted", 4, False)
    for _ in range(2):
        out = torch.full((rows, 4096), 7.0, device=DEV, dtype=torch.bfloat16)
        before, copy = out.clone(), torch.empty_like(out)
        torch.cuda.synchronize()
        _delayed(out, copy)
        finalize_bf16(inputs["gemm2"], inputs["index"], inputs["weights"], norm, 1e-6, out, "hoisted", 4, True)
        torch.cuda.synchronize()
        assert _same((copy,), (before,)), "the finalize stored into its output before its wait"
        assert _same((out,), (ref,))
