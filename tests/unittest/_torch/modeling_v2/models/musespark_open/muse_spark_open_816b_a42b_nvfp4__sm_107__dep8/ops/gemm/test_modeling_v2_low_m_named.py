# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry low_m_named.

Every cell of ``LowMNamed.CELLS`` (the four dense projections at the row counts where the
dep8 table's family or tactic changes) runs the op and is compared:

* bit for bit with the built-in low-M dispatcher's launch of the same (runner, tactic): the
  runner object called through ``TunableRunner.__call__`` exactly as
  ``LowMGemmDispatcher.apply`` calls the autotuner's choice, into a buffer of the
  dispatcher's (bucket, N) shape;
* with ``reference`` (fp32 product, one rounding) within 4 ulp of the row scale, 2 ulp RMS
  (the K order of the split-K / SIMT kernels differs from the fp32 reference's);
* repeated, bit for bit (deterministic).

The bitwise gate against the round-5 v1 stack itself (its ``low_m_gemm.py`` with its tuned
cache) is the S3 lab job, which mounts that stack; here the runner classes are the image's.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.gemm.low_m_named import (  # noqa: E501
    CUBLAS,
    DIRECT,
    low_m_named as op,
    runner,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "low_m_named requires a CUDA device"


def _operands(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda")).to(torch.bfloat16)
    w = (torch.randn(spec["n"], spec["k"], generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    return x, w


def _dispatcher_launch(x, w, name, tactic):
    """What ``LowMGemmDispatcher.apply`` runs once the autotuner returned (runner, tactic)."""
    m = x.shape[0]
    bucket = next(b for b in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32) if b >= m)
    buf = torch.empty((bucket, w.shape[0]), dtype=torch.bfloat16, device="cuda")[:m]
    chosen = tuple(tactic) if name != CUBLAS else ("cublas",)
    return runner(name, True)([x, w.detach().t()], tactic=chosen, bias=None, out=buf).clone()


def bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    spec = cell.spec
    x, w = _operands(spec, zlib.crc32(cell.why.encode()))
    out = op(x, w, spec["name"], spec["tactic"], True)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == torch.bfloat16
    builtin = _dispatcher_launch(x, w, spec["name"], spec["tactic"])
    assert torch.equal(bits(out), bits(builtin)), (
        f"{int((bits(out) != bits(builtin)).sum())} of {out.numel()} elements differ from the dispatcher's launch"
    )
    again = op(x, w, spec["name"], spec["tactic"], True)
    assert torch.equal(bits(out), bits(again))
    assert_within_ulp(out, op.reference(x, w, spec["name"], spec["tactic"], True), element_ulp=4.0, rms_ulp=2.0)


def test_capture_and_replay_equal_eager():
    """A CUDA graph of the op (after one eager call compiled the kernel) replays the eager bits."""
    x, w = _operands(dict(m=32, k=8192, n=8192), 7)
    name, tactic = "splitk", (64, 32, 1, 8)
    eager = op(x, w, name, tactic, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(x, w, name, tactic, True)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(captured), bits(eager))


def test_guard_refuses():
    x, w = _operands(dict(m=33, k=8192, n=4096), 1)
    with pytest.raises(ValueError, match="BF16, contiguous"):
        op.is_valid(x, w, "splitk", (64, 32, 1, 8), True)
    x, w = _operands(dict(m=4, k=8192, n=4096), 1)
    with pytest.raises(ValueError, match="unknown runner"):
        op.is_valid(x, w, "rowk", (1, 11, 212), True)
    with pytest.raises(ValueError, match="does not serve"):
        op.is_valid(x, w, DIRECT, (32, 4, 3), True)  # a 3-row tile does not divide 4 rows
