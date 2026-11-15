# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 ctx lever prep_vec (``ops/attention/preattn_prep_vec``): bit for bit the catalog preattn_prep.

Every cell of ``PreattnPrepVec.CELLS`` (128 / 16 heads, RoPE and NoPE, 513 to 8,192 rows from positions 0 and 141,600 on
the context band, and 48 to 256-row verify steps at the gen lever prep_rows' switch on the verify band): both outputs equal the catalog op's bits, on a projection with
random heads over six decades and on one with special-value heads (zeros, subnormal and smallest-normal heads, heads
whose norm output is subnormal, +-inf, NaN, values near the BF16 maximum); the outputs are allocated where a NaN
pattern was just freed (so a skipped store shows); repeated calls are equal; a CUDA-graph replay equals the eager call;
the PDL launch changes no bit; at or below the switch the call is the catalog op and the vectorized kernel never runs;
every launch takes its rows per program and warps from ``PREP_VEC_BANDS``.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    preattn_prep_vec as mod,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "preattn_prep_vec requires a CUDA device"

op = mod.preattn_prep_vec
H, G, D = 128, 16, 64
EPS, Q_SCALE = 1e-5, 43.7840518911 / 8.0
_TABLE = {}


def table(n=1 << 18, theta=500000.0):
    if n not in _TABLE:
        inv = 1.0 / theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
        ang = torch.arange(n, dtype=torch.float64)[:, None] * inv[None, :]
        _TABLE[n] = torch.stack((ang.cos(), ang.sin()), dim=1).float().contiguous().cuda()
    return _TABLE[n]


def projection(rows, seed, special):
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = 2 * (H + G) * D
    count = width // D
    x = torch.randn(rows, count, D, generator=g, device="cuda")
    x = x * torch.pow(10.0, torch.empty(rows, count, 1, device="cuda").uniform_(-3.0, 3.0, generator=g))
    if special:
        kinds = torch.randint(0, 9, (rows, count), generator=g, device="cuda")
        hit = torch.rand(rows, count, generator=g, device="cuda") < 0.03
        sgn = torch.where(torch.rand(rows, count, D, generator=g, device="cuda") < 0.5, -1.0, 1.0)
        u = torch.rand(rows, count, D, generator=g, device="cuda")
        lane = torch.arange(D, device="cuda")
        pats = [
            torch.zeros_like(x), sgn * u * 1e-39, sgn * 1.1754944e-38,
            torch.where(lane == 0, 1e18, sgn * 1e-25),
            torch.where(lane == 5, float("inf"), x), torch.where(lane == 9, float("-inf"), x),
            torch.where(lane == 33, float("nan"), x), sgn * (3.0e38 + u * 3.8e37), -torch.zeros_like(x),
        ]
        for k, p in enumerate(pats):
            x = torch.where((hit & (kinds == k))[..., None], p, x)
    return x.reshape(rows, width).to(torch.bfloat16)


def args(spec, special=False):
    rows = spec["rows"]
    qkv = projection(rows, zlib.crc32(f"{spec}{special}".encode()), special)
    pos = torch.arange(spec["base"], spec["base"] + rows, dtype=torch.int32, device="cuda")
    rope = spec["rope"]
    return (qkv, table() if rope else None, pos if rope else None, H, G, EPS, Q_SCALE, False)


def kwargs(spec):
    kw = {} if "row_kernel_min_rows" not in spec else {"row_kernel_min_rows": spec["row_kernel_min_rows"]}
    if spec.get("gate_inplace"):
        kw["gate_inplace"] = True
    return kw


def bits(t):
    """Row-major int16 image, one row per token (a 3-D in-place gate [rows, heads, 64] compares with the [rows, heads x 64]
    copy)."""
    return t.contiguous().view(torch.int16).reshape(t.shape[0], -1)


def assert_gate_in_place(gate, qkv):
    """The ctx lever prep_gate_inplace: the gate is the projection's gate columns (head h: h x 128 + 64), not a copy."""
    rows = qkv.shape[0]
    assert gate.shape == (rows, H, D) and gate.stride() == (qkv.stride(0), 2 * D, 1)
    assert gate.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
    assert gate.data_ptr() == qkv.data_ptr() + D * qkv.element_size()


def poisoned_call(a, kw, **extra):
    """The op's outputs land where a NaN pattern of their size was just freed (the caching allocator reuses it)."""
    rows = a[0].shape[0]
    junk = (torch.full((rows, (H + 2 * G) * D), float("nan"), dtype=torch.bfloat16, device="cuda"),
            torch.full((rows, H * D), float("nan"), dtype=torch.bfloat16, device="cuda"))
    del junk
    return op(*a, **kw, **extra)


@pytest.mark.parametrize("special", [False, True], ids=["random", "special"])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell_is_the_catalog_op_bit_for_bit(cell, special, certifying):
    certifying(op)
    a, kw = args(cell.spec, special), kwargs(cell.spec)
    op.is_valid(*a, **kw)
    out, gate = poisoned_call(a, kw)
    ref_out, ref_gate = op.reference(*a, **kw)
    cat_out, cat_gate = preattn_prep(*a, **{k: v for k, v in kw.items() if k != "gate_inplace"})
    assert torch.equal(bits(ref_out), bits(cat_out)) and torch.equal(bits(ref_gate), bits(cat_gate))
    assert torch.equal(bits(out), bits(ref_out)), f"{int((bits(out) != bits(ref_out)).sum())} of {out.numel()} differ"
    assert torch.equal(bits(gate), bits(ref_gate)), "the gate differs"
    if kw.get("gate_inplace"):
        assert_gate_in_place(gate, a[0])
    again_out, again_gate = op(*a, **kw)
    assert torch.equal(bits(again_out), bits(out)) and torch.equal(bits(again_gate), bits(gate))


@pytest.mark.parametrize("rows", [513, 8192])
@pytest.mark.parametrize("rope", [False, True], ids=["NoPE", "RoPE"])
def test_gate_in_place_feeds_the_norm_gate_the_same_bits(rope, rows):
    """prep_gate_inplace end to end: the served large-band norm-gate (the image RmsNormGate, attention_norm_gate's op
    above 128 rows) on the in-place gate equals it on the catalog op's gate copy, bit for bit; the BF16 operand of the
    in-place call is the catalog op's; a CUDA-graph replay of the in-place prep + norm-gate equals the eager call."""
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.rmsnorm_gate import rmsnorm_gate

    spec = dict(rope=rope, rows=rows, base=141600)
    a = args(spec)
    g = torch.Generator(device="cuda").manual_seed(rows + rope)
    attn = (torch.randn(rows, H * D, generator=g, device="cuda") * 3).to(torch.bfloat16)
    copy_out, copy_gate = op(*a)
    in_out, in_gate = op(*a, gate_inplace=True)
    assert torch.equal(bits(in_out), bits(copy_out))
    assert_gate_in_place(in_gate, a[0])
    ref = rmsnorm_gate(attn, copy_gate, EPS)
    got = rmsnorm_gate(attn, in_gate, EPS)
    assert torch.equal(bits(got), bits(ref)), f"{int((bits(got) != bits(ref)).sum())} norm-gate values differ"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rmsnorm_gate(attn, op(*a, gate_inplace=True)[1], EPS)  # warm-up (compiles outside the capture)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_gate = op(*a, gate_inplace=True)
        g_ng = rmsnorm_gate(attn, g_gate, EPS)
    g_out.view(torch.int16).fill_(0x7FC1)
    g_ng.view(torch.int16).fill_(0x7FC1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(g_out), bits(copy_out)) and torch.equal(bits(g_ng), bits(ref))


@pytest.mark.parametrize("rows", [513, 8192])
def test_gate_in_place_survives_graph_pool_reuse_until_the_norm_gate(rows):
    """Under a prefill CUDA-graph capture at a size above the kernel switch the projection is a pool allocation of the
    graph; the in-place gate (a view) keeps it alive, so allocations captured between the prep and the norm-gate (the
    attention's own buffers; here NaN-filled blocks of the projection's size) cannot take its block. The served
    attention forward also holds the projection in a local until it returns (Attention.forward: ``qkv =
    self.qkv_proj(...)``), so the block's lifetime is the same as without the lever."""
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.rmsnorm_gate import rmsnorm_gate

    spec = dict(rope=True, rows=rows, base=141600)
    a = args(spec)
    src, rest = a[0], a[1:]
    g = torch.Generator(device="cuda").manual_seed(rows)
    attn = (torch.randn(rows, H * D, generator=g, device="cuda") * 3).to(torch.bfloat16)
    ref_out, ref_gate = op(src, *rest)
    ref = rmsnorm_gate(attn, ref_gate, EPS)

    def step():
        proj = src * 1  # the projection: a fresh allocation (the graph pool's under capture)
        out, gate = op(proj, *rest, gate_inplace=True)
        del proj  # only the view references it now
        junk = [torch.full_like(src, float("nan")) for _ in range(2)]  # would take the block if it were free
        ng = rmsnorm_gate(attn, gate, EPS)
        del junk
        return out, ng

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()  # warm-up (compiles outside the capture)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_ng = step()
    for _ in range(2):
        g_out.view(torch.int16).fill_(0x7FC1)
        g_ng.view(torch.int16).fill_(0x7FC1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(g_out), bits(ref_out)) and torch.equal(bits(g_ng), bits(ref))


def test_gate_in_place_at_or_below_the_switch_is_the_catalog_copy(monkeypatch):
    spec = dict(rope=True, rows=512, base=141600)
    a = args(spec)
    monkeypatch.setattr(mod, "_preattn_prep_rows_vec_kernel", _Forbidden())
    out, gate = op(*a, gate_inplace=True)
    ref_out, ref_gate = preattn_prep(*a)
    assert torch.equal(bits(out), bits(ref_out)) and torch.equal(bits(gate), bits(ref_gate))
    assert gate.is_contiguous() and gate.untyped_storage().data_ptr() != a[0].untyped_storage().data_ptr()


@pytest.mark.parametrize("rope", [False, True], ids=["NoPE", "RoPE"])
def test_graph_replay_and_pdl_change_no_bit(rope):
    spec = dict(rope=rope, rows=2304, base=141600)
    a = args(spec)
    eager_out, eager_gate = op(*a)
    pdl_out, pdl_gate = op(*a, enable_pdl=True)
    assert torch.equal(bits(pdl_out), bits(eager_out)) and torch.equal(bits(pdl_gate), bits(eager_gate))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(*a)  # warm-up (compiles outside the capture)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_gate = op(*a)
    g_out.view(torch.int16).fill_(0x7FC1)
    g_gate.view(torch.int16).fill_(0x7FC1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(g_out), bits(eager_out)) and torch.equal(bits(g_gate), bits(eager_gate))


class _Forbidden:
    def __getitem__(self, grid):
        raise AssertionError("the vectorized kernel ran at or below the kernel switch")


@pytest.mark.parametrize("rows,switch", [(1, None), (512, None), (32, 32), (8, None)])
def test_at_or_below_the_switch_the_call_is_the_catalog_op(monkeypatch, rows, switch):
    spec = dict(rope=True, rows=rows, base=141600, **({} if switch is None else {"row_kernel_min_rows": switch}))
    a, kw = args(spec), kwargs(spec)
    monkeypatch.setattr(mod, "_preattn_prep_rows_vec_kernel", _Forbidden())
    out, gate = op(*a, **kw)
    ref_out, ref_gate = preattn_prep(*a, **kw)
    assert torch.equal(bits(out), bits(ref_out)) and torch.equal(bits(gate), bits(ref_gate))


def test_the_catalog_preconditions_are_kept():
    spec = dict(rope=True, rows=1024, base=0)
    qkv, cos_sin, pos, *rest = args(spec)
    with pytest.raises(ValueError, match="one position per row"):
        op(qkv, cos_sin, pos[:-1], *rest)
    with pytest.raises(ValueError, match="position_ids without a cos/sin table"):
        op(qkv, None, pos, *rest)
    with pytest.raises(ValueError, match="projection with unit last stride"):
        op(qkv.float(), cos_sin, pos, *rest)


class _Recorder:
    """Records the grid and launch options of the vectorized kernel instead of launching it."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.launches.append((grid, kw["BLOCK"], kw["num_warps"]))
        return launch


def test_the_bands_name_each_launch(monkeypatch):
    assert mod.band_for(33) == (16, 2) and mod.band_for(512) == (16, 2)
    assert mod.band_for(513) == (32, 4) and mod.band_for(8000) == (32, 4) and mod.band_for(1) == (16, 2)
    rec = _Recorder()
    monkeypatch.setattr(mod, "_preattn_prep_rows_vec_kernel", rec)
    for rows, switch in ((192, 32), (512, 32), (513, 32), (8000, None)):
        spec = dict(rope=True, rows=rows, base=141600, **({} if switch is None else {"row_kernel_min_rows": switch}))
        op(*args(spec), **kwargs(spec))
    assert rec.launches == [((12, 144), 16, 2), ((32, 144), 16, 2), ((17, 144), 32, 4), ((250, 144), 32, 4)]


class _KwRecorder:
    def __init__(self):
        self.kw = []

    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.kw.append(kw)
        return launch


def test_gate_in_place_launches_without_the_gate_copy_and_allocates_no_gate(monkeypatch):
    rec = _KwRecorder()
    monkeypatch.setattr(mod, "_preattn_prep_rows_vec_kernel", rec)
    spec = dict(rope=True, rows=8000, base=141600)
    a = args(spec)
    _, gate = op(*a, gate_inplace=True)
    _, gate_copy = op(*a)
    assert rec.kw[0].get("WRITE_GATE") is False and "WRITE_GATE" not in rec.kw[1]
    assert_gate_in_place(gate, a[0])
    assert gate_copy.is_contiguous() and gate_copy.shape == (8000, H * D)
