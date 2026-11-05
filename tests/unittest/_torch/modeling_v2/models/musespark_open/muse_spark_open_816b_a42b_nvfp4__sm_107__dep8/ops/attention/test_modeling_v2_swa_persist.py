# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the dep8 entry swa_persist (``k_swaf``, one sliding-window decode layer per launch).

Every cell of ``SwaPersist.CELLS`` runs the op and its ``reference`` on copies of one pool:

* the K/V bytes appended at each request's slot ``L - 1`` are bitwise the reference's (the catalog
  ``preattn_prep``'s bytes cast as the attention op casts them), and nothing else in the pool changes;
* the e4m3 queries (the test build's debug output) are bitwise the reference's;
* the output vs the reference's float64 result before its BF16 rounding: rel-L2 within the band the
  kernel's roundings allow (``BAND``), pooled and for the worst request; every row is written and finite;
* the cross-CTA counters are all zero after the launch and the device launch counter moved by one.

Then what the cells alone do not show: no batch is refused (the host replay of the work split vs the
library's piece bound, and the study kernel's 8-piece table that refused the short-window cells); the
stale-counter hazard (a launch sequence through one shared workspace, refusal-prone batches between
served ones, equals fresh-workspace launches and leaves the counters zero after every launch; the lab job
shows the study kernel leaving a counter set and what a set counter does to the merge); NaN bytes
outside the window; determinism; a CUDA graph replayed with new projections and growing lengths; the
norm-gate epilogue bitwise to ``norm_gate_retiled``; the PDL wait (a delayed producer); the guard.
"""

from __future__ import annotations

import random
import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    swa_persist as swa_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._swa_persist import (  # noqa: E501
    library as swa_library,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.norm_gate_retiled import (  # noqa: E501
    norm_gate_retiled,
)

__extra_import_path__ = ["../../../../..", "."]
from _swa_cases import (  # noqa: E402
    EPS,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    PAGE,
    Q_SCALE,
    SM_SCALE,
    WINDOW,
    args,
    bits,
    errors,
    poison_tails,
    slot_bytes,
    step,
)
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "swa_persist requires a CUDA device"

op = swa_module.swa_persist

#: The output's band vs float64 on the same e4m3 Q/K/V: the attention leaves the kernel within f16 P
#: (2^-11) and f32 accumulation of exact, then four BF16 roundings (the attention as an FMHA stores it,
#: the normalized head, the sigmoid, the product), each at most 2^-8 relative: every element within
#: (1 + 2^-10) (1 + 2^-8)^4 - 1 of the exact value, so rel-L2 within it too. The kernel measured
#: 0.28-0.33 % in the study, the served S1 chain 0.41-0.98 %; the module test gates "not above S1".
BAND = (1 + 2.0**-10) * (1 + 2.0**-8) ** 4 - 1


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


def _fp64(s, cache_after):
    """The reference's float64 output on the pool after the append (its e4m3 Q from the catalog prep)."""
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep

    prepped, gate = preattn_prep(s.qkv, s.cos_sin, s.positions, HEADS, KV_HEADS, EPS, Q_SCALE, False)
    q8 = swa_module._e4m3(prepped[:, : HEADS * HEAD_DIM]).view(s.batch, HEADS, HEAD_DIM)
    attn = swa_module._fp64_window_attention(q8, cache_after, s.block_offsets, s.lens, WINDOW, SM_SCALE)
    return swa_module.fp64_norm_gate(attn, gate, EPS), q8


def _test_launch(s, cache, out, **kw):
    lib = swa_library.test_library()
    swa_library.launch(
        lib, s.qkv, s.cos_sin, s.positions, s.seq_lens, s.block_offsets, cache, out, s.ws, s.cnt, s.launches,
        s.batch, WINDOW, EPS, Q_SCALE, SM_SCALE, EPS, kw.pop("pdl", False), swa_module.grid_for(torch.cuda.current_device()),
        **kw,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    s = step(cell.spec["lens"], _seed(cell.why))
    cache_op, cache_ref = s.cache.clone(), s.cache.clone()
    out_op = s.out.clone()
    out_ref = torch.empty_like(s.out)
    before = s.launches.clone()
    op(*args(s, cache_op, out_op))
    op.reference(*args(s, cache_ref, out_ref))
    torch.cuda.synchronize()
    # appended bytes: bitwise, and nothing else moved
    assert torch.equal(slot_bytes(s, cache_op), slot_bytes(s, cache_ref))
    assert torch.equal(cache_op, cache_ref), "the kernel wrote the pool outside the appended slots"
    changed = int((cache_op != s.cache).any(dim=(1, 2, 3)).sum())
    assert changed <= 2 * s.batch
    # counters and launch count
    assert not bool(s.cnt.any()), "a cross-CTA counter was left set"
    assert int(s.launches.item()) == int(before.item()) + 1
    # every row written, finite, within the band of float64
    assert bool(torch.isfinite(out_op.float()).all()), "rows unwritten or not finite"
    exact, _ = _fp64(s, cache_ref)
    pooled, worst = errors(out_op, exact)
    pooled_ref, worst_ref = errors(out_ref, exact)
    print(f"[{cell.why}] rel-L2 vs fp64 pooled {pooled:.5f} worst {worst:.5f} (reference's BF16 rounding {pooled_ref:.5f})")
    assert pooled <= BAND and worst <= BAND, (pooled, worst, BAND)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_queries_and_the_test_build(cell):
    """The e4m3 queries bitwise the reference's (debug output of the test build); the test build's output
    bitwise the served build's (the served build only lacks the test-only branch)."""
    s = step(cell.spec["lens"], _seed(cell.why) + 7)
    cache_a, cache_b = s.cache.clone(), s.cache.clone()
    out_a, out_b = s.out.clone(), s.out.clone()
    op(*args(s, cache_a, out_a))
    q8 = torch.zeros(s.batch, HEADS, HEAD_DIM, dtype=torch.uint8, device="cuda")
    attn = torch.empty(s.batch, HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _test_launch(s, cache_b, out_b, dbg_q8=q8, dbg_attn=attn)
    torch.cuda.synchronize()
    _, q8_ref = _fp64(s, cache_b)
    assert torch.equal(q8, q8_ref), f"{int((q8 != q8_ref).sum())} e4m3 query bytes differ"
    assert torch.equal(bits(out_a), bits(out_b)) and torch.equal(cache_a, cache_b)
    assert bool(torch.isfinite(attn.float()).all())


# --------------------------------------------------------------------------
# No batch is refused (critic condition 1) and the counters never go stale (condition 2)
# --------------------------------------------------------------------------


def test_the_piece_table_holds_every_batch_the_launcher_takes():
    lib = swa_library.library()
    grid = swa_module.grid_for(torch.cuda.current_device())
    maxpages = swa_module.max_pages(WINDOW)
    assert lib.max_pieces >= lib.pieces_bound(64, maxpages, grid), "the table must hold the bound at the kernel's 64"
    assert lib.pieces_bound(swa_module.MAX_BATCH, maxpages, grid) <= lib.max_pieces
    rng = random.Random(5)
    worst = 0
    for _ in range(3000):
        batch = rng.randint(1, swa_module.MAX_BATCH)
        lens = [rng.choice((rng.randint(1, 64), rng.randint(1, 4000), rng.randint(1, 200000))) for _ in range(batch)]
        pieces = swa_module.pieces_per_cta(lens, WINDOW, grid)
        worst = max(worst, max(pieces))
        assert max(pieces) <= lib.pieces_bound(batch, maxpages, grid)
    print(f"most pieces on one CTA over 3,000 random batches: {worst} (bound at 32 requests "
          f"{lib.pieces_bound(swa_module.MAX_BATCH, maxpages, grid)}, table {lib.max_pieces})")


def test_the_study_kernel_refused_the_short_window_cells():
    """The cells marked as refused by the study kernel (8 pieces per CTA) are: the replay of the split says
    so, and the served shape is not."""
    grid = swa_module.grid_for(torch.cuda.current_device())
    for cell in op.CELLS:
        most = max(swa_module.pieces_per_cta(cell.spec["lens"], WINDOW, grid))
        print(f"[{cell.why}] most pieces on one CTA: {most}")
        if "refused" in cell.why:
            assert most > swa_module.STUDY_MAX_PIECES, cell.why
    served = max(swa_module.pieces_per_cta(op.CELLS[0].spec["lens"], WINDOW, grid))
    assert served <= swa_module.STUDY_MAX_PIECES


_SEQUENCE = (
    tuple(141616 + i for i in range(32)),
    tuple(100 if i == 7 else 141616 + i for i in range(32)),
    tuple((40, 77, 300, 1500)[i // 8] if i % 8 == 3 else 141616 + i for i in range(32)),
    tuple(range(1, 33)),
    tuple(141632 + 32 * (i % 3) - (i % 2) for i in range(32)),
    tuple(512 if i == 20 else 141616 + i for i in range(32)),
    (1,),
    tuple(141616 + i for i in range(32)),
)


def test_a_shared_workspace_never_goes_stale():
    """Launches through one workspace (as the 46 layers share it), refusal-prone batches between served
    ones: each output bitwise the same launch on a fresh workspace, the counters zero after each."""
    from types import SimpleNamespace

    ws = torch.zeros(swa_module.workspace_floats(swa_module.MAX_BATCH), dtype=torch.float32, device="cuda")
    cnt = torch.zeros(swa_module.MAX_BATCH * KV_HEADS, dtype=torch.int32, device="cuda")
    launches = torch.zeros(1, dtype=torch.int64, device="cuda")
    for i, lens in enumerate(_SEQUENCE):
        s = step(lens, 100 + i)
        shared = SimpleNamespace(**{**vars(s), "ws": ws, "cnt": cnt, "launches": launches})
        cache_a, cache_b = s.cache.clone(), s.cache.clone()
        out_a, out_b = s.out.clone(), s.out.clone()
        op(*args(shared, cache_a, out_a))
        torch.cuda.synchronize()
        assert not bool(cnt.any()), f"launch {i}: a counter was left set"
        op(*args(s, cache_b, out_b))
        torch.cuda.synchronize()
        assert torch.equal(bits(out_a), bits(out_b)), f"launch {i}: the shared workspace changed the output"
        assert bool(torch.isfinite(out_a.float()).all())
    assert int(launches.item()) == len(_SEQUENCE)


# --------------------------------------------------------------------------
# NaN tails, determinism, CUDA graph
# --------------------------------------------------------------------------


@pytest.mark.parametrize("cell", op.CELLS[:9], ids=[c.why for c in op.CELLS[:9]])
def test_nan_bytes_outside_the_window_do_not_reach_the_output(cell):
    s = step(cell.spec["lens"], _seed(cell.why) + 3)
    clean = s.out.clone()
    op(*args(s, s.cache.clone(), clean))
    poisoned_cache = s.cache.clone()
    poison_tails(s, poisoned_cache)
    poisoned = s.out.clone()
    op(*args(s, poisoned_cache, poisoned))
    torch.cuda.synchronize()
    assert bool(torch.isfinite(poisoned.float()).all())
    assert torch.equal(bits(poisoned), bits(clean))


def test_deterministic():
    s = step(op.CELLS[5].spec["lens"], 9)
    outs = []
    for _ in range(5):
        out = s.out.clone()
        cache = s.cache.clone()
        op(*args(s, cache, out))
        outs.append((bits(out).clone(), cache))
    torch.cuda.synchronize()
    for out, cache in outs[1:]:
        assert torch.equal(out, outs[0][0]) and torch.equal(cache, outs[0][1])


def test_cuda_graph_replays_equal_eager_with_growing_lengths():
    """Capture one launch; replay 12 times with a new projection and every length + 1 (pages crossed);
    each replay bitwise the eager launch on the same inputs."""
    base = tuple(141616 + i for i in range(31)) + (100,)
    s = step(base, 77, extra=16)
    out = s.out.clone()
    cache = s.cache.clone()
    op(*args(s, cache, out))  # eager first use (the smem attribute is set outside the capture)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph):
            op(*args(s, cache, out))
    torch.cuda.current_stream().wait_stream(stream)
    from _swa_cases import projection

    crossed = 0
    for r in range(12):
        s.seq_lens += 1
        s.positions.copy_(s.seq_lens - 1)
        s.lens = [n + 1 for n in s.lens]
        crossed += sum(1 for n in s.lens if (n - 1) % PAGE == 0)
        s.qkv.copy_(projection(s.batch, 500 + r))
        eager_cache = cache.clone()
        graph.replay()
        torch.cuda.synchronize()
        replayed = out.clone()
        eager = s.out.clone()
        op(*args(s, eager_cache, eager))
        torch.cuda.synchronize()
        assert torch.equal(bits(replayed), bits(eager)), f"replay {r}"
        assert torch.equal(cache, eager_cache), f"replay {r}: appended bytes"
        assert not bool(s.cnt.any())
    assert crossed >= 12


# --------------------------------------------------------------------------
# The epilogue, the PDL wait, the guard
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rows", (1, 32))
def test_norm_gate_epilogue_is_bitwise_norm_gate_retiled(rows):
    lib = swa_library.test_library()
    g = torch.Generator(device="cuda").manual_seed(5 + rows)
    x = torch.randn(rows, HEADS, HEAD_DIM, generator=g, device="cuda") * torch.pow(
        10.0, torch.empty(rows, HEADS, 1, device="cuda").uniform_(-3, 3, generator=g)
    )
    gate = torch.randn(rows, HEADS * HEAD_DIM, generator=g, device="cuda") * 8
    x[0, 0] = 0
    x[0, 1, 5] = float("nan")
    x[0, 2, 7] = float("inf")
    x[0, 3] = 1e-30
    gate[0, 64 * 4 : 64 * 5] = float("nan")
    gate[0, 64 * 5 : 64 * 6] = 100.0
    gate[0, 64 * 6 : 64 * 7] = -100.0
    x = x.reshape(rows, HEADS * HEAD_DIM).to(torch.bfloat16)
    gate = gate.to(torch.bfloat16)
    want = norm_gate_retiled(x, gate, EPS, HEADS)
    got = torch.empty_like(x)
    stream = torch.cuda.current_stream().cuda_stream
    import ctypes

    assert lib.lib.dep8_swaf_ng_test(x.data_ptr(), gate.data_ptr(), gate.stride(0), got.data_ptr(), rows, EPS, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    assert torch.equal(bits(got), bits(want)), f"{int((bits(got) != bits(want)).sum())} differ"


@pytest.mark.parametrize("spin_us", (50, 300))
def test_pdl_wait_covers_a_delayed_producer(spin_us):
    """A PDL predecessor that releases its dependents at entry and writes the projection only after a
    spin: the output equals the undelayed run (the kernel reads the projection after its wait). The
    no-wait control (test-only flag) must differ at 300 us: the launch really overlapped its producer."""
    import ctypes

    lib = swa_library.test_library()
    s = step(op.CELLS[0].spec["lens"], 31)
    real = s.qkv.clone()
    want = s.out.clone()
    _test_launch(s, s.cache.clone(), want)
    results = {}
    for nowait in (False, True):
        buf = torch.full_like(real, float("nan"))
        s.qkv = buf
        out = torch.empty_like(want)
        cache = s.cache.clone()  # before the producer: nothing may sit between it and the kernel in the stream
        torch.cuda.synchronize()
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert lib.lib.dep8_swaf_delay_copy(real.data_ptr(), buf.data_ptr(), real.numel() * 2 // 16, spin_us * 1000, stream) == 0
        _test_launch(s, cache, out, pdl=True, flags=swa_library.FLAGS | (8 if nowait else 0))
        torch.cuda.synchronize()
        results[nowait] = torch.equal(bits(out), bits(want))
    print(f"delayed producer {spin_us} us: with the wait equal={results[False]}, no-wait control equal={results[True]}")
    assert results[False]
    if spin_us >= 300:  # the control shows the kernel really ran as a PDL dependent (S7a dev task 2: differs at 50 and 300)
        assert not results[True], "the no-wait control equals the undelayed run: the launch did not overlap its producer"


def test_guard_refuses_what_the_kernel_would_answer_wrongly():
    s = step((141632, 100), 3)
    with pytest.raises(ValueError, match="all zero"):
        s.cnt[3] = 1
        op.is_valid(*args(s))
    s.cnt.zero_()
    with pytest.raises(ValueError, match="block-offset rows"):
        op.is_valid(*args(s)[:4], s.block_offsets[:, 0], *args(s)[5:])
    with pytest.raises(ValueError, match="RoPE table"):
        op.is_valid(s.qkv, s.cos_sin[:100], *args(s)[2:])
    with pytest.raises(ValueError, match="serves 1.."):
        op.is_valid(*args(s)[:10], 33, *args(s)[11:])
    with pytest.raises(ValueError, match="projection"):
        op.is_valid(s.qkv.float(), *args(s)[1:])
    op.is_valid(*args(s))
