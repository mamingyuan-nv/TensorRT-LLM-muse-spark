# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry global_decode_splitkv.

Every cell of ``GlobalDecodeSplitKV.CELLS`` -- one batch size per class of the split table,
uniform and varied KV lengths up to the workload's 141,632 -- runs the op on a paged FP8
pool in the KV cache manager V2's layout and gates it against the entry's ``reference``
(fp64 softmax attention over the same e4m3 cache and queries): relative L2 at most 3 %
over the batch and 6 % for any request. The kernel's error at these cells was measured at
0.83-1.48 % (worst request 1.79 %; queries of RMS 2.5 per head, the fp8-P scale on); 3 % is
about twice the worst, and a wrong page, split or reduction lands far outside. An unscaled P
does not (1.17-3.31 %, worst request 3.89 %: inside the band on 11 of 12 cells), so the scale is
gated on its own: on every cell the shipped scale's error
is at most 0.8 x the same plan's error with ``p_log2_scale = 0`` (measured 0.45-0.74 x).

Also, on representative cells:

* the copied kernel built with ``p_log2_scale = 0`` is bitwise the image's flashinfer kernel
  (``BatchDecodePagedCuteDSLWrapper``) on the same inputs, splits and reduction: the copy
  changed nothing but the scale;
* repeated calls are bitwise equal (the table's reductions are deterministic);
* fault-injection builds of the kernel (a copy of its source with a clock spin inserted, compiled
  like the shipped one) change no output bit: the TMA VO warp held back between its page-table
  barrier and its read of the tile's page indices (the race the 5-slot page-table ring closes:
  the image's 4-slot build fails this), and either split of the two-split atomic plan held back
  before its store (the two BF16 adds into the zeroed output commute);
* an atomic plan of other than two splits is refused (its sum would depend on the order);
* the split table is the one this target ships (``SPLITS_BY_BATCH``);
* a plan aliases the lengths and pages it was built on (a CUDA graph reads each replay's).
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import sys
import tempfile
import zlib
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    global_decode_splitkv as module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._gqa_decode_paged import (  # noqa: E501
    gqa_decode_paged as kernel_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.decode_append_q8 import (  # noqa: E501
    decode_append_q8,
)

op = module.global_decode_splitkv

__extra_import_path__ = ["../../../../..", "."]
from _decode_cases import (  # noqa: E402
    FP8,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    LONG,
    PAGE,
    pool,
    qkv_rows,
    rel_l2,
    views,
)
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "global_decode_splitkv requires a CUDA device"

SM_SCALE = HEAD_DIM**-0.5
_POOLS: dict = {}


def lengths_of(batch: int, uniform: bool, seed: int):
    if uniform:
        return [LONG] * batch
    g = torch.Generator().manual_seed(seed)
    return [int(n) for n in torch.randint(1, LONG + 1, (batch,), generator=g)]


def step(batch: int, uniform: bool, seed: int):
    """A decode step after its append: (halves, block offsets, lengths, e4m3 queries)."""
    key = (batch, uniform)
    if key not in _POOLS:
        _POOLS.clear()  # one pool at a time: the largest is 9.3 GB
        lengths = lengths_of(batch, uniform, seed)
        halves, block_offsets, kv_lens = pool(batch, lengths, seed)
        q = torch.empty(batch, HEADS, HEAD_DIM, dtype=FP8, device="cuda")
        decode_append_q8(
            qkv_rows(batch, 2.5, seed + 1),
            halves,
            block_offsets,
            kv_lens,
            q,
            None,
            None,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            PAGE,
            False,
            False,
        )
        _POOLS[key] = (halves, block_offsets, kv_lens, q)
    return _POOLS[key]


def run(plan, q, halves, kv_offset=1):
    k_view, v_view = views(halves, kv_offset)
    out = torch.zeros(plan.batch, HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    return op(plan, q, k_view, v_view, out, SM_SCALE, 1.0, True)


def plan_for(batch, block_offsets, kv_lens, p_log2_scale=module.P_LOG2_SCALE):
    splits, reduction = module.splits_for(batch, KV_HEADS)
    return module.make_plan(
        block_offsets, kv_lens, batch, splits, reduction, HEADS, KV_HEADS, HEAD_DIM, PAGE,
        p_log2_scale,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    batch, uniform = cell.spec["batch"], cell.spec["uniform"]
    halves, block_offsets, kv_lens, q = step(batch, uniform, zlib.crc32(cell.why.encode()))
    plan = plan_for(batch, block_offsets, kv_lens)
    out = run(plan, q, halves)
    k_view, v_view = views(halves)
    ref = op.reference(plan, q, k_view, v_view, out, SM_SCALE, 1.0, True)
    total = rel_l2(out, ref)
    worst = max(rel_l2(out[b], ref[b]) for b in range(batch))
    print(f"{cell.why}: rel-L2 vs fp64 {total:.4%} (worst request {worst:.4%})")
    assert total <= 0.03 and worst <= 0.06, (total, worst)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_the_fp8_p_scale_is_in_effect(cell):
    """The shipped P scale lowers the error vs the fp64 reference to at most 0.8 x the error of
    the same plan built with ``p_log2_scale = 0`` (the band of ``test_cell`` alone admits an
    unscaled P on 11 of its 12 cells)."""
    assert module.P_LOG2_SCALE != 0.0
    batch, uniform = cell.spec["batch"], cell.spec["uniform"]
    halves, block_offsets, kv_lens, q = step(batch, uniform, zlib.crc32(cell.why.encode()))
    scaled = run(plan_for(batch, block_offsets, kv_lens), q, halves)
    unscaled = run(plan_for(batch, block_offsets, kv_lens, 0.0), q, halves)
    k_view, v_view = views(halves)
    ref = op.reference(plan_for(batch, block_offsets, kv_lens), q, k_view, v_view, scaled, SM_SCALE, 1.0, True)
    ours, without = rel_l2(scaled, ref), rel_l2(unscaled, ref)
    print(f"{cell.why}: rel-L2 vs fp64 {ours:.4%} with the P scale, {without:.4%} without")
    assert ours <= 0.8 * without, (ours, without)


@pytest.mark.parametrize("batch", (32, 16, 24))
def test_unscaled_copy_is_bitwise_the_flashinfer_kernel(batch):
    """``p_log2_scale = 0`` compiles the image's expression: bit for bit flashinfer's kernel
    through its own wrapper, with the same splits and reduction (atomic, kernel, none).

    The image's kernel keeps the 4-slot page-table race this copy fixes, so its side of the
    comparison is wrong on a small fraction of calls (the 4-slot build mismatched its own first
    call on 33 of 46,080 stress calls): a failure here while this file's repeated-call and
    lagging-V-warp tests pass points at the image's side."""
    from flashinfer.cute_dsl.attention.wrappers.batch_decode import BatchDecodePagedCuteDSLWrapper

    import flashinfer.cute_dsl.attention.gqa_decode_paged as image_kernel

    if hasattr(image_kernel, "_DEP8_P_LOG2_SCALE"):
        # A v2 run mounts the image's flashinfer only: a patched kernel here is a provenance error.
        pytest.fail("flashinfer's gqa_decode_paged.py is not the image's here (a patched copy is mounted)")
    halves, block_offsets, kv_lens, q = step(batch, False, 11)
    plan = plan_for(batch, block_offsets, kv_lens, 0.0)
    ours = run(plan, q, halves)
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    wrapper = BatchDecodePagedCuteDSLWrapper(workspace, use_cuda_graph=True)
    indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * block_offsets.stride(0)
    wrapper.plan(
        indptr,
        block_offsets.reshape(-1),
        kv_lens,
        HEADS,
        KV_HEADS,
        HEAD_DIM,
        PAGE,
        q_data_type=FP8,
        kv_data_type=FP8,
        o_data_type=torch.bfloat16,
        kv_splits=plan.splits,
        reduction=plan.reduction,
        max_kv_len=1 << 20,
    )
    k_view, v_view = views(halves)
    theirs = torch.zeros(batch, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    wrapper.run(q, k_view, v_view, out=theirs, sm_scale=SM_SCALE, o_scale=1.0, enable_pdl=True)
    assert torch.equal(ours.view(torch.int16), theirs.reshape(batch, -1).view(torch.int16)), (
        f"{int((ours.view(torch.int16) != theirs.reshape(batch, -1).view(torch.int16)).sum())} differ"
    )


@pytest.mark.parametrize("batch", (32, 16, 24, 1))
def test_repeated_calls_are_bitwise_equal(batch):
    halves, block_offsets, kv_lens, q = step(batch, False, 12)
    plan = plan_for(batch, block_offsets, kv_lens)
    first = run(plan, q, halves)
    for _ in range(3):
        assert torch.equal(run(plan, q, halves).view(torch.int16), first.view(torch.int16))


#: Fault injection: clock cycles a held-back warp spins (~8 us on VR), far longer than a
#: page-index ``cp.async`` takes to land or the other split takes to store.
SPIN_CYCLES = 1 << 14
#: The TMA VO warp's page-table barrier and its read of the tile's page indices.
V_READ = (
    "                    tma_order_k_nbar.arrive_and_wait()\n"
    "                    rPT = sPT[None, pt_index].load().reshape((pages_k, tiles_sk))\n"
)
#: The TMA VO warp's wait for the corrected O and its store (atomic: the add) to the output.
O_STORE = (
    "            sO_final_nbar.arrive_and_wait()\n"
    "            cute.copy(tma_atom_o, sO_tma, gO_tma)\n"
)


def _spin(indent: int) -> str:
    pad = " " * indent
    return (
        f"{pad}_spin_t0 = cute.arch.clock64()\n{pad}_spin_t = _spin_t0\n"
        f"{pad}while _spin_t - _spin_t0 < {SPIN_CYCLES}:\n{pad}    _spin_t = cute.arch.clock64()\n"
    )


@functools.lru_cache(maxsize=None)
def _held_back(where: str):
    """The kernel class from a copy of the shipped kernel's source with a clock spin inserted:
    ``"v_read"`` in the TMA VO warp between its page-table barrier and its read of the page
    indices; ``"store0"`` / ``"store1"`` before split 0's / 1's output store."""
    lines = O_STORE.splitlines(keepends=True)
    anchor, edit = {
        "v_read": (V_READ, V_READ.splitlines(keepends=True)[0] + _spin(20) + V_READ.splitlines(keepends=True)[1]),
        "store0": (O_STORE, lines[0] + "            if kv_split_idx == 0:\n" + _spin(16) + lines[1]),
        "store1": (O_STORE, lines[0] + "            if kv_split_idx == 1:\n" + _spin(16) + lines[1]),
    }[where]
    source = Path(kernel_module.__file__).read_text()
    assert source.count(anchor) == 1, f"the kernel's {where!r} anchor is not in its source exactly once"
    name = f"_dep8_gqa_decode_paged_held_back_{where}"
    path = Path(tempfile.mkdtemp(prefix="dep8_kernel_variant_")) / f"{name}.py"
    path.write_text(source.replace(anchor, edit))
    spec = importlib.util.spec_from_file_location(name, path)
    variant = importlib.util.module_from_spec(spec)
    sys.modules[name] = variant
    spec.loader.exec_module(variant)
    return variant.GroupedQueryAttentionDecodePaged


def _with_kernel(plan, kernel_class, monkeypatch):
    """``plan`` with its kernel compiled from ``kernel_class`` as ``compiled_kernel`` compiles it."""
    with monkeypatch.context() as patch:
        patch.setattr(kernel_module, "GroupedQueryAttentionDecodePaged", kernel_class)
        kernel = module.compiled_kernel.__wrapped__(
            plan.page, plan.heads, plan.kv_heads, plan.head_dim, plan.reduction, plan.p_log2_scale
        )
    return dataclasses.replace(plan, kernel=kernel)


def _bitwise(got, expected) -> str:
    differ = int((got.view(torch.int16) != expected.view(torch.int16)).sum())
    return f"{differ} of {got.numel()} elements differ, max |diff| {float((got.float() - expected.float()).abs().max())}"


@pytest.mark.parametrize("batch", (32, 16, 24))
def test_a_lagging_v_warp_reads_its_own_tiles_pages(batch, monkeypatch):
    """The TMA VO warp held back after its page-table barrier, before it reads the tile's page
    indices, while the TMA QK warp runs ahead: no output bit changes (atomic, kernel and no
    reduction). The image's 4-slot page-table ring fails this: the QK warp's next copy lands in
    the slot first and V is read from another tile's pages."""
    halves, block_offsets, kv_lens, q = step(batch, False, 12)
    plan = plan_for(batch, block_offsets, kv_lens)
    expected = run(plan, q, halves)
    got = run(_with_kernel(plan, _held_back("v_read"), monkeypatch), q, halves)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), _bitwise(got, expected)


def test_the_two_atomic_adds_commute(monkeypatch):
    """B=32's plan (two splits, atomic): split 0 held back before its store, then split 1, so
    the other split's BF16 partial reaches the zeroed output first each time: the same bits."""
    halves, block_offsets, kv_lens, q = step(32, False, 12)
    plan = plan_for(32, block_offsets, kv_lens)
    assert (plan.splits, plan.reduction) == (2, "atomic")
    expected = run(plan, q, halves)
    for where in ("store0", "store1"):
        got = run(_with_kernel(plan, _held_back(where), monkeypatch), q, halves)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), (where, _bitwise(got, expected))


def test_an_atomic_plan_has_two_splits():
    halves, block_offsets, kv_lens, q = step(6, False, 13)
    for splits in (3, 4):
        with pytest.raises(ValueError, match=f"{splits} split"):
            module.make_plan(block_offsets, kv_lens, 6, splits, "atomic", HEADS, KV_HEADS, HEAD_DIM, PAGE)


def test_the_split_table_is_the_measured_one():
    assert module.splits_for(32, 16) == (2, "atomic")
    assert module.splits_for(1, 16) == (12, "kernel")
    assert module.splits_for(24, 16) == (1, "none")
    assert all(module.splits_for(b, 16) is None for b in (2, 3, 4, 5, 10, 11))
    assert all(
        module.splits_for(b, 16)[1] != "atomic" or module.splits_for(b, 16)[0] == 2
        for b in range(1, 33)
        if module.splits_for(b, 16) is not None
    )
    assert module.splits_for(64, 16) == (2, "atomic")  # out of table: two splits past 212 SMs
    assert module.splits_for(8, 4) == (1, "none")


def test_a_plan_aliases_its_lengths_and_pages():
    halves, block_offsets, kv_lens, q = step(6, False, 13)
    plan = plan_for(6, block_offsets, kv_lens)
    assert plan.seq_lens.data_ptr() == kv_lens.data_ptr()
    assert plan.page_table.data_ptr() == block_offsets.data_ptr()
    with pytest.raises(ValueError, match="alias int32"):
        module.make_plan(
            block_offsets.long(), kv_lens, 6, 2, "atomic", HEADS, KV_HEADS, HEAD_DIM, PAGE
        )


def test_guard_refuses_a_plan_for_another_batch():
    halves, block_offsets, kv_lens, q = step(6, False, 13)
    plan = plan_for(6, block_offsets, kv_lens)
    k_view, v_view = views(halves)
    out = torch.zeros(5, HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="a plan for 6 requests"):
        op.is_valid(plan, q[:5], k_view, v_view, out, SM_SCALE, 1.0, True)
