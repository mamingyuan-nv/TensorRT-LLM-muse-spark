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
* the split table is the one this target ships (``SPLITS_BY_BATCH``);
* a plan aliases the lengths and pages it was built on (a CUDA graph reads each replay's).
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    global_decode_splitkv as module,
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
    through its own wrapper, with the same splits and reduction (atomic, kernel, none)."""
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
