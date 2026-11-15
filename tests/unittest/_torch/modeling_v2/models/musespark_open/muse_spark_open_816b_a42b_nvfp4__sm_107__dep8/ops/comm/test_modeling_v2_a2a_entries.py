# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-GPU tests of the dep8 all-to-all entries: the JIT library, the launch envelope, the references.

The entries are collectives: their cells run on four or eight ranks with a real one-sided
workspace, in the multi-rank matrix beside this file (``_a2a_op_matrix.py``, started by the lab
with one MPI rank per GPU; CI has no MNNVL group). What one GPU can prove is proven here:

* the library builds for the device (sm_103a or sm_107a) and binds: ABI version, argument struct sizes, the
  layout report (256 tokens per rank, 64 ranks, 8 KB LL rows; the LL dispatch + pull combine sync region of
  17,301,504 B at eight ranks);
* every launch refuses arguments outside its envelope before launching (no memory is touched);
* the references: the dispatch's receive layout in token order with the targets de-duplicated per
  token and the empty slots' ids sanitized, on a worked example; the combine's stock FP32 tree,
  which differs from a sequential sum, rounded once;
* ``is_valid`` refuses the inputs the kernels would answer wrongly;
* the declarations: ``ARCHS`` and the cell lists the matrix drives (``CELLS``).
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_decode import (  # noqa: E501
    transport,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm import (  # noqa: E501
    a2a_ctx_combine as ctx_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm import (  # noqa: E501
    a2a_v2_combine as combine_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm import (  # noqa: E501
    a2a_v2_dispatch as dispatch_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
    library,
)

a2a_v2_dispatch = dispatch_module.a2a_v2_dispatch
a2a_v2_combine = combine_module.a2a_v2_combine
a2a_ctx_combine = ctx_module.a2a_ctx_combine

assert torch.cuda.is_available(), "the dep8 all-to-all entries require a CUDA device"

#: The cell vocabulary the multi-rank matrix understands (``_a2a_op_matrix.py``).
_TOKENS = {1, 32, 128, "uneven", 129, 1792, 8000, 8192, "uneven_ctx"}
_ROUTINGS = {"uniform", "one_rank"}


@pytest.mark.parametrize("entry", [a2a_v2_dispatch, a2a_v2_combine, a2a_ctx_combine], ids=lambda e: type(e).__name__)
def test_declarations(entry):
    assert entry.ARCHS == frozenset({Arch.SM_103, Arch.SM_107})
    whys = [cell.why for cell in entry.CELLS]
    assert len(whys) == len(set(whys))


@pytest.mark.parametrize(
    "cell", a2a_v2_dispatch.CELLS + a2a_v2_combine.CELLS + a2a_ctx_combine.CELLS, ids=lambda c: c.why
)
def test_every_cell_is_one_the_matrix_drives(cell):
    """The cells run in ``_a2a_op_matrix.py`` (four or eight ranks); here: each names a shape it knows."""
    assert cell.spec["tokens"] in _TOKENS and cell.spec["routing"] in _ROUTINGS


def test_the_library_builds_and_binds():
    v2 = library.a2a_v2()
    assert v2 is library.a2a_v2(), "built once per process"
    assert (v2.max_tokens, v2.max_ep, v2.ll_row_bytes, v2.llc_row_bytes) == (256, 64, 8192, 16384)
    assert transport.sync_bytes(v2, 8) == 17_301_504
    assert len(v2.digest) == 12 and v2.digest in v2.path
    ctx = library.a2a_ctx()
    assert ctx.max_ep == 64 and ctx.digest in ctx.path and ctx.path != v2.path


def test_the_context_combine_launch_refuses_outside_its_envelope():
    ws, _, _, _ = _buffers()
    out = torch.zeros((4, 4096), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        a2a_ctx_combine(ws, 0, 0, 64, 128, 1024, out, 0, 8, 4, 200, 4100, 1 << 20, True)
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        a2a_ctx_combine(ws, 0, 0, 64, 128, 1024, None, 0, 8, 4, 200, 4096, 1 << 20, True)
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        a2a_ctx_combine(ws, 0, 0, 64, 128, 1024, out, 0, 65, 4, 200, 4096, 1 << 20, True)


def _buffers(ep=8, rows=4, width=2352):
    ws = torch.zeros((ep, 1 << 20), dtype=torch.uint8, device="cuda")
    sync = torch.zeros((ep, 1 << 16), dtype=torch.uint8, device="cuda")
    ids = torch.zeros((rows, 8), dtype=torch.int32, device="cuda")
    x = torch.zeros((rows, 2048), dtype=torch.uint8, device="cuda")
    return ws, sync, ids, x


@pytest.mark.parametrize(
    "ep, rmax, rows",
    [(8, 257, 4), (65, 32, 4), (8, 4, 5), (8, 0, 0)],
    ids=["rmax-above-256", "ep-above-64", "more-rows-than-rmax", "empty-round"],
)
def test_the_dispatch_launch_refuses_outside_its_envelope(ep, rmax, rows):
    ws, sync, ids, x = _buffers(ep=min(ep, 8), rows=rows)
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        a2a_v2_dispatch(ids, [x, ids], ws, sync, [0, 1 << 16], 0, 1024, 0, ep, 256, rmax, 1, -1, 1 << 20)


def test_the_dispatch_launch_refuses_rows_an_ll_word_cannot_carry():
    ws, sync, ids, _ = _buffers()
    wide = torch.zeros((4, 8192), dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match=r"rc=-5"):
        a2a_v2_dispatch(ids, [wide, ids], ws, sync, [0, 1 << 18], 0, 1024, 0, 8, 256, 4, 1, -1, 1 << 20)
    odd = torch.zeros((4, 24), dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match=r"rc=-3"):
        a2a_v2_dispatch(ids, [odd, ids], ws, sync, [0, 1 << 18], 0, 1024, 0, 8, 256, 4, 1, -1, 1 << 20)


def test_the_combine_launch_refuses_outside_its_envelope():
    ws, sync, _, _ = _buffers()
    out = torch.zeros((4, 4096), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        a2a_v2_combine(ws, sync, 0, 0, 1024, out, 0, 8, 4, 257, 4096, 4, 1 << 20)
    with pytest.raises(RuntimeError, match=r"rc=-3"):
        a2a_v2_combine(ws, sync, 0, 0, 1024, out, 0, 8, 4, 32, 4096, 3, 1 << 20)


# --------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------


def test_the_dispatch_reference_on_a_worked_example():
    """EP 4, 16 experts (4 per rank). Rank 0 sends token 0 to experts {0, 1, 5, 15, ...} -> ranks
    0, 1, 3 (repeats -1); rank 1's two tokens both reach rank 1, slots 0 and 1 in token order."""
    ep, experts = 4, 16
    s0 = torch.tensor([[0, 1, 5, 15, 2, 3, 4, 6]], dtype=torch.int32)
    s1 = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11], [4, 12, 13, 14, 15, 0, 1, 2]], dtype=torch.int32)
    s2 = torch.zeros((0, 8), dtype=torch.int32)
    s3 = torch.tensor([[12, 13, 14, 15, 0, 1, 2, 3]], dtype=torch.int32)
    slots = [s0, s1, s2, s3]
    payloads = [[torch.full((s.shape[0], 16), 10 * r + 1, dtype=torch.uint8) + torch.arange(s.shape[0], dtype=torch.uint8)[:, None], s]
                for r, s in enumerate(slots)]
    ref = a2a_v2_dispatch.reference(slots, payloads, ep, experts, 2, 1, -1)
    assert ref["topk_target"][0].tolist() == [[0, -1, 1, 3, -1, -1, -1, -1]]
    assert ref["topk_send"][0].tolist() == [[0, -1, 0, 0, -1, -1, -1, -1]]
    assert ref["topk_target"][1].tolist() == [[1, -1, -1, -1, 2, -1, -1, -1], [1, 3, -1, -1, -1, 0, -1, -1]]
    assert ref["topk_send"][1].tolist() == [[0, -1, -1, -1, 0, -1, -1, -1], [1, 0, -1, -1, -1, 0, -1, -1]]
    # receiving rank 1: rank 0's token 0 in slot 0; rank 1's tokens 0, 1 in slots 0, 1; nothing from 2, 3
    assert ref["valid"][1].tolist() == [[True, False], [True, True], [False, False], [False, False]]
    assert ref["recv"][1][0][1, 1].tolist() == [12] * 16
    assert ref["recv"][1][1][3, 0].tolist() == [-1] * 8, "an empty slot's ids are sanitized"
    assert ref["recv"][3][1][1, 0].tolist() == s1[1].tolist()


def test_the_combine_reference_is_the_stock_tree_rounded_once():
    """Four contributions 2^24, 1, 1, -2^24 from ranks 0..3: the stock tree gives (2^24 + 1) + (1 - 2^24)
    = 2^24 + (1 - 2^24) = 1 in FP32, a sequential sum gives 0. The reference is the tree."""
    ep, rmax, hidden = 4, 1, 8
    regions = [torch.zeros((ep, rmax, hidden), dtype=torch.bfloat16) for _ in range(ep)]
    for rank, value in enumerate((2.0**24, 1.0, 1.0, -(2.0**24))):
        regions[rank][0, 0] = value
    target = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1]], dtype=torch.int32)
    send = torch.tensor([[0, 0, 0, 0, -1, -1, -1, -1]], dtype=torch.int32)
    out = a2a_v2_combine.reference(regions, target, send, 0)
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (1, hidden)
    assert out.float().tolist() == [[1.0] * hidden]
    sequential = torch.zeros(hidden)
    for rank in range(ep):
        sequential += regions[rank][0, 0].float()
    assert sequential.tolist() == [0.0] * hidden, "the example distinguishes the orders"
    ep = 2
    gen = torch.Generator().manual_seed(7)
    regions = [torch.randn((ep, 4, 64), generator=gen).to(torch.bfloat16) for _ in range(ep)]
    target = torch.tensor([[0, 1, 0, 1, 0, 1, 0, 1]] * 3, dtype=torch.int32)
    send = torch.tensor([[k % 4 for k in range(8)]] * 3, dtype=torch.int32)
    out = a2a_v2_combine.reference(regions, target, send, 1)
    exact = torch.stack([sum(regions[int(target[t, k])][1, int(send[t, k])].double() for k in range(8))
                         for t in range(3)])
    assert (out.double() - exact).abs().max() <= exact.abs().max() * 2.0**-8


# --------------------------------------------------------------------------
# is_valid
# --------------------------------------------------------------------------


def test_is_valid_refuses_what_the_dispatch_would_answer_wrongly():
    ws, sync, ids, x = _buffers()
    ok = dict(token_selected_slots=ids, payloads=[x, ids], workspace=ws, sync=torch.zeros((8, 18_000_000), dtype=torch.uint8, device="cuda"),
              payload_offsets=[0, 4 * 8 * 2048], topk_target_offset=0, topk_send_offset=1024, ep_rank=0, ep_size=8,
              num_experts=256, runtime_max_tokens_per_rank=4, expert_id_payload_index=1, invalid_token_expert_id=-1,
              timeout_cycles=1 << 20)
    a2a_v2_dispatch.is_valid(**ok)
    with pytest.raises(AssertionError, match="token_selected_slots itself"):
        a2a_v2_dispatch.is_valid(**dict(ok, payloads=[x, ids.clone()]))
    high = ids + 256
    with pytest.raises(AssertionError, match="outside 0..255"):
        a2a_v2_dispatch.is_valid(**dict(ok, token_selected_slots=high, payloads=[x, high]))
    with pytest.raises(AssertionError, match="past the"):
        a2a_v2_dispatch.is_valid(**dict(ok, payload_offsets=[0, (1 << 20) - 16]))
    with pytest.raises(AssertionError, match="sync region"):
        a2a_v2_dispatch.is_valid(**dict(ok, sync=sync))
    strided = torch.zeros((4, 4096), dtype=torch.uint8, device="cuda")[:, ::2]
    with pytest.raises(AssertionError, match="contiguous"):
        a2a_v2_dispatch.is_valid(**dict(ok, payloads=[strided, ids]))


def test_is_valid_refuses_what_the_combine_would_answer_wrongly():
    _, sync, _, _ = _buffers()
    out = torch.zeros((4, 4096), dtype=torch.bfloat16, device="cuda")
    ws = torch.zeros((8, 8 * 4 * 4096 * 2), dtype=torch.uint8, device="cuda")
    ok = dict(workspace=ws, sync=sync, combine_offset=0, topk_target_offset=0, topk_send_offset=1024, out=out,
              ep_rank=0, ep_size=8, local_num_tokens=4, runtime_max_tokens_per_rank=4, hidden=4096, split=4,
              timeout_cycles=1 << 20)
    a2a_v2_combine.is_valid(**ok)
    with pytest.raises(AssertionError, match="past the"):
        a2a_v2_combine.is_valid(**dict(ok, combine_offset=16))
    with pytest.raises(AssertionError, match="BF16"):
        a2a_v2_combine.is_valid(**dict(ok, out=out.float()))
    with pytest.raises(AssertionError, match="writes"):
        a2a_v2_combine.is_valid(**dict(ok, out=out[:3]))


def test_is_valid_refuses_what_the_context_combine_would_answer_wrongly():
    out = torch.zeros((4, 4096), dtype=torch.bfloat16, device="cuda")
    ws = torch.zeros((8, 8 * 200 * 4096 * 2), dtype=torch.uint8, device="cuda")
    ok = dict(workspace=ws, combine_offset=0, flag_val_offset=0, combine_flags_offset=64, topk_target_offset=128,
              topk_send_offset=1024, out=out, ep_rank=0, ep_size=8, local_num_tokens=4, runtime_max_tokens_per_rank=200,
              hidden=4096, timeout_cycles=1 << 20, pdl=True)
    a2a_ctx_combine.is_valid(**ok)
    with pytest.raises(AssertionError, match="past the"):
        a2a_ctx_combine.is_valid(**dict(ok, combine_offset=16))
    with pytest.raises(AssertionError, match="BF16"):
        a2a_ctx_combine.is_valid(**dict(ok, out=out.half()))
    with pytest.raises(AssertionError, match="round's maximum"):
        a2a_ctx_combine.is_valid(**dict(ok, local_num_tokens=201, out=torch.zeros((201, 4096), dtype=torch.bfloat16, device="cuda")))


def test_the_three_entries_share_one_combine_reference():
    gen = torch.Generator().manual_seed(3)
    regions = [torch.randn((2, 3, 16), generator=gen).to(torch.bfloat16) for _ in range(2)]
    target = torch.tensor([[0, 1, -1, -1, -1, -1, -1, -1]] * 3, dtype=torch.int32)
    send = torch.tensor([[0, 2, -1, -1, -1, -1, -1, -1], [1, 1, -1, -1, -1, -1, -1, -1], [2, 0, -1, -1, -1, -1, -1, -1]],
                        dtype=torch.int32)
    assert torch.equal(a2a_ctx_combine.reference(regions, target, send, 0), a2a_v2_combine.reference(regions, target, send, 0))
