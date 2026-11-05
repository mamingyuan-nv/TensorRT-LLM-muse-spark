# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry narrow_block_offsets.

Every cell of ``NarrowBlockOffsets.CELLS`` builds a pinned host page-index table the way the
KV cache manager V2 fills one (each row's blocks below its ``num_blocks`` mapped, sliding-window
rows BAD outside the window, everything past ``num_blocks`` BAD), runs the op with ``num_cols``
= the batch maximum of ``num_blocks``, and compares the whole device table, bit for bit (band
0), with ``reference`` (the native writes in torch) and with the native kernel itself
(``copy_batch_block_offsets_to_device``, the image's ``copyBatchBlockOffsetsToDeviceKernel``),
all three starting from the same destination contents: garbage (first use), or the table a
wide decode write left (a shrink). Rows past ``num_seqs`` must keep their contents in all
three. The guard refuses a mapped entry past ``num_cols`` and a destination of another layout.
"""

from __future__ import annotations

import random
import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.runtime.narrow_block_offsets import (  # noqa: E501
    BAD_PAGE_INDEX,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.runtime.narrow_block_offsets import (  # noqa: E501
    narrow_block_offsets as op,
)
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "narrow_block_offsets requires a CUDA device"

TOKENS_PER_BLOCK = 32
POOLS = 2  # the sliding-window pool (0) and the full-attention pool (1)
HOST_ROWS = 64
#: Per-pool page-index scale and V offset (the manager's index_scales / kv_offset: a K and a V
#: half page per block, the V halves at an offset).
SCALES = (2, 4)
OFFSETS = (1, 3)


def max_blocks_per_seq(max_seq_len: int) -> int:
    """The manager's row width: ceil((max_seq_len + 1 generation token) / tokens_per_block),
    padded to a multiple of 4 (147,456 -> 4,612; 1,048,576 -> 32,772)."""
    width = -(-(max_seq_len + 1) // TOKENS_PER_BLOCK)
    return -(-width // 4) * 4


def host_table(kv, width, seed, swa_window_blocks=None, shuffle=False):
    """A pinned host table and pinned copy index for requests of KV lengths ``kv``.

    Unused host rows hold pages of other requests past their own blocks (BAD is only what a
    copied row has past its ``num_blocks``), so a wrong copy index shows.
    """
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    host = torch.randint(0, 1 << 20, (POOLS, HOST_ROWS, 2, width), generator=gen, dtype=torch.int32)
    rows = list(range(HOST_ROWS))
    if shuffle:
        rng.shuffle(rows)
    rows = rows[: len(kv)]
    num_blocks = []
    for row, tokens in zip(rows, kv):
        blocks = min(-(-tokens // TOKENS_PER_BLOCK), width)
        num_blocks.append(blocks)
        host[:, row, :, blocks:] = BAD_PAGE_INDEX
        if swa_window_blocks is not None and blocks > swa_window_blocks + 1:
            # The sliding-window pool keeps a sink block and the window; the rest is BAD.
            host[0, row, :, 1 : blocks - swa_window_blocks] = BAD_PAGE_INDEX
    copy_index = torch.tensor(rows, dtype=torch.int32).pin_memory()
    return host.pin_memory(), copy_index, max(num_blocks)


def per_pool(values):
    return torch.tensor(values, dtype=torch.int32).pin_memory()


def device_table(rows, width, seed):
    gen = torch.Generator().manual_seed(seed)
    garbage = torch.randint(-(2**31), 2**31 - 1, (POOLS, rows, 2, width), generator=gen, dtype=torch.int32)
    return garbage.cuda()


def native(host, dst, copy_index, scales, offsets):
    copy_batch_block_offsets_to_device(
        host, dst, copy_index, scales, offsets, torch.cuda.current_stream().cuda_stream
    )
    return dst


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):
    certifying(op)
    spec = cell.spec
    kv = spec["kv"]
    width = max_blocks_per_seq(spec["max_seq_len"])
    seed = zlib.crc32(cell.why.encode())
    scales, offsets = per_pool(SCALES), per_pool(OFFSETS)
    rows = 40 if len(kv) <= 32 else len(kv) + 8  # the device table has rows past num_seqs
    start = device_table(rows, width, seed + 1)
    if spec["before"] == "decode":
        # The table a wide decode step (32 requests at 141.6k) left: the native copy's bytes.
        wide_kv = [141632 + 32 * i for i in range(32)]
        wide_host, wide_index, _ = host_table(wide_kv, width, seed + 2)
        native(wide_host, start, wide_index, scales, offsets)
        torch.cuda.synchronize()
        assert bool((start[:, :32, :, 4400:4457] != 0).any()), "the wide write left no columns"
    host, copy_index, num_cols = host_table(
        kv,
        width,
        seed,
        swa_window_blocks=spec.get("swa_window_blocks"),
        shuffle=spec.get("shuffle", False),
    )
    n = len(kv)
    got = op(host, start.clone(), copy_index, scales, offsets, n, num_cols)
    want = op.reference(host, start.clone(), copy_index, scales, offsets, n, num_cols)
    cpp = native(host, start.clone(), copy_index, scales, offsets)
    torch.cuda.synchronize()
    assert torch.equal(got, want), "differs from the reference"
    assert torch.equal(got, cpp), "differs from the native kernel"
    assert torch.equal(got[:, n:], start[:, n:]), "a row past num_seqs was written"
    if num_cols < width:
        assert bool((got[:, :n, :, num_cols:] == 0).all())


def test_zero_rows_launch_nothing():
    width = max_blocks_per_seq(147456)
    host, copy_index, _ = host_table([1600], width, 5)
    start = device_table(8, width, 6)
    got = op(host, start.clone(), copy_index[:0], per_pool(SCALES), per_pool(OFFSETS), 0, 0)
    torch.cuda.synchronize()
    assert torch.equal(got, start)


def test_guard_refuses_a_mapped_entry_past_num_cols_and_other_layouts():
    width = max_blocks_per_seq(147456)
    host, copy_index, num_cols = host_table([141632, 1600], width, 9)
    dst = device_table(4, width, 10)
    scales, offsets = per_pool(SCALES), per_pool(OFFSETS)
    op.is_valid(host, dst, copy_index, scales, offsets, 2, num_cols)
    with pytest.raises(ValueError, match="maps a block at or past column"):
        op.is_valid(host, dst, copy_index, scales, offsets, 2, num_cols - 1)
    with pytest.raises(ValueError, match="one width"):
        op.is_valid(host, dst[:, :, :, :-4].contiguous(), copy_index, scales, offsets, 2, num_cols)
    with pytest.raises(ValueError, match="one width"):
        op.is_valid(host, dst[:, :, :1].contiguous(), copy_index, scales, offsets, 2, num_cols)
    with pytest.raises(ValueError, match="one width"):
        op.is_valid(host, dst.transpose(0, 1), copy_index, scales, offsets, 2, num_cols)
    with pytest.raises(ValueError, match="rows for a"):
        op.is_valid(host, dst, copy_index, scales, offsets, 5, num_cols)
    with pytest.raises(ValueError, match="columns of"):
        op.is_valid(host, dst, copy_index, scales, offsets, 2, width + 1)
