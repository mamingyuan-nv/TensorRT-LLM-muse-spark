# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV cache manager V2's block-offset copy, reading only the block columns in use.

``KVCacheManagerV2.copy_batch_block_offsets`` ends in ``copyBatchBlockOffsetsToDeviceKernel``
(``kvCacheManagerV2Utils.cu``), which reads every source row's whole ``max_blocks_per_seq``
width of K page indices from the pinned host table, one CTA per (pool, sequence), and
writes ``K = 0 if BAD else scale * page`` and ``V = 0 if BAD else scale * page + kv_offset``
(int32) into the device rows ``[0, num_seqs)``. A row's host entries at or past its cache's
``num_blocks`` are ``BAD_PAGE_INDEX`` (the base-page-index buffer is filled with it past the
allocated blocks, and a lock release resets released ordinals), so the native copy writes
zeros there.

This op reads only the first ``num_cols`` columns of each copied host row, zero-copy from the
same pinned table, copy index, scales and offsets, at execution time, with the same
transform, and writes every column of the same device rows: ``[0, num_cols)`` from the host
entries and ``[num_cols, max_blocks_per_seq)`` as zeros. With ``num_cols`` at least every
copied row's ``num_blocks``, the bytes written are the native copy's. Nothing else is
written: rows at or past ``num_seqs`` keep their contents, as with the native copy. The
caller launches it on the stream the native copy uses (the manager's).

Fusion boundary: the host table, the copy index (``IndexMapper.get_copy_index``) and the
choice of ``num_cols`` are the caller's; the attention kernels that read the device table
are outside.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: ``BAD_PAGE_INDEX`` of the KV cache manager V2 runtime (an unmapped block ordinal).
BAD_PAGE_INDEX = -1
#: Columns per program and warps per program. Plain cached loads of pinned memory: on VR
#: the ``.cg`` / ``.cv`` loads measured 5-6x slower, and 16-byte (vectorized) loads slower
#: than scalar ones, in the v1 sweep this kernel's load pattern comes from.
_BLOCK = 8192
_WARPS = 16


@triton.jit(
    do_not_specialize=[
        "src_addr",
        "idx_addr",
        "scale_addr",
        "offset_addr",
        "src_rows",
        "dst_rows",
        "num_blocks",
        "num_cols",
    ]
)
def _narrow_block_offsets_kernel(
    src_addr,
    idx_addr,
    scale_addr,
    offset_addr,
    DST,
    src_rows,
    dst_rows,
    num_blocks,
    num_cols,
    BAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grid (pools, sequences, column blocks of the row): write one block of one device row.

    The host addresses are read zero-copy, as the native kernel reads them. Columns below
    ``num_cols`` come from the host row the copy index names, columns from ``num_cols`` to
    the row's end are written as a BAD entry, i.e. zero.
    """
    pool = tl.program_id(0).to(tl.int64)
    seq = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_row = cols < num_blocks
    read = cols < num_cols
    row = tl.load(idx_addr.to(tl.pointer_type(tl.int32)) + seq).to(tl.int64)
    scale = tl.load(scale_addr.to(tl.pointer_type(tl.int32)) + pool)
    kv_off = tl.load(offset_addr.to(tl.pointer_type(tl.int32)) + pool)
    src = src_addr.to(tl.pointer_type(tl.int32)) + (pool * src_rows + row) * 2 * num_blocks
    pages = tl.load(src + cols, mask=read, other=BAD)
    bad = pages == BAD
    scaled = pages * scale
    dst = DST + (pool * dst_rows + seq) * 2 * num_blocks
    tl.store(dst + cols, tl.where(bad, 0, scaled), mask=in_row)
    tl.store(dst + num_blocks + cols, tl.where(bad, 0, scaled + kv_off), mask=in_row)


class NarrowBlockOffsets(OpWrapper):
    """Copy ``num_seqs`` block-offset rows to the device, reading ``num_cols`` host columns.

    ``host_offsets`` is the manager's pinned ``[pools, host rows, 2, max_blocks_per_seq]`` int32
    page-index table (only its K half, ``[:, :, 0]``, is read, as by the native kernel);
    ``dst`` the device ``[pools, rows, 2, max_blocks_per_seq]`` int32 block-offset table
    (contiguous; ``rows`` >= ``num_seqs``); ``copy_index`` the pinned int32 host row of each
    device row (``IndexMapper.get_copy_index``); ``index_scales`` / ``kv_offset`` the pinned
    int32 per-pool scale and V offset. ``num_cols`` (0..``max_blocks_per_seq``) is the number
    of leading columns read; it must be at least every copied row's allocated block count.
    Writes ``dst[:, :num_seqs]`` (every column) on the current stream and returns ``dst``;
    ``num_seqs`` 0 launches nothing, as the native launcher.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the decode step: 32 requests at the workload's 141,632..142,624-token KV in a "
            "destination full of garbage (first use), at the served max_seq_len 147,456 "
            "(4,612 columns per row)",
            spec=dict(kv=[141632 + 32 * i for i in range(32)], max_seq_len=147456, before="garbage"),
        ),
        Cell(
            why="a shrink after a wide write: five 1,600-token context rows into the table the "
            "decode step just filled to 4,457 columns; the stale columns must read as zeros",
            spec=dict(kv=[1600] * 5, max_seq_len=147456, before="decode"),
        ),
        Cell(
            why="context and generation rows in one step: five 1,600-token context rows, then 27 "
            "generation rows at 141.6k, the copy index out of order, sliding-window rows BAD "
            "outside the window inside the columns read",
            spec=dict(
                kv=[1600] * 5 + [141632 - 7 * i for i in range(27)],
                max_seq_len=147456,
                before="garbage",
                shuffle=True,
                swa_window_blocks=97,
            ),
        ),
        Cell(
            why="the attention-DP padding dummy alone: one row of one token, one column read",
            spec=dict(kv=[1], max_seq_len=147456, before="garbage"),
        ),
        Cell(
            why="a row allocated to the last column: num_cols is the whole row, no zeroed tail",
            spec=dict(kv=[4612 * 32, 141632], max_seq_len=147456, before="garbage"),
        ),
        Cell(
            why="the round-1 table (max_seq_len 1,048,576: 32,772 columns, five programs per "
            "row) with 32 requests at 141.6k: a long zeroed tail",
            spec=dict(kv=[141632 + 32 * i for i in range(32)], max_seq_len=1048576, before="garbage"),
        ),
    )

    note = """
    The native kernel reads the whole row; this one reads num_cols columns and writes the rest
    as zeros, which equals the native bytes only while every host entry at or past num_cols is
    BAD (is_valid). The caller (the dep8 step-input stager) takes num_cols as the batch maximum
    of each request's num_blocks and of ceil(max kv_len / tokens_per_block). Host memory is
    read at execution time like the native kernel's, so the overlap scheduler's host race is
    the native one. No PDL: the copy follows host work, not a kernel it could overlap.
    """

    def __call__(
        self,
        host_offsets: torch.Tensor,
        dst: torch.Tensor,
        copy_index: torch.Tensor,
        index_scales: torch.Tensor,
        kv_offset: torch.Tensor,
        num_seqs: int,
        num_cols: int,
    ) -> torch.Tensor:
        if num_seqs == 0:
            return dst
        pools, src_rows, _, num_blocks = host_offsets.shape
        grid = (pools, num_seqs, triton.cdiv(num_blocks, _BLOCK))
        _narrow_block_offsets_kernel[grid](
            host_offsets.data_ptr(),
            copy_index.data_ptr(),
            index_scales.data_ptr(),
            kv_offset.data_ptr(),
            dst,
            src_rows,
            dst.shape[1],
            num_blocks,
            num_cols,
            BAD=BAD_PAGE_INDEX,
            BLOCK=_BLOCK,
            num_warps=_WARPS,
        )
        return dst

    def reference(
        self,
        host_offsets: torch.Tensor,
        dst: torch.Tensor,
        copy_index: torch.Tensor,
        index_scales: torch.Tensor,
        kv_offset: torch.Tensor,
        num_seqs: int,
        num_cols: int,
    ) -> torch.Tensor:
        """The native copy's writes in torch: for rows ``[0, num_seqs)`` of every pool and every
        column, K = 0 where the host entry is BAD, else ``scale * page``; V = 0 where BAD, else
        ``scale * page + kv_offset``; int32 arithmetic (wrapping). ``num_cols`` is ignored: the
        native copy reads every column."""
        if num_seqs == 0:
            return dst
        rows = copy_index[:num_seqs].to(torch.int64).cpu()
        pages = host_offsets[:, rows, 0, :].to(torch.int64)
        scale = index_scales.to(torch.int64).view(-1, 1, 1)
        offset = kv_offset.to(torch.int64).view(-1, 1, 1)
        bad = pages == BAD_PAGE_INDEX
        k = torch.where(bad, 0, (pages * scale).to(torch.int32).to(torch.int64))
        v = torch.where(bad, 0, (pages * scale + offset).to(torch.int32).to(torch.int64))
        dst[:, :num_seqs, 0, :] = k.to(torch.int32).to(dst.device)
        dst[:, :num_seqs, 1, :] = v.to(torch.int32).to(dst.device)
        return dst

    def is_valid(
        self,
        host_offsets: torch.Tensor,
        dst: torch.Tensor,
        copy_index: torch.Tensor,
        index_scales: torch.Tensor,
        kv_offset: torch.Tensor,
        num_seqs: int,
        num_cols: int,
    ) -> None:
        """A copied row with a mapped host entry at or past ``num_cols`` is written as zero there
        where the native copy writes the page; a destination of another layout (or not
        contiguous) is written at the wrong place; neither raises in the kernel."""
        if (
            host_offsets.dim() != 4
            or dst.dim() != 4
            or not dst.is_contiguous()
            or not host_offsets.is_contiguous()
            or dst.dtype != torch.int32
            or host_offsets.dtype != torch.int32
            or dst.shape[0] != host_offsets.shape[0]
            or dst.shape[2] != 2
            or host_offsets.shape[2] != 2
            or dst.shape[3] != host_offsets.shape[3]
        ):
            raise ValueError(
                f"narrow_block_offsets takes contiguous int32 [pools, rows, 2, max_blocks] tables "
                f"of one width, got host {tuple(host_offsets.shape)} {host_offsets.dtype}, device "
                f"{tuple(dst.shape)} {dst.dtype}"
            )
        if not 0 <= num_seqs <= min(dst.shape[1], copy_index.numel()):
            raise ValueError(f"narrow_block_offsets: {num_seqs} rows for a {dst.shape[1]}-row table")
        if not 0 <= num_cols <= host_offsets.shape[3]:
            raise ValueError(f"narrow_block_offsets: {num_cols} columns of {host_offsets.shape[3]}")
        if num_seqs == 0:
            return
        rows = copy_index[:num_seqs].to(torch.int64).cpu()
        tail = host_offsets[:, rows, 0, num_cols:]
        if bool((tail != BAD_PAGE_INDEX).any()):
            raise ValueError(
                f"narrow_block_offsets: a copied row maps a block at or past column {num_cols}"
            )


narrow_block_offsets = NarrowBlockOffsets()
