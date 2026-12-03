# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S1 H1-C (opt-in, lab stage): the direct post-attention hop's consumer in one wave at 129..256 rows.

``ops/allreduce/post_attn_hop_wide._WideDirectKernel`` with ``wide`` runs two rows per 512-thread CTA: threads
``256 h + t`` are the reference CTA's thread ``t`` of row ``2 (b // CLUSTER) + h`` (the built-in cluster boundary's
9..32-row split: a cluster of 4 CTAs of 256 threads per row, one 16-byte column vector per thread). At 248 rows that
is 496 CTAs of 512 threads, more than the device keeps resident, so the grid runs in two waves (gen_dep16 README
section 8.2: 9.6 us from the producer's last scatter store to the last consumer CTA's dependency release, against
2.2 at 128 rows).

Here each thread is the reference thread ``t`` of *both* rows of its pair: CTA ``b`` has 256 threads, and thread
``t`` owns the same column vector ``(crank * 256 + t) * 8`` of rows ``2 (b // CLUSTER)`` and ``+ 1``. Per row,
every statement is the reference's on the reference's operands: the owner's polls of the row's 8 scatter slots,
their reset, the rank-order FP32 sum from ``+0`` with one RN rounding, the multicast of the sum, the other ranks'
gather poll and reset, and the join -- ``reduce_w`` with the row's own slot area ``2 phase + h`` and mbarrier,
whose tree (8 elements of a thread in order, the warp's xor butterfly, the 32 warp sums of the cluster in slot
``crank * 8 + warp``, one more butterfly) is that of the reference thread ``t`` of row ``h``: its lane, warp and
cluster rank are unchanged. Only which physical thread executes row 1's reference thread changes, so every
output bit is the served kernel's (checked byte for byte, and the SASS per row against the reference's).

Order inside a thread: the row this rank owns (if either) is polled, summed and multicast first -- the peers wait
on it -- then the other row's gather; the joins follow, row 0 then row 1. The column coefficients (alpha, beta,
the norm weight) are per column and loaded once for both rows.

Grid ``(rows / 2) * CLUSTER`` CTAs of 256 threads, launched with ``min_blocks_per_mp = 4`` (at most 64 registers a
thread, so four CTAs a SM: 608 resident CTA slots on 152 SMs, one wave up to 256 rows). Same workspace, transport,
parity and producer as the served consumer (``WideDirectWorkspace``); a call of this kernel and a call of the served
one interleave freely on it.
"""

from __future__ import annotations

import functools
from typing import Dict, Tuple

import torch

from ..allreduce import post_attn_hop_wide as _wide

HAS_CUTE_DSL = _wide.HAS_CUTE_DSL
#: Rows this consumer serves (even counts; the served wide consumer's two-row map).
MIN_ROWS = 129
MAX_ROWS = 256
#: Resident CTAs per SM the launch asks for (caps registers at 65536 / (4 * 256) = 64).
MIN_BLOCKS_PER_SM = 4

if HAS_CUTE_DSL:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32
    from cutlass.cute.runtime import make_ptr

    _poll_x4 = _wide._poll_x4
    _direct_stale_bit = _wide._direct_stale_bit
    _direct_reset_x4 = _wide._direct_reset_x4
    _stale_bit = _wide._stale_bit
    _reset_x4 = _wide._reset_x4
    _unpack_bf16x2 = _wide._unpack_bf16x2
    _pack_bf16x2 = _wide._pack_bf16x2
    _store_multicast_x4 = _wide._store_multicast_x4
    _store_peer_x4 = _wide._store_peer_x4
    HIDDEN = _wide.HIDDEN
    VECTOR = _wide.VECTOR
    ROW_BYTES = _wide.ROW_BYTES

    class TwoRowDirectKernel(_wide._WideDirectKernel):
        """The served direct consumer's two-row map with both rows of a pair on every thread (module docstring)."""

        @cute.jit
        def __call__(
            self,
            residual: cute.Pointer,
            alpha: cute.Pointer,
            beta: cute.Pointer,
            weight: cute.Pointer,
            output: cute.Pointer,
            next_output: cute.Pointer,
            receive: cute.Pointer,
            mcast: cute.Pointer,
            peer0: cute.Pointer,
            peer1: cute.Pointer,
            peer2: cute.Pointer,
            peer3: cute.Pointer,
            peer4: cute.Pointer,
            peer5: cute.Pointer,
            peer6: cute.Pointer,
            peer7: cute.Pointer,
            rows: Int32,
            rank: Int32,
            parity: Int32,
            dry: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                residual, alpha, beta, weight, output, next_output, receive, mcast,
                peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7,
                rows, rank, parity, dry,
            ).launch(
                grid=[(rows // 2) * self.cluster, 1, 1],
                block=[self.threads, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.slots * 4 * 4 * 4 + 32 + self.smem_pad,
                stream=stream,
                use_pdl=self.pdl and self.early_launch,
                min_blocks_per_mp=MIN_BLOCKS_PER_SM,
            )

        @cute.jit
        def sync_row(
            self,
            h: cutlass.Constexpr,
            row,
            rank,
            receive_address,
            mcast: cute.Pointer,
            peers,
            buffer,
            offset,
            reduced: cute.Tensor,
            values: cute.Tensor,
        ):
            """Row ``row`` (slot ``h`` of the pair) as the reference thread: the owner polls, resets, sums and
            multicasts; any other rank polls and resets the row's gather slot. Writes ``reduced[4 h .. 4 h + 3]``."""
            slot = (Int64(row) * HIDDEN + Int64(offset)) * 2
            owner = row % self.ranks
            if cutlass.const_expr(self.fb_layout):
                scatter = (
                    buffer * (self.ranks * self.src_bytes)
                    + Int64(offset // 64) * ((self.max_rows // self.ranks) * 128)
                    + Int64(row // self.ranks) * 128
                    + Int64(offset % 64) * 2
                )
            else:
                scatter = (
                    buffer * (self.ranks * self.src_bytes)
                    + Int64(row // self.ranks) * ROW_BYTES
                    + Int64(offset) * 2
                )
            gather = Int64(self.d_gather_base) + buffer * (self.max_rows * ROW_BYTES) + slot
            if owner == rank:
                for p in cutlass.range_constexpr(self.ranks):
                    v0, v1, v2, v3 = _poll_x4(
                        receive_address + scatter + p * self.src_bytes,
                        Uint32(1),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    values[p, 0] = v0
                    values[p, 1] = v1
                    values[p, 2] = v2
                    values[p, 3] = v3
                stale = Uint32(0)
                for p in cutlass.range_constexpr(self.ranks):
                    stale = stale | _direct_stale_bit(
                        values[p, 0], values[p, 1], values[p, 2], values[p, 3], Uint32(1 << p)
                    )
                while stale != Uint32(0):
                    polled = stale
                    for p in cutlass.range_constexpr(self.ranks):
                        v0, v1, v2, v3 = _poll_x4(
                            receive_address + scatter + p * self.src_bytes,
                            (polled >> Uint32(p)) & Uint32(1),
                            values[p, 0],
                            values[p, 1],
                            values[p, 2],
                            values[p, 3],
                        )
                        values[p, 0] = v0
                        values[p, 1] = v1
                        values[p, 2] = v2
                        values[p, 3] = v3
                    stale = Uint32(0)
                    for p in cutlass.range_constexpr(self.ranks):
                        stale = stale | _direct_stale_bit(
                            values[p, 0],
                            values[p, 1],
                            values[p, 2],
                            values[p, 3],
                            Uint32(1 << p),
                        )
                for p in cutlass.range_constexpr(self.ranks):
                    _direct_reset_x4(receive_address + scatter + p * self.src_bytes)
                # The image's sum: FP32 from +0, ranks in order, one RN round; a -0 addend
                # (nothing clears it here) leaves a sum from +0 unchanged.
                sums = [Float32(0.0)] * VECTOR
                for p in cutlass.range_constexpr(self.ranks):
                    for k in cutlass.range_constexpr(4):
                        lo, hi = _unpack_bf16x2(values[p, k])
                        sums[2 * k] = sums[2 * k] + lo
                        sums[2 * k + 1] = sums[2 * k + 1] + hi
                for k in cutlass.range_constexpr(4):
                    reduced[4 * h + k] = _pack_bf16x2(sums[2 * k], sums[2 * k + 1])
                if cutlass.const_expr(self.multicast):
                    _store_multicast_x4(
                        mcast.toint() + gather,
                        reduced[4 * h + 0],
                        reduced[4 * h + 1],
                        reduced[4 * h + 2],
                        reduced[4 * h + 3],
                    )
                else:
                    for p in cutlass.range_constexpr(self.ranks):
                        if rank != p:
                            _store_peer_x4(
                                peers[p].toint() + gather,
                                reduced[4 * h + 0],
                                reduced[4 * h + 1],
                                reduced[4 * h + 2],
                                reduced[4 * h + 3],
                            )
            else:
                g0, g1, g2, g3 = _poll_x4(
                    receive_address + gather,
                    Uint32(1),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                reduced[4 * h + 0] = g0
                reduced[4 * h + 1] = g1
                reduced[4 * h + 2] = g2
                reduced[4 * h + 3] = g3
                waiting = _stale_bit(
                    reduced[4 * h + 0], reduced[4 * h + 1], reduced[4 * h + 2], reduced[4 * h + 3], Uint32(1)
                )
                while waiting != Uint32(0):
                    h0, h1, h2, h3 = _poll_x4(
                        receive_address + gather,
                        Uint32(1),
                        reduced[4 * h + 0],
                        reduced[4 * h + 1],
                        reduced[4 * h + 2],
                        reduced[4 * h + 3],
                    )
                    reduced[4 * h + 0] = h0
                    reduced[4 * h + 1] = h1
                    reduced[4 * h + 2] = h2
                    reduced[4 * h + 3] = h3
                    waiting = _stale_bit(
                        reduced[4 * h + 0], reduced[4 * h + 1], reduced[4 * h + 2], reduced[4 * h + 3], Uint32(1)
                    )
                _reset_x4(receive_address + gather, Uint32(1))

        @cute.jit
        def join_row(
            self,
            h: cutlass.Constexpr,
            row,
            t,
            offset,
            reduced: cute.Tensor,
            a: cute.Tensor,
            b: cute.Tensor,
            w: cute.Tensor,
            residual: cute.Pointer,
            output: cute.Pointer,
            next_output: cute.Pointer,
            partials: cute.Tensor,
            bars: cute.Tensor,
        ):
            """The served kernel's join of row ``row`` (its slot area ``2 phase + h``), statement for statement."""
            r = self.load(residual + row * HIDDEN + offset, Float32)
            x = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), cutlass.BFloat16)
            for k in cutlass.range_constexpr(4):
                low, high = _unpack_bf16x2(reduced[4 * h + k])
                x[2 * k, 0] = cutlass.BFloat16(low)
                x[2 * k + 1, 0] = cutlass.BFloat16(high)

            scaled = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), Float32)
            updated = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), Float32)
            normed = cute.make_rmem_tensor(cute.make_layout((8, self.iters)), cutlass.BFloat16)
            total = Float32(0)
            for p in cutlass.range_constexpr(self.iters):
                for v in cutlass.range_constexpr(8):
                    value = Float32(x[v, p])
                    scaled[v, p] = value
                    total += value * value
            total = self.reduce_w(total, partials, bars, 0, h, t)
            inv = cute.math.rsqrt(total / Float32(8192) + Float32(self.post_eps), fastmath=True)
            total = Float32(0)
            for p in cutlass.range_constexpr(self.iters):
                for v in cutlass.range_constexpr(8):
                    value = Float32(cutlass.BFloat16(scaled[v, p] * inv))
                    u = a[v, p] * r[v, p] + b[v, p] * value
                    updated[v, p] = u
                    if cutlass.const_expr(self.norm_fp32):
                        scaled[v, p] = u
                        total += u * u
                    else:
                        rounded = Float32(cutlass.BFloat16(u))
                        scaled[v, p] = rounded
                        total += rounded * rounded
            total = self.reduce_w(total, partials, bars, 1, h, t)
            inv = cute.math.rsqrt(total / Float32(8192) + Float32(self.pre_eps), fastmath=True)
            for p in cutlass.range_constexpr(self.iters):
                for v in cutlass.range_constexpr(8):
                    normed[v, p] = cutlass.BFloat16(
                        scaled[v, p] * inv * (Float32(w[v, p]) + Float32(1))
                    )
            layout = cute.make_layout(
                (8, self.iters), stride=(1, self.threads * self.cluster * 8)
            )
            atom32 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
            )
            atom16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            cute.copy(
                atom32,
                updated,
                cute.make_tensor((output + row * HIDDEN + offset).align(16), layout),
            )
            cute.copy(
                atom16,
                normed,
                cute.make_tensor((next_output + row * HIDDEN + offset).align(16), layout),
            )

        @cute.kernel
        def kernel(
            self,
            residual: cute.Pointer,
            alpha: cute.Pointer,
            beta: cute.Pointer,
            weight: cute.Pointer,
            output: cute.Pointer,
            next_output: cute.Pointer,
            receive: cute.Pointer,
            mcast: cute.Pointer,
            peer0: cute.Pointer,
            peer1: cute.Pointer,
            peer2: cute.Pointer,
            peer3: cute.Pointer,
            peer4: cute.Pointer,
            peer5: cute.Pointer,
            peer6: cute.Pointer,
            peer7: cute.Pointer,
            rows: Int32,
            rank: Int32,
            parity: Int32,
            dry: Int32,
        ):
            peers = (peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7)
            tid = cute.arch.thread_idx()[0]
            t = tid
            crank = cute.arch.block_idx()[0] % self.cluster
            row0 = (cute.arch.block_idx()[0] // self.cluster) * 2
            offset = cute.assume((crank * self.threads + t) * 8, divby=8)
            smem = utils.SmemAllocator()
            partials = smem.allocate_tensor(
                Float32, cute.make_layout((self.slots * 4 * 4,)), byte_alignment=16
            )
            bars = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((4,)), byte_alignment=8)
            if dry == 0:
                if tid < 4:
                    cute.arch.mbarrier_init(bars.iterator + tid, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + tid, self.slots * 16)
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.pdl and self.wait_first):
                    cute.arch.griddepcontrol_wait()
                # Immutable operands (the kernel's whole lifetime): safe before the wait; per column, both rows.
                a = self.load(alpha + offset, Float32)
                b = self.load(beta + offset, Float32)
                w = self.load(weight + offset, cutlass.BFloat16)

                buffer = Int64(parity)
                receive_address = receive.toint()
                reduced = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                values = cute.make_rmem_tensor(cute.make_layout((self.ranks, 4)), Uint32)
                # the row this rank owns first (its peers wait on its multicast), then the other one
                if (row0 + 1) % self.ranks == rank:
                    self.sync_row(1, row0 + 1, rank, receive_address, mcast, peers, buffer, offset, reduced, values)
                    self.sync_row(0, row0, rank, receive_address, mcast, peers, buffer, offset, reduced, values)
                else:
                    self.sync_row(0, row0, rank, receive_address, mcast, peers, buffer, offset, reduced, values)
                    self.sync_row(1, row0 + 1, rank, receive_address, mcast, peers, buffer, offset, reduced, values)
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.pdl and not self.wait_first):
                    cute.arch.griddepcontrol_wait()
                self.join_row(0, row0, t, offset, reduced, a, b, w, residual, output, next_output, partials, bars)
                self.join_row(1, row0 + 1, t, offset, reduced, a, b, w, residual, output, next_output, partials,
                              bars)

    @functools.lru_cache(maxsize=32)
    def _compiled(device_index: int, ranks: int, multicast: bool, post_eps: float, pre_eps: float, norm_fp32: bool,
                  pdl: bool, early_launch: bool, max_rows: int, smem_pad: int, wait_first: bool, fb_layout: bool):
        kernel = TwoRowDirectKernel(ranks, multicast, post_eps, pre_eps, norm_fp32, pdl, early_launch, max_rows,
                                    True, smem_pad, wait_first, fb_layout)
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel,
                *[make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
                  for dtype in _wide._DIRECT_POINTER_DTYPES],
                Int32(MIN_ROWS + 1),
                Int32(0),
                Int32(0),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )


def takes(rows: int, workspace) -> bool:
    """Whether a call of ``rows`` rows on ``workspace`` (a ``WideDirectWorkspace``) can run here: an even row
    count in ``MIN_ROWS..MAX_ROWS`` within the workspace's capacity, on the wide (two-row) map."""
    return (
        HAS_CUTE_DSL
        and MIN_ROWS <= rows <= min(MAX_ROWS, workspace.max_rows)
        and rows % 2 == 0
        and workspace.variant(rows)[0]
    )


_BUILT: Dict[Tuple, object] = {}


def launch(workspace, residual, alpha, beta, next_weight, post_eps, pre_eps, norm_fp32, parity: int):
    """``WideDirectWorkspace.launch`` with this consumer: same arguments, same outputs ``(updated, normalized)``."""
    rows = residual.shape[0]
    if not takes(rows, workspace):
        raise ValueError(f"S1 H1-C consumer: {rows} rows on a {workspace.max_rows}-row workspace")
    _, pad = workspace.variant(rows)
    key = (workspace.device.index, workspace.ranks, workspace.multicast, float(post_eps), float(pre_eps),
           bool(norm_fp32), workspace.pdl, workspace.early_launch, workspace.max_rows, int(pad),
           workspace.wait_first, workspace.fb_layout)
    compiled = _BUILT.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"S1 H1-C consumer variant {key} was not built before graph capture")
        compiled = _compiled(*key)
        _BUILT[key] = compiled
    updated = torch.empty_like(residual)
    normalized = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    stream = cuda.CUstream(torch.cuda.current_stream(workspace.device).cuda_stream)
    compiled(
        residual.data_ptr(),
        alpha.data_ptr(),
        beta.data_ptr(),
        next_weight.data_ptr(),
        updated.data_ptr(),
        normalized.data_ptr(),
        *workspace._fixed,
        rows,
        workspace.rank,
        int(parity),
        0,
        stream,
    )
    return updated, normalized
