# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lab: ``ops/moe/finalize_two_shot``'s kernel with global-timer stamps per CTA (one token per CTA).

Points: 0 entry, 1 after the dependency wait, 2 loads issued + counter, 3 slot sums ready, 4 partial packed, 5 non-owner:
scatter issued, 6 non-owner: gather consumed, 7 owner: scatters consumed, 8 after the transport (before the trigger and
the output store). The kernel body is the module's, statement for statement, plus the stamps (generated)."""

from __future__ import annotations

import functools
import importlib

import torch

_two = importlib.import_module(
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.ops.moe.finalize_two_shot"
)
POINTS = 16

if _two.HAS_CUTE_DSL:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    from tensorrt_llm._torch.models.musespark_open_finalize_ar import _asm, _i64

    _g = _two.__dict__
    globals().update({k: _g[k] for k in (
        "_load_control", "_load_input_x4", "_pack_bf16x2", "_pack_publishable_bf16x2", "_store_x4", "_unpack_bf16x2",
        "_zero_unless", "_load_f32", "_load_row_x4", "_load_s32", "_poll_x4", "_red_add", "_reset_x4", "_stale_bit",
        "_store_peer_x4_if", "_expert_rows", "TOP_K", "VECTOR", "THREADS", "WARPS", "HIDDEN", "ROW_BYTES",
        "GRID_SHIFT", "GRID_STEP", "COUNTER_WORD")})

    @dsl_user_op
    def _globaltimer(*, loc=None, ip=None):
        return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))

    @dsl_user_op
    def _st_u64(address, value, *, loc=None, ip=None):
        _asm(None, [_i64(address, loc, ip), _i64(value, loc, ip)], "st.global.b64 [$0], $1;", "l,l", loc, ip)

    class TracedTwoShotKernel(_two._FinalizeTwoShotKernel):
        @cute.jit
        def stamp(self, trace: Int64, point: cutlass.Constexpr, tid: Int32):
            if tid == 0:
                bid = cute.arch.block_idx()[0]
                _st_u64(trace + (Int64(bid) * POINTS + point) * 8, _globaltimer())

        @cute.jit
        def __call__(self, gemm: cute.Pointer, indices: cute.Pointer, weights: cute.Pointer, norm: cute.Pointer,
                     out: cute.Pointer, control: cute.Pointer, receive: cute.Pointer, peer0: cute.Pointer,
                     peer1: cute.Pointer, peer2: cute.Pointer, peer3: cute.Pointer, peer4: cute.Pointer,
                     peer5: cute.Pointer, peer6: cute.Pointer, peer7: cute.Pointer, rows: Int32, row_stride: Int32,
                     tokens: Int32, rank: Int32, eps: Float32, dry: Int32, trace: Int64, stream: cuda.CUstream):
            self.kernel(gemm, indices, weights, norm, out, control, receive, peer0, peer1, peer2, peer3, peer4,
                        peer5, peer6, peer7, rows, row_stride, tokens, rank, eps, dry, trace).launch(
                grid=[tokens, 1, 1], block=[THREADS, 1, 1], smem=1024, stream=stream, use_pdl=self.pdl,
                min_blocks_per_mp=self.min_blocks)

        @cute.kernel
        def kernel(
            self,
            gemm: cute.Pointer,
            indices: cute.Pointer,
            weights: cute.Pointer,
            norm: cute.Pointer,
            out: cute.Pointer,
            control: cute.Pointer,
            receive: cute.Pointer,
            peer0: cute.Pointer,
            peer1: cute.Pointer,
            peer2: cute.Pointer,
            peer3: cute.Pointer,
            peer4: cute.Pointer,
            peer5: cute.Pointer,
            peer6: cute.Pointer,
            peer7: cute.Pointer,
            rows: Int32,
            row_stride: Int32,
            tokens: Int32,
            rank: Int32,
            eps: Float32,
            dry: Int32,
            trace: Int64,
        ):
            peers = (peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7)
            tid = cute.arch.thread_idx()[0]
            block = cute.arch.block_idx()[0]
            blocks = cute.arch.grid_dim()[0]
            token = block
            column = tid * VECTOR
            lane = tid % 32
            warp = tid // 32

            smem = cutlass_utils.SmemAllocator()
            snapshot = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
            warp_sums = smem.allocate_tensor(
                Float32, cute.make_layout((WARPS * TOP_K,)), byte_alignment=16
            )
            sums = smem.allocate_tensor(Float32, cute.make_layout((TOP_K,)), byte_alignment=16)

            # A dry launch only makes the driver load the module.
            if dry == 0:
                self.stamp(trace, 0, tid)
                # Nothing above touches global memory: the expert rows, the row map, the
                # routing weights and the transport are all read after this wait.
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                self.stamp(trace, 1, tid)

                # Selected rows and routing weights; invalid slots read nothing. The
                # predecessor grids' outputs are read with coherent loads (see
                # finalize_allreduce_transport); only the norm gain keeps ``.nc``.
                selection = Int64(token) * TOP_K
                gemm_address = gemm.toint()
                row_index = []
                row_weight = []
                row_words = []
                for k in cutlass.range_constexpr(TOP_K):
                    index = _load_s32(indices.toint() + (selection + k) * 4)
                    row_index.append(index)
                    row_weight.append(_load_f32(weights.toint() + (selection + k) * 4))
                    valid = Uint32(_expert_rows.routed_row_valid(index, rows))
                    offset = _expert_rows.routed_row_offset(
                        Int64(index), Int64(row_stride), Int64(column)
                    )
                    row_words.append(_load_row_x4(gemm_address + offset * 2, valid))
                norm_words = _load_input_x4(norm.toint() + Int64(column) * 2, Uint32(1))

                # This call's buffer, then this CTA's arrival.
                counter_address = control.toint() + COUNTER_WORD * 4
                if tid == 0:
                    counter = _load_control(counter_address)
                    snapshot[0] = Int32((counter >> Uint32(GRID_SHIFT)) & Uint32(1))
                    amount = Uint32(1)
                    if block == 0:
                        amount = Uint32(GRID_STEP + 1) - Uint32(blocks)
                    _red_add(counter_address, amount)

                self.stamp(trace, 2, tid)
                gains = []
                for w in cutlass.range_constexpr(4):
                    low, high = _unpack_bf16x2(norm_words[w])
                    gains.append(low + Float32(1.0))
                    gains.append(high + Float32(1.0))

                # Sum of squares of the scaled row, per slot (the built-in's statements).
                partials = []
                for k in cutlass.range_constexpr(TOP_K):
                    square_sum = Float32(0.0)
                    for w in cutlass.range_constexpr(4):
                        low, high = _unpack_bf16x2(row_words[k][w])
                        scaled_low = low * gains[2 * w]
                        scaled_high = high * gains[2 * w + 1]
                        square_sum = (
                            square_sum + scaled_low * scaled_low + scaled_high * scaled_high
                        )
                    partials.append(cute.arch.warp_reduction_sum(square_sum))
                if lane == 0:
                    for k in cutlass.range_constexpr(TOP_K):
                        warp_sums[warp * TOP_K + k] = partials[k]
                cute.arch.barrier()
                if tid < TOP_K:
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(WARPS):
                        total = total + warp_sums[w * TOP_K + tid]
                    sums[tid] = total
                cute.arch.barrier()
                self.stamp(trace, 3, tid)

                # Normalize each slot, weight it, and accumulate in FP32.
                result = [Float32(0.0)] * VECTOR
                for k in cutlass.range_constexpr(TOP_K):
                    valid = Uint32(_expert_rows.routed_row_valid(row_index[k], rows))
                    scale = row_weight[k] * cute.math.rsqrt(sums[k] / Float32(HIDDEN) + eps)
                    scale = _zero_unless(scale, valid)
                    for w in cutlass.range_constexpr(4):
                        low, high = _unpack_bf16x2(row_words[k][w])
                        result[2 * w] = result[2 * w] + scale * (low * gains[2 * w])
                        result[2 * w + 1] = result[2 * w + 1] + scale * (high * gains[2 * w + 1])
                own = []
                for w in cutlass.range_constexpr(4):
                    own.append(_pack_publishable_bf16x2(result[2 * w], result[2 * w + 1]))

                self.stamp(trace, 4, tid)
                # Two-shot: token `token` is owned by rank `token % ranks`. `scatter` is its
                # slot of source 0 in the owner's scatter area, `gather` its slot in a
                # rank's gather area (both in the current buffer).
                buffer = Int64(snapshot[0])
                owner = token % self.ranks
                vector = Int64(column) * 2
                scatter = (
                    buffer * (self.ranks * self.source_bytes)
                    + Int64(token // self.ranks) * ROW_BYTES
                    + vector
                )
                gather = (
                    Int64(self.gather_base)
                    + buffer * (self.max_rows * ROW_BYTES)
                    + Int64(token) * ROW_BYTES
                    + vector
                )
                receive_address = receive.toint()
                values = cute.make_rmem_tensor(cute.make_layout((self.ranks, 4)), Uint32)
                reduced = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                if owner != rank:
                    # Scatter this rank's partial into its slab on the owner, then wait
                    # for the owner's sum in this rank's gather slot.
                    for p in cutlass.range_constexpr(self.ranks):
                        _store_peer_x4_if(
                            peers[p].toint() + scatter + Int64(rank) * self.source_bytes,
                            Uint32(owner == p),
                            own[0],
                            own[1],
                            own[2],
                            own[3],
                        )
                    self.stamp(trace, 5, tid)
                    self.wait_slots(
                        values,
                        own[0],
                        own[1],
                        own[2],
                        own[3],
                        Uint32(1),
                        receive_address + gather,
                        Int64(0),
                    )
                    _reset_x4(receive_address + gather, Uint32(1))
                    self.stamp(trace, 6, tid)
                    for w in cutlass.range_constexpr(4):
                        reduced[w] = values[0, w]
                else:
                    # The owner: every peer's partial of this token (its own is `own`).
                    stale = Uint32((1 << self.ranks) - 1) & ~(Uint32(1) << Uint32(rank))
                    self.wait_slots(
                        values,
                        own[0],
                        own[1],
                        own[2],
                        own[3],
                        stale,
                        receive_address + scatter,
                        Int64(self.source_bytes),
                    )
                    self.stamp(trace, 7, tid)
                    for p in cutlass.range_constexpr(self.ranks):
                        _reset_x4(
                            receive_address + scatter + Int64(p) * self.source_bytes,
                            Uint32(rank != p),
                        )
                    # The built-in sum: every rank's partial in rank order, FP32 from +0.
                    total_out = [Float32(0.0)] * VECTOR
                    for p in cutlass.range_constexpr(self.ranks):
                        for w in cutlass.range_constexpr(4):
                            low, high = _unpack_bf16x2(values[p, w])
                            total_out[2 * w] = total_out[2 * w] + low
                            total_out[2 * w + 1] = total_out[2 * w + 1] + high
                    for w in cutlass.range_constexpr(4):
                        reduced[w] = _pack_bf16x2(total_out[2 * w], total_out[2 * w + 1])
                    for p in cutlass.range_constexpr(self.ranks):
                        _store_peer_x4_if(
                            peers[p].toint() + gather,
                            Uint32(rank != p),
                            reduced[0],
                            reduced[1],
                            reduced[2],
                            reduced[3],
                        )
                self.stamp(trace, 8, tid)
                # Past the last transport access: a dependent may start its prologue now;
                # its griddepcontrol.wait still returns only once this grid has completed.
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                _store_x4(
                    out.toint() + Int64(token) * ROW_BYTES + vector,
                    reduced[0],
                    reduced[1],
                    reduced[2],
                    reduced[3],
                )



    @functools.lru_cache(maxsize=8)
    def compiled(device_index: int, ranks: int, pdl: bool, max_rows: int, min_blocks: int):
        kernel = TracedTwoShotKernel(ranks, pdl, 0, max_rows, min_blocks)
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel,
                *[make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)
                  for dtype, align in zip(_two._POINTER_DTYPES, _two._POINTER_ALIGNMENTS)],
                Int32(0), Int32(HIDDEN), Int32(1), Int32(0), Float32(1e-6), Int32(1), Int64(0), stream,
                options="--enable-tvm-ffi",
            )


def launch(ws, gemm2, indices, routing, norm, eps, tokens, trace):
    """The workspace's ``launch`` on the traced kernel (one token per CTA)."""
    rows, row_stride = ws._validate(gemm2, indices, routing, norm, eps, tokens)
    out = torch.empty((tokens, _two.HIDDEN), dtype=torch.bfloat16, device=ws.device)
    blocks = _two.WIDE_MIN_BLOCKS if tokens > ws.sms else _two.MIN_BLOCKS
    fn = compiled(ws.device.index, ws.ranks, ws.pdl, ws.max_rows, blocks)
    fn(gemm2.data_ptr() if rows > 0 else 0, indices.data_ptr(), routing.data_ptr(), norm.data_ptr(), out.data_ptr(),
       *ws._fixed, rows, row_stride, tokens, ws.rank, float(eps), 0, trace.data_ptr(),
       cuda.CUstream(torch.cuda.current_stream(ws.device).cuda_stream))
    return out
