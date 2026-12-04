# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Portions of this file are derived from the CUTLASS CuTe DSL Blackwell FMHA example
# (examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py, CUTLASS v4.8.0):
#
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Paged FP8 context FMHA for sm_103 with Q and P in their own TMEM columns and a two-buffer S pool (ctx lever
``mi_fmha_spool``): the served multi-instance kernel's interface, work units, plan, partials and merge
(``cute_kernel.MultiInstancePagedContextFmha``, ``plan.py``) and its arithmetic in the same order, with a different
issue structure.

Served, P_j(t) is stored over S_j(t), so QK_j(t + 1) waits for P.V_j(t). Here P_j (E4M3, 16 columns per instance) and
Q_j (E4M3, 16 columns per instance; QK's A operand, read from TMEM) have their own columns and the four instances share
two S buffers (instances j and j + 2 alternate in buffer j % 2), so QK_j(t + 1) is issued as soon as softmax ``j`` has
loaded S_j(t) and computes while softmax ``j`` works on it. Two warps issue the QKs (one per S buffer), a third the
P.Vs, from raw tcgen05 descriptors; softmax ``j`` writes Q_j into TMEM from global memory once per unit.

Values. Every S element, P element, O accumulation and row statistic is computed by the same operations in the same
order as the served build: S = Q K^T by two K = 32 E4M3 MMAs (A from TMEM instead of shared memory), the masked
maximum (one 64-column load with its maximum; a maximum is exact in any order), P = 2^(s * scale_log2 - max *
scale_log2 + ``P_PRESCALE_LOG2``) rounded to E4M3 with the served prescale log2(448), the row sum as the served
``(l * c / 2, l * c / 2)`` pair plus the tile's exponentials in the same packed order and the pair's sum per step, the
O rescale under the same warp vote, O (+)= P V by two K = 32 MMAs, and the same epilogue. O is bitwise the served
kernel's (the lever's test).

TMEM (512 columns): two S buffers (64 columns each), then O_j (64 columns per instance), P_j and Q_j. Warps: 0 QK
issue for instances 0 / 2 (and TMEM allocation), 1 TMA loads of K / V, 2 P.V issue, 3 QK issue for instances 1 / 3,
4 .. 19 softmax (instance (w - 4) // 4, TMEM lane quadrant w % 4).

S tiles of a CTA are numbered i = 4 n + j (n the running tile index of the CTA, j the instance); the previous tile of
buffer j % 2 is i - 2: instance j + 2's tile n - 1 (j < 2) or instance j - 2's tile n (j >= 2). ``s_full[j]``
(tcgen05.commit after QK_j, once per tile of ``j``) / ``s_empty[j]`` (one arrival per softmax warp once it has loaded
its tile): QK_j(n) is issued after tile i - 2 was loaded; that load follows softmax ``j``'s load of S_j(n - 1), so
``s_full[j]`` never runs two phases ahead of its waiter. ``p_full[j]`` (one arrival per softmax warp after its P
store) / ``p_empty[j]`` (commit after P.V_j): softmax ``j`` waits for P.V_j(t - 1) before it rescales O_j or
overwrites P_j at step t (not at a unit's first step), and once after a unit's last step (drain) before its epilogue
reads O_j. ``q_ready[j]`` (one arrival per softmax warp after its Q store, once per unit): the QK warp waits for it
before the unit's first QK_j; softmax ``j`` rewrites Q_j only after it loaded its last S tile of the previous unit,
i.e. after every QK_j that reads it completed.

K / V ring order: K(t0), then per tile t: K(t + 1), V(t). A K slot is released by one commit of each QK warp, a V slot
by two commits of the P.V warp (``kv_empty`` counts two). V rows past the request's last key are zeroed in shared
memory by the P.V warp before the tile's first P.V (as served). Every warp of the CTA takes part in the TMEM
allocation rendezvous; TMEM is freed by warp 0 after a named barrier of the full CTA.

Only the served build's shape: four instances, 64-key tiles, no statistics, no trace.
"""
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .cute_kernel import (D, IDS_PER_BATCH, M_TILE, P_PRESCALE_LOG2, PAGE, UNIT_FIELDS,  # noqa: F401  (served values)
                          _cvt_f32x4_to_e4m3x4)

F8 = cutlass.Float8E4M3FN
BF16 = cutlass.BFloat16


#: Upper word of every shared-memory MMA descriptor here: SBO 512 B (8 rows of 64 B), version 1,
#: 64B swizzle (K-major Q / K and MN-major V tiles of 64-byte rows).
DESC_HI = 0x80004020


@dsl_user_op
def _umma_pv(d_tmem, a_tmem, b_lo, acc, idesc: int, kblocks: int, *, loc=None, ip=None):
    """O (+)= P V: P (E4M3) from TMEM, V from a shared-memory descriptor, ``kblocks`` MMAs of 32
    keys (one 2 KiB page box of V and 8 TMEM columns of P each); the first accumulates iff
    ``acc`` != 0."""
    body = (
        "{\n\t.reg .pred p0, p1;\n\t.reg .b64 bd;\n\t.reg .b32 bl, ta;\n\t"
        "setp.ne.b32 p0, $3, 0;\n\tsetp.eq.b32 p1, $3, $3;\n\t"
        f"mov.b64 bd, {{$2, {hex(DESC_HI)}}};\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], bd, {hex(idesc)}, p0;\n\t"
    )
    for k in range(1, kblocks):
        body += (
            f"add.u32 bl, $2, {hex(k * 0x80)};\n\tadd.u32 ta, $1, {8 * k};\n\t"
            f"mov.b64 bd, {{bl, {hex(DESC_HI)}}};\n\t"
            f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [ta], bd, {hex(idesc)}, p1;\n\t"
        )
    body += "}\n"
    llvm.inline_asm(
        None,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (d_tmem, a_tmem, b_lo, acc)],
        body,
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )



@dsl_user_op
def _mbar_wait_32ns(mbar_ptr, parity, *, loc=None, ip=None):
    """Wait with a 32 ns suspend hint, between a busy test loop and CuTe's long timed wait."""
    llvm.inline_asm(
        None,
        [Int32(mbar_ptr.toint()).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred p;\n\t"
        "WAIT32_${:uid}:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, 32;\n\t"
        "@!p bra WAIT32_${:uid};\n\t}\n",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )



#: S buffers shared by the instances of a CTA (TMEM pool, ``tile_n`` columns each): instances j
#: and j + 2 alternate on buffer j % 2.
NUM_SBUF = 2


@dsl_user_op
def _umma_qk_ts(d_tmem, a_tmem, b_lo, idesc: int, *, loc=None, ip=None):
    """S = Q K^T with Q (E4M3, 16 columns) in TMEM and K from a shared-memory descriptor: two
    K = 32 MMAs (Q columns a / a + 8, K descriptor k-blocks 0 / 1); D fresh."""
    llvm.inline_asm(
        None,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (d_tmem, a_tmem, b_lo)],
        "{\n\t.reg .b64 b0, b1;\n\t.reg .b32 bl, ta;\n\t"
        f"mov.b64 b0, {{$2, {hex(DESC_HI)}}};\n\t"
        "add.u32 bl, $2, 2;\n\tadd.u32 ta, $1, 8;\n\t"
        f"mov.b64 b1, {{bl, {hex(DESC_HI)}}};\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [$1], b0, {hex(idesc)}, 0;\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], [ta], b1, {hex(idesc)}, 1;\n\t"
        "}\n",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class MultiInstancePagedContextFmha:
    """Compiled per (heads, KV heads); sizes and pointers are runtime arguments (the served kernel's call without the
    statistics pointer). See the module docstring."""

    arch_str = "sm_103"

    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 4,
        *,
        num_inst: int = 4,
        tile_n: int = 64,
        kv_stage: int = 12,
        rescale_cols: int = 16,
    ):
        assert num_heads % num_kv_heads == 0
        assert (num_heads // num_kv_heads) % num_inst == 0, "instances must share one KV head"
        # The pool indexing (instances j and j + 2 share buffer j % 2) needs four instances and
        # two buffers.
        assert num_inst == 4 and tile_n == 64 and NUM_SBUF == 2
        assert rescale_cols in (16, 32, 64)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.h_r = num_heads // num_kv_heads
        self.ni = num_inst
        self.tile_n = tile_n
        self.pages_per_tile = tile_n // PAGE
        self.tiles_per_batch = IDS_PER_BATCH // self.pages_per_tile
        self.slot_words = tile_n * D // 4
        self.row_words = D // 4
        self.kv_stage = kv_stage
        self.rescale_cols = rescale_cols
        self.qk_mma_tiler = (M_TILE, tile_n, D)
        self.pv_mma_tiler = (M_TILE, D, tile_n)
        # TMEM columns: S pool from 0, O_j from o_off + 64 j, P_j from p_off + tile_n / 4 j, Q_j
        # from q_off + 16 j.
        self.nsb = NUM_SBUF
        self.o_off = NUM_SBUF * tile_n
        self.p_cols = tile_n // 4
        self.p_off = self.o_off + num_inst * D
        #: Q_j (E4M3, 16 columns): the A operand of QK_j, written by softmax j once per unit.
        self.q_off = self.p_off + num_inst * self.p_cols
        assert self.q_off + num_inst * (D // 4) <= 512, "TMEM columns"

        # Warp 0 QK issue for instances 0 / 2 (and TMEM allocation), warp 1 TMA loads, warp 2 P.V
        # issue, warp 3 QK issue for instances 1 / 3, warps 4 .. 4 + 4 num_inst - 1 softmax
        # (instance (w - 4) // 4, TMEM lane quadrant w % 4).
        self.mma_warp_id = 0
        self.load_warp_id = 1
        self.pv_warp_id = 2
        self.qk_warp1_id = 3
        self.softmax_warp0 = 4
        self.num_warps = 4 * num_inst + 4
        self.threads_per_cta = 32 * self.num_warps
        launch_regs = min(256, (65536 // self.threads_per_cta) // 8 * 8)
        self.num_regs_other = 32
        softmax_regs = (launch_regs * self.threads_per_cta - 128 * self.num_regs_other) // (
            128 * num_inst
        )
        self.num_regs_softmax = min(248, softmax_regs // 8 * 8)
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.threads_per_cta
        )
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads_per_cta
        )
        self.buffer_align_bytes = 1024
        # E4M3 x E4M3 -> F32, M = 128: N / 8 in bits 17-22, M / 16 in bits 24-28, B MN-major bit 16.
        self.idesc_qk = 0x10 | ((tile_n >> 3) << 17) | ((M_TILE >> 4) << 24)
        self.idesc_pv = 0x10 | (1 << 16) | ((D >> 3) << 17) | ((M_TILE >> 4) << 24)
        self.kv_slot_desc = tile_n * D // 16

    # ------------------------------------------------------------------ host side
    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        pool_ptr: cute.Pointer,
        table_ptr: cute.Pointer,
        cu_q_ptr: cute.Pointer,
        kv_lens_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        units_ptr: cute.Pointer,
        cta_off_ptr: cute.Pointer,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        scale_qk_ptr: cute.Pointer,
        scale_o_ptr: cute.Pointer,
        total_q: Int32,
        batch: Int32,
        num_blocks: Int32,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        num_units: Int32,
        num_ctas: Int32,
        stream,
    ):
        h_q, h_k = self.num_heads, self.num_kv_heads
        o = cute.make_tensor(o_ptr, cute.make_layout((total_q, D, h_q), stride=(h_q * D, 1, D)))
        # The pool as boxes of one page of one KV head: (token 32, dim 64, box).
        kv_boxes = cute.make_tensor(
            pool_ptr, cute.make_layout((PAGE, D, h_k * num_blocks), stride=(D, 1, PAGE * D))
        )
        table = cute.make_tensor(table_ptr, cute.make_layout(batch * table_stride_b))
        cu_q = cute.make_tensor(cu_q_ptr, cute.make_layout(batch + 1))
        kv_lens = cute.make_tensor(kv_lens_ptr, cute.make_layout(batch))
        units = cute.make_tensor(units_ptr, cute.make_layout(num_units * UNIT_FIELDS))
        cta_off = cute.make_tensor(cta_off_ptr, cute.make_layout(num_ctas + 1))
        scale_qk = cute.make_tensor(scale_qk_ptr, cute.make_layout(1))
        scale_o = cute.make_tensor(scale_o_ptr, cute.make_layout(1))

        cta_group = tcgen05.CtaGroup.ONE
        K = OperandMajorMode.K
        MN = OperandMajorMode.MN
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, cta_group, self.qk_mma_tiler[:2]
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, MN, Float32, cta_group, self.pv_mma_tiler[:2], tcgen05.OperandSource.TMEM
        )
        # The K operand of one page (N = 32): the shape of one TMA box in shared memory.
        qk_box_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, cta_group, (M_TILE, PAGE)
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (qk_tiled_mma.thr_id.shape,)
        )

        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, F8, self.kv_stage
        )
        box_shape = cute.dice((M_TILE, PAGE, D), (None, 1, 1))
        box_shape = qk_box_mma.partition_shape_B(box_shape)
        box_atom = sm100_utils.make_smem_layout_atom(sm100_utils.SmemLayoutAtomKind.K_SW64, F8)
        box_smem_layout_staged = tcgen05.tile_to_mma_shape(
            box_atom, cute.append(box_shape, self.pages_per_tile * self.kv_stage), order=(1, 2, 3)
        )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        box_smem_layout = cute.select(box_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_kv, tma_tensor_kv = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, kv_boxes, box_smem_layout, (M_TILE, PAGE, D), qk_box_mma,
            self.cluster_layout_vmnk.shape,
        )  # fmt: skip
        self.kv_bytes = self.pages_per_tile * cute.size_in_bytes(F8, box_smem_layout)

        ni = self.ni

        @cute.struct
        class SharedStorage:
            kv_full: cute.struct.MemRange[Int64, self.kv_stage]
            kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
            s_full: cute.struct.MemRange[Int64, ni]
            s_empty: cute.struct.MemRange[Int64, ni]
            p_full: cute.struct.MemRange[Int64, ni]
            p_empty: cute.struct.MemRange[Int64, ni]
            q_ready: cute.struct.MemRange[Int64, ni]
            tmem_holding_buf: Int32
            sK: cute.struct.Align[
                cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            qk_box_mma,
            tma_atom_kv,
            tma_tensor_kv,
            o,
            q_ptr,
            table,
            cu_q,
            kv_lens,
            units,
            cta_off,
            part_o_ptr,
            part_ml_ptr,
            scale_qk,
            scale_o,
            table_stride_b,
            table_stride_kv,
            box_smem_layout_staged,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------ device side
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        qk_box_mma: cute.TiledMma,
        tma_atom_kv: cute.CopyAtom,
        mKV: cute.Tensor,
        mO: cute.Tensor,
        q_raw: cute.Pointer,
        table: cute.Tensor,
        cu_q: cute.Tensor,
        kv_lens: cute.Tensor,
        units: cute.Tensor,
        cta_off: cute.Tensor,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        scale_qk: cute.Tensor,
        scale_o: cute.Tensor,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        box_smem_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ni = self.ni

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_kv)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        s_empty = storage.s_empty.data_ptr()
        p_full = storage.p_full.data_ptr()
        p_empty = storage.p_empty.data_ptr()
        q_ready = storage.q_ready.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.kv_stage):
                    cute.arch.mbarrier_init(kv_full + i, 1)
                    # Released by both QK warps (K tiles) or twice by the P.V warp (V tiles).
                    cute.arch.mbarrier_init(kv_empty + i, 2)
                for i in cutlass.range_constexpr(ni):
                    cute.arch.mbarrier_init(s_full + i, 1)
                    cute.arch.mbarrier_init(s_empty + i, 4)
                    cute.arch.mbarrier_init(p_full + i, 4)
                    cute.arch.mbarrier_init(p_empty + i, 1)
                    cute.arch.mbarrier_init(q_ready + i, 4)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            arch=self.arch_str,
        )
        pipeline_init_arrive(is_relaxed=True)

        sBox = storage.sK.get_tensor(
            box_smem_layout_staged.outer, swizzle=box_smem_layout_staged.inner
        )
        ring_words = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), dtype=Int32),
            cute.make_layout(self.kv_stage * self.slot_words),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        gBox = cute.flat_divide(mKV, (PAGE, D))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_kv,
            0,
            cute.make_layout(1),
            cute.group_modes(sBox, 0, 3),
            cute.group_modes(qk_box_mma.get_slice(0).partition_B(gBox), 0, 3),
        )

        # Every role reads the unit list, cu_q / kv_lens (and the load warp Q, the table and the
        # pool) from here on, so every warp waits for the grids this launch depends on.
        cute.arch.griddepcontrol_wait()
        pipeline_init_wait()
        # The allocator rendezvous is a named barrier of the full CTA (only the allocator warp
        # executes the allocation itself).
        tmem.allocate(512)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)

        u_begin = cta_off[bidx]
        u_end = cta_off[bidx + 1]

        # //////////////////////////////////////////////////////////////// IDLE
        if warp_idx >= self.load_warp_id + 1 and warp_idx < self.softmax_warp0:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # //////////////////////////////////////////////////////////////// LOAD
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            lane = cute.arch.lane_idx()
            oob_box = cute.size(mKV, mode=[2])
            tpb = self.tiles_per_batch
            q_base = Int32(0)
            q_ph = Int32(1)
            kv_idx = Int32(0)
            kv_ph = Int32(1)
            for u in cutlass.range(u_begin, u_end, 1, unroll=1):
                b = units[u * UNIT_FIELDS + 0]
                hg = units[u * UNIT_FIELDS + 2]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                num_pages = (kv_len + PAGE - 1) // PAGE
                kvh = (hg * ni) // self.h_r
                # Page ids of key tiles [tpb * bj, tpb * (bj + 1)): one K id and one V id per lane;
                # the next batch is read one batch ahead of its use.
                bj = t0 // tpb
                kid, vid = self.load_page_ids(
                    table, b, bj, num_pages, lane, table_stride_b, table_stride_kv
                )
                kid_n, vid_n = self.load_page_ids(
                    table, b, bj + 1, num_pages, lane, table_stride_b, table_stride_kv
                )
                kv_ring = (tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty)
                # K(t0), then per tile t: K(t + 1), V(t) (the MMA warp's order).
                kv_idx, kv_ph = self.load_tile(kv_ring, kid, t0, kv_idx, kv_ph)
                for t in cutlass.range(t0, t1, 1, unroll=1):
                    if t // tpb != bj:
                        bj = t // tpb
                        kid = kid_n
                        vid = vid_n
                        kid_n, vid_n = self.load_page_ids(
                            table, b, bj + 1, num_pages, lane, table_stride_b, table_stride_kv
                        )
                    kid_next = cutlass.select_((t + 1) // tpb == bj, kid, kid_n)
                    if t + 1 < t1:
                        kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, t + 1, kv_idx, kv_ph)
                    kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)

        # //////////////////////////////////////////////////////////////// QK ISSUE
        # Warp 0 issues the QKs of instances 0 / 2 (S buffer 0), warp 3 those of 1 / 3 (buffer 1).
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.qk_issue(0, tmem_ptr.toint(), storage, units, u_begin, u_end,
                          (kv_full, kv_empty, s_full, s_empty, q_ready))
            cute.arch.griddepcontrol_launch_dependents()
            tmem.relinquish_alloc_permit()
            self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
        if warp_idx == self.qk_warp1_id:
            self.qk_issue(1, tmem_ptr.toint(), storage, units, u_begin, u_end,
                          (kv_full, kv_empty, s_full, s_empty, q_ready))

        # //////////////////////////////////////////////////////////////// P.V ISSUE
        if warp_idx == self.pv_warp_id:
            tmem_base = tmem_ptr.toint()
            lane = cute.arch.lane_idx()
            kv_desc0 = ((storage.sK.data_ptr().toint() & 0x3FFFF) >> 4) | 0x10000
            kv_idx = Int32(0)
            kv_ph = Int32(0)
            p_ph = Int32(0)
            for u in cutlass.range(u_begin, u_end, 1, unroll=1):
                b = units[u * UNIT_FIELDS + 0]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                last_tile = (kv_len - 1) // self.tile_n
                # Skip K(t0).
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                for t in cutlass.range(t0, t1, 1, unroll=1):
                    if t + 1 < t1:
                        # Skip K(t + 1).
                        kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                    v_slot = kv_idx
                    cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                    if t == last_tile:
                        # Zero the V rows past the request's last key (any bytes, see the record).
                        rows_valid = kv_len - t * self.tile_n
                        if rows_valid < self.tile_n:
                            n_words = (self.tile_n - rows_valid) * self.row_words
                            base = v_slot * self.slot_words + rows_valid * self.row_words
                            for w in cutlass.range(lane, n_words, 32, unroll=1):
                                ring_words[base + w] = Int32(0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                    v_lo = kv_desc0 + v_slot * self.kv_slot_desc
                    acc = cutlass.select_(t > t0, Int32(1), Int32(0))
                    for j in cutlass.range_constexpr(ni):
                        _mbar_wait_32ns(p_full + j, p_ph)
                        with cute.arch.elect_one():
                            _umma_pv(
                                tmem_base + (self.o_off + j * D),
                                tmem_base + (self.p_off + j * self.p_cols),
                                v_lo, acc, self.idesc_pv, self.tile_n // PAGE,
                            )  # fmt: skip
                            tcgen05.commit(p_empty + j)
                    p_ph ^= 1
                    self.commit(kv_empty + v_slot)
                    self.commit(kv_empty + v_slot)

        # //////////////////////////////////////////////////////////////// SOFTMAX
        if warp_idx >= self.softmax_warp0:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            self.softmax(
                (warp_idx - self.softmax_warp0) // 4,
                tidx % 128,
                tmem_ptr,
                qk_thr_mma,
                pv_thr_mma,
                (s_full, s_empty, p_full, p_empty, q_ready),
                (units, u_begin, u_end, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, q_raw),
                (scale_qk, scale_o),
            )
            self.tmem_dealloc_barrier.arrive()
        if (warp_idx > self.mma_warp_id) & (warp_idx < self.softmax_warp0):
            self.tmem_dealloc_barrier.arrive()
        return

    # ------------------------------------------------------------------ helpers
    @cute.jit
    def ring_advance(self, idx, ph, stages: int):
        idx += 1
        if idx == stages:
            idx = Int32(0)
            ph ^= 1
        return idx, ph

    @cute.jit
    def commit(self, mbar_ptr):
        with cute.arch.elect_one():
            tcgen05.commit(mbar_ptr)

    @cute.jit
    def qk_issue(self, jp: cutlass.Constexpr, tmem_base, storage, units, u_begin, u_end, bars):
        """QK issue of instances ``jp`` and ``jp + 2`` (pool buffer ``jp``): walks the unit list
        and the K tiles of the ring (K(t0), then per tile t: K(t + 1), V(t)) like the load warp,
        and releases each K slot with one of its two commits."""
        kv_full, kv_empty, s_full, s_empty, q_ready = bars
        kv_desc0 = ((storage.sK.data_ptr().toint() & 0x3FFFF) >> 4) | 0x10000
        q_ph = Int32(0)
        kv_idx = Int32(0)
        kv_ph = Int32(0)
        # S tiles of this CTA's earlier units (the softmax warps count the same).
        n0 = Int32(0)
        for u in cutlass.range(u_begin, u_end, 1, unroll=1):
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            # Q_j of this unit is in TMEM (softmax j wrote it after loading its last S tile of
            # the previous unit).
            _mbar_wait_32ns(q_ready + jp, q_ph)
            _mbar_wait_32ns(q_ready + (jp + 2), q_ph)
            q_ph ^= 1
            for t in cutlass.range(t0, t1, 1, unroll=1):
                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                k_slot = kv_idx
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                k_lo = kv_desc0 + k_slot * self.kv_slot_desc
                self.pool_qk(tmem_base, k_lo, s_full, s_empty, jp, n0 + t - t0)
                self.pool_qk(tmem_base, k_lo, s_full, s_empty, jp + 2, n0 + t - t0)
                self.commit(kv_empty + k_slot)
                # Skip V(t - 1) (t > t0); V(t1 - 1) follows the unit's last K.
                if t > t0:
                    kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
            n0 += t1 - t0

    @cute.jit
    def pool_qk(self, tmem_base, k_lo, s_full, s_empty, j: cutlass.Constexpr, m):
        """S_j(m) (Q_j from TMEM, K descriptor word ``k_lo``) into pool buffer ``j % 2`` once the
        buffer's previous tile was loaded (tile 4 m + j - 2: instance j + 2's tile m - 1, or
        instance j - 2's tile m); commits ``s_full[j]``. That load follows softmax j's load of
        S_j(m - 1) (its QK waited for it), so ``s_full[j]`` never runs two phases ahead. Phase -1
        of a fresh barrier (parity 1) counts as complete."""
        if cutlass.const_expr(j < 2):
            _mbar_wait_32ns(s_empty + (j + 2), (m + 1) & 1)
        else:
            _mbar_wait_32ns(s_empty + (j - 2), m & 1)
        with cute.arch.elect_one():
            _umma_qk_ts(tmem_base + (j % 2) * self.tile_n,
                        tmem_base + (self.q_off + j * (D // 4)), k_lo, self.idesc_qk)
            tcgen05.commit(s_full + j)

    @cute.jit
    def load_tile(self, kv_ring, ids, x, kv_idx, kv_ph):
        """Copy key tile ``x`` (K or V, by ``ids``) of the unit into ring slot ``kv_idx``."""
        tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty = kv_ring
        cute.arch.mbarrier_wait(kv_empty + kv_idx, kv_ph)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(kv_full + kv_idx, self.kv_bytes)
        for p in cutlass.range_constexpr(self.pages_per_tile):
            pid = cute.arch.shuffle_sync(ids, (x % self.tiles_per_batch) * self.pages_per_tile + p)
            box = cutlass.select_(pid >= 0, pid * self.num_kv_heads + kvh, oob_box)
            cute.copy(
                tma_atom_kv,
                tBgB[None, 0, 0, box],
                tBsB[None, kv_idx * self.pages_per_tile + p],
                tma_bar_ptr=kv_full + kv_idx,
            )
        return self.ring_advance(kv_idx, kv_ph, self.kv_stage)

    @cute.jit
    def load_page_ids(self, table, b, bj, num_pages, lane, stride_b, stride_kv):
        """Lane ``l``: the K and V blocks of page ``32 bj + l`` of request ``b``, -1 past its last
        page."""
        page = bj * IDS_PER_BATCH + lane
        kid = Int32(-1)
        vid = Int32(-1)
        if page < num_pages:
            kid = table[b * stride_b + page]
            vid = table[b * stride_b + stride_kv + page]
        return kid, vid

    @cute.jit
    def ex2(self, x):
        return cute.math.exp2(x, fastmath=True)

    # ------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, inst, row, tmem_ptr, qk_thr_mma, pv_thr_mma, bars, work, scales):
        """Softmax warpgroup of instance ``inst``; thread ``row`` owns TMEM lane / query row
        ``row`` of every unit."""
        s_full, s_empty, p_full, p_empty, q_ready = bars
        units, u_begin, u_end, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, q_raw = work
        total_q = cute.size(mO, mode=[0])
        p_full_j = p_full + inst
        p_empty_j = p_empty + inst
        n = self.tile_n
        tStS_fake = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        )
        # S pool buffer 0 (buffer b at + b * tile_n columns).
        tStS = cute.make_tensor(tmem_ptr, tStS_fake.layout)
        tOtO_fake = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        )
        tOtO = cute.make_tensor(tmem_ptr + (self.o_off + inst * D), tOtO_fake.layout)
        # S loads with the per-32-column max (tcgen05.ld.red.max).
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.LdRed32x32bOp(
                tcgen05.copy.Repetition(self.tile_n), redOp=tcgen05.TmemLoadRedOp.MAX
            ),
            Float32,
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
        thr_tmem_load = tiled_tmem_load.get_slice(row)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStS)
        cS = cute.make_identity_tensor((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        tScS = qk_thr_mma.partition_C(cS)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        # P_j (E4M3, tile_n / 4 columns) in its own columns.
        p_cols = self.p_cols
        tStS_P = cute.make_tensor(
            tmem_ptr + (self.p_off + inst * p_cols),
            cute.composition(tStS.layout, cute.make_layout((M_TILE, p_cols))),
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_cols)), Float32
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(row)
        tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_P)
        tScS_P = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((M_TILE, p_cols)))
        )
        tTMEM_STOREcP = thr_tmem_store.partition_S(tScS_P)
        n_chunks = cute.size(tTMEM_LOADtS, mode=[1])
        # Q_j (E4M3, 16 columns, the same lane-per-row layout as P): the A operand of QK_j.
        tStS_Q = cute.make_tensor(
            tmem_ptr + (self.q_off + inst * (D // 4)),
            cute.composition(tStS.layout, cute.make_layout((M_TILE, D // 4))),
        )
        tTMEM_STOREtQ = thr_tmem_store.partition_D(tStS_Q)

        scale = scales[0][0]
        scale_out = scales[1][0]
        atoms = (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
                 tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row)  # fmt: skip
        sbars = (s_full, s_empty, p_full_j, p_empty_j)
        # S tiles of this CTA's earlier units (the MMA warp counts the same); P.V completions
        # waited so far (parity).
        n0 = Int32(0)
        pe_ph = Int32(0)
        for u in cutlass.range(u_begin, u_end, 1, unroll=1):
            b = units[u * UNIT_FIELDS + 0]
            m = units[u * UNIT_FIELDS + 1]
            hg = units[u * UNIT_FIELDS + 2]
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            mode = units[u * UNIT_FIELDS + 5]
            slot = units[u * UNIT_FIELDS + 6]
            q0 = cu_q[b]
            q_len = cu_q[b + 1] - q0
            kv_len = kv_lens[b]
            off = kv_len - q_len
            r_req = m * M_TILE + row
            # Q row of this thread (64 bytes) into its TMEM lane of Q_j; rows past the tensor are
            # zero (rows past the request belong to the next one and are never stored). Every
            # QK_j of the previous unit has completed: its S tiles were all loaded.
            rQ = cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32)
            rQ_i32 = cute.make_tensor(cute.recast_ptr(rQ.iterator, dtype=Int32),
                                      cute.make_layout(D // 4))
            q_row = q0 + r_req
            if q_row < total_q:
                src = cute.make_tensor(
                    cute.recast_ptr(
                        (q_raw + (q_row * self.num_heads + hg * self.ni + inst) * D).align(16),
                        dtype=Int32,
                    ),
                    cute.make_layout(D // 4),
                )
                cute.autovec_copy(src, rQ_i32)
            else:
                for i in cutlass.range_constexpr(D // 4):
                    rQ_i32[i] = Int32(0)
            cute.copy(tiled_tmem_store, rQ, tTMEM_STOREtQ)
            cute.arch.fence_view_async_tmem_store()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(q_ready + inst)
            # Row r keeps keys k <= min(off + r, kv_len - 1); tiles from first_masked on need it.
            key_limit = cutlass.min(off + r_req, kv_len - 1)
            first_masked = (off + m * M_TILE + 1) // n
            t_mid = cutlass.max(t0, cutlass.min(t1, first_masked))
            row_max = -Float32.inf
            row_sum = Float32(0.0)
            if t0 < t_mid:
                row_max, row_sum, pe_ph = self.softmax_step(
                    False, True, t0, key_limit, row_max, row_sum, n0, pe_ph, scale,
                    inst, sbars, atoms,
                )  # fmt: skip
                for t in cutlass.range(t0 + 1, t_mid, 1, unroll=2):
                    row_max, row_sum, pe_ph = self.softmax_step(
                        False, False, t, key_limit, row_max, row_sum,
                        n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                    )  # fmt: skip
            masked_begin = t_mid
            if t0 == t_mid:
                row_max, row_sum, pe_ph = self.softmax_step(
                    True, True, t0, key_limit, row_max, row_sum, n0, pe_ph, scale,
                    inst, sbars, atoms,
                )  # fmt: skip
                masked_begin = t0 + 1
            for t in cutlass.range(masked_begin, t1, 1, unroll=2):
                row_max, row_sum, pe_ph = self.softmax_step(
                    True, False, t, key_limit, row_max, row_sum,
                    n0 + t - t0, pe_ph, scale, inst, sbars, atoms,
                )  # fmt: skip
            # Drain: the unit's last P.V of this instance has completed.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            n0 += t1 - t0
            head = hg * self.ni + inst
            r_local = row
            row_ok = m * M_TILE + r_local < q_len
            inv = Float32(0.0)
            if row_sum > Float32(0.0):
                inv = Float32(1.0) / row_sum
            if mode == 0:
                o_row = mO.iterator + ((q0 + m * M_TILE + r_local) * self.num_heads + head) * D
                self.store_o(pv_thr_mma, tOtO, o_row, scale_out * inv, row_ok, row)
            else:
                prow = (slot * self.ni + inst) * M_TILE + r_local
                self.store_partial(pv_thr_mma, tOtO, part_o_ptr + prow * D, scale_out * inv, row)
                ml = cute.make_tensor(part_ml_ptr + prow * 2, cute.make_layout(2))
                ml[0] = row_max * scale
                ml[1] = row_sum

    @cute.jit
    def softmax_step(
        self,
        masked: cutlass.Constexpr,
        is_first: cutlass.Constexpr,
        t,
        key_limit,
        row_max,
        row_sum,
        n_step,
        pe_ph,
        scale,
        inst,
        bars,
        atoms,
    ):
        s_full, s_empty, p_full_j, p_empty_j = bars
        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row) = atoms  # fmt: skip
        n = self.tile_n
        # Instance j's S tiles are in pool buffer j % 2.
        sb = inst % self.nsb
        cute.arch.mbarrier_wait(s_full + inst, n_step & 1)
        rS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, Float32)
        rMax = cute.make_rmem_tensor(cute.make_layout((1, n_chunks)), Float32)
        tS = cute.make_tensor(tTMEM_LOADtS.iterator + sb * n, tTMEM_LOADtS.layout)
        for c in cutlass.range_constexpr(n_chunks):
            cute.copy_atom_call(
                tiled_tmem_load, tS[None, c, 0, 0], (rS[None, c, 0, 0], rMax[None, c])
            )
        cute.arch.fence_view_async_tmem_load()
        # The buffer is free for the next QK once every warp of the group has loaded it (one
        # arrival per warp after its tcgen05.wait::ld).
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(s_empty + inst)
        tile_max = -Float32.inf
        if cutlass.const_expr(masked):
            # Register i of a 32x32b TMEM load holds column i of this thread's row.
            lim = key_limit - t * n
            for i in cutlass.range_constexpr(cute.size(rS)):
                rS[i] = cutlass.select_(lim < i, -Float32.inf, rS[i])
            tile_max = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        else:
            tile_max = rMax.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        old_max = row_max
        new_max = cute.arch.fmax(tile_max, row_max)
        if new_max == -Float32.inf:
            new_max = Float32(0.0)
        acc_log2 = scale * (old_max - new_max)
        neg = (Float32(0.0) - new_max) * scale + Float32(P_PRESCALE_LOG2)
        # The served row sum: (l * c / 2, l * c / 2), then the tile's exponentials, then the pair's sum.
        corr = cute.math.exp2(acc_log2, fastmath=True)
        half = corr * Float32(0.5)
        sum2 = (row_sum * half, row_sum * half)
        rP = cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32)
        rP_i32 = cute.recast_tensor(rP, Int32)
        for i in cutlass.range_constexpr(0, cute.size(rS), 4):
            a0, a1 = cute.arch.fma_packed_f32x2((rS[i], rS[i + 1]), (scale, scale), (neg, neg))
            a2, a3 = cute.arch.fma_packed_f32x2((rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg))
            e0 = self.ex2(a0)
            e1 = self.ex2(a1)
            e2 = self.ex2(a2)
            e3 = self.ex2(a3)
            sum2 = cute.arch.add_packed_f32x2(sum2, (e0, e1))
            sum2 = cute.arch.add_packed_f32x2(sum2, (e2, e3))
            rP_i32[i // 4] = _cvt_f32x4_to_e4m3x4(e0, e1, e2, e3)
        if not is_first:
            # P.V of the previous step has completed: O is stable and P_j may be overwritten.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            if cute.arch.vote_ballot_sync(old_max != new_max) != 0:
                self.rescale_o(pv_thr_mma, tOtO, corr, row)
        cute.copy(tiled_tmem_store, rP, tTMEM_STOREtP)
        cute.arch.fence_view_async_tmem_store()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(p_full_j)
        return new_max, sum2[0] + sum2[1], pe_ph

    @cute.jit
    def rescale_o(self, thr_mma, tOtO, scale, row):
        """O *= scale for this thread's row (``rescale_cols`` columns at a time through registers)."""
        corr = self.rescale_cols
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        st_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        tiled_st = tcgen05.make_tmem_copy(st_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        thr_st = tiled_st.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        tSTtO = thr_st.partition_D(tOtO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            cute.copy(tiled_st, r, cute.make_tensor(tSTtO.iterator + i * corr, tSTtO.layout))

    @cute.jit
    def store_o(self, thr_mma, tOtO, dst_ptr, scale, row_ok, row):
        """O * scale to BF16 into this thread's 64-element output row at ``dst_ptr`` (16 columns
        per TMEM load, 32-byte row pieces)."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            rb = cute.make_rmem_tensor(cute.make_layout(corr), BF16)
            rb.store(r.load().to(BF16))
            if row_ok:
                # A row starts at a multiple of 64 elements (128 B), a piece at 32 B.
                dst = cute.make_tensor((dst_ptr + i * corr).align(32), cute.make_layout(corr))
                cute.autovec_copy(rb, dst)
        # Every O read of this unit is complete before this thread's next P commit.
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def store_partial(self, thr_mma, tOtO, dst_ptr, scale, row):
        """O * scale in fp32 to this thread's 64-float workspace row at ``dst_ptr``."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            dst = cute.make_tensor(dst_ptr + i * corr, cute.make_layout(r.shape))
            cute.autovec_copy(r, dst)
        cute.arch.fence_view_async_tmem_load()
