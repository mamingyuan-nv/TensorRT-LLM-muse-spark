# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Swap-AB gather grouped GEMM with TRTLLM-gen's gated SwiGLU + NVFP4 quantization epilogue (MoE FC1).

The FC1 of ``Sm100BlockScaledContiguousGatherGroupedGemmKernel`` in its ``trtllm_gen_gated_layout`` mode (gather of the
dispatched rows through ``permuted_idx_to_expanded_idx``, gated weights in TRTLLM-gen's FC1 layout, TRTLLM-gen's
SwiGLU and NVFP4 arithmetic) with the operands swapped:

- A (MMA M) = the gated weights w1 [L, N_gated, K] and their 128x4-swizzled block scales, loaded by TMA (warp 9);
- B (MMA N) = the permuted rows: row p of an N tile is dispatched row ``permuted_idx_to_expanded_idx[p] // top_k``,
  gathered with LDGSTS by warps 4-7 together with its linear block scales (into the 32x4x4 scale atom); under 2-CTA
  MMAs warp 11 forwards their completion to the leader CTA;
- every element is the K = 64 block-scaled MMA (tcgen05 mxf4nvf4) over K in order, as in the served kernel.

Epilogue (warps 0-3): the accumulator row (TMEM lane) is a stored weight row. TRTLLM-gen's gated layout puts 16
intermediate outputs in every 32 stored rows (rows 0-7 up of the even outputs, 8-15 their gate, 16-23 up of the odd
outputs, 24-31 their gate), i.e. one warp's 32 lanes hold one 16-element NVFP4 block for every row (token). Each warp
transposes its 32 x 32 subtile through shared memory so that thread j holds the block's 32 accumulators of token j,
then applies the served kernel's SwiGLU and quantization arithmetic to its 16 outputs and stores 8 bytes of h and one
block scale (128x4-swizzled h_sf), the layout the served FC2 reads. Rows past the tile's limit are not written.
"""

from typing import Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir.dialects import math
from cutlass.cute.nvgpu import cpasync, tcgen05

from .custom_pipeline import PipelineCpAsyncUmma
from .utils import TRTLLM_ENABLE_PDL, fmin, griddepcontrol_launch_dependents, griddepcontrol_wait


class Sm100BlockScaledContiguousGatherGroupedGemmSwapABFC1Kernel:
    """See the module docstring.

    :param mma_tiler_mn: (M over gated weight rows: 256 (2-CTA) or 128, N over permuted rows: 128).
    :param cluster_shape_mn: (2, 1) for M 256, (1, 1) for M 128.
    :param topk: experts per token (row p gathers dispatched row ``permuted_idx_to_expanded_idx[p] // topk``).
    :param group_tile_n: rows per ``tile_idx_to_group_idx`` entry (moe_sort's tile), a multiple of the N tile.
    """

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        topk: int,
        group_tile_n: int = 128,
        debug_epi: int = 0,
    ):
        assert sf_vec_size == 16
        assert mma_tiler_mn[0] in (128, 256) and mma_tiler_mn[1] == 128, mma_tiler_mn
        assert cluster_shape_mn == (mma_tiler_mn[0] // 128, 1), cluster_shape_mn
        assert group_tile_n % mma_tiler_mn[1] == 0
        self.sf_vec_size = sf_vec_size
        self.topk = topk
        self.group_tile_n = group_tile_n
        # measurement only: 1 = the epilogue loads the accumulators and writes nothing
        self.debug_epi = debug_epi
        self.acc_dtype = cutlass.Float32
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.raster_along_m = True

        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.ldgsts_b_warp_id = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.tma_a_warp_id = 9
        self.sched_warp_id = 10
        self.sync_transform_warp_id = 11
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * 12
        warps_wo_sched = 4 + 1 + 1 + 4 + (1 if self.use_2cta_instrs else 0)
        self.threads_wo_sched = self.threads_per_warp * warps_wo_sched
        self.num_tile_info_fields = 5

        self.cta_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads_per_cta)
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * len(self.epilog_warp_id)
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=3, num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id))
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(barrier_id=4, num_threads=self.threads_per_warp)
        self.num_smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512
        # epilogue transpose scratch: per warp 32 tokens x 32 stored rows fp32, 16-byte chunks XOR-swizzled by token
        # (conflict-free 4-byte writes per token, conflict-free 16-byte reads per row)
        self.scratch_row = 32
        self.scratch_elems_per_warp = 32 * self.scratch_row

    def _setup_attributes(self):
        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.sf_dtype, self.sf_vec_size,
            self.cta_group, self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.sf_dtype, self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE, self.mma_inst_shape_mn_sfb,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], mma_inst_shape_k * mma_inst_tile_k)
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0], self.mma_inst_shape_mn_sfb[1], mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape), self.mma_tiler[1], self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape), self.mma_tiler_sfb[1], self.mma_tiler_sfb[2],
        )
        # B rows held by one CTA (the 2-CTA MMA splits N between the pair)
        self.b_rows_per_cta = self.cta_tile_shape_mnk[1] // cute.size(tiled_mma.thr_id.shape)
        assert self.cta_tile_shape_mnk[0] == 128 and self.cta_tile_shape_mnk[2] == 256
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        # epilogue subtile: the CTA's 128 accumulator rows x 32 columns (32x32b TMEM loads)
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, self.use_2cta_instrs, utils.LayoutEnum.COL_MAJOR, cutlass.BFloat16
        )
        self.epi_tile_n = cute.size(self.epi_tile[1])
        assert self.epi_tile_n == 32 and cute.size(self.epi_tile[0]) == 128

        self.num_acc_stage = 2
        self.num_tile_stage = 2
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        ab_bytes_per_stage = (
            cute.size_in_bytes(self.a_dtype, self.a_smem_layout_staged)
            + cute.size_in_bytes(self.b_dtype, self.b_smem_layout_staged)
            + cute.size_in_bytes(self.sf_dtype, self.sfa_smem_layout_staged)
            + cute.size_in_bytes(self.sf_dtype, self.sfb_smem_layout_staged)
        )
        scratch_bytes = 4 * self.scratch_elems_per_warp * 4
        self.num_ab_stage = (self.num_smem_capacity - 1024 - scratch_bytes - 1024) // ab_bytes_per_stage
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        # the gather writes B rows (128 bytes each) and block scales (2048 bytes per 128 rows) at fixed offsets
        self.b_stage_elems = self.b_rows_per_cta * self.cta_tile_shape_mnk[2]
        self.sfb_stage_bytes = self.cta_tile_shape_mnk_sfb[1] * (self.cta_tile_shape_mnk[2] // self.sf_vec_size)
        assert cute.cosize(self.b_smem_layout_staged.outer) == self.b_stage_elems * self.num_ab_stage
        assert cute.cosize(self.sfb_smem_layout_staged) == self.sfb_stage_bytes * self.num_ab_stage

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * mma_inst_tile_k
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        c_sf: cute.Tensor,
        tile_idx_to_group_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        token_id_mapping: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        alpha: cute.Tensor,
        num_rows: cutlass.Int64,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        self.sf_dtype: Type[cutlass.Numeric] = sfa.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        # B is gathered row by row (K-major rows of the dispatched tensor)
        self.b_major_mode = self.a_major_mode
        self._setup_attributes()

        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa = cute.make_tensor(sfa.iterator, sfa_layout)

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.sf_dtype, self.sf_vec_size,
            self.cta_group, self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.sf_dtype, self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE, self.mma_inst_shape_mn_sfb,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op, sfa, sfa_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + sfa_copy_size) * atom_thr_size

        # tiles: M over the weight rows, N over the permuted rows; raster along M (an N tile's M tiles adjacent)
        c_coord = cute.make_identity_tensor((a.shape[0], num_rows, 1))
        gc = cute.zipped_divide(c_coord, tiler=(self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]))
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        self.tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, (*self.cluster_shape_mn, 1), raster_along_m=self.raster_along_m
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(self.tile_sched_params, max_active_clusters)

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            sInfo: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, self.num_tile_info_fields * self.num_tile_stage], 1
            ]
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            b_sync_transform_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_tile_stage * 2]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sScratch: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 4 * self.scratch_elems_per_warp], 16
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sfa,
            tma_tensor_sfa,
            b,
            sfb,
            c,
            c_sf,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            token_id_mapping,
            num_non_exiting_tiles,
            alpha,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=TRTLLM_ENABLE_PDL,
        )
        return

    def mainloop_s2t_copy_and_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        mB: cute.Tensor,
        mSFB: cute.Tensor,
        mC: cute.Tensor,
        mCSF: cute.Tensor,
        tile_idx_to_group_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        token_id_mapping: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        alpha: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        if warp_idx == self.tma_a_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # A (weights) + SFA by TMA
        a_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        # B (gathered rows) + SFB by LDGSTS (warps 4-7)
        b_pipeline = PipelineCpAsyncUmma.create(
            barrier_storage=storage.b_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * 4),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        if cutlass.const_expr(self.use_2cta_instrs):
            b_sync_transform_pipeline = pipeline.PipelineAsyncUmma.create(
                barrier_storage=storage.b_sync_transform_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * cute.size(cluster_layout_vmnk, mode=[0])
                ),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                len(self.epilog_warp_id) * self.threads_per_warp * (2 if use_2cta_instrs else 1),
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.tile_info_mbar_ptr.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_wo_sched),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )

        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        info_layout = cute.make_layout(
            (self.num_tile_info_fields, self.num_tile_stage), stride=(1, self.num_tile_info_fields)
        )
        sInfo = storage.sInfo.get_tensor(info_layout)
        sScratch = storage.sScratch.get_tensor(cute.make_layout((4 * self.scratch_elems_per_warp,)))

        a_full_mcast_mask = None
        sfa_full_mcast_mask = None
        if cutlass.const_expr(use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )

        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, block_in_cluster_coord_vmnk[2], a_cta_layout,
            cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, block_in_cluster_coord_vmnk[2], a_cta_layout,
            cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        griddepcontrol_wait()

        #
        # Scheduler warp: N tiles (one group each) slow, M tiles fast; stops at the first N tile past the valid ones
        #
        if warp_idx == self.sched_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            tile_info_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_tile_stage
            )
            num_valid_tiles = num_non_exiting_tiles[0]
            is_continue = cutlass.Boolean(1)
            while work_tile.is_valid_tile and is_continue:
                cur_tile_coord = work_tile.tile_idx
                tile_idx = cur_tile_coord[1] // (self.group_tile_n // self.cta_tile_shape_mnk[1])
                if tile_idx < num_valid_tiles:
                    expert_idx = tile_idx_to_group_idx[tile_idx]
                    mn_limit = tile_idx_to_mn_limit[tile_idx]
                    tile_info_pipeline.producer_acquire(tile_info_producer_state)
                    with cute.arch.elect_one():
                        sInfo[(0, tile_info_producer_state.index)] = cur_tile_coord[0]
                        sInfo[(1, tile_info_producer_state.index)] = cur_tile_coord[1]
                        sInfo[(2, tile_info_producer_state.index)] = expert_idx
                        sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(work_tile.is_valid_tile)
                        sInfo[(4, tile_info_producer_state.index)] = mn_limit
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self.sched_sync_barrier.arrive_and_wait()
                    tile_info_pipeline.producer_commit(tile_info_producer_state)
                    tile_info_producer_state.advance()
                else:
                    is_continue = cutlass.Boolean(0)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            with cute.arch.elect_one():
                sInfo[(0, tile_info_producer_state.index)] = work_tile.tile_idx[0]
                sInfo[(1, tile_info_producer_state.index)] = work_tile.tile_idx[1]
                sInfo[(2, tile_info_producer_state.index)] = -1
                sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(4, tile_info_producer_state.index)] = -1
            cute.arch.fence_proxy("async.shared", space="cta")
            self.sched_sync_barrier.arrive_and_wait()
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        #
        # LDGSTS warps (4-7): gather this CTA's B rows (b_rows_per_cta x 128 bytes per k-tile) and the block scales of
        # all the tile's rows (16 bytes per row per k-tile, into the 32x4x4 scale atom)
        #
        if warp_idx <= self.ldgsts_b_warp_id[-1] and warp_idx >= self.ldgsts_b_warp_id[0]:
            b_atom_copy = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                mB.element_type,
                num_bits_per_copy=128,
            )
            sfb_atom_copy = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), mSFB.element_type, num_bits_per_copy=32
            )
            t128 = tidx % 128
            k_tile_elems = self.cta_tile_shape_mnk[2]
            b_iters = self.b_rows_per_cta // 16
            # B rows of this CTA in smem: (rows, k-tile elements, stage), 128B-swizzled through the iterator
            sB_tiled = cute.make_tensor(
                sB.iterator,
                layout=cute.make_layout(
                    (self.b_rows_per_cta, k_tile_elems, self.num_ab_stage),
                    stride=(k_tile_elems, 1, self.b_stage_elems),
                ),
            )
            sSFB_flat = cute.make_tensor(
                sSFB.iterator, cute.make_layout((self.sfb_stage_bytes, self.num_ab_stage), stride=(1, self.sfb_stage_bytes))
            )
            b_row_stride = cute.size(mB, mode=[1])
            sf_row_stride = cute.size(mSFB, mode=[1])

            b_token_offset = cute.make_rmem_tensor(cute.make_layout((b_iters,)), cutlass.Int32)
            b_pred = cute.make_rmem_tensor(cute.make_layout((b_iters,)), cutlass.Boolean)
            sfb_pred = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)

            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            b_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_ab_stage)
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((self.num_tile_info_fields,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                n_row0 = tile_info[1] * self.cta_tile_shape_mnk[1]
                b_row0 = n_row0 + mma_tile_coord_v * self.b_rows_per_cta
                for i in cutlass.range_constexpr(b_iters):
                    r = b_row0 + t128 // 8 + 16 * i
                    valid = r < tile_info[4]
                    b_pred[i] = valid
                    b_token_offset[i] = 0
                    if valid:
                        b_token_offset[i] = token_id_mapping[r] // self.topk
                # block scales: thread t owns tile row rs (all rows of the N tile)
                rs = 8 * (t128 // 32) + 32 * ((t128 % 32) // 8) + (t128 % 8)
                sf_valid = n_row0 + rs < tile_info[4]
                sfb_pred[0] = sf_valid
                sf_token = cutlass.Int32(0)
                if sf_valid:
                    sf_token = token_id_mapping[n_row0 + rs] // self.topk
                sf_smem_row_off = (rs % 32) * 16 + (rs // 32) * 4

                b_producer_state.reset_count()
                peek_b_empty_status = cutlass.Boolean(1)
                if b_producer_state.count < k_tile_cnt:
                    peek_b_empty_status = b_pipeline.producer_try_acquire(b_producer_state)

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    b_pipeline.producer_acquire(b_producer_state, peek_b_empty_status)
                    k_elem0 = b_producer_state.count * k_tile_elems
                    for i in cutlass.range_constexpr(b_iters):
                        g_off = cute.assume(
                            b_token_offset[i] * b_row_stride + k_elem0 + (t128 % 8) * 32, divby=32
                        )
                        gsrc = cute.make_tensor(mB.iterator + g_off, layout=cute.make_layout((32,)))
                        s_off = cute.assume(
                            cute.crd2idx(
                                (t128 // 8 + 16 * i, (t128 % 8) * 32, b_producer_state.index), sB_tiled.layout
                            ),
                            divby=32,
                        )
                        sdst = cute.make_tensor(sB_tiled.iterator + s_off, layout=cute.make_layout((32,)))
                        pred_i = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)
                        pred_i[0] = b_pred[i]
                        cute.copy_atom_call(b_atom_copy, gsrc, sdst, pred=pred_i)
                    for i in cutlass.range_constexpr(4):
                        kb = ((t128 % 32) // 8) ^ i
                        g_sf_off = cute.assume(
                            sf_token * sf_row_stride + b_producer_state.count * 16 + 4 * kb, divby=4
                        )
                        gsf = cute.make_tensor(mSFB.iterator + g_sf_off, cute.make_layout((4,)))
                        s_sf_off = cute.assume(
                            b_producer_state.index * self.sfb_stage_bytes + 512 * kb + sf_smem_row_off, divby=4
                        )
                        ssf = cute.make_tensor(sSFB_flat.iterator + s_sf_off, cute.make_layout((4,)))
                        cute.copy_atom_call(sfb_atom_copy, gsf, ssf, pred=sfb_pred)
                    b_pipeline.producer_commit(b_producer_state)
                    b_producer_state.advance()
                    peek_b_empty_status = cutlass.Boolean(1)
                    if b_producer_state.count < k_tile_cnt:
                        peek_b_empty_status = b_pipeline.producer_try_acquire(b_producer_state)

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            b_pipeline.producer_tail(b_producer_state)

        #
        # B sync transform warp (11, 2-CTA): forwards this CTA's gather completion to the leader CTA
        #
        if warp_idx == self.sync_transform_warp_id:
            if cutlass.const_expr(self.use_2cta_instrs):
                b_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
                b_sync_transform_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                tile_info_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_tile_stage
                )
                tile_info = cute.make_rmem_tensor((self.num_tile_info_fields,), cutlass.Int32)
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
                while is_valid_tile:
                    b_consumer_state.reset_count()
                    peek_b_full_status = cutlass.Boolean(1)
                    if b_consumer_state.count < k_tile_cnt:
                        peek_b_full_status = b_pipeline.consumer_try_wait(b_consumer_state)
                    b_sync_transform_producer_state.reset_count()
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        b_pipeline.consumer_wait(b_consumer_state, peek_b_full_status)
                        b_sync_transform_pipeline.producer_commit(b_sync_transform_producer_state)
                        b_sync_transform_producer_state.advance()
                        b_consumer_state.advance()
                        peek_b_full_status = cutlass.Boolean(1)
                        if b_consumer_state.count < k_tile_cnt:
                            peek_b_full_status = b_pipeline.consumer_try_wait(b_consumer_state)
                    tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                    tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                    is_valid_tile = tile_info[3] == 1
                    cute.arch.fence_proxy("async.shared", space="cta")
                    tile_info_pipeline.consumer_release(tile_info_consumer_state)
                    tile_info_consumer_state.advance()
                b_sync_transform_pipeline.producer_tail(b_sync_transform_producer_state)

        #
        # TMA warp (9): A (weights) and SFA of the tile's group
        #
        if warp_idx == self.tma_a_warp_id:
            a_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_ab_stage)
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((self.num_tile_info_fields,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            while is_valid_tile:
                mma_tile_m = tile_info[0] // cute.size(tiled_mma.thr_id.shape)
                expert_idx = tile_info[2]
                tAgA_slice = tAgA[(None, mma_tile_m, None, expert_idx)]
                tAgSFA_slice = tAgSFA[(None, mma_tile_m, None, expert_idx)]
                a_producer_state.reset_count()
                peek_a_empty_status = cutlass.Boolean(1)
                if a_producer_state.count < k_tile_cnt:
                    peek_a_empty_status = a_pipeline.producer_try_acquire(a_producer_state)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    a_pipeline.producer_acquire(a_producer_state, peek_a_empty_status)
                    tma_bar = a_pipeline.producer_get_barrier(a_producer_state)
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, a_producer_state.count)],
                        tAsA[(None, a_producer_state.index)],
                        tma_bar_ptr=tma_bar,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, a_producer_state.count)],
                        tAsSFA[(None, a_producer_state.index)],
                        tma_bar_ptr=tma_bar,
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    a_producer_state.advance()
                    peek_a_empty_status = cutlass.Boolean(1)
                    if a_producer_state.count < k_tile_cnt:
                        peek_a_empty_status = a_pipeline.producer_try_acquire(a_producer_state)
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            a_pipeline.producer_tail(a_producer_state)

        #
        # MMA warp (8)
        #
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = self.mainloop_s2t_copy_and_partition(
                sSFA, tCtSFA
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = self.mainloop_s2t_copy_and_partition(
                sSFB, tCtSFB
            )

            if cutlass.const_expr(self.use_2cta_instrs):
                b_sync_transform_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_ab_stage
                )
            b_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            a_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((self.num_tile_info_fields,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                if cutlass.const_expr(self.use_2cta_instrs):
                    b_sync_transform_consumer_state.reset_count()
                    peek_b_sync_full_status = cutlass.Boolean(1)
                    if b_sync_transform_consumer_state.count < k_tile_cnt and is_leader_cta:
                        peek_b_sync_full_status = b_sync_transform_pipeline.consumer_try_wait(
                            b_sync_transform_consumer_state
                        )
                    b_consumer_state.reset_count()
                else:
                    b_consumer_state.reset_count()
                    peek_b_full_status = cutlass.Boolean(1)
                    if b_consumer_state.count < k_tile_cnt:
                        peek_b_full_status = b_pipeline.consumer_try_wait(b_consumer_state)
                a_consumer_state.reset_count()
                peek_a_full_status = cutlass.Boolean(1)
                if a_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_a_full_status = a_pipeline.consumer_try_wait(a_consumer_state)

                acc_stage_index = acc_producer_state.index
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                for k_tile in cutlass.range(k_tile_cnt):
                    if is_leader_cta:
                        if cutlass.const_expr(self.use_2cta_instrs):
                            b_sync_transform_pipeline.consumer_wait(
                                b_sync_transform_consumer_state, peek_b_sync_full_status
                            )
                        else:
                            b_pipeline.consumer_wait(b_consumer_state, peek_b_full_status)
                        a_pipeline.consumer_wait(a_consumer_state, peek_a_full_status)

                        s2t_stage_coord = (None, None, None, None, a_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t[s2t_stage_coord], tCtSFA_compact_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[s2t_stage_coord], tCtSFB_compact_s2t)
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_coord = (None, None, kblock_idx, a_consumer_state.index)
                            sf_kblock_coord = (None, None, kblock_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kblock_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_kblock_coord].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblock_coord], tCrB[kblock_coord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        b_pipeline.consumer_release(b_consumer_state)
                        if cutlass.const_expr(self.use_2cta_instrs):
                            b_sync_transform_pipeline.consumer_release(b_sync_transform_consumer_state)
                        a_pipeline.consumer_release(a_consumer_state)

                    if cutlass.const_expr(self.use_2cta_instrs):
                        b_sync_transform_consumer_state.advance()
                        peek_b_sync_full_status = cutlass.Boolean(1)
                        if b_sync_transform_consumer_state.count < k_tile_cnt:
                            if is_leader_cta:
                                peek_b_sync_full_status = b_sync_transform_pipeline.consumer_try_wait(
                                    b_sync_transform_consumer_state
                                )
                        b_consumer_state.advance()
                    else:
                        b_consumer_state.advance()
                        peek_b_full_status = cutlass.Boolean(1)
                        if b_consumer_state.count < k_tile_cnt:
                            peek_b_full_status = b_pipeline.consumer_try_wait(b_consumer_state)
                    a_consumer_state.advance()
                    peek_a_full_status = cutlass.Boolean(1)
                    if a_consumer_state.count < k_tile_cnt:
                        if is_leader_cta:
                            peek_a_full_status = a_pipeline.consumer_try_wait(a_consumer_state)

                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Epilogue warps (0-3)
        #
        if warp_idx <= self.epilog_warp_id[-1]:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = tidx % 128
            lane = tidx % 32
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(self.epi_tile_n), tcgen05.Pack.NONE), self.acc_dtype
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            cEpi = cute.make_identity_tensor(cute.product_each(cute.shape(epi_tile)))
            tTR_rAcc = cute.make_rmem_tensor(thr_copy_t2r.partition_D(cEpi).shape, self.acc_dtype)

            # this warp's transpose scratch: [token (32)][stored row (32), padded to 33]
            scratch_base = warp_idx * self.scratch_elems_per_warp
            rRow = cute.make_rmem_tensor(cute.make_layout((32,)), self.acc_dtype)
            rUp = cute.make_rmem_tensor(cute.make_layout((16,)), self.acc_dtype)
            rGate = cute.make_rmem_tensor(cute.make_layout((16,)), self.acc_dtype)
            tCompute = cute.make_rmem_tensor(cute.make_layout((16,)), self.acc_dtype)
            rSF = cute.make_rmem_tensor(cute.make_layout((2,)), self.acc_dtype)
            rSF8 = cute.make_rmem_tensor(cute.make_layout((2,)), self.sf_dtype)
            rQ = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Float4E2M1FN)
            rQ64 = cute.recast_tensor(rQ, cutlass.Int64)
            rSF8u = cute.recast_tensor(rSF8, cutlass.Uint8)
            fp32_max = cutlass.Float32(3.40282346638528859812e38)
            rcp_limit = 1 / 6.0

            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            tile_info = cute.make_rmem_tensor((self.num_tile_info_fields,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                expert_idx = tile_info[2]
                scale_gate = alpha[(expert_idx, 0)]
                scale_c = alpha[(expert_idx, 1)]
                # 32-row block of stored weight rows this warp holds -> outputs [16 blk, 16 blk + 16)
                blk = tile_info[0] * (self.cta_tile_shape_mnk[0] // 32) + warp_idx
                row0 = tile_info[1] * self.cta_tile_shape_mnk[1]
                row_limit = tile_info[4] - row0

                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
                acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                for subtile_idx in cutlass.range(subtile_cnt):
                    live = subtile_idx * self.epi_tile_n < row_limit
                    if cutlass.const_expr(self.debug_epi == 1):
                        if live:
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                            live = cutlass.Boolean(False)
                    if live:
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
                        # transpose: thread (stored row lane) -> scratch[token][lane], 16-byte chunk (lane // 4) of token j
                        # at chunk (lane // 4) ^ (j % 8)
                        cute.arch.sync_warp()
                        for j in cutlass.range_constexpr(self.epi_tile_n):
                            sScratch[
                                scratch_base + j * self.scratch_row + (((lane // 4) ^ (j % 8)) * 4) + (lane % 4)
                            ] = tTR_rAcc[j]
                        cute.arch.sync_warp()
                        # thread lane = token: its 32 stored rows (8 x 16-byte reads)
                        for c in cutlass.range_constexpr(8):
                            chunk_off = cute.assume(
                                scratch_base + lane * self.scratch_row + ((c ^ (lane % 8)) * 4), divby=4
                            )
                            vchunk = cute.make_tensor(
                                sScratch.iterator + chunk_off, cute.make_layout((4,))
                            ).load()
                            for e in cutlass.range_constexpr(4):
                                rRow[4 * c + e] = vchunk[e]
                        # up / gate of the block's 16 outputs (output 2 kk + o: up at stored row 16 o + kk, gate 8
                        # rows later)
                        for jj in cutlass.range_constexpr(16):
                            kk = jj // 2
                            o = jj % 2
                            rUp[jj] = rRow[16 * o + kk]
                            rGate[jj] = rRow[16 * o + kk + 8]
                        self._apply_trtllm_gen_swiglu_epilogue(rUp.load(), rGate.load(), scale_gate, tCompute)

                        # TRTLLM-gen NVFP4: SF = e4m3((amax * scale_c) * (1/6)); q = (x * rcp(SF)) * scale_c
                        acc_frg = tCompute.load()
                        abs_acc_frg_ir = math.absf(acc_frg.ir_value())
                        abs_acc_frg = type(acc_frg)(abs_acc_frg_ir, acc_frg.shape, acc_frg.dtype)
                        amax = abs_acc_frg.reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)
                        pv = cute.arch.mul_packed_f32x2((amax, amax), (scale_c, scale_c))
                        pv = cute.arch.mul_packed_f32x2(pv, (rcp_limit, rcp_limit))
                        rSF[0] = pv[0]
                        rSF[1] = pv[1]
                        rSF8.store(rSF.load().to(self.sf_dtype))
                        sf_back = rSF8.load().to(cutlass.Float32)
                        qscale = fmin(cute.arch.rcp_approx(sf_back[0]), fp32_max, nan=True)
                        for ei in cutlass.range_constexpr(0, 16, 2):
                            v = cute.arch.mul_packed_f32x2((tCompute[ei], tCompute[ei + 1]), (qscale, qscale))
                            v = cute.arch.mul_packed_f32x2(v, (scale_c, scale_c))
                            tCompute[ei] = v[0]
                            tCompute[ei + 1] = v[1]
                        rQ.store(tCompute.load().to(cutlass.Float4E2M1FN))

                        row_local = subtile_idx * self.epi_tile_n + lane
                        if row_local < row_limit:
                            row = row0 + row_local
                            # h [rows, 4096 fp4] as int64 [rows, 512]: 8 bytes (16 outputs) at column blk
                            mC[(row, blk)] = rQ64[0]
                            sf_off = (
                                (row // 128) * (128 * 256)
                                + (blk // 4) * 512
                                + (row % 32) * 16
                                + ((row % 128) // 32) * 4
                                + (blk % 4)
                            )
                            mCSF[sf_off] = rSF8u[0]

                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(self.num_tile_info_fields, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        griddepcontrol_launch_dependents()

    @cute.jit
    def _apply_trtllm_gen_swiglu_epilogue(self, acc_vec_up, acc_vec_gate, scale_gate, tCompute: cute.Tensor):
        """SwiGLU in TRTLLM-gen's gated-activation GEMM arithmetic (fp32, in this order; the served gather kernel's)::

            k = log2(e) * scale_gate
            s = rcp(1 + exp2(-(gate[i] * k)))
            tCompute[i] = (up[i] * scale_gate) * (gate[i] * s)
        """
        k = cutlass.Float32(1.4426950408889634) * cutlass.Float32(scale_gate)
        for i in cutlass.range_constexpr(0, cute.size(acc_vec_up.shape), 2):
            arg = cute.arch.mul_packed_f32x2((acc_vec_gate[i], acc_vec_gate[i + 1]), (k, k))
            arg = cute.arch.mul_packed_f32x2(arg, (-1.0, -1.0))
            den = cute.arch.add_packed_f32x2(
                (cute.math.exp2(arg[0], fastmath=True), cute.math.exp2(arg[1], fastmath=True)),
                (1.0, 1.0),
            )
            act = cute.arch.mul_packed_f32x2(
                (acc_vec_gate[i], acc_vec_gate[i + 1]),
                (cute.arch.rcp_approx(den[0]), cute.arch.rcp_approx(den[1])),
            )
            lin = cute.arch.mul_packed_f32x2(
                (acc_vec_up[i], acc_vec_up[i + 1]),
                (cutlass.Float32(scale_gate), cutlass.Float32(scale_gate)),
            )
            tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(lin, act)

    @cute.jit
    def wrapper(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        x_sf_ptr: cute.Pointer,
        w_sf_ptr: cute.Pointer,
        h_ptr: cute.Pointer,
        h_sf_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        tile_idx_to_group_idx_ptr: cute.Pointer,
        tile_idx_to_mn_limit_ptr: cute.Pointer,
        token_id_mapping_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        orig_m: cutlass.Int64,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Int64,  # noqa: E741
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """h [m, n / 2 fp4] (row-major; viewed as int64, 16 outputs each) and h_sf (m * n / 32 bytes, 128x4-swizzled) from the dispatched rows x [orig_m, k] / linear block scales x_sf [orig_m, k / 16] and the gated
        weights w [l, n, k] / 128x4-swizzled scales; ``m`` permuted rows (moe_sort's, a multiple of 128), ``n`` gated
        rows (intermediate = n / 2)."""
        scale_k = k // self.sf_vec_size
        num_tiles = m // self.group_tile_n
        interm = n // 2
        a = cute.make_tensor(w_ptr, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2)))
        a_sf = cute.make_tensor(
            w_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, n // 128, 4, scale_k // 4, l), order=(2, 1, 4, 0, 3, 5)),
        )
        b = cute.make_tensor(x_ptr, layout=cute.make_ordered_layout((orig_m, k), order=(1, 0)))
        b_sf = cute.make_tensor(x_sf_ptr, layout=cute.make_ordered_layout((orig_m, scale_k), order=(1, 0)))
        h = cute.make_tensor(h_ptr, layout=cute.make_ordered_layout((m, interm // 16), order=(1, 0)))
        h_sf = cute.make_tensor(h_sf_ptr, layout=cute.make_layout((m * (interm // 16),)))
        alpha = cute.make_tensor(alpha_ptr, layout=cute.make_layout((l, 2), stride=(1, l)))
        tile_idx_to_group_idx = cute.make_tensor(tile_idx_to_group_idx_ptr, layout=cute.make_layout((num_tiles,)))
        tile_idx_to_mn_limit = cute.make_tensor(tile_idx_to_mn_limit_ptr, layout=cute.make_layout((num_tiles,)))
        token_id_mapping = cute.make_tensor(token_id_mapping_ptr, layout=cute.make_layout((m,)))
        num_non_exiting_tiles = cute.make_tensor(num_non_exiting_tiles_ptr, layout=cute.make_layout((1,)))
        return self(
            a,
            b,
            a_sf,
            b_sf,
            h,
            h_sf,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            token_id_mapping,
            num_non_exiting_tiles,
            alpha,
            m,
            max_active_clusters=max_active_clusters,
            stream=stream,
        )
