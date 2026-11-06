# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die-local variant of the row-balanced one-wave low-M BF16 GEMM (CuTe DSL, tcgen05) behind
``ops/gemm/rowk_dielocal`` (fast path ``dense_dielocal``).

Kept statement for statement as the measured kernel of ``V/p2/dense_dielocal/tools/dd_kernels.py`` (lab-insitu 960209 /
960210, bitwise vs the row-balanced kernel at split 1 and vs the split-K kernel of the o_proj cell), with its base class
taken from this target's own copy of that row-balanced kernel (``ops/gemm/_rowk/kernel.py``, itself statement for
statement the measured r5 kernel) instead of the r5 overlay module. ``DLRowKKernel`` subclasses
``_Dep8RowKDenseGemmKernel`` (split 1) and changes only:

* which rows a CTA owns: thread 0 reads ``%smid``, finds its die from the die bitmask kernel parameters (claim 3),
  takes a ticket of its die (a word in that die's LOCALITY_DOMAIN pool), or of the other die once its own die's
  ``S_d`` slabs are gone, so slab ``s`` of die ``d`` = rows ``[s*N_d/S_d, (s+1)*N_d/S_d)`` of the die-``d`` buffer;
  warp 3 counts the CTA in after the CTA barrier and the last one resets the tickets (no memset node);
* where those rows live: one weight buffer per die (LOCALITY_DOMAIN pool ``d``), one tensor map per buffer
  (``desc + 128 * d``), the row-balanced kernel's box (rows_box x 64, SWIZZLE_128B);
* an optional pre-wait TMA L2 prefetch of the slab, ``pf`` k-tiles ahead of the SMEM pipeline (``dma_a``).

The MMA warp, the activation loads, the TMEM accumulation over the full K in k-block order and the epilogue are the
base class's code, so every output element is computed exactly as in the row-balanced kernel at split 1.

Write-before-wait (all pre-wait, all owned by this call site): ticket atomics, the reset, one debug word per CTA in the
call site's aux buffer. Pre-wait reads: tensor maps, weights (immutable after the install).

Imports the CuTe DSL at module import: import this module only where the kernel runs.
"""
import functools
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from .._rowk import kernel as lm

_asm = lm._dep8_asm
_llvm = lm._dep8_llvm
_T = lm._dep8_T
_op = lm._dep8_dsl_user_op
_ext = lm._dep8_cute_ext
_sm100 = lm._dep8_sm100
_utils = lm._dep8_utils
_cuda = lm._dep8_cuda
_smem_u32 = lm._dep8_smem_u32
_tma_load_2d = lm._dep8_tma_load_2d
CTA_K = lm._DEP8_CTA_K
EPI = lm._DEP8_EPI_THREADS
assert CTA_K == 64
EXTRA_SMEM = 64
AUX_INTS = 1536
DBG0 = 1028

# ---- slab claim (thread 0, before the CTA barrier). Operands: $0 aux, $1 desc, $2 S0, $3 S1, $4 info (smem),
# $5 tk0, $6 tk1 (die-d ticket word, allocated in LOCALITY_DOMAIN pool d), $7..$10 die bitmask words (bit s = 1 <=> SM s
# on die 1; -1/unknown -> die 1). claim 2: die from the table in aux; 3: die from the mask parameters (no load);
# 0: DIAGNOSTIC ONLY, slab = rank of the SM within its die (no atomics; correct only if each SM gets exactly one CTA).
_CLAIM_HEAD = """{
.reg .u32 dsm, ddie, dt, dt2, dsel, dod, dslab, dd, dst, dinfo, dcid, dw, dsh, dpc;
.reg .u64 da, db, dm, dtk, dto, dlo, dz;
.reg .pred dps, dpl, dq1, dq2, dq3, dg0, dg1, dg2;
mov.u32 dsm, %smid;
mov.u32 dcid, %ctaid.x;
add.u64 db, $0, 4096;
shr.u32 dw, dsm, 6;
and.b32 dsh, dsm, 63;
setp.eq.u32 dq1, dw, 1;
setp.eq.u32 dq2, dw, 2;
setp.eq.u32 dq3, dw, 3;
"""
_DIE_TABLE = """mul.wide.u32 da, dsm, 4;
add.u64 da, da, $0;
ld.global.u32 ddie, [da];
min.u32 ddie, ddie, 1;
"""
_DIE_MASK = """mov.b64 dm, $7;
@dq1 mov.b64 dm, $8;
@dq2 mov.b64 dm, $9;
@dq3 mov.b64 dm, $10;
shr.b64 dm, dm, dsh;
cvt.u32.u64 ddie, dm;
and.b32 ddie, ddie, 1;
"""
_TICKET = """setp.eq.u32 dpl, ddie, 0;
selp.b64 dtk, $5, $6, dpl;
selp.b64 dto, $6, $5, dpl;
atom.global.add.u32 dt, [dtk], 1;
selp.u32 dsel, $2, $3, dpl;
setp.ge.u32 dps, dt, dsel;
xor.b32 dod, ddie, 1;
mov.u32 dt2, 0;
@dps atom.global.add.u32 dt2, [dto], 1;
selp.u32 dslab, dt2, dt, dps;
selp.u32 dd, dod, ddie, dps;
selp.u32 dst, 1, 0, dps;
"""
_STATIC = """setp.eq.u32 dpl, ddie, 0;
mov.b64 dz, $7;
not.b64 da, dz;
selp.b64 dz, da, dz, dpl;
mov.b64 dlo, $8;
not.b64 da, dlo;
selp.b64 dlo, da, dlo, dpl;
setp.gt.u32 dg0, dw, 0;
setp.gt.u32 dg1, dw, 1;
setp.gt.u32 dg2, dw, 2;
mov.u32 dslab, 0;
popc.b64 dpc, dz;
@dg0 add.u32 dslab, dslab, dpc;
popc.b64 dpc, dlo;
@dg1 add.u32 dslab, dslab, dpc;
mov.b64 dm, $9;
not.b64 da, dm;
selp.b64 dm, da, dm, dpl;
popc.b64 dpc, dm;
@dg2 add.u32 dslab, dslab, dpc;
mov.b64 dm, dz;
@dq1 mov.b64 dm, dlo;
@dq2 mov.b64 dm, $9;
@dq3 mov.b64 dm, $10;
not.b64 da, dm;
@dq2 selp.b64 dm, da, dm, dpl;
@dq3 selp.b64 dm, da, dm, dpl;
mov.b64 dlo, 1;
shl.b64 dlo, dlo, dsh;
sub.u64 dlo, dlo, 1;
and.b64 dm, dm, dlo;
popc.b64 dpc, dm;
add.u32 dslab, dslab, dpc;
mov.u32 dd, ddie;
mov.u32 dst, 0;
"""
_CLAIM_TAIL = """mul.wide.u32 da, dd, 128;
add.u64 da, da, $1;
prefetch.tensormap [da];
st.shared.u32 [$4], dd;
st.shared.u32 [$4+4], dslab;
shl.b32 dinfo, ddie, 12;
or.b32 dinfo, dinfo, dsm;
shl.b32 dt, dd, 13;
or.b32 dinfo, dinfo, dt;
shl.b32 dt, dst, 14;
or.b32 dinfo, dinfo, dt;
shl.b32 dt, dslab, 16;
or.b32 dinfo, dinfo, dt;
mul.wide.u32 da, dcid, 4;
add.u64 da, da, db;
st.global.u32 [da+16], dinfo;
}"""
CLAIM_PTX = {
    2: _CLAIM_HEAD + _DIE_TABLE + _TICKET + _CLAIM_TAIL,
    3: _CLAIM_HEAD + _DIE_MASK + _TICKET + _CLAIM_TAIL,
    0: _CLAIM_HEAD + _DIE_MASK + _STATIC + _CLAIM_TAIL,
}

# Done counter + reset (claims 2/3), issued by warp 3 (idle in rowk) after the CTA barrier, off the TMA producer's
# path. Every CTA's ticket atomic returned before that barrier, so when the last CTA counts in, all tickets are taken.
# Operands: $0 aux, $1 grid size, $2 tk0, $3 tk1.
_DONE = """{
.reg .u32 ddn;
.reg .u64 db;
.reg .pred dpz;
add.u64 db, $0, 4096;
fence.acq_rel.gpu;
atom.acq_rel.gpu.global.add.u32 ddn, [db+8], 1;
add.u32 ddn, ddn, 1;
setp.eq.u32 dpz, ddn, $1;
@dpz st.relaxed.gpu.global.u32 [$2], 0;
@dpz st.relaxed.gpu.global.u32 [$3], 0;
@dpz st.relaxed.gpu.global.u32 [db+8], 0;
}"""

_PF = """{
.reg .pred dpp;
.reg .s32 dc0;
setp.lt.s32 dpp, $1, $2;
add.s32 dc0, $1, $3;
shl.b32 dc0, dc0, 6;
@dpp cp.async.bulk.prefetch.tensor.2d.L2.global.tile [$0, {dc0, $4}];
}"""


def _mk_claim(mode):
    text = CLAIM_PTX[mode]

    @_op
    def _claim(aux: Int64, desc: Int64, s0: Int32, s1: Int32, info: Int32, tk0: Int64, tk1: Int64, m0: Int64,
               m1: Int64, m2: Int64, m3: Int64, *, loc=None, ip=None):
        _asm(None, [Int64(aux).ir_value(loc=loc, ip=ip), Int64(desc).ir_value(loc=loc, ip=ip),
                    Int32(s0).ir_value(loc=loc, ip=ip), Int32(s1).ir_value(loc=loc, ip=ip),
                    Int32(info).ir_value(loc=loc, ip=ip), Int64(tk0).ir_value(loc=loc, ip=ip),
                    Int64(tk1).ir_value(loc=loc, ip=ip), Int64(m0).ir_value(loc=loc, ip=ip),
                    Int64(m1).ir_value(loc=loc, ip=ip), Int64(m2).ir_value(loc=loc, ip=ip),
                    Int64(m3).ir_value(loc=loc, ip=ip)],
             text, "l,l,r,r,r,l,l,l,l,l,l", loc=loc, ip=ip)
    return _claim


_CLAIM_FN = {m: _mk_claim(m) for m in CLAIM_PTX}


@_op
def _dd_done(aux: Int64, total: Int32, tk0: Int64, tk1: Int64, *, loc=None, ip=None):
    _asm(None, [Int64(aux).ir_value(loc=loc, ip=ip), Int32(total).ir_value(loc=loc, ip=ip),
                Int64(tk0).ir_value(loc=loc, ip=ip), Int64(tk1).ir_value(loc=loc, ip=ip)],
         _DONE, "l,r,l,l", loc=loc, ip=ip)


@_op
def _dd_expect_tx(mbar: Int32, tx: Int32, *, loc=None, ip=None):
    _asm(None, [Int32(mbar).ir_value(loc=loc, ip=ip), Int32(tx).ir_value(loc=loc, ip=ip)],
         "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [$0], $1;", "r,r", loc=loc, ip=ip)


@_op
def _dd_ld_shared(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_llvm.inline_asm(
        _T.i32(), [Int32(addr).ir_value(loc=loc, ip=ip)], "ld.shared.u32 $0, [$1];", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@_op
def _dd_desc(desc: Int64, d: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_llvm.inline_asm(
        _T.i64(), [Int32(d).ir_value(loc=loc, ip=ip), Int64(desc).ir_value(loc=loc, ip=ip)],
        "mad.wide.u32 $0, $1, 128, $2;", "=l,r,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@_op
def _dd_pf(desc: Int64, j: Int32, k_count: Int32, k_begin: Int32, r0: Int32, *, loc=None, ip=None):
    _asm(None, [Int64(desc).ir_value(loc=loc, ip=ip), Int32(j).ir_value(loc=loc, ip=ip),
                Int32(k_count).ir_value(loc=loc, ip=ip), Int32(k_begin).ir_value(loc=loc, ip=ip),
                Int32(r0).ir_value(loc=loc, ip=ip)],
         _PF, "l,r,r,r,r", loc=loc, ip=ip)


class DLRowKKernel(lm._Dep8RowKDenseGemmKernel):
    def __init__(self, *, mma_m: int, mma_n: int, stages: int, rows_box: int, use_pdl: bool, pf: int,
                 claim: int = 3):
        super().__init__(mma_m=mma_m, mma_n=mma_n, split=1, stages=stages, rows_box=rows_box, use_pdl=use_pdl)
        self.pf = pf
        self.claim = claim
        self._claim_fn = _CLAIM_FN[claim]
        self.launch_smem = self.launch_smem + EXTRA_SMEM

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, desc: Int64, aux: Int64, tk0: Int64,
                 tk1: Int64, m0: Int64, m1: Int64, m2: Int64, m3: Int64, n0: Int32, n1: Int32, s0: Int32, s1: Int32,
                 rb0: Int32, rb1: Int32, num_ctas: Int32, stream: _cuda.CUstream):
        self.kernel(a, b, c, desc, aux, tk0, tk1, m0, m1, m2, m3, n0, n1, s0, s1, rb0, rb1).launch(
            grid=(num_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, desc: Int64, aux: Int64, tk0: Int64,
               tk1: Int64, m0: Int64, m1: Int64, m2: Int64, m3: Int64, n0: Int32, n1: Int32, s0: Int32, s1: Int32,
               rb0: Int32, rb1: Int32):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = _sm100.make_trivial_tiled_mma(
            ab_dtype, ab_dtype,
            _utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            _utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype, self.cta_group, self.mma_tiler_mn)
        mnk_tiler = (self.cta_m, self.cta_n, self.cta_k)
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid = cute.arch.thread_idx()[0]

        sA = _ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            _sm100.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages), alignment=1024)
        sB = _ext.allocate(
            ab_dtype, cute.AddressSpace.smem,
            _sm100.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages), alignment=1024)
        acc_layout = _ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        bar_full = _ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages),
                                 alignment=8).iterator
        bar_empty = _ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages),
                                  alignment=8).iterator
        bar_mma_epilog = _ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1),
                                       alignment=8).iterator
        bar_tmem = _ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1),
                                 alignment=8).iterator
        tmem_base_ptr = _ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
                                      alignment=4).iterator
        info = _ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16).iterator
        info_addr = _smem_u32(info)
        mailbox = sA
        bar_reduce = bar_mma_epilog

        if tid == 0:
            self._claim_fn(aux, desc, s0, s1, info_addr, tk0, tk1, m0, m1, m2, m3)
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem, 32 + EPI)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.claim != 0):
            if tid == 96:
                _dd_done(aux, cute.arch.grid_dim()[0], tk0, tk1)

        d = _dd_ld_shared(info_addr)
        slab = _dd_ld_shared(info_addr + 4)
        nd = n0 + (n1 - n0) * d
        sd = s0 + (s1 - s0) * d
        r0 = (slab * nd) // sd
        r1 = ((slab + 1) * nd) // sd
        row_out = r0 + n0 * d
        tx_d = (rb0 + (rb1 - rb0) * d) * (self.cta_k * 2)  # box rows of die d's tensor map x 128 B
        desc_d = _dd_desc(desc, d)
        kb_total = cute.size(mA, mode=[1]) // self.cta_k

        if warp_idx == 0:
            self.dma_a(bar_full, bar_empty, sA, desc_d, r0, Int32(0), kb_total, tx_d)
        elif warp_idx == 1:
            self.dma_b(bar_full, bar_empty, mB, sB,
                       _ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"), Int32(0), kb_total)
        elif warp_idx == 2:
            self.mma_warp(bar_full, bar_empty, bar_mma_epilog, bar_tmem, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]), kb_total)
        elif warp_idx >= 4:
            self.epilog(bar_mma_epilog, bar_tmem, tmem_base_ptr, acc_layout, mC, row_out, r1 - r0,
                        tid - 128, mC.element_type,
                        _utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, rank)

    @cute.experimental.jit
    def dma_a(self, bar_full, bar_empty, sA: cute.Tensor, desc: Int64, r0: Int32, k_begin: Int32,
              k_count: Int32, tx: Int32):
        stages = self.num_ab_stage
        stage_bytes = self.cta_m * self.cta_k * 2
        sa_base = _smem_u32(sA.iterator)
        # first `stages` k-blocks: every stage is free, no wait blocks (same order and parity as rowk)
        for kt in cutlass.range(stages, unroll=1):
            stage = kt % stages
            cute.arch.mbarrier_wait(bar_empty + stage, ((kt // stages) & 1) ^ 1)
            with cute.arch.elect_one():
                _dd_expect_tx(_smem_u32(bar_full + stage), tx)
                _tma_load_2d(sa_base + stage * stage_bytes, desc, (k_begin + kt) * self.cta_k, r0,
                             _smem_u32(bar_full + stage))
        if cutlass.const_expr(self.pf > 0):
            # pre-wait L2 prefetch burst: k-blocks [stages, stages + pf) of this CTA's slab
            with cute.arch.elect_one():
                for j in cutlass.range(stages, stages + self.pf, unroll=1):
                    _dd_pf(desc, j, k_count, k_begin, r0)
        for kt in cutlass.range(stages, k_count, unroll=1):
            stage = kt % stages
            cute.arch.mbarrier_wait(bar_empty + stage, ((kt // stages) & 1) ^ 1)
            with cute.arch.elect_one():
                _dd_expect_tx(_smem_u32(bar_full + stage), tx)
                _tma_load_2d(sa_base + stage * stage_bytes, desc, (k_begin + kt) * self.cta_k, r0,
                             _smem_u32(bar_full + stage))
                if cutlass.const_expr(self.pf > 0):
                    _dd_pf(desc, kt + self.pf, k_count, k_begin, r0)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        self._drain(bar_empty, k_count)


@cute.experimental.jit
def _dd_launch(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, desc: Int64,
               aux: Int64, tk0: Int64, tk1: Int64, m0: Int64, m1: Int64, m2: Int64, m3: Int64, n0: Int32, n1: Int32,
               s0: Int32, s1: Int32, rb0: Int32, rb1: Int32, num_ctas: Int32, stream: _cuda.CUstream):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        desc, aux, tk0, tk1, m0, m1, m2, m3, n0, n1, s0, s1, rb0, rb1, num_ctas, stream)


def stages_for(mma_m: int, mma_n: int) -> int:
    for s in range(lm._DEP8_MAX_STAGES, 0, -1):
        if lm._dep8_launch_smem(mma_m, mma_n, 1, s) + EXTRA_SMEM <= lm._DEP8_SMEM_CAPACITY:
            return s
    return 0


@functools.lru_cache(maxsize=None)
def _dd_compiled(dtype, mma_m: int, mma_n: int, stages: int, rows_box: int, use_pdl: bool, pf: int, lds: tuple,
                 claim: int):
    kern = DLRowKKernel(mma_m=mma_m, mma_n=mma_n, stages=stages, rows_box=rows_box, use_pdl=use_pdl, pf=pf,
                        claim=claim)
    m, n, k = 64, 8, 128
    reps = tuple(lm._dep8_dyn(lm._dep8_layout_tensor(shape, dtype, ld), ld) for shape, ld in
                 (((1, n, k), lds[0]), ((1, k, m), lds[1]), ((1, n, m), lds[2])))
    stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return _ext.compile(_dd_launch, kern, *reps, Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
                        Int64(0), Int64(0), Int32(0), Int32(0), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1),
                        stream)
