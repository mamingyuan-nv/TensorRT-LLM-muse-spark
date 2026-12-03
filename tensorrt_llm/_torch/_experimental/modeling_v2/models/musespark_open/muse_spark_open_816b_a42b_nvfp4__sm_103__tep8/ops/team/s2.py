# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S2 team kernel (opt-in): the expert finalize + TP8 all-reduce, the unpool GEMV, the unpool all-gather and the
post-FFN boundary of one decoder layer in one launch.

Today a decode layer runs three kernels between its experts and the next layer's QKV projection, each behind a
grid boundary (``griddepcontrol.wait`` waits for the whole predecessor grid):

1. ``ops/moe/finalize_allreduce_transport`` (``FinalizeTransport``): per token, each selected expert row is
   normalized (weight-first RMSNorm with zero-centred gains), weighted and summed in FP32, rounded to a BF16
   partial with ``-0`` cleared, published to every rank and summed over the ranks in FP32 in rank order from
   ``+0``, rounded once to BF16;
2. the unpool projection, flashinfer's split-K kernel (``ops/gemm/splitk_gemm``, split_k 4 at every decode row
   count), whose epilogue stores this rank's 1024 output columns into the multicast slot of the unpool direct
   transport;
3. ``ops/comm/unpool_direct_boundary``: polls every rank's slice of its row, then the built-in cluster boundary
   (post-FFN gated RMSNorm, the FP32 gated residual, the next layer's pre-QKV RMSNorm).

This kernel runs the same three computations, statement for statement, in one grid whose CTAs hand over through
flags and payload-as-flag polling instead of grid boundaries. Every output element is computed by the same
operations on the same operands in the same order as in the chain above, so every output is bit-identical:

* finalize: the thread (token, crank, lane) owns the same 8 columns of all 8 slots as the reference CTA ``crank``
  of that token; the per-slot square sums, their warp butterflies, the cross-warp and cross-CTA sums (cluster-8
  order up to 16 tokens, flat above, ``FinalizeTransport``'s two builds), the scale, the slot accumulation, the
  publishable packing and the rank-order sum are the reference statements;
* GEMV: the reference split-K mainloop (same ``tcgen05`` MMA, same 1024-column K slices, same k order, the
  owner's ``((P0 + P1) + P2) + P3``, one ``cvt`` to BF16); a row's bits depend only on the K slices and their
  order, not on the tile widths (the reference's wide tactics rely on the same fact);
* boundary: ``_UnpoolDirectBoundaryKernel``'s polling and the built-in cluster boundary's statements, on the
  reference geometry (a cluster of 8 CTAs of 128 threads per row at 1..8 rows).

Grid and roles. ``GRID`` = 64 CTAs of 256 threads in clusters of 8, one CTA per SM (all resident: see Progress).
CTA ``j`` of cluster ``c``: K slice ``s = j % 4`` and m half ``h = j // 4`` of the GEMV tile
``(m_tile = 2 (c % 8) + h, n_tile = c // 8)``; in the finalize it is the reference's ``crank j`` of the tokens
``c + 8 g`` (four groups of 64 threads); in the boundary the reference's cluster rank ``j`` of row ``c``.
Each CTA runs: (pre-dependency) its whole 64 x 1024 weight slice by TMA into shared memory; (after
``griddepcontrol.wait``) the finalize of its tokens and columns and the all-reduce; then the warp roles of the
split-K kernel (B loader, MMA, epilogue) with the B operand gated by flags instead of the grid boundary; then the
boundary of its row.

Transports, all per rank:

* finalize receive area (``2 buffers x 8 source ranks x MAX_ROWS tokens x 4096`` BF16, multicast, sentinel word
  ``0x80000000``): the reference finalize's one-shot Lamport protocol, one writer and one reader per slot per
  call, the reader writes the sentinel back. Buffer = call index parity.
* x buffer (``MAX_ROWS x 4096`` BF16, local) and its flags (``MAX_ROWS x 16`` 32-bit words): the finalize warp that
  owns 256 columns of a token stores its x vectors, synchronizes the warp, and its lane 0 issues
  ``fence.acq_rel.gpu`` then stores the flag ``n + 1`` (low 32 bits of the call index plus one). The B loader of
  a GEMV CTA waits for the flags of its rows and K block (each lane ``ld.acquire.gpu`` of one flag), synchronizes
  the warp, issues ``fence.proxy.async.global`` and loads the k tile by TMA, as the reference B loader does after
  its dependency wait. A flag value is a call index, so a flag left from an earlier call never matches; one x
  buffer suffices because call ``n + 1`` writes it only after call ``n``'s grid completed (its readers too).
* unpool all-gather (``2 buffers x 8 source ranks x MAX_ROWS rows x 1024`` BF16, multicast, sentinel half
  ``0xFFFE``): the unpool direct transport's protocol; the GEMV owner CTA's epilogue stores its tile to the
  multicast slot (one writer per element), the boundary thread that owns the element polls it and writes the
  sentinel back (one reader). Buffer = call index parity.

Call index. A 64-bit per-rank counter that only this kernel advances: every CTA reads it after its dependency
wait, then adds (CTA 0 ``STEP + 1 - GRID``, every other CTA 1) with ``red.add.u64``; a CTA of call ``n`` reads
``STEP * n + k`` with ``0 <= k < STEP``. Every rank makes the same calls in the same order, so ``n`` agrees.
Parity reuse argument (both multicast transports): a peer writes buffer ``p`` again in call ``n + 2``, after it
read this rank's call-``n + 1`` data, which this rank publishes only after its call ``n`` completed, resets
included.

Progress. Every CTA publishes before it polls; publications wait on nothing remote. The grid (64 CTAs, one per SM
by its shared memory) fits the device at once (checked at build with the occupancy query for clusters of 8); the
kernels it can share the device with -- its predecessor (the experts, launched earlier) and side-stream kernels --
do not depend on it and exit, and its dependents launch only after every CTA of this grid triggered or exited, so
every CTA becomes resident.

PDL memory order: before ``griddepcontrol.wait`` the kernel touches shared memory, TMEM, the cluster barrier and
the weight (immutable); everything else after it.
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..gemm import splitk_gemm as _sk
from ..moe import finalize_allreduce_transport as _fin

#: Pooled (expert) width, the unpool output width and one TP8 rank's slice of it.
HIDDEN = 4096
OUT_HIDDEN = 8192
RANKS = 8
COLUMNS = OUT_HIDDEN // RANKS
TOP_K = 8
#: CTAs per cluster, threads per CTA.
CLUSTER = 8
THREADS = 256
#: The grid: 16 m tiles of 64 output columns x 4 K slices (one n tile up to 64 rows).
GRID = 64
#: What one call adds to the call counter (a power of two >= every grid this kernel launches).
STEP_SHIFT = 8
STEP = 1 << STEP_SHIFT
#: Rows a workspace serves (one-shot all-reduce range).
MAX_ROWS = 32
#: Split-K of the unpool at every decode row count (the reference tables' 8-row cell).
SPLIT_K = 4
MMA_M = 64
K_TILES = HIDDEN // 128 // SPLIT_K
#: Columns of x one flag covers: one finalize warp's 32 lanes x 8 columns.
FLAG_COLUMNS = 256
FLAGS_PER_ROW = HIDDEN // FLAG_COLUMNS
#: 32-bit words between two flags (each flag on its own 128-byte line: the pollers of one flag do not slow another's).
FLAG_STRIDE = 32
#: Sentinels: finalize receive word, unpool all-gather word.
FIN_SENTINEL = -(2**31)
AG_SENTINEL = 0xFFFEFFFE - (1 << 32)
#: Control words (int64): 0 the call counter.
CONTROL_WORDS = 4
#: Trace build: global-timer stamps per CTA (``TeamS2Workspace.trace``).
TRACE_POINTS = 32

ROWS = (8,)


def mma_n_for(rows: int) -> int:
    """The reference unpool tactic's kernel-N width at ``rows`` (``splitk:64,8|16|32,4,*``)."""
    return 8 if rows <= 8 else 16 if rows <= 16 else 32


def tactic_for(rows: int) -> "_sk.SplitKTactic":
    """Every k tile of a CTA's slice in its own stage: the whole weight slice is staged before the dependency wait."""
    return _sk.SplitKTactic(MMA_M, mma_n_for(rows), SPLIT_K, K_TILES)


try:
    import cuda.bindings.driver as _cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.cutlass_dsl import T, dsl_user_op

    from tensorrt_llm._torch.models.musespark_open_finalize_ar import (
        _asm,
        _i64,
        _load_input_x4,
        _pack_bf16x2,
        _pack_publishable_bf16x2,
        _split_words,
        _u32,
        _unpack_bf16x2,
        _zero_unless,
    )

    from ..moe.finalize_allreduce_transport import (
        _float_bits,
        _load_f32,
        _load_row_x4,
        _load_s32,
        _poll_x4,
        _reset_x4,
        _stale_bit,
        _store_multicast_x4,
    )
    from ...kernels.persistent_experts import rows as _expert_rows

    HAS_CUTE_DSL = _fin.HAS_CUTE_DSL
except Exception as _import_error:  # noqa: BLE001 - no DSL: the feature refuses to build
    HAS_CUTE_DSL = False
    _IMPORT_ERROR = _import_error
else:
    _IMPORT_ERROR = None


if HAS_CUTE_DSL:
    _FOUR_WORDS = "!llvm.struct<(i32,i32,i32,i32)>"

    @dsl_user_op
    def _ld_relaxed_u64(address, *, loc=None, ip=None):
        return Int64(_asm(T.i64(), [_i64(address, loc, ip)], "ld.relaxed.gpu.global.b64 $0, [$1];", "=l,l", loc, ip))

    @dsl_user_op
    def _red_add_u64(address, amount, *, loc=None, ip=None):
        _asm(None, [_i64(address, loc, ip), _i64(amount, loc, ip)], "red.relaxed.gpu.global.add.u64 [$0], $1;",
             "l,l", loc, ip)

    @dsl_user_op
    def _st_relaxed_x4(address, w0, w1, w2, w3, *, loc=None, ip=None):
        _asm(None, [_i64(address, loc, ip)] + [_u32(w, loc, ip) for w in (w0, w1, w2, w3)],
             "st.relaxed.gpu.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)

    @dsl_user_op
    def _publish_flag(address, value, *, loc=None, ip=None):
        """``fence.acq_rel.gpu`` then a relaxed store of ``value``: the x vectors this warp stored (ordered before
        by the warp barrier) happen before any acquire that reads the flag."""
        _asm(None, [_i64(address, loc, ip), _u32(value, loc, ip)],
             "fence.acq_rel.gpu;\nst.relaxed.gpu.global.b32 [$0], $1;", "l,r", loc, ip)

    @dsl_user_op
    def _ld_acquire_u32(address, *, loc=None, ip=None):
        return Uint32(_asm(T.i32(), [_i64(address, loc, ip)], "ld.acquire.gpu.global.b32 $0, [$1];", "=r,l", loc, ip))

    @dsl_user_op
    def _ld_relaxed_u32(address, *, loc=None, ip=None):
        return Uint32(_asm(T.i32(), [_i64(address, loc, ip)], "ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", loc, ip))

    @dsl_user_op
    def _fence_acq_rel_gpu(*, loc=None, ip=None):
        _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)

    @dsl_user_op
    def _nanosleep(ns, *, loc=None, ip=None):
        _asm(None, [_u32(ns, loc, ip)], "nanosleep.u32 $0;", "r", loc, ip)

    @dsl_user_op
    def _globaltimer(*, loc=None, ip=None):
        return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))

    @dsl_user_op
    def _st_u64(address, value, *, loc=None, ip=None):
        _asm(None, [_i64(address, loc, ip), _i64(value, loc, ip)], "st.global.b64 [$0], $1;", "l,l", loc, ip)

    @dsl_user_op
    def _fence_proxy_async_global(*, loc=None, ip=None):
        _asm(None, [], "fence.proxy.async.global;", "", loc, ip)

    @dsl_user_op
    def _ag_poll_x4(address, *, loc=None, ip=None):
        """Four words of the local all-gather copy, relaxed at system scope."""
        result = _asm(ir.Type.parse(_FOUR_WORDS), [_i64(address, loc, ip)],
                      "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
        return _split_words(result, loc, ip)

    @dsl_user_op
    def _ag_pending(w0, w1, w2, w3, *, loc=None, ip=None):
        """1 while any 16-bit half of the four words is the all-gather sentinel half ``0xFFFE``."""
        text = "{\n.reg .pred p;\n.reg .b32 x, h, s;\nmov.b32 s, 0;\n"
        for operand in range(1, 5):
            text += (
                f"xor.b32 x, ${operand}, 0xFFFEFFFE;\n"
                "and.b32 h, x, 0xFFFF;\nsetp.eq.u32 p, h, 0;\n@p mov.b32 s, 1;\n"
                "shr.b32 h, x, 16;\nsetp.eq.u32 p, h, 0;\n@p mov.b32 s, 1;\n"
            )
        text += "mov.b32 $0, s;\n}"
        return Uint32(_asm(T.i32(), [_u32(w, loc, ip) for w in (w0, w1, w2, w3)], text, "=r,r,r,r,r", loc, ip,
                           side_effects=False))

    @dsl_user_op
    def _ag_reset_x4(address, *, loc=None, ip=None):
        _asm(None, [_i64(address, loc, ip)],
             "{\n.reg .b32 s;\nmov.b32 s, 0xFFFEFFFE;\nst.global.v4.b32 [$0], {s, s, s, s};\n}", "l", loc, ip)

    @dsl_user_op
    def _ld_x4(address, *, loc=None, ip=None):
        """Coherent 16-byte load of an input the predecessors wrote (after the dependency wait)."""
        result = _asm(ir.Type.parse(_FOUR_WORDS), [_i64(address, loc, ip)],
                      "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
        return _split_words(result, loc, ip)

    @dsl_user_op
    def _st_x4(address, w0, w1, w2, w3, *, loc=None, ip=None):
        _asm(None, [_i64(address, loc, ip)] + [_u32(w, loc, ip) for w in (w0, w1, w2, w3)],
             "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", loc, ip)

    @dsl_user_op
    def _bits_f32(word, *, loc=None, ip=None):
        return Float32(_asm(T.f32(), [_u32(word, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip, side_effects=False))

    class _TeamS2Kernel(_sk.SplitKDenseGemmKernel):
        """The S2 team kernel at ``rows`` (module docstring). Subclasses the split-K kernel for its mainloop
        (``mma_warp``) and its tactic bookkeeping; everything else is this class's."""

        def __init__(
            self,
            rows: int,
            post_eps: float,
            pre_eps: float,
            norm_fp32: bool,
            gain: bool = True,
            capture: bool = False,
            trigger: str = "exit",
            phases: int = 7,
            max_rows: int = MAX_ROWS,
            trace: bool = False,
        ):
            if rows not in ROWS:
                raise ValueError(f"the S2 team kernel serves {ROWS} rows, got {rows}")
            super().__init__(tactic=tactic_for(rows), use_pdl=True, has_bias=False, mailbox_v4=True)
            self.rows = int(rows)
            self.max_rows = int(max_rows)
            self.post_eps, self.pre_eps = float(post_eps), float(pre_eps)
            self.norm_fp32 = bool(norm_fp32)
            self.gain = bool(gain)
            self.capture = bool(capture)
            if trigger not in ("exit", "gemv"):
                raise ValueError(f"trigger must be exit or gemv, got {trigger!r}")
            self.trigger = trigger
            #: Debug builds: bit 0 finalize, bit 1 GEMV, bit 2 boundary (a later phase needs the earlier ones).
            if phases not in (1, 3, 7):
                raise ValueError(f"phases must be 1, 3 or 7, got {phases}")
            self.phases = int(phases)
            self.nc = GRID // CLUSTER
            # Finalize: the reference build's cross-CTA order (cluster-8 up to 16 tokens, flat above).
            self.flat = rows > _fin.CLUSTER8_TOKENS
            self.fin_warps = 2
            self.rounds = -(-rows // (4 * self.nc))
            # Boundary: the reference geometry at 1..8 rows (cluster 8 of 128 threads per row).
            self.bcluster = 8
            self.bthreads = 128
            self.bwarps = self.bthreads // 32
            self.bslots = self.bcluster * self.bwarps
            self.per_peer = COLUMNS // 8
            self.row_words = COLUMNS // 2
            self.trace = bool(trace)
            #: Boundary threads wait for this CTA's MMA completion before polling (env G8A_S2_GATE_BOUNDARY, default 1).
            self.gate_boundary = os.environ.get("G8A_S2_GATE_BOUNDARY", "1") == "1"
            #: Poll backoff in ns (0 = tight polling), env G8A_S2_BACKOFF_NS.
            self.backoff = int(os.environ.get("G8A_S2_BACKOFF_NS", "0"))
            #: Flags per x poll lane: rows x the 4 flag blocks of a 1024-column K slice, over 32 lanes.
            self.flag_polls = -(-(rows * (HIDDEN // SPLIT_K // FLAG_COLUMNS)) // 32)
            self.fin_slab_bytes = self.max_rows * HIDDEN * 2
            self.ag_slab_bytes = self.max_rows * COLUMNS * 2

        # ---- launch -------------------------------------------------------------------------------------------
        @cute.experimental.jit
        def __call__(
            self,
            a: cute.Tensor,
            b: cute.Tensor,
            c0: cute.Tensor,
            c1: cute.Tensor,
            a_rows: Int64,
            a_indices: Int64,
            a_weights: Int64,
            a_fin_norm: Int64,
            a_fin_uc: Int64,
            a_fin_mc: Int64,
            a_xbuf: Int64,
            a_xflags: Int64,
            a_ag_uc: Int64,
            a_control: Int64,
            a_residual: Int64,
            a_gain: Int64,
            a_alpha: Int64,
            a_beta: Int64,
            a_next_weight: Int64,
            a_out: Int64,
            a_next_out: Int64,
            a_capture: Int64,
            a_trace: Int64,
            capture_stride: Int64,
            expert_rows: Int32,
            row_stride: Int32,
            rank: Int32,
            dry: Int32,
            fin_eps: Float32,
            stream: _cuda.CUstream,
        ):
            self.kernel(a, b, c0, c1, a_rows, a_indices, a_weights, a_fin_norm, a_fin_uc, a_fin_mc, a_xbuf, a_xflags, a_ag_uc, a_control, a_residual, a_gain, a_alpha, a_beta, a_next_weight, a_out, a_next_out, a_capture, a_trace, capture_stride, expert_rows, row_stride, rank, dry, fin_eps).launch(
                grid=(GRID, 1, 1),
                block=(THREADS, 1, 1),
                cluster=(CLUSTER, 1, 1),
                smem=cute.Int64(self.launch_smem),
                stream=stream,
                use_pdl=True,
            )

        # ---- device code --------------------------------------------------------------------------------------
        @cute.experimental.kernel
        def kernel(
            self,
            mA: cute.Tensor,  # (Gemm_M = 1024 output columns, Gemm_K = 4096, 1), K-major: the unpool weight slice
            mB: cute.Tensor,  # (Gemm_N = MAX_ROWS x rows, Gemm_K = 4096, 1), K-major: the x buffer
            mC0: cute.Tensor,  # (1024, rows, 1), M-major: this rank's all-gather slot of buffer 0 (multicast)
            mC1: cute.Tensor,  # the same of buffer 1
            a_rows: Int64,
            a_indices: Int64,
            a_weights: Int64,
            a_fin_norm: Int64,
            a_fin_uc: Int64,
            a_fin_mc: Int64,
            a_xbuf: Int64,
            a_xflags: Int64,
            a_ag_uc: Int64,
            a_control: Int64,
            a_residual: Int64,
            a_gain: Int64,
            a_alpha: Int64,
            a_beta: Int64,
            a_next_weight: Int64,
            a_out: Int64,
            a_next_out: Int64,
            a_capture: Int64,
            a_trace: Int64,
            capture_stride: Int64,
            expert_rows: Int32,
            row_stride: Int32,
            rank: Int32,
            dry: Int32,
            fin_eps: Float32,
        ):
            stages = self.num_ab_stage
            ab_dtype = mA.element_type
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                ab_dtype,
                ab_dtype,
                utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
                utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)

            tid = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            j = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            c = bid // CLUSTER
            h = j // SPLIT_K
            split_rank = j % SPLIT_K
            m_tile = 2 * (c % (GRID // CLUSTER)) + h
            n_tile = c // (GRID // CLUSTER)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = tid % 32

            # ---- shared memory -------------------------------------------------------------------------------
            sA = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
                alignment=_sk._AB_BUFFER_ALIGN_BYTES,
            )
            sB = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                alignment=_sk._AB_BUFFER_ALIGN_BYTES,
            )
            acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)

            def _bars(n):
                return cute_ext.allocate(
                    cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n), alignment=_sk._MBARRIER_BYTES
                ).iterator

            bar_full = _bars(stages)
            bar_empty = _bars(stages)
            bar_mma_epilog = _bars(1)
            bar_tmem_alloc = _bars(1)
            bar_reduce = _bars(1)
            bar_fin = _bars(4 * self.rounds)
            bar_join = _bars(2)
            tmem_base_ptr = cute_ext.allocate(
                cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_sk._TMEM_POINTER_BYTES
            ).iterator
            mailbox = cute_ext.allocate(
                cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.mailbox_elements),
                alignment=_sk._MAILBOX_ALIGN_BYTES,
            )
            # Finalize: per (round, group) the 8 CTAs x 2 warps x 8 slot sums, and the 8 slot totals.
            fin_recv = cute_ext.allocate(
                cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(4 * self.rounds * CLUSTER * 2 * TOP_K),
                alignment=16,
            )
            fin_sums = cute_ext.allocate(
                cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(4 * self.rounds * TOP_K), alignment=16
            )
            # Boundary: the two reductions' warp partials (16-byte messages), as the reference boundary.
            partials = cute_ext.allocate(
                cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.bslots * 4 * 2), alignment=16
            )
            snapshot = cute_ext.allocate(Int64, cute.AddressSpace.smem, cute.make_layout(2), alignment=16)

            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in range(stages):
                        cute.arch.mbarrier_init(bar_full + i, 2)
                        cute.arch.mbarrier_init(bar_empty + i, 1)
                    cute.arch.mbarrier_init(bar_mma_epilog, 1)
                    cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                    cute.arch.mbarrier_init(bar_reduce, 1)
                    for i in range(4 * self.rounds):
                        cute.arch.mbarrier_init(bar_fin + i, 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_fin + i, self.fin_warps * CLUSTER * TOP_K * 4)
                    for i in range(2):
                        cute.arch.mbarrier_init(bar_join + i, 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_join + i, self.bslots * 16)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            # Every peer's barriers are initialized before any DSMEM store reaches them.
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

            if dry == 0:
                self.stamp(a_trace, 0, tid)
                # ---- pre-dependency: the weight slice ----------------------------------------------------------
                k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
                k_tile_start = split_rank * k_tile_count
                if cutlass.const_expr(self.phases & 2):
                    if warp_idx == 0:
                        self.load_weight(
                            bar_full,
                            cute.local_tile(mA, (self.cta_m, self.cta_k), (m_tile, None, 0)),
                            sA,
                            cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                            k_tile_start,
                            k_tile_count,
                        )
                        self.stamp(a_trace, 20, lane)
                cute.arch.griddepcontrol_wait()
                self.stamp(a_trace, 1, tid)

                # ---- call index -------------------------------------------------------------------------------
                control = a_control
                if tid == 0:
                    counter = _ld_relaxed_u64(control)
                    snapshot[0] = counter >> Int64(STEP_SHIFT)
                    amount = Int64(1)
                    if bid == 0:
                        amount = Int64(STEP + 1 - GRID)
                    _red_add_u64(control, amount)
                cute.arch.barrier()
                call = snapshot[0]
                parity = call & Int64(1)
                flag_value = Uint32(Int32(call + Int64(1)))
                self.stamp(a_trace, 2, tid)

                if cutlass.const_expr(self.phases & 1):
                    self.finalize(a_rows, a_indices, a_weights, a_fin_norm, a_fin_uc, a_fin_mc, a_xbuf, a_xflags,
                                  expert_rows, row_stride, rank, fin_eps, fin_recv, fin_sums, bar_fin, c, j, tid,
                                  parity, flag_value, a_trace)
                if cutlass.const_expr(self.phases & 2):
                    if warp_idx == 1:
                        self.load_x(
                            bar_full,
                            a_xflags,
                            cute.local_tile(mB, (self.cta_n, self.cta_k), (n_tile, None, 0)),
                            sB,
                            cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                            k_tile_start,
                            k_tile_count,
                            n_tile,
                            flag_value,
                            lane,
                            a_trace,
                        )
                    elif warp_idx == 2:
                        self.mma_warp_traced(
                            bar_full,
                            bar_empty,
                            bar_mma_epilog,
                            bar_tmem_alloc,
                            tiled_mma,
                            sA,
                            sB,
                            tmem_base_ptr,
                            acc_layout,
                            self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                            k_tile_count,
                            a_trace,
                            lane,
                        )
                    elif warp_idx >= 4:
                        c_tiler_mn = (self.cta_m, self.cta_n)
                        if parity == Int64(0):
                            self.epilog_publish(
                                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                                cute.local_tile(mC0, c_tiler_mn, (m_tile, n_tile, 0)), tid - 128,
                                mC0.element_type, utils.LayoutEnum.from_tensor(mC0), mailbox, bar_reduce,
                                split_rank, h, a_trace,
                            )
                        else:
                            self.epilog_publish(
                                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                                cute.local_tile(mC1, c_tiler_mn, (m_tile, n_tile, 0)), tid - 128,
                                mC1.element_type, utils.LayoutEnum.from_tensor(mC1), mailbox, bar_reduce,
                                split_rank, h, a_trace,
                            )
                    if cutlass.const_expr(self.trigger == "gemv"):
                        cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.phases & 4):
                    if tid < self.bthreads:
                        # Poll only once this CTA's own MMAs are done (the unpool all-gather cannot complete earlier):
                        # early polling of the transport competes with the GEMV's TMA and weight traffic.
                        if cutlass.const_expr(self.gate_boundary):
                            cute.arch.mbarrier_wait(bar_mma_epilog, 0)
                        self.boundary(a_ag_uc, a_residual, a_gain, a_alpha, a_beta, a_next_weight, a_out, a_next_out,
                                      a_capture, capture_stride, partials, bar_join, c, j, tid, parity, a_trace)
                if cutlass.const_expr(self.trigger == "exit"):
                    cute.arch.griddepcontrol_launch_dependents()

        @cute.experimental.jit
        def load_weight(self, bar_full, g_tile: cute.Tensor, s_tile: cute.Tensor, cta_v_map: cute.Layout,
                        k_tile_start: Int32, k_tile_count: Int32):
            """The reference A loader (``dma_warp(is_a=True)``) without its trigger and drain: every k tile has its
            own stage, so no stage is waited for."""
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + k_tile,
                        cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                    )
                cute_ext.tma_load(
                    g_tile[None, None, k_tile_start + k_tile],
                    s_tile[None, None, None, k_tile],
                    (bar_full + k_tile).value,
                    cta_v_map=cta_v_map,
                    tma_operation_type=self.tma_op,
                    update_expect_tx=False,
                )

        @cute.experimental.jit
        def load_x(self, bar_full, flags: Int64, g_tile: cute.Tensor, s_tile: cute.Tensor,
                   cta_v_map: cute.Layout, k_tile_start: Int32, k_tile_count: Int32, n_tile: Int32,
                   flag_value: Uint32, lane: Int32, trace: Int64):
            """The reference B loader with the dependency wait replaced by the x flags of this tile's rows and
            K slice: the lanes poll every flag of the slice (relaxed loads, all in flight), each lane then issues
            ``fence.acq_rel.gpu`` (acquire), the warp synchronizes, and the slice's k tiles are loaded by TMA after
            ``fence.proxy.async.global``."""
            blocks = k_tile_count * self.cta_k // FLAG_COLUMNS
            first_block = k_tile_start * self.cta_k // FLAG_COLUMNS
            for i in cutlass.range_constexpr(self.flag_polls):
                f = lane + 32 * i
                if f < self.rows * blocks:
                    row = n_tile * self.cta_n + f % self.rows
                    block = first_block + f // self.rows
                    address = flags + (Int64(row) * FLAGS_PER_ROW + Int64(block)) * (4 * FLAG_STRIDE)
                    seen = _ld_relaxed_u32(address)
                    while seen != flag_value:
                        if cutlass.const_expr(self.backoff > 0):
                            _nanosleep(self.backoff)
                        seen = _ld_relaxed_u32(address)
            _fence_acq_rel_gpu()
            cute.arch.sync_warp()
            _fence_proxy_async_global()
            self.stamp(trace, 6, lane)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + k_tile,
                        cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                    )
                cute_ext.tma_load(
                    g_tile[None, None, k_tile_start + k_tile],
                    s_tile[None, None, None, k_tile],
                    (bar_full + k_tile).value,
                    cta_v_map=cta_v_map,
                    tma_operation_type=self.tma_op,
                    update_expect_tx=False,
                )

        @cute.experimental.jit
        def mma_warp_traced(self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma: cute.TiledMma,
                            sA: cute.Tensor, sB: cute.Tensor, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                            mma_inst_tile_k: cutlass.Constexpr, k_tile_count: Int32, trace: Int64, lane: Int32):
            """``SplitKDenseGemmKernel.mma_warp`` statement for statement, with trace stamps."""
            num_tmem_cols = 256
            cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            self.stamp(trace, 16, lane)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
            accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                if k_tile == 0:
                    self.stamp(trace, 17, lane)
                for k_block in range(mma_inst_tile_k):
                    if k_block == 0:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    else:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(bar_empty + stage, None, self.cta_group)
                if stage == self.num_ab_stage - 1:
                    full_phase = full_phase ^ 1
            with cute.arch.elect_one():
                tcgen05.commit(bar_mma_epilog, None, self.cta_group)
            self.stamp(trace, 18, lane)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
            cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)
            self.stamp(trace, 19, lane)

        @cute.experimental.jit
        def stamp(self, trace: Int64, point: cutlass.Constexpr, lane: Int32):
            """Trace build only: lane 0 stores the global timer at ``trace[cta, point]``."""
            if cutlass.const_expr(self.trace):
                if lane == 0:
                    bid = cute.arch.block_idx()[0]
                    _st_u64(trace + (Int64(bid) * TRACE_POINTS + point) * 8, _globaltimer())

        @cute.experimental.jit
        def finalize(self, gemm_address: Int64, indices: Int64, weights: Int64, norm: Int64, receive: Int64,
                     mcast: Int64, xbuf: Int64, flags: Int64, rows: Int32, row_stride: Int32, rank: Int32,
                     eps: Float32, recv: cute.Tensor, sums: cute.Tensor, bar_fin, c: Int32, crank: Int32,
                     tid: Int32, parity: Int64, flag_value: Uint32, trace: Int64):
            """``_FinalizeTransportKernel``'s statements (warp reduction, multicast publication) for the tokens
            ``c + 8 (4 round + group)``, then the x store and its flag."""
            group = tid // 64
            tl = tid % 64
            lane = tid % 32
            warp = tl // 32
            column = (crank * 64 + tl) * 8
            for rnd in cutlass.range_constexpr(self.rounds):
                token = c + self.nc * (4 * rnd + group)
                rg = rnd * 4 + group
                if token < self.rows:
                    selection = Int64(token) * TOP_K
                    row_index = []
                    row_weight = []
                    row_words = []
                    for k in cutlass.range_constexpr(TOP_K):
                        index = _load_s32(indices + (selection + k) * 4)
                        valid = Uint32(_expert_rows.routed_row_valid(index, rows))
                        row_index.append(index)
                        row_weight.append(_load_f32(weights + (selection + k) * 4))
                        offset = _expert_rows.routed_row_offset(Int64(index), Int64(row_stride), Int64(column))
                        row_words.append(_load_row_x4(gemm_address + offset * 2, valid))
                    norm_words = _load_input_x4(norm + Int64(column) * 2, Uint32(1))

                    gains = []
                    for w in cutlass.range_constexpr(4):
                        low, high = _unpack_bf16x2(norm_words[w])
                        gains.append(low + Float32(1.0))
                        gains.append(high + Float32(1.0))
                    partials = []
                    for k in cutlass.range_constexpr(TOP_K):
                        square_sum = Float32(0.0)
                        for w in cutlass.range_constexpr(4):
                            low, high = _unpack_bf16x2(row_words[k][w])
                            scaled_low = low * gains[2 * w]
                            scaled_high = high * gains[2 * w + 1]
                            square_sum = square_sum + scaled_low * scaled_low + scaled_high * scaled_high
                        partials.append(cute.arch.warp_reduction_sum(square_sum))
                    # The reference "warp" reduction: lane q sends this warp's 8 slot sums to CTA q.
                    sent = []
                    for k in cutlass.range_constexpr(TOP_K):
                        sent.append(_float_bits(cute.arch.shuffle_sync(partials[k], 0)))
                    base = rg * CLUSTER * 2 * TOP_K
                    if lane < CLUSTER:
                        row = recv.iterator + base + (crank * 2 + warp) * TOP_K
                        cute.arch.store_async_dsmem(row.align(16), (sent[0], sent[1], sent[2], sent[3]),
                                                    bar_fin + rg, lane)
                        cute.arch.store_async_dsmem((row + 4).align(16), (sent[4], sent[5], sent[6], sent[7]),
                                                    bar_fin + rg, lane)
                    cute.arch.mbarrier_wait(bar_fin + rg, 0)
                    if tl < TOP_K:
                        total = Float32(0.0)
                        if cutlass.const_expr(self.flat):
                            for q in cutlass.range_constexpr(CLUSTER):
                                for w in cutlass.range_constexpr(2):
                                    total = total + recv[base + (q * 2 + w) * TOP_K + tl]
                        else:
                            for q in cutlass.range_constexpr(CLUSTER):
                                cta_total = Float32(0.0)
                                for w in cutlass.range_constexpr(2):
                                    cta_total = cta_total + recv[base + (q * 2 + w) * TOP_K + tl]
                                total = total + cta_total
                        sums[rg * TOP_K + tl] = total
                    cute.arch.barrier(barrier_id=1 + group, number_of_threads=64)
                    self.stamp(trace, 3, tid)

                    result = [Float32(0.0)] * 8
                    for k in cutlass.range_constexpr(TOP_K):
                        valid = Uint32(_expert_rows.routed_row_valid(row_index[k], rows))
                        scale = row_weight[k] * cute.math.rsqrt(sums[rg * TOP_K + k] / Float32(HIDDEN) + eps)
                        scale = _zero_unless(scale, valid)
                        for w in cutlass.range_constexpr(4):
                            low, high = _unpack_bf16x2(row_words[k][w])
                            result[2 * w] = result[2 * w] + scale * (low * gains[2 * w])
                            result[2 * w + 1] = result[2 * w + 1] + scale * (high * gains[2 * w + 1])
                    own = []
                    for w in cutlass.range_constexpr(4):
                        own.append(_pack_publishable_bf16x2(result[2 * w], result[2 * w + 1]))

                    # Publish, poll, retire (the reference's one-shot Lamport exchange).
                    slot = (Int64(token) * HIDDEN + Int64(column)) * 2
                    own_slab = (parity * RANKS + Int64(rank)) * self.fin_slab_bytes
                    _store_multicast_x4(mcast + own_slab + slot, own[0], own[1], own[2], own[3])
                    values = cute_ext.allocate(Uint32, cute.AddressSpace.rmem, cute.make_layout((RANKS, 4)), alignment=16)
                    self.poll(values, own[0], own[1], own[2], own[3], parity, slot, rank, receive)
                    self.stamp(trace, 4, tid)
                    for p in cutlass.range_constexpr(RANKS):
                        _reset_x4(receive + (parity * RANKS + p) * self.fin_slab_bytes + slot, Uint32(rank != p))

                    total_out = [Float32(0.0)] * 8
                    for p in cutlass.range_constexpr(RANKS):
                        for w in cutlass.range_constexpr(4):
                            low, high = _unpack_bf16x2(values[p, w])
                            total_out[2 * w] = total_out[2 * w] + low
                            total_out[2 * w + 1] = total_out[2 * w + 1] + high
                    packed = []
                    for w in cutlass.range_constexpr(4):
                        packed.append(_pack_bf16x2(total_out[2 * w], total_out[2 * w + 1]))
                    _st_relaxed_x4(xbuf + (Int64(token) * HIDDEN + Int64(column)) * 2,
                                   packed[0], packed[1], packed[2], packed[3])
                    cute.arch.sync_warp()
                    if lane == 0:
                        block = (crank * 64 + warp * 32) * 8 // FLAG_COLUMNS
                        _publish_flag(flags + (Int64(token) * FLAGS_PER_ROW + Int64(block)) * (4 * FLAG_STRIDE), flag_value)
                    self.stamp(trace, 5, tid)

        @cute.experimental.jit
        def poll(self, values: cute.Tensor, own0: Uint32, own1: Uint32, own2: Uint32, own3: Uint32,
                 buffer: Int64, slot: Int64, rank: Int32, receive: Int64):
            """``LamportExchange.poll`` on this workspace's receive area (stale-only polling)."""
            for p in cutlass.range_constexpr(RANKS):
                values[p, 0] = own0
                values[p, 1] = own1
                values[p, 2] = own2
                values[p, 3] = own3
            stale = Uint32((1 << RANKS) - 1) & ~(Uint32(1) << Uint32(rank))
            while stale != Uint32(0):
                polled = stale
                for p in cutlass.range_constexpr(RANKS):
                    address = receive + (buffer * RANKS + p) * self.fin_slab_bytes + slot
                    v0, v1, v2, v3 = _poll_x4(
                        address, (polled >> Uint32(p)) & Uint32(1), values[p, 0], values[p, 1], values[p, 2],
                        values[p, 3],
                    )
                    values[p, 0] = v0
                    values[p, 1] = v1
                    values[p, 2] = v2
                    values[p, 3] = v3
                stale = Uint32(0)
                for p in cutlass.range_constexpr(RANKS):
                    stale = stale | _stale_bit(values[p, 0], values[p, 1], values[p, 2], values[p, 3],
                                               Uint32(1 << p))

        @cute.experimental.jit
        def epilog_publish(self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                           gD_tile: cute.Tensor, epi_tid: Int32, c_dtype: cutlass.Constexpr,
                           d_layout: cutlass.Constexpr, mailbox, bar_reduce, split_rank: Int32, h: Int32,
                           trace: Int64):
            """The reference epilogue (no bias, conflict-free mailbox), the owner being CTA ``4 h`` of the
            cluster: peers publish FP32 partials to it, it adds own + peers in K-slice order, rounds once and stores
            the tile into this rank's multicast slot."""
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
            acc_view = cute.make_tensor(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
            )[((None, None), 0, 0, 0)]
            epi_tile = (self.cta_m, self.cta_n)
            tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
                sm100_utils.get_tmem_load_op(
                    (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype, epi_tile, False
                ),
                acc_view,
            )
            gD_epi = cute.flat_divide(gD_tile, epi_tile)
            rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
            rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
            rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
            thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
            cute.arch.mbarrier_wait(bar_mma_epilog, 0)
            self.stamp(trace, 7, epi_tid)
            cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(bar_tmem_alloc)

            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            owner = h * SPLIT_K
            if split_rank != Int32(0):
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    slot = (value_idx // 4) * (self.epilog_threads * 4) + epi_tid * 4
                    _sk._store_shared_remote_v4(
                        rAcc[value_idx], rAcc[value_idx + 1], rAcc[value_idx + 2], rAcc[value_idx + 3],
                        mailbox.iterator + (split_rank - Int32(1)) * values_per_peer + slot,
                        bar_reduce,
                        owner,
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
                cute.arch.mbarrier_wait(bar_reduce, 0)
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        slot = (value_idx // 4) * (self.epilog_threads * 4) + epi_tid * 4 + value_idx % 4
                        rAcc[value_idx] = rAcc[value_idx] + mailbox[peer * values_per_peer + slot]
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])
                self.stamp(trace, 8, epi_tid)

        @cute.experimental.jit
        def boundary(self, receive: Int64, residual: Int64, gain: Int64, alpha: Int64, beta: Int64,
                     next_weight: Int64, output: Int64, next_output: Int64, capture: Int64, capture_stride: Int64,
                     partials: cute.Tensor, bars, row: Int32, rank: Int32, tid: Int32, parity: Int64,
                     trace: Int64):
            """``_UnpoolDirectBoundaryKernel`` after its dependency wait (no guard, no capture), statement for
            statement, at the 1..8-row geometry (cluster 8 x 128 threads, one 16-byte vector per thread)."""
            bw = tid // 32
            if bw == 1:
                self.stamp(trace, 13, tid % 32)
            if bw == 2:
                self.stamp(trace, 14, tid % 32)
            if bw == 3:
                self.stamp(trace, 15, tid % 32)
            offset = (rank * self.bthreads + tid) * 8
            flat = rank * self.bthreads + tid
            peer = flat // self.per_peer
            word = (flat % self.per_peer) * 4
            a = self.load_f32x8(alpha + Int64(offset) * 4)
            b = self.load_f32x8(beta + Int64(offset) * 4)
            w = self.load_bf16x8(next_weight + Int64(offset) * 2)
            g = self.load_bf16x8(gain + Int64(offset) * 2)
            r = self.load_f32x8(residual + (Int64(row) * OUT_HIDDEN + Int64(offset)) * 4)
            box = receive + (((parity * RANKS + Int64(peer)) * self.max_rows + Int64(row)) * self.row_words
                             + Int64(word)) * 4
            w0, w1, w2, w3 = _ag_poll_x4(box)
            pending = _ag_pending(w0, w1, w2, w3)
            while pending != Uint32(0):
                if cutlass.const_expr(self.backoff > 0):
                    _nanosleep(self.backoff)
                w0, w1, w2, w3 = _ag_poll_x4(box)
                pending = _ag_pending(w0, w1, w2, w3)
            self.stamp(trace, 9, tid)
            if bw == 1:
                self.stamp(trace, 21, tid % 32)
            if bw == 2:
                self.stamp(trace, 22, tid % 32)
            if bw == 3:
                self.stamp(trace, 23, tid % 32)
            _ag_reset_x4(box)
            x = []
            for packed in (w0, w1, w2, w3):
                low, high = _unpack_bf16x2(packed)
                x.append(low)
                x.append(high)

            scaled = cute_ext.allocate(Float32, cute.AddressSpace.rmem, cute.make_layout((8, 1)), alignment=16)
            updated = cute_ext.allocate(Float32, cute.AddressSpace.rmem, cute.make_layout((8, 1)), alignment=16)
            normed = cute_ext.allocate(BFloat16, cute.AddressSpace.rmem, cute.make_layout((8, 1)), alignment=16)
            total = Float32(0)
            for v in cutlass.range_constexpr(8):
                value = x[v]
                if cutlass.const_expr(self.gain):
                    value = Float32(BFloat16(value * Float32(g[v])))
                scaled[v, 0] = value
                total += value * value
            total = self.reduce(total, partials, bars, 0, rank, tid, trace)
            self.stamp(trace, 11, tid)
            inv = cute.math.rsqrt(total / Float32(OUT_HIDDEN) + Float32(self.post_eps), fastmath=True)
            total = Float32(0)
            for v in cutlass.range_constexpr(8):
                value = Float32(BFloat16(scaled[v, 0] * inv))
                u = a[v] * r[v] + b[v] * value
                updated[v, 0] = u
                if cutlass.const_expr(self.norm_fp32):
                    scaled[v, 0] = u
                    total += u * u
                else:
                    rounded = Float32(BFloat16(u))
                    scaled[v, 0] = rounded
                    total += rounded * rounded
            total = self.reduce(total, partials, bars, 1, rank, tid, trace)
            self.stamp(trace, 12, tid)
            inv = cute.math.rsqrt(total / Float32(OUT_HIDDEN) + Float32(self.pre_eps), fastmath=True)
            for v in cutlass.range_constexpr(8):
                normed[v, 0] = BFloat16(scaled[v, 0] * inv * (Float32(w[v]) + Float32(1)))
            self.store_f32x8(output + (Int64(row) * OUT_HIDDEN + Int64(offset)) * 4, updated)
            self.store_bf16x8(next_output + (Int64(row) * OUT_HIDDEN + Int64(offset)) * 2, normed)
            self.stamp(trace, 10, tid)
            if cutlass.const_expr(self.capture):
                # The DFlash capture: BF16(updated), round to nearest even (the reference's capture store).
                captured = cute_ext.allocate(BFloat16, cute.AddressSpace.rmem, cute.make_layout((8, 1)), alignment=16)
                for v in cutlass.range_constexpr(8):
                    captured[v, 0] = BFloat16(updated[v, 0])
                self.store_bf16x8(capture + Int64(row) * capture_stride * 2 + Int64(offset) * 2, captured)

        @cute.experimental.jit
        def reduce(self, value: Float32, partials: cute.Tensor, bars, phase: cutlass.Constexpr, rank: Int32,
                   tid: Int32, trace: Int64):
            """``_ClusterBoundaryKernel.reduce`` (cluster > 1) on the boundary's 128 threads."""
            lane, warp = tid % 32, tid // 32
            value = cute.arch.warp_reduction_sum(value)
            if lane < self.bcluster:
                slot = partials.iterator + (phase * self.bslots + rank * self.bwarps + warp) * 4
                cute.arch.store_async_dsmem(slot.align(16), (_float_bits(value), Int32(0), Int32(0), Int32(0)),
                                            bars + phase, lane)
            if cutlass.const_expr(phase == 0):
                self.stamp(trace, 24 + warp, lane)
            cute.arch.mbarrier_wait(bars + phase, 0)
            if cutlass.const_expr(phase == 0):
                self.stamp(trace, 28, tid)
            total = Float32(0)
            for slot in range(lane, self.bslots, 32):
                total += partials[(phase * self.bslots + slot) * 4]
            return cute.arch.warp_reduction_sum(total)

        @cute.experimental.jit
        def load_f32x8(self, address: Int64):
            reg = cute_ext.allocate(Float32, cute.AddressSpace.rmem, cute.make_layout((8,)), alignment=16)
            for half in cutlass.range_constexpr(2):
                w0, w1, w2, w3 = _ld_x4(address + half * 16)
                reg[4 * half + 0] = _bits_f32(w0)
                reg[4 * half + 1] = _bits_f32(w1)
                reg[4 * half + 2] = _bits_f32(w2)
                reg[4 * half + 3] = _bits_f32(w3)
            return reg

        @cute.experimental.jit
        def load_bf16x8(self, address: Int64):
            reg = cute_ext.allocate(Float32, cute.AddressSpace.rmem, cute.make_layout((8,)), alignment=16)
            words = _ld_x4(address)
            for q in cutlass.range_constexpr(4):
                low, high = _unpack_bf16x2(words[q])
                reg[2 * q] = low
                reg[2 * q + 1] = high
            return reg

        @cute.experimental.jit
        def store_f32x8(self, address: Int64, values: cute.Tensor):
            for half in cutlass.range_constexpr(2):
                _st_x4(address + half * 16, _float_bits(values[4 * half, 0]), _float_bits(values[4 * half + 1, 0]),
                       _float_bits(values[4 * half + 2, 0]), _float_bits(values[4 * half + 3, 0]))

        @cute.experimental.jit
        def store_bf16x8(self, address: Int64, values: cute.Tensor):
            words = []
            for q in cutlass.range_constexpr(4):
                words.append(_pack_bf16x2(Float32(values[2 * q, 0]), Float32(values[2 * q + 1, 0])))
            _st_x4(address, words[0], words[1], words[2], words[3])


# ---------------------------------------------------------------------------------------------------- host side
#: The kernel's scalar parameters after the four tensors, in order.
SCALARS = (
    "rows_ptr", "indices", "weights", "fin_norm", "fin_uc", "fin_mc", "xbuf", "xflags", "ag_uc", "control",
    "residual", "gain", "alpha", "beta", "next_weight", "out", "next_out", "capture", "capture_stride",
    "expert_rows", "row_stride", "rank", "dry", "fin_eps",
)

if HAS_CUTE_DSL:

    @cute.experimental.jit
    def _team_launch(
        op: cutlass.Constexpr,
        a: cute.Tensor,
        b: cute.Tensor,
        c0: cute.Tensor,
        c1: cute.Tensor,
        a_rows: Int64, a_indices: Int64, a_weights: Int64, a_fin_norm: Int64, a_fin_uc: Int64, a_fin_mc: Int64,
        a_xbuf: Int64, a_xflags: Int64, a_ag_uc: Int64, a_control: Int64, a_residual: Int64, a_gain: Int64,
        a_alpha: Int64, a_beta: Int64, a_next_weight: Int64, a_out: Int64, a_next_out: Int64, a_capture: Int64,
        a_trace: Int64, capture_stride: Int64, expert_rows: Int32, row_stride: Int32, rank: Int32, dry: Int32, fin_eps: Float32,
        stream: _cuda.CUstream,
    ):
        # The split-K module's ``_bmm_no_bias`` mode order: A (N, K, L), B (M, K, L), C (N, M, L).
        op(
            cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
            cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
            cute.make_tensor(c0.iterator, cute.select(c0.layout, mode=[1, 2, 0])),
            cute.make_tensor(c1.iterator, cute.select(c1.layout, mode=[1, 2, 0])),
            a_rows, a_indices, a_weights, a_fin_norm, a_fin_uc, a_fin_mc, a_xbuf, a_xflags, a_ag_uc, a_control,
            a_residual, a_gain, a_alpha, a_beta, a_next_weight, a_out, a_next_out, a_capture, a_trace, capture_stride,
            expert_rows, row_stride, rank, dry, fin_eps,
            stream,
        )


def _cute_operands(x: torch.Tensor, weight: torch.Tensor, slot0: torch.Tensor, slot1: torch.Tensor):
    """The split-K module's operand views (``_to_cute_swap``) of ``x @ weight.t()`` into either slot."""
    a0, b0, c0, _, leading = _sk._to_cute_swap(x, weight.t(), slot0, None)
    _, _, c1, _, leading1 = _sk._to_cute_swap(x, weight.t(), slot1, None)
    if leading1 != leading:
        raise RuntimeError("the two all-gather slots have different layouts")
    return a0, b0, c0, c1, leading


@functools.lru_cache(maxsize=32)
def _compiled(device_index: int, rows: int, post_eps: float, pre_eps: float, norm_fp32: bool, gain: bool,
              capture: bool, trigger: str, phases: int, max_rows: int, leading: Tuple[int, int, int],
              trace: bool = False):
    kernel = _TeamS2Kernel(rows, post_eps, pre_eps, norm_fp32, gain, capture, trigger, phases, max_rows, trace)
    a, b, c = _sk._make_compile_repr_tensors(torch.bfloat16, False, *leading)[:3]
    with torch.cuda.device(device_index):
        stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        zero64 = [Int64(0)] * 20
        return kernel, cute_ext.compile(
            _team_launch, kernel, a, b, c, c, *zero64, Int32(0), Int32(HIDDEN), Int32(0), Int32(1),
            Float32(1e-5), stream,
        )


class TeamS2Workspace:
    """The S2 team kernel's transports and control state for one TP8 group (collective construction).

    Every rank builds the same workspace in the same order; the calls on it must be issued in the same order on
    every rank, with the same row counts, serialized on one stream (graph replays included)."""

    def __init__(self, mapping: Mapping, max_rows: int = MAX_ROWS):
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )

        if mapping.tp_size != RANKS:
            raise ValueError(f"the S2 team kernel serves TP{RANKS}, got TP{mapping.tp_size}")
        self.rank = mapping.tp_rank
        self.ranks = mapping.tp_size
        self.max_rows = int(max_rows)
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._comm = _get_mnnvl_workspace_comm(mapping)
        multi = mapping.is_multi_node()
        error = None
        try:
            if not HAS_CUTE_DSL:
                raise RuntimeError(f"the CuTe DSL is unavailable: {_IMPORT_ERROR!r}")
            fin_bytes = 2 * RANKS * self.max_rows * HIDDEN * 2
            ag_bytes = 2 * RANKS * self.max_rows * COLUMNS * 2
            self._fin = _make_mnnvl_mcast_buffer(self._comm, fin_bytes, mapping, multi)
            self._ag = _make_mnnvl_mcast_buffer(self._comm, ag_bytes, mapping, multi)
            self.fin_uc = self._fin.get_uc_buffer(self.rank, (fin_bytes // 4,), torch.int32, 0)
            self.fin_mc = self._fin.get_mc_buffer((fin_bytes // 4,), torch.int32, 0)
            self.ag_uc = self._ag.get_uc_buffer(self.rank, (ag_bytes // 4,), torch.int32, 0)
            ag_mc = self._ag.get_mc_buffer((ag_bytes // 4,), torch.int32, 0)
            #: This rank's all-gather slot of each buffer on the multicast address (write-only).
            self.slots = ag_mc.view(torch.bfloat16).view(2, RANKS, self.max_rows, COLUMNS)[:, self.rank]
            with torch.cuda.device(self.device):
                self.fin_uc.fill_(FIN_SENTINEL)
                self.ag_uc.fill_(AG_SENTINEL)
                self.xbuf = torch.zeros(self.max_rows, HIDDEN, dtype=torch.bfloat16, device=self.device)
                self.xflags = torch.zeros(self.max_rows * FLAGS_PER_ROW * FLAG_STRIDE, dtype=torch.int32, device=self.device)
                self.control = torch.zeros(CONTROL_WORDS, dtype=torch.int64, device=self.device)
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "S2 team workspace failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error
        self._occupancy_logged = set()

    def is_clean(self) -> dict:
        """Every peer slab of the finalize receive area and every all-gather slot hold their sentinels."""
        fin = self.fin_uc.view(2, RANKS, -1)
        peers = [p for p in range(RANKS) if p != self.rank]
        return dict(
            team_finalize=bool((fin[:, peers] == FIN_SENTINEL).all()),
            team_allgather=bool((self.ag_uc == AG_SENTINEL).all()),
        )

    def run(
        self,
        gemm2: torch.Tensor,
        indices: torch.Tensor,
        routing: torch.Tensor,
        norm: torch.Tensor,
        fin_eps: float,
        unpool_weight: torch.Tensor,
        residual: torch.Tensor,
        gain: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        norm_fp32: bool,
        capture: Optional[torch.Tensor] = None,
        trigger: str = "exit",
        phases: int = 7,
        out: Optional[torch.Tensor] = None,
        next_out: Optional[torch.Tensor] = None,
        dry: bool = False,
        trace: Optional[torch.Tensor] = None,
    ):
        """One S2 call of ``rows = residual.shape[0]`` rows. Returns ``(updated FP32, normalized BF16)``."""
        rows = int(residual.shape[0])
        if not 1 <= rows <= self.max_rows:
            raise ValueError(f"{rows} rows on a {self.max_rows}-row workspace")
        expert_rows = int(gemm2.shape[0])
        row_stride = int(gemm2.stride(0)) if expert_rows > 1 else HIDDEN
        if out is None:
            out = torch.empty_like(residual)
        if next_out is None:
            next_out = torch.empty(rows, OUT_HIDDEN, dtype=torch.bfloat16, device=residual.device)
        slot0, slot1 = self.slots[0, :rows], self.slots[1, :rows]
        a, b, c0, c1, leading = _cute_operands(self.xbuf, unpool_weight, slot0, slot1)
        _, compiled = _compiled(
            self.device.index, rows, float(post_eps), float(pre_eps), bool(norm_fp32), True,
            capture is not None, trigger, int(phases), self.max_rows, leading, trace is not None,
        )
        cap = capture if capture is not None else next_out
        compiled(
            a, b, c0, c1,
            gemm2.data_ptr() if expert_rows > 0 else 0,
            indices.data_ptr(), routing.data_ptr(), norm.data_ptr(),
            self.fin_uc.data_ptr(), self.fin_mc.data_ptr(), self.xbuf.data_ptr(), self.xflags.data_ptr(),
            self.ag_uc.data_ptr(), self.control.data_ptr(),
            residual.data_ptr(), gain.data_ptr(), alpha.data_ptr(), beta.data_ptr(), next_weight.data_ptr(),
            out.data_ptr(), next_out.data_ptr(), cap.data_ptr(), trace.data_ptr() if trace is not None else 0,
            int(cap.stride(0)),
            expert_rows, row_stride, self.rank, 1 if dry else 0, float(fin_eps),
            _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )
        return out, next_out
