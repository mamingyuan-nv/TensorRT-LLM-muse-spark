# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""A sliding-window layer's decode attention block, from the QKV projection to o_proj's input.

Between the QKV projection and the output projection a sliding-window decode
step of this target launches four dependent kernels: ``preattn_prep`` (the
weightless Q/K norms, the query pre-scale, RoPE and the gate copy),
``paged_decode_attention``'s split and combine, and the output norm-gate. The
window's FP8 K/V is half a megabyte, so the block is launch edges and the
dependent loads behind each one, not bytes.

This entry is that block with fewer edges, in the same arithmetic:

* The split kernel reads what does not depend on its predecessor *before*
  ``griddepcontrol.wait``: the sequence length, the block-table entries of its
  key block, the cached K/V of the keys before this step (``j < past``), and,
  with ``fused_prep``, the step's positions and their RoPE table rows. Only the
  projection operand is read after the wait.
* ``fused_prep``: the split programs normalize, scale and rotate their own
  query rows and the step's keys from the raw projection, with
  ``preattn_prep``'s statements (its thread-order sum, ``rsqrt.approx.ftz``,
  BF16 roundings, ``fma.rn.ftz`` / ``mul.rn.ftz`` rotation), so the prep
  launch is gone. The gate stays where the projection put it.
* ``gate``: the combine kernel applies the per-head RMSNorm and the BF16
  sigmoid gate to the head it has just merged, with the built-in norm-gate
  kernel's summation tree written out, and lets the output projection launch
  right after its own wait, as the PDL norm-gate copy does.

Every value is the one the four-kernel chain computes, bit for bit: the KV
cache bytes, the attention output and the gated o_proj input.

Each program of the split grid owns exactly one 32-key block (``num_splits``
must cover the window's largest block count, which ``window_splits`` does);
that is what lets its cached K/V be read before the wait.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from ...sm107_defaults import env as _sm107_env

try:
    from triton.language.extra import libdevice
except ImportError:  # the pre-3.2 layout
    from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

from .paged_decode_attention import (
    BLOCK_N,
    MAX_ROWS,
    NUM_WARPS,
    Q_PER_KV,
    ROWS_PER_PROGRAM,
    _to_cache_fp8,
)
from .paged_decode_attention import HEAD_DIM as _HEAD_DIM
from .paged_decode_attention import paged_decode_attention as _paged_decode_attention
from .preattn_prep import _normalize, _rotate, _rsqrt_approx_ftz
from .preattn_prep import preattn_prep as _preattn_prep

HEAD_DIM = _HEAD_DIM
#: Stages of the split kernel's key loop: it runs at most once per program.
NUM_STAGES = 1

#: MUSESPARK_OPEN_SWA_MAXNREG=1: cap the split kernel's registers per launch so its grid fits one wave.
#: Read once at import; unset or 0 launches exactly as the image does. Register
#: allocation only: the same statements, so the same bits (outputs, KV cache bytes and partials checked
#: identical over 8 seeds x 1..8 requests at 2 and 4 KV heads).
_SWA_MAXNREG = _sm107_env("MUSESPARK_OPEN_SWA_MAXNREG", "0") == "1"
#: The split kernel takes 144 registers (3 CTAs of 4 warps per SM); 128 fits 4 and 96 fits 5.
_SPLIT_CTAS_PER_SM = {None: 3, 128: 4, 96: 5}
_SM_COUNT = {}
#: MUSESPARK_OPEN_SWA_ROWS64=1: on decode steps of 2+ sequences (``swa_block_multi_attention``) each split program
#: covers all 64 query rows of its KV head (8 tokens x 8 query heads) instead of 32, which halves the split grid.
#: NOT bit-identical: the softmax row sum l of each 32-key block is reduced in another
#: order (a different warp layout of the [64, 32] scores), so l differs by up to 4 fp32 ulp on about a third of
#: the rows and roughly 1 in 10^5 BF16 outputs flips by one ulp; S, P, P.V, m, the combine, the norm-gate and every
#: KV cache byte are unchanged. One-sequence steps keep the image's 32-row programs. Read once at import.
_SWA_ROWS64 = _sm107_env("MUSESPARK_OPEN_SWA_ROWS64", "0") == "1"
#: Warps of the 64-row split per (KV heads per rank, sequences), the faster of 4 and 8 as measured in the 46-layer
#: PDL graph; 4 elsewhere. ROWS64 applies only where the image's 32-row grid takes more than one wave.
_ROWS64_WARPS = {(4, 2): 8, (2, 4): 8}
#: MUSESPARK_OPEN_SWA_ONE_LAUNCH=1: decode steps of 2+ sequences run the whole block (prep, attention, merge,
#: norm-gate, cache write) in ONE launch (``_swa_one_launch_kernel``) when its grid fits one CTA per SM and the
#: image's 32-row split grid would take more than one wave. NOT bit-identical (see that kernel). Precedence:
#: ONE_LAUNCH, then ROWS64, then MAXNREG. Read once at import.
_SWA_ONE_LAUNCH = _sm107_env("MUSESPARK_OPEN_SWA_ONE_LAUNCH", "0") == "1"
#: Keys per one-launch program: 17 programs per (sequence, KV head) cover the 66 key blocks of a 2048-key window.
_ONE_LAUNCH_KEYS = 128
#: MUSESPARK_OPEN_SWA_PREP_SPLIT=1: on decode steps of 2+ sequences whose 32-row split grid takes more than one
#: wave, run the prep as its own launch (``preattn_prep``, dependents released at its entry) and the block on its
#: fused operand -- the image's own ``SwaBlockPlan.fused_prep=False`` composition, certified bit-identical to the
#: fused-prep build. Bit-identical; the split programs then load prepared rows instead of each re-running the
#: query prep, so the split grid is lighter. Applied after ONE_LAUNCH (which needs the raw projection)
#: and before ROWS64 / MAXNREG (which then apply to the unfused launch). Read once at import.
_SWA_PREP_SPLIT = _sm107_env("MUSESPARK_OPEN_SWA_PREP_SPLIT", "0") == "1"
#: MUSESPARK_OPEN_SWA_ONE2=1: TEP4 decode steps of 2..4 sequences (4 KV heads per rank)
#: and TEP8 steps of 5..8 sequences (2 KV heads per rank;
#: fused prep with the norm-gate, 32-key pages) run the whole sliding-window block in ONE launch -- prep, K/V append,
#: window attention over 17 programs of 128 keys per (sequence, KV head), a merge by the last 4 programs of each group
#: to arrive and the norm-gate. The appended K/V bytes are the image's; the output is not bit-identical (its own
#: softmax split and merge; mean error vs the float reference within ~7 % of the image's). Grids above one wave
#: (17 x 4 x 4 = 272 programs) run with 128 registers (2 CTAs/SM). Other shapes take the paths below unchanged.
_SWA_ONE2 = _sm107_env("MUSESPARK_OPEN_SWA_ONE2", "0") == "1"
_ONE2_KEYS = 128
#: ONE2 at TEP8 also takes decode steps of 5..8 sequences (2 KV heads per rank), which the image runs on the
#: built-in FMHA; kernels/swa_block/attention.py lifts the wide_swa_block cap to it for those layers.
_ONE2_MAX_REQUESTS = 8

#: The one-cluster SWA block (CL8) has one kernel source, built per KV-head count (``hkv``), and two gates, each
#: serving only its own head count and request range:
#: - MUSESPARK_OPEN_SWA_CL8 (``_SWA_CL8``): TEP4, 4 KV heads per rank, 2..4 requests ("all": also 1).
#: - MUSESPARK_OPEN_TEP8_SWA_CL8 (``_TEP8_SWA_CL8``): TEP8, 2 KV heads per rank, 5..8 requests.
#:
#: MUSESPARK_OPEN_SWA_CL8: "1" -- TEP4 decode steps of 2..4 requests (4 KV
#: heads and 32 query heads per rank, 32-key FP8 pages, window 2048, fused prep with the norm-gate, q_fp8, at most 8
#: rows per request) run the whole sliding-window block as ONE cluster launch instead of ONE2: grid (8, 4, requests),
#: cluster of 8 CTAs per (request, KV head), each CTA one SM (320 threads, 180 KB dynamic SMEM requested); before the
#: dependency wait the page ids and the window's cached K/V; after it the q/k prep (preattn_prep's statements), the
#: step's K/V append (the image's bytes), mma.sync attention over 288 keys per CTA (FP8 Q.K^T, f16 P.V), and the
#: partials merged through distributed shared memory (st.async + mbarrier), then the norm-gate. "all" also takes
#: one-request steps. Outputs are not bit-identical to ONE2 (another softmax partition, P in f16): GSM8K. Unset or "0"
#: = unchanged. Read once at import; the kernel is compiled with NVRTC on its first eager call per device (a call
#: inside a CUDA-graph capture before that falls back to the ONE2 path and warns once).
_SWA_CL8 = _sm107_env("MUSESPARK_OPEN_SWA_CL8", "0")
#: Opt-in: MUSESPARK_OPEN_TEP8_SWA_CL8=1 -- TEP8 decode steps of 5..8 requests (2 KV heads and 16
#: query heads per rank, 32-key FP8 pages, window 2048, fused prep with the norm-gate, q_fp8, at most 8 rows per
#: request) run the whole sliding-window block as ONE cluster launch instead of ONE2: the TEP4 CL8 kernel
#: (the fixed build: no ``__restrict__`` on the QKV projection or the gate)
#: compiled with 2 KV heads per rank (``-DHKV=2``), grid (8, 2, requests), cluster of 8 CTAs per (request, KV head),
#: 320 threads, 180 KB dynamic SMEM, one CTA per SM. Each CTA computes what the TEP4 build computes for its (request, KV head):
#: 8 query heads of 64 per KV head at both TP sizes. Not bit-identical to ONE2 (another softmax partition, P in f16);
#: K/V cache bytes are the image's. Unset or "0" = unchanged. Read once at import; compiled with NVRTC on the
#: first eager call per device (a call inside a capture before that keeps the ONE2 path and warns once).
_TEP8_SWA_CL8 = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8", "0")
#: Requests per step the TEP8 CL8 path takes (the ONE2 range at 2 KV heads).
#: MUSESPARK_OPEN_TEP8_SWA_CL8_MIN_REQUESTS (default 5 = unchanged): the smallest TEP8 multi-request step CL8
#: takes (2..5). CL8 computes each (request, KV head) in its own 8-CTA cluster, so a request's output and K/V bytes do
#: not depend on the other requests of the step (device-checked: 2 / 4 requests == the same requests inside an
#: 8-request call); lowering it gives 2..4-request steps the per-request bits they already get in 5..8-request steps.
_CL8_TEP8_MIN_REQUESTS = min(
    5, max(2, int(_sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_MIN_REQUESTS", "5") or 5))
)
#: MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS (default 8 = unchanged; 8..31): the largest TEP8 multi-request step CL8 takes.
#: Above 8 requests (more (request, KV head) clusters than the one-CTA build keeps co-resident) every call runs the
#: two-CTA build, also where its clusters take more than one wave: lab-measured faster than the one-CTA build at 16, 24
#: and 31 requests, and near one wave up to 16 requests (GB300: about 30 co-resident 8-CTA clusters). Each (request,
#: KV head) is its own cluster, so a request's output and K/V bytes are the ones it gets in a 5..8-request step (the
#: range the TEP8 CL8 gate serves without this knob). ``swa_block_multi_attention`` and ``wide_swa_block`` then take
#: steps of up to this many requests on 2-KV-head layers; a step of more than 8 requests that CL8 cannot serve raises.
_CL8_TEP8_MAX_REQUESTS = min(
    31, max(8, int(_sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS", "8") or 8))
)
#: The requests a TEP8 step had to stay within before the knob above: CL8's and ONE2's range.
_CL8_TEP8_BASE_MAX_REQUESTS = 8
#: MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA=1 (default off): a TEP8 CL8 step whose (request, KV head) clusters do not
#: all fit one wave at one CTA per SM (GB300: at most 15 8-CTA clusters co-resident, so 8 requests x 2 KV heads = 16
#: run in two waves) launches a second build of the same source with ``__launch_bounds__(320, 2)`` (ptxas caps it at
#: 96 registers) and 100 KB of dynamic SMEM (the layout ends at 97,544 B), two CTAs per SM. Same statements, so the
#: same bits (device-checked on GB300: output and K/V bytes equal at 2..8 requests). Steps that fit one wave keep the
#: one-CTA build (the capped build spills and is slower there). Unset or "0" = unchanged.
_CL8_2CTA = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA", "0") == "1"
_CL8_SMEM_2CTA = 100 * 1024
#: MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS=M (default 0 = off; 17..31, other positive values clamp into it): TEP8
#: decode steps of more requests than the layer takes without it (8, or MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS
#: under the CL8 gate) and at most M run the sliding-window block as CL4: the CL8 source built with a 4-CTA cluster
#: per (request, KV head) (``-DS=4 -DPAGES=17``: 544 keys per CTA), two CTAs per SM (96 registers, 108 KB of dynamic
#: SMEM: Q and K are overlaid by the merge mailbox once the attention is past them), so 31 requests x 2 KV heads = 248
#: CTAs run in one wave where CL8's two-CTA build takes two. Each attention warp takes one softmax segment of 272 keys
#: (two passes: the maxima, then P = 2^(s * scale - m) in f16 and P.V / P.1 as CL8 computes them) and each row merges
#: 4 partials instead of 8, so the output is not bit-identical to CL8 (a tolerance item); the K/V cache bytes are the
#: image's, and each (request, KV head) is its own cluster, so a request's bits do not depend on the other requests of
#: the step. ``swa_block_multi_attention`` and ``wide_swa_block`` take steps of up to M requests on 2-KV-head layers;
#: a step in CL4's range that CL4 cannot serve raises. Unset or "0" = unchanged. Compiled with NVRTC on the first eager
#: call per device (a CL4-range call inside a capture before that raises).
_CL4_TEP8_MAX_REQUESTS = int(_sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS", "0") or 0)
_CL4_TEP8_MAX_REQUESTS = (
    0 if _CL4_TEP8_MAX_REQUESTS <= 0 else min(31, max(17, _CL4_TEP8_MAX_REQUESTS))
)
#: MUSESPARK_OPEN_TEP8_SWA_CL4_VFP8=1 (A/B only): CL4 keeps the window's V as its FP8 bytes in SMEM (74 KB) and
#: widens them to f16 (exactly, the same values) at every P.V MMA instead of once on load.
_CL4_VFP8 = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL4_VFP8", "0") == "1"
#: CL4's S = Q K^T: four chained f16 k16 MMAs per tile on the FP8 operands widened exactly (-DCL4_QK16=1, the default:
#: how sm_103 runs the FP8 MMA, without its separate f32 add of each k32 product into S; lab-measured ~1 us/layer faster
#: at 16..31 requests, the same error statistics). MUSESPARK_OPEN_TEP8_SWA_CL4_QK16=0 (A/B only): CL8's FP8 MMA.
_CL4_QK16 = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL4_QK16", "1") != "0"
#: MUSESPARK_OPEN_TEP8_SWA_CL4_ONLINE=1 (A/B only, -DCL4_ONLINE=1): one pass over the warp's keys with running row
#: maxima (O and l rescaled when one grows) instead of the two passes (maxima, then P / P.V / P.1).
_CL4_ONLINE = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL4_ONLINE", "0") == "1"
#: CL4's dynamic SMEM: the layout's end (SMEM_END in the source), V in f16 / in FP8.
_CL4_SMEM = {False: 110_736, True: 75_920}
#: MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS=N (default 0 = unchanged; README gen_tep8 11.10): a TEP8 multi-request
#: CL8 (or CL4) call of at least N requests is launched WITHOUT the programmatic-serialization attribute, so its grid
#: starts only once the QKV projection before it has completed, but it still runs ``griddepcontrol.wait`` (then a
#: no-op) and ``griddepcontrol.launch_dependents`` right after it, so the output projection behind it (launched with
#: PDL) still becomes resident early. Why: launched early, the 8-CTA clusters land while the QKV GEMM's CTAs drain and
#: are placed around them; at 16 requests (32 clusters of the two-CTA build, 36 co-resident on an idle device) that
#: online placement leaves room for fewer than 32, so 86 % of the layers run a second wave (in the engine and in the M0
#: chain alike: 23-27 us instead of 14). On an idle device all 32 land at once. A launch property only: the same kernel,
#: the same statements, the same bits (pre-wait loads then read what they would read after the wait: the QKV grid has
#: completed and stream order makes its stores visible). Read once at import.
_CL8_TEP8_LATE_MIN_REQUESTS = int(_sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS", "0") or 0)
#: CL8 debug knobs (engine failure): MUSESPARK_OPEN_SWA_CL8_PDL=0 launches CL8 without PDL;
#: MUSESPARK_OPEN_SWA_CL8_TRIGGER=end lets dependents launch only after the output store (default: right after the wait).
_CL8_PDL = _sm107_env("MUSESPARK_OPEN_SWA_CL8_PDL", "1") != "0"
_CL8_TRIGGER_END = _sm107_env("MUSESPARK_OPEN_SWA_CL8_TRIGGER", "") == "end"
#: MUSESPARK_OPEN_SWA_CL8_PREWAIT=0: CL8 waits at entry (no global load before the dependency wait).
_CL8_NO_PREWAIT = _sm107_env("MUSESPARK_OPEN_SWA_CL8_PREWAIT", "1") == "0"
#: MUSESPARK_OPEN_SWA_CL8_DEBUG=<path prefix>: CL8 re-reads every pre-wait input after the dependency wait and counts
#: the ones that changed (per device, int64 [seq_len, window page id, window K/V bytes, new-row page id, RoPE row,
#: CTAs checked]); eager multi-op calls append the running counts to <prefix>.dev<d>.txt every 500 calls.
_CL8_DEBUG = _sm107_env("MUSESPARK_OPEN_SWA_CL8_DEBUG", "")
#: MUSESPARK_OPEN_SWA_CL8_RESTRICT=1 (A/B only): qkv and gate get the original `const __restrict__` back, under which the
#: gate load is scheduled above griddepcontrol.wait (the engine failure). Default: the fix, no qualifier.
_CL8_RESTRICT_PRODUCED = _sm107_env("MUSESPARK_OPEN_SWA_CL8_RESTRICT", "0") == "1"
#: MUSESPARK_OPEN_SWA_CL8_PREWAIT=cg: the pre-wait loads bypass L1 (ld.global.cg).
_CL8_PREWAIT_CG = _sm107_env("MUSESPARK_OPEN_SWA_CL8_PREWAIT", "1") == "cg"
_CL8_DBG = {}
_CL8_SMEM = 180 * 1024
_CL8_SRC = r"""
typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;

#define D 64
#define PG 32
#ifndef HKV
#define HKV 4  // KV heads per rank (tep4); -DHKV=2 builds tep8
#endif
#define GQ 8
#define R 64
// The cluster: S CTAs per (request, KV head), PAGES 32-key pages each. S = 8, PAGES = 9 is CL8 (the default build);
// -DS=4 -DPAGES=17 builds CL4 (the "#if S != 8" parts below), and in CL4 -DV_FP8=1 keeps V as FP8 bytes in SMEM.
#ifndef S
#define S 8
#endif
#ifndef PAGES
#define PAGES 9
#endif
#ifndef V_FP8
#define V_FP8 0
#endif
#define KEYS (PAGES * PG)
#define RM (R / S)
#define NPART S
#define WINDOW 2048
#define ROWF 68
#define NT 320
#define NTM 256  // the attention warps 0-7; warps 8-9 prep the step's new keys and values
#if S != 8 && (defined(CL8_DEBUG) || defined(CL8_INSTR) || defined(CL8_ABL))
#error "the CL8 debug / instrumentation builds are CL8 (S = 8) only"
#endif
#if S == 8 && V_FP8
#error "V_FP8 is a CL4 build option"
#endif
#if S == 8
#define SK_OFF 0                         // K: FP8 [288][64 B]
#define SV_OFF (KEYS * D)                // V: f16 [288][128 B]
#define SQ_OFF (SV_OFF + KEYS * D * 2)   // Q: FP8 [64][64 B]
#define RECV_OFF (SQ_OFF + R * D)
#define SIDS_OFF (RECV_OFF + NPART * RM * ROWF * 4)
#define WID_OFF (SIDS_OFF + 128)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)          // key-half combine scratch [4][36][32] floats
#define BAR_OFF (SCR_OFF + 4 * 36 * 32 * 4)
#define RECV_BYTES (S * RM * 66 * 4)            // 8 senders x 8 rows x (64 O + m + l)
#else
// CL4: 544 keys per CTA. Q and K come first; once every attention warp of the CTA is past them (named barrier 1),
// the merge mailbox (RECV) and the key-half combine scratch (SCR) take their place, so the CTA ends at 108 KB with V
// in f16 (74 KB with V_FP8) and two CTAs fit an SM. Peers write RECV only after the cluster barrier, which this CTA
// arrives at once its attention warps are past K.
#define HK (KEYS / 2)                   // keys per attention warp (one key half)
#define NCH (HK / 16)                   // 16-key chunks per attention warp
#define CL4_CH ((PAGES * 128 + NTM - 1) / NTM)  // 16-byte chunks of K (and of V) each attention thread loads
#define SQ_OFF 0                        // Q: FP8 [64][64 B]
#define SK_OFF (R * D)                  // K: FP8 [544][64 B]
#define SV_OFF (SK_OFF + KEYS * D)      // V: f16 [544][128 B] (V_FP8: FP8 [544][64 B])
#define SV_BYTES (KEYS * D * (V_FP8 ? 1 : 2))
#define RECV_OFF 0                      // after the attention: [S senders][16 rows][ROWF] floats
#define SCR_OFF (RECV_OFF + NPART * RM * ROWF * 4)
#define WID_OFF (SV_OFF + SV_BYTES)
#define CS_OFF (WID_OFF + 128)
#define BAR_OFF (CS_OFF + 8 * 64 * 4)
#define SMEM_END (BAR_OFF + 16)
static_assert(HK % 16 == 0, "16-key chunks");
static_assert(SCR_OFF + 4 * 36 * 32 * 4 <= SV_OFF, "RECV and SCR alias Q and K only");
#endif
#define NEG_INF __int_as_float(0xff800000)
#ifdef CL8_POS64
typedef long long pos_t;  // int64 position ids (a compile-time variant: a runtime select costs ~2 us here)
#else
typedef int pos_t;
#endif
#ifndef CL8_ABL
#define CL8_ABL 0
#endif
// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor while this grid already
// runs. Declared `const __restrict__`, it is data the compiler may treat as invariant for the whole kernel: the original
// build loaded the gate through the read-only path (LDG.E.CONSTANT) ABOVE griddepcontrol.wait (ACQBULK) and so read
// the previous layer's gate in the engine (GSM8K 2/400). These two pointers therefore carry no __restrict__ (plain
// LDG after ACQBULK, checked in the SASS). CL8_RESTRICT_PRODUCED restores
// the original qualifier, for the A/B only.
#ifdef CL8_RESTRICT_PRODUCED
#define PRODUCED __restrict__
#else
#define PRODUCED
#endif
#ifdef CL8_PREWAIT_CG
#define LDP(p) __ldcg(p)  // pre-wait loads at L2 (ld.global.cg), never from a line the SM's L1 kept from an older grid
#else
#define LDP(p) (*(p))
#endif
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, 256;" ::: "memory"); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
// 64-byte rows (FP8 tiles): 16-byte chunk XOR (row / 2) % 4, conflict-free for ldmatrix's 8 rows
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ u32 ex2h2(u32 x) { u32 r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void mma16832(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float f_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r; }
// two fp32 -> f16x2 (lo in the low half)
__device__ __forceinline__ u32 f16x2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void st_async2(u32 addr, float a, float b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(addr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster2(u32 addr, float a, float b) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}
#if S != 8
// 16 bytes global -> shared, at L2 (cp.async.cg): the window's cached K (and V_FP8's V) land without registers
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm32(dst)), "l"(__cvta_generic_to_global(src)) : "memory");
}
// S = Q K^T of one 16-key chunk (two n8 tiles): CL8's ldmatrix / MMA statements for tiles n, n + 1. ka[kk] is the
// lane's ldmatrix address of dims 32kk.. in the chunk (swz8 of a row 16c + r is swz8 of row r + 1024c bytes)
#ifndef CL4_QK16
#define CL4_QK16 0
#endif
#ifndef CL4_ONLINE
#define CL4_ONLINE 0
#endif
#if CL4_QK16
// CL4_QK16: the FP8 MMA as sm_103 runs it (both operands widened to f16 exactly, two k16 MMAs per k32), with the four
// k16 MMAs of a tile chained into one f32 accumulator (no separate add of each k32 product into S): qa holds Q widened,
// [kk][half][4], half 0 / 1 the low / high byte pairs of each FP8 register
typedef u32 cl4_q_t[2][2][4];
__device__ __forceinline__ void cl4_qk(const u32 (&ka)[2], const cl4_q_t& qa, float* s0, float* s1) {
#pragma unroll
  for (int e = 0; e < 4; ++e) s0[e] = s1[e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    u32 b0, b1, b2, b3;
    ldsm4(ka[kk], b0, b1, b2, b3);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const u32* a = qa[kk][hf];
      mma16816(s0, a[0], a[1], a[2], a[3], e4m3x2_f16x2(b0 >> (16 * hf)), e4m3x2_f16x2(b1 >> (16 * hf)));
      mma16816(s1, a[0], a[1], a[2], a[3], e4m3x2_f16x2(b2 >> (16 * hf)), e4m3x2_f16x2(b3 >> (16 * hf)));
    }
  }
}
#else
typedef u32 cl4_q_t[2][4];
__device__ __forceinline__ void cl4_qk(const u32 (&ka)[2], const cl4_q_t& qa, float* s0, float* s1) {
#pragma unroll
  for (int e = 0; e < 4; ++e) s0[e] = s1[e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    u32 b0, b1, b2, b3;
    ldsm4(ka[kk], b0, b1, b2, b3);
    mma16832(s0, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
    mma16832(s1, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
  }
}
#endif
// CL8's mask of one n8 tile at key jt: rows lo (s[0], s[1]) and hi (s[2], s[3]) keep the keys of their ranges
__device__ __forceinline__ void cl4_mask(float* s, int jt, int c4, int jlo_lo, int jhi_lo, int jlo_hi, int jhi_hi) {
  const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
  if (!(in_lo && in_hi)) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) s[e] = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) s[2 + e] = NEG_INF;
    }
  }
}
#endif

// preattn_prep's norm (+ scale) and RoPE of one thread's 16 dims (quarter `qt` = lanes 2qt, 2qt+1 of a 64-wide
// head). The head's four quarters are lanes 4k .. 4k+3 of the warp (lane ^ 1, lane ^ 2). y: BF16 values as fp32.
__device__ __forceinline__ void prep16(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                       int rope) {
  float sl[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = f_add(f_mul(x[8 * j], x[8 * j]), f_mul(x[8 * j + 1], x[8 * j + 1]));
#pragma unroll
    for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[8 * j + e], x[8 * j + e]));
    sl[j] = s;
  }
  float u = f_add(sl[0], sl[1]);                                 // lane bit 0
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 1));        // lane bit 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 2));    // lane bit 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float c = cs_row[qt * 8 + p], s = cs_row[32 + qt * 8 + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, s)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, s)));
    }
  }
}

__device__ __forceinline__ void load16_bf16(const u16* p, float* x) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * i);
    x[8 * i + 0] = bf2f(v.x); x[8 * i + 1] = bf2f(v.x >> 16);
    x[8 * i + 2] = bf2f(v.y); x[8 * i + 3] = bf2f(v.y >> 16);
    x[8 * i + 4] = bf2f(v.z); x[8 * i + 5] = bf2f(v.z >> 16);
    x[8 * i + 6] = bf2f(v.w); x[8 * i + 7] = bf2f(v.w >> 16);
  }
}

extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8(const u16* PRODUCED qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* PRODUCED gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  TSTAMP(0);
#ifdef CL8_INSTR
  if (tid == 0) { u32 sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + 9] = sm_; }
#endif

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
#ifdef CL8_NO_PREWAIT
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = __fdiv_rn(1.0f, scale);
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
#if S != 8
  if (tid == 0) {
    u32 dyn;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
    if (dyn < SMEM_END) __trap();
  }
#endif
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
#if S == 8
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES) : "memory");
#else
    // the tokens this CTA merges are rank, rank + S, ... < M: S senders x 8 rows x (64 O + m + l) each
    const int own = rank < M ? (M - 1 - rank) / S + 1 : 0;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(own * S * GQ * 66 * 4) : "memory");
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if S == 8
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V into registers, each thread loading its own pages' ids (no SMEM hand-off):
  // keys < past only; keys >= L and missing pages are zero; keys in [past, L) are the step's own (warps 8-9)
  uint4 rb[9];
#ifdef CL8_DEBUG
  int pids_dbg[9];
#endif
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
#ifdef CL8_DEBUG
#pragma unroll
    for (int i = 0; i < 9; ++i) pids_dbg[i] = pids[i];
#endif
  } else {
#else
  // CL4, warps 0-7: the window's cached K straight into SMEM (cp.async), V into registers to be widened to f16 after
  // the wait (V_FP8: also cp.async, as its bytes); keys < past only, keys >= L and missing pages zero, keys in
  // [past, L) the step's own (warps 8-9). Chunk i of thread tid: page 2 i + tid / 128, 16-byte chunk tid % 128.
  // This CTA arrives at the cluster barrier only once its attention warps are past Q and K (RECV and SCR alias them).
#if !V_FP8
  uint4 rb[CL4_CH];
#endif
  if (tid < NTM) {
    const int w = tid & 127;
    int pk[CL4_CH], pv[CL4_CH];
#pragma unroll
    for (int i = 0; i < CL4_CH; ++i) {
      const int p = 2 * i + (tid >> 7), page = first_page + p;
      const bool cached = p < PAGES && page * PG < past;
      pk[i] = cached ? LDP(btr + page) : -1;
      pv[i] = cached ? LDP(btr + bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < CL4_CH; ++i) {
      const int p = 2 * i + (tid >> 7), krow = p * PG + (w >> 2), key = key0 + krow;
      if (p < PAGES) {
        const bool step_row = key >= past && key < L;
        uint4* dk = reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, w & 3));
        if (pk[i] >= 0 && key < past)
          cp_async16(dk, pool + ((long long)pk[i] * HKV + h) * (PG * D) + w * 16);
        else if (!step_row)
          *dk = make_uint4(0u, 0u, 0u, 0u);
#if V_FP8
        uint4* dv = reinterpret_cast<uint4*>(smem + SV_OFF + swz8(krow, w & 3));
        if (pv[i] >= 0 && key < past)
          cp_async16(dv, pool + ((long long)pv[i] * HKV + h) * (PG * D) + w * 16);
        else if (!step_row)
          *dv = make_uint4(0u, 0u, 0u, 0u);
#else
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (pv[i] >= 0 && key < past)
          v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pv[i] * HKV + h) * (PG * D) + w * 16));
        rb[i] = v;
#endif
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  } else {
#endif
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
#ifndef CL8_TRIGGER_END
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
  __syncthreads();  // wpid / RoPE rows
#ifdef CL8_DEBUG
  // which pre-wait input changed by the time the dependency wait returned (tbuf: 0 seq_len, 1 window page id,
  // 2 window K/V bytes, 3 new-row page id, 4 RoPE row, 5 CTAs checked)
  if (pdl) {
    if (tid == 0) {
      if (__ldcg(seq_lens + req) != L) atomicAdd(&tbuf[0], 1ull);
      atomicAdd(&tbuf[5], 1ull);
    }
    if (tid < NTM) {
      unsigned long long nb = 0, nk = 0;
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
        const int pid2 = (page * PG < past) ? __ldcg(btr + kv * bt_kv_stride + page) : -1;
        nb += (pid2 != pids_dbg[i]);
        const int c = i * NTM + tid, w = c & 127, key = (first_page + p) * PG + (w >> 2);
        if (pids_dbg[i] >= 0 && key < past) {
          const uint4 v2 = __ldcg(reinterpret_cast<const uint4*>(pool + ((long long)pids_dbg[i] * HKV + h) * (PG * D) + w * 16));
          nk += (v2.x != rb[i].x || v2.y != rb[i].y || v2.z != rb[i].z || v2.w != rb[i].w);
        }
      }
      if (nb) atomicAdd(&tbuf[1], nb);
      if (nk) atomicAdd(&tbuf[2], nk);
    } else {
      const int u = tid - NTM;
      if (u < 16) {
        const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
        int pid = -1;
        if (t < M && page >= first_page && page < first_page + PAGES) pid = __ldcg(btr + kv * bt_kv_stride + page);
        if (pid != wpid[2 * t + kv]) atomicAdd(&tbuf[3], 1ull);
      }
      if (rope) {
        unsigned long long nr = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int i = k * 64 + u, t = i >> 6, c = i & 63;
          const float v = (t < M) ? __ldcg(cos_sin + (long long)__ldcg(positions + req * M + t) * 64 + c) : 0.f;
          nr += (__float_as_uint(v) != __float_as_uint(cs[i]));
        }
        if (nr) atomicAdd(&tbuf[4], nr);
      }
    }
  }
#endif
  TSTAMP(2);
#if S == 8
  // gate of the token this CTA merges (token `rank`): warp = query head, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (rank < M && warp < 8) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + rank) * gate_tok_stride +
                                                 (long long)(h * GQ + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
#endif
  // query rows: row = token * 8 + query head, four threads per row (16 dims each). The q loads are issued first,
  // the window's K/V tiles are written while they are in flight, then the prep runs.
  if (warp < 8) {
    const int row = tid >> 2, qt = tid & 3, t = row >> 3, qh = h * GQ + (row & 7);
    float x[16], y[16];
    if (t < M) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (long long)qh * q_stride + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
#if S == 8
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
#elif !V_FP8
    // CL4: the window's V tiles, widened to f16 (exact) as CL8 does
#pragma unroll
    for (int i = 0; i < CL4_CH; ++i) {
      const int p = 2 * i + (tid >> 7), w = tid & 127, krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (p >= PAGES || (key >= past && key < L)) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      uint4 a, b;
      a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
      b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
      *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
      *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
    }
#endif
    if (CL8_ABL == 5) {
#pragma unroll
      for (int i = 0; i < 16; ++i) y[i] = x[i];
    } else {
      prep16(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, rope);
    }
    u32 q8[4];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float a = 0.f, b = 0.f;
      if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token
  // the step's rows are consecutive positions on at most two pages: this CTA holds one iff it holds the first or last
  if (warp >= 8 && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_f16x2(e);
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      const int row = pos - key0;
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
#if V_FP8
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
#else
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
#endif
      }
    }
  }
#if S != 8
  asm volatile("cp.async.wait_all;" ::: "memory");  // this thread's K (and V_FP8 V) chunks; the barrier shares them
#endif
  __syncthreads();
  TSTAMP(3);

#if S != 8
  // warps 8-9 are done with SMEM: they arrive at the cluster barrier now (the attention warps after Q and K)
  if (warp >= 8) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
#if S == 8
  if (warp < 8) {  // ======== attention warps
  // ---------------- S = Q K^T: warp w = row block rb (rows 16rb.., tokens 2rb, 2rb+1) x key half kh (144 keys)
  const int rb = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int jhi_u = max(jhi_lo, jhi_hi);  // the union of both rows' ranges is [jlo_lo, jhi_u]
  const int kbase = key0 + kh * 144;
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
  if (CL8_ABL != 1) {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  TSTAMPM(4);
  // mask (only tiles that straddle a row's range), softmax over the warp's 144 keys; the scale (> 0) is folded
  // into the exponent: p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  // ONE2's m is max(-1e30, max(s * scale)); here m is kept in raw units and scaled once
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU (ex2.approx.f16x2: two per op); the row sums come from the
  // P.V MMA itself (a ones column), so they are the sums of exactly the P values that weigh V
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = (CL8_ABL == 3) ? xl : ex2h2(xl);
    ph[n] = (CL8_ABL == 3) ? xh : ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      if (CL8_ABL == 1 || CL8_ABL == 2) continue;
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  TSTAMPM(6);
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 4 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: row lo -> CTA t_lo, row hi -> CTA t_hi (only tokens < M: no CTA waits for the others)
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    const float dq_lo = dequant, dq_hi = dequant;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
  }  // ======== attention warps
#else
  if (warp < 8) {  // ======== CL4 attention warps
  // warp w = row block rb (rows 16rb.., tokens 2rb, 2rb+1) x key half kh (HK = 272 keys), in 16-key chunks. HK keys
  // of scores do not fit the 2-CTA register budget, so the softmax of the warp's keys takes two passes: the row
  // maxima, then S again (the same MMAs, so the same values), P = 2^(s * scale - m) in f16 and O = P V, l = P . 1 as
  // CL8 computes them. One softmax segment per warp, as in CL8 (272 keys instead of 144).
  const int rb = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
#if CL4_QK16
  cl4_q_t qk;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qk[kk][0][i] = e4m3x2_f16x2(qa[kk][i]);
      qk[kk][1][i] = e4m3x2_f16x2(qa[kk][i] >> 16);
    }
#else
  const cl4_q_t& qk = qa;
#endif
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int jhi_u = max(jhi_lo, jhi_hi);  // the union of both rows' ranges is [jlo_lo, jhi_u]
  const int kbase = key0 + kh * HK;
  // the chunks that hold a key of [jlo_lo, jhi_u]; every other chunk is masked whole (P = 0: adds exactly nothing)
  const int c_first = max(0, (jlo_lo - kbase) >> 4), c_last = min(NCH - 1, (jhi_u - kbase) >> 4);
  // chunks [c_in0, c_in1] lie inside both rows' ranges ([jlo_hi, min(jhi_lo, jhi_hi)]): the mask leaves them as they are
  const int c_in0 = (jlo_hi - kbase + 15) >> 4, c_in1 = (min(jhi_lo, jhi_hi) - kbase - 15) >> 4;
  // the lane's ldmatrix addresses in chunk 0 of the warp's keys (K: + 1024 B per chunk, V: + 16 rows per chunk)
  u32 ka[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
    ka[kk] = sm32(smem + SK_OFF) + swz8(kh * HK + 8 * (mi >> 1) + rin, 2 * kk + (mi & 1));  // codespell:ignore
#if CL4_ONLINE
  // CL4_ONLINE: one pass. The row maxima run along the chunks (scaled, from CL8's floor -1e30); when one grows, the O
  // and l gathered so far are scaled by 2^(old - new) before the chunk's P = 2^(s * scale - m) (<= 1) is added.
  float ms_lo = -1.0e30f, ms_hi = -1.0e30f;
#else
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll 1
  for (int c = c_first; c <= c_last; ++c) {
    float s0[4], s1[4];
    const u32 kc[2] = {ka[0] + 1024 * c, ka[1] + 1024 * c};
    cl4_qk(kc, qk, s0, s1);
    if (c < c_in0 || c > c_in1) {
      cl4_mask(s0, kbase + 16 * c, c4, jlo_lo, jhi_lo, jlo_hi, jhi_hi);
      cl4_mask(s1, kbase + 16 * c + 8, c4, jlo_lo, jhi_lo, jlo_hi, jhi_hi);
    }
    m_lo = fmaxf(m_lo, fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
    m_hi = fmaxf(m_hi, fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
#endif
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
  const int vrow0 = kh * HK + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll 1
  for (int c = c_first; c <= c_last; ++c) {
    float s0[4], s1[4];
    const u32 kc[2] = {ka[0] + 1024 * c, ka[1] + 1024 * c};
    cl4_qk(kc, qk, s0, s1);
    if (c < c_in0 || c > c_in1) {
      cl4_mask(s0, kbase + 16 * c, c4, jlo_lo, jhi_lo, jlo_hi, jhi_hi);
      cl4_mask(s1, kbase + 16 * c + 8, c4, jlo_lo, jhi_lo, jlo_hi, jhi_hi);
    }
#if CL4_ONLINE
    {
      float cm_lo = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])), cm_hi = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
      cm_lo = fmaxf(cm_lo, __shfl_xor_sync(0xffffffffu, cm_lo, 1)); cm_lo = fmaxf(cm_lo, __shfl_xor_sync(0xffffffffu, cm_lo, 2));
      cm_hi = fmaxf(cm_hi, __shfl_xor_sync(0xffffffffu, cm_hi, 1)); cm_hi = fmaxf(cm_hi, __shfl_xor_sync(0xffffffffu, cm_hi, 2));
      const float nm_lo = fmaxf(ms_lo, cm_lo * qk_scale), nm_hi = fmaxf(ms_hi, cm_hi * qk_scale);
      if (__any_sync(0xffffffffu, nm_lo > ms_lo || nm_hi > ms_hi)) {
        const float al = f_ex2(ms_lo - nm_lo), ah = f_ex2(ms_hi - nm_hi);  // 1 for a row whose maximum stays
#pragma unroll
        for (int n = 0; n < 8; ++n) { oa[n][0] *= al; oa[n][1] *= al; oa[n][2] *= ah; oa[n][3] *= ah; }
        la[0] *= al; la[1] *= al; la[2] *= ah; la[3] *= ah;
        ms_lo = nm_lo; ms_hi = nm_hi;
      }
    }
#endif
    const u32 a0 = ex2h2(f16x2(fmaf(s0[0], qk_scale, -ms_lo), fmaf(s0[1], qk_scale, -ms_lo)));
    const u32 a1 = ex2h2(f16x2(fmaf(s0[2], qk_scale, -ms_hi), fmaf(s0[3], qk_scale, -ms_hi)));
    const u32 a2 = ex2h2(f16x2(fmaf(s1[0], qk_scale, -ms_lo), fmaf(s1[1], qk_scale, -ms_lo)));
    const u32 a3 = ex2h2(f16x2(fmaf(s1[2], qk_scale, -ms_hi), fmaf(s1[3], qk_scale, -ms_hi)));
#if V_FP8
    // FP8 V rows: one transposed ldmatrix gives a lane dims 2g, 2g + 1 of keys 2c4, 2c4 + 1 (bytes d0k0 d1k0 d0k1
    // d1k1); bytes 0, 2 are the key pair of the even dim, 1, 3 the odd one's, widened to f16 exactly. Tile 2j + 0 / 1
    // holds the even / odd dims of 16-byte chunk j (dims 16j + 2col + 0 / 1).
#pragma unroll
    for (int q2 = 0; q2 < 2; ++q2) {
      u32 r0, r1, r2, r3;
      ldsm4t(sm32(smem + SV_OFF) + swz8(vrow0, 2 * q2 + (mi >> 1)) + 1024 * c, r0, r1, r2, r3);
      mma16816(oa[4 * q2 + 0], a0, a1, a2, a3, e4m3x2_f16x2(__byte_perm(r0, 0u, 0x20u)), e4m3x2_f16x2(__byte_perm(r1, 0u, 0x20u)));
      mma16816(oa[4 * q2 + 1], a0, a1, a2, a3, e4m3x2_f16x2(__byte_perm(r0, 0u, 0x31u)), e4m3x2_f16x2(__byte_perm(r1, 0u, 0x31u)));
      mma16816(oa[4 * q2 + 2], a0, a1, a2, a3, e4m3x2_f16x2(__byte_perm(r2, 0u, 0x20u)), e4m3x2_f16x2(__byte_perm(r3, 0u, 0x20u)));
      mma16816(oa[4 * q2 + 3], a0, a1, a2, a3, e4m3x2_f16x2(__byte_perm(r2, 0u, 0x31u)), e4m3x2_f16x2(__byte_perm(r3, 0u, 0x31u)));
    }
#else
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      u32 b0, b1, b2, b3;
      ldsm4t(sm32(smem + SV_OFF) + swz(vrow0, 2 * q + (mi >> 1)) + 2048 * c, b0, b1, b2, b3);
      mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
      mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
    }
#endif
    mma16816(la, a0, a1, a2, a3, ones, ones);
  }
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  // every attention warp is past Q and K: SCR and RECV may now be written over them
  asm volatile("bar.sync 1, 256;" ::: "memory");
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 4 into warp rb), as CL8
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = ms_lo; scr[33 * 32] = ms_hi; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(ms_lo, m1_lo), mhi = fmaxf(ms_hi, m1_hi);
    const float a_lo = f_ex2(ms_lo - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(ms_hi - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: token t to CTA t % S, row (t / S) * 8 + query head of this sender's block (only tokens < M)
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot_lo = sm32(recv + (rank * RM + (t_lo / S) * GQ + g) * ROWF);
    const u32 slot_hi = sm32(recv + (rank * RM + (t_hi / S) * GQ + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot_lo, t_lo % S), ra_hi = mapa(slot_hi, t_hi % S);
    const u32 rb_lo = mapa(bar, t_lo % S), rb_hi = mapa(bar, t_hi % S);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#if V_FP8
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // dims 16j + 4c4 + 0..3 are (even tile col 0, odd col 0, even col 1, odd col 1)
      const int ev = 2 * j, od = 2 * j + 1;
      const float e0 = (oa[ev][0] * a_lo + scr[(4 * ev + 0) * 32] * b_lo) * dequant;
      const float o0 = (oa[od][0] * a_lo + scr[(4 * od + 0) * 32] * b_lo) * dequant;
      const float e1 = (oa[ev][1] * a_lo + scr[(4 * ev + 1) * 32] * b_lo) * dequant;
      const float o1 = (oa[od][1] * a_lo + scr[(4 * od + 1) * 32] * b_lo) * dequant;
      const float e2 = (oa[ev][2] * a_hi + scr[(4 * ev + 2) * 32] * b_hi) * dequant;
      const float o2 = (oa[od][2] * a_hi + scr[(4 * od + 2) * 32] * b_hi) * dequant;
      const float e3 = (oa[ev][3] * a_hi + scr[(4 * ev + 3) * 32] * b_hi) * dequant;
      const float o3 = (oa[od][3] * a_hi + scr[(4 * od + 3) * 32] * b_hi) * dequant;
      if (t_lo < M) {
        st_async2(ra_lo + (16 * j + 4 * c4) * 4, e0, o0, rb_lo);
        st_async2(ra_lo + (16 * j + 4 * c4 + 2) * 4, e1, o1, rb_lo);
      }
      if (t_hi < M) {
        st_async2(ra_hi + (16 * j + 4 * c4) * 4, e2, o2, rb_hi);
        st_async2(ra_hi + (16 * j + 4 * c4 + 2) * 4, e3, o3, rb_hi);
      }
    }
#else
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dequant;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dequant;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dequant;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dequant;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
#endif
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
  }  // ======== CL4 attention warps
#endif
  TSTAMP(7);
#if S != 8
  // ---------------- merge tokens rank, rank + S, ... once their S partials (one per CTA) have landed: query head = warp
  if (rank < M && warp < 8) {
    // gates of these tokens (warp = query head, two columns per lane), loaded while the partials land
    u32 g2[GQ / S];
#pragma unroll
    for (int lt = 0; lt < GQ / S; ++lt) {
      const int t = rank + lt * S;
      g2[lt] = t < M ? *reinterpret_cast<const u32*>(gate + (long long)(req * M + t) * gate_tok_stride +
                                                     (long long)(h * GQ + warp) * gate_head_stride + 2 * lane)
                     : 0u;
    }
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
#pragma unroll
    for (int lt = 0; lt < GQ / S; ++lt) {
      const int t = rank + lt * S, row = lt * GQ + warp;
      if (t >= M) break;
      float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
      for (int s = 0; s < NPART; ++s) {
        const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + row) * ROWF + 64);
        ms[s] = ml.x; ls[s] = ml.y;
        mmax = fmaxf(mmax, ms[s]);
      }
      float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
      for (int s = 0; s < NPART; ++s) {
        const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
        den += w * ls[s];
        const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + row) * ROWF + 2 * lane);
        n0 += o.x * w; n1 += o.y * w;
      }
      const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
      float sq = a0 * a0 + a1 * a1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
      const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-bf2f(g2[lt]))));
      const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-bf2f(g2[lt] >> 16))));
      *reinterpret_cast<u32*>(out + (long long)(req * M + t) * out_stride + (h * GQ + warp) * D + 2 * lane) =
          (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
    }
  }
#else
  // ---------------- merge token `rank` once its 8 partials (one per CTA) have landed: query head = warp
  if (rank < M && warp < 8 && CL8_ABL != 6) {
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 2 * lane);
      n0 += o.x * w; n1 += o.y * w;
    }
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + rank) * out_stride + (h * GQ + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
#endif
  TSTAMP(8);
#ifdef CL8_TRIGGER_END
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""


# ======== t48 port (GB300, sm_103): the VR (sm_107) swa_cl8f family on the TEP8 CL8 steps. Every knob below is read once
# at import and defaults off; with all of them off nothing in this module changes (the served f16 CL8 above runs).
#: MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1: the TEP8 CL8 steps (one-CTA and, under MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA, the
#: two-CTA build) launch VR's exact CL8 build (``_CL8X_SRC`` = the VR v5.3 swa_cl8 source, ``-DCL8_EXACT``): the
#: replaced split / ONE2 path's arithmetic at every rounding point (fp32 scaled scores, ex2.approx.ftz.f32, fp32 row
#: sums, BF16 P and V into the P.V MMA, fp32 partials and merge, div.full.f32); only the order of the sums differs.
#: NOT bit-identical to the served f16 CL8 (P in f16 there): a numerics change, gated on accuracy. K/V cache bytes are
#: the same. Needs MUSESPARK_OPEN_TEP8_SWA_CL8=1. The base of every knob below.
_TEP8_CL8_EXACT = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST=1 (needs EXACT): the one-CTA TEP8 CL8 steps launch ``swa_cl8f`` (VR 916dbb32dd +
#: 1c91717d70): the exact build restructured (pre-wait K/V staging, one token's q prep per CTA multicast over the
#: cluster, split combine + one bulk copy per destination, native F16 QK operands in the e4m3 emulation layout, the
#: window mask as QK init, E4M3 Q multicast). BITWISE to the exact swa_cl8 (out and the appended cache bytes).
_CL8_TEP8_FAST = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_KF16=0: swa_cl8f keeps K as FP8 in SMEM and runs QK on the source's own
#: mma.m16n8k32.e4m3 (KF16 0, QE4 0: the f2 layout) instead of VR's native-F16 emulation layout. VR's KF16 matches the
#: compiler's HMMA emulation of the e4m3 MMA on sm_107; this knob is for an sm_103 whose e4m3 MMA is not that emulation.
_CL8_TEP8_FAST_KF16 = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_KF16", "1") != "0"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ROW_SPLIT_MAX_REQUESTS=N (0 off; 2..CL8_TEP8_ROW_SPLIT_LIMIT; VR 1fe3683d2a): up to N
#: requests swa_cl8f runs RS 2 (two clusters per (request, KV head), four tokens each; the same bits). A step whose RS 2
#: grid does not fit one wave (GB300: 15 co-resident one-CTA clusters, so 3 requests) keeps RS 1.
_CL8_TEP8_ROW_SPLIT_MAX_REQUESTS = int(_sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ROW_SPLIT_MAX_REQUESTS", "0") or 0)
CL8_TEP8_ROW_SPLIT_LIMIT = 5
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_EARLY_DEPENDENTS=1 (VR aa78904500): swa_cl8f / f2 release their PDL dependents at
#: entry (-DEARLYDEP=1); the successor's griddepcontrol.wait still waits for the whole grid. Same bits.
_CL8_TEP8_EARLY_DEPENDENTS = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_EARLY_DEPENDENTS", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ONE_REQUEST=1 (VR 3169f7f65e): TEP8 one-request steps (``swa_block_attention``)
#: launch swa_cl8f at RS CL8_TEP8_ONE_REQUEST_RS instead of the split / combine kernels: ORDER-ONLY vs those (K/V
#: bytes equal; the output within the order-only class).
_CL8_TEP8_FAST_ONE_REQUEST = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ONE_REQUEST", "0") == "1"
CL8_TEP8_ONE_REQUEST_RS = 2
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_MAX_REQUESTS=N (VR 291566091b; 0 = no limit): swa_cl8f / f2 only up to N requests;
#: larger CL8 steps keep the exact swa_cl8 builds.
_CL8_TEP8_FAST_MAX_REQUESTS = int(_sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_MAX_REQUESTS", "0") or 0)
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_POSTSTAGE=1 (VR 1586f93180): swa_cl8f keeps the window's cached K/V in registers
#: across griddepcontrol.wait and stages them to SMEM after it (-DPOSTSTAGE=1). Same bits.
_CL8_TEP8_FAST_POSTSTAGE = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_POSTSTAGE", "0") == "1"
#: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_TWO_CTA=1 (VR 0769ba3e77): the steps that take the two-CTA exact build launch f2
#: (swa_cl8f for two CTAs per SM: RS 1, FP8 K in SMEM, POSTSTAGE 0, partial staging on the K region, 100 KB). Same bits
#: as the two-CTA exact swa_cl8.
_CL8_TEP8_FAST_TWO_CTA = _sm107_env("MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_TWO_CTA", "0") == "1"
#: Debug, eager only (MUSESPARK_OPEN_SWA_F2_SHADOW=1; VR 3d31e166a9): every f2 / swa_cl8f launch outside a capture is
#: followed by its exact swa_cl8 reference on the same arguments (it rewrites the step's K/V with the same bytes); out and
#: the step rows' cache bytes are compared bitwise and counted per (kind, request count).
_F2_SHADOW = _sm107_env("MUSESPARK_OPEN_SWA_F2_SHADOW", "0") == "1"
_F2_SHADOW_EVERY = 200
_F2_SHADOW_STATS = {}
#: The PTX the replaced Triton kernels emit for ``tl.math.exp2`` and the fp32 ``/`` (VR's reading; the exact build issues
#: them at the same points).
CL8_EXACT_EX2 = "ex2.approx.ftz.f32"
CL8_EXACT_DIV = "div.full.f32"
if _CL8_TEP8_FAST and not _TEP8_CL8_EXACT:
    raise ValueError("swa_block: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST needs MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT=1")
if _TEP8_CL8_EXACT and _TEP8_SWA_CL8 != "1":
    raise ValueError("swa_block: MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT needs MUSESPARK_OPEN_TEP8_SWA_CL8=1")
if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS and not 2 <= _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS <= CL8_TEP8_ROW_SPLIT_LIMIT:
    raise ValueError("swa_block: MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_ROW_SPLIT_MAX_REQUESTS is 0 or 2..5")
if (
    _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS or _CL8_TEP8_FAST_ONE_REQUEST or _CL8_TEP8_FAST_TWO_CTA or _CL8_TEP8_FAST_POSTSTAGE
    or _CL8_TEP8_EARLY_DEPENDENTS or _CL8_TEP8_FAST_MAX_REQUESTS
) and not _CL8_TEP8_FAST:
    raise ValueError("swa_block: the MUSESPARK_OPEN_TEP8_SWA_CL8_FAST_* knobs need MUSESPARK_OPEN_TEP8_SWA_CL8_FAST=1")
_CL8X_SRC = r"""

typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;

#define D 64
#define PG 32
#ifndef HKV
#define HKV 4  // KV heads per rank (tep4); -DHKV=2 builds tep8
#endif
#define GQ 8
#define R 64
#define S 8
#define PAGES 9
#define KEYS (PAGES * PG)
#define RM (R / S)
#define NPART S
#define WINDOW 2048
#define ROWF 68
#define NT 320
#define NTM 256  // the attention warps 0-7; warps 8-9 prep the step's new keys and values
#define SK_OFF 0                         // K: FP8 [288][64 B]
#define SV_OFF (KEYS * D)                // V: f16 [288][128 B]
#define SQ_OFF (SV_OFF + KEYS * D * 2)   // Q: FP8 [64][64 B]
#define RECV_OFF (SQ_OFF + R * D)
#define SIDS_OFF (RECV_OFF + NPART * RM * ROWF * 4)
#define WID_OFF (SIDS_OFF + 128)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)          // key-half combine scratch [4][36][32] floats
#define BAR_OFF (SCR_OFF + 4 * 36 * 32 * 4)
#define RECV_BYTES (S * RM * 66 * 4)            // 8 senders x 8 rows x (64 O + m + l)
#define NEG_INF __int_as_float(0xff800000)
#ifdef CL8_POS64
typedef long long pos_t;  // int64 position ids (a compile-time variant: a runtime select costs ~2 us here)
#else
typedef int pos_t;
#endif
#ifndef CL8_ABL
#define CL8_ABL 0
#endif
// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor while
// this grid already runs. Declared `const __restrict__`, it is data the compiler may treat as
// invariant for the whole kernel: a build with that qualifier loaded the gate through the
// read-only path (LDG.E.CONSTANT) ABOVE griddepcontrol.wait (ACQBULK) and so read the previous
// layer's gate in the engine (GSM8K 2/400). These two pointers therefore carry no __restrict__
// (plain LDG after ACQBULK, checked in the SASS).
#define LDP(p) (*(p))  // a load before the dependency wait
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, 256;" ::: "memory"); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
// 64-byte rows (FP8 tiles): 16-byte chunk XOR (row / 2) % 4, conflict-free for ldmatrix's 8 rows
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ u32 ex2h2(u32 x) { u32 r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void mma16832(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float f_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r; }
// two fp32 -> f16x2 (lo in the low half)
__device__ __forceinline__ u32 f16x2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifdef CL8_EXACT
// CL8_EXACT: the replaced (ONE2 / split) Triton path's operations at each rounding point.
// TRITON_EX2 / TRITON_DIV: the PTX Triton emits for tl.math.exp2 / the fp32 ``/`` of those kernels.
__device__ __forceinline__ float t_ex2(float x) { float r; asm(TRITON_EX2 " %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_div(float a, float b) { float r; asm(TRITON_DIV " %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// two fp32 -> bf16x2 (lo in the low half), RN: tl.Tensor.to(tl.bfloat16)
__device__ __forceinline__ u32 bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// two E4M3 bytes (low byte first) -> bf16x2 (low half first); exact (E4M3 -> f16 -> f32 -> bf16, each exact)
__device__ __forceinline__ u32 e4m3x2_bf16x2(u32 v) {
  const u32 h = e4m3x2_f16x2(v);
  float lo, hi;
  asm("{ .reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(lo), "=f"(hi) : "r"(h));
  return bf16x2(lo, hi);
}
__device__ __forceinline__ void mma16816bf(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ void st_async2(u32 addr, float a, float b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(addr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster2(u32 addr, float a, float b) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}

// preattn_prep's norm (+ scale) and RoPE of one thread's 16 dims (quarter `qt` = lanes 2qt, 2qt+1 of a 64-wide
// head). The head's four quarters are lanes 4k .. 4k+3 of the warp (lane ^ 1, lane ^ 2). y: BF16 values as fp32.
__device__ __forceinline__ void prep16(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                       int rope) {
  float sl[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = f_add(f_mul(x[8 * j], x[8 * j]), f_mul(x[8 * j + 1], x[8 * j + 1]));
#pragma unroll
    for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[8 * j + e], x[8 * j + e]));
    sl[j] = s;
  }
  float u = f_add(sl[0], sl[1]);                                 // lane bit 0
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 1));        // lane bit 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 2));    // lane bit 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float c = cs_row[qt * 8 + p], s = cs_row[32 + qt * 8 + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, s)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, s)));
    }
  }
}

__device__ __forceinline__ void load16_bf16(const u16* p, float* x) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * i);
    x[8 * i + 0] = bf2f(v.x); x[8 * i + 1] = bf2f(v.x >> 16);
    x[8 * i + 2] = bf2f(v.y); x[8 * i + 3] = bf2f(v.y >> 16);
    x[8 * i + 4] = bf2f(v.z); x[8 * i + 5] = bf2f(v.z >> 16);
    x[8 * i + 6] = bf2f(v.w); x[8 * i + 7] = bf2f(v.w >> 16);
  }
}

#ifdef CL8_EXACT
#define CL8_MX_OFF (BAR_OFF + 128)  // the two key halves' row maxima: 4 x 2 x 2 x 32 floats
#endif
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  TSTAMP(0);
#ifdef CL8_INSTR
  if (tid == 0) { u32 sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + 9] = sm_; }
#endif

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
#ifdef CL8_EXACT
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
#else
  const float dequant = __fdiv_rn(1.0f, scale);
#endif
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V into registers, each thread loading its own pages' ids (no SMEM hand-off):
  // keys < past only; keys >= L and missing pages are zero; keys in [past, L) are the step's own (warps 8-9)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  // gate of the token this CTA merges (token `rank`): warp = query head, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (rank < M && warp < 8) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + rank) * gate_tok_stride +
                                                 (long long)(h * GQ + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // query rows: row = token * 8 + query head, four threads per row (16 dims each). The q loads are issued first,
  // the window's K/V tiles are written while they are in flight, then the prep runs.
  if (warp < 8) {
    const int row = tid >> 2, qt = tid & 3, t = row >> 3, qh = h * GQ + (row & 7);
    float x[16], y[16];
    if (t < M) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (long long)qh * q_stride + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
#ifdef CL8_EXACT
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
#else
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
#endif
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
    if (CL8_ABL == 5) {
#pragma unroll
      for (int i = 0; i < 16; ++i) y[i] = x[i];
    } else {
      prep16(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, rope);
    }
    u32 q8[4];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float a = 0.f, b = 0.f;
      if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token
  // the step's rows are consecutive positions on at most two pages: this CTA holds one iff it holds the first or last
  if (warp >= 8 && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
#ifdef CL8_EXACT
        w[p] = e4m3x2_bf16x2(e);
#else
        w[p] = e4m3x2_f16x2(e);
#endif
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      const int row = pos - key0;
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  __syncthreads();
  TSTAMP(3);

  if (warp < 8) {  // ======== attention warps
  // ---------------- S = Q K^T: warp w = row block rb (rows 16rb.., tokens 2rb, 2rb+1) x key half kh (144 keys)
  const int rb = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int jhi_u = max(jhi_lo, jhi_hi);  // the union of both rows' ranges is [jlo_lo, jhi_u]
  const int kbase = key0 + kh * 144;
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
  if (CL8_ABL != 1) {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  TSTAMPM(4);
#ifdef CL8_EXACT
  // CL8_EXACT: the replaced (ONE2 / split) path at every rounding point. sc = s * qk_scale (fp32), keys outside the
  // row's range -inf; the partition (this CTA's 288 keys) row max m = max(-1e30, max sc); p = exp2(sc - m) in fp32
  // (Triton's exp2); l = the fp32 sum of p; P rounded to bf16 for the bf16 P.V MMA (fp32 accumulate); the partial is
  // (acc * dequant, m, l). Only the order of the sums differs.
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    // the CTA's two key halves (warps rb and rb + 4) exchange their row maxima: one max per partition
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys: bf16 P and V, fp32 accumulate
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the two key halves share the partition's max: their P.V and row sums add
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = f_mul(f_add(oa[n][0], scr[(4 * n + 0) * 32]), dequant);
      const float o1 = f_mul(f_add(oa[n][1], scr[(4 * n + 1) * 32]), dequant);
      const float o2 = f_mul(f_add(oa[n][2], scr[(4 * n + 2) * 32]), dequant);
      const float o3 = f_mul(f_add(oa[n][3], scr[(4 * n + 3) * 32]), dequant);
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, m_lo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, m_hi, L_hi, rb_hi);
    }
  }
#else
  // mask (only tiles that straddle a row's range), softmax over the warp's 144 keys; the scale (> 0) is folded
  // into the exponent: p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  // ONE2's m is max(-1e30, max(s * scale)); here m is kept in raw units and scaled once
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU (ex2.approx.f16x2: two per op); the row sums come from the
  // P.V MMA itself (a ones column), so they are the sums of exactly the P values that weigh V
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = (CL8_ABL == 3) ? xl : ex2h2(xl);
    ph[n] = (CL8_ABL == 3) ? xh : ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      if (CL8_ABL == 1 || CL8_ABL == 2) continue;
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  TSTAMPM(6);
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 4 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: row lo -> CTA t_lo, row hi -> CTA t_hi (only tokens < M: no CTA waits for the others)
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    const float dq_lo = dequant, dq_hi = dequant;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
#endif
  }  // ======== attention warps
  TSTAMP(7);
  // ---------------- merge token `rank` once its 8 partials (one per CTA) have landed: query head = warp
  if (rank < M && warp < 8 && CL8_ABL != 6) {
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
#ifdef CL8_EXACT
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
#else
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
#endif
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 2 * lane);
#ifdef CL8_EXACT
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
#else
      n0 += o.x * w; n1 += o.y * w;
#endif
    }
#ifdef CL8_EXACT
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
#else
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
#endif
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + rank) * out_stride + (h * GQ + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  TSTAMP(8);
}
"""
_CL8F_HELPERS = r"""
// ======== swa_cl8f (cl8_tep8_fast): swa_cl8's exact arithmetic, restructured (every change BITWISE: the same ops on the
// same operands, only which CTA / warp / thread runs them):
//  - the window's cached K/V tiles are loaded before griddepcontrol.wait and staged to SMEM (V as BF16) after it, behind
//    the q load (POSTSTAGE; 0 stages them before the wait);
//  - each CTA preps one token's q rows (8 lanes per row, prep16's op tree; fp32 add commutes) and multicasts the E4M3
//    rows to the cluster (st.async + a Q mbarrier) instead of every CTA prepping all 64 rows;
//  - the step's new K rows on warps 8-9 and V rows on two idle warps, 8 lanes per token;
//  - the two key halves split the combine (4 column tiles each), stage the partials per destination CTA in SMEM and
//    send them with one cp.async.bulk per destination (complete_tx on the peer's mbarrier);
//  - the gate sigmoid is computed before the partials' wait;
//  - QK runs the compiler's emulation of mma.m16n8k32.e4m3 exactly (its SASS: T = HMMA.16816(low halves, 0); T =
//    HMMA.16816(high halves, T); D = C + T), on F16 operands laid out as its F2FP UNPACK_B produces them (K converted
//    before the wait; E4M3 -> F16 is exact for every E4M3 value), and the window mask is the QK accumulators' initial value.
// RS (cl8_tep8_row_split_max_requests): 2 = two clusters per (request, KV head), 4 tokens each (grid 8 x 2 HKV x R):
// the same 288-key partitions and per-warp work, 4 attention warps per CTA, half the partial bytes; one wave to 5
// requests. EARLYDEP (cl8_tep8_early_dependents): launch_dependents at entry instead of after the dependency wait.
#ifndef RS
#define RS 1
#endif
#ifndef EARLYDEP
#define EARLYDEP 0
#endif
#ifndef KF16
#define KF16 1  // QK operands as F16 in the e4m3 mma.sync emulation's exact register layout: the same HMMAs, run natively
#endif
#ifndef QE4
#define QE4 1   // Q stays E4M3 in SMEM / the multicast; unpacked to those F16 registers after ldmatrix
#endif
#ifndef MASKINIT
#define MASKINIT 1  // the window mask as the QK accumulators' initial value (-inf / 0), computed before the wait
#endif
#ifndef POSTSTAGE
#define POSTSTAGE 0  // cached K/V stay in registers across the wait; staged to SMEM after the q load issue (served-style)
#endif
#define TPC (8 / RS)       // tokens per cluster
#define QROWS (64 / RS)    // q rows per CTA
#define NRB (4 / RS)       // 16-row blocks per CTA
#define NAW (2 * NRB)      // attention warps: row block x key half
#define MH (8 / RS)        // heads of one token this CTA merges
#define QPW (RS == 1 ? 0 : NAW)   // first Q-prep warp (MH / 4 of them)
#define VW0 (RS == 1 ? 2 : 6)     // the two V-append warps (K: warps 8-9)
#define QBAR_OFF (BAR_OFF + 16)
#define RECV_BYTES_F (S * MH * ROWF * 4)  // 8 senders x MH rows x ROWF (64 O + m + l + pad)
#undef TSTAMP
#undef TSTAMPM
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory"); if (tid == 0) { u64 t_; \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif
__device__ __forceinline__ void prep8(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                      int j, int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));   // prep16's sl[j]
  float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));         // sl[0] + sl[1]
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));         // quarters qt ^ 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));     // quarters qt ^ 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float c = cs_row[qt * 8 + 4 * j + p], sn = cs_row[32 + qt * 8 + 4 * j + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, sn)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, sn)));
    }
  }
}
__device__ __forceinline__ void st_async_u2(u32 addr, u32 a, u32 b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(addr), "r"(a), "r"(b), "r"(rbar) : "memory");
}

"""
_CL8F_KERNEL = r"""
#if KF16
// K [288][64 f16 permuted] and Q [64][64 f16 permuted]: 128-B rows (swz); per 32-dim chunk kk: slots 0-15 = dims with
// (d mod 4) in {0,1}, slots 16-31 = (d mod 4) in {2,3}, each in (d / 4, d mod 2) order
#undef SV_OFF
#undef SQ_OFF
#undef RECV_OFF
#define SV_OFF (KEYS * 128)
#define SQ_OFF (SV_OFF + KEYS * 128)
#define RECV_OFF (SQ_OFF + 64 * (QE4 ? 64 : 128))
#endif
#define STG_OFF (CL8_MX_OFF + 2048)  // partial staging: [8 destination CTAs][MH rows][ROWF] floats
__device__ __forceinline__ void mbar_wait0(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8f(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y / RS, req = blockIdx.z;
  const int T0 = (blockIdx.y % RS) * TPC;                 // this cluster's tokens: T0 .. T0 + TPC - 1
  const int ntok = max(0, min(M - T0, TPC));              // of them < M
  const int mt = T0 + rank / RS, mh0 = (rank % RS) * MH;  // this CTA merges token mt, heads mh0 .. mh0 + MH - 1
  // EARLYDEP: release the successor (o_proj) at entry, so its pre-wait weight streaming overlaps our predecessor too;
  // its griddepcontrol.wait still waits for this whole grid (and its memory) to complete
  if (EARLYDEP && pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  TSTAMP(0);

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES_F) : "memory");
    const u32 qbar = sm32(smem + QBAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(qbar), "r"(ntok * (KF16 && !QE4 ? 1024 : 512)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V (keys < past) straight to SMEM (V as BF16); keys >= L and missing pages zero;
  // keys in [past, L) are the step's own (written after the wait)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
#if !POSTSTAGE
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;
      const uint4 v = rb[i];
      if (kv == 0) {
#if KF16
        const int kk = part >> 1, b = part & 1;
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + b)) =
            make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + 2 + b)) =
            make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
#else
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
#endif
      } else {
        uint4 a, b;
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
#endif
    {  // Q rows of tokens >= M are zero (the served prep writes e4m3(0) there)
      const int row = tid >> 2, qt = tid & 3;
#if KF16 && !QE4
      if (row < QROWS && T0 + (row >> 3) >= M) {
        *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt)) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt + 1)) = make_uint4(0u, 0u, 0u, 0u);
      }
#else
      if (row < QROWS && T0 + (row >> 3) >= M) *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(0u, 0u, 0u, 0u);
#endif
    }
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
#if MASKINIT
  // the attention warps' QK accumulators start at -inf for keys outside the row's range (the mask), else 0
  float sa[18][4];
  if (warp < NAW) {
    const int rb = warp % NRB, kh = warp / NRB, c4 = lane & 3;
    const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
    const int qp_lo = past + t_lo, qp_hi = past + t_hi;
    const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
    const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
    const int kbase = key0 + kh * 144;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kbase + 8 * n + 2 * c4 + e;
        sa[n][e] = ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) ? NEG_INF : 0.f;
        sa[n][2 + e] = ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) ? NEG_INF : 0.f;
      }
    }
  }
#endif
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!EARLYDEP) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's mbarriers are armed
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  // gate of the (token, head) rows this CTA merges: warp = head - mh0, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (mt < M && warp < MH) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                 (long long)(h * GQ + mh0 + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // q rows of (token mt, heads mh0..): 8 lanes per row (8 dims each), prep16's op tree (prep8), multicast as E4M3 to
  // the cluster's 8 CTAs (st.async + Q mbarrier) at local row (mt - T0) * 8 + head
  const bool qwarp = warp >= QPW && warp < QPW + (MH >= 4 ? MH / 4 : 1) && mt < M;
#if POSTSTAGE
  uint4 qv = make_uint4(0u, 0u, 0u, 0u);
  if (qwarp) {
    const int u = tid - QPW * 32, r = min(u >> 3, MH - 1), qt = (u >> 1) & 3, j = u & 1, qh = h * GQ + mh0 + r;
    qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + mt) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
  }
  if (tid < NTM) {
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
        const int krow = p * PG + (w >> 2), part = w & 3;
        const int key = key0 + krow;
        if (key >= past && key < L) continue;
        const uint4 v = rb[i];
        if (kv == 0) {
  #if KF16
          const int kk = part >> 1, b = part & 1;
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + b)) =
              make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + 2 + b)) =
              make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
  #else
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
  #endif
        } else {
          uint4 a, b;
          a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
          b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
          *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
          *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
        }
      }
  }
#endif
  if (qwarp) {
    const int u = tid - QPW * 32, r = min(u >> 3, MH - 1), qt = (u >> 1) & 3, j = u & 1, head = mh0 + r, qh = h * GQ + head;
    float x[8], y[8];
    {
#if POSTSTAGE
      const uint4 v = qv;
      (void)qh;
#else
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + mt) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
#endif
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    }
    prep8(x, y, prep_eps, q_scale, cs + mt * 64, qt, j, rope);
    u32 q8[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = bf16r(f_mul(y[2 * p], sb)), b = bf16r(f_mul(y[2 * p + 1], sb));
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    const u32 qbar = sm32(smem + QBAR_OFF);
#if KF16 && !QE4
    const int qrow = (mt - T0) * 8 + head, kk = qt >> 1, b = qt & 1;
    const u32 dlo = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + b) + 8 * j);
    const u32 dhi = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + 2 + b) + 8 * j);
    const u32 l0 = e4m3x2_f16x2(q8[0]), l1 = e4m3x2_f16x2(q8[1]), h0 = e4m3x2_f16x2(q8[0] >> 16), h1 = e4m3x2_f16x2(q8[1] >> 16);
    if (u < MH * 8) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        st_async_u2(mapa(dlo, c), l0, l1, mapa(qbar, c));
        st_async_u2(mapa(dhi, c), h0, h1, mapa(qbar, c));
      }
    }
#else
    const u32 dst = sm32(smem + SQ_OFF + swz8((mt - T0) * 8 + head, qt) + 8 * j);
    if (u < MH * 8) {
#pragma unroll
      for (int c = 0; c < 8; ++c) st_async_u2(mapa(dst, c), q8[0], q8[1], mapa(qbar, c));
    }
#endif
  }
  // the step's keys (warps 8-9) and values (warps VW0, VW0 + 1) on this CTA's pages, 8 lanes per token (8 dims); only
  // the first row-split cluster writes them to the pool (every cluster to its SMEM)
  if ((warp >= 8 || warp == VW0 || warp == VW0 + 1) && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp < 8, t = ((warp & 1) << 2) + (lane >> 3), qt = (lane >> 1) & 3, j = lane & 1;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[8], y[8];
    if (pid >= 0) {
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16 + 8 * j);
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = 0.f;
    }
    if (!kvsel) prep8(x, y, prep_eps, 1.0f, cs + (t < M ? t : 0) * 64, qt, j, rope);  // keys (warp-uniform branch)
    if (pid >= 0) {
      u32 e8[2], w[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_bf16x2(e);
      }
      const int pos = past + t;
      if (T0 == 0) {
        u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j;
        *reinterpret_cast<uint2*>(dst) = make_uint2(e8[0], e8[1]);
      }
      const int row = pos - key0;
      if (kvsel == 0) {
#if KF16
        const int kk = qt >> 1, b = qt & 1;
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz(row, 4 * kk + b) + 8 * j) = make_uint2(e4m3x2_f16x2(e8[0]), e4m3x2_f16x2(e8[1]));
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz(row, 4 * kk + 2 + b) + 8 * j) =
            make_uint2(e4m3x2_f16x2(e8[0] >> 16), e4m3x2_f16x2(e8[1] >> 16));
#else
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz8(row, qt) + 8 * j) = make_uint2(e8[0], e8[1]);
#endif
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + j)) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }
  __syncthreads();
  if (ntok > 0) mbar_wait0(sm32(smem + QBAR_OFF));
  TSTAMP(3);

  if (warp < NAW) {  // ======== attention warps
  // ---------------- S = Q K^T: warp = row block rb (local rows 16rb.., tokens T0 + 2rb, +1) x key half kh (144 keys)
  const int rb = warp % NRB, kh = warp / NRB;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
#if KF16 && QE4
  u32 qa[2][2][4];  // [kk][low / high 16 bits of the E4M3 words][fragment], unpacked from the E4M3 tile
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      u32 w[4];
      ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), w[0], w[1], w[2], w[3]);
#pragma unroll
      for (int f = 0; f < 4; ++f) { qa[kk][0][f] = e4m3x2_f16x2(w[f]); qa[kk][1][f] = e4m3x2_f16x2(w[f] >> 16); }
    }
  }
#elif KF16
  u32 qa[2][2][4];  // [kk][low / high 16 bits of the E4M3 words][fragment]
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ldsm4(sq + swz(row, 4 * kk + 2 * hh + (mi >> 1)), qa[kk][hh][0], qa[kk][hh][1], qa[kk][hh][2], qa[kk][hh][3]);
  }
#else
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
#endif
  const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int kbase = key0 + kh * 144;
#if !MASKINIT
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
#endif
  {
    const u32 sk = sm32(smem + SK_OFF);
#if KF16
    // per k32 chunk, the compiler's emulation of mma.m16n8k32.e4m3 exactly (its SASS): T = HMMA.16816(low 16 bits of the
    // E4M3 words, C = 0); T = HMMA.16816(high 16 bits, C = T); D = C + T (FADD)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 l0, l1, l2, l3, h0, h1, h2, h3;
        ldsm4(sk + swz(krow, 4 * kk + (mi & 1)), l0, l1, l2, l3);
        ldsm4(sk + swz(krow, 4 * kk + 2 + (mi & 1)), h0, h1, h2, h3);
        float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(t0, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l0, l1);
        mma16816(t1, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l2, l3);
        mma16816(t0, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h0, h1);
        mma16816(t1, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h2, h3);
#pragma unroll
        for (int i = 0; i < 4; ++i) { sa[n][i] = f_add(sa[n][i], t0[i]); sa[n + 1][i] = f_add(sa[n + 1][i], t1[i]); }
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
#endif
  }
  TSTAMPM(4);
  // the replaced (ONE2 / split) path at every rounding point: sc = s * qk_scale, keys outside the row's range -inf;
  // partition row max m = max(-1e30, max sc); p = exp2(sc - m) fp32; l = fp32 sum; bf16 P into the bf16 P.V MMA
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
#if !MASKINIT
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
#else
      (void)j;
#endif
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the key halves combine (each half takes 4 of the 8 column tiles; fp32 add commutes), stage the
  // partials per destination CTA, one bulk copy per destination
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if ((n < 4) == (kh == 1)) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
  }
  scr[(kh == 1 ? 34 : 32) * 32] = l_lo; scr[(kh == 1 ? 35 : 33) * 32] = l_hi;
  asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
  {
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 bar = sm32(smem + BAR_OFF);
    float o[4][4];
    if (kh == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(oa[i][e], scr[(4 * i + e) * 32]), dequant);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(scr[(4 * (i + 4) + e) * 32], oa[i + 4][e]), dequant);
      }
    }
    // row lo = (local token 2rb, head g) -> CTA (2rb) * RS + g / MH, row g % MH; row hi likewise for 2rb + 1
    float* stg = reinterpret_cast<float*>(smem + STG_OFF);
    float* s_lo = stg + (((2 * rb) * RS + g / MH) * MH + g % MH) * ROWF;
    float* s_hi = stg + (((2 * rb + 1) * RS + g / MH) * MH + g % MH) * ROWF;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = 8 * (kh * 4 + i) + 2 * c4;
      *reinterpret_cast<float2*>(s_lo + col) = make_float2(o[i][0], o[i][1]);
      *reinterpret_cast<float2*>(s_hi + col) = make_float2(o[i][2], o[i][3]);
    }
    if (kh == 0 && c4 == 0) {
      const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
      *reinterpret_cast<float2*>(s_lo + 64) = make_float2(m_lo, L_lo);
      *reinterpret_cast<float2*>(s_hi + 64) = make_float2(m_hi, L_hi);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
    if (lane < 8 / NAW) {  // destination CTA d: this CTA's partials of d's MH rows -> d's recv slot `rank`
      const int d = warp * (8 / NAW) + lane;
      if (T0 + d / RS < M) {
        const u32 src = sm32(stg + d * MH * ROWF);
        const u32 dst = mapa(sm32(recv + rank * MH * ROWF), d), mb = mapa(bar, d);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(src), "r"(MH * ROWF * 4), "r"(mb) : "memory");
      }
    }
  }
  }  // ======== attention warps
  TSTAMP(7);
  // ---------------- merge (token mt, head mh0 + warp) once its 8 partials (one per key partition) have landed
  if (mt < M && warp < MH) {
    const float sg0 = bf16r(1.f / (1.f + __expf(-gv0))), sg1 = bf16r(1.f / (1.f + __expf(-gv1)));
    mbar_wait0(sm32(smem + BAR_OFF));
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * MH + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * MH + warp) * ROWF + 2 * lane);
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
    }
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * sg0;
    const float r1 = bf16r(a1 * inv) * sg1;
    *reinterpret_cast<u32*>(out + (long long)(req * M + mt) * out_stride + (h * GQ + mh0 + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  TSTAMP(8);
}
"""
_CL8F_SRC = _CL8X_SRC.split('extern "C" __global__')[0] + _CL8F_HELPERS + _CL8F_KERNEL
_CL8F2_SRC = "#define KF16 0\n#define QE4 0\n" + _CL8F_SRC.replace(
    "__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)"
).replace("#define STG_OFF (CL8_MX_OFF + 2048)", "#define STG_OFF SK_OFF  // f2: the K region, dead after QK and P.V")
assert _CL8F_SRC.count("__launch_bounds__(NT, 1)") == 1
assert _CL8F_SRC.count("#define STG_OFF (CL8_MX_OFF + 2048)") == 1
assert _CL8X_SRC.count("__launch_bounds__(NT, 1)") == 1


_CL8_FN = {}
_CL8_WARNED = set()


# ======== the one-wave TEP8 CL8 build (MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE)
#: MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE (default "0" = off): TEP8 multi-request CL8 steps launch ``swa_cl8w``: the
#: eight 288-key partitions of a (request, KV head) on a 4-CTA cluster instead of an 8-CTA one, CTA c running the
#: partitions 2c and 2c + 1 side by side (warps 0-7 and 8-15, 512 threads, one CTA per SM, no 96-register cap), so
#: 16 requests x 2 KV heads take 128 SMs as 32 4-CTA clusters (GB300 keeps 36 co-resident) in one wave. Every partition
#: runs swa_cl8's statements on swa_cl8's keys (the same q prep, K/V staging, QK, mask, P, P.V, ones-column sums and
#: key-half combine); CTA c merges the tokens 2c, 2c + 1 and reads their eight partials in partition order 0..7, as
#: CTA t of swa_cl8 merges token t. Only which CTA / warp runs a statement changes: every output and appended K/V
#: byte equals swa_cl8's (one-CTA and two-CTA builds alike). "1": 9..16 requests; "lo:hi": lo..hi requests (2..16).
#: Steps outside the range, or before the build is compiled inside a CUDA-graph capture, keep swa_cl8 (the same bits).
#: The launch follows MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS as swa_cl8 does.
def _cl8w_range(v: str):
    v = (v or "0").strip()
    if v in ("", "0"):
        return None
    if v == "1":
        return (9, 16)
    lo, sep, hi = v.partition(":")
    if not sep or not lo.strip().isdigit() or not hi.strip().isdigit() or not 2 <= int(lo) <= int(hi) <= 16:
        raise ValueError(
            f"swa_block: MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE is 0, 1 (9..16 requests) or lo:hi in 2..16, got {v!r}"
        )
    return (int(lo), int(hi))


_CL8W_RANGE = _cl8w_range(_sm107_env("MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE", "0"))
_CL8W_THREADS = 512
_CL8W_KERNEL = r"""
// ======== swa_cl8w: swa_cl8's statements, two partitions per CTA, 4-CTA clusters (grid 4 x HKV x requests)
#undef NT
#undef SK_OFF
#undef SV_OFF
#undef SQ_OFF
#undef RECV_OFF
#undef SIDS_OFF
#undef WID_OFF
#undef CS_OFF
#undef SCR_OFF
#undef BAR_OFF
#undef RECV_BYTES
#define NT 512
#define PPC 2                                    // partitions per CTA
#define CW 4                                     // CTAs per cluster (NPART / PPC)
#define SK_OFF 0                                 // K: FP8 [576][64 B] (partition pp: rows 288 pp ..)
#define SV_OFF (PPC * KEYS * D)                  // V: f16 [576][128 B]
#define SQ_OFF (SV_OFF + PPC * KEYS * D * 2)     // Q: FP8 [64][64 B]
#define RECV_OFF (SQ_OFF + R * D)                // [2 tokens][8 partitions][8 rows][ROWF] floats
#define WID_OFF (RECV_OFF + PPC * NPART * RM * ROWF * 4)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)            // key-half combine scratch, per partition [4][36][32] floats
#define BAR_OFF (SCR_OFF + PPC * 4 * 36 * 32 * 4)
#define CL8W_SMEM (BAR_OFF + 16)
static_assert(S == 8 && NPART == 8 && KEYS == 288 && RM == 8, "swa_cl8w runs swa_cl8's partitions");
// swz8 / swz of row 288 pp + r equal the partition's own swizzle (288 is a multiple of 8): one row space of 576
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8w(const u16* PRODUCED qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
         long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
         const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
         float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
         const u16* PRODUCED gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
         int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int crank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  const int pw = warp >> 3, ltid = tid & 255;  // this warp's partition (2 crank + pw) and its thread in the 8 warps
  (void)tbuf;

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + crank * (PPC * PAGES);  // partition pp: swa_cl8's rank 2 crank + pp
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = __fdiv_rn(1.0f, scale);
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    // the tokens this CTA merges: 2 crank, 2 crank + 1 (those < M), 8 partitions x 8 rows x (64 O + m + l) each
    const int own = (2 * crank < M) + (2 * crank + 1 < M);
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(own * NPART * RM * 66 * 4) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 8 pw .. 8 pw + 7: partition pw's cached K/V into registers (swa_cl8's chunks of its rank 2 crank + pw)
  uint4 rb[9];
  {
    const int pfirst = first_page + pw * PAGES;
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (ltid >> 7), kv = pl / PAGES, p = pl % PAGES, page = pfirst + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * 256 + ltid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (pfirst + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
  }
  if (warp == 8 || warp == 9) {
    // the new rows' page ids (this CTA's 18 pages) and the step's RoPE rows
    const int u = tid - 256;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PPC * PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();  // wpid / RoPE rows
  // gate of the row this warp merges: token 2 crank + warp / 8, query head warp % 8, two columns per lane
  const int mt = 2 * crank + pw;
  float gv0 = 0.f, gv1 = 0.f;
  if (mt < M) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                 (long long)(h * GQ + (warp & 7)) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // query rows (warps 0-7): row = token * 8 + query head, four threads per row; all warps stage their partition's
  // window K/V tiles (the q loads are issued first, the tiles written while they are in flight, then the prep runs)
  {
    float x[16], y[16];
    const int row = tid >> 2, qt = tid & 3, t = row >> 3, qh = h * GQ + (row & 7);
    if (warp < 8) {
      if (t < M) {
        load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (long long)qh * q_stride + qt * 16, x);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = 0.f;
      }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * 256 + ltid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = pw * KEYS + p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
    if (warp < 8) {
      prep16(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, rope);
      u32 q8[4];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        float a = 0.f, b = 0.f;
        if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
        const u32 e = e4m3x2(a, b);
        if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
      }
      *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
    }
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token
  // the step's rows are consecutive positions on at most two pages: this CTA holds one iff it holds the first or last
  if ((warp == 8 || warp == 9) && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_f16x2(e);
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      const int row = pos - key0;  // 0 .. 575
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  __syncthreads();

  // ======== attention: partition pw (keys key0 + 288 pw ..), swa_cl8's warp w = row block rb x key half kh
  {
  const int rb = warp & 3, kh = (warp >> 2) & 1;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int prow = pw * KEYS + kh * 144;  // the warp's first key row in the CTA's 576
  const int kbase = key0 + prow;
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
  {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = prow + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  // mask (only tiles that straddle a row's range), softmax over the warp's 144 keys; the scale (> 0) is folded
  // into the exponent: p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU; the row sums come from the P.V MMA itself (a ones column)
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = ex2h2(xl);
    ph[n] = ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = prow + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  // ---------------- combine the two key halves of each row block of the partition (warp rb + 4 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + pw * (4 * 36 * 32) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync %0, 256;" :: "r"(1 + pw) : "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: rows lo / hi (tokens 2 rb, 2 rb + 1) -> CTA rb, as partition 2 crank + pw (only tokens < M)
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const int part = PPC * crank + pw;
    const u32 slot_lo = sm32(recv + ((0 * NPART + part) * RM + g) * ROWF);
    const u32 slot_hi = sm32(recv + ((1 * NPART + part) * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot_lo, rb), ra_hi = mapa(slot_hi, rb);
    const u32 rbar = mapa(bar, rb);
    const float dq_lo = dequant, dq_hi = dequant;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rbar);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rbar);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rbar);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rbar);
    }
  }
  }
  // ---------------- merge token 2 crank + warp / 8 once its 8 partials have landed: query head = warp % 8
  if (mt < M) {
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF) + pw * (NPART * RM * ROWF);
    const int hw = warp & 7;
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + hw) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + hw) * ROWF + 2 * lane);
      n0 += o.x * w; n1 += o.y * w;
    }
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + mt) * out_stride + (h * GQ + hw) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
}
"""
_CL8W_SRC = _CL8_SRC.split('extern "C" __global__')[0] + _CL8W_KERNEL
assert _CL8_SRC.count('extern "C" __global__') == 1
_CL8W_SMEM = (36864 + 73728 + 4096 + 2 * 8 * 8 * 68 * 4 + 128 + 2048 + 2 * 4 * 36 * 32 * 4 + 16 + 127) // 128 * 128
_CL8W_FN = {}


def _cl8w_function(device: torch.device, pos64: bool, hkv: int):
    """The compiled swa_cl8w of ``device`` (``(fn, module, smem, co-resident 4-CTA clusters)``); ``None`` before it is
    compiled inside a CUDA-graph capture (the caller then keeps swa_cl8: the same bits)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, bool(pos64), int(hkv))
    fn = _CL8W_FN.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        if ("cl8w",) + key not in _CL8_WARNED:
            _CL8_WARNED.add(("cl8w",) + key)
            _cl8_log(
                "[musespark_open] swa_block CL8 one-wave (TEP8): first call inside a CUDA-graph capture; this "
                "capture keeps swa_cl8 (compile happens on an eager call)",
                warning=True,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    prog = _cl8_check(nvrtc.nvrtcCreateProgram(_CL8W_SRC.encode(), b"swa_cl8w.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17", b"-default-device", f"-DHKV={int(hkv)}".encode()]
    if pos64:
        opts.append(b"-DCL8_POS64")
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError("swa_block CL8 one-wave NVRTC compile failed:\n" + log.decode(errors="replace"))
    n = _cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _cl8_check(cu.cuModuleLoadData(cubin))
        f = _cl8_check(cu.cuModuleGetFunction(mod, b"swa_cl8w"))
        _cl8_check(
            cu.cuFuncSetAttribute(
                f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _CL8W_SMEM
            )
        )
    regs = int(_cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)))
    lmem = int(_cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)))
    clusters = _cl8_max_clusters(f, _CL8W_SMEM, hkv, cluster=4, threads=_CL8W_THREADS)
    _CL8W_FN[key] = (f, mod, _CL8W_SMEM, clusters)
    span = f"requests {_CL8W_RANGE[0]}..{_CL8W_RANGE[1]}" if _CL8W_RANGE else "off"
    _cl8_log(
        f"[musespark_open] swa_block CL8 one-wave (TEP8): MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE {span}, compiled "
        f"for sm_{major}{minor} on device {index} (regs {regs}, local "
        f"{lmem} B, smem {_CL8W_SMEM // 1024} KB, {clusters} co-resident 4-CTA clusters, {_CL8W_THREADS} threads, "
        f"{int(hkv)} KV heads per rank, {'int64' if pos64 else 'int32'} positions)"
    )
    return _CL8W_FN[key]


# ======== the row-split TEP8 CL8 build (MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT)
#: MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT (default "" = off): the TEP8 multi-request CL8 steps whose request count is
#: in the set ("2-3,8": comma-separated counts or lo-hi ranges, within 2..9) launch ``swa_cl8r``: two 8-CTA clusters per
#: (request, KV head) instead of one, cluster r taking the query rows of the tokens 4r .. 4r + 3. Each CTA runs
#: swa_cl8's statements on swa_cl8's 288-key partition for those 32 rows (the same q prep, K/V staging, QK, mask, P,
#: P.V, ones-column sums and key-half combine, on four attention warps instead of eight: warp = row block x key half,
#: 16 rows x 144 keys as in swa_cl8), and CTA c merges the query heads 4 (c % 2) .. + 3 of token 4r + c / 2, reading
#: the eight partials in partition order 0..7. Both clusters build the step's keys and values into their shared
#: memory; cluster 0 appends them to the cache. Only which cluster / CTA / warp runs a statement changes: every output
#: and appended K/V byte equals swa_cl8's. A step runs it when its 2 x KV heads x requests clusters fit one wave (the
#: one-CTA build; above that the two-CTA build, under MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA); otherwise, or before the build
#: is compiled inside a CUDA-graph capture, the step keeps swa_cl8 (the same bits). The launch follows
#: MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS as swa_cl8 does.
CL8R_REQUEST_LIMIT = 9


def _cl8r_requests(v: str) -> frozenset:
    v = (v or "").strip()
    if v in ("", "0"):
        return frozenset()
    out = set()
    for part in v.split(","):
        lo, sep, hi = part.strip().partition("-")
        if not lo.isdigit() or (sep and not hi.isdigit()):
            raise ValueError(f"swa_block: MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT is a list of counts or lo-hi ranges, got {v!r}")
        a, b = int(lo), int(hi) if sep else int(lo)
        if not 2 <= a <= b <= CL8R_REQUEST_LIMIT:
            raise ValueError(
                f"swa_block: MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT counts are within 2..{CL8R_REQUEST_LIMIT}, got {v!r}"
            )
        out.update(range(a, b + 1))
    return frozenset(out)


_CL8R_REQUESTS = _cl8r_requests(_sm107_env("MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT", ""))
_CL8R_KERNEL = r"""
// ======== swa_cl8r: swa_cl8's statements, two 8-CTA clusters per (request, KV head), four tokens each
// (grid 8 x 2 HKV x requests; blockIdx.y = 2 h + r, cluster r has the tokens 4r .. 4r + 3). Two of swa_cl8f's
// structures, each the same operations on the same operands: the window mask is the QK accumulators' initial value
// (-inf / 0, set before the dependency wait; x + 0 = x, -inf + finite = -inf, K and Q are finite E4M3), and the q prep
// runs on warps 0-7 with eight lanes a row (prep16's sums split over one more lane bit; fp32 addition commutes)
#define TPR 4                          // tokens per cluster
#define MHR (GQ / 2)                   // query heads of the one token a CTA merges
#define NAWR 4                         // attention warps: row block (2) x key half (2)
#define RECV_BYTES_R (S * MHR * 66 * 4)  // 8 senders x 4 rows x (64 O + m + l)
static_assert(S == 8 && NPART == 8 && KEYS == 288 && RM == 8, "swa_cl8r runs swa_cl8's partitions");
// prep16 on 8 of a row's 16 dims (lane bit 0 = which 8): its sl[j], then the same additions in the same order
__device__ __forceinline__ void prep8r(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                       int j, int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));
  const float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));   // sl[0] + sl[1]
  const float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));
  const float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));
  const float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float c = cs_row[qt * 8 + 4 * j + p], sn = cs_row[32 + qt * 8 + 4 * j + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, sn)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, sn)));
    }
  }
}
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8r(const u16* PRODUCED qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
         long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
         const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
         float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
         const u16* PRODUCED gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
         int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y >> 1, half = blockIdx.y & 1, req = blockIdx.z;
  const int T0 = TPR * half;  // this cluster's first token
  (void)tbuf;

  // ---------------- before the dependency wait: graph inputs and older cache bytes only (swa_cl8's)
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = __fdiv_rn(1.0f, scale);
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES_R) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V into registers (swa_cl8's chunks); warps 8-9: the new rows' page ids and the
  // step's RoPE rows (all eight tokens: both clusters build the step's keys)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
  } else {
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  // the attention warps' QK accumulators: -inf for keys outside the row's range, else 0 (warp = row block x key half)
  float sa[18][4];
  if (warp < NAWR) {
    const int rb = warp & 1, kh = warp >> 1, c4 = lane & 3;
    const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
    const int qp_lo = past + t_lo, qp_hi = past + t_hi;
    const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
    const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
    const int kbase = key0 + kh * 144;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kbase + 8 * n + 2 * c4 + e;
        sa[n][e] = (unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo) ? NEG_INF : 0.f;
        sa[n][2 + e] = (unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi) ? NEG_INF : 0.f;
      }
    }
  }
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();  // wpid / RoPE rows
  // gate of the row this warp merges: token T0 + rank / 2, query head 4 (rank % 2) + warp (warps 0-3)
  const int mt = T0 + (rank >> 1), mh = MHR * (rank & 1) + warp;
  float gv0 = 0.f, gv1 = 0.f;
  if (mt < M && warp < MHR) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                 (long long)(h * GQ + mh) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // query rows (warps 0-7): local row = (token - T0) * 8 + query head, eight threads per row (quarter qt, half jq);
  // warps 0-7 also stage the window's K/V tiles (the q loads are issued first, the tiles written while they are in
  // flight, then the prep runs)
  if (warp < 8) {
    const int row = tid >> 3, qt = (tid >> 1) & 3, jq = tid & 1, t = T0 + (row >> 3), qh = h * GQ + (row & 7);
    float x[8], y[8];
    if (t < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride +
                                                      (long long)qh * q_stride + qt * 16 + 8 * jq);
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
    prep8r(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, jq, rope);
    u32 q8[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float a = 0.f, b = 0.f;
      if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    *reinterpret_cast<uint2*>(smem + SQ_OFF + swz8(row, qt) + 8 * jq) = make_uint2(q8[0], q8[1]);
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token, into this CTA's shared
  // memory; cluster 0 also appends them to the cache
  if (warp >= 8 && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_f16x2(e);
      }
      const int pos = past + t;
      if (half == 0) {
        u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
        *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      }
      const int row = pos - key0;
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  __syncthreads();

  if (warp < NAWR) {  // ======== attention warps
  // ---------------- S = Q K^T: warp = row block rb (local rows 16rb.., tokens T0 + 2rb, +1) x key half kh (144 keys)
  const int rb = warp & 1, kh = warp >> 1;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  // softmax over the warp's 144 keys (masked from the start); the scale (> 0) is folded into the exponent:
  // p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU; the row sums come from the P.V MMA itself (a ones column)
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = ex2h2(xl);
    ph[n] = ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 2 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: row (token t, query head g) -> CTA 2 (t - T0) + g / 4, its row (sender rank, g % 4); tokens < M only
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * MHR + (g & 3)) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const int d_lo = 2 * (t_lo - T0) + (g >> 2), d_hi = 2 * (t_hi - T0) + (g >> 2);
    const u32 ra_lo = mapa(slot, d_lo), ra_hi = mapa(slot, d_hi);
    const u32 rb_lo = mapa(bar, d_lo), rb_hi = mapa(bar, d_hi);
    const float dq_lo = dequant, dq_hi = dequant;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
  }  // ======== attention warps
  // ---------------- merge query head mh of token mt once its 8 partials (one per CTA) have landed: warps 0-3
  if (mt < M && warp < MHR) {
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * MHR + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * MHR + warp) * ROWF + 2 * lane);
      n0 += o.x * w; n1 += o.y * w;
    }
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + mt) * out_stride + (h * GQ + mh) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
}
"""
_CL8R_SRC = _CL8_SRC.split('extern "C" __global__')[0] + _CL8R_KERNEL
_CL8R_FN = {}
_CL8R_LOGGED = set()


def _cl8r_function(device: torch.device, pos64: bool, hkv: int, ctas: int = 1):
    """The compiled swa_cl8r of ``device`` (``ctas`` CTAs per SM: swa_cl8's one-CTA / two-CTA builds' launch bounds
    and shared memory), as ``(fn, module, smem, co-resident 8-CTA clusters)``; ``None`` before it is compiled inside a
    CUDA-graph capture (the caller then keeps swa_cl8: the same bits)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, bool(pos64), int(hkv), int(ctas))
    fn = _CL8R_FN.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        if ("cl8r",) + key not in _CL8_WARNED:
            _CL8_WARNED.add(("cl8r",) + key)
            _cl8_log(
                "[musespark_open] swa_block CL8 row split (TEP8): first call inside a CUDA-graph capture; this "
                "capture keeps swa_cl8 (compile happens on an eager call)",
                warning=True,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    src = (
        _CL8R_SRC
        if ctas == 1
        else _CL8R_SRC.replace("__launch_bounds__(NT, 1)", f"__launch_bounds__(NT, {int(ctas)})")
    )
    smem = _CL8_SMEM if ctas == 1 else _CL8_SMEM_2CTA
    prog = _cl8_check(nvrtc.nvrtcCreateProgram(src.encode(), b"swa_cl8r.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17", b"-default-device", f"-DHKV={int(hkv)}".encode()]
    if pos64:
        opts.append(b"-DCL8_POS64")
    if _CL8_PREWAIT_CG:
        opts.append(b"-DCL8_PREWAIT_CG")
    if _CL8_RESTRICT_PRODUCED:
        opts.append(b"-DCL8_RESTRICT_PRODUCED")
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError("swa_block CL8 row split NVRTC compile failed:\n" + log.decode(errors="replace"))
    n = _cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _cl8_check(cu.cuModuleLoadData(cubin))
        f = _cl8_check(cu.cuModuleGetFunction(mod, b"swa_cl8r"))
        _cl8_check(
            cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
        )
    regs = int(_cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)))
    lmem = int(_cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)))
    clusters = _cl8_max_clusters(f, smem, hkv)
    _CL8R_FN[key] = (f, mod, smem, clusters)
    _cl8_log(
        f"[musespark_open] swa_block CL8 row split (TEP8): MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT requests "
        f"{sorted(_CL8R_REQUESTS)}, compiled for sm_{major}{minor} on device {index} (regs {regs}, local {lmem} B, smem "
        f"{smem // 1024} KB, {ctas} CTA/SM build, {clusters} co-resident 8-CTA clusters, {int(hkv)} KV heads per rank, "
        f"{'int64' if pos64 else 'int32'} positions)"
    )
    return _CL8R_FN[key]


def _cl8r_tep8_function(device: torch.device, pos64: bool, hkv: int, reqs: int):
    """The swa_cl8r build for a ``reqs``-request step: the one-CTA build when its ``2 * hkv * reqs`` clusters fit one
    wave, else (MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA) the two-CTA build when they fit its wave; ``None``: keep swa_cl8."""
    need = 2 * hkv * reqs
    fn = _cl8r_function(device, pos64, hkv)
    choice = fn if fn is not None and fn[3] >= need else None
    if choice is None and fn is not None and _CL8_2CTA:
        fn2 = _cl8r_function(device, pos64, hkv, 2)
        choice = fn2 if fn2 is not None and fn2[3] >= need else None
    log_key = (reqs, None if choice is None else choice[2])
    if choice is not None and log_key not in _CL8R_LOGGED:
        _CL8R_LOGGED.add(log_key)
        _cl8_log(
            f"[musespark_open] swa_block CL8 row split (TEP8): decode steps of {reqs} requests run swa_cl8r "
            f"({'one' if choice is fn else 'two'}-CTA build: grid 8 x {2 * hkv} x {reqs})"
        )
    return choice



def _cl8_log(msg: str, warning: bool = False) -> None:
    try:
        from tensorrt_llm.logger import logger

        (logger.warning if warning else logger.info)(msg)
    except Exception:  # noqa: BLE001 - lab copies load this file without tensorrt_llm
        print(msg, flush=True)


def _cl8_check(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"swa_block CL8: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


#: ``MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_MASKINIT=1`` (default off): the TEP8 one-CTA swa_cl8 build (2 KV heads, the
#: 180 KB build of up to 15 co-resident clusters) starts its QK accumulators from the window mask (-inf outside the
#: row's key range, else 0), set by the attention warps before the dependency wait, and drops the mask pass after QK
#: (x + 0 = x, -inf + finite = -inf; K and Q are finite E4M3): the same bits. The two-CTA build (102 registers a thread,
#: already spilling) and the TEP4 build keep the plain source.
_CL8_MASKINIT = _sm107_env("MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_MASKINIT", "0") == "1"


def _cl8m_src() -> str:
    """``_CL8_SRC`` with the window mask as the CL8 (S = 8) QK accumulators' initial value (``_CL8_MASKINIT``)."""
    s = _CL8_SRC
    wait = "  TSTAMP(1);\n  // ---------------- the dependency wait"
    init = """#if S == 8
  // the attention warps' QK accumulators: -inf for keys outside the row's range, else 0 (warp = row block x key half)
  float sa[18][4];
  if (warp < 8) {
    const int rb = warp & 3, kh = warp >> 2, c4 = lane & 3;
    const int t_lo = 2 * rb, t_hi = t_lo + 1;
    const int qp_lo = past + t_lo, qp_hi = past + t_hi;
    const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
    const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
    const int kbase = key0 + kh * 144;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kbase + 8 * n + 2 * c4 + e;
        sa[n][e] = (unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo) ? NEG_INF : 0.f;
        sa[n][2 + e] = (unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi) ? NEG_INF : 0.f;
      }
    }
  }
#endif
"""
    zero = ("  float sa[18][4];\n#pragma unroll\n  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;\n"
            "  if (CL8_ABL != 1) {")
    mask = """    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));"""
    for old, new in ((wait, init + wait), (zero, "  if (CL8_ABL != 1) {"),
                     (mask, "    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));")):
        assert s.count(old) == 1, old[:60]
        s = s.replace(old, new)
    return s


def _cl8_function(device: torch.device, pos64: bool, hkv: int, ctas: int = 1):
    """The compiled CL8 kernel of ``device`` (int64 or int32 position ids: two compile-time builds; ``hkv`` KV heads
    per rank: 4 at tep4, 2 at tep8); ``None`` if it is not compiled yet and a capture is running."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, bool(pos64), int(hkv)) if ctas == 1 else (index, bool(pos64), int(hkv), int(ctas))
    maskinit = _CL8_MASKINIT and ctas == 1 and hkv == 2
    if maskinit:
        key = key + ("maskinit",)
    fn = _CL8_FN.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        if key not in _CL8_WARNED:
            _CL8_WARNED.add(key)
            _cl8_log(
                "[musespark_open] swa_block CL8: first call inside a CUDA-graph capture; this capture keeps the "
                f"{'ONE2' if hkv == 4 else 'ONE2'} path (compile happens on an eager call)",
                warning=True,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    src = (
        (_cl8m_src() if maskinit else _CL8_SRC)
        if ctas == 1
        else _CL8_SRC.replace("__launch_bounds__(NT, 1)", f"__launch_bounds__(NT, {int(ctas)})")
    )
    smem = _CL8_SMEM if ctas == 1 else _CL8_SMEM_2CTA
    prog = _cl8_check(nvrtc.nvrtcCreateProgram(src.encode(), b"swa_cl8.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17", b"-default-device"]
    if hkv != 4:
        # The source's HKV defaults to 4 (the tep4 build, same options); the TEP8 build uses -DHKV=2 here.
        opts.append(f"-DHKV={int(hkv)}".encode())
    if pos64:
        opts.append(b"-DCL8_POS64")
    if _CL8_TRIGGER_END:
        opts.append(b"-DCL8_TRIGGER_END")
    if _CL8_NO_PREWAIT:
        opts.append(b"-DCL8_NO_PREWAIT")
    if _CL8_DEBUG:
        opts.append(b"-DCL8_DEBUG")
    if _CL8_PREWAIT_CG:
        opts.append(b"-DCL8_PREWAIT_CG")
    if _CL8_RESTRICT_PRODUCED:
        opts.append(b"-DCL8_RESTRICT_PRODUCED")
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError("swa_block CL8 NVRTC compile failed:\n" + log.decode(errors="replace"))
    n = _cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _cl8_check(cu.cuModuleLoadData(cubin))
        f = _cl8_check(cu.cuModuleGetFunction(mod, b"swa_cl8"))
        _cl8_check(
            cu.cuFuncSetAttribute(
                f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
            )
        )
    regs = int(
        _cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f))
    )
    lmem = int(
        _cl8_check(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        )
    )
    clusters = _cl8_max_clusters(f, smem, hkv) if hkv != 4 else 0
    _CL8_FN[key] = (f, mod, smem, clusters)
    # Each build keeps its own install line: TEP4's, and TEP8's (gate name, KV heads).
    if hkv == 4:
        head, heads = f"[musespark_open] swa_block CL8: MUSESPARK_OPEN_SWA_CL8={_SWA_CL8}", ""
    else:
        head = f"[musespark_open] swa_block CL8 (TEP8): MUSESPARK_OPEN_TEP8_SWA_CL8={_TEP8_SWA_CL8}"
        if maskinit:
            head += " MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_MASKINIT=1 (mask as the QK initial value)"
        heads = f"{int(hkv)} KV heads per rank, "
    _cl8_log(
        f"{head} compiled for sm_{major}{minor} on "
        f"device {index} (regs {regs}, local {lmem} B, smem {smem // 1024} KB, {ctas} CTA/SM build, "
        f"{clusters} co-resident 8-CTA clusters, cluster 8, 320 threads, "
        f"{heads}{'int64' if pos64 else 'int32'} positions, PDL {'on' if _CL8_PDL else 'off'}, trigger "
        f"{'at the end' if _CL8_TRIGGER_END else 'after the wait'}, pre-wait loads "
        f"{'off' if _CL8_NO_PREWAIT else ('at L2 (cg)' if _CL8_PREWAIT_CG else 'on')}"
        f"{', DEBUG re-reads' if _CL8_DEBUG else ''}"
        f"{', qkv/gate __restrict__ (A/B only)' if _CL8_RESTRICT_PRODUCED else ''})"
    )
    return _CL8_FN[key]


def _cl8_max_clusters(f, smem: int, hkv: int, cluster: int = 8, threads: int = 320) -> int:
    """The 8-CTA (``cluster``-CTA) clusters of the CL8 (CL4, one-wave CL8) build ``f`` the device keeps co-resident
    (cuOccupancyMaxActiveClusters); 0 when the query fails (the 2-CTA build is then never chosen)."""
    try:
        from cuda.bindings import driver as cu

        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY = cluster, hkv
        cfg.gridDimZ = _CL8_TEP8_MAX_REQUESTS if cluster == 8 else 31
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
        cfg.sharedMemBytes = smem
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = cluster, 1, 1
        cfg.attrs = [a]
        cfg.numAttrs = 1
        return int(_cl8_check(cu.cuOccupancyMaxActiveClusters(f, cfg)))
    except Exception:  # noqa: BLE001
        return 0


def _cl8_tep8_function(device: torch.device, pos64: bool, hkv: int, reqs: int):
    """The TEP8 CL8 build for a ``reqs``-request step: the one-CTA build, or under MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA the
    two-CTA build when the step's ``reqs * hkv`` clusters exceed what the one-CTA build keeps co-resident (and the
    two-CTA build is compiled: inside a capture before that, the one-CTA build, same bits)."""
    fn = _cl8_function(device, pos64, hkv)
    if reqs > _CL8_TEP8_BASE_MAX_REQUESTS:
        # MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS: the two-CTA build at every count above 8 (one-CTA inside a capture
        # before it is compiled: the same bits).
        fn2 = _cl8_function(device, pos64, hkv, 2)
        return fn2 if fn2 is not None else fn
    if fn is None or not _CL8_2CTA or reqs * hkv <= fn[3]:
        return fn
    fn2 = _cl8_function(device, pos64, hkv, 2)
    return fn2 if fn2 is not None and fn2[3] >= reqs * hkv else fn


_CL4_FN = {}


def _cl4_function(device: torch.device, pos64: bool, vfp8: Optional[bool] = None):
    """The compiled CL4 kernel of ``device`` (TEP8: 2 KV heads per rank; the CL8 source with ``-DS=4 -DPAGES=17``,
    two CTAs per SM; ``vfp8``: V kept as FP8 in SMEM, default ``_CL4_VFP8``); ``None`` if it is not compiled yet and
    a capture is running."""
    vfp8 = _CL4_VFP8 if vfp8 is None else bool(vfp8)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, bool(pos64), vfp8, _CL4_QK16, _CL4_ONLINE)
    fn = _CL4_FN.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        if ("cl4",) + key not in _CL8_WARNED:
            _CL8_WARNED.add(("cl4",) + key)
            _cl8_log(
                "[musespark_open] swa_block CL4 (TEP8): first call inside a CUDA-graph capture; this capture "
                "raises on CL4-range steps (compile happens on an eager call)",
                warning=True,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    src = _CL8_SRC.replace("__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)")
    smem = _CL4_SMEM[vfp8]
    prog = _cl8_check(nvrtc.nvrtcCreateProgram(src.encode(), b"swa_cl8.cu", 0, [], []))
    opts = [
        f"--gpu-architecture=sm_{major}{minor}".encode(),
        b"-std=c++17",
        b"-default-device",
        b"-DHKV=2",
        b"-DS=4",
        b"-DPAGES=17",
    ]
    if vfp8:
        opts.append(b"-DV_FP8=1")
    if _CL4_QK16:
        opts.append(b"-DCL4_QK16=1")
    if _CL4_ONLINE:
        opts.append(b"-DCL4_ONLINE=1")
    if pos64:
        opts.append(b"-DCL8_POS64")
    if _CL8_TRIGGER_END:
        opts.append(b"-DCL8_TRIGGER_END")
    if _CL8_NO_PREWAIT:
        opts.append(b"-DCL8_NO_PREWAIT")
    if _CL8_PREWAIT_CG:
        opts.append(b"-DCL8_PREWAIT_CG")
    if _CL8_RESTRICT_PRODUCED:
        opts.append(b"-DCL8_RESTRICT_PRODUCED")
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError("swa_block CL4 NVRTC compile failed:\n" + log.decode(errors="replace"))
    n = _cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _cl8_check(cu.cuModuleLoadData(cubin))
        f = _cl8_check(cu.cuModuleGetFunction(mod, b"swa_cl8"))
        _cl8_check(
            cu.cuFuncSetAttribute(
                f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
            )
        )
    regs = int(
        _cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f))
    )
    lmem = int(
        _cl8_check(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        )
    )
    clusters = _cl8_max_clusters(f, smem, 2, cluster=4)
    _CL4_FN[key] = (f, mod, smem, clusters, regs, lmem)
    _cl8_log(
        f"[musespark_open] swa_block CL4 (TEP8): MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS={_CL4_TEP8_MAX_REQUESTS} "
        f"compiled for sm_{major}{minor} on device {index} (regs {regs}, local {lmem} B, smem {smem} B, 2 CTA/SM "
        f"build, {clusters} co-resident 4-CTA clusters, cluster 4, 320 threads, 544 keys per CTA, V in SMEM as "
        f"{'FP8' if vfp8 else 'f16'}, S {'chained f16' if _CL4_QK16 else 'FP8'} MMAs, "
        f"{'one pass (running maxima)' if _CL4_ONLINE else 'two passes'}, {'int64' if pos64 else 'int32'} positions, "
        f"PDL {'on' if _CL8_PDL else 'off'})"
    )
    return _CL4_FN[key]


def _cl4_floor(num_kv_heads: int) -> int:
    """The requests a ``num_kv_heads`` layer takes without CL4 (ONE2's 8, CL8's knob under its gate, else 4): CL4
    serves the steps above it, up to MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS."""
    top = MULTI_MAX_REQUESTS
    if num_kv_heads == 2:
        if _SWA_ONE2:
            top = max(top, _ONE2_MAX_REQUESTS)
        if _TEP8_SWA_CL8 == "1" and _CL8_TEP8_MAX_REQUESTS > _CL8_TEP8_BASE_MAX_REQUESTS:
            top = max(top, _CL8_TEP8_MAX_REQUESTS)
    return top


def _cl4_serves(num_kv_heads: int, reqs: int) -> bool:
    """A ``reqs``-request step of a ``num_kv_heads`` layer is in CL4's range (MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS)."""
    return (
        num_kv_heads == 2
        and _CL4_TEP8_MAX_REQUESTS > 0
        and _cl4_floor(num_kv_heads) < reqs <= _CL4_TEP8_MAX_REQUESTS
    )


def _cl8x_function(device: torch.device, pos64: bool, hkv: int, two_cta: bool = False, fast_rs: int = 0,
                   fast2: bool = False):
    """t48 port: a compiled exact TEP8 CL8 build (``MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT``) of ``device``: the exact
    swa_cl8 (one CTA per SM, or ``two_cta``), swa_cl8f at RS ``fast_rs``, or f2 (``fast2``). Returns the
    ``_cl8_function`` tuple (function, module, dynamic SMEM, co-resident 8-CTA clusters); ``None`` if it is not compiled
    yet and a capture is running (the caller then keeps a build of the same bits, or the served path)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        index, bool(pos64), int(hkv), "x", bool(two_cta), int(fast_rs), bool(fast2),
        _CL8_TEP8_EARLY_DEPENDENTS if (fast_rs or fast2) else False,
        _CL8_TEP8_FAST_POSTSTAGE if fast_rs else False,
        _CL8_TEP8_FAST_KF16 if fast_rs else False,
    )
    fn = _CL8_FN.get(key)
    if fn is not None:
        return fn
    if (fast_rs and two_cta) or (fast2 and (not two_cta or fast_rs)) or int(hkv) != 2:
        raise ValueError("swa_block CL8 (t48 port): swa_cl8f is the TEP8 one-CTA build's, f2 the two-CTA build's")
    if torch.cuda.is_current_stream_capturing():
        if key not in _CL8_WARNED:
            _CL8_WARNED.add(key)
            _cl8_log(
                "[musespark_open] swa_block CL8 (TEP8, exact port): first call of a build inside a CUDA-graph capture; "
                f"this capture keeps the path it replaces ({'f2' if fast2 else 'swa_cl8f' if fast_rs else 'swa_cl8'}"
                f"{' two-CTA' if two_cta else ''}; compile happens on an eager call)",
                warning=True,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    if fast2:
        src, name = _CL8F2_SRC, b"swa_cl8f"
    elif fast_rs:
        src = _CL8F_SRC if _CL8_TEP8_FAST_KF16 else "#define KF16 0\n#define QE4 0\n" + _CL8F_SRC
        name = b"swa_cl8f"
    elif two_cta:
        src, name = _CL8X_SRC.replace("__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)"), b"swa_cl8"
    else:
        src, name = _CL8X_SRC, b"swa_cl8"
    smem = _CL8_SMEM_2CTA if two_cta else _CL8_SMEM
    prog = _cl8_check(nvrtc.nvrtcCreateProgram(src.encode(), name + b".cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17", b"-default-device", f"-DHKV={int(hkv)}".encode()]
    if pos64:
        opts.append(b"-DCL8_POS64")
    if fast_rs:
        opts += [f"-DRS={int(fast_rs)}".encode(), f"-DEARLYDEP={int(_CL8_TEP8_EARLY_DEPENDENTS)}".encode(),
                 f"-DPOSTSTAGE={int(_CL8_TEP8_FAST_POSTSTAGE)}".encode()]
    if fast2:
        opts += [b"-DRS=1", f"-DEARLYDEP={int(_CL8_TEP8_EARLY_DEPENDENTS)}".encode(), b"-DPOSTSTAGE=0"]
    opts += [b"-DCL8_EXACT", f'-DTRITON_EX2="{CL8_EXACT_EX2}"'.encode(), f'-DTRITON_DIV="{CL8_EXACT_DIV}"'.encode()]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError("swa_block CL8 (t48 exact port) NVRTC compile failed:\n" + log.decode(errors="replace"))
    n = _cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _cl8_check(cu.cuModuleLoadData(cubin))
        f = _cl8_check(cu.cuModuleGetFunction(mod, name))
        _cl8_check(
            cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
        )
    regs = int(_cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)))
    lmem = int(_cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)))
    clusters = _cl8_max_clusters(f, smem, hkv)
    _CL8_FN[key] = (f, mod, smem, clusters)
    what = (
        "f2 (swa_cl8f two CTAs per SM, RS 1)" if fast2
        else f"swa_cl8f (RS {int(fast_rs)}, KF16 {int(_CL8_TEP8_FAST_KF16)}, POSTSTAGE {int(_CL8_TEP8_FAST_POSTSTAGE)})"
        if fast_rs else ("swa_cl8 two CTAs per SM" if two_cta else "swa_cl8")
    )
    _cl8_log(
        f"[musespark_open] swa_block CL8 (TEP8, t48 exact port): {what} compiled for sm_{major}{minor} on device {index} "
        f"(regs {regs}, local {lmem} B, smem {smem // 1024} KB, {clusters} co-resident 8-CTA clusters, "
        f"{'int64' if pos64 else 'int32'} positions, early dependents "
        f"{int(_CL8_TEP8_EARLY_DEPENDENTS) if (fast_rs or fast2) else 0})"
    )
    return _CL8_FN[key]


def _cl8x_companions(device, pos64: bool, hkv: int) -> None:
    """Compile every exact TEP8 build a capture may launch, on an eager call (no-op inside a capture)."""
    if torch.cuda.is_current_stream_capturing():
        return
    _cl8x_function(device, pos64, hkv)
    if _CL8_2CTA:
        _cl8x_function(device, pos64, hkv, two_cta=True)
    if _CL8_TEP8_FAST:
        _cl8x_function(device, pos64, hkv, fast_rs=1)
        if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS or _CL8_TEP8_FAST_ONE_REQUEST:
            _cl8x_function(device, pos64, hkv, fast_rs=2)
        if _CL8_TEP8_FAST_TWO_CTA and _CL8_2CTA:
            _cl8x_function(device, pos64, hkv, two_cta=True, fast2=True)


_CL8X_LOGGED = set()


def _cl8x_tep8_function(device: torch.device, pos64: bool, hkv: int, reqs: int):
    """t48 port: the exact TEP8 CL8 build for a ``reqs``-request step and its row split, as ``(fn, rs, kind)``.
    The one-CTA / two-CTA choice is the served one (``_cl8_tep8_function``: two-CTA only under
    MUSESPARK_OPEN_TEP8_SWA_CL8_2CTA when the one-CTA clusters do not fit one wave); FAST replaces the one-CTA build with
    swa_cl8f (RS 2 up to ROW_SPLIT_MAX_REQUESTS when its grid fits one wave), FAST_TWO_CTA the two-CTA one with f2.
    ``(None, 1, None)`` when no exact build is compiled and a capture is running."""
    _cl8x_companions(device, pos64, hkv)
    fn = _cl8x_function(device, pos64, hkv)
    if fn is None:
        return None, 1, None
    fast_ok = _CL8_TEP8_FAST and (not _CL8_TEP8_FAST_MAX_REQUESTS or reqs <= _CL8_TEP8_FAST_MAX_REQUESTS)
    kind, rs = "swa_cl8", 1
    if _CL8_2CTA and reqs * hkv > fn[3]:
        fn2 = _cl8x_function(device, pos64, hkv, two_cta=True)
        if fn2 is not None and fn2[3] >= reqs * hkv:
            fn, kind = fn2, "swa_cl8 two-CTA"
            if fast_ok and _CL8_TEP8_FAST_TWO_CTA:
                f2 = _cl8x_function(device, pos64, hkv, two_cta=True, fast2=True)
                if f2 is not None:
                    fn, kind = f2, "f2"
    if kind == "swa_cl8" and fast_ok:
        if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS and reqs <= _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS:
            ff = _cl8x_function(device, pos64, hkv, fast_rs=2)
            if ff is not None and ff[3] >= 2 * hkv * reqs:
                fn, kind, rs = ff, "swa_cl8f", 2
        if kind == "swa_cl8":
            ff = _cl8x_function(device, pos64, hkv, fast_rs=1)
            if ff is not None:
                fn, kind = ff, "swa_cl8f"
    if (reqs, kind, rs) not in _CL8X_LOGGED:
        _CL8X_LOGGED.add((reqs, kind, rs))
        _cl8_log(
            f"[musespark_open] swa_block CL8 (TEP8, t48 exact port): decode steps of {reqs} requests run {kind} "
            f"(RS {rs}: grid 8 x {hkv * rs} x {reqs})"
        )
    return fn, rs, kind


def _f2_step_bytes(kv_pool, block_tables, seq_lens, rows):
    """The cache bytes of every request's step rows (K and V pages of positions L - rows .. L - 1)."""
    lens = seq_lens.long()
    pos = lens[:, None] - rows + torch.arange(rows, device=lens.device)[None, :]
    page, slot = pos // 32, pos % 32
    reqs = lens.numel()
    rid = torch.arange(reqs, device=lens.device)[:, None].expand(reqs, rows)
    k_ids = block_tables[rid, 0, page].long()
    v_ids = block_tables[rid, 1, page].long()
    raw = kv_pool.view(torch.uint8)
    return torch.stack([raw[k_ids, :, slot], raw[v_ids, :, slot]]).clone()


def _f2_shadow(kind, out, launch_args, two_cta, pos64, hkv, reqs, rows, kv_pool, block_tables, seq_lens):
    """Debug (``_F2_SHADOW``): the exact swa_cl8 (two-CTA for f2) on a fast launch's arguments; out and step bytes
    compared bitwise."""
    ref_fn = _cl8x_function(kv_pool.device, pos64, hkv, two_cta=two_cta)
    if ref_fn is None:
        return
    before = _f2_step_bytes(kv_pool, block_tables, seq_lens, rows)
    ref = torch.empty_like(out)
    a = list(launch_args)
    a[11] = ref
    _cl8_launch(ref_fn, *a)
    after = _f2_step_bytes(kv_pool, block_tables, seq_lens, rows)
    same_out = bool(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
    same_kv = bool(torch.equal(before, after))
    st = _F2_SHADOW_STATS.setdefault((kind, reqs), [0, 0, 0])
    st[0] += 1
    st[1] += int(same_out)
    st[2] += int(same_kv)
    if not (same_out and same_kv) or st[0] % _F2_SHADOW_EVERY == 1:
        _cl8_log(
            f"[musespark_open] swa_block fast shadow: {kind} at {reqs} requests, calls {st[0]}, out bitwise {st[1]}, "
            f"step K/V bitwise {st[2]}" + ("" if same_out and same_kv else " MISMATCH this call"),
            warning=not (same_out and same_kv),
        )


def _cl8_eligible(
    qkv,
    kv_pool,
    num_q_heads,
    num_kv_heads,
    window,
    rows,
    q_fp8,
    fused_prep,
    gate,
    cos_sin,
    position_ids,
    hkv,
) -> bool:
    """A call the CL8 build of ``hkv`` KV heads per rank serves: ``hkv`` KV / ``8 hkv`` query heads per rank (4 / 32
    at tep4, 2 / 16 at tep8), the kernel's other conditions."""
    return (
        fused_prep
        and gate is not None
        and q_fp8
        and num_kv_heads == hkv
        and num_q_heads == 8 * hkv
        and window == 2048
        and 1 <= rows <= MAX_ROWS
        and kv_pool.dim() == 4
        and tuple(kv_pool.shape[1:]) == (hkv, 32, HEAD_DIM)
        and qkv.stride(0) % 8 == 0
        and qkv.data_ptr() % 16 == 0
        and kv_pool.data_ptr() % 16 == 0
        and (
            cos_sin is None
            or position_ids is None
            or position_ids.dtype in (torch.int32, torch.int64)
        )
    )


def _cl8_dbg_ptr(device) -> int:
    """The debug counters' address (0 without MUSESPARK_OPEN_SWA_CL8_DEBUG); every 500 eager calls the counts are
    appended to <prefix>.dev<d>.txt."""
    if not _CL8_DEBUG:
        return 0
    index = device.index if device.index is not None else torch.cuda.current_device()
    st = _CL8_DBG.get(index)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            return 0
        st = _CL8_DBG[index] = {
            "buf": torch.zeros(16, dtype=torch.int64, device=device),
            "calls": 0,
        }
    if not torch.cuda.is_current_stream_capturing():
        st["calls"] += 1
        if st["calls"] % 500 == 0:
            c = st["buf"].tolist()
            with open(f"{_CL8_DEBUG}.dev{index}.txt", "a") as f:
                f.write(
                    f"calls {st['calls']} seq_len {c[0]} window_page {c[1]} window_kv {c[2]} new_page {c[3]} "
                    f"rope {c[4]} ctas {c[5]}\n"
                )
    return st["buf"].data_ptr()


def _cl8_launch(
    fn,
    qkv,
    kv_pool,
    bt,
    seq_lens,
    kv_scale,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    out,
    qkv_permuted,
    enable_pdl,
    rope,
    cluster: int = 8,
    late: bool = False,
    threads: int = 320,
    rs: int = 1,
):
    """``late`` (``MUSESPARK_OPEN_TEP8_SWA_CL8_LATE_MIN_REQUESTS``): no programmatic-serialization attribute (the grid
    starts once its predecessor has completed) while the kernel's ``pdl`` argument stays ``enable_pdl`` (its wait,
    then a no-op, and its early trigger of the dependent)."""
    import ctypes

    from cuda.bindings import driver as cu

    reqs = seq_lens.numel()
    rows = qkv.shape[0] // reqs
    hkv = int(kv_pool.shape[1])
    hq = 8 * hkv
    # the raw projection: [q | gate] per query head (or [q | k | v | gate] permuted), then K and V of the KV heads
    q_stride, k_col0 = (64, hq * 64) if qkv_permuted else (128, 2 * hq * 64)
    v_col0 = k_col0 + hkv * 64
    gts = gate.stride(0)
    ghs = gate.stride(1) if gate.dim() == 3 else HEAD_DIM
    cfg = cu.CUlaunchConfig()
    # one cluster of ``cluster`` CTAs (8: CL8, 4: CL4 or the one-wave CL8 at ``threads`` 512) per (request, KV head)
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = cluster, hkv * int(rs), reqs
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
    cfg.sharedMemBytes = fn[2]
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = cluster, 1, 1
    attrs = [a1]
    if enable_pdl and not late:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    vp, ll, fl, ii = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_float, ctypes.c_int
    args = (
        (
            qkv.data_ptr(),
            qkv.stride(0),
            kv_pool.data_ptr(),
            bt.data_ptr(),
            bt.stride(0),
            bt.stride(1),
            seq_lens.data_ptr(),
            kv_scale.data_ptr(),
            cos_sin.data_ptr() if rope else 0,
            positions.data_ptr() if rope else 0,
            float(prep_eps),
            float(q_scale),
            math.log2(math.e) / 8.0,
            out.data_ptr(),
            out.stride(0),
            gate.data_ptr(),
            gts,
            ghs,
            float(gate_eps),
            rows,
            q_stride,
            k_col0,
            v_col0,
            int(rope),
            int(bool(enable_pdl)),
            _cl8_dbg_ptr(qkv.device) if cluster == 8 else 0,
        ),
        (
            vp,
            ll,
            vp,
            vp,
            ll,
            ll,
            vp,
            vp,
            vp,
            vp,
            fl,
            fl,
            fl,
            vp,
            ll,
            vp,
            ll,
            ll,
            fl,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
            vp,
        ),
    )
    _cl8_check(cu.cuLaunchKernelEx(cfg, fn[0], args, 0))
    return out


#: MUSESPARK_OPEN_SWA_SHADOW=<path prefix> (numerical verification; TEP4 CL8 only). On EAGER decode
#: calls of the multi op (run the engine with cuda_graph_config null; captured calls are untouched) that CL8 can take,
#: the first MUSESPARK_OPEN_SWA_SHADOW_FIRST (default 400) and then every MUSESPARK_OPEN_SWA_SHADOW_EVERY-th (default
#: 23) run ONE2, CL8 and the op's reference on the same live inputs: the step's K/V bytes of all three are compared,
#: the outputs are scored against fp64 references (q' exact; q' as the E4M3 the op computes), one JSON line per call
#: goes to <prefix>.rank<r>.pid<p>.jsonl, and the first MUSESPARK_OPEN_SWA_SHADOW_DUMP (default 2) compared calls per
#: request count are saved with their inputs (<prefix>.rank<r>.pid<p>.bs<B>.<k>.pt) for an offline replay. The call
#: returns the deployed arm's output (CL8 under MUSESPARK_OPEN_SWA_CL8, else ONE2) and leaves that arm's K/V bytes
#: in the pool. Unset = unchanged. TEP8: at 2 KV heads per rank the covered calls are TEP8 steps of
#: 5..8 requests (ONE2 launched as at TEP8, NM=16; CL8 built with -DHKV=2) and the deployed arm is
#: CL8 under MUSESPARK_OPEN_TEP8_SWA_CL8=1, else ONE2.
_SWA_SHADOW = _sm107_env("MUSESPARK_OPEN_SWA_SHADOW", "")
_SHADOW_EVERY = max(1, int(_sm107_env("MUSESPARK_OPEN_SWA_SHADOW_EVERY", "23")))
_SHADOW_FIRST = int(_sm107_env("MUSESPARK_OPEN_SWA_SHADOW_FIRST", "400"))
_SHADOW_DUMP = int(_sm107_env("MUSESPARK_OPEN_SWA_SHADOW_DUMP", "2"))
_SHADOW = {"calls": 0, "bypass": False, "samples": 0, "dumps": {}}


def _shadow_rank() -> int:
    for k in ("SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "RANK", "LOCAL_RANK"):
        if _sm107_env(k, "").isdigit():
            return int(os.environ[k])
    return 0


def _shadow_one2(
    qkv,
    kv_pool,
    block_tables,
    seq_lens,
    kv_scale,
    num_q_heads,
    num_kv_heads,
    window,
    rows,
    reqs,
    cos_sin,
    positions,
    rope,
    prep_eps,
    q_scale,
    q_fp8,
    qkv_permuted,
    gate,
    gate_eps,
):
    """The ONE2 launch (NM=16 at 2 KV heads), statement for statement, without PDL (eager)."""
    counters = _one2_counters(qkv.device)
    programs = triton.cdiv(max_blocks(window, rows) * BLOCK_N, _ONE2_KEYS)
    groups = reqs * num_kv_heads
    sms = torch.cuda.get_device_properties(qkv.device).multi_processor_count
    part_o = torch.empty((groups * programs * 64, HEAD_DIM), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((groups * programs * 64, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty(
        (qkv.shape[0], num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
    )
    options = {"maxnreg": 128} if programs * groups > sms else {}
    _swa_one2_kernel[(programs, num_kv_heads, reqs)](
        qkv,
        qkv.stride(0),
        kv_pool,
        block_tables,
        block_tables.stride(1),
        seq_lens,
        kv_scale,
        cos_sin if rope else kv_scale,
        positions if rope else seq_lens,
        prep_eps,
        q_scale,
        part_o,
        part_ml,
        math.log2(math.e) / math.sqrt(HEAD_DIM),
        out,
        out.stride(0),
        gate,
        gate.stride(0),
        gate_head_stride(gate),
        gate_eps,
        counters,
        M=rows,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=HEAD_DIM,
        P=BLOCK_N,
        WINDOW=window,
        KEYS=_ONE2_KEYS,
        S=programs,
        SP=triton.next_power_of_2(programs),
        RM=4,
        Q_FP8=q_fp8,
        QKV_PERMUTED=qkv_permuted,
        APPLY_ROPE=rope,
        LAUNCH_WITH_PDL=False,
        NM=16 if num_kv_heads == 2 else 4,
        num_warps=8,
        num_stages=1,
        launch_pdl=False,
        **options,
    )
    return out


def _shadow_rows_index(block_tables, seq_lens, rows, reqs):
    """(page ids, slots) of the step's K and V rows: [reqs][2] pairs of index tensors."""
    idx = []
    for r in range(reqs):
        L = int(seq_lens[r])
        pos = torch.arange(L - rows, L, device=block_tables.device)
        idx.append([(block_tables[r, kv, pos // BLOCK_N].long(), pos % BLOCK_N) for kv in range(2)])
    return idx


def _shadow_get_kv(kv_pool, idx):
    raw = kv_pool.view(torch.uint8)  # fp8 has no CUDA advanced indexing
    return [raw[pid, :, slot, :].clone() for pair in idx for pid, slot in pair]


def _shadow_put_kv(kv_pool, idx, rows_bytes):
    raw = kv_pool.view(torch.uint8)
    for (pid, slot), b in zip([x for pair in idx for x in pair], rows_bytes):
        raw[pid, :, slot, :] = b


def _shadow_ref64(
    prepped, kv_pool, block_tables, seq_lens, kv_scale, H, G, window, rows, reqs, gate, gate_eps
):
    """fp64 attention + norm-gate over the pool as it is after the step (its K/V rows included), from the prepped
    q' (fp64 prep, BF16 at the op's three rounding points): {"exact": q' as is, "q8": q' through the op's E4M3}."""
    D = HEAD_DIM
    dev = prepped.device
    raw = kv_pool.view(torch.uint8)
    scale = float(kv_scale.reshape(-1)[0])
    sb = float(torch.tensor(scale, dtype=torch.float32).to(torch.bfloat16).float())
    res = {"exact": [], "q8": []}
    for r in range(reqs):
        L = int(seq_lens[r])
        past = L - rows
        lo = max(past - window + 1, 0)
        j = torch.arange(lo, L, device=dev)

        def gather(kv):
            b = raw[block_tables[r, kv, j // BLOCK_N].long(), :, j % BLOCK_N, :]  # [n, G, D]
            return b.view(torch.float8_e4m3fn).float().double() / scale

        Kh = gather(0).repeat_interleave(H // G, dim=1)
        Vh = gather(1).repeat_interleave(H // G, dim=1)
        q = prepped[r * rows : (r + 1) * rows, : H * D].reshape(rows, H, D)
        q8 = (
            (q.float() * sb).to(torch.bfloat16).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        qs = {"exact": q.double(), "q8": q8.float().double() / scale}
        qp = past + torch.arange(rows, device=dev)
        mask = (j[None, :] <= qp[:, None]) & (j[None, :] > qp[:, None] - window)
        for k, qq in qs.items():
            s = torch.einsum("thd,nhd->thn", qq, Kh) / math.sqrt(D)  # codespell:ignore
            s = s.masked_fill(~mask[:, None, :], float("-inf"))
            res[k].append(
                torch.einsum("thn,nhd->thd", torch.softmax(s, dim=-1), Vh)  # codespell:ignore
            )
    sig = torch.sigmoid(gate.reshape(rows * reqs, H, D).double())
    out = {}
    for k, parts in res.items():
        x = torch.cat(parts)
        out[k] = ((x * torch.rsqrt(x.square().mean(-1, keepdim=True) + gate_eps)) * sig).reshape(
            rows * reqs, H * D
        )
    return out


_ULP_EDGES = (0.5, 1.0, 2.0, 4.0, 8.0)


def _shadow_stats(y, ref):
    yd = y.double()
    d = (yd - ref).abs()
    ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(2.0**-126))) - 7)
    u = d / ulp
    hist, prev = [], None
    for e in _ULP_EDGES:
        hist.append(int(((u <= e) & (u > prev)).sum()) if prev is not None else int((u <= e).sum()))
        prev = e
    hist.append(int((u > _ULP_EDGES[-1]).sum()))
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "max_ulp": float(u.max()),
        "mean_ulp": float(u.mean()),
        "ulp_hist": hist,
        "n": int(d.numel()),
        "rn_frac": float(
            (y.view(torch.int16) == ref.to(torch.bfloat16).view(torch.int16)).double().mean()
        ),
        "finite": bool(torch.isfinite(yd).all()),
    }


def _shadow_compare(op, args, kw, rope, positions, rows, reqs):
    import json

    st = _SHADOW
    qkv, kv_pool, block_tables, seq_lens, kv_scale, H, G, window, num_splits = args
    if G == 2:
        # TEP8 steps of 5..8 requests (the ONE2 range at 2 KV heads)
        eligible = (
            _cl8_eligible(
                qkv,
                kv_pool,
                H,
                G,
                window,
                rows,
                kw["q_fp8"],
                kw["fused_prep"],
                kw["gate"],
                kw["cos_sin"],
                kw["position_ids"],
                2,
            )
            and _CL8_TEP8_MIN_REQUESTS <= reqs <= _CL8_TEP8_MAX_REQUESTS
            and kv_pool.shape[2] == BLOCK_N
            and _SWA_ONE2
            and rows <= MAX_ROWS
        )
    else:
        # TEP4 steps of 2..4 requests
        eligible = (
            _cl8_eligible(
                qkv,
                kv_pool,
                H,
                G,
                window,
                rows,
                kw["q_fp8"],
                kw["fused_prep"],
                kw["gate"],
                kw["cos_sin"],
                kw["position_ids"],
                4,
            )
            and 2 <= reqs <= 4
            and kv_pool.shape[2] == BLOCK_N
        )
    if eligible:
        st["calls"] += 1
    if not eligible or (st["calls"] > _SHADOW_FIRST and st["calls"] % _SHADOW_EVERY):
        st["bypass"] = True
        try:
            return op(*args, **kw)
        finally:
            st["bypass"] = False
    cs = kw["cos_sin"]
    use_cl8 = (_TEP8_SWA_CL8 == "1") if G == 2 else (_SWA_CL8 in ("1", "all"))
    idx = _shadow_rows_index(block_tables, seq_lens, rows, reqs)
    o1 = _shadow_one2(
        qkv,
        kv_pool,
        block_tables,
        seq_lens,
        kv_scale,
        H,
        G,
        window,
        rows,
        reqs,
        cs,
        positions,
        rope,
        kw["prep_eps"],
        kw["q_scale"],
        kw["q_fp8"],
        kw["qkv_permuted"],
        kw["gate"],
        kw["gate_eps"],
    )
    kv1 = _shadow_get_kv(kv_pool, idx)
    fn = _cl8_function(qkv.device, rope and positions.dtype == torch.int64, G)
    o2 = torch.empty_like(o1)
    _cl8_launch(
        fn,
        qkv,
        kv_pool,
        block_tables,
        seq_lens,
        kv_scale,
        cs,
        positions,
        kw["prep_eps"],
        kw["q_scale"],
        kw["gate"],
        kw["gate_eps"],
        o2,
        kw["qkv_permuted"],
        False,
        rope,
    )
    kv2 = _shadow_get_kv(kv_pool, idx)
    prepped, _ = _preattn_prep.reference(
        qkv,
        cs,
        positions if rope else None,
        H,
        G,
        kw["prep_eps"],
        kw["q_scale"],
        kw["qkv_permuted"],
    )
    refs = _shadow_ref64(
        prepped,
        kv_pool,
        block_tables,
        seq_lens,
        kv_scale,
        H,
        G,
        window,
        rows,
        reqs,
        kw["gate"],
        kw["gate_eps"],
    )
    kw_ref = {k: v for k, v in kw.items() if k != "enable_pdl"}
    o3 = op.reference(*args, **kw_ref)
    kv3 = _shadow_get_kv(kv_pool, idx)
    _shadow_put_kv(
        kv_pool, idx, kv2 if use_cl8 else kv1
    )  # the deployed arm's bytes stay in the pool
    torch.cuda.synchronize()
    rank = _shadow_rank()
    rec = {
        "rank": rank,
        "call": st["calls"],
        "sample": st["samples"],
        "reqs": reqs,
        "rows": rows,
        "L": [int(x) for x in seq_lens.tolist()],
        "rope": bool(rope),
        "qkv_permuted": bool(kw["qkv_permuted"]),
        "q_scale": float(kw["q_scale"]),
        "prep_eps": float(kw["prep_eps"]),
        "gate_eps": float(kw["gate_eps"]),
        "kv_scale": float(kv_scale.reshape(-1)[0]),
        "gate_shape": list(kw["gate"].shape),
        "gate_strides": list(kw["gate"].stride()),
        "qkv_stride": qkv.stride(0),
        "bt_strides": list(block_tables.stride()),
        "pos_dtype": str(positions.dtype) if positions is not None else None,
        "kv_one2_vs_cl8": all(torch.equal(a, b) for a, b in zip(kv1, kv2)),
        "kv_ref_vs_cl8": all(torch.equal(a, b) for a, b in zip(kv3, kv2)),
        "cl8_vs_one2": {
            "max_abs": float((o2.float() - o1.float()).abs().max()),
            "differ_frac": float((o2.view(torch.int16) != o1.view(torch.int16)).double().mean()),
        },
    }
    for name, y in (("one2", o1), ("cl8", o2), ("ref", o3)):
        rec[name] = {k: _shadow_stats(y, ref) for k, ref in refs.items()}
    st["samples"] += 1
    tag = f"{_SWA_SHADOW}.rank{rank}.pid{os.getpid()}"
    with open(f"{tag}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    n_dump = st["dumps"].get(reqs, 0)
    if n_dump < _SHADOW_DUMP:
        st["dumps"][reqs] = n_dump + 1
        need = []
        for r in range(reqs):
            L = int(seq_lens[r])
            lo = max(L - rows - window + 1, 0)
            for kv in range(2):
                need.append(block_tables[r, kv, lo // BLOCK_N : (L - 1) // BLOCK_N + 1].long())
        need = torch.unique(torch.cat(need))
        torch.save(
            {
                "rec": rec,
                "qkv": qkv.detach().clone(),
                "gate": kw["gate"].detach().clone(),
                "gate_meta": {
                    "shape": list(kw["gate"].shape),
                    "strides": list(kw["gate"].stride()),
                    "offset_in_qkv": (kw["gate"].data_ptr() - qkv.data_ptr()) // 2,
                },
                "block_tables": block_tables.detach().clone(),
                "seq_lens": seq_lens.detach().clone(),
                "positions": positions.detach().clone() if positions is not None else None,
                "cos_sin_rows": cs[positions.long()].detach().clone() if rope else None,
                "kv_scale": kv_scale.detach().clone(),
                "pages": need.cpu(),
                "pool_pages": kv_pool.view(torch.uint8)[need].detach().cpu(),
                "pool_shape": list(kv_pool.shape),
                "window": window,
                "H": H,
                "G": G,
                "num_splits": num_splits,
                "kw": {k: v for k, v in kw.items() if not torch.is_tensor(v)},
                "out_one2": o1.cpu(),
                "out_cl8": o2.cpu(),
                "out_ref": o3.cpu(),
                "kv_one2": [x.cpu() for x in kv1],
                "kv_cl8": [x.cpu() for x in kv2],
            },
            f"{tag}.bs{reqs}.{n_dump}.pt",
        )
    return o2 if use_cl8 else o1


if _SWA_SHADOW:
    _cl8_log(
        f"[musespark_open] swa_block SHADOW: MUSESPARK_OPEN_SWA_SHADOW={_SWA_SHADOW}: the first {_SHADOW_FIRST} "
        f"then every {_SHADOW_EVERY}th eager multi-op call run ONE2 + CL8 + the reference vs fp64 "
        f"(dumps {_SHADOW_DUMP} per request count; deployed arm {'CL8' if _SWA_CL8 in ('1', 'all') else 'ONE2'})"
    )
    _cl8_log(
        f"[musespark_open] swa_block SHADOW (TEP8): MUSESPARK_OPEN_SWA_SHADOW={_SWA_SHADOW}: the first "
        f"{_SHADOW_FIRST} then every {_SHADOW_EVERY}th eager TEP8 multi-op call of {_CL8_TEP8_MIN_REQUESTS}-"
        f"{_CL8_TEP8_MAX_REQUESTS} requests run ONE2 + CL8 + the reference vs fp64 (dumps {_SHADOW_DUMP} per "
        f"request count; deployed arm {'CL8' if _TEP8_SWA_CL8 == '1' else 'ONE2'})"
    )
if _SWA_CL8 not in ("0", ""):
    _cl8_log(
        f"[musespark_open] swa_block CL8 gate: MUSESPARK_OPEN_SWA_CL8={_SWA_CL8} "
        f"({'1-4' if _SWA_CL8 == 'all' else '2-4'} requests per TEP4 decode step run the one-cluster SWA block)"
    )
if _TEP8_SWA_CL8 not in ("0", ""):
    _cl8_log(
        f"[musespark_open] swa_block CL8 gate (TEP8): MUSESPARK_OPEN_TEP8_SWA_CL8={_TEP8_SWA_CL8} "
        f"({_CL8_TEP8_MIN_REQUESTS}-{_CL8_TEP8_MAX_REQUESTS} requests per TEP8 decode step run the one-cluster "
        "SWA block)"
    )


def _split_maxnreg(ctas: int, device: torch.device) -> dict:
    """``{"maxnreg": n}`` for a split grid of ``ctas`` programs under ``MUSESPARK_OPEN_SWA_MAXNREG``, else ``{}``.

    No cap when the grid already fits one wave (one request at TP4); the smallest cap that makes it one wave
    otherwise (128 up to 4 per SM, 96 up to 5); 128 past that (fewer spills when no cap fits one wave).
    Measured per layer (split + combine, 46-layer PDL graph, ~155k context): TP4 2 requests 10.87 -> 10.30 us
    (96), 3 requests 14.57 -> 12.78 (128), 4 requests 17.44 -> 16.17 (128); TP8 4 requests 11.09 -> 10.27 (96).
    Host-side arithmetic only, so it is CUDA-graph safe; each cap is one more compiled variant.
    """
    if not _SWA_MAXNREG:
        return {}
    index = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT.get(index)
    if sms is None:
        sms = _SM_COUNT[index] = torch.cuda.get_device_properties(index).multi_processor_count
    if ctas <= _SPLIT_CTAS_PER_SM[None] * sms:
        return {}
    for cap in (128, 96):
        if ctas <= _SPLIT_CTAS_PER_SM[cap] * sms:
            return {"maxnreg": cap}
    return {"maxnreg": 128}


@triton.jit
def _prep_rows(
    ptr,
    row_off,
    col_off,
    mask,
    cos,
    sin,
    scale,
    eps,
    N: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
):
    """``preattn_prep`` of ``N`` 64-wide heads of the raw projection, as BF16 ``[N, 64]``.

    Head ``n`` starts at ``ptr + row_off[n] + col_off[n]``. Thread ``l`` of a head
    owns elements ``8 l .. 8 l + 7``; its squares are summed in order with
    ``add.rn``, then threads pair over bit 0, 1, 2 -- ``preattn_prep``'s tree.
    The norm, the scale and the rotation are its elementwise statements on the
    same values, so each element rounds exactly as there. Masked heads read 0.
    """
    d = tl.arange(0, 64)
    lane = tl.arange(0, 8)
    head = ptr + row_off[:, None] + col_off[:, None]
    m = mask[:, None]
    x0 = tl.load(head + lane[None, :] * 8 + 0, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(head + lane[None, :] * 8 + 1, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(head + lane[None, :] * 8 + 2, mask=m, other=0.0).to(tl.float32)
    x3 = tl.load(head + lane[None, :] * 8 + 3, mask=m, other=0.0).to(tl.float32)
    x4 = tl.load(head + lane[None, :] * 8 + 4, mask=m, other=0.0).to(tl.float32)
    x5 = tl.load(head + lane[None, :] * 8 + 5, mask=m, other=0.0).to(tl.float32)
    x6 = tl.load(head + lane[None, :] * 8 + 6, mask=m, other=0.0).to(tl.float32)
    x7 = tl.load(head + lane[None, :] * 8 + 7, mask=m, other=0.0).to(tl.float32)
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    # lane = 4a + 2b + c: pair over c (bit 0), then b, then a.
    s = tl.reshape(s, [N, 2, 2, 2])
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    inverse_rms = _rsqrt_approx_ftz(total / 64.0 + eps)
    x = tl.load(head + d[None, :], mask=m, other=0.0).to(tl.float32)
    y = _normalize(x, inverse_rms[:, None], scale)
    if APPLY_ROPE:
        even, odd = tl.split(tl.reshape(y, [N, 32, 2]))
        even, odd = _rotate(even, odd, cos, sin)
        y = tl.reshape(tl.join(even, odd), [N, 64])
    return y.to(tl.bfloat16)


@triton.jit
def _prep_rows_load(ptr, row_off, col_off, mask, N: tl.constexpr):
    """``_prep_rows``' loads alone (BF16, as stored), so a caller can issue them early."""
    d = tl.arange(0, 64)
    lane = tl.arange(0, 8)
    head = ptr + row_off[:, None] + col_off[:, None]
    m = mask[:, None]
    x0 = tl.load(head + lane[None, :] * 8 + 0, mask=m, other=0.0)
    x1 = tl.load(head + lane[None, :] * 8 + 1, mask=m, other=0.0)
    x2 = tl.load(head + lane[None, :] * 8 + 2, mask=m, other=0.0)
    x3 = tl.load(head + lane[None, :] * 8 + 3, mask=m, other=0.0)
    x4 = tl.load(head + lane[None, :] * 8 + 4, mask=m, other=0.0)
    x5 = tl.load(head + lane[None, :] * 8 + 5, mask=m, other=0.0)
    x6 = tl.load(head + lane[None, :] * 8 + 6, mask=m, other=0.0)
    x7 = tl.load(head + lane[None, :] * 8 + 7, mask=m, other=0.0)
    x = tl.load(head + d[None, :], mask=m, other=0.0)
    return x0, x1, x2, x3, x4, x5, x6, x7, x


@triton.jit
def _prep_rows_math(x0, x1, x2, x3, x4, x5, x6, x7, x, cos, sin, scale, eps, N: tl.constexpr,
                    APPLY_ROPE: tl.constexpr):  # fmt: skip
    """``_prep_rows``' arithmetic, statement for statement, on ``_prep_rows_load``'s values."""
    x0 = x0.to(tl.float32)
    x1 = x1.to(tl.float32)
    x2 = x2.to(tl.float32)
    x3 = x3.to(tl.float32)
    x4 = x4.to(tl.float32)
    x5 = x5.to(tl.float32)
    x6 = x6.to(tl.float32)
    x7 = x7.to(tl.float32)
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    s = tl.reshape(s, [N, 2, 2, 2])
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    inverse_rms = _rsqrt_approx_ftz(total / 64.0 + eps)
    y = _normalize(x.to(tl.float32), inverse_rms[:, None], scale)
    if APPLY_ROPE:
        even, odd = tl.split(tl.reshape(y, [N, 32, 2]))
        even, odd = _rotate(even, odd, cos, sin)
        y = tl.reshape(tl.join(even, odd), [N, 64])
    return y.to(tl.bfloat16)


@triton.jit
def _rope_rows(cos_sin_ptr, positions_ptr, index, mask, APPLY_ROPE: tl.constexpr):
    """``(cos, sin)`` ``[N, 32]`` of the positions ``positions[index]`` (zeros where masked)."""
    half = tl.arange(0, 32)
    if APPLY_ROPE:
        position = tl.load(positions_ptr + index, mask=mask, other=0).to(tl.int64)
        row = cos_sin_ptr + position[:, None] * 64 + half[None, :]
        cos = tl.load(row, mask=mask[:, None], other=0.0)
        sin = tl.load(row + 32, mask=mask[:, None], other=0.0)
    else:
        cos = tl.zeros([index.shape[0], 32], tl.float32)
        sin = tl.zeros([index.shape[0], 32], tl.float32)
    return cos, sin


@triton.jit
def _swa_split_kernel(
    qkv_ptr,
    qkv_stride,
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    seq_len_ptr,
    scale_ptr,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    q_scale,
    part_o_ptr,
    part_ml_ptr,
    sm_scale_log2,
    num_splits,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    Q_FP8: tl.constexpr,
    FUSED_PREP: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    REQS: tl.constexpr = 1,
    EARLY_LOADS: tl.constexpr = False,
):
    G: tl.constexpr = HQ // HKV
    PAGE: tl.constexpr = HKV * P * D
    split = tl.program_id(0)
    h = tl.program_id(1)
    row_group = tl.program_id(2)
    if REQS > 1:
        # Several sequences of M rows each, request-major in the operand: program
        # (split, h, req * RG + row_group) is the one-sequence program of request
        # ``req`` on its own rows, length, block-table row, positions and partials.
        RG: tl.constexpr = (M * G + R - 1) // R
        req = row_group // RG
        row_group = row_group % RG
        qkv_ptr += req * M * qkv_stride
        bt_ptr += req * 2 * bt_stride_kv  # [requests, 2, pages], K then V rows
        seq_len_ptr += req
        if APPLY_ROPE:
            positions_ptr += req * M
        part_o_ptr += req * num_splits * HKV * M * G * D
        part_ml_ptr += req * num_splits * HKV * M * G * 2
    d = tl.arange(0, D)

    # Column offsets of this program's heads in the operand: the prep output
    # [q | k | v], or the raw projection (checkpoint order [q_0 | gate_0 | ... |
    # k | v], or the low-latency layout [q | k | v | gate]).
    q_stride = D
    k_col = HQ * D + h * D
    v_col = (HQ + HKV) * D + h * D
    if FUSED_PREP:
        if not QKV_PERMUTED:
            q_stride = 2 * D
            k_col = 2 * HQ * D + h * D
            v_col = 2 * HQ * D + HKV * D + h * D

    # ---- Before the wait: graph inputs and cache bytes no grid in flight writes.
    # seq_lens, the block table and the positions are written before the graph;
    # the cached keys (j < past) were written by earlier steps; this step's own
    # keys (j >= past) are written by this grid's (0, h, 0) program only.
    L = tl.load(seq_len_ptr)
    past = L - M
    if WINDOW > 0:
        lo = tl.maximum(past - WINDOW + 1, 0)
    else:
        lo = 0
    base = (lo // BLOCK) * BLOCK
    n_blocks = tl.cdiv(L - base, BLOCK)
    per_split = tl.cdiv(n_blocks, num_splits)
    b0 = split * per_split
    b1 = tl.minimum(b0 + per_split, n_blocks)
    scale = tl.load(scale_ptr)
    scale_bf16 = scale.to(tl.bfloat16)
    dequant = 1.0 / scale

    j = base + b0 * BLOCK + tl.arange(0, BLOCK)
    live = b0 < b1
    # Never touch a page outside the attended range: a sliding-window layer's
    # block table need not hold a valid page there.
    cached = (j >= lo) & (j < past) & live
    new = (j >= past) & (j < L) & live
    page_k = tl.load(bt_ptr + j // P, mask=cached, other=0).to(tl.int64)
    page_v = tl.load(bt_ptr + bt_stride_kv + j // P, mask=cached, other=0).to(tl.int64)
    in_page = (h * P + j % P) * D
    k_old = tl.load(
        pool_ptr + (page_k * PAGE + in_page)[:, None] + d[None, :],
        mask=cached[:, None],
        other=0.0,
    )
    v_old = tl.load(
        pool_ptr + (page_v * PAGE + in_page)[:, None] + d[None, :],
        mask=cached[:, None],
        other=0.0,
    )

    writer = (split == 0) & (row_group == 0)
    tok = tl.arange(0, 8)
    tok_ok = tok < M
    write_ok = tok_ok & writer
    pos = past + tok
    w_page_k = tl.load(bt_ptr + pos // P, mask=write_ok, other=0).to(tl.int64)
    w_page_v = tl.load(bt_ptr + bt_stride_kv + pos // P, mask=write_ok, other=0).to(tl.int64)
    slot = (h * P + pos % P) * D

    r = row_group * R + tl.arange(0, R)  # row = token * G + query head within the KV group
    t = r // G
    row_ok = t < M
    new_row = j - past
    if FUSED_PREP:
        cos_q, sin_q = _rope_rows(cos_sin_ptr, positions_ptr, t, row_ok, APPLY_ROPE)
        cos_k, sin_k = _rope_rows(cos_sin_ptr, positions_ptr, new_row, new, APPLY_ROPE)
        cos_w, sin_w = _rope_rows(cos_sin_ptr, positions_ptr, tok, write_ok, APPLY_ROPE)

    if LAUNCH_WITH_PDL:
        # From here on the operand: the previous kernel's output. The combine
        # kernel may launch now and waits for this grid.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if EARLY_LOADS:
        # Every operand load of this program at once, right after the wait (with the fused
        # prep: the query rows, the key block's step K/V rows, the writer's step K/V rows;
        # masked rows load nothing): one dependent round trip instead of one per prep. The
        # arithmetic below is the same statements on the same values.
        e_q = _prep_rows_load(qkv_ptr, t * qkv_stride, (h * G + r % G) * q_stride, row_ok, R)
        e_k = _prep_rows_load(qkv_ptr, new_row * qkv_stride, tl.zeros([BLOCK], tl.int32) + k_col,
                              new, BLOCK)  # fmt: skip
        e_v = tl.load(
            qkv_ptr + new_row[:, None] * qkv_stride + v_col + d[None, :],
            mask=new[:, None],
            other=0.0,
        )
        e_wk = _prep_rows_load(
            qkv_ptr, tok * qkv_stride, tl.zeros([8], tl.int32) + k_col, write_ok, 8
        )
        e_wv = tl.load(
            qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
            mask=write_ok[:, None],
            other=0.0,
        )

    if writer:
        # The step's K/V into the paged cache: what applyBiasRopeUpdateKVCacheV2 stores.
        if EARLY_LOADS:
            wk0, wk1, wk2, wk3, wk4, wk5, wk6, wk7, wkx = e_wk
            k_new = _prep_rows_math(wk0, wk1, wk2, wk3, wk4, wk5, wk6, wk7, wkx, cos_w, sin_w, 1.0,
                                    prep_eps, 8, APPLY_ROPE)  # fmt: skip
        elif FUSED_PREP:
            k_new = _prep_rows(
                qkv_ptr,
                tok * qkv_stride,
                tl.zeros([8], tl.int32) + k_col,
                tok_ok,
                cos_w,
                sin_w,
                1.0,
                prep_eps,
                8,
                APPLY_ROPE,
            )
        else:
            k_new = tl.load(
                qkv_ptr + tok[:, None] * qkv_stride + k_col + d[None, :],
                mask=tok_ok[:, None],
                other=0.0,
            )
        if EARLY_LOADS:
            v_new = e_wv
        else:
            v_new = tl.load(
                qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
                mask=tok_ok[:, None],
                other=0.0,
            )
        tl.store(
            pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :],
            _to_cache_fp8(k_new, scale_bf16),
            mask=tok_ok[:, None],
        )
        tl.store(
            pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :],
            _to_cache_fp8(v_new, scale_bf16),
            mask=tok_ok[:, None],
        )

    q_head = h * G + r % G
    if EARLY_LOADS:
        qx0, qx1, qx2, qx3, qx4, qx5, qx6, qx7, qxx = e_q
        q = _prep_rows_math(qx0, qx1, qx2, qx3, qx4, qx5, qx6, qx7, qxx, cos_q, sin_q, q_scale, prep_eps, R,
                            APPLY_ROPE)  # fmt: skip
        q = tl.where(row_ok[:, None], q, 0.0)
    elif FUSED_PREP:
        q = _prep_rows(
            qkv_ptr,
            t * qkv_stride,
            q_head * q_stride,
            row_ok,
            cos_q,
            sin_q,
            q_scale,
            prep_eps,
            R,
            APPLY_ROPE,
        )
        q = tl.where(row_ok[:, None], q, 0.0)
    else:
        q = tl.load(
            qkv_ptr + t[:, None] * qkv_stride + q_head[:, None] * D + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    qk_scale = sm_scale_log2 * dequant
    if Q_FP8:
        q = _to_cache_fp8(q, scale_bf16).to(tl.bfloat16)
        qk_scale = qk_scale * dequant
    q_pos = past + t
    m_i = tl.full([R], -1.0e30, tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    # Whether this program's key block holds any of the step's own keys.
    has_new = base + b0 * BLOCK + BLOCK > past
    for b in range(b0, b1):  # at most once: one key block per program
        if EARLY_LOADS:
            k_new = tl.zeros([BLOCK, D], tl.bfloat16)
            if has_new:
                kx0, kx1, kx2, kx3, kx4, kx5, kx6, kx7, kxx = e_k
                k_new = _prep_rows_math(kx0, kx1, kx2, kx3, kx4, kx5, kx6, kx7, kxx, cos_k, sin_k, 1.0,
                                        prep_eps, BLOCK, APPLY_ROPE)  # fmt: skip
        elif FUSED_PREP:
            k_new = tl.zeros([BLOCK, D], tl.bfloat16)
            if has_new:
                k_new = _prep_rows(
                    qkv_ptr,
                    new_row * qkv_stride,
                    tl.zeros([BLOCK], tl.int32) + k_col,
                    new,
                    cos_k,
                    sin_k,
                    1.0,
                    prep_eps,
                    BLOCK,
                    APPLY_ROPE,
                )
        else:
            k_new = tl.load(
                qkv_ptr + new_row[:, None] * qkv_stride + k_col + d[None, :],
                mask=new[:, None],
                other=0.0,
            )
        if EARLY_LOADS:
            v_new = e_v
        else:
            v_new = tl.load(
                qkv_ptr + new_row[:, None] * qkv_stride + v_col + d[None, :],
                mask=new[:, None],
                other=0.0,
            )
        k = tl.where(new[:, None], _to_cache_fp8(k_new, scale_bf16), k_old)
        v = tl.where(new[:, None], _to_cache_fp8(v_new, scale_bf16), v_old)
        s = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * qk_scale
        keep = (j[None, :] <= q_pos[:, None]) & (j[None, :] >= lo)
        if WINDOW > 0:
            keep = keep & (j[None, :] > q_pos[:, None] - WINDOW)
        s = tl.where(keep, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        m_i = m_new
    # An empty split (b0 >= b1) stores l = 0, which the combine weighs as zero.
    part = (split * HKV + h) * (M * G) + r
    tl.store(part_o_ptr + part[:, None] * D + d[None, :], acc * dequant, mask=row_ok[:, None])
    tl.store(part_ml_ptr + part * 2, m_i, mask=row_ok)
    tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=row_ok)


@triton.jit
def _norm_gate_sum_of_squares(x):
    """``sum(x * x)`` of one 64-wide head in the built-in norm-gate kernel's add order.

    That kernel (4 warps, one element per thread) reduces with a butterfly
    across the 32 threads of a warp, thread-index bit 4 first, then joins the two warps
    holding the head: element ``32 w + 16 b4 + 8 b3 + 4 b2 + 2 b1 + b0`` is
    paired over ``b4``, ``b3``, ``b2``, ``b1``, ``b0``, then ``w``. Each size-2
    sum is one IEEE add, which commutes, so the result is that kernel's bits.
    """
    sq = tl.reshape(x * x, [2, 2, 2, 2, 2, 2])
    sq = tl.sum(sq, axis=1)  # b4
    sq = tl.sum(sq, axis=1)  # b3
    sq = tl.sum(sq, axis=1)  # b2
    sq = tl.sum(sq, axis=1)  # b1
    sq = tl.sum(sq, axis=1)  # b0
    return tl.sum(sq, axis=0)  # w


@triton.jit
def _swa_combine_kernel(
    part_o_ptr,
    part_ml_ptr,
    out_ptr,
    out_stride,
    gate_ptr,
    gate_token_stride,
    gate_head_stride,
    gate_eps,
    num_splits,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    FUSED_GATE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    REQS: tl.constexpr = 1,
    EARLY_LOADS: tl.constexpr = False,
):
    G: tl.constexpr = HQ // HKV
    row = tl.program_id(0)  # token * G + query head within the KV group
    h = tl.program_id(1)
    if REQS > 1:
        # Request ``program_id(2)``'s partials, output rows and gate rows.
        req = tl.program_id(2)
        part_o_ptr += req * num_splits * HKV * M * G * D
        part_ml_ptr += req * num_splits * HKV * M * G * 2
        out_ptr += req * M * out_stride
        if FUSED_GATE:
            gate_ptr += req * M * gate_token_stride
    if EARLY_LOADS:
        if FUSED_GATE:
            # Before the wait: the gate is the QKV projection's (or the prep's), complete
            # before this grid launched -- the split launches it only after its own wait,
            # which returns once that kernel has completed. Read at L2.
            g_early = tl.load(
                gate_ptr + (row // G) * gate_token_stride + (h * G + row % G) * gate_head_stride
                + tl.arange(0, D),
                cache_modifier=".cg",
            )  # fmt: skip
    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()
        if FUSED_GATE:
            # As the PDL norm-gate copy: the output projection may launch once
            # this grid has passed its wait.
            tl.extra.cuda.gdc_launch_dependents()
    sp = tl.arange(0, BLOCK_S)
    s_ok = sp < num_splits
    d = tl.arange(0, D)
    part = (sp * HKV + h) * (M * G) + row
    m_split = tl.load(part_ml_ptr + part * 2, mask=s_ok, other=-1.0e30)
    l_split = tl.load(part_ml_ptr + part * 2 + 1, mask=s_ok, other=0.0)
    if EARLY_LOADS:
        # The partial O with the (max, sum) words: one dependent round trip.
        o = tl.load(part_o_ptr + part[:, None] * D + d[None, :], mask=s_ok[:, None], other=0.0)
    m_max = tl.max(m_split, 0)
    w = tl.where(s_ok & (l_split > 0), tl.math.exp2(m_split - m_max), 0.0)
    den = tl.sum(w * l_split, 0)
    if not EARLY_LOADS:
        o = tl.load(part_o_ptr + part[:, None] * D + d[None, :], mask=s_ok[:, None], other=0.0)
    num = tl.sum(o * w[:, None], 0)
    t = row // G
    head = h * G + row % G
    attention = (num / den).to(tl.bfloat16)
    if FUSED_GATE:
        # The built-in _attention_norm_gate_kernel's statements on this head.
        x = attention.to(tl.float32)
        variance = _norm_gate_sum_of_squares(x) / D
        normed = (x * tl.rsqrt(variance + gate_eps)).to(tl.bfloat16)
        if EARLY_LOADS:
            g = g_early.to(tl.float32)
        else:
            g = tl.load(gate_ptr + t * gate_token_stride + head * gate_head_stride + d).to(
                tl.float32
            )
        sigmoid = tl.sigmoid(g).to(tl.bfloat16)
        result = normed.to(tl.float32) * sigmoid.to(tl.float32)
        tl.store(out_ptr + t * out_stride + head * D + d, result)
    else:
        tl.store(out_ptr + t * out_stride + head * D + d, attention)


@triton.jit
def _fence_acq_rel_gpu(x):
    return tl.inline_asm_elementwise(
        "fence.acq_rel.gpu; mov.u32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _rows_norm_gate_sum_of_squares(x, RM: tl.constexpr):
    """``_norm_gate_sum_of_squares`` of each row of ``[RM, 64]``, the same add tree per row."""
    sq = tl.reshape(x * x, [RM, 2, 2, 2, 2, 2, 2])
    sq = tl.sum(sq, axis=2)  # b4
    sq = tl.sum(sq, axis=2)  # b3
    sq = tl.sum(sq, axis=2)  # b2
    sq = tl.sum(sq, axis=2)  # b1
    sq = tl.sum(sq, axis=2)  # b0
    return tl.sum(sq, axis=1)  # w


@triton.jit
def _swa_one_launch_kernel(
    qkv_ptr,
    qkv_stride,
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    seq_len_ptr,
    scale_ptr,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    q_scale,
    part_o_ptr,
    part_ml_ptr,
    sm_scale_log2,
    out_ptr,
    out_stride,
    gate_ptr,
    gate_token_stride,
    gate_head_stride,
    gate_eps,
    cnt_ptr,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    KEYS: tl.constexpr,
    S: tl.constexpr,
    SP: tl.constexpr,
    RM: tl.constexpr,
    Q_FP8: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
):
    """The sliding-window block of several sequences in one launch (MUSESPARK_OPEN_SWA_ONE_LAUNCH).

    Grid (S, G, sequences). Program ``s`` of the (sequence, KV head) group owns keys ``base + s KEYS ..`` of the
    window for all 64 query rows of the head (8 tokens x 8 query heads): before the wait it reads only what the
    image's split kernel reads there (seq_lens, its page ids, its cached K/V ``j < past``, positions and RoPE
    rows); after it, the raw projection (prep with the image's statements; program 0 writes the step's K/V to
    the cache as the image does), S = Q K^T, one softmax over its KEYS keys, P V, and its partial. A group
    barrier through L2 (release add, acquire spin on a per-group counter) follows; then each program merges
    ``RM`` rows from the group's ``S`` partials in program order and applies the image's norm-gate statements.
    The last program to leave resets the group's counters to 0. The barrier needs the whole grid resident:
    the launcher takes it only for grids of at most one CTA per SM; the dependent launches only after every
    program passed its wait (all resident by then).

    Numerics (not the image's bits): P is rounded to BF16 against the KEYS-key maximum, and S partials are
    merged sequentially instead of 66 one-block partials in the combine's 128-lane tree.
    """
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = 8 * G
    PAGE: tl.constexpr = HKV * P * D
    s_id = tl.program_id(0)
    h = tl.program_id(1)
    req = tl.program_id(2)
    group = req * HKV + h
    qkv_ptr += req * M * qkv_stride
    bt_ptr += req * 2 * bt_stride_kv
    seq_len_ptr += req
    if APPLY_ROPE:
        positions_ptr += req * M
    out_ptr += req * M * out_stride
    gate_ptr += req * M * gate_token_stride
    part_o_ptr += group * S * R * D
    part_ml_ptr += group * S * R * 2
    d = tl.arange(0, D)
    q_stride = 2 * D
    k_col = 2 * HQ * D + h * D
    v_col = 2 * HQ * D + HKV * D + h * D
    if QKV_PERMUTED:
        q_stride = D
        k_col = HQ * D + h * D
        v_col = (HQ + HKV) * D + h * D

    L = tl.load(seq_len_ptr)
    past = L - M
    lo = tl.maximum(past - WINDOW + 1, 0)
    base = (lo // 32) * 32
    j = base + s_id * KEYS + tl.arange(0, KEYS)
    live = j < L
    cached = (j >= lo) & (j < past) & live
    new = (j >= past) & live
    scale = tl.load(scale_ptr)
    scale_bf16 = scale.to(tl.bfloat16)
    dequant = 1.0 / scale
    page_k = tl.load(bt_ptr + j // P, mask=cached, other=0).to(tl.int64)
    page_v = tl.load(bt_ptr + bt_stride_kv + j // P, mask=cached, other=0).to(tl.int64)
    in_page = (h * P + j % P) * D
    k_old = tl.load(
        pool_ptr + (page_k * PAGE + in_page)[:, None] + d[None, :], mask=cached[:, None], other=0.0
    )
    v_old = tl.load(
        pool_ptr + (page_v * PAGE + in_page)[:, None] + d[None, :], mask=cached[:, None], other=0.0
    )
    writer = s_id == 0
    tok = tl.arange(0, 8)
    tok_ok = tok < M
    write_ok = tok_ok & writer
    pos = past + tok
    w_page_k = tl.load(bt_ptr + pos // P, mask=write_ok, other=0).to(tl.int64)
    w_page_v = tl.load(bt_ptr + bt_stride_kv + pos // P, mask=write_ok, other=0).to(tl.int64)
    slot = (h * P + pos % P) * D
    r = tl.arange(0, R)
    t = r // G
    row_ok = t < M
    q_head = h * G + r % G
    new_row = j - past
    cos_q, sin_q = _rope_rows(cos_sin_ptr, positions_ptr, t, row_ok, APPLY_ROPE)
    cos_k, sin_k = _rope_rows(cos_sin_ptr, positions_ptr, new_row, new, APPLY_ROPE)
    cos_w, sin_w = _rope_rows(cos_sin_ptr, positions_ptr, tok, write_ok, APPLY_ROPE)
    rm = s_id * RM + tl.arange(0, RM)
    rm_ok = (rm < R) & ((rm // G) < M)
    t_m = rm // G
    head_m = h * G + rm % G

    if LAUNCH_WITH_PDL:
        # From here on the raw QKV projection (the gate is a view of it): the producer's output.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    g = tl.load(
        gate_ptr
        + t_m[:, None] * gate_token_stride
        + head_m[:, None] * gate_head_stride
        + d[None, :],
        mask=rm_ok[:, None],
        other=0.0,
    )
    if writer:
        k_w = _prep_rows(
            qkv_ptr,
            tok * qkv_stride,
            tl.zeros([8], tl.int32) + k_col,
            tok_ok,
            cos_w,
            sin_w,
            1.0,
            prep_eps,
            8,
            APPLY_ROPE,
        )
        v_w = tl.load(
            qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )
        tl.store(
            pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :],
            _to_cache_fp8(k_w, scale_bf16),
            mask=tok_ok[:, None],
        )
        tl.store(
            pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :],
            _to_cache_fp8(v_w, scale_bf16),
            mask=tok_ok[:, None],
        )
    q = _prep_rows(
        qkv_ptr,
        t * qkv_stride,
        q_head * q_stride,
        row_ok,
        cos_q,
        sin_q,
        q_scale,
        prep_eps,
        R,
        APPLY_ROPE,
    )
    q = tl.where(row_ok[:, None], q, 0.0)
    qk_scale = sm_scale_log2 * dequant
    if Q_FP8:
        q = _to_cache_fp8(q, scale_bf16).to(tl.bfloat16)
        qk_scale = qk_scale * dequant
    has_new = base + s_id * KEYS + KEYS > past
    k_new = tl.zeros([KEYS, D], tl.bfloat16)
    if has_new:
        k_new = _prep_rows(
            qkv_ptr,
            new_row * qkv_stride,
            tl.zeros([KEYS], tl.int32) + k_col,
            new,
            cos_k,
            sin_k,
            1.0,
            prep_eps,
            KEYS,
            APPLY_ROPE,
        )
    v_new = tl.load(
        qkv_ptr + new_row[:, None] * qkv_stride + v_col + d[None, :], mask=new[:, None], other=0.0
    )
    k = tl.where(new[:, None], _to_cache_fp8(k_new, scale_bf16), k_old)
    v = tl.where(new[:, None], _to_cache_fp8(v_new, scale_bf16), v_old)
    sc = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * qk_scale
    q_pos = past + t
    keep = (
        (j[None, :] <= q_pos[:, None]) & (j[None, :] >= lo) & (j[None, :] > q_pos[:, None] - WINDOW)
    )
    sc = tl.where(keep, sc, -float("inf"))
    m_i = tl.maximum(tl.full([R], -1.0e30, tl.float32), tl.max(sc, 1))
    pr = tl.math.exp2(sc - m_i[:, None])
    l_i = tl.sum(pr, 1)
    acc = tl.dot(pr.to(tl.bfloat16), v.to(tl.bfloat16))
    tl.store(part_o_ptr + (s_id * R + r)[:, None] * D + d[None, :], acc * dequant)
    tl.store(part_ml_ptr + (s_id * R + r) * 2, m_i)
    tl.store(part_ml_ptr + (s_id * R + r) * 2 + 1, l_i)

    # Group barrier: every thread's partial stores, then one release add per program; acquire spin.
    _fence_acq_rel_gpu(tl.zeros([R], tl.int32))
    tl.debug_barrier()
    tl.atomic_add(cnt_ptr + group * 2, 1, sem="release", scope="gpu")
    arrived = tl.atomic_add(cnt_ptr + group * 2, 0, sem="acquire", scope="gpu")
    while arrived < S:
        arrived = tl.atomic_add(cnt_ptr + group * 2, 0, sem="acquire", scope="gpu")
    tl.debug_barrier()

    sp = tl.arange(0, SP)
    s_ok = sp < S
    pidx = sp[:, None] * R + rm[None, :]
    mm = tl.load(
        part_ml_ptr + pidx * 2,
        mask=s_ok[:, None] & rm_ok[None, :],
        other=-1.0e30,
        cache_modifier=".cg",
    )
    ll = tl.load(
        part_ml_ptr + pidx * 2 + 1,
        mask=s_ok[:, None] & rm_ok[None, :],
        other=0.0,
        cache_modifier=".cg",
    )
    m_max = tl.max(mm, 0)
    w = tl.where(s_ok[:, None] & (ll > 0), tl.math.exp2(mm - m_max[None, :]), 0.0)
    den = tl.sum(w * ll, 0)
    o = tl.load(
        part_o_ptr + pidx[:, :, None] * D + d[None, None, :],
        mask=(s_ok[:, None] & rm_ok[None, :])[:, :, None],
        other=0.0,
        cache_modifier=".cg",
    )
    num = tl.sum(o * w[:, :, None], 0)
    attention = (num / den[:, None]).to(tl.bfloat16)
    x = attention.to(tl.float32)
    variance = _rows_norm_gate_sum_of_squares(x, RM) / D
    normed = (x * tl.rsqrt(variance + gate_eps)[:, None]).to(tl.bfloat16)
    sigmoid = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
    result = normed.to(tl.float32) * sigmoid.to(tl.float32)
    tl.store(
        out_ptr + t_m[:, None] * out_stride + head_m[:, None] * D + d[None, :],
        result,
        mask=rm_ok[:, None],
    )
    left = tl.atomic_add(cnt_ptr + group * 2 + 1, 1, sem="acq_rel", scope="gpu")
    if left == S - 1:
        tl.atomic_xchg(cnt_ptr + group * 2, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(cnt_ptr + group * 2 + 1, 0, sem="relaxed", scope="gpu")


@triton.jit
def _swa_one2_kernel(
    qkv_ptr,
    qkv_stride,
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    seq_len_ptr,
    scale_ptr,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    q_scale,
    part_o_ptr,
    part_ml_ptr,
    sm_scale_log2,
    out_ptr,
    out_stride,
    gate_ptr,
    gate_token_stride,
    gate_head_stride,
    gate_eps,
    cnt_ptr,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    KEYS: tl.constexpr,
    S: tl.constexpr,
    SP: tl.constexpr,
    RM: tl.constexpr,
    Q_FP8: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    ABL: tl.constexpr = 0,  # codespell:ignore
    NM: tl.constexpr = 4,
):
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = 8 * G  # 64 query rows of one KV head: 8 token slots x 8 query heads
    PAGE: tl.constexpr = HKV * P * D
    s_id = tl.program_id(0)
    h = tl.program_id(1)
    req = tl.program_id(2)
    group = req * HKV + h
    qkv_ptr += req * M * qkv_stride
    bt_ptr += req * 2 * bt_stride_kv
    seq_len_ptr += req
    if APPLY_ROPE:
        positions_ptr += req * M
    out_ptr += req * M * out_stride
    gate_ptr += req * M * gate_token_stride
    part_o_ptr += group * S * R * D
    part_ml_ptr += group * S * R * 2
    d = tl.arange(0, D)
    q_stride = 2 * D
    k_col = 2 * HQ * D + h * D
    v_col = 2 * HQ * D + HKV * D + h * D
    if QKV_PERMUTED:
        q_stride = D
        k_col = HQ * D + h * D
        v_col = (HQ + HKV) * D + h * D

    # ---- before the wait: graph inputs, cached K/V (j < past), RoPE rows, the gate rows this program merges
    L = tl.load(seq_len_ptr)
    past = L - M
    lo = tl.maximum(past - WINDOW + 1, 0)
    base = (lo // 32) * 32
    j = base + s_id * KEYS + tl.arange(0, KEYS)
    live = j < L
    cached = (j >= lo) & (j < past) & live
    new = (j >= past) & live
    scale = tl.load(scale_ptr)
    scale_bf16 = scale.to(tl.bfloat16)
    dequant = 1.0 / scale
    page_k = tl.load(bt_ptr + j // P, mask=cached, other=0).to(tl.int64)
    page_v = tl.load(bt_ptr + bt_stride_kv + j // P, mask=cached, other=0).to(tl.int64)
    in_page = (h * P + j % P) * D
    k_old = tl.load(
        pool_ptr + (page_k * PAGE + in_page)[:, None] + d[None, :], mask=cached[:, None], other=0.0
    )
    v_old = tl.load(
        pool_ptr + (page_v * PAGE + in_page)[:, None] + d[None, :], mask=cached[:, None], other=0.0
    )
    holds_new = base + s_id * KEYS + KEYS > past
    tok = tl.arange(0, 16)
    tok_ok = tok < M
    write_ok = tok_ok & holds_new
    pos = past + tok
    w_page_k = tl.load(bt_ptr + pos // P, mask=write_ok, other=0).to(tl.int64)
    w_page_v = tl.load(bt_ptr + bt_stride_kv + pos // P, mask=write_ok, other=0).to(tl.int64)
    slot = (h * P + pos % P) * D
    r = tl.arange(0, R)
    t = r // G
    row_ok = t < M
    q_head = h * G + r % G
    new_row = j - past
    cos_q, sin_q = _rope_rows(cos_sin_ptr, positions_ptr, t, row_ok, APPLY_ROPE)
    cos_w, sin_w = _rope_rows(cos_sin_ptr, positions_ptr, tok, write_ok, APPLY_ROPE)

    if LAUNCH_WITH_PDL:
        # From here on the QKV projection (raw q/k/v and the gate, a strided view of it): the producer's output.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    k16 = tl.zeros([16, D], tl.bfloat16)
    v16 = tl.zeros([16, D], tl.bfloat16)
    if holds_new:
        k_w = _prep_rows(
            qkv_ptr,
            tok * qkv_stride,
            tl.zeros([16], tl.int32) + k_col,
            tok_ok,
            cos_w,
            sin_w,
            1.0,
            prep_eps,
            16,
            APPLY_ROPE,
        )
        v_w = tl.load(
            qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )
        k8 = _to_cache_fp8(k_w, scale_bf16)
        v8 = _to_cache_fp8(v_w, scale_bf16)
        tl.store(
            pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :], k8, mask=tok_ok[:, None]
        )
        tl.store(
            pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :], v8, mask=tok_ok[:, None]
        )
        k16 = tl.where(tok_ok[:, None], k8.to(tl.bfloat16), 0.0)
        v16 = tl.where(tok_ok[:, None], v8.to(tl.bfloat16), 0.0)

    if ABL >= 2:  # ablation: raw q, no prep  # codespell:ignore
        q = tl.load(
            qkv_ptr + t[:, None] * qkv_stride + (q_head * q_stride)[:, None] + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    else:
        q = _prep_rows(
            qkv_ptr,
            t * qkv_stride,
            q_head * q_stride,
            row_ok,
            cos_q,
            sin_q,
            q_scale,
            prep_eps,
            R,
            APPLY_ROPE,
        )
    q = tl.where(row_ok[:, None], q, 0.0)
    qk_scale = sm_scale_log2 * dequant
    if Q_FP8:
        q = _to_cache_fp8(q, scale_bf16).to(tl.bfloat16)
        qk_scale = qk_scale * dequant
    k = k_old.to(tl.bfloat16)
    v = v_old.to(tl.bfloat16)
    if holds_new:
        onehot = ((new_row[:, None] == tok[None, :]) & new[:, None]).to(tl.bfloat16)  # [KEYS, 16]
        k_ins = tl.dot(onehot, k16)
        v_ins = tl.dot(onehot, v16)
        k = tl.where(new[:, None], k_ins.to(tl.bfloat16), k)
        v = tl.where(new[:, None], v_ins.to(tl.bfloat16), v)
    if ABL >= 3:  # ablation: no MMA / softmax work  # codespell:ignore
        sc = (
            tl.zeros([R, KEYS], tl.float32)
            + tl.sum(k.to(tl.float32), 1)[None, :] * 0.0
            + tl.sum(q.to(tl.float32), 1)[:, None] * 0.0
        )
    else:
        sc = tl.dot(q, tl.trans(k)) * qk_scale
    q_pos = past + t
    keep = (
        (j[None, :] <= q_pos[:, None]) & (j[None, :] >= lo) & (j[None, :] > q_pos[:, None] - WINDOW)
    )
    sc = tl.where(keep, sc, -float("inf"))
    m_i = tl.maximum(tl.full([R], -1.0e30, tl.float32), tl.max(sc, 1))
    p = tl.math.exp2(sc - m_i[:, None])
    l_i = tl.sum(p, 1)
    if ABL >= 3:  # codespell:ignore
        acc = (
            tl.zeros([R, D], tl.float32)
            + tl.sum(v.to(tl.float32), 0)[None, :] * 0.0
            + l_i[:, None] * 0.0
        )
    else:
        acc = tl.dot(p.to(tl.bfloat16), v)
    tl.store(part_o_ptr + (s_id * R + r)[:, None] * D + d[None, :], acc * dequant)
    tl.store(part_ml_ptr + (s_id * R + r) * 2, m_i)
    tl.store(part_ml_ptr + (s_id * R + r) * 2 + 1, l_i)

    if ABL >= 1:  # ablation: partial only, no barrier / merge / norm-gate  # codespell:ignore
        return
    # ---- arrive; the last NM arrivals of the group each merge 64 / NM rows once all S partials are stored
    _fence_acq_rel_gpu(tl.zeros([R], tl.int32))
    tl.debug_barrier()
    arrived = tl.atomic_add(cnt_ptr + group * 2, 1, sem="acq_rel", scope="gpu")
    if arrived >= S - NM:
        RM2: tl.constexpr = R // NM
        rm = (arrived - (S - NM)) * RM2 + tl.arange(0, RM2)
        rm_ok = (rm < R) & ((rm // G) < M)
        t_m = rm // G
        head_m = h * G + rm % G
        cur = tl.atomic_add(cnt_ptr + group * 2, 0, sem="acquire", scope="gpu")
        while cur < S:
            cur = tl.atomic_add(cnt_ptr + group * 2, 0, sem="acquire", scope="gpu")
        tl.debug_barrier()
        g = tl.load(
            gate_ptr
            + t_m[:, None] * gate_token_stride
            + head_m[:, None] * gate_head_stride
            + d[None, :],
            mask=rm_ok[:, None],
            other=0.0,
        )
        sp = tl.arange(0, SP)
        s_ok = sp < S
        pidx = sp[:, None] * R + rm[None, :]  # [SP, RM2]
        mm = tl.load(
            part_ml_ptr + pidx * 2,
            mask=s_ok[:, None] & rm_ok[None, :],
            other=-1.0e30,
            cache_modifier=".cg",
        )
        ll = tl.load(
            part_ml_ptr + pidx * 2 + 1,
            mask=s_ok[:, None] & rm_ok[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        m_max = tl.max(mm, 0)
        w = tl.where(s_ok[:, None] & (ll > 0), tl.math.exp2(mm - m_max[None, :]), 0.0)
        den = tl.sum(w * ll, 0)
        o = tl.load(
            part_o_ptr + pidx[:, :, None] * D + d[None, None, :],
            mask=(s_ok[:, None] & rm_ok[None, :])[:, :, None],
            other=0.0,
            cache_modifier=".cg",
        )
        num = tl.sum(o * w[:, :, None], 0)
        attention = (num / den[:, None]).to(tl.bfloat16)
        x = attention.to(tl.float32)
        variance = _rows_norm_gate_sum_of_squares(x, RM2) / D
        normed = (x * tl.rsqrt(variance + gate_eps)[:, None]).to(tl.bfloat16)
        sig = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        res = normed.to(tl.float32) * sig.to(tl.float32)
        tl.store(
            out_ptr + t_m[:, None] * out_stride + head_m[:, None] * D + d[None, :],
            res.to(tl.bfloat16),
            mask=rm_ok[:, None],
        )
        left = tl.atomic_add(cnt_ptr + group * 2 + 1, 1, sem="acq_rel", scope="gpu")
        if left == NM - 1:
            tl.atomic_xchg(cnt_ptr + group * 2, 0, sem="relaxed", scope="gpu")
            tl.atomic_xchg(cnt_ptr + group * 2 + 1, 0, sem="relaxed", scope="gpu")


_ONE2_COUNTERS = {}


def _one2_counters(device: torch.device) -> Optional[torch.Tensor]:
    """The device's zeroed ``_swa_one2_kernel`` counters (each launch's mergers reset theirs), created on first use;
    ``None`` if it does not exist yet and a capture is running (never allocate inside a captured graph)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ONE2_COUNTERS.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = _ONE2_COUNTERS[index] = torch.zeros(4096, dtype=torch.int32, device=device)
    return buf


_ONE_LAUNCH_COUNTERS = {}


def _one_launch_counters(device: torch.device) -> Optional[torch.Tensor]:
    """The device's zeroed group-counter buffer (each launch's last programs reset theirs), created on first use;
    ``None`` if it does not exist yet and a capture is running (never allocate inside a captured graph)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ONE_LAUNCH_COUNTERS.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = _ONE_LAUNCH_COUNTERS[index] = torch.zeros(4096, dtype=torch.int32, device=device)
    return buf


def _one_launch_programs(window: int, rows: int) -> int:
    return triton.cdiv(max_blocks(window, rows) * BLOCK_N, _ONE_LAUNCH_KEYS)


def max_blocks(window: int, rows: int) -> int:
    """The most 32-key blocks a ``window``-key step of ``rows`` rows can attend."""
    return triton.cdiv(window + rows - 2, BLOCK_N) + 1


def gate_head_stride(gate: torch.Tensor) -> int:
    """The stride between heads of ``gate`` as the built-in norm-gate launch computes it."""
    return gate.stride(1) if gate.ndim == 3 else HEAD_DIM


#: Early loads for the one-request block (off by default; read once, when this module is
#: imported, on every rank alike): with ``MUSESPARK_OPEN_SWA_BLOCK_SINGLE_EARLY_LOADS=1``
#: ``swa_block_attention`` (decode steps of one sequence) builds its split kernel with
#: ``EARLY_LOADS`` -- with the fused prep, every projection load the program makes after its
#: wait is issued at once (the query rows, the key block's step K/V rows and, in program
#: (0, h, 0), the step's K/V rows it writes to the cache) before any prep arithmetic: one
#: dependent round trip, not one per prep -- and its combine with ``EARLY_LOADS``: the partial O
#: is loaded with the (max, sum) words and, with the gate, the gate head before its wait (the
#: projection that wrote it completed before the split, which launches the combine, passed its
#: own wait). The same statements on the same values: the same bits. Ported from a partner team's GB300
#: overlay (its single-request SWA early loads).
SINGLE_EARLY_LOADS_ENV = "MUSESPARK_OPEN_SWA_BLOCK_SINGLE_EARLY_LOADS"
SINGLE_EARLY_LOADS = os.environ.get(SINGLE_EARLY_LOADS_ENV, "0").strip() == "1"


class SwaBlockAttention(OpWrapper):
    """A sliding-window layer's decode attention block, with fewer launches, the same bits.

    With ``M`` rows (positions ``L - M .. L - 1``, ``L = seq_lens[0]``), ``H``
    query and ``G = H / 8`` KV heads of width 64:

    * ``fused_prep=False``: ``qkv`` is ``preattn_prep``'s fused operand
      ``[M, (H + 2G) * 64]`` and the result is ``paged_decode_attention``'s.
    * ``fused_prep=True``: ``qkv`` is the raw QKV projection
      ``[M, 2 (H + G) * 64]`` (checkpoint order, or ``qkv_permuted``), and the
      result is ``paged_decode_attention(preattn_prep(qkv, ...)[0], ...)``
      with ``cos_sin``, ``position_ids``, ``prep_eps``, ``q_scale`` as
      ``preattn_prep`` takes them (``cos_sin=None``: NoPE).
    * ``gate`` (``[M, H * 64]`` or a ``[M, H, 64]`` view, unit last stride):
      the result is additionally the built-in output norm-gate,
      ``bf16(rmsnorm(head, gate_eps)) * bf16(sigmoid(gate head))`` per head.

    The step's K/V are written into the paged FP8 cache in place, as
    ``paged_decode_attention`` writes them. Returns a fresh ``[M, H * 64]``
    BF16 tensor. Batch 1, one sequence.

    Fusion boundary: the QKV projection before, the output projection after.

    ``enable_pdl``: both kernels launch with programmatic dependent launch. The
    split kernel reads its graph inputs and the cached K/V before
    ``griddepcontrol.wait`` and the operand after it, then lets the combine
    launch; the combine waits and, with ``gate``, lets its dependent launch.
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: seq_lens[0], the sequence's K and V page ids, the
    positions (with fused_prep and RoPE), all on the device and read before
    griddepcontrol.wait; the layer's pool view; the FP8 KV scale. Call site:
    the target's sliding-window attention layers on decode steps of one
    sequence and at most 8 rows, under the swa_block fast path. Grids: split
    (num_splits, G, M*8/32), combine (M*8, G).

    Gated by its own tests, bit for bit against the chain it replaces
    (preattn_prep -> paged_decode_attention -> the built-in norm-gate kernel):
    KV cache bytes, attention output and gated output, at 1..8 rows across the
    window and page boundaries, eagerly and through CUDA-graph replays at
    changing contexts, behind a PDL predecessor that writes the operand late
    (the negative control); the PTX audit lists every global load before the
    wait and traces each to the seq_lens, block-table, pool, positions,
    cos/sin or scale parameter.

    Loud preconditions (ValueError): those of paged_decode_attention and, with
    fused_prep, of preattn_prep; a sliding window (window > 0); num_splits >=
    the window's largest block count; with gate, a BF16 [M, H*64] or
    [M, H, 64] gate of unit last stride.

    Not certified: full (window 0) attention, more than one sequence, head
    width other than 64, a query/KV head ratio other than 8.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        rows = qkv.shape[0]
        page = kv_pool.shape[2] if kv_pool.dim() == 4 else 0
        width = (2 if fused_prep else 1) * (num_q_heads + num_kv_heads) * HEAD_DIM
        if not fused_prep:
            width += num_kv_heads * HEAD_DIM
        if (
            qkv.dtype != torch.bfloat16
            or qkv.dim() != 2
            or qkv.stride(-1) != 1
            or qkv.shape[1] != width
            or num_q_heads != Q_PER_KV * num_kv_heads
            or not 1 <= rows <= MAX_ROWS
            or kv_pool.dtype != torch.float8_e4m3fn
            or kv_pool.dim() != 4
            or tuple(kv_pool.shape[1:]) != (num_kv_heads, page, HEAD_DIM)
            or not kv_pool.is_contiguous()
            or page & (page - 1) != 0
            or block_tables.dtype != torch.int32
            or block_tables.dim() != 2
            or block_tables.shape[0] != 2
            or block_tables.stride(-1) != 1
            or seq_lens.dtype != torch.int32
            or kv_scale_orig_quant.dtype != torch.float32
            or window <= 0
            or num_splits < max_blocks(window, rows)
        ):
            raise ValueError(
                "swa_block takes BF16 qkv [1..8, "
                + ("2 (H + G) * 64" if fused_prep else "(H + 2G) * 64")
                + "] with H = 8 G, an FP8 E4M3 pool [pages, G, P, 64] (P a power of two), an int32 "
                "[2, pages] block table, int32 seq_lens, an fp32 scale, a sliding window and at least "
                f"one split per key block; got qkv {qkv.dtype} {tuple(qkv.shape)}, H={num_q_heads} "
                f"G={num_kv_heads}, pool {kv_pool.dtype} {tuple(kv_pool.shape)}, table "
                f"{block_tables.dtype} {tuple(block_tables.shape)}, seq_lens {seq_lens.dtype}, scale "
                f"{kv_scale_orig_quant.dtype}, window {window}, splits {num_splits} (need "
                f"{max_blocks(window, rows) if window > 0 else 'a window'})"
            )
        rope = fused_prep and cos_sin is not None
        positions = None
        if rope:
            positions = position_ids.reshape(-1)
            if (
                positions.numel() != rows
                or cos_sin.dtype != torch.float32
                or cos_sin.dim() != 3
                or tuple(cos_sin.shape[1:]) != (2, HEAD_DIM // 2)
                or not cos_sin.is_contiguous()
            ):
                raise ValueError(
                    f"swa_block RoPE needs one position per row and a contiguous fp32 "
                    f"[max_positions, 2, {HEAD_DIM // 2}] table, got {positions.numel()} positions "
                    f"for {rows} rows and a {cos_sin.dtype} {tuple(cos_sin.shape)} table"
                )
        if gate is not None and (
            gate.dtype != torch.bfloat16
            or gate.ndim not in (2, 3)
            or gate.stride(-1) != 1
            or gate.shape[0] != rows
            or gate.numel() != rows * num_q_heads * HEAD_DIM
            or (gate.ndim == 3 and gate.shape[-1] != HEAD_DIM)
        ):
            raise ValueError(
                f"swa_block's gate must be BF16 [rows, H * {HEAD_DIM}] or [rows, H, {HEAD_DIM}] "
                f"with unit last stride, got {gate.dtype} {tuple(gate.shape)}"
            )
        if _SWA_CL8 == "all" and _cl8_eligible(
            qkv,
            kv_pool,
            num_q_heads,
            num_kv_heads,
            window,
            rows,
            q_fp8,
            fused_prep,
            gate,
            cos_sin,
            position_ids,
            4,
        ):
            fn = _cl8_function(qkv.device, rope and positions.dtype == torch.int64, 4)
            if fn is not None:
                out = torch.empty(
                    (rows, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                return _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables.unsqueeze(0) if block_tables.dim() == 2 else block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl and _CL8_PDL,
                    rope,
                )
        if (
            _CL8_TEP8_FAST_ONE_REQUEST
            and int(seq_lens.numel()) == 1
            and _cl8_eligible(
                qkv, kv_pool, num_q_heads, num_kv_heads, window, rows, q_fp8, fused_prep, gate, cos_sin,
                position_ids, 2,
            )
        ):
            # t48 port (VR 3169f7f65e): TEP8 one-request step on swa_cl8f RS 2, order-only vs the split / combine below.
            pos64 = rope and positions.dtype == torch.int64
            _cl8x_companions(qkv.device, pos64, 2)
            fn = _cl8x_function(qkv.device, pos64, 2, fast_rs=CL8_TEP8_ONE_REQUEST_RS)
            if fn is not None:
                if (1, "one-request", CL8_TEP8_ONE_REQUEST_RS) not in _CL8X_LOGGED:
                    _CL8X_LOGGED.add((1, "one-request", CL8_TEP8_ONE_REQUEST_RS))
                    _cl8_log(
                        "[musespark_open] swa_block CL8 (TEP8, t48 exact port): decode steps of 1 request run swa_cl8f "
                        f"(RS {CL8_TEP8_ONE_REQUEST_RS}: grid 8 x {2 * CL8_TEP8_ONE_REQUEST_RS} x 1)"
                    )
                out = torch.empty((rows, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
                return _cl8_launch(
                    fn, qkv, kv_pool, block_tables.unsqueeze(0) if block_tables.dim() == 2 else block_tables,
                    seq_lens, kv_scale_orig_quant, cos_sin, positions, prep_eps, q_scale, gate, gate_eps, out,
                    qkv_permuted, enable_pdl and _CL8_PDL, rope, rs=CL8_TEP8_ONE_REQUEST_RS,
                )
        out = torch.empty((rows, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        group_rows = rows * Q_PER_KV
        part_o = torch.empty(
            (num_splits * num_kv_heads * group_rows, HEAD_DIM),
            dtype=torch.float32,
            device=qkv.device,
        )
        part_ml = torch.empty(
            (num_splits * num_kv_heads * group_rows, 2), dtype=torch.float32, device=qkv.device
        )
        early = SINGLE_EARLY_LOADS
        if early:
            from tensorrt_llm.logger import logger

            logger.info_once(
                f"[musespark_open] swa_block: {SINGLE_EARLY_LOADS_ENV}=1: early loads on the "
                f"one-request block (split: one round trip for its projection loads"
                f"{'' if fused_prep else ' -- off without the fused prep'}; combine: O with the "
                f"(max, sum) words{', the gate before its wait' if gate is not None else ''})",
                key="musespark_open.swa_block.single_early_loads",
            )
        split_grid = (num_splits, num_kv_heads, triton.cdiv(group_rows, ROWS_PER_PROGRAM))
        _swa_split_kernel[split_grid](
            qkv,
            qkv.stride(0),
            kv_pool,
            block_tables,
            block_tables.stride(0),
            seq_lens,
            kv_scale_orig_quant,
            cos_sin if rope else kv_scale_orig_quant,
            positions if rope else seq_lens,
            prep_eps,
            q_scale,
            part_o,
            part_ml,
            math.log2(math.e) / math.sqrt(HEAD_DIM),
            num_splits,
            M=rows,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            D=HEAD_DIM,
            P=page,
            WINDOW=window,
            BLOCK=BLOCK_N,
            R=ROWS_PER_PROGRAM,
            Q_FP8=q_fp8,
            FUSED_PREP=fused_prep,
            QKV_PERMUTED=qkv_permuted,
            APPLY_ROPE=rope,
            LAUNCH_WITH_PDL=enable_pdl,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
            launch_pdl=enable_pdl,
            **_split_maxnreg(math.prod(split_grid), qkv.device),
            # Passed only when on: the default launch is the kernel as before. The split's
            # early loads are the fused prep's operands, so they need it.
            **({"EARLY_LOADS": True} if early and fused_prep else {}),
        )
        _swa_combine_kernel[(group_rows, num_kv_heads)](
            part_o,
            part_ml,
            out,
            out.stride(0),
            out if gate is None else gate,
            0 if gate is None else gate.stride(0),
            0 if gate is None else gate_head_stride(gate),
            gate_eps,
            num_splits,
            M=rows,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            D=HEAD_DIM,
            BLOCK_S=triton.next_power_of_2(num_splits),
            FUSED_GATE=gate is not None,
            LAUNCH_WITH_PDL=enable_pdl,
            num_warps=4,
            launch_pdl=enable_pdl,
            **({"EARLY_LOADS": True} if early else {}),
        )
        return out

    def reference(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """The three references in sequence: ``preattn_prep``'s (with ``fused_prep``), then
        ``paged_decode_attention``'s (which writes the step's rows into ``kv_pool``), then the
        norm-gate in float64 between its BF16 rounding points (with ``gate``).

        ``num_splits`` and ``enable_pdl`` change how the op is cut and launched, not what it
        computes, and are ignored here.
        """
        if fused_prep:
            rope = cos_sin is not None
            qkv, _ = _preattn_prep.reference(
                qkv,
                cos_sin,
                position_ids if rope else None,
                num_q_heads,
                num_kv_heads,
                prep_eps,
                q_scale,
                qkv_permuted,
            )
        out = _paged_decode_attention.reference(
            qkv,
            kv_pool,
            block_tables,
            seq_lens,
            kv_scale_orig_quant,
            num_q_heads,
            num_kv_heads,
            window,
            num_splits,
            q_fp8,
        )
        if gate is None:
            return out
        rows = out.shape[0]
        x = out.reshape(rows, num_q_heads, HEAD_DIM).double()
        normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + gate_eps)).to(torch.bfloat16)
        g = gate.reshape(rows, num_q_heads, HEAD_DIM).double()
        sigmoid = torch.sigmoid(g).to(torch.bfloat16)
        gated = (normed.double() * sigmoid.double()).to(torch.bfloat16)
        return gated.reshape(rows, num_q_heads * HEAD_DIM)

    def is_valid(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
    ) -> None:
        """What the kernels take and answer wrongly with no error: those of
        ``paged_decode_attention`` (a context shorter than the step, a block table too short, page
        ids outside the pool) and, with RoPE, a position outside the table."""
        rows = qkv.shape[0]
        length = int(seq_lens[0])
        page = kv_pool.shape[2]
        if length < rows:
            raise ValueError(f"seq_lens[0] = {length} is shorter than the step's {rows} rows")
        pages = (length + page - 1) // page
        if block_tables.shape[1] < pages:
            raise ValueError(
                f"a [2, {block_tables.shape[1]}] block table cannot address {length} keys "
                f"of {page}-token pages"
            )
        lo = max(length - rows - window + 1, 0) if window > 0 else 0
        used = block_tables[:, lo // page : pages]
        if used.numel() and (int(used.min()) < 0 or int(used.max()) >= kv_pool.shape[0]):
            raise ValueError(
                f"page ids [{int(used.min())}, {int(used.max())}] outside the {kv_pool.shape[0]}-page pool"
            )
        if fused_prep and cos_sin is not None and position_ids is not None and position_ids.numel():
            low, high = int(position_ids.min()), int(position_ids.max())
            if low < 0 or high >= cos_sin.shape[0]:
                raise ValueError(
                    f"positions [{low}, {high}] outside the RoPE table of {cos_sin.shape[0]}"
                )


swa_block_attention = SwaBlockAttention()


#: Sequences one multi-request call takes: a TP4 decode step of up to four requests.
MULTI_MAX_REQUESTS = 4


def multi_max_requests(num_kv_heads: int) -> int:
    """The most sequences ``swa_block_multi_attention`` takes on a layer of ``num_kv_heads`` KV heads per rank:
    ``MULTI_MAX_REQUESTS``; at 2 KV heads (TEP8) ONE2's 8, ``MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS`` above it, and
    ``MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS`` above that."""
    top = _cl4_floor(num_kv_heads)
    if num_kv_heads == 2 and _CL4_TEP8_MAX_REQUESTS > top:
        top = _CL4_TEP8_MAX_REQUESTS
    return top


def wide_step(num_kv_heads: int, reqs: int) -> bool:
    """A step of ``reqs`` requests on a ``num_kv_heads`` layer that only CL8 above 8 requests
    (MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS) or CL4 (MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS) serve: 2 KV heads,
    9..``multi_max_requests(2)`` requests. Both run only with the output norm-gate fused (up to 31 x 8 rows)."""
    return num_kv_heads == 2 and _CL8_TEP8_BASE_MAX_REQUESTS < reqs <= multi_max_requests(2)


class SwaBlockMultiAttention(OpWrapper):
    """``swa_block_attention`` of a decode step of several sequences, in the same two launches.

    ``qkv`` holds ``B = seq_lens.numel()`` sequences of ``M = rows / B`` rows each,
    request-major (rows ``b M .. b M + M - 1`` are sequence ``b``'s, at positions
    ``seq_lens[b] - M .. seq_lens[b] - 1``); ``block_tables`` is ``[B, 2, pages]`` (each
    sequence's K and V page ids, the TRT-LLM table's layout); ``position_ids`` and ``gate``
    are per row in the same order. Row block ``b`` of the result, and every cache byte the
    call writes for sequence ``b``, is what ``swa_block_attention`` computes for that
    sequence alone, bit for bit: each program is a one-sequence program of the same kernel
    on its sequence's rows, length, page ids, positions and partials (the kernels' ``REQS``
    axis; ``REQS = 1`` is the one-sequence build, unchanged).

    Fusion boundary, PDL and pre-wait loads: as ``swa_block_attention``.
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: seq_lens[0..B), each sequence's K and V page ids, the
    positions (with fused_prep and RoPE), all on the device and read before
    griddepcontrol.wait; the layer's pool view; the FP8 KV scale. Call site:
    the target's sliding-window attention layers on TP4 decode steps of 2..4
    sequences of equal row count (each request's spec-decoding verify), under
    the wide_swa_block fast path. Grids: split (num_splits, G, B*ceil(M*8/32)),
    combine (M*8, G, B).

    Gated by its own tests, bit for bit against swa_block_attention of each
    sequence alone (cache bytes and output), eagerly and through CUDA-graph
    replays at changing contexts.

    Loud preconditions (ValueError): those of swa_block_attention per sequence;
    2..4 sequences, rows a multiple of their number, at most 8 rows each; an
    int32 [B, 2, pages] block table whose sequence stride is two rows;
    contiguous seq_lens and positions.

    Not certified: sequences of different row counts, more than 4 sequences.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        total = qkv.shape[0]
        reqs = seq_lens.numel()
        rows = total // reqs if reqs else 0
        page = kv_pool.shape[2] if kv_pool.dim() == 4 else 0
        width = (2 if fused_prep else 1) * (num_q_heads + num_kv_heads) * HEAD_DIM
        if not fused_prep:
            width += num_kv_heads * HEAD_DIM
        if (
            # ONE2 lifts the cap to 8 at TEP8 (2 KV heads), as kernels/swa_block/attention.py's caller does, and
            # MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS above it; 4 KV heads keep 2..4.
            not 2 <= reqs <= multi_max_requests(num_kv_heads)
            or rows * reqs != total
            or not 1 <= rows <= MAX_ROWS
            or qkv.dtype != torch.bfloat16
            or qkv.dim() != 2
            or qkv.stride(-1) != 1
            or qkv.shape[1] != width
            or num_q_heads != Q_PER_KV * num_kv_heads
            or kv_pool.dtype != torch.float8_e4m3fn
            or kv_pool.dim() != 4
            or tuple(kv_pool.shape[1:]) != (num_kv_heads, page, HEAD_DIM)
            or not kv_pool.is_contiguous()
            or page & (page - 1) != 0
            or block_tables.dtype != torch.int32
            or block_tables.dim() != 3
            or tuple(block_tables.shape[:2]) != (reqs, 2)
            or block_tables.stride(-1) != 1
            or block_tables.stride(0) != 2 * block_tables.stride(1)
            or seq_lens.dtype != torch.int32
            or not seq_lens.is_contiguous()
            or kv_scale_orig_quant.dtype != torch.float32
            or window <= 0
            or num_splits < max_blocks(window, rows)
        ):
            raise ValueError(
                f"swa_block_multi takes 2..{MULTI_MAX_REQUESTS} sequences of 1..{MAX_ROWS} rows "
                "each, request-major BF16 qkv [B * M, "
                + ("2 (H + G) * 64" if fused_prep else "(H + 2G) * 64")
                + "] with H = 8 G, an FP8 E4M3 pool [pages, G, P, 64] (P a power of two), an int32 "
                "[B, 2, pages] block table of sequence stride two rows, contiguous int32 seq_lens "
                "[B], an fp32 scale, a sliding window and at least one split per key block; got "
                f"qkv {qkv.dtype} {tuple(qkv.shape)}, {reqs} sequences, H={num_q_heads} "
                f"G={num_kv_heads}, pool {kv_pool.dtype} {tuple(kv_pool.shape)}, table "
                f"{block_tables.dtype} {tuple(block_tables.shape)} strides "
                f"{tuple(block_tables.stride())}, seq_lens {seq_lens.dtype}, scale "
                f"{kv_scale_orig_quant.dtype}, window {window}, splits {num_splits}"
            )
        rope = fused_prep and cos_sin is not None
        positions = None
        if rope:
            positions = position_ids.reshape(-1)
            if (
                positions.numel() != total
                or not positions.is_contiguous()
                or cos_sin.dtype != torch.float32
                or cos_sin.dim() != 3
                or tuple(cos_sin.shape[1:]) != (2, HEAD_DIM // 2)
                or not cos_sin.is_contiguous()
            ):
                raise ValueError(
                    f"swa_block_multi RoPE needs one contiguous position per row and a contiguous "
                    f"fp32 [max_positions, 2, {HEAD_DIM // 2}] table, got {positions.numel()} "
                    f"positions for {total} rows and a {cos_sin.dtype} {tuple(cos_sin.shape)} table"
                )
        if gate is not None and (
            gate.dtype != torch.bfloat16
            or gate.ndim not in (2, 3)
            or gate.stride(-1) != 1
            or gate.shape[0] != total
            or gate.numel() != total * num_q_heads * HEAD_DIM
            or (gate.ndim == 3 and gate.shape[-1] != HEAD_DIM)
        ):
            raise ValueError(
                f"swa_block_multi's gate must be BF16 [rows, H * {HEAD_DIM}] or "
                f"[rows, H, {HEAD_DIM}] with unit last stride, got {gate.dtype} {tuple(gate.shape)}"
            )
        if _SWA_SHADOW and not _SHADOW["bypass"] and not torch.cuda.is_current_stream_capturing():
            return _shadow_compare(
                self,
                (
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    num_q_heads,
                    num_kv_heads,
                    window,
                    num_splits,
                ),
                dict(
                    q_fp8=q_fp8,
                    fused_prep=fused_prep,
                    cos_sin=cos_sin,
                    position_ids=position_ids,
                    prep_eps=prep_eps,
                    q_scale=q_scale,
                    qkv_permuted=qkv_permuted,
                    gate=gate,
                    gate_eps=gate_eps,
                    enable_pdl=enable_pdl,
                ),
                rope,
                positions,
                rows,
                reqs,
            )
        if _SWA_CL8 in ("1", "all") and _cl8_eligible(
            qkv,
            kv_pool,
            num_q_heads,
            num_kv_heads,
            window,
            rows,
            q_fp8,
            fused_prep,
            gate,
            cos_sin,
            position_ids,
            4,
        ):
            fn = _cl8_function(qkv.device, rope and positions.dtype == torch.int64, 4)
            if fn is not None:
                out = torch.empty(
                    (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                return _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl and _CL8_PDL,
                    rope,
                )
        if (
            _TEP8_SWA_CL8 == "1"
            and _CL8_TEP8_MIN_REQUESTS <= reqs <= _CL8_TEP8_MAX_REQUESTS
            and page == BLOCK_N
            and _cl8_eligible(
                qkv,
                kv_pool,
                num_q_heads,
                num_kv_heads,
                window,
                rows,
                q_fp8,
                fused_prep,
                gate,
                cos_sin,
                position_ids,
                2,
            )
        ):
            # The one-cluster SWA block at TEP8 (MUSESPARK_OPEN_TEP8_SWA_CL8=1).
            if _CL8W_RANGE and num_kv_heads == 2 and _CL8W_RANGE[0] <= reqs <= _CL8W_RANGE[1]:
                # MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ONEWAVE: swa_cl8's partitions on 4-CTA clusters (the same bits)
                fnw = _cl8w_function(qkv.device, rope and positions.dtype == torch.int64, num_kv_heads)
                if fnw is not None:
                    out = torch.empty(
                        (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                    )
                    return _cl8_launch(
                        fnw,
                        qkv,
                        kv_pool,
                        block_tables,
                        seq_lens,
                        kv_scale_orig_quant,
                        cos_sin,
                        positions,
                        prep_eps,
                        q_scale,
                        gate,
                        gate_eps,
                        out,
                        qkv_permuted,
                        enable_pdl and _CL8_PDL,
                        rope,
                        cluster=4,
                        late=bool(_CL8_TEP8_LATE_MIN_REQUESTS) and reqs >= _CL8_TEP8_LATE_MIN_REQUESTS,
                        threads=_CL8W_THREADS,
                    )
            pos64 = rope and positions.dtype == torch.int64
            if _CL8R_REQUESTS and not _TEP8_CL8_EXACT and num_kv_heads == 2 and reqs in _CL8R_REQUESTS:
                # MUSESPARK_OPEN_SM103_TEP8_SWA_CL8_ROWSPLIT: swa_cl8's rows on two clusters per (request, KV head)
                # (the same bits)
                fnr = _cl8r_tep8_function(qkv.device, pos64, num_kv_heads, reqs)
                if fnr is not None:
                    out = torch.empty(
                        (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                    )
                    return _cl8_launch(
                        fnr,
                        qkv,
                        kv_pool,
                        block_tables,
                        seq_lens,
                        kv_scale_orig_quant,
                        cos_sin,
                        positions,
                        prep_eps,
                        q_scale,
                        gate,
                        gate_eps,
                        out,
                        qkv_permuted,
                        enable_pdl and _CL8_PDL,
                        rope,
                        late=bool(_CL8_TEP8_LATE_MIN_REQUESTS) and reqs >= _CL8_TEP8_LATE_MIN_REQUESTS,
                        rs=2,
                    )
            rs, kind = 1, None
            if _TEP8_CL8_EXACT:
                # t48 port: the exact builds (swa_cl8 / swa_cl8f / f2; MUSESPARK_OPEN_TEP8_SWA_CL8_EXACT).
                fn, rs, kind = _cl8x_tep8_function(qkv.device, pos64, num_kv_heads, reqs)
            else:
                fn = _cl8_tep8_function(qkv.device, pos64, num_kv_heads, reqs)
            if fn is not None:
                out = torch.empty(
                    (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                largs = (
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl and _CL8_PDL,
                    rope,
                )
                _cl8_launch(
                    fn,
                    *largs,
                    late=bool(_CL8_TEP8_LATE_MIN_REQUESTS) and reqs >= _CL8_TEP8_LATE_MIN_REQUESTS,
                    rs=rs,
                )
                if _F2_SHADOW and kind in ("f2", "swa_cl8f") and not torch.cuda.is_current_stream_capturing():
                    _f2_shadow(kind, out, largs, kind == "f2", pos64, num_kv_heads, reqs, rows, kv_pool,
                               block_tables, seq_lens)
                return out
        if (
            _CL4_TEP8_MAX_REQUESTS
            and page == BLOCK_N
            and _cl4_serves(num_kv_heads, reqs)
            and _cl8_eligible(
                qkv,
                kv_pool,
                num_q_heads,
                num_kv_heads,
                window,
                rows,
                q_fp8,
                fused_prep,
                gate,
                cos_sin,
                position_ids,
                2,
            )
        ):
            # MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_REQUESTS: the 4-CTA cluster build above the layer's other paths' range.
            fn = _cl4_function(qkv.device, rope and positions.dtype == torch.int64)
            if fn is not None:
                out = torch.empty(
                    (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                return _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl and _CL8_PDL,
                    rope,
                    cluster=4,
                    late=bool(_CL8_TEP8_LATE_MIN_REQUESTS) and reqs >= _CL8_TEP8_LATE_MIN_REQUESTS,
                )
        if num_kv_heads == 2 and reqs > _CL8_TEP8_BASE_MAX_REQUESTS:
            # MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS / ..._CL4_MAX_REQUESTS: only CL8 and CL4 serve TEP8 steps of more
            # than 8 requests (the kernels below are certified up to 8); loud rather than another kernel outside its range.
            if _cl4_serves(num_kv_heads, reqs):
                raise RuntimeError(
                    f"swa_block_multi: a {reqs}-request TEP8 step was not taken by CL4 (MUSESPARK_OPEN_TEP8_SWA_CL4_MAX_"
                    f"REQUESTS={_CL4_TEP8_MAX_REQUESTS}; the 4-CTA cluster kernel is unavailable or the call does not fit it)"
                )
            raise RuntimeError(
                f"swa_block_multi: a {reqs}-request TEP8 step was not taken by CL8 (MUSESPARK_OPEN_TEP8_SWA_CL8_MAX_REQUESTS="
                f"{_CL8_TEP8_MAX_REQUESTS}; the one-cluster kernel is unavailable or the call does not fit it)"
            )
        out = torch.empty((total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        group_rows = rows * Q_PER_KV
        sms = None
        if _SWA_ONE_LAUNCH or _SWA_ROWS64 or _SWA_PREP_SPLIT or _SWA_ONE2:
            index = (
                qkv.device.index if qkv.device.index is not None else torch.cuda.current_device()
            )
            sms = _SM_COUNT.get(index)
            if sms is None:
                sms = _SM_COUNT[index] = torch.cuda.get_device_properties(
                    index
                ).multi_processor_count
        # The image's 32-row split grid; the alternatives apply only where it takes more than one wave.
        multi_wave = sms is not None and (
            num_splits * num_kv_heads * reqs * triton.cdiv(group_rows, ROWS_PER_PROGRAM)
            > _SPLIT_CTAS_PER_SM[None] * sms
        )
        if (
            _SWA_ONE2
            and fused_prep
            and gate is not None
            and (
                (num_kv_heads == 4 and 2 <= reqs <= MULTI_MAX_REQUESTS)
                or (num_kv_heads == 2 and MULTI_MAX_REQUESTS < reqs <= _ONE2_MAX_REQUESTS)
            )
            and page == BLOCK_N
            and rows <= MAX_ROWS
        ):
            counters = _one2_counters(qkv.device)
            programs = triton.cdiv(max_blocks(window, rows) * BLOCK_N, _ONE2_KEYS)
            groups = reqs * num_kv_heads
            if counters is not None and 2 * groups <= counters.numel() and programs >= 4:
                part_o = torch.empty(
                    (groups * programs * 64, HEAD_DIM), dtype=torch.float32, device=qkv.device
                )
                part_ml = torch.empty(
                    (groups * programs * 64, 2), dtype=torch.float32, device=qkv.device
                )
                options = {"maxnreg": 128} if programs * groups > sms else {}
                _swa_one2_kernel[(programs, num_kv_heads, reqs)](
                    qkv,
                    qkv.stride(0),
                    kv_pool,
                    block_tables,
                    block_tables.stride(1),
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin if rope else kv_scale_orig_quant,
                    positions if rope else seq_lens,
                    prep_eps,
                    q_scale,
                    part_o,
                    part_ml,
                    math.log2(math.e) / math.sqrt(HEAD_DIM),
                    out,
                    out.stride(0),
                    gate,
                    gate.stride(0),
                    gate_head_stride(gate),
                    gate_eps,
                    counters,
                    M=rows,
                    HQ=num_q_heads,
                    HKV=num_kv_heads,
                    D=HEAD_DIM,
                    P=page,
                    WINDOW=window,
                    KEYS=_ONE2_KEYS,
                    S=programs,
                    SP=triton.next_power_of_2(programs),
                    RM=4,
                    Q_FP8=q_fp8,
                    QKV_PERMUTED=qkv_permuted,
                    APPLY_ROPE=rope,
                    LAUNCH_WITH_PDL=enable_pdl,
                    # 16 mergers of 4 rows at TEP8 5..8 sequences (-0.8 us/layer at bs8 in the lab; same bits).
                    NM=16 if num_kv_heads == 2 else 4,
                    num_warps=8,
                    num_stages=1,
                    launch_pdl=enable_pdl,
                    **options,
                )
                return out
        if _SWA_ONE_LAUNCH and multi_wave and fused_prep and gate is not None:
            programs = _one_launch_programs(window, rows)
            counters = _one_launch_counters(qkv.device)
            if (
                programs * num_kv_heads * reqs <= sms
                and counters is not None
                and 2 * reqs * num_kv_heads <= 4096
            ):
                rows_merged = triton.next_power_of_2(
                    triton.cdiv(64, programs)
                )  # 64 rows: 8 slots x 8 heads
                part_o = torch.empty(
                    (reqs * num_kv_heads * programs * 64, HEAD_DIM),
                    dtype=torch.float32,
                    device=qkv.device,
                )
                part_ml = torch.empty(
                    (reqs * num_kv_heads * programs * 64, 2), dtype=torch.float32, device=qkv.device
                )
                _swa_one_launch_kernel[(programs, num_kv_heads, reqs)](
                    qkv,
                    qkv.stride(0),
                    kv_pool,
                    block_tables,
                    block_tables.stride(1),
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin if rope else kv_scale_orig_quant,
                    positions if rope else seq_lens,
                    prep_eps,
                    q_scale,
                    part_o,
                    part_ml,
                    math.log2(math.e) / math.sqrt(HEAD_DIM),
                    out,
                    out.stride(0),
                    gate,
                    gate.stride(0),
                    gate_head_stride(gate),
                    gate_eps,
                    counters,
                    M=rows,
                    HQ=num_q_heads,
                    HKV=num_kv_heads,
                    D=HEAD_DIM,
                    P=page,
                    WINDOW=window,
                    KEYS=_ONE_LAUNCH_KEYS,
                    S=programs,
                    SP=triton.next_power_of_2(programs),
                    RM=rows_merged,
                    Q_FP8=q_fp8,
                    QKV_PERMUTED=qkv_permuted,
                    APPLY_ROPE=rope,
                    LAUNCH_WITH_PDL=enable_pdl,
                    num_warps=8,
                    num_stages=1,
                    launch_pdl=enable_pdl,
                )
                return out
        if _SWA_PREP_SPLIT and multi_wave and fused_prep:
            prepped, prep_gate = _preattn_prep(
                qkv,
                cos_sin if rope else None,
                positions if rope else None,
                num_q_heads,
                num_kv_heads,
                prep_eps,
                q_scale,
                qkv_permuted,
                enable_pdl=enable_pdl,
                trigger_at_entry=True,
            )
            return self(
                prepped,
                kv_pool,
                block_tables,
                seq_lens,
                kv_scale_orig_quant,
                num_q_heads,
                num_kv_heads,
                window,
                num_splits,
                q_fp8,
                fused_prep=False,
                gate=None if gate is None else prep_gate,
                gate_eps=gate_eps,
                enable_pdl=enable_pdl,
            )
        part_o = torch.empty(
            (reqs * num_splits * num_kv_heads * group_rows, HEAD_DIM),
            dtype=torch.float32,
            device=qkv.device,
        )
        part_ml = torch.empty(
            (reqs * num_splits * num_kv_heads * group_rows, 2),
            dtype=torch.float32,
            device=qkv.device,
        )
        rows_per_program, split_warps, split_options = ROWS_PER_PROGRAM, NUM_WARPS, None
        if _SWA_ROWS64 and multi_wave:
            rows_per_program = 2 * ROWS_PER_PROGRAM
            split_warps = _ROWS64_WARPS.get((num_kv_heads, reqs), NUM_WARPS)
            split_options = {}
        split_grid = (num_splits, num_kv_heads, reqs * triton.cdiv(group_rows, rows_per_program))
        if split_options is None:
            # The caps were measured on the fused-prep build (144 registers); the unfused build is lighter.
            split_options = _split_maxnreg(math.prod(split_grid), qkv.device) if fused_prep else {}
        _swa_split_kernel[split_grid](
            qkv,
            qkv.stride(0),
            kv_pool,
            block_tables,
            block_tables.stride(1),
            seq_lens,
            kv_scale_orig_quant,
            cos_sin if rope else kv_scale_orig_quant,
            positions if rope else seq_lens,
            prep_eps,
            q_scale,
            part_o,
            part_ml,
            math.log2(math.e) / math.sqrt(HEAD_DIM),
            num_splits,
            M=rows,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            D=HEAD_DIM,
            P=page,
            WINDOW=window,
            BLOCK=BLOCK_N,
            R=rows_per_program,
            Q_FP8=q_fp8,
            FUSED_PREP=fused_prep,
            QKV_PERMUTED=qkv_permuted,
            APPLY_ROPE=rope,
            LAUNCH_WITH_PDL=enable_pdl,
            REQS=reqs,
            num_warps=split_warps,
            num_stages=NUM_STAGES,
            launch_pdl=enable_pdl,
            **split_options,
        )
        _swa_combine_kernel[(group_rows, num_kv_heads, reqs)](
            part_o,
            part_ml,
            out,
            out.stride(0),
            out if gate is None else gate,
            0 if gate is None else gate.stride(0),
            0 if gate is None else gate_head_stride(gate),
            gate_eps,
            num_splits,
            M=rows,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            D=HEAD_DIM,
            BLOCK_S=triton.next_power_of_2(num_splits),
            FUSED_GATE=gate is not None,
            LAUNCH_WITH_PDL=enable_pdl,
            REQS=reqs,
            num_warps=4,
            launch_pdl=enable_pdl,
        )
        return out

    def reference(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """``swa_block_attention.reference`` of each sequence alone, rows concatenated."""
        reqs = seq_lens.numel()
        rows = qkv.shape[0] // reqs
        positions = position_ids.reshape(-1) if position_ids is not None else None
        outs = []
        for b in range(reqs):
            sl = slice(b * rows, (b + 1) * rows)
            outs.append(
                swa_block_attention.reference(
                    qkv[sl],
                    kv_pool,
                    block_tables[b],
                    seq_lens[b : b + 1],
                    kv_scale_orig_quant,
                    num_q_heads,
                    num_kv_heads,
                    window,
                    num_splits,
                    q_fp8,
                    fused_prep,
                    cos_sin,
                    positions[sl] if positions is not None else None,
                    prep_eps,
                    q_scale,
                    qkv_permuted,
                    gate[sl] if gate is not None else None,
                    gate_eps,
                )
            )
        return torch.cat(outs)

    def is_valid(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
    ) -> None:
        """``swa_block_attention.is_valid`` of each sequence, and no page written by two of them."""
        reqs = seq_lens.numel()
        rows = qkv.shape[0] // reqs
        positions = position_ids.reshape(-1) if position_ids is not None else None
        page = kv_pool.shape[2]
        written = set()
        for b in range(reqs):
            sl = slice(b * rows, (b + 1) * rows)
            swa_block_attention.is_valid(
                qkv[sl],
                kv_pool,
                block_tables[b],
                seq_lens[b : b + 1],
                kv_scale_orig_quant,
                num_q_heads,
                num_kv_heads,
                window,
                num_splits,
                q_fp8,
                fused_prep,
                cos_sin,
                positions[sl] if positions is not None else None,
            )
            length = int(seq_lens[b])
            first, last = (length - rows) // page, (length - 1) // page
            for kv in range(2):
                pages = set(block_tables[b, kv, first : last + 1].tolist())
                if pages & written:
                    raise ValueError(f"sequence {b} writes a page another sequence writes")
                written |= pages


swa_block_multi_attention = SwaBlockMultiAttention()
