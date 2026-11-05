// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// dielocal.cuh -- the global layers' die-local decode attention (fast path global_decode_dielocal) and the
// latency probes that learn its die tables. Device code only; dep8_dielocal.cu is the translation unit and the C ABI.
//
// Provenance of the device code (byte copies, so the compiled kernels are the measured ones):
//  * k_attnD<DP, RD, REL, FB, CL, ST0, ST1, LEAN, DBG, PD, XT>, producerD, consumerD and every helper they call, and
//    k_merge11<W>: the campaign's attention study (attn_combo, ac_kernels.cuh lines 43-190, 599-1071, 1112-1198).
//    The served instantiation is k_attnD<0,1,1,1,1,4,3,1,0,1,1> ("DX0s7L": bulk copies, lane-rotated V rows, early stage
//    release, fused common stage, compact block list, 4 + 3 stages, lean build) and k_merge11<5> (PDL launch, per
//    (request, head-class) arrival counters, griddepcontrol.wait in the last CTA only).
//  * the latency probes (k_probe_pages, k_probe_census, k_probe_pairs, k_census_sm, k_flush): the die-local
//    attention study (dl_attn.cu lines 90-170).
//
// What the kernel needs from its caller (checked by the host code in dep8_dielocal.cu and by the op entry):
//  * the K/V slot order of the declared engine edit E1: V(L) = K(L) + 128 KiB, address bit 17, outside the die hash
//    (address bits 12, 13, 15, 16, 18, 19, 20 plus the parity of the 2 MiB page), so a head pair's K and V granules live
//    on the same die;
//  * a per-2 MiB-page parity table `par` for the pool and an SM -> die table `dtab`, learned on this GPU for this pool
//    (dep8_dielocal_learn). Every block is covered once whatever the tables say (roles c ^ s): a wrong SM table
//    changes only the speed (an item read from the far die costs about 2x); a wrong page-parity table also moves
//    blocks between the two roles' partials (another grouping of the same sums, not bitwise);
//  * block capacity nbcap = max_seq_len / 32 <= 4,608 (36 chunks of 128 blocks = 72 partials = k_merge11's kNPM).
// V rows at or past kv_len in a partial last block are zeroed in registers before the PV MMA (NaN-safe V tails); K
// rows past kv_len are masked to -inf.
#pragma once
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef CK
#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess)                                                                       \
      throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e_) + " at " + #x); \
  } while (0)
#endif

namespace dep8_dielocal {
// ---------------------------------------------------- attn_combo ac_kernels.cuh lines 43-190 (verbatim)
constexpr int kHkv = 16, kG = 8, kD = 64, kTok = 32;
constexpr int kNcw = 8;
constexpr int kStageBytes = 32768;
constexpr int NP = 2;
constexpr int kNPM = 72;  // k_merge11: partials per (r, c) <= 72  <=> nchunks <= 36  <=> nbcap <= 4,608 at chunk 128

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "WAIT_%=:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma4(uint32_t dst, const void* map, int h0, int page, uint32_t bar, uint64_t pol, int hint) {
  if (hint)
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;" ::"r"(
            dst),
        "l"(map), "r"(0), "r"(0), "r"(h0), "r"(page), "r"(bar), "l"(pol)
        : "memory");
  else
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];" ::"r"(dst),
                 "l"(map), "r"(0), "r"(0), "r"(h0), "r"(page), "r"(bar)
                 : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint32_t get_smid() {
  uint32_t s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t y;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t f2h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void hmma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 x e4m3 (bytes b0..b3) -> lo = f16x2(b0, b1), hi = f16x2(b2, b3), exact (F2FP.F16.E4M3.UNPACK_B)
__device__ __forceinline__ void e4x4_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29; x *= 0x94D049BB133111EBull; x ^= x >> 32;
  return x;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

struct AP {
  const uint8_t* pool;
  const int32_t* slots;
  const int32_t* kvlen;
  const __nv_bfloat16* q;
  long long slot_bytes, koff, voff;
  int B, nbmax, nbcap, chunk, nchunks;
  int mode, steal, st0, st1, hint, cover, pdl;
  const uint8_t* par;
  const uint8_t* dtab;
  unsigned long long page0;
  unsigned gmask;
  unsigned long long* tickets;
  float* part_o;
  float* part_ml;
  float sl2;
  uint32_t* cnt;
  uint32_t* xo;
  unsigned long long* stats;
  int* done;
  int* err;
  long long dly;
};
__constant__ int c_cls[2][4] = {{0, 3, 4, 7}, {1, 2, 5, 6}};

__device__ __forceinline__ int page_label(const AP& a, unsigned long long addr) {
  return (__ldg(a.par + ((addr >> 21) - a.page0)) ^ __popc((unsigned)((addr >> 12) & a.gmask))) & 1;
}
struct Meta { int item, blk, ntok, s; };
constexpr int kEnd = -1, kTerm = -2;

__device__ __forceinline__ void issue_bulk(uint8_t* dst, const uint8_t* src, int c, uint64_t* bar, int hint, uint64_t pol) {
  auto cp = [&](int pos, int hp, int n) {
    if (hint) bulk_g2s_hint(dst + pos * 4096, src + hp * 4096, 4096 * n, bar, pol);
    else bulk_g2s(dst + pos * 4096, src + hp * 4096, 4096 * n, bar);
  };
  if (c == 0) { cp(0, 0, 1); cp(1, 3, 2); cp(3, 7, 1); }
  else { cp(0, 1, 2); cp(2, 5, 2); }
}
__device__ __forceinline__ void issue_tma(uint32_t dst, const void* m2, const void* m4, int page, int c, uint32_t bar, uint64_t pol, int hint) {
  if (c == 0) {
    tma4(dst, m2, 0, page, bar, pol, hint);
    tma4(dst + 4096, m4, 6, page, bar, pol, hint);
    tma4(dst + 12288, m2, 14, page, bar, pol, hint);
  } else {
    tma4(dst, m4, 2, page, bar, pol, hint);
    tma4(dst + 8192, m4, 10, page, bar, pol, hint);
  }
}

// ===================================================================================================== iteration 2: k_attnD
// k_attnD<DP, RD, REL, FB, CL, ST0, ST1, LEAN, DBG>: k_attnC's per-stage work (bitwise identical math, items, order), with
//  * the producer and consumer roles as device functions specialised on the pipe's stage count S (compile time), so no per-pipe
//    stage count is live in a register (iteration 1, ncu 960522: 96-register cap, 8-24 B spills, 2.35 MB local traffic,
//    +17..27 % executed instructions vs k_attn6, data path 627-631 vs 605 us);
//  * LEAN 1: no per-CTA clock statistics and no cover (data-path probe) branch -- lab instrumentation that k_attn6 carries;
//  * REL 2: the common stage's K and V bytes both go to registers before the all-lane arrive, then QK, PV, softmax
//    (rubin_kvdecode's REL 1, which lost at 96 registers with k_attn6r's register load); REL 1 = attn_hide's release.
struct PipeSm { uint64_t* full; uint64_t* empty; Meta* meta; void* blist; void* bidx; uint8_t* sbase; };

template <int DP, int CL, int S, int LEAN, int XT>
__device__ __forceinline__ void producerD(const AP& a, const CUtensorMap* m2, const CUtensorMap* m4, const PipeSm& P, int lane, int die,
                                          uint32_t sm) {
  using LT = typename std::conditional<(CL != 0), uint32_t, unsigned long long>::type;
  using IT = typename std::conditional<(CL != 0), uint16_t, int>::type;
  LT* blist = reinterpret_cast<LT*>(P.blist);
  IT* bidx = reinterpret_cast<IT*>(P.bidx);
  uint64_t* full = P.full;
  uint64_t* empty = P.empty;
  Meta* meta = P.meta;
  uint8_t* sbase = P.sbase;
  const int nitems = a.B * a.nchunks * 2;
  long long T0 = 0, twait = 0, nblk = 0, nremote = 0;
  if constexpr (!LEAN) T0 = clock64();
  const uint64_t pol = a.hint ? policy_evict_first() : 0ull;
  uint32_t k = 0, st = 0, ph = 0;
  const int own_q = a.mode == 1 ? 2 : (a.mode == 2 ? (die ^ 1) : die);
  bool stealing = false;
  auto next_stage = [&]() {
    if (k >= (uint32_t)S) {
      if constexpr (!LEAN) { const long long t1 = clock64(); mbar_wait(&empty[st], ph ^ 1); twait += clock64() - t1; }
      else mbar_wait(&empty[st], ph ^ 1);
    }
  };
  auto adv = [&]() { ++k; if (++st == (uint32_t)S) { st = 0; ph ^= 1; } };
  for (;;) {
    unsigned long long tk = 0;
    int item = 0, s = 0;
    bool ok = false;
    for (;;) {
      const int qsel = stealing ? (own_q ^ 1) : own_q;
      if (lane == 0) tk = atomicAdd(a.tickets + 32 * qsel, 1ull);
      tk = __shfl_sync(0xffffffffu, tk, 0);
      if (a.mode == 1) { if (tk < (unsigned long long)nitems * 2) { item = (int)(tk >> 1); s = (int)(tk & 1); ok = true; } break; }
      if (tk < (unsigned long long)nitems) { item = (int)tk; s = qsel; ok = true; break; }
      if (!a.steal || stealing) break;
      stealing = true;
    }
    if (!ok) break;
    if constexpr (!LEAN) nremote += s != die;
    const int c = item & 1, rc = item >> 1, r = rc % a.B, ch = rc / a.B;
    const int kvr = a.kvlen[r];
    int nb = (kvr + kTok - 1) / kTok;
    if constexpr (XT) {
      if (nb > a.nbcap) {
        if (lane == 0 && a.err) atomicOr(a.err, 1);
        nb = a.nbcap;
      }
    }
    const int b0 = ch * a.chunk, b1 = min(b0 + a.chunk, nb);
    const int want = c ^ s;
    int n = 0;
    for (int bb = b0; bb < b1; bb += 32) {
      const int b = bb + lane;
      unsigned long long ka = 0;
      long long slot = 0;
      int match = 0;
      if (b < b1) {
        slot = a.slots[(size_t)r * a.nbmax + b];
        ka = (unsigned long long)(a.pool + slot * a.slot_bytes + a.koff);
        match = page_label(a, ka) == want;
      }
      const unsigned m = __ballot_sync(0xffffffffu, match);
      if (match) {
        const int pos = n + __popc(m & ((1u << lane) - 1u));
        if (CL) blist[pos] = (LT)slot; else blist[pos] = (LT)ka;
        bidx[pos] = (IT)b;
      }
      n += __popc(m);
    }
    __syncwarp();
    if (lane == 0) {
      for (int j = 0; j <= n; ++j) {
        const bool hasK = j < n, hasV = j >= 1;
        unsigned long long ek = 0ull, ev = 0ull;
        if (CL) {
          if (hasK) ek = (unsigned long long)(a.pool + (long long)blist[j] * a.slot_bytes + a.koff);
          if (hasV) ev = (unsigned long long)(a.pool + (long long)blist[j - 1] * a.slot_bytes + a.koff);
        } else {
          ek = hasK ? (unsigned long long)blist[j] : 0ull;
          ev = hasV ? (unsigned long long)blist[j - 1] : 0ull;
        }
        const int bk = hasK ? (int)bidx[j] : 0;
        next_stage();
        meta[st] = Meta{item, j, hasK ? min(kTok, kvr - bk * kTok) : 0, s | ((int)hasK << 3) | ((int)hasV << 4)};
        mbar_expect_tx(&full[st], (hasK ? 16384u : 0u) + (hasV ? 16384u : 0u));
        uint8_t* dst = sbase + (size_t)st * kStageBytes;
        if (DP == 0) {
          if (hasK) issue_bulk(dst, (const uint8_t*)ek, c, &full[st], a.hint, pol);
          if (hasV) issue_bulk(dst + 16384, (const uint8_t*)ev + a.voff, c, &full[st], a.hint, pol);
        } else {
          const uint32_t d = smem_u32(dst), fb = smem_u32(&full[st]);
          if (hasK) issue_tma(d, m2, m4, (int)((ek - (unsigned long long)a.pool) >> 15), c, fb, pol, a.hint);
          if (hasV) issue_tma(d + 16384u, m2, m4, (int)((ev + (unsigned long long)a.voff - (unsigned long long)a.pool) >> 15), c, fb, pol, a.hint);
        }
        if constexpr (!LEAN) {
          if (a.cover && hasK)
            for (int i = 0; i < 4; ++i) atomicAdd(a.cnt + ((size_t)r * a.nbmax + bk) * 8 + c_cls[c][i], 1u | (1u << 16));
        }
        adv();
      }
      if constexpr (!LEAN) nblk += n;
      next_stage();
      meta[st] = Meta{item, kEnd, 0, s};
      mbar_arrive(&full[st]);
      adv();
    }
    k = __shfl_sync(0xffffffffu, k, 0);
    st = __shfl_sync(0xffffffffu, st, 0);
    ph = __shfl_sync(0xffffffffu, ph, 0);
    __syncwarp();
  }
  if (lane == 0) {
    next_stage();
    meta[st] = Meta{-1, kTerm, 0, 0};
    mbar_arrive(&full[st]);
    if constexpr (!LEAN) {
      if (a.stats) {
        unsigned long long* sp = a.stats + blockIdx.x * 8;
        atomicAdd(sp + 1, (unsigned long long)nremote);
        atomicAdd(sp + 2, (unsigned long long)nblk);
        atomicAdd(sp + 6, (unsigned long long)twait);
        atomicAdd(sp + 7, (unsigned long long)(clock64() - T0));
        sp[0] = sm;
        sp[3] = die;
      }
    }
  }
}

template <int DP, int RD, int REL, int FB, int S, int LEAN, int DBG, int XT>
__device__ __forceinline__ void consumerD(const AP& a, const PipeSm& P, int w, int lane) {
  uint64_t* full = P.full;
  uint64_t* empty = P.empty;
  const Meta* meta = P.meta;
  const uint8_t* sbase = P.sbase;
  long long T0 = 0, twait = 0;
  if constexpr (!LEAN) T0 = clock64();
  const bool cover = LEAN ? false : (a.cover != 0);
  const int hpi = w >> 1, hh = w & 1;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t kcol = DP ? 16u * (uint32_t)(t ^ ((g >> 1) & 3)) : 16u * (uint32_t)t;
  const uint32_t vcol = DP ? 16u * (uint32_t)((g >> 1) ^ t) + 8u * (uint32_t)(g & 1) : 8u * (uint32_t)g;
  const int ro = RD ? (t & 1) : 0;
  const uint32_t sel0 = ro ? 0x1504u : 0x5140u, sel1 = ro ? 0x3726u : 0x7362u;
  const uint32_t vr0 = (uint32_t)(2 * t + ro) * 64u + vcol, vr1 = (uint32_t)(2 * t + 1 - ro) * 64u + vcol;
  const uint32_t vr2 = vr0 + 8u * 64u, vr3 = vr1 + 8u * 64u;
  const int vt0 = 2 * t + ro, vt1 = 2 * t + 1 - ro;
  uint32_t st = 0, ph = 0;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float O[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
  uint32_t qf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) qf[i] = 0;
  uint32_t pf[4] = {0, 0, 0, 0};
  uint32_t xacc = 0;
  int cur = -1, r_ = 0, h_ = 0;
  int vtok = kTok;
  for (;;) {
    if constexpr (!LEAN) { const long long t1 = clock64(); mbar_wait(&full[st], ph); twait += clock64() - t1; }
    else mbar_wait(&full[st], ph);
    const Meta me = meta[st];
    if (me.blk == kTerm) break;
    if (me.item != cur) {
      cur = me.item;
      const int c = me.item & 1;
      r_ = (me.item >> 1) % a.B;
      h_ = 2 * c_cls[c][hpi] + hh;
      vtok = kTok;
      if (!cover) {
        const __nv_bfloat16* qp = a.q + ((size_t)r_ * 128 + h_ * kG + g) * kD + 16 * t;
        const uint4 u0 = *reinterpret_cast<const uint4*>(qp), u1 = *reinterpret_cast<const uint4*>(qp + 8);
        const uint32_t wds[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = f2h2(__uint_as_float(wds[i] << 16) * a.sl2, __uint_as_float(wds[i] & 0xffff0000u) * a.sl2);
      }
    }
    const int r = r_;
    bool released = false;
    if (me.blk == kEnd) {
      if (REL) { mbar_arrive(&empty[st]); released = true; }
      if (cover) {
        const uint32_t x = __reduce_xor_sync(0xffffffffu, xacc);
        if (lane == 0 && x) atomicXor(a.xo + r * kHkv + h_, x);
        xacc = 0;
      } else {
        float a0 = l0, a1 = l1;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) { a0 += __shfl_xor_sync(0xffffffffu, a0, o); a1 += __shfl_xor_sync(0xffffffffu, a1, o); }
        if constexpr (DBG == 1) {
          if (r == 0 && a.dly > 0) { const long long tq = clock64(); while (clock64() - tq < a.dly) { } }
        }
        const size_t pidx = (size_t)me.item * 2 + me.s;
        float* po = a.part_o + (pidx * kNcw + w) * 512;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float4*>(po + ((g * 4 + mt) * 4 + t) * 4) = make_float4(O[mt][0], O[mt][1], O[mt][2], O[mt][3]);
        if (g == 0) {
          float* pm = a.part_ml + (pidx * kNcw + w) * 16;
          pm[2 * t] = m0; pm[2 * t + 1] = m1; pm[8 + 2 * t] = a0; pm[8 + 2 * t + 1] = a1;
        }
        if constexpr (XT) {
          if (a.done) {
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(a.done + r * 2 + (me.item & 1), 1);
          }
        }
      }
      m0 = m1 = -INFINITY;
      l0 = l1 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
      cur = -1;
    } else {
      const int hasK = (me.s >> 3) & 1, hasV = (me.s >> 4) & 1;
      const uint8_t* Ks = sbase + (size_t)st * kStageBytes + hpi * 4096 + hh * 2048;
      const uint8_t* Vs = Ks + 16384;
      if (cover) {
        const uint4* k4 = reinterpret_cast<const uint4*>(Ks);
        const uint4* v4 = reinterpret_cast<const uint4*>(Vs);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (hasK) { const uint4 x = k4[lane + 32 * i]; xacc ^= x.x ^ x.y ^ x.z ^ x.w; }
          if (hasV) { const uint4 y = v4[lane + 32 * i]; xacc ^= y.x ^ y.y ^ y.z ^ y.w; }
        }
        if (REL) { mbar_arrive(&empty[st]); released = true; }
      } else {
        auto ldK = [&](int mt, uint4& r0, uint4& r1) {
          r0 = *reinterpret_cast<const uint4*>(Ks + (16 * mt + g) * 64 + kcol);
          r1 = *reinterpret_cast<const uint4*>(Ks + (16 * mt + 8 + g) * 64 + kcol);
        };
        auto ldV = [&](int ks, uint2& ra, uint2& rb, uint2& rc_, uint2& rd) {
          ra = *reinterpret_cast<const uint2*>(Vs + 1024 * ks + vr0);
          rb = *reinterpret_cast<const uint2*>(Vs + 1024 * ks + vr1);
          rc_ = *reinterpret_cast<const uint2*>(Vs + 1024 * ks + vr2);
          rd = *reinterpret_cast<const uint2*>(Vs + 1024 * ks + vr3);
        };
        auto qkr = [&](float (&s)[2][4], const uint4 (&kr)[2][2]) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const uint4 r0 = kr[mt][0], r1 = kr[mt][1];
            const uint32_t w0[4] = {r0.x, r0.y, r0.z, r0.w}, w1[4] = {r1.x, r1.y, r1.z, r1.w};
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              uint32_t a0, a2, a1, a3;
              e4x4_h2(w0[ks], a0, a2);
              e4x4_h2(w1[ks], a1, a3);
              hmma(d, a0, a1, a2, a3, qf[2 * ks], qf[2 * ks + 1]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) s[mt][e] = d[e];
          }
        };
        auto qk = [&](float (&s)[2][4]) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            uint4 r0, r1;
            ldK(mt, r0, r1);
            const uint32_t w0[4] = {r0.x, r0.y, r0.z, r0.w}, w1[4] = {r1.x, r1.y, r1.z, r1.w};
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              uint32_t a0, a2, a1, a3;
              e4x4_h2(w0[ks], a0, a2);
              e4x4_h2(w1[ks], a1, a3);
              hmma(d, a0, a1, a2, a3, qf[2 * ks], qf[2 * ks + 1]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) s[mt][e] = d[e];
          }
        };
        auto ldVx = [&](const bool masked, uint32_t (&xs)[2][4], uint32_t (&ys)[2][4]) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint2 ra, rb, rc_, rd;
            ldV(ks, ra, rb, rc_, rd);
            if (masked) {
              const int tb = 16 * ks;
              if (tb + vt0 >= vtok) ra = make_uint2(0u, 0u);
              if (tb + vt1 >= vtok) rb = make_uint2(0u, 0u);
              if (tb + 8 + vt0 >= vtok) rc_ = make_uint2(0u, 0u);
              if (tb + 8 + vt1 >= vtok) rd = make_uint2(0u, 0u);
            }
            xs[ks][0] = prmt(ra.x, rb.x, sel0); xs[ks][1] = prmt(ra.x, rb.x, sel1);
            xs[ks][2] = prmt(ra.y, rb.y, sel0); xs[ks][3] = prmt(ra.y, rb.y, sel1);
            ys[ks][0] = prmt(rc_.x, rd.x, sel0); ys[ks][1] = prmt(rc_.x, rd.x, sel1);
            ys[ks][2] = prmt(rc_.y, rd.y, sel0); ys[ks][3] = prmt(rc_.y, rd.y, sel1);
          }
        };
        auto pvx = [&](const uint32_t (&xs)[2][4], const uint32_t (&ys)[2][4]) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              uint32_t a0, a1, a2, a3;
              e4x4_h2(xs[ks][mt], a0, a1);
              e4x4_h2(ys[ks][mt], a2, a3);
              hmma(O[mt], a0, a1, a2, a3, pf[2 * ks], pf[2 * ks + 1]);
            }
        };
        auto pv = [&](const bool masked) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint2 ra, rb, rc_, rd;
            ldV(ks, ra, rb, rc_, rd);
            if (masked) {
              const int tb = 16 * ks;
              if (tb + vt0 >= vtok) ra = make_uint2(0u, 0u);
              if (tb + vt1 >= vtok) rb = make_uint2(0u, 0u);
              if (tb + 8 + vt0 >= vtok) rc_ = make_uint2(0u, 0u);
              if (tb + 8 + vt1 >= vtok) rd = make_uint2(0u, 0u);
            }
            const uint32_t x0 = prmt(ra.x, rb.x, sel0), x1 = prmt(ra.x, rb.x, sel1);
            const uint32_t x2 = prmt(ra.y, rb.y, sel0), x3 = prmt(ra.y, rb.y, sel1);
            const uint32_t y0 = prmt(rc_.x, rd.x, sel0), y1 = prmt(rc_.x, rd.x, sel1);
            const uint32_t y2 = prmt(rc_.y, rd.y, sel0), y3 = prmt(rc_.y, rd.y, sel1);
            const uint32_t xs[4] = {x0, x1, x2, x3}, ys[4] = {y0, y1, y2, y3};
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              uint32_t a0, a1, a2, a3;
              e4x4_h2(xs[mt], a0, a1);
              e4x4_h2(ys[mt], a2, a3);
              hmma(O[mt], a0, a1, a2, a3, pf[2 * ks], pf[2 * ks + 1]);
            }
          }
        };
        auto smx = [&](float (&s)[2][4]) {
          const float x0l = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
          const float x1l = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
          if (__any_sync(0xffffffffu, (x0l > m0 + 7.f) || (x1l > m1 + 7.f))) {
            float x0 = x0l, x1 = x1l;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
              x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o));
              x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
            }
            const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
            const float al0 = ex2f(m0 - n0), al1 = ex2f(m1 - n1);
            m0 = n0;
            m1 = n1;
            l0 *= al0;
            l1 *= al1;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) { O[mt][0] *= al0; O[mt][1] *= al1; O[mt][2] *= al0; O[mt][3] *= al1; }
          }
          const float b0 = m0 - 8.f, b1 = m1 - 8.f;
          float p[2][4];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            p[mt][0] = ex2f(s[mt][0] - b0);
            p[mt][1] = ex2f(s[mt][1] - b1);
            p[mt][2] = ex2f(s[mt][2] - b0);
            p[mt][3] = ex2f(s[mt][3] - b1);
          }
          l0 += (p[0][0] + p[0][2]) + (p[1][0] + p[1][2]);
          l1 += (p[0][1] + p[0][3]) + (p[1][1] + p[1][3]);
          pf[0] = movtrans(f2h2(p[0][0], p[0][1]));
          pf[1] = movtrans(f2h2(p[0][2], p[0][3]));
          pf[2] = movtrans(f2h2(p[1][0], p[1][1]));
          pf[3] = movtrans(f2h2(p[1][2], p[1][3]));
          vtok = me.ntok;
        };
        float s[2][4];
        if (FB && hasK && hasV && me.ntok == kTok && vtok == kTok) {
          if (REL == 2) {
            uint4 kr[2][2];
            ldK(0, kr[0][0], kr[0][1]);
            ldK(1, kr[1][0], kr[1][1]);
            uint32_t xs[2][4], ys[2][4];
            ldVx(false, xs, ys);
            mbar_arrive(&empty[st]);
            released = true;
            qkr(s, kr);
            pvx(xs, ys);
          } else if (REL == 1) {
            qk(s);
            uint32_t xs[2][4], ys[2][4];
            ldVx(false, xs, ys);
            mbar_arrive(&empty[st]);
            released = true;
            pvx(xs, ys);
          } else {
            qk(s);
            pv(false);
          }
          smx(s);
        } else {
          if (hasK) qk(s);
          if (hasV) {
            if (REL) {
              uint32_t xs[2][4], ys[2][4];
              ldVx(vtok < kTok, xs, ys);
              mbar_arrive(&empty[st]);
              released = true;
              pvx(xs, ys);
            } else {
              pv(vtok < kTok);
            }
          }
          if (REL && !released) { mbar_arrive(&empty[st]); released = true; }
          if (hasK) {
            if (me.ntok < kTok) {
#pragma unroll
              for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                  if (16 * mt + 8 * (e >> 1) + g >= me.ntok) s[mt][e] = -INFINITY;
            }
            smx(s);
          }
        }
      }
    }
    if (!released) {
      if (REL) mbar_arrive(&empty[st]);
      else { __syncwarp(); if (lane == 0) mbar_arrive(&empty[st]); }
    }
    if (++st == (uint32_t)S) { st = 0; ph ^= 1; }
  }
  if constexpr (!LEAN) {
    if (lane == 0 && w == 0 && a.stats) {
      atomicAdd(a.stats + blockIdx.x * 8 + 4, (unsigned long long)twait);
      atomicAdd(a.stats + blockIdx.x * 8 + 5, (unsigned long long)(clock64() - T0));
    }
  }
}

template <int DP, int RD, int REL, int FB, int CL, int ST0, int ST1, int LEAN, int DBG, int PD = 1, int XT = 1>
__global__ void __launch_bounds__((kNcw + 1) * NP * 32, 1)
    k_attnD(AP a, const __grid_constant__ CUtensorMap m2, const __grid_constant__ CUtensorMap m4) {
  constexpr int MS = ST0 > ST1 ? ST0 : ST1;
  constexpr int LMAX = CL ? 128 : 256;
  using LT = typename std::conditional<(CL != 0), uint32_t, unsigned long long>::type;
  using IT = typename std::conditional<(CL != 0), uint16_t, int>::type;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full_[NP][MS], empty_[NP][MS];
  __shared__ Meta meta_[NP][MS];
  __shared__ LT blist_[NP][LMAX];
  __shared__ IT bidx_[NP][LMAX];
  const int lane = threadIdx.x & 31, pipe = (threadIdx.x >> 5) / (kNcw + 1), warp = (threadIdx.x >> 5) % (kNcw + 1);
  const uint32_t sm = get_smid();
  const int die = a.dtab ? (int)a.dtab[sm & 1023] : 0;
  if constexpr (PD) {
    if (a.pdl && threadIdx.x == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST0; ++s) { mbar_init(&full_[0][s], 1); mbar_init(&empty_[0][s], REL ? kNcw * 32 : kNcw); }
    for (int s = 0; s < ST1; ++s) { mbar_init(&full_[1][s], 1); mbar_init(&empty_[1][s], REL ? kNcw * 32 : kNcw); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const PipeSm P{full_[pipe], empty_[pipe], meta_[pipe], (void*)blist_[pipe], (void*)bidx_[pipe], smem + (size_t)(pipe ? ST0 : 0) * kStageBytes};
  if (warp == kNcw) {
    if (pipe == 0) producerD<DP, CL, ST0, LEAN, XT>(a, &m2, &m4, P, lane, die, sm);
    else producerD<DP, CL, ST1, LEAN, XT>(a, &m2, &m4, P, lane, die, sm);
    return;
  }
  if (pipe == 0) consumerD<DP, RD, REL, FB, ST0, LEAN, DBG, XT>(a, P, warp, lane);
  else consumerD<DP, RD, REL, FB, ST1, LEAN, DBG, XT>(a, P, warp, lane);
}

// ---------------------------------------------------- attn_combo ac_kernels.cuh lines 1112-1198 (verbatim)
// k_merge11<W>: attn_hide's (ah_attn4.cu :711), k_merge5's arithmetic per element in the same order (bitwise).
// W = 0: plain launch. W = 1: PDL launch, thread 0 waits for the (r, c) arrival counter (attn_hide's m12).
// W = 2: W = 1 + every thread executes griddepcontrol.wait after its store, so the merge's completion implies the attention
//        grid's completion (cuFlow ownership rule 4, transitivity). W = 3: PDL launch, griddepcontrol.wait at entry, no counters.
// W = 4: PDL launch with no wait at all -- lab-only NEGATIVE control for the delayed-producer test (must fail under delay).
// W = 5: W = 1 + griddepcontrol.wait in the LAST CTA only: the grid still cannot complete before the attention grid, but early
//        CTAs do not hold their SM slot until the attention grid ends (W = 2 cost 5-7 us/layer in iteration 1, 960522).
template <int W>
__global__ void __launch_bounds__(512, 1) k_merge11(const float* part_o, const float* part_ml, int B, int nchunks, __nv_bfloat16* out,
                                                    const int* done, int target) {
  __shared__ float sm_m[kNPM][8], sm_l[kNPM][8], sfa[kNPM][8], sfb[kNPM][8];
  const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
  const int hp = h >> 1;
  const int c = ((hp ^ (hp >> 1)) & 1);
  int pos = 0;
  for (int q = 0; q < 4; ++q) if (c_cls[c][q] == hp) pos = q;
  const int w = 2 * pos + (h & 1);
  const int e = i & 3, tt = (i >> 2) & 3, mt = (i >> 4) & 3, gg = i >> 6;
  const int dim = 8 * gg + 2 * mt + (e >> 1), row = 2 * tt + (e & 1);
  const int np_ = nchunks * 2;
  if (W == 3) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (W == 1 || W == 2 || W == 5) {
    if (i == 0) {
      while (ld_acquire(done + r * 2 + c) < target) __nanosleep(256);
    }
    __syncthreads();
  }
  float oi[kNPM];
#pragma unroll
  for (int pi = 0; pi < kNPM; ++pi) {
    oi[pi] = 0.f;
    if (pi < np_) {
      const int ch = pi >> 1, s = pi & 1;
      const size_t q = ((((size_t)(ch * B + r) * 2 + c) * 2 + s) * kNcw + w);
      oi[pi] = __ldcg(part_o + q * 512 + i);
    }
  }
  for (int k = i; k < np_ * 16; k += 512) {
    const int pi = k >> 4, j = k & 15;
    const int ch = pi >> 1, s = pi & 1;
    const size_t q = ((((size_t)(ch * B + r) * 2 + c) * 2 + s) * kNcw + w);
    const float v = __ldcg(part_ml + q * 16 + j);
    if (j < 8) sm_m[pi][j] = v; else sm_l[pi][j - 8] = v;
  }
  __syncthreads();
  {
    const int wr = i >> 5, ln = i & 31;
    if (wr < 8) {
      float carry = -INFINITY;
      for (int base = 0; base < np_; base += 32) {
        const int pi = base + ln;
        const bool valid = pi < np_ && sm_l[pi][wr] > 0.f;
        const float mi = pi < np_ ? sm_m[pi][wr] : -INFINITY;
        float v = valid ? mi : -INFINITY;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const float u = __shfl_up_sync(0xffffffffu, v, o);
          if (ln >= o) v = fmaxf(v, u);
        }
        const float incl = fmaxf(carry, v);
        float prev = __shfl_up_sync(0xffffffffu, incl, 1);
        if (ln == 0) prev = carry;
        if (valid) {
          sfa[pi][wr] = exp2f(prev - incl);
          sfb[pi][wr] = exp2f(mi - incl);
        }
        carry = __shfl_sync(0xffffffffu, incl, 31);
      }
    }
  }
  __syncthreads();
  float L = 0.f, acc = 0.f;
#pragma unroll
  for (int pi = 0; pi < kNPM; ++pi) {
    if (pi < np_) {
      const float li = sm_l[pi][row];
      if (li > 0.f) {
        const float fa = sfa[pi][row], fb = sfb[pi][row];
        acc = __fmaf_rn(acc, fa, __fmul_rn(oi[pi], fb));
        L = __fmaf_rn(L, fa, __fmul_rn(li, fb));
      }
    }
  }
  out[((size_t)r * 128 + h * kG + row) * kD + dim] = __float2bfloat16(acc / L);
  if (W == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (W == 5 && blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) asm volatile("griddepcontrol.wait;" ::: "memory");
}

// ---------------------------------------------------- dielocal dl_attn.cu lines 90-170 (verbatim)
// ------------------------------------------------------------------------------------------------ latency probes
__device__ __forceinline__ long long clk_after(uint32_t v, long long prev) {
  long long t = prev;
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0x7fffffff;\n\t@p mov.u64 %0, %%clock64;\n\t}" : "+l"(t) : "r"(v) : "memory");
  return t;
}
__device__ __forceinline__ uint32_t ldcg(const uint8_t* q) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(q) : "memory");
  return v;
}
struct PG { int n; uint32_t g[8]; };
// Prober k (prober_idx[smid] == k) walks pages [p0 + k*np/K, p0 + (k+1)*np/K): TLB-warm with the page's last line, then probes
// line 0 of the listed 4 KiB granules; each address depends on the previous load's data, the clock read on this load's data.
__global__ void k_probe_pages(const uint8_t* base, long long p0, long long np, int K, const int* prober_idx, PG pg, int* claims,
                              uint32_t* lat, uint32_t zero) {
  if (threadIdx.x != 0) return;
  const int sm = (int)get_smid();
  if (sm >= 1024) return;
  const int k = prober_idx[sm];
  if (k < 0) return;
  if (atomicCAS(&claims[sm], 0, 1) != 0) return;
  const long long beg = p0 + np * k / K, end = p0 + np * (k + 1) / K;
  uint32_t v = 0;
  long long tp = 0;
  for (long long p = beg; p < end; ++p) {
    const uint8_t* pb = base + p * (2ll << 20);
    v = ldcg(pb + (2u << 20) - 64 + (v & zero));
    tp = clk_after(v, tp);
    for (int i = 0; i < pg.n; ++i) {
      v = ldcg(pb + (size_t)pg.g[i] * 4096u + (v & zero));
      const long long tn = clk_after(v, tp);
      lat[(size_t)(p - p0) * pg.n + i] = (uint32_t)(tn - tp);
      tp = tn;
    }
  }
}
// census: every SM s probes granules [g0, g0+n) of page (1 + 37 s) % np (pages [0, np) must have known parity)
__global__ void k_probe_census(const uint8_t* base, long long np, int g0, int n, int* claims, uint32_t* lat, uint32_t zero) {
  if (threadIdx.x != 0) return;
  const int sm = (int)get_smid();
  if (sm >= 1024) return;
  if (atomicCAS(&claims[sm], 0, 1) != 0) return;
  const uint8_t* pb = base + ((1ll + 37ll * sm) % np) * (2ll << 20);
  uint32_t v = ldcg(pb + (2u << 20) - 64);
  long long tp = clk_after(v, 0);
  for (int i = 0; i < n; ++i) {
    v = ldcg(pb + (size_t)(g0 + i) * 4096u + (v & zero));
    const long long tn = clk_after(v, tp);
    lat[(size_t)sm * n + i] = (uint32_t)(tn - tp);
    tp = tn;
  }
}
// pairs: SM `target` probes addresses a_i and a_i + delta (offsets from base), alternating; lat[2i], lat[2i+1]
__global__ void k_probe_pairs(const uint8_t* base, const long long* offs, int n, long long delta, int target, int* claims, uint32_t* lat,
                              uint32_t zero) {
  if (threadIdx.x != 0) return;
  const int sm = (int)get_smid();
  if (sm != target) return;
  if (atomicCAS(&claims[sm], 0, 1) != 0) return;
  uint32_t v = 0;
  long long tp = 0;
  for (int i = 0; i < n; ++i) {
    const uint8_t* a = base + offs[i];
    v = ldcg(a + 4096 - 64 + (v & zero));  // TLB / page warm (other granule, same 2 MiB page for 4 KiB-aligned a)
    tp = clk_after(v, tp);
    v = ldcg(a + (v & zero));
    long long tn = clk_after(v, tp);
    lat[2 * i] = (uint32_t)(tn - tp);
    tp = tn;
    v = ldcg(a + delta + (v & zero));
    tn = clk_after(v, tp);
    lat[2 * i + 1] = (uint32_t)(tn - tp);
    tp = tn;
  }
}
__global__ void k_census_sm(int* seen) { if (threadIdx.x == 0) seen[get_smid() & 1023] = 1; }
__global__ void k_flush(float* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = p[i] * 0.5f + 1.0f;
}


}  // namespace dep8_dielocal
