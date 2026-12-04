// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// tep8x2_ep16 (ops/moe/twin_ep16.py): the expert exchange of two TP8 instances paired by the executor's twin lockstep.
// Ranks are numbered rank16 = instance * 8 + tp_rank; group g = instance g holds rows [g * R, (g + 1) * R) of the
// step's 2R rows. Every exchange is a Lamport protocol on fabric memory (payload as flag, sentinel word 0xFFFFFFFF,
// three buffers, the reader resets what it read); each kernel reads its buffer index from a device control word
// {index, arrivals} and the last CTA to finish advances it, so CUDA graphs replay safely in any order.
//
// k_disp16  the FP4 expert input (2,048 B), its block scales (256 B), the top-8 ids and the routing weights of this
//           group's R rows go to the same TP rank of the other group; both groups' 2R rows come back in group order.
//           FP4 bytes are carried with nibble 0xF (-6) as 0x8 and -0 as +0, so no 32-bit word of the payload equals
//           the sentinel; the receiver maps 0x8 back to 0xF (the only change: a -0 FP4 input element reads +0).
// k_place16 the step's EP16 placement over the 16-rank ring r' = 2 * tp_rank + instance (blocks of 16 experts; the
//           owner of block b is r' = b): built-in (every expert on its owner), ring (the balanced owner/successor
//           flow of ring_buddy_assign on 16 ranks), or table (an external balancer's per-layer tables). Writes this rank's ids in the TEP8 two-window stack's id space
//           ([own 32 | predecessor's 32], 255 = not here), the BF16 routing weights, and per row the bit mask of the
//           rank16s that hold a slot of it.
// k_fin16   the finalize: (1) every row with a slot here: the production per-rank partial (per-slot weight-first
//           RMSNorm, gains 1 + norm, routing weight, FP32 sum, BF16 with -0 -> +0) stored into the row owner's inbox;
//           (2) the owner (rank16 g * 8 + o owns rows o * R/8 .. of group g) adds its rows' sources in rank16 order in
//           FP32 -> BF16, one store to its group's multicast address; (3) every rank reads its group's R rows.
//           All CTAs resident (grid <= SM count, 512 threads, 1 CTA / SM).

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>

#define SENT 0xFFFFFFFFu
#define TIMEOUT_NS 60000000000ull  // 60 s: the two instances warm up (eager forwards between graph captures) at their own pace
#define PLACE_SLOTS_PER_THREAD 8  // k_place16's table pass: 2R rows * 8 slots <= 8 * 512 (2R <= 512)

namespace {

__device__ __forceinline__ uint4 ldv(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void stv(uint4* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ bool sent(const uint4& v) {
  return (v.x == SENT) | (v.y == SENT) | (v.z == SENT) | (v.w == SENT);
}
__device__ __forceinline__ uint4 sentv() { return make_uint4(SENT, SENT, SENT, SENT); }
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint4 waitv(const uint4* p, int* err) {
  uint4 v = ldv(p);
  if (!sent(v)) return v;
  unsigned long long t0 = gtime();
  unsigned n = 0;
  while (true) {
    v = ldv(p);
    if (!sent(v)) return v;
    if ((++n & 1023u) == 0u) {
      if (*reinterpret_cast<volatile int*>(err)) return v;
      if (gtime() - t0 > TIMEOUT_NS) {
        atomicExch(err, 1);
        return v;
      }
    }
  }
}
__device__ __forceinline__ void unpack8(float* f, const uint4& v) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 t = __bfloat1622float2(p[k]);
    f[2 * k] = t.x;
    f[2 * k + 1] = t.y;
  }
}
__device__ __forceinline__ void acc8(float* a, const uint4& v) {
  float f[8];
  unpack8(f, v);
#pragma unroll
  for (int k = 0; k < 8; ++k) a[k] += f[k];
}
__device__ __forceinline__ uint4 pack8(const float* a) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int k = 0; k < 4; ++k) p[k] = __floats2bfloat162_rn(a[2 * k], a[2 * k + 1]);
  return v;
}
__device__ __forceinline__ uint4 pack8_pub(const float* a) {
  uint4 v = pack8(a);
  uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint32_t lo = w[k] & 0xFFFFu, hi = w[k] >> 16;
    if (lo == 0x8000u) lo = 0;
    if (hi == 0x8000u) hi = 0;
    w[k] = lo | (hi << 16);
  }
  return v;
}
__device__ __forceinline__ int ctrl_begin(int* ctrl, int* sidx) {
  if (threadIdx.x == 0) *sidx = *reinterpret_cast<volatile int*>(ctrl);
  __syncthreads();
  return *sidx;
}
__device__ __forceinline__ void ctrl_end(int* ctrl, int b) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(ctrl + 1, 1) == (int)gridDim.x - 1) {
      ctrl[1] = 0;
      __threadfence();
      ctrl[0] = (b + 1) % 3;
    }
  }
}
// PDL: wait for the producer, then at once let the next kernel launch (it waits for this one's completion itself in
// griddepcontrol.wait before reading anything; every CTA of this grid is resident by the time the trigger fires, so a
// dependent occupying SMs early cannot starve this grid's own exchange waits).
__device__ __forceinline__ void pdl_wait(int pdl) {
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}
__device__ __forceinline__ void pdl_wait_only(int pdl) {
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
}
// FP4 transport coding: -0 (nibble 8) -> +0, then -6 (nibble F) -> 8; decode 8 -> F.
__device__ __forceinline__ uint32_t fp4_enc(uint32_t w) {
  uint32_t neg0 = ~(w ^ 0x88888888u);                       // bits set where the nibble equals 8 ...
  uint32_t is8 = neg0 & (neg0 >> 1) & (neg0 >> 2) & (neg0 >> 3) & 0x11111111u;
  w &= ~(is8 * 0x8u);                                       // 8 -> 0
  uint32_t isF = w & (w >> 1) & (w >> 2) & (w >> 3) & 0x11111111u;
  return w & ~(isF * 0x7u);                                 // F -> 8
}
__device__ __forceinline__ uint32_t fp4_dec(uint32_t w) {
  uint32_t m = ~(w ^ 0x88888888u);
  uint32_t is8 = m & (m >> 1) & (m >> 2) & (m >> 3) & 0x11111111u;
  return w | (is8 * 0x7u);                                  // 8 -> F
}
__device__ __forceinline__ uint4 fp4_enc4(uint4 v) {
  return make_uint4(fp4_enc(v.x), fp4_enc(v.y), fp4_enc(v.z), fp4_enc(v.w));
}
__device__ __forceinline__ uint4 fp4_dec4(uint4 v) {
  return make_uint4(fp4_dec(v.x), fp4_dec(v.y), fp4_dec(v.z), fp4_dec(v.w));
}

constexpr int DV = 148;  // dispatch vectors per row: FP4 128, scales 16, ids 2, weights 2

__global__ void __launch_bounds__(256) k_disp16(const uint4* __restrict__ fp4, const uint4* __restrict__ sf,
                                                const uint4* __restrict__ ids, const uint4* __restrict__ wts,
                                                unsigned long long dst0, unsigned long long recv0, long stride,
                                                uint4* fp4_2, uint4* sf_2, uint4* ids_2, uint4* wts_2, int R, int g,
                                                int* ctrl, int* err, int pdl) {
  __shared__ int sidx;
  pdl_wait(pdl);
  const int b = ctrl_begin(ctrl, &sidx);
  uint4* dst = reinterpret_cast<uint4*>(dst0 + b * stride);
  uint4* recv = reinterpret_cast<uint4*>(recv0 + b * stride);
  const long t = blockIdx.x * (long)blockDim.x + threadIdx.x, n = (long)gridDim.x * blockDim.x;
  const long tot = (long)R * DV;
  const int own = g * R, other = (1 - g) * R;
  for (long i = t; i < tot; i += n) {
    const int r = (int)(i / DV), v = (int)(i % DV);
    uint4 x;
    if (v < 128) {
      x = fp4[(long)r * 128 + v];
      fp4_2[(long)(own + r) * 128 + v] = x;
      x = fp4_enc4(x);
    } else if (v < 144) {
      x = sf[(long)r * 16 + v - 128];
      sf_2[(long)(own + r) * 16 + v - 128] = x;
    } else if (v < 146) {
      x = ids[(long)r * 2 + v - 144];
      ids_2[(long)(own + r) * 2 + v - 144] = x;
    } else {
      x = wts[(long)r * 2 + v - 146];
      wts_2[(long)(own + r) * 2 + v - 146] = x;
    }
    stv(dst + i, x);
  }
  for (long i = t; i < tot; i += n) {
    const int r = (int)(i / DV), v = (int)(i % DV);
    uint4 x = waitv(recv + i, err);
    recv[i] = sentv();
    if (v < 128) {
      fp4_2[(long)(other + r) * 128 + v] = fp4_dec4(x);
    } else if (v < 144) {
      sf_2[(long)(other + r) * 16 + v - 128] = x;
    } else if (v < 146) {
      ids_2[(long)(other + r) * 2 + v - 144] = x;
    } else {
      wts_2[(long)(other + r) * 2 + v - 146] = x;
    }
  }
  ctrl_end(ctrl, b);
}

// One CTA. ring = 0: built-in placement; 1: balanced owner/successor flow on the 16-ring.
// owner != nullptr (the TABLE partition, an external balancer's tables): expert e runs on ring rank owner[e] and, there,
// as local_tab[e] of that rank's stack; ring is ignored.
__global__ void __launch_bounds__(512) k_place16(const int* __restrict__ ids, const float* __restrict__ wts, int rows,
                                                 int my_lr, int my_inst, int ring, int* local_ids,
                                                 __nv_bfloat16* wbf16, int* mask, int pdl,
                                                 const int* __restrict__ owner, const int* __restrict__ local_tab,
                                                 int tile, int* e2p, int* p2t, int* c2b, int* c2m, int* nnc_out,
                                                 int* tnp_out) {
  __shared__ unsigned int pres[16];
  __shared__ int load[16];
  __shared__ int tmax;
  __shared__ int moved[16];
  __shared__ int ecnt[64], eoff[64];
  // With routing tables (tile > 0) the prerouted FC1 reads them in its prologue before its own wait: trigger it only
  // once they are written (below). Without, the dependent waits on this grid first: trigger at once.
  if (tile > 0) pdl_wait_only(pdl); else pdl_wait(pdl);
  const int tid = threadIdx.x, slots = rows * 8;
  const int me_r = 2 * my_lr + my_inst;
  if (tid < 16) pres[tid] = 0u;
  if (tid == 0) tmax = 0;
  if (tid < 64) ecnt[tid] = 0;
  for (int r = tid; r < rows; r += blockDim.x) mask[r] = 0;
  __syncthreads();
  if (owner != nullptr) ring = 0;
  if (ring) {
    for (int s = tid; s < slots; s += blockDim.x) {
      const int e = ids[s];
      atomicOr(&pres[e >> 4], 1u << (e & 15));
    }
    __syncthreads();
    if (tid < 16) load[tid] = __popc(pres[tid]);
    __syncthreads();
    // the smallest feasible target: every arc of n + 1 consecutive ranks absorbs its first n blocks, and D <= 16 T
    if (tid < 256) {
      const int r = tid >> 4, n = (tid & 15) + 1;  // arc of n blocks ending at r (n = 16: the whole ring)
      int s = 0;
      for (int k = 0; k < n; ++k) s += load[(r - k + 16) & 15];
      const int need = n == 16 ? (s + 15) / 16 : (s + n) / (n + 1);
      atomicMax(&tmax, need);
    }
    __syncthreads();
    if (tid < 16) {
      const int T = tmax;
      int x = 0, s = 0;
      for (int n = 1; n < 16; ++n) {
        s += load[(tid - n + 1 + 16) & 15];
        x = max(x, s - n * T);
      }
      moved[tid] = min(x, load[tid]);
    }
    __syncthreads();
  }
  // A slot's local id and, with tables, its arrival order at its expert stay in registers for the table pass: slot
  // k * 512 + tid of at most PLACE_SLOTS_PER_THREAD * 512 (the host keeps tables to 2R <= 512 rows).
  int my_local[PLACE_SLOTS_PER_THREAD], my_order[PLACE_SLOTS_PER_THREAD];
#pragma unroll
  for (int k = 0; k < PLACE_SLOTS_PER_THREAD; ++k) my_local[k] = 255;
  for (int s = tid, k = 0; s < slots; s += blockDim.x, ++k) {
    const int e = ids[s], blk = e >> 4, i = e & 15;
    int exec = blk;
    if (ring) {
      const int above = __popc(pres[blk] >> (i + 1));  // present experts of the block above this one
      if (above < moved[blk]) exec = (blk + 1) & 15;
    }
    int local = 255;
    if (owner != nullptr) {
      exec = owner[e];
      if (exec == me_r) local = local_tab[e] < 0 ? 255 : local_tab[e];
    } else if (exec == me_r) {
      if (blk == me_r) {
        local = 16 * my_inst + i;  // own TEP8 block, its half of this instance
      } else {                     // the ring predecessor's block
        local = my_inst ? i : 48 + i;
      }
    }
    local_ids[s] = local;
    wbf16[s] = __float2bfloat16_rn(wts[s]);
    atomicOr(reinterpret_cast<unsigned int*>(mask) + (s >> 3), 1u << ((exec & 1) * 8 + (exec >> 1)));
    if (tile > 0 && k < PLACE_SLOTS_PER_THREAD) {
#pragma unroll
      for (int kk = 0; kk < PLACE_SLOTS_PER_THREAD; ++kk) {  // static register indexing
        if (kk == k) {
          my_local[kk] = local;
          my_order[kk] = local < 64 ? atomicAdd(&ecnt[local], 1) : 0;
        }
      }
    }
  }
  if (tile <= 0) return;
  // The routing tables of the 64-expert window call (as ring_buddy_assign's META): per local expert its slot count,
  // tiles of `tile` rows laid out expert after expert; a slot's row = its expert's first row + its arrival order.
  __syncthreads();
  if (tid < 32) {  // exclusive scan of the experts' tile counts: lane l holds experts 2l and 2l + 1
    const int t0 = (ecnt[2 * tid] + tile - 1) / tile, t1 = (ecnt[2 * tid + 1] + tile - 1) / tile;
    int incl = t0 + t1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += y;
    }
    const int excl = incl - t0 - t1;
    eoff[2 * tid] = excl;
    eoff[2 * tid + 1] = excl + t0;
    if (tid == 31) {
      *nnc_out = incl;
      *tnp_out = incl * tile;
    }
  }
  __syncthreads();
  if (tid < 64) {
    const int tiles = (ecnt[tid] + tile - 1) / tile;
    for (int t = 0; t < tiles; ++t) {
      const int cta = eoff[tid] + t;
      c2b[cta] = tid;
      c2m[cta] = min((cta + 1) * tile, eoff[tid] * tile + ecnt[tid]);
    }
  }
#pragma unroll
  for (int k = 0; k < PLACE_SLOTS_PER_THREAD; ++k) {
    const int s = tid + k * blockDim.x;
    if (s < slots) {
      const int l = my_local[k];
      if (l < 64) {
        const int row = eoff[l] * tile + my_order[k];
        e2p[s] = row;
        p2t[row] = s >> 3;
      } else {
        e2p[s] = -1;
      }
    }
  }
  if (pdl) {
    __syncthreads();
    __threadfence();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}

__global__ void __launch_bounds__(512) k_fin16(const uint4* __restrict__ gemm, int row_stride_v, int nrows,
                                               const int* __restrict__ idx, const float* __restrict__ wts,
                                               const uint4* __restrict__ norm, const int* __restrict__ mask,
                                               const unsigned long long* __restrict__ in1_0, long stride1,
                                               unsigned long long my1_0, unsigned long long mc2_0,
                                               unsigned long long my2_0, long stride2, uint4* out, int R, int me,
                                               float eps, int* ctrl, int* err, int pdl) {
  constexpr int W = 16, T = 8;
  __shared__ float wsum[16][8];
  __shared__ float sums[8];
  __shared__ int sidx;
  pdl_wait(pdl);
  const int b = ctrl_begin(ctrl, &sidx);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = R / T, G2 = 2 * R;
  float g[8];
  unpack8(g, norm[tid]);
#pragma unroll
  for (int e = 0; e < 8; ++e) g[e] += 1.0f;
  for (int x = blockIdx.x; x < G2; x += gridDim.x) {
    if (!((mask[x] >> me) & 1)) continue;
    float y[8][8];
    int valid[8];
    float w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int id = idx[x * 8 + k];
      valid[k] = (id >= 0) & (id < nrows);
      w[k] = wts[x * 8 + k];
      uint4 v = valid[k] ? gemm[(long)id * row_stride_v + tid] : make_uint4(0, 0, 0, 0);
      unpack8(y[k], v);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const float a = y[k][e] * g[e], c = y[k][e + 1] * g[e + 1];
        ss = ss + a * a + c * c;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) wsum[warp][k] = ss;
    }
    __syncthreads();
    if (tid < 8) {
      float t = 0.f;
      for (int qq = 0; qq < 16; ++qq) t = t + wsum[qq][tid];
      sums[tid] = t;
    }
    __syncthreads();
    float r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float scale = valid[k] ? w[k] * rsqrtf(sums[k] / 4096.0f + eps) : 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) r[e] = r[e] + scale * (y[k][e] * g[e]);
    }
    const int gg = x / R, lr = x % R, o = lr / q, j = lr % q;
    uint4* dst = reinterpret_cast<uint4*>(in1_0[gg * T + o] + b * stride1);
    stv(dst + ((long)j * W + me) * 512 + tid, pack8_pub(r));
    __syncthreads();
  }
  uint4* my1 = reinterpret_cast<uint4*>(my1_0 + b * stride1);
  uint4* mc2 = reinterpret_cast<uint4*>(mc2_0 + b * stride2);
  uint4* my2 = reinterpret_cast<uint4*>(my2_0 + b * stride2);
  const long t = blockIdx.x * (long)blockDim.x + tid, n = (long)gridDim.x * blockDim.x;
  const int gme = me / T, ome = me % T;
  for (long i = t; i < (long)q * 512; i += n) {
    const int j = (int)(i >> 9), h = (int)(i & 511);
    const int m = mask[gme * R + ome * q + j];
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < W; ++s) {
      if (!((m >> s) & 1)) continue;
      uint4* p = my1 + ((long)j * W + s) * 512 + h;
      const uint4 v = waitv(p, err);
      acc8(a, v);
      *p = sentv();
    }
    stv(mc2 + ((long)ome * q + j) * 512 + h, pack8(a));
  }
  for (long i = t; i < (long)R * 512; i += n) {
    const uint4 v = waitv(my2 + i, err);
    out[i] = v;
    my2[i] = sentv();
  }
  ctrl_end(ctrl, b);
}

template <typename K, typename... A>
void launch(K kernel, int grid, int block, bool pdl, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess, "twin_ep16 launch failed");
}

}  // namespace

void disp16(torch::Tensor fp4, torch::Tensor sf, torch::Tensor ids, torch::Tensor wts, int64_t dst0, int64_t recv0,
            int64_t stride, torch::Tensor fp4_2, torch::Tensor sf_2, torch::Tensor ids_2, torch::Tensor wts_2,
            int64_t R, int64_t g, torch::Tensor ctrl, torch::Tensor err, int64_t grid, int64_t pdl) {
  launch(k_disp16, (int)grid, 256, pdl != 0, reinterpret_cast<const uint4*>(fp4.data_ptr()),
         reinterpret_cast<const uint4*>(sf.data_ptr()), reinterpret_cast<const uint4*>(ids.data_ptr()),
         reinterpret_cast<const uint4*>(wts.data_ptr()), (unsigned long long)dst0, (unsigned long long)recv0,
         (long)stride, reinterpret_cast<uint4*>(fp4_2.data_ptr()), reinterpret_cast<uint4*>(sf_2.data_ptr()),
         reinterpret_cast<uint4*>(ids_2.data_ptr()), reinterpret_cast<uint4*>(wts_2.data_ptr()), (int)R, (int)g,
         ctrl.data_ptr<int>(), err.data_ptr<int>(), (int)pdl);
}

void place16(torch::Tensor ids, torch::Tensor wts, int64_t rows, int64_t my_lr, int64_t my_inst, int64_t ring,
             torch::Tensor local_ids, torch::Tensor wbf16, torch::Tensor mask, int64_t pdl, int64_t owner,
             int64_t local_tab, int64_t tile, int64_t e2p, int64_t p2t, int64_t c2b, int64_t c2m, int64_t nnc,
             int64_t tnp) {
  launch(k_place16, 1, 512, pdl != 0, (const int*)ids.data_ptr<int>(), (const float*)wts.data_ptr<float>(), (int)rows,
         (int)my_lr, (int)my_inst, (int)ring, local_ids.data_ptr<int>(),
         reinterpret_cast<__nv_bfloat16*>(wbf16.data_ptr()), mask.data_ptr<int>(), (int)pdl,
         reinterpret_cast<const int*>(owner), reinterpret_cast<const int*>(local_tab), (int)tile,
         reinterpret_cast<int*>(e2p), reinterpret_cast<int*>(p2t), reinterpret_cast<int*>(c2b),
         reinterpret_cast<int*>(c2m), reinterpret_cast<int*>(nnc), reinterpret_cast<int*>(tnp));
}

void fin16(torch::Tensor gemm, int64_t row_stride_v, int64_t nrows, torch::Tensor idx, torch::Tensor wts,
           torch::Tensor norm, torch::Tensor mask, torch::Tensor in1_0, int64_t stride1, int64_t my1_0, int64_t mc2_0,
           int64_t my2_0, int64_t stride2, torch::Tensor out, int64_t R, int64_t me, double eps, torch::Tensor ctrl,
           torch::Tensor err, int64_t grid, int64_t pdl) {
  launch(k_fin16, (int)grid, 512, pdl != 0, reinterpret_cast<const uint4*>(gemm.data_ptr()), (int)row_stride_v,
         (int)nrows, (const int*)idx.data_ptr<int>(), (const float*)wts.data_ptr<float>(),
         reinterpret_cast<const uint4*>(norm.data_ptr()), (const int*)mask.data_ptr<int>(),
         reinterpret_cast<const unsigned long long*>(in1_0.data_ptr()), (long)stride1, (unsigned long long)my1_0,
         (unsigned long long)mc2_0, (unsigned long long)my2_0, (long)stride2, reinterpret_cast<uint4*>(out.data_ptr()),
         (int)R, (int)me, (float)eps, ctrl.data_ptr<int>(), err.data_ptr<int>(), (int)pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("disp16", &disp16);
  m.def("place16", &place16);
  m.def("fin16", &fin16);
}
