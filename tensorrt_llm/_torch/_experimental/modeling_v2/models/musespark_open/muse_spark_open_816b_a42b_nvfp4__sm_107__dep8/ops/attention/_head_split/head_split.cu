// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ctx_head_split's device helpers (C ABI, ctypes; HEAD_OFFLOAD.md section 10). Pool layout = FUSE's: sub-pages
// [S, 16 KV heads, 32 tokens, 64 B] e4m3 (32 KiB); one KV head of one sub-page is 2 KiB contiguous, a share of h heads
// (h = 1 or 2) h x 2 KiB at byte 2,048 x first_head. Measured in GEN r11 lab I rev 2 (OCI 1751024): gather + contiguous copy-engine push, O bitwise
// over 3 x 16 pipelined layers on 8 ranks; flags written by a one-thread kernel (cuStreamWriteValue32 refuses a peer's
// MNNVL word, OCI 1750130 / 1751024 diag) and waited by a stream memory op on the rank's own word (or a spin kernel).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

#define HS_ABI 2
static constexpr size_t kSub = 32768, kHead = 2048;
static thread_local cudaError_t g_last = cudaSuccess;

extern "C" int dep8_hs_abi() { return HS_ABI; }
extern "C" const char* dep8_hs_last_error() { return cudaGetErrorString(g_last); }

static int rc(cudaError_t e) { g_last = e; return (int)e; }

// Gather: `shares` shares of `share_heads` KV heads and `n` sub-pages each (compact order K0, V0, K1, V1, ...: sub[j] = the
// pool sub-page) into dst + share x stride + share_heads x 2 KiB x j. One launch for every share of a layer; `ctas` CTAs of
// 512 threads.
__global__ void dep8_hs_gather_kernel(char* __restrict__ dst, long long stride, const char* __restrict__ pool,
                                      const int32_t* __restrict__ sub, const int32_t* __restrict__ heads, int n, int shares,
                                      int share_heads) {
  const size_t piece_bytes = (size_t)share_heads * kHead;
  const int per = (int)(piece_bytes / sizeof(uint4));
  const long long total = (long long)shares * n * per;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const long long piece = i / per;
    const int w = (int)(i - piece * per);
    const int sh = (int)(piece / n), j = (int)(piece - (long long)sh * n);
    const uint4* src = reinterpret_cast<const uint4*>(pool + (size_t)sub[j] * kSub + (size_t)heads[sh] * kHead);
    reinterpret_cast<uint4*>(dst + sh * stride + (size_t)j * piece_bytes)[w] = __ldg(src + w);
  }
}

extern "C" int dep8_hs_gather(void* dst, long long stride, const void* pool, const void* sub, const void* heads, int n,
                              int shares, int ctas, void* stream, int share_heads) {
  if (n <= 0 || shares <= 0) return 0;
  if (share_heads != 1 && share_heads != 2) return rc(cudaErrorInvalidValue);
  dep8_hs_gather_kernel<<<ctas, 512, 0, (cudaStream_t)stream>>>((char*)dst, stride, (const char*)pool, (const int32_t*)sub,
                                                                  (const int32_t*)heads, n, shares, share_heads);
  return rc(cudaGetLastError());
}

// Contiguous / 2-D copy-engine copy (D2D or peer fabric).
extern "C" int dep8_hs_copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                              void* stream) {
  if (!height || !width) return 0;
  return rc(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, (cudaStream_t)stream));
}

// Flag write (any word, peer fabric included): after the stream's earlier work, fence, store, fence.
__global__ void dep8_hs_write_kernel(volatile unsigned* addr, unsigned value) {
  __threadfence_system();
  *addr = value;
  __threadfence_system();
}
extern "C" int dep8_hs_flag_write(void* addr, unsigned value, void* stream) {
  dep8_hs_write_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((volatile unsigned*)addr, value);
  return rc(cudaGetLastError());
}

// Flag wait on this rank's own word (*addr >= value): mode 0 = stream memory op (no SM), 1 = one-thread spin kernel.
__global__ void dep8_hs_spin_kernel(volatile unsigned* addr, unsigned value) {
  while (*addr < value) { __nanosleep(256); }
  __threadfence_system();
}
extern "C" int dep8_hs_flag_wait(void* addr, unsigned value, int mode, void* stream) {
  if (mode == 0) {
    CUresult r = cuStreamWaitValue32((CUstream)stream, (CUdeviceptr)addr, value, CU_STREAM_WAIT_VALUE_GEQ);
    g_last = r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
    return (int)r;
  }
  dep8_hs_spin_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((volatile unsigned*)addr, value);
  return rc(cudaGetLastError());
}

// Post-combine signal (captured into a breakable prefill graph segment: fixed parameters): one increment per forward.
__global__ void dep8_hs_signal_kernel(unsigned* addr) {
  __threadfence();
  atomicAdd(addr, 1u);
}
extern "C" int dep8_hs_signal(void* addr, void* stream) {
  dep8_hs_signal_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((unsigned*)addr);
  return rc(cudaGetLastError());
}
