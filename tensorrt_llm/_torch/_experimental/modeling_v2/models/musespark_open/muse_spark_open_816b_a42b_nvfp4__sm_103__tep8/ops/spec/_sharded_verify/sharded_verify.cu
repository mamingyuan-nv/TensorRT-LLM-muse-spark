/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Rejection sampling of a decode step's verify rows from the ranks' vocabulary shards
// (ops/spec/sharded_verify.py).
//
// The built-in verify gathers the LM head's eight [rows, shard] BF16 shards into the
// [rows, vocab] row, applies the soft cap (FP32), computes the target distribution of
// every row with fusedSamplingKernel<float, BLOCK, false, true> (BLOCK 1024 up to 128
// rows, 512 above) and runs flashinfer's ChainSpeculativeSampling (1024 threads, VEC 4,
// deterministic) on it and on the slot-indexed draft distributions. Under top-k (k <=
// kMaxTopK, no top-p, no min-p) the target distribution of a row is zero outside its
// kept set {w >= w_(k)}, w = __expf(scaled logit - row max), and every quantity the two
// kernels derive from the row depends only on the kept elements:
//
//   * the kept mass is a cub block reduce over per-thread sums, thread t owning the
//     elements 4 (t + BLOCK j) + {0..3} in that order; every other element adds +0;
//   * the probabilities are w * (1 / kept mass) on the kept set and +0 elsewhere;
//   * the chain kernel reads one target and one draft probability per drafted position,
//     and on the rejected (or bonus) position the residual relu(target - draft), which
//     is +0 outside the kept set; its block sums, the running sum over 4096-element
//     chunks, the uniform's scale and the deterministic inclusive scan of the crossing
//     chunk see +0 everywhere else, and x + 0 == x exactly.
//
// svSelect (one CTA per row, on every rank) finds the row's k-th largest BF16 logit of
// this rank's shard by an order-preserving 16-bit key (radix select, ties included) and
// publishes every element at or above it, in index order, with the largest key below
// it, into every rank's copy of a multicast exchange buffer. The soft cap, the scaling
// and __expf are monotone non-decreasing in the key (checked over every BF16 value and
// every FP32 exponent argument by the tests), so a shard's unpublished elements weigh at
// most w(next key): when that is below the row's global threshold the published sets
// hold the whole kept set. svVerify (one 1024-thread CTA per request, on every rank,
// redundantly) reads the eight shards' candidates of the request's rows, recomputes the
// capped logits, the row max, w and the k-th largest w, checks the bound above, and runs
// the target kernel's kept-mass reduction and the chain kernel's acceptance, residual
// reductions, Philox draws and scan on the kept elements: the per-thread folds with
// cub::ThreadReduce, every 32-thread group with cub::WarpReduce and the block's
// sequential fold of the warp aggregates, as the block reduces do, skipping only groups
// that are entirely +0. The tokens and counts are the built-in ones bit for bit.
//
// A row is flagged (status word, and its request takes the fallback written below)
// when it cannot be served exactly: a shard with more than kCap elements at or above its
// cut, a kept set larger than kKeptMax, a tie of w across a shard's cut, sampling
// parameters outside top-k <= kMaxTopK (no top-p / min-p), or a CUDA-graph padding
// request (whose tokens nobody reads).
//
// Exchange protocol (as the vocabulary-parallel head's): every word of every rank's
// copy holds the sentinel between calls; svSelect stores through the multicast address
// (or into the plain buffers it is given), svVerify polls its own copy word by word and
// resets every word it read. A peer stores into this copy again only in a later call,
// after a collective of the group that this rank joins only once this call's svVerify
// has completed.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <curand_kernel.h>

// The shipped fused sampler's kernel body (ops/spec/_head_sampler: the library's sources), for the filtered rows.
#include "fusedSamplingKernelsCommon.cuh"
// Its multi-CTA family (calls of at most kSmallBatchSplitMaxRows rows), for the filtered rows of such calls.
#include "fusedSamplingMultiCta.cuh"

#include <cfloat>
#include <cstdint>
#include <optional>

namespace musespark_sv
{

constexpr uint32_t kSentinel = 0xFFFFFFFFu;
//! Candidates one rank publishes per row.
constexpr int kCap = 128;
//! Largest top-k served.
constexpr int kMaxTopK = 64;
//! Largest kept set (k plus ties at the threshold) served.
constexpr int kKeptMax = 256;
//! Words of one (rank, row) block of the exchange: 2 header words, 2 words per candidate,
//! padded to 16 bytes.
constexpr int kHeaderWords = 2;
constexpr int kBlockWords = ((kHeaderWords + 2 * kCap) + 3) / 4 * 4;
//! Most verify rows per request (K + 1).
constexpr int kMaxRowsPerRequest = 8;
//! Most ranks.
constexpr int kMaxRanks = 8;
//! Threads of svSelect.
constexpr int kSelectThreads = 512;
constexpr int kSelectWarps = kSelectThreads / 32;
//! Distances below a row's largest key svSelect histograms first (key units).
constexpr int kWindow = 1024;
constexpr uint32_t kNoKey = 0xFFFFFFFFu;
//! Threads of svVerify: flashinfer's sampling block on compute capability >= 8.
constexpr int kVerifyThreads = 1024;
//! Elements per thread per chunk in the chain kernel (gcd(16 / sizeof(float), vocab)).
constexpr int kVec = 4;
constexpr int kChunk = kVerifyThreads * kVec;
//! Most 4096-element chunks of a vocabulary row.
constexpr int kMaxChunks = 64;
//! The fused sampler's zero-temperature stand-in.
constexpr float kTempEpsilon = 1e-6f;

// Header word 0: count | flags << 16.
constexpr uint32_t kFlagOverflow = 1u;
constexpr uint32_t kFlagUnsupported = 2u;
constexpr uint32_t kFlagPadding = 4u;
constexpr uint32_t kFlagHasNext = 8u;
constexpr uint32_t kFlagNaN = 16u;

// Status words.
constexpr int kStatusFlaggedRows = 0;
constexpr int kStatusPaddingRequests = 1;
constexpr int kStatusTimeout = 2;
constexpr int kStatusFilteredRows = 3;
constexpr int kStatusWords = 4;
constexpr int kDebugRequestWords = 16;
//! The forced acceptance's hash strides (interface.py ``_FORCE_ACCEPT_RNG_COUNTER_STRIDE`` / ``_SLOT_STRIDE``).
constexpr long long kForceCounterStride = 6007;
constexpr long long kForceSlotStride = 1009;

//! The soft cap's three FP32 constants (ATen's: m, fp32(1) / fp32(cap), cap).
struct Cap
{
    float multiplier;
    float invCap;
    float cap;
};

//! The torch chain logits.float() * m, / cap, tanh, cap * t, statement for statement.
__device__ __forceinline__ float capOf(float x, Cap const& c)
{
    float y = __fmul_rn(x, c.multiplier);
    y = __fmul_rn(y, c.invCap);
    y = tanhf(y);
    return __fmul_rn(c.cap, y);
}

//! An order-preserving 16-bit key of a BF16 value (greater key, greater value; -0 < +0).
__device__ __forceinline__ uint32_t keyOf(uint16_t bits)
{
    return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u);
}

__device__ __forceinline__ uint16_t bitsOf(uint32_t key)
{
    return static_cast<uint16_t>((key & 0x8000u) ? (key & 0x7FFFu) : (~key & 0xFFFFu));
}

__device__ __forceinline__ float valueOfKey(uint32_t key)
{
    return __uint_as_float(static_cast<uint32_t>(bitsOf(key)) << 16);
}

__device__ __forceinline__ bool isNanKey(uint32_t key)
{
    uint16_t const b = bitsOf(key);
    return (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u;
}

__device__ __forceinline__ uint32_t loadRelaxedSys(uint32_t const* address)
{
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ uint2 loadRelaxedSys2(uint2 const* address)
{
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
    return v;
}

//! Whether request `req`'s verify rows carry a filter, by the fused sampler's own test (loadRowParams):
//! top-k with 0 < k < vocab, top-p below 1 or min-p above 0, on any of its rows. Called by every lane of a warp:
//! lane j tests row j (its three loads issued together, the tests combined without short circuits) and the warp
//! votes, so the answer costs one memory latency.
__device__ __forceinline__ bool requestFiltered(
    int const* topKs, float const* topPs, float const* minPs, int req, int rowsPerRequest, int vocab)
{
    int const lane = threadIdx.x & 31;
    bool mine = false;
    if (lane < rowsPerRequest)
    {
        int const row = req * rowsPerRequest + lane;
        int const k = __ldg(topKs + row);
        float const tp = __ldg(topPs + row);
        float const mp = __ldg(minPs + row);
        mine = ((k > 0) & (k < vocab)) | (tp < 1.0f) | (mp > 0.0f);
    }
    return __any_sync(0xffffffffu, mine);
}

__device__ __forceinline__ uint64_t globalTimerNs()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __noinline__ void pollTimedOut(int* status)
{
    atomicAdd(status + kStatusTimeout, 1);
    __threadfence_system();
    __trap();
}

//! Spin until the word at `address` is not the sentinel; returns it.
__device__ __forceinline__ uint32_t await(uint32_t const* address, int* status, uint64_t timeoutNs)
{
    uint64_t start = 0;
    for (int spins = 0;; ++spins)
    {
        uint32_t const v = loadRelaxedSys(address);
        if (v != kSentinel)
        {
            return v;
        }
        if (spins == 64)
        {
            start = globalTimerNs();
        }
        if (spins >= 64)
        {
            __nanosleep(64);
            if (globalTimerNs() - start > timeoutNs)
            {
                pollTimedOut(status);
            }
        }
    }
}

//! Spin until neither word of the 8-byte pair at `address` is the sentinel; returns them.
__device__ __forceinline__ uint2 await2(uint32_t const* address, int* status, uint64_t timeoutNs)
{
    uint64_t start = 0;
    for (int spins = 0;; ++spins)
    {
        uint2 v;
        asm volatile("ld.relaxed.sys.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
        if (v.x != kSentinel && v.y != kSentinel)
        {
            return v;
        }
        if (spins == 64)
        {
            start = globalTimerNs();
        }
        if (spins >= 64)
        {
            __nanosleep(64);
            if (globalTimerNs() - start > timeoutNs)
            {
                pollTimedOut(status);
            }
        }
    }
}

__device__ __forceinline__ void gridDependencyWait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void gridDependencyTrigger()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

struct MaxU32
{
    __device__ __forceinline__ uint32_t operator()(uint32_t a, uint32_t b) const
    {
        return a > b ? a : b;
    }
};

struct SelectParams
{
    __nv_bfloat16 const* local; //!< [rows, shard] (row stride localStride)
    long long localStride;
    int rows;
    int shard;
    int rank;
    int rowsPerRequest;
    int maxRows;
    int vocab;
    int const* topKs; //!< [rows]
    float const* topPs;
    float const* minPs;
    long long const* slotIds; //!< [requests] or null
    long long dummySlot;      //!< <= 0: no padding requests
    uint32_t* publish[2];     //!< exchange bases (multicast and/or plain)
    int numPublish;
    long long* forceCounter;  //!< the forced acceptance's draw counter, bumped once per call; null: none
};

__device__ __forceinline__ uint32_t* blockOf(uint32_t* base, int maxRows, int rank, int row)
{
    return base + (static_cast<long long>(rank) * maxRows + row) * kBlockWords;
}

//! One CTA per row: this rank's candidates of the row (every element at or above the
//! k-th largest key, ties included, in index order) and the largest key below them.
__global__ void __launch_bounds__(kSelectThreads) svSelectKernel(SelectParams p)
{
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* const keys = reinterpret_cast<uint16_t*>(smem);
    int* const hist = reinterpret_cast<int*>(smem + ((p.shard * 2 + 15) / 16) * 16);
    __shared__ int sHist1[256];
    __shared__ int sHist2[256];
    __shared__ uint32_t sKstar;
    __shared__ int sCountAbove;
    __shared__ int sCount;
    __shared__ uint32_t sFlags;
    using BlockScan = cub::BlockScan<int, kSelectThreads>;
    using BlockReduceU = cub::BlockReduce<uint32_t, kSelectThreads>;
    __shared__ union
    {
        typename BlockScan::TempStorage scan;
        typename BlockReduceU::TempStorage reduce;
    } temp;
    __shared__ uint32_t sNext;
    __shared__ int sNan;
    __shared__ uint32_t sMaxKey;
    __shared__ __align__(16) int sWin[kWindow];

    int const row = blockIdx.x;
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;

    gridDependencyWait();

    if (p.forceCounter != nullptr && row == 0 && tid == 0)
    {
        // The forced acceptance's per-call counter bump (``_force_accept_rng_counter += 1``); verify reads it.
        p.forceCounter[0] += 1;
    }

    int const k = p.topKs[row];
    bool const supported = k > 0 && k <= kMaxTopK && k < p.vocab && !(p.topPs[row] < 1.0f) && !(p.minPs[row] > 0.0f);
    bool padding = false;
    if (p.slotIds != nullptr && p.dummySlot > 0)
    {
        padding = p.slotIds[row / p.rowsPerRequest] == p.dummySlot;
    }
    if (!supported || padding)
    {
        if (tid == 0)
        {
            uint32_t const flags = (supported ? 0u : kFlagUnsupported) | (padding ? kFlagPadding : 0u);
            for (int i = 0; i < p.numPublish; ++i)
            {
                uint32_t* const b = blockOf(p.publish[i], p.maxRows, p.rank, row);
                b[1] = 0u;
                b[0] = flags << 16;
            }
        }
        gridDependencyTrigger();
        return;
    }

    // Load the row as keys and find its largest key.
    if (tid < kWindow / 4)
    {
        reinterpret_cast<int4*>(sWin)[tid] = make_int4(0, 0, 0, 0);
    }
    if (tid == 0)
    {
        sNan = 0;
    }
    __nv_bfloat16 const* const src = p.local + static_cast<long long>(row) * p.localStride;
    bool sawNan = false;
    uint32_t localMax = 0u;
    int const vecs = p.shard / 8;
    for (int v = tid; v < vecs; v += kSelectThreads)
    {
        uint4 const packed = reinterpret_cast<uint4 const*>(src)[v];
        uint32_t const w[4] = {packed.x, packed.y, packed.z, packed.w};
        uint4 out;
        uint32_t* const o = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            uint32_t const lo = keyOf(static_cast<uint16_t>(w[j] & 0xFFFFu));
            uint32_t const hi = keyOf(static_cast<uint16_t>(w[j] >> 16));
            o[j] = lo | (hi << 16);
            localMax = max(localMax, max(lo, hi));
            sawNan |= isNanKey(lo) || isNanKey(hi);
        }
        reinterpret_cast<uint4*>(keys)[v] = out;
    }
    for (int i = vecs * 8 + tid; i < p.shard; i += kSelectThreads)
    {
        uint32_t const key = keyOf(reinterpret_cast<uint16_t const*>(src)[i]);
        keys[i] = static_cast<uint16_t>(key);
        localMax = max(localMax, key);
        sawNan |= isNanKey(key);
    }
    if (sawNan)
    {
        sNan = 1;
    }
    uint32_t const rowMax = BlockReduceU(temp.reduce).Reduce(localMax, MaxU32());
    if (tid == 0)
    {
        sMaxKey = rowMax;
    }
    __syncthreads();
    uint32_t const maxKey = sMaxKey;
    // Histogram of the distance below the largest key, over the elements within kWindow of it:
    // the k-th largest key is almost always among them, and they are few (no atomic contention).
    for (int i = tid; i < p.shard; i += kSelectThreads)
    {
        uint32_t const d = maxKey - keys[i];
        if (d < kWindow)
        {
            atomicAdd(&sWin[d], 1);
        }
    }
    __syncthreads();
    if (warp == 0)
    {
        // Smallest distance d with count(distance <= d) >= k: kWindow / 32 bins per lane, prefix over lanes.
        constexpr int kPer = kWindow / 32;
        int local = 0;
#pragma unroll 8
        for (int j = 0; j < kPer; ++j)
        {
            local += sWin[lane * kPer + j];
        }
        int incl = local;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            int const other = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off)
            {
                incl += other;
            }
        }
        int const before = incl - local;
        if (lane == 0)
        {
            sKstar = kNoKey;
        }
        __syncwarp();
        if (before < k && incl >= k)
        {
            int run = before;
            for (int j = 0; j < kPer; ++j)
            {
                int const d = lane * kPer + j;
                run += sWin[d];
                if (run >= k)
                {
                    sKstar = maxKey - static_cast<uint32_t>(d);
                    sCount = run;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (sKstar == kNoKey)
    {
        // Fewer than k elements within kWindow of the largest key: the full two-pass radix select.
        for (int i = tid; i < kSelectWarps * 256; i += kSelectThreads)
        {
            hist[i] = 0;
        }
        if (tid < 256)
        {
            sHist2[tid] = 0;
        }
        __syncthreads();
        int* const myHist = hist + warp * 256;
        for (int i = tid; i < p.shard; i += kSelectThreads)
        {
            atomicAdd(&myHist[keys[i] >> 8], 1);
        }
        __syncthreads();
        if (tid < 256)
        {
            int total = 0;
#pragma unroll
            for (int c = 0; c < kSelectWarps; ++c)
            {
                total += hist[c * 256 + tid];
            }
            sHist1[tid] = total;
        }
        __syncthreads();
        // The bucket holding the k-th largest key: warp 0, 8 buckets per lane, suffix sums.
        if (warp == 0)
        {
            int local = 0;
    #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                local += sHist1[lane * 8 + j];
            }
            // inclusive suffix over lanes (lane L: buckets >= 8 L)
            int suffix = local;
    #pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const other = __shfl_down_sync(0xffffffffu, suffix, off);
                if (lane + off < 32)
                {
                    suffix += other;
                }
            }
            int const above = suffix - local; // buckets >= 8 (L + 1)
            // Largest bucket b with count(>= b) >= k: in lane L's range when above < k <= suffix.
            if (above < k && suffix >= k)
            {
                int run = above;
                for (int j = 7; j >= 0; --j)
                {
                    int const b = lane * 8 + j;
                    if (run + sHist1[b] >= k)
                    {
                        sKstar = static_cast<uint32_t>(b) << 8;
                        sCountAbove = run;
                        break;
                    }
                    run += sHist1[b];
                }
            }
        }
        __syncthreads();
        uint32_t const b1 = sKstar >> 8;
        for (int i = tid; i < p.shard; i += kSelectThreads)
        {
            uint32_t const key = keys[i];
            if ((key >> 8) == b1)
            {
                atomicAdd(&sHist2[key & 0xFFu], 1);
            }
        }
        __syncthreads();
        if (warp == 0)
        {
            int const base = sCountAbove;
            int local = 0;
    #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                local += sHist2[lane * 8 + j];
            }
            int suffix = local;
    #pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const other = __shfl_down_sync(0xffffffffu, suffix, off);
                if (lane + off < 32)
                {
                    suffix += other;
                }
            }
            int const above = base + suffix - local;
            if (above < k && base + suffix >= k)
            {
                int run = above;
                for (int j = 7; j >= 0; --j)
                {
                    int const b = lane * 8 + j;
                    if (run + sHist2[b] >= k)
                    {
                        sKstar = (b1 << 8) | static_cast<uint32_t>(b);
                        sCount = run + sHist2[b];
                        break;
                    }
                    run += sHist2[b];
                }
            }
        }
        __syncthreads();
    }
    uint32_t const kstar = sKstar;
    int const countGe = sCount;

    // Index-ordered compaction over contiguous segments, and the largest key below kstar.
    int const seg = (p.shard + kSelectThreads - 1) / kSelectThreads;
    int const begin = min(tid * seg, p.shard);
    int const end = min(begin + seg, p.shard);
    int mine = 0;
    uint32_t below = 0u;
    bool hasBelow = false;
    for (int i = begin; i < end; ++i)
    {
        uint32_t const key = keys[i];
        if (key >= kstar)
        {
            ++mine;
        }
        else if (!hasBelow || key > below)
        {
            below = key;
            hasBelow = true;
        }
    }
    int offset = 0;
    BlockScan(temp.scan).ExclusiveSum(mine, offset);
    __syncthreads();
    uint32_t const belowKey = hasBelow ? below + 1u : 0u; // 0: none
    uint32_t const nextPlus = BlockReduceU(temp.reduce).Reduce(belowKey, MaxU32());
    if (tid == 0)
    {
        sNext = nextPlus;
    }
    int const vocabBase = p.rank * p.shard;
    for (int i = 0; i < p.numPublish; ++i)
    {
        uint32_t* const blk = blockOf(p.publish[i], p.maxRows, p.rank, row);
        int slot = offset;
        for (int e = begin; e < end && slot < kCap; ++e)
        {
            uint32_t const key = keys[e];
            if (key >= kstar)
            {
                blk[kHeaderWords + 2 * slot] = static_cast<uint32_t>(vocabBase + e);
                blk[kHeaderWords + 2 * slot + 1] = key;
                ++slot;
            }
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        uint32_t flags = 0u;
        if (countGe > kCap)
        {
            flags |= kFlagOverflow;
        }
        if (sNan)
        {
            flags |= kFlagNaN;
        }
        uint32_t const np = sNext;
        if (np != 0u)
        {
            flags |= kFlagHasNext;
        }
        uint32_t const w1 = kstar | ((np != 0u ? np - 1u : 0u) << 16);
        uint32_t const w0 = static_cast<uint32_t>(min(countGe, kCap)) | (flags << 16);
        for (int i = 0; i < p.numPublish; ++i)
        {
            uint32_t* const blk = blockOf(p.publish[i], p.maxRows, p.rank, row);
            blk[1] = w1;
            blk[0] = w0;
        }
    }
    gridDependencyTrigger();
}

struct VerifyParams
{
    uint32_t* copy; //!< this rank's exchange copy (read and reset)
    int ranks;
    int maxRows;
    int requests;
    int rowsPerRequest; //!< K + 1
    int vocab;
    int probsBlock; //!< the target kernel's block: 1024 (<= 128 rows) or 512
    Cap cap;
    float const* temperatures; //!< [rows]
    int const* topKs;
    int const* draftTokens; //!< [requests, K]
    float const* draftProbs; //!< [slots, maxDraft, vocab]
    long long draftSlotStride;
    long long draftStepStride;
    long long const* slotIds; //!< [requests]
    long long dummySlot;
    unsigned long long const* seedArr; //!< [>= 1]
    unsigned long long const* offsetArr;
    int* outputTokens; //!< [requests, K + 1]
    int* outputAccepted; //!< [requests] (accepted_token_num, as the chain kernel accumulates it)
    int* outputEmitted;  //!< [requests] emitted draft tokens + 1
    int* status;
    unsigned long long timeoutNs;
    // Debug: [rows, kKeptMax] kept (index, probability) and [rows] counts; null to skip.
    int* debugKeptIdx;
    float* debugKeptP;
    int* debugKeptCount;
    // Debug: [requests, kDebugRequestWords] residual total, u, aggregate before the crossing chunk,
    // crossing chunk, pos, flagged, touched chunks, residual entries.
    float* debugRequest;
    // The forced acceptance (``_apply_force_accepted_tokens`` and the drafts copied into positions 1..K):
    // mode 0 none, 1 a fixed count, 2 a fixed count plus one with probability `forceFrac`.
    int forceMode;
    int forceBase;
    int forceMax;
    float forceFrac;
    float const* forcePool;
    long long forcePoolMask;
    long long const* forceCounter;
};

struct VerifyShared
{
    // Candidates per row, index order (ranks in order, each rank's in index order).
    int cIdx[kMaxRowsPerRequest][kMaxRanks * kCap];
    uint16_t cKey[kMaxRowsPerRequest][kMaxRanks * kCap];
    float cW[kMaxRowsPerRequest][kMaxRanks * kCap];
    int cCount[kMaxRowsPerRequest];
    int hCount[kMaxRowsPerRequest][kMaxRanks];
    uint32_t hFlags[kMaxRowsPerRequest][kMaxRanks];
    uint32_t hNext[kMaxRowsPerRequest][kMaxRanks];
    int hOffset[kMaxRowsPerRequest][kMaxRanks];
    // Kept sets per row.
    int kIdx[kMaxRowsPerRequest][kKeptMax];
    float kW[kMaxRowsPerRequest][kKeptMax];
    float kP[kMaxRowsPerRequest][kKeptMax];
    float kQ[kMaxRowsPerRequest][kKeptMax];
    int kCount[kMaxRowsPerRequest];
    float tempInv[kMaxRowsPerRequest];
    float partMax[kMaxRowsPerRequest][4];
    float rowMax[kMaxRowsPerRequest];
    uint32_t rowBad[kMaxRowsPerRequest];
    int hist[kMaxRowsPerRequest][256];
    // The target kernel's per-thread partial sums of the kept weights, per row.
    float part[kMaxRowsPerRequest][kVerifyThreads];
    // Residual.
    float rVal[kKeptMax];
    int rIdx[kKeptMax];
    int rCount;
    float chunkSum[kMaxChunks];
    int chunkOf[kMaxChunks];
    int chunkBegin[kMaxChunks + 1];
    int numChunks;
    // Chain state.
    int pos;
    int accepted;
    float total;
    float u;
    float aggBefore;
    int crossChunk;
    int sampled;
    int lastValid;
    int requestBad;
    float scanPrefix[kVerifyThreads / 32];
    float chunk[kChunk];
    unsigned long long stamp[8];
};

//! flashinfer's DeterministicInclusiveSum (sampling.cuh), statement for statement, on a
//! 1024-thread block.
__device__ __forceinline__ void deterministicInclusiveSum(float const* in, float* out, float* smemPrefix)
{
    float threadData[kVec];
    float threadSum = 0;
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        threadSum += in[i];
        threadData[i] = threadSum;
    }
    float threadExclusive = threadSum;
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2)
    {
        float tmp = __shfl_up_sync(0xffffffff, threadExclusive, offset);
        if ((threadIdx.x + 1) % (offset * 2) == 0)
        {
            threadExclusive += tmp;
        }
    }
    float warpSum = __shfl_sync(0xffffffff, threadExclusive, threadIdx.x | 0xffffffff);
    if (threadIdx.x % 32 == 31)
    {
        threadExclusive = 0;
    }
#pragma unroll
    for (uint32_t offset = 16; offset >= 1; offset /= 2)
    {
        float tmp = __shfl_xor_sync(0xffffffff, threadExclusive, offset);
        if ((threadIdx.x + 1) % (offset * 2) == 0)
        {
            threadExclusive = tmp + threadExclusive;
        }
        if ((threadIdx.x + 1) % (offset * 2) == offset)
        {
            threadExclusive = tmp;
        }
    }
    smemPrefix[threadIdx.x / 32] = warpSum;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float warpExclusive = (threadIdx.x < kVerifyThreads / 32) ? smemPrefix[threadIdx.x] : 0;
#pragma unroll
        for (uint32_t offset = 1; offset < 32; offset *= 2)
        {
            float tmp = __shfl_up_sync(0xffffffff, warpExclusive, offset);
            if ((threadIdx.x + 1) % (offset * 2) == 0)
            {
                warpExclusive += tmp;
            }
        }
        if (threadIdx.x % 32 == 31)
        {
            warpExclusive = 0;
        }
#pragma unroll
        for (uint32_t offset = 16; offset >= 1; offset /= 2)
        {
            float tmp = __shfl_xor_sync(0xffffffff, warpExclusive, offset);
            if ((threadIdx.x + 1) % (offset * 2) == 0)
            {
                warpExclusive = tmp + warpExclusive;
            }
            if ((threadIdx.x + 1) % (offset * 2) == offset)
            {
                warpExclusive = tmp;
            }
        }
        if (threadIdx.x < kVerifyThreads / 32)
        {
            smemPrefix[threadIdx.x] = warpExclusive;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kVec; ++i)
    {
        out[i] = smemPrefix[threadIdx.x / 32] + threadExclusive + threadData[i];
    }
}

//! Binary search of `id` in the ascending `idx[0..n)`; -1 when absent.
__device__ __forceinline__ int findIndex(int const* idx, int n, int id)
{
    int lo = 0;
    int hi = n - 1;
    while (lo <= hi)
    {
        int const mid = (lo + hi) >> 1;
        int const v = idx[mid];
        if (v == id)
        {
            return mid;
        }
        if (v < id)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid - 1;
        }
    }
    return -1;
}

//! One 1024-thread CTA per request: the request's verify rows from the ranks' candidates,
//! then the chain kernel's acceptance and residual draw.
__global__ void __launch_bounds__(kVerifyThreads, 1) svVerifyKernel(VerifyParams p)
{
    extern __shared__ __align__(16) unsigned char smemRaw[];
    VerifyShared& s = *reinterpret_cast<VerifyShared*>(smemRaw);
    __shared__ cub::WarpReduce<float>::TempStorage warpTmp[kVerifyThreads / 32];

    int const req = blockIdx.x;
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const R = p.ranks;
    int const RPR = p.rowsPerRequest;
    int const K = RPR - 1;
    int const V = p.vocab;

    gridDependencyWait();
    if (threadIdx.x == 0 && p.debugRequest != nullptr) { s.stamp[0] = globalTimerNs(); }

    // --- Stage A: headers, then candidates, from this rank's copy (each word reset once read).
    if (tid < RPR * R)
    {
        int const j = tid / R;
        int const r = tid % R;
        uint32_t* const blk = blockOf(p.copy, p.maxRows, r, req * RPR + j);
        uint2 const head = await2(blk, p.status, p.timeoutNs);
        uint32_t const w0 = head.x;
        uint32_t const w1 = head.y;
        *reinterpret_cast<uint2*>(blk) = make_uint2(kSentinel, kSentinel);
        s.hCount[j][r] = static_cast<int>(w0 & 0xFFFFu);
        s.hFlags[j][r] = w0 >> 16;
        s.hNext[j][r] = w1 >> 16;
    }
    __syncthreads();
    if (tid < RPR)
    {
        int run = 0;
        uint32_t bad = 0u;
        for (int r = 0; r < R; ++r)
        {
            s.hOffset[tid][r] = run;
            run += s.hCount[tid][r];
            bad |= s.hFlags[tid][r] & (kFlagOverflow | kFlagUnsupported | kFlagPadding | kFlagNaN);
        }
        s.cCount[tid] = run;
        s.rowBad[tid] = bad;
        float const t = p.temperatures[req * RPR + tid];
        s.tempInv[tid] = t > 0.0f ? 1.0f / t : 1.0f / kTempEpsilon;
    }
    __syncthreads();
    for (int blkId = warp; blkId < RPR * R; blkId += kVerifyThreads / 32)
    {
        int const j = blkId / R;
        int const r = blkId % R;
        int const n = s.hCount[j][r];
        uint32_t* const blk = blockOf(p.copy, p.maxRows, r, req * RPR + j);
        for (int c = lane; c < n; c += 32)
        {
            uint32_t* const w = blk + kHeaderWords + 2 * c;
            uint2 const pair = await2(w, p.status, p.timeoutNs);
            uint32_t const idx = pair.x;
            uint32_t const key = pair.y;
            *reinterpret_cast<uint2*>(w) = make_uint2(kSentinel, kSentinel);
            int const at = s.hOffset[j][r] + c;
            s.cIdx[j][at] = static_cast<int>(idx);
            s.cKey[j][at] = static_cast<uint16_t>(key);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && p.debugRequest != nullptr) { s.stamp[1] = globalTimerNs(); }
    bool const padding = p.slotIds != nullptr && p.dummySlot > 0 && p.slotIds[req] == p.dummySlot;

    // --- Stage B: capped scaled logits of every candidate (all threads, four warps per row: row j on
    // warps 4j..4j+3), the row max (those four warps), w; then per row (warp j): threshold, kept set, kept mass.
    {
        int const j = warp >> 2;
        int const part = warp & 3;
        float mx = -FLT_MAX;
        if (j < RPR)
        {
            int const n = s.cCount[j];
            float const tempInv = s.tempInv[j];
            for (int e = part * 32 + lane; e < n; e += 128)
            {
                float const sc = __fmul_rn(capOf(valueOfKey(s.cKey[j][e]), p.cap), tempInv);
                s.cW[j][e] = sc;
                mx = fmaxf(mx, sc);
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1)
            {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            }
            if (lane == 0)
            {
                s.partMax[j][part] = mx;
            }
        }
        __syncthreads();
        if (j < RPR)
        {
            int const n = s.cCount[j];
            mx = fmaxf(fmaxf(s.partMax[j][0], s.partMax[j][1]), fmaxf(s.partMax[j][2], s.partMax[j][3]));
            for (int e = part * 32 + lane; e < n; e += 128)
            {
                s.cW[j][e] = __expf(s.cW[j][e] - mx);
            }
            if (part == 0 && lane == 0)
            {
                s.rowMax[j] = mx;
            }
        }
        __syncthreads();
    }
    if (warp < RPR)
    {
        int const j = warp;
        int const n = s.cCount[j];
        float const tempInv = s.tempInv[j];
        float const mx = s.rowMax[j];
        // k-th largest w (multiplicity): w is monotone in the key, so the k-th largest key's.
        int const k = p.topKs[req * RPR + j];
        // Radix select over the 16-bit keys, two passes.
        int* const h = s.hist[j];
        uint32_t prefix = 0u;
        int countAbove = 0;
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int b = lane; b < 256; b += 32)
            {
                h[b] = 0;
            }
            __syncwarp();
            int const shift = 8 - 8 * pass;
            for (int e = lane; e < n; e += 32)
            {
                uint32_t const key = s.cKey[j][e];
                if (pass == 0 || (key >> 8) == (prefix >> 8))
                {
                    atomicAdd(&h[(key >> shift) & 0xFFu], 1);
                }
            }
            __syncwarp();
            // Largest bucket with countAbove + count(>= b) >= k.
            int local = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q)
            {
                local += h[lane * 8 + q];
            }
            int suffix = local;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const other = __shfl_down_sync(0xffffffffu, suffix, off);
                if (lane + off < 32)
                {
                    suffix += other;
                }
            }
            int const above = countAbove + suffix - local;
            int chosen = -1;
            int chosenAbove = 0;
            if (above < k && countAbove + suffix >= k)
            {
                int run = above;
                for (int q = 7; q >= 0; --q)
                {
                    int const b = lane * 8 + q;
                    if (run + h[b] >= k)
                    {
                        chosen = b;
                        chosenAbove = run;
                        break;
                    }
                    run += h[b];
                }
            }
            unsigned const ballot = __ballot_sync(0xffffffffu, chosen >= 0);
            if (ballot == 0u)
            {
                // Fewer than k candidates: only a flagged row (no candidates) gets here.
                prefix = 0u;
                break;
            }
            int const src = __ffs(ballot) - 1;
            chosen = __shfl_sync(0xffffffffu, chosen, src);
            chosenAbove = __shfl_sync(0xffffffffu, chosenAbove, src);
            prefix |= static_cast<uint32_t>(chosen) << shift;
            countAbove = chosenAbove;
            __syncwarp();
        }
        float const thr = n > 0 ? __expf(__fmul_rn(capOf(valueOfKey(prefix), p.cap), tempInv) - mx) : FLT_MAX;
        // A shard's unpublished elements weigh at most w(its next key): they must stay below thr.
        uint32_t bad = s.rowBad[j];
        if (lane < R && (s.hFlags[j][lane] & kFlagHasNext))
        {
            float const wn = __expf(__fmul_rn(capOf(valueOfKey(s.hNext[j][lane]), p.cap), tempInv) - mx);
            if (wn >= thr)
            {
                bad |= 0x100u;
            }
        }
        bad |= __reduce_or_sync(0xffffffffu, bad);
        // Kept set, index order (ballot compaction).
        int kept = 0;
        for (int e0 = 0; e0 < n; e0 += 32)
        {
            int const e = e0 + lane;
            bool const in = e < n && s.cW[j][e] >= thr;
            unsigned const m = __ballot_sync(0xffffffffu, in);
            int const at = kept + __popc(m & ((1u << lane) - 1u));
            if (in && at < kKeptMax)
            {
                s.kIdx[j][at] = s.cIdx[j][e];
                s.kW[j][at] = s.cW[j][e];
            }
            kept += __popc(m);
        }
        if (kept > kKeptMax)
        {
            bad |= 0x200u;
            kept = kKeptMax;
        }
        __syncwarp();
        // Each kept element's draft probability at this position (read now, used by the acceptance and
        // the residual): the slot-indexed draft distributions, zero at the bonus position.
        {
            long long const slotJ = p.slotIds[req];
            float const* const draftJ = p.draftProbs + slotJ * p.draftSlotStride + j * p.draftStepStride;
            for (int e = lane; e < kept; e += 32)
            {
                s.kQ[j][e] = j < RPR - 1 ? draftJ[s.kIdx[j][e]] : 0.0f;
            }
        }
        // The target kernel's kept mass: per-thread sums (thread t = (i / 4) % block owns the
        // elements 4 (t + block j) + {0..3} and adds its kept weights in index order to 0.0f),
        // then its block reduce (cub::WarpReduce per 32 threads, warp aggregates folded in order).
        int const block = p.probsBlock;
        float* const part = s.part[j];
        for (int t = lane; t < block; t += 32)
        {
            part[t] = 0.0f;
        }
        __syncwarp();
        uint32_t touched = 0u;
        for (int e0 = 0; e0 < kept; e0 += 32)
        {
            int const e = e0 + lane;
            bool const act = e < kept;
            int const t = act ? (s.kIdx[j][e] >> 2) & (block - 1) : -1 - lane;
            unsigned const peers = __match_any_sync(0xffffffffu, t);
            if (act && lane == __ffs(peers) - 1)
            {
                float v = part[t];
                unsigned m = peers;
                while (m)
                {
                    int const src = __ffs(m) - 1;
                    v = v + s.kW[j][e0 + src];
                    m &= m - 1u;
                }
                part[t] = v;
            }
            touched |= __reduce_or_sync(0xffffffffu, act ? (1u << (t >> 5)) : 0u);
            __syncwarp();
        }
        float keptMass = 0.0f;
        bool firstGroup = true;
        for (int g = 0; g < block / 32; ++g)
        {
            if ((touched >> g) & 1u)
            {
                float const agg = cub::WarpReduce<float>(warpTmp[warp]).Sum(part[g * 32 + lane]);
                __syncwarp();
                if (lane == 0)
                {
                    keptMass = firstGroup ? agg : keptMass + agg;
                }
                firstGroup = false;
            }
        }
        float scale = 0.0f;
        if (lane == 0)
        {
            scale = 1.0f / keptMass;
        }
        scale = __shfl_sync(0xffffffffu, scale, 0);
        for (int e = lane; e < kept; e += 32)
        {
            s.kP[j][e] = __fmul_rn(s.kW[j][e], scale);
        }
        if (lane == 0)
        {
            s.kCount[j] = kept;
            s.rowBad[j] = bad;
        }
        if (p.debugKeptCount != nullptr)
        {
            int const row = req * RPR + j;
            for (int e = lane; e < kept; e += 32)
            {
                p.debugKeptIdx[static_cast<long long>(row) * kKeptMax + e] = s.kIdx[j][e];
                p.debugKeptP[static_cast<long long>(row) * kKeptMax + e] = s.kP[j][e];
            }
            if (lane == 0)
            {
                p.debugKeptCount[row] = kept;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && p.debugRequest != nullptr) { s.stamp[2] = globalTimerNs(); }
    // --- Stage C: acceptance (ChainSpeculativeSampling's first two loops). Warp 0's lanes look up each
    // position's target and draft probability of its draft token; lane 0 makes the draws in order.
    long long const slot = p.slotIds[req];
    float const* const draftRow = p.draftProbs + slot * p.draftSlotStride;
    curandStatePhilox4_32_10_t state;
    if (warp == 0)
    {
        float q = 0.0f;
        float pd = 0.0f;
        int draftId = 0;
        if (lane < K)
        {
            draftId = p.draftTokens[req * K + lane];
            int const at = findIndex(s.kIdx[lane], s.kCount[lane], draftId);
            q = at >= 0 ? s.kP[lane][at] : 0.0f;
            pd = draftRow[lane * p.draftStepStride + draftId];
        }
        if (lane == 0)
        {
            uint32_t anyBad = 0u;
            for (int j = 0; j < RPR; ++j)
            {
                anyBad |= s.rowBad[j];
            }
            s.requestBad = (anyBad != 0u || padding) ? 1 : 0;
            curand_init(p.seedArr[0], req, p.offsetArr[0], &state);
        }
        int pos = K;
        int accepted = 0;
        for (int i = 0; i < K; ++i)
        {
            float const qi = __shfl_sync(0xffffffffu, q, i);
            float const pi = __shfl_sync(0xffffffffu, pd, i);
            int const di = __shfl_sync(0xffffffffu, draftId, i);
            if (lane == 0)
            {
                float const u = curand_uniform(&state);
                if (pos == K)
                {
                    if (u * pi < qi)
                    {
                        p.outputTokens[req * RPR + i] = di;
                    }
                    else
                    {
                        pos = i;
                    }
                }
                if (pos != K)
                {
                    // The chain kernel's second loop starts at the rejected position and draws again there.
                    float const u2 = pos == i ? curand_uniform(&state) : u;
                    if (u2 * pi < qi)
                    {
                        ++accepted;
                    }
                }
            }
        }
        if (lane == 0)
        {
            s.pos = pos;
            s.accepted = pos == K ? K : pos + accepted;
        }
    }
    __syncthreads();
    int const pos = s.pos;

    if (threadIdx.x == 0 && p.debugRequest != nullptr) { s.stamp[3] = globalTimerNs(); }
    // --- Stage D: residual relu(target - draft) on the kept set of row pos (index order).
    if (warp == 0)
    {
        int const n = s.kCount[pos];
        int r = 0;
        for (int e0 = 0; e0 < n; e0 += 32)
        {
            int const e = e0 + lane;
            float rel = 0.0f;
            int idx = 0;
            if (e < n)
            {
                idx = s.kIdx[pos][e];
                float const q = s.kP[pos][e];
                float const pd = pos != K ? s.kQ[pos][e] : 0.0f;
                rel = max(q - pd, 0.0f);
            }
            bool const in = e < n && rel > 0.0f;
            unsigned const m = __ballot_sync(0xffffffffu, in);
            int const at = r + __popc(m & ((1u << lane) - 1u));
            if (in)
            {
                s.rVal[at] = rel;
                s.rIdx[at] = idx;
            }
            r += __popc(m);
        }
        __syncwarp();
        // The touched 4096-element chunks, in order: an entry starts a chunk when its chunk differs
        // from the previous entry's.
        int nc = 0;
        for (int e0 = 0; e0 < r; e0 += 32)
        {
            int const e = e0 + lane;
            int const c = e < r ? s.rIdx[e] / kChunk : -1;
            bool const head = e < r && (e == 0 || s.rIdx[e - 1] / kChunk != c);
            unsigned const m = __ballot_sync(0xffffffffu, head);
            int const at = nc + __popc(m & ((1u << lane) - 1u));
            if (head)
            {
                s.chunkOf[at] = c;
                s.chunkBegin[at] = e;
            }
            nc += __popc(m);
        }
        if (lane == 0)
        {
            s.rCount = r;
            s.chunkBegin[nc] = r;
            s.numChunks = nc;
        }
    }
    __syncthreads();
    int const numChunks = s.numChunks;
    // Chunk sums: BlockReduce<float, 1024>::Sum<4> over the chunk's per-thread items. One warp per chunk.
    for (int c = warp; c < numChunks; c += kVerifyThreads / 32)
    {
        int const b = s.chunkBegin[c];
        int const e = s.chunkBegin[c + 1];
        // Per-thread partials (thread tx of the chunk: items 4 tx + {0..3}), cub::ThreadReduce.
        // Threads in index order; each thread's partial from its <= 4 items.
        float total = 0.0f;
        bool first = true;
        int i = b;
        while (i < e)
        {
            int const group = (s.rIdx[i] % kChunk) >> 7; // 32 threads x 4 items
            int jEnd = i;
            while (jEnd < e && ((s.rIdx[jEnd] % kChunk) >> 7) == group)
            {
                ++jEnd;
            }
            float items[kVec] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int q = i; q < jEnd; ++q)
            {
                int const local = s.rIdx[q] % kChunk;
                if (((local >> 2) & 31) == lane)
                {
                    items[local & 3] = s.rVal[q];
                }
            }
            float const partial = cub::ThreadReduce(items, ::cuda::std::plus<>{});
            float const agg = cub::WarpReduce<float>(warpTmp[warp]).Sum(partial);
            __syncwarp();
            if (lane == 0)
            {
                total = first ? agg : total + agg;
            }
            first = false;
            i = jEnd;
        }
        if (lane == 0)
        {
            s.chunkSum[c] = total;
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        if (p.debugRequest != nullptr) { s.stamp[4] = globalTimerNs(); }
        // Pass 1: the running sum over the chunks (all-zero chunks add +0).
        float sum = 0.0f;
        for (int c = 0; c < numChunks; ++c)
        {
            sum += s.chunkSum[c];
        }
        float const u = curand_uniform(&state) * sum;
        s.total = sum;
        s.u = u;
        s.aggBefore = 0.0f;
        // Pass 2: the first chunk whose running sum passes u.
        float aggregate = 0.0f;
        int cross = -1;
        for (int c = 0; c < numChunks; ++c)
        {
            if (aggregate + s.chunkSum[c] > u)
            {
                cross = c;
                s.aggBefore = aggregate;
                break;
            }
            aggregate += s.chunkSum[c];
        }
        s.crossChunk = cross;
        s.sampled = V;
        // The last valid index of the chunks the kernel walks (through the crossing chunk).
        int const lastChunk = cross >= 0 ? cross : numChunks - 1;
        s.lastValid = lastChunk >= 0 ? s.rIdx[s.chunkBegin[lastChunk + 1] - 1] : -1;
    }
    __syncthreads();
    int const cross = s.crossChunk;
    if (cross >= 0)
    {
        for (int i = tid; i < kChunk; i += kVerifyThreads)
        {
            s.chunk[i] = 0.0f;
        }
        __syncthreads();
        int const chunkBase = s.chunkOf[cross] * kChunk;
        for (int e = s.chunkBegin[cross] + tid; e < s.chunkBegin[cross + 1]; e += kVerifyThreads)
        {
            s.chunk[s.rIdx[e] - chunkBase] = s.rVal[e];
        }
        __syncthreads();
        float in[kVec];
        bool valid[kVec];
#pragma unroll
        for (int q = 0; q < kVec; ++q)
        {
            float const x = s.chunk[tid * kVec + q];
            in[q] = x > 0 ? x : 0;
            valid[q] = x > 0 && chunkBase + tid * kVec + q < V;
        }
        float cdf[kVec];
        deterministicInclusiveSum(in, cdf, s.scanPrefix);
        float const aggregate = s.aggBefore;
        float const u = s.u;
#pragma unroll
        for (int q = 0; q < kVec; ++q)
        {
            if ((cdf[q] + aggregate > u) && valid[q])
            {
                atomicMin(&s.sampled, chunkBase + tid * kVec + q);
            }
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        int sampled = s.sampled;
        if (sampled == V)
        {
            sampled = s.lastValid;
        }
        int const RPRr = RPR;
        if (sampled < 0 && !s.requestBad)
        {
            // No residual mass (target equals draft on the whole kept set): the chain kernel
            // returns an unset id there.
            s.requestBad = 1;
        }
        if (s.requestBad)
        {
            if (padding)
            {
                atomicAdd(p.status + kStatusPaddingRequests, 1);
            }
            else
            {
                atomicAdd(p.status + kStatusFlaggedRows, 1);
            }
            if (sampled < 0)
            {
                sampled = 0;
            }
        }
        p.outputTokens[req * RPRr + pos] = sampled;
        for (int i = pos + 1; i < RPRr; ++i)
        {
            p.outputTokens[req * RPRr + i] = -1;
        }
        p.outputAccepted[req] = s.accepted;
        int emitted = pos + 1;
        if (p.forceMode != 0)
        {
            // accepted_tokens[:, 1:K+1] = drafts; the count from the pool draw of (counter, request).
            for (int i = 0; i < K; ++i)
            {
                p.outputTokens[req * RPRr + 1 + i] = p.draftTokens[req * K + i];
            }
            emitted = p.forceBase;
            if (p.forceMode == 2)
            {
                long long const index
                    = (p.forceCounter[0] * kForceCounterStride + static_cast<long long>(req) * kForceSlotStride)
                    & p.forcePoolMask;
                int const extra = p.forcePool[index] < p.forceFrac ? 1 : 0;
                emitted = min(p.forceBase + extra, p.forceMax);
            }
        }
        p.outputEmitted[req] = emitted;
        if (p.debugRequest != nullptr)
        {
            float* const d = p.debugRequest + static_cast<long long>(req) * kDebugRequestWords;
            d[0] = s.total;
            d[1] = s.u;
            d[2] = s.aggBefore;
            d[3] = __int_as_float(s.crossChunk >= 0 ? s.chunkOf[s.crossChunk] : -1);
            d[4] = __int_as_float(pos);
            d[5] = __int_as_float(s.requestBad);
            d[6] = __int_as_float(s.numChunks);
            d[7] = __int_as_float(s.rCount);
            unsigned long long const now = globalTimerNs();
            d[8] = static_cast<float>(s.stamp[1] - s.stamp[0]);
            d[9] = static_cast<float>(s.stamp[2] - s.stamp[1]);
            d[10] = static_cast<float>(s.stamp[3] - s.stamp[2]);
            d[11] = static_cast<float>(s.stamp[4] - s.stamp[3]);
            d[12] = static_cast<float>(now - s.stamp[4]);
        }
    }
    gridDependencyTrigger();
}

// ---------------------------------------------------------------------------------------
// The full-vocabulary verify (rows without top-k / top-p / min-p).
//
// The fused sampler's target distribution of such a row is w * (1 / total) on every element,
// total being its pass-1 mass: thread t of the block (B = 1024 threads up to 128 rows, 512
// above) folds its elements 4 (t + B j) + {0..3} in that order into one online-softmax state,
// and cub::BlockReduce<OnlineSoftmax, B> combines the B states. A thread's elements run across
// all eight shards, and the fold is sequential, so svFold passes the states along the ranks:
// rank r waits for rank r - 1's state of every (row, thread), folds its own shard's elements,
// and hands the state to rank r + 1; the last rank runs the block reduce and publishes each
// row's (max, total) to every rank, with each draft token's logit published by the rank that
// holds it. svFullVerify (one CTA per request, every rank) then runs the chain kernel: the
// acceptance draws on those, and for the rejected (or bonus) row each rank computes
// relu(target - draft) on its shard and publishes, per 4096-element chunk and 32-thread group,
// the cub::WarpReduce of the per-thread cub::ThreadReduce sums (the lanes of the groups a shard
// boundary splits, one by one); every rank rebuilds the chunk sums, their running sum, the
// uniform and the crossing chunk; the ranks holding that chunk publish its values and every rank
// runs flashinfer's deterministic scan on it. Tokens and counts are the built-in ones bit for bit.
//
// A request with a filter on any of its rows (top-k, top-p or min-p, by the fused sampler's own test) has another
// target distribution, which the passes above do not compute; such a request is served from its whole rows instead,
// on every rank, by two kernels after svFullVerify that overwrite its outputs:
//
//   * svFold stores the request's rows of this rank's shard, as the BF16 LM-head output, into this rank's staging
//     rows (peer-readable fabric memory), and fences before handing its fold states on. Every state svFullVerify
//     reads for the request's rows was handed on by every rank after that rank's fence, so once svFullVerify has
//     read them (and fenced) every rank's staged rows are complete for whatever runs after it on this rank.
//   * svFilteredProbs (one CTA per row, the fused sampler's block of the step: 1024 threads up to 128 rows, 512
//     above; single-CTA, as the built-in is for at least 33 rows) gathers the row from the ranks' staging rows,
//     applies the soft cap and writes the FP32 capped row the built-in processor produces, then runs the shipped
//     fusedSamplingBody<float, BLOCK, false, true> on it: the built-in fused_compute_probs_from_logits row.
//   * filtered_chain.cu (one CTA per request, built with flashinfer's own JIT flags) runs flashinfer's
//     ChainSpeculativeSampling body on those probabilities and the slot's draft row.
//
// Requests without a filter, and CUDA-graph padding requests (whose outputs nobody reads), leave both kernels at
// once. Staging-row reuse follows the exchange protocol: a rank
// stores into its staging rows again only in a later call, after a collective that every peer joins only once its
// fallback kernels of this call have completed.
//
// Calls of at most kSmallBatchSplitMaxRows (32) rows. There the built-in target distribution runs the fused sampler's
// multi-CTA family (fusedSamplingMultiCta.cuh): smallBatchSplitStatsKernel splits each row into kSmallBatchSplits (8)
// contiguous slices [V s / 8, V (s + 1) / 8) and reduces each slice with one 512-thread CTA (thread t folds the
// slice's elements t, t + 512, ... in that order into one online-softmax state, cub::BlockReduce<OnlineSoftmax, 512>
// combines the 512 states); smallBatchSplitOutputKernel merges the eight slice states in slice order (one thread,
// combineOnlineSoftmax(state 0, 1), then with 2, ..., 7) and, on a row without a filter, writes w * (1 / total) with
// (max, total) the merged state. With eight ranks and V = 8 * shard, slice s is exactly rank s's shard, so:
//
//   * svSplitFold (one 512-thread CTA per row, every rank) computes its own slice's state as smallBatchSplitStatsKernel
//     does on the capped row (the cap in registers) and publishes its (max, total) to every rank (the `final` region,
//     word pair (row, rank)), with the draft token's logit from its holder and the staging of a filtered request's
//     rows as svFold does; no rank waits for another;
//   * svFullVerify<true> reads the eight states of each of its rows, merges them in rank order with the same
//     combine, and continues with stage 2 on (max, 1 / total) unchanged;
//   * the fallback's target distributions are the shipped multi-CTA family run on the gathered capped rows
//     (svFilteredSplitStats / svFilteredSplitOutput / svFilteredSplitFinalize: the slice s CTAs gather slice s
//     from rank s's staging rows), each kernel returning at once on the rows of requests without a filter.
//
// The family a call runs depends only on its row count, as the built-in launcher decides (shouldUseMultiCta).

//! Exchange layout of the full-vocabulary verify (32-bit words after the top-k blocks).
struct FullLayout
{
    long long chain;  //!< [maxRows][1024][2]: (max, sum) of a thread's fold, from the previous rank
    long long final;  //!< [maxRows][1024][2]: (max, sum) of every thread's whole fold, from the last rank; at most
                      //!< kSmallBatchSplitMaxRows rows: word pair (row, r) holds rank r's slice state (svSplitFold)
    long long stats;  //!< [maxRows][2]: (unused since the block reduce moved into full_verify)
    long long draftx; //!< [maxRows]: the BF16 logit of the draft token of this row, from its holder
    long long agg;    //!< [maxRequests][kFullChunks][32]: group sums of the residual
    long long lanes;  //!< [maxRequests][kMaxRanks][32]: per-thread sums of the boundary groups
    long long lastv;  //!< [maxRequests][kFullChunks][2]: largest valid index + 1 (0: none) per chunk part
    long long cross;  //!< [maxRequests][kChunk]: the crossing chunk's residual values
    long long words;
};

constexpr int kFullChunks = kMaxChunks;
//! Own vectors per fold thread: ceil(shard / 4 / B), 7 at B = 1024 and 13 at B = 512 for a 25,256-element shard.
template <int B>
constexpr int foldVecs()
{
    return B == 1024 ? 8 : 16;
}

__host__ __device__ inline FullLayout fullLayout(long long base, int maxRows, int maxRequests)
{
    FullLayout l{};
    l.chain = base;
    l.final = l.chain + static_cast<long long>(maxRows) * kVerifyThreads * 2;
    l.stats = l.final + static_cast<long long>(maxRows) * kVerifyThreads * 2;
    l.draftx = l.stats + static_cast<long long>(maxRows) * 2;
    l.agg = l.draftx + maxRows;
    l.lanes = l.agg + static_cast<long long>(maxRequests) * kFullChunks * 32;
    l.lastv = l.lanes + static_cast<long long>(maxRequests) * kMaxRanks * 32;
    l.cross = l.lastv + static_cast<long long>(maxRequests) * kFullChunks * 2;
    l.words = l.cross + static_cast<long long>(maxRequests) * kChunk;
    return l;
}

//! The fused sampler's online-softmax state and its combine (fusedSamplingKernelsCommon.cuh).
struct OnlineSoftmax
{
    float max;
    float sum;
    int argmax;
};

__device__ inline OnlineSoftmax combineOnlineSoftmax(OnlineSoftmax a, OnlineSoftmax b)
{
    if (a.max >= b.max)
    {
        return OnlineSoftmax{a.max, a.sum + b.sum * __expf(b.max - a.max), a.argmax};
    }
    return OnlineSoftmax{b.max, b.sum + a.sum * __expf(a.max - b.max), b.argmax};
}

struct OnlineSoftmaxOp
{
    __device__ inline OnlineSoftmax operator()(OnlineSoftmax const& a, OnlineSoftmax const& b) const
    {
        return combineOnlineSoftmax(a, b);
    }
};

struct FoldParams
{
    __nv_bfloat16 const* local; //!< [rows, shard]
    long long localStride;
    int rows;
    int shard;
    int rank;
    int ranks;
    int rowsPerRequest;
    int maxRows;
    int maxRequests;
    long long base; //!< word offset of the full layout in a copy
    Cap cap;
    float const* temperatures;
    int const* topKs; //!< [rows]
    float const* topPs;
    float const* minPs;
    int const* draftTokens; //!< [requests, K]
    uint2* staging;                  //!< this rank's staging rows [maxRows][shard / 4] (filtered requests); null: none
    uint32_t* copy;                  //!< this rank's copy
    uint32_t* next;                  //!< rank + 1's copy (unicast), null on the last rank
    uint32_t* publish[kMaxRanks];    //!< the multicast address (or every rank's copy, in tests)
    int numPublish;
    long long* forceCounter;         //!< the forced acceptance's draw counter, bumped once per call; null: none
    int* status;
    unsigned long long timeoutNs;
};

//! Threads of a fold CTA: one CTA of the fused sampler's B threads per row.
template <int B>
__global__ void __launch_bounds__(B, 1) svFoldKernel(FoldParams p)
{
    int const row = blockIdx.x;
    int const t = threadIdx.x;
    int const K = p.rowsPerRequest - 1;
    FullLayout const L = fullLayout(p.base, p.maxRows, p.maxRequests);
    gridDependencyWait();
    // full_verify reads nothing this kernel writes but through the exchange (polled): let it start now.
    gridDependencyTrigger();
    float const temperature = p.temperatures[row];
    float const tempInv = temperature > 0.0f ? 1.0f / temperature : 1.0f / kTempEpsilon;
    // A request with a filter: its rows of this shard go to the staging rows too (the fallback kernels read them).
    bool const stage = p.staging != nullptr
        && requestFiltered(p.topKs, p.topPs, p.minPs, row / p.rowsPerRequest, p.rowsPerRequest, p.ranks * p.shard);
    // This shard's vectors of thread t, in order: v = t + B j within [rank * sv, (rank + 1) * sv).
    int const sv = p.shard / 4;
    int const first = p.rank * sv;
    int const lead = first + ((t - first) % B + B) % B;
    constexpr int kVecs = foldVecs<B>();
    float xs[kVecs * 4];
    int nv = 0;
    __nv_bfloat16 const* src = p.local + static_cast<long long>(row) * p.localStride;
    uint2* const stagingRow = stage ? p.staging + static_cast<long long>(row) * sv : nullptr;
#pragma unroll
    for (int u = 0; u < kVecs; ++u)
    {
        int const v = lead + u * B;
        if (v < first + sv)
        {
            uint2 const packed = reinterpret_cast<uint2 const*>(src)[v - first];
            if (stage)
            {
                stagingRow[v - first] = packed;
            }
            __nv_bfloat16 const* e = reinterpret_cast<__nv_bfloat16 const*>(&packed);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                xs[u * 4 + j] = __fmul_rn(capOf(__bfloat162float(e[j]), p.cap), tempInv);
            }
            nv = u + 1;
        }
    }
    // The draft token of this row, published by the rank that holds it.
    if (t == 0)
    {
        int const j = row % p.rowsPerRequest;
        if (j < K)
        {
            int const d = p.draftTokens[(row / p.rowsPerRequest) * K + j];
            if (d >= p.rank * p.shard && d < (p.rank + 1) * p.shard)
            {
                uint16_t const bits = reinterpret_cast<uint16_t const*>(src)[d - p.rank * p.shard];
                for (int i = 0; i < p.numPublish; ++i)
                {
                    p.publish[i][L.draftx + row] = bits;
                }
            }
        }
    }
    OnlineSoftmax st{-FLT_MAX, 0.0f, 0};
    uint32_t* const in = p.copy + L.chain + (static_cast<long long>(row) * kVerifyThreads + t) * 2;
    if (p.rank > 0)
    {
        uint2 const w = await2(in, p.status, p.timeoutNs);
        *reinterpret_cast<uint2*>(in) = make_uint2(kSentinel, kSentinel);
        st.max = __uint_as_float(w.x);
        st.sum = __uint_as_float(w.y);
    }
#pragma unroll
    for (int u = 0; u < kVecs; ++u)
    {
        if (u < nv)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                st = combineOnlineSoftmax(st, OnlineSoftmax{xs[u * 4 + j], 1.0f, (lead + u * B) * 4 + j});
            }
        }
    }
    uint2 const out = make_uint2(__float_as_uint(st.max), __float_as_uint(st.sum));
    long long const slot = (static_cast<long long>(row) * kVerifyThreads + t) * 2;
    if (stage)
    {
        // This rank's staged vectors (and, through the state read above, the earlier ranks') reach every peer
        // before the state handed on does.
        __threadfence_system();
    }
    if (p.next != nullptr)
    {
        *reinterpret_cast<uint2*>(p.next + L.chain + slot) = out;
    }
    else
    {
        // The last rank: every thread's whole fold, to every rank (full_verify block-reduces them).
        for (int i = 0; i < p.numPublish; ++i)
        {
            *reinterpret_cast<uint2*>(p.publish[i] + L.final + slot) = out;
        }
    }
}

//! Threads of a svSplitFold CTA: the built-in multi-CTA family's slice block.
constexpr int kSplitThreads = tensorrt_llm::kernels::fusedSampling::kSmallBatchSplitBlock;
//! Elements per svSplitFold thread held in registers: ceil(shard / 512), 50 for a 25,256-element shard.
constexpr int kSplitElems = 64;

//! One CTA per row of a call of at most kSmallBatchSplitMaxRows rows: this rank's slice of the row (its shard) reduced
//! as smallBatchSplitStatsKernel reduces slice `rank` of the capped row -- thread t folds the shard's elements t,
//! t + 512, ... (capped, scaled) into one online-softmax state that starts at (-FLT_MAX, 0, rank * shard), and
//! cub::BlockReduce<OnlineSoftmax, 512> combines the states -- published as (max, total) to every rank. As svFold, the
//! rank holding a row's draft token publishes its logit, and the rows of a request with a filter are stored into this
//! rank's staging rows, fenced before the state is published.
__global__ void __launch_bounds__(kSplitThreads) svSplitFoldKernel(FoldParams p)
{
    namespace fs = tensorrt_llm::kernels::fusedSampling;
    int const row = blockIdx.x;
    int const t = threadIdx.x;
    int const K = p.rowsPerRequest - 1;
    FullLayout const L = fullLayout(p.base, p.maxRows, p.maxRequests);
    gridDependencyWait();
    // full_verify reads nothing this kernel writes but through the exchange (polled): let it start now.
    gridDependencyTrigger();
    __nv_bfloat16 const* src = p.local + static_cast<long long>(row) * p.localStride;
    // Every element of thread t first, all loads in flight together.
    float xs[kSplitElems];
#pragma unroll
    for (int u = 0; u < kSplitElems; ++u)
    {
        int const j = t + u * kSplitThreads;
        xs[u] = j < p.shard ? __bfloat162float(src[j]) : 0.0f;
    }
    float const temperature = p.temperatures[row];
    float const tempInv = temperature > 0.0f ? 1.0f / temperature : 1.0f / kTempEpsilon;
    bool const stage = p.staging != nullptr
        && requestFiltered(p.topKs, p.topPs, p.minPs, row / p.rowsPerRequest, p.rowsPerRequest, p.ranks * p.shard);
    if (stage)
    {
        int const sv = p.shard / 4;
        uint2* const stagingRow = p.staging + static_cast<long long>(row) * sv;
        for (int v = t; v < sv; v += kSplitThreads)
        {
            stagingRow[v] = reinterpret_cast<uint2 const*>(src)[v];
        }
        __threadfence_system();
        __syncthreads();
    }
    // The draft token of this row, published by the rank that holds it.
    if (t == 0)
    {
        int const j = row % p.rowsPerRequest;
        if (j < K)
        {
            int const d = p.draftTokens[(row / p.rowsPerRequest) * K + j];
            if (d >= p.rank * p.shard && d < (p.rank + 1) * p.shard)
            {
                uint16_t const bits = reinterpret_cast<uint16_t const*>(src)[d - p.rank * p.shard];
                for (int i = 0; i < p.numPublish; ++i)
                {
                    p.publish[i][L.draftx + row] = bits;
                }
            }
        }
    }
    int const begin = p.rank * p.shard;
    fs::OnlineSoftmax local{-FLT_MAX, 0.0f, begin};
#pragma unroll
    for (int u = 0; u < kSplitElems; ++u)
    {
        int const j = t + u * kSplitThreads;
        if (j < p.shard)
        {
            local = fs::combineOnlineSoftmax(
                local, fs::OnlineSoftmax{__fmul_rn(capOf(xs[u], p.cap), tempInv), 1.0f, begin + j});
        }
    }
    using BlockReduceOnline = cub::BlockReduce<fs::OnlineSoftmax, kSplitThreads>;
    __shared__ typename BlockReduceOnline::TempStorage temp;
    fs::OnlineSoftmax const partial = BlockReduceOnline(temp).Reduce(local, fs::OnlineSoftmaxOp());
    if (t == 0)
    {
        if (stage)
        {
            // Every thread's staged vectors (fenced, then the barrier above) reach every peer before the state does.
            __threadfence_system();
        }
        uint2 const out = make_uint2(__float_as_uint(partial.max), __float_as_uint(partial.sum));
        long long const slot = (static_cast<long long>(row) * kVerifyThreads + p.rank) * 2;
        for (int i = 0; i < p.numPublish; ++i)
        {
            *reinterpret_cast<uint2*>(p.publish[i] + L.final + slot) = out;
        }
    }
}

struct MaxIntOp
{
    __device__ __forceinline__ int operator()(int a, int b) const
    {
        return a > b ? a : b;
    }
};

struct FullParams
{
    __nv_bfloat16 const* local;
    long long localStride;
    int shard;
    int rank;
    int ranks;
    int rowsPerRequest;
    int maxRows;
    int maxRequests;
    int vocab;
    long long base;
    Cap cap;
    float const* temperatures;
    int const* topKs;
    float const* topPs;
    float const* minPs;
    int const* draftTokens;
    float const* draftProbs;
    long long draftSlotStride;
    long long draftStepStride;
    long long const* slotIds;
    unsigned long long const* seedArr;
    unsigned long long const* offsetArr;
    uint32_t* copy;
    uint32_t* publish[kMaxRanks];
    int numPublish;
    int* outputTokens;
    int* outputAccepted;
    int* outputEmitted;
    int* status;
    unsigned long long timeoutNs;
    int forceMode;
    int forceBase;
    int forceMax;
    float forceFrac;
    float const* forcePool;
    long long forcePoolMask;
    long long* forceCounter;
    int* ticket; //!< finished-CTA count of a call (the last CTA bumps the forced acceptance's counter and resets it)
    float* debugRequest;
};

struct FullShared
{
    float rowMax[kMaxRowsPerRequest];
    float rowScale[kMaxRowsPerRequest];
    float tempInv[kMaxRowsPerRequest];
    uint32_t draftx[kMaxRowsPerRequest];
    float chunkSum[kFullChunks];
    int pos;
    int accepted;
    float total;
    float u;
    float aggBefore;
    int crossChunk;
    int sampled;
    int lastValid;
    int lastv[kFullChunks];
    float scanPrefix[kVerifyThreads / 32];
    float chunk[kChunk];
    unsigned long long stamp[8];
    OnlineSoftmax groupAgg[kMaxRowsPerRequest][kVerifyThreads / 32];
    long long forceCount;
};

//! The residual relu(target - draft) of this rank's elements of chunk `c`, thread tx's four items
//! (zero outside the shard and past the vocabulary); `owned` says whether this rank holds them.
__device__ __forceinline__ void residualItems(FullParams const& p, int posRow, float scale, float rowMax, float tempInv,
    float const* draftRow, bool bonus, int c, int tx, float (&items)[kVec], bool& owned)
{
    long long const e0 = static_cast<long long>(c) * kChunk + tx * kVec;
    long long const lo = static_cast<long long>(p.rank) * p.shard;
    long long const hi = p.rank == p.ranks - 1 ? (1ll << 40) : lo + p.shard;
    owned = e0 >= lo && e0 < hi;
#pragma unroll
    for (int j = 0; j < kVec; ++j)
    {
        items[j] = 0.0f;
    }
    if (!owned || e0 >= p.vocab)
    {
        return;
    }
    __nv_bfloat16 const* src = p.local + static_cast<long long>(posRow) * p.localStride + (e0 - lo);
    uint2 const packed = *reinterpret_cast<uint2 const*>(src);
    __nv_bfloat16 const* e = reinterpret_cast<__nv_bfloat16 const*>(&packed);
#pragma unroll
    for (int j = 0; j < kVec; ++j)
    {
        float const w = __expf(__fmul_rn(capOf(__bfloat162float(e[j]), p.cap), tempInv) - rowMax);
        float const q = __fmul_rn(w, scale);
        float const d = bonus ? 0.0f : draftRow[e0 + j];
        items[j] = max(q - d, 0.0f);
    }
}

//! SPLIT: a call of at most kSmallBatchSplitMaxRows rows, whose row states svSplitFold published (one per rank).
template <bool SPLIT>
__global__ void __launch_bounds__(kVerifyThreads, 1) svFullVerifyKernel(FullParams p)
{
    extern __shared__ __align__(16) unsigned char smemRaw[];
    FullShared& s = *reinterpret_cast<FullShared*>(smemRaw);
    __shared__ cub::WarpReduce<float>::TempStorage warpTmp[kVerifyThreads / 32];
    using BlockReduceI = cub::BlockReduce<int, kVerifyThreads>;
    __shared__ typename BlockReduceI::TempStorage tempI;

    int const req = blockIdx.x;
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const RPR = p.rowsPerRequest;
    int const K = RPR - 1;
    int const V = p.vocab;
    int const numChunks = (V + kChunk - 1) / kChunk;
    FullLayout const L = fullLayout(p.base, p.maxRows, p.maxRequests);
    // No griddepcontrol.wait: svFold, the kernel before, triggers at its start, and this kernel reads nothing it
    // writes but through the exchange (polled); its other inputs were complete before svFold began.
    bool const stamps = p.debugRequest != nullptr;
    if (stamps && tid == 0)
    {
        s.stamp[0] = globalTimerNs();
    }

    // --- Stage 1: every row's block reduce of the last rank's per-thread fold states, as the fused sampler's
    // cub::BlockReduce<OnlineSoftmax, B> computes it (cub::WarpReduce per 32 threads, the group aggregates folded
    // in order); then the draft tokens' logits. SPLIT: every row's eight slice states (svSplitFold), merged in slice
    // order as smallBatchSplitOutputKernel merges them.
    {
        int const fb = gridDim.x * RPR <= 128 ? 1024 : 512;
        int const groups = SPLIT ? p.ranks : fb / 32;
        // Read before the polls below (the parameters were complete before svFold began).
        bool const filtered = requestFiltered(p.topKs, p.topPs, p.minPs, req, RPR, V);
        if constexpr (SPLIT)
        {
            // Warp j reads row j's states, lane r rank r's.
            if (warp < RPR && lane < p.ranks)
            {
                int const row = req * RPR + warp;
                uint32_t* const w = p.copy + L.final + (static_cast<long long>(row) * kVerifyThreads + lane) * 2;
                uint2 const v = await2(w, p.status, p.timeoutNs);
                *reinterpret_cast<uint2*>(w) = make_uint2(kSentinel, kSentinel);
                s.groupAgg[warp][lane] = OnlineSoftmax{__uint_as_float(v.x), __uint_as_float(v.y), lane};
            }
        }
        else
        {
            __shared__ cub::WarpReduce<OnlineSoftmax>::TempStorage warpTmpO[kVerifyThreads / 32];
            for (int item = warp; item < RPR * groups; item += kVerifyThreads / 32)
            {
                int const j = item / groups;
                int const g = item % groups;
                int const row = req * RPR + j;
                uint32_t* const w
                    = p.copy + L.final + (static_cast<long long>(row) * kVerifyThreads + g * 32 + lane) * 2;
                uint2 const v = await2(w, p.status, p.timeoutNs);
                *reinterpret_cast<uint2*>(w) = make_uint2(kSentinel, kSentinel);
                OnlineSoftmax const st{__uint_as_float(v.x), __uint_as_float(v.y), g * 32 + lane};
                OnlineSoftmax const agg
                    = cub::WarpReduce<OnlineSoftmax>(warpTmpO[warp]).Reduce(st, OnlineSoftmaxOp());
                if (lane == 0)
                {
                    s.groupAgg[j][g] = agg;
                }
                __syncwarp();
            }
        }
        if (filtered)
        {
            // The fold states just read were handed on after every rank staged the request's rows: order those
            // stores before the fallback kernels that read the staging rows after this kernel.
            __threadfence_system();
        }
        if (tid == 0 && p.forceMode == 2)
        {
            s.forceCount = p.forceCounter[0] + 1;
        }
        __syncthreads();
        if (tid < RPR)
        {
            int const row = req * RPR + tid;
            OnlineSoftmax acc = s.groupAgg[tid][0];
            for (int g = 1; g < groups; ++g)
            {
                acc = combineOnlineSoftmax(acc, s.groupAgg[tid][g]);
            }
            s.rowMax[tid] = acc.max;
            s.rowScale[tid] = 1.0f / acc.sum;
            float const t = p.temperatures[row];
            s.tempInv[tid] = t > 0.0f ? 1.0f / t : 1.0f / kTempEpsilon;
            int const k = p.topKs[row];
            if ((k > 0 && k < V) || p.topPs[row] < 1.0f || p.minPs[row] > 0.0f)
            {
                // A filtered row: its target distribution is not the unfiltered softmax this kernel computes; the
                // fallback kernels after it overwrite its request's outputs.
                atomicAdd(p.status + kStatusFilteredRows, 1);
            }
            if (tid < K)
            {
                uint32_t* const dx = p.copy + L.draftx + row;
                s.draftx[tid] = await(dx, p.status, p.timeoutNs);
                *dx = kSentinel;
            }
        }
        __syncthreads();
    }

    if (stamps && tid == 0)
    {
        s.stamp[1] = globalTimerNs();
    }
    // --- Stage 2: acceptance, the chain kernel's two loops (warp 0; lane 0 draws).
    long long const slot = p.slotIds[req];
    float const* const draftBase = p.draftProbs + slot * p.draftSlotStride;
    curandStatePhilox4_32_10_t state;
    if (warp == 0)
    {
        float q = 0.0f;
        float pd = 0.0f;
        int draftId = 0;
        if (lane < K)
        {
            draftId = p.draftTokens[req * K + lane];
            float const x = __uint_as_float(s.draftx[lane] << 16);
            float const w = __expf(__fmul_rn(capOf(x, p.cap), s.tempInv[lane]) - s.rowMax[lane]);
            q = __fmul_rn(w, s.rowScale[lane]);
            pd = draftBase[lane * p.draftStepStride + draftId];
        }
        if (lane == 0)
        {
            curand_init(p.seedArr[0], req, p.offsetArr[0], &state);
        }
        int pos = K;
        int accepted = 0;
        for (int i = 0; i < K; ++i)
        {
            float const qi = __shfl_sync(0xffffffffu, q, i);
            float const pi = __shfl_sync(0xffffffffu, pd, i);
            int const di = __shfl_sync(0xffffffffu, draftId, i);
            if (lane == 0)
            {
                float const u = curand_uniform(&state);
                if (pos == K)
                {
                    if (u * pi < qi)
                    {
                        p.outputTokens[req * RPR + i] = di;
                    }
                    else
                    {
                        pos = i;
                    }
                }
                if (pos != K)
                {
                    float const u2 = pos == i ? curand_uniform(&state) : u;
                    if (u2 * pi < qi)
                    {
                        ++accepted;
                    }
                }
            }
        }
        if (lane == 0)
        {
            s.pos = pos;
            s.accepted = pos == K ? K : pos + accepted;
        }
    }
    __syncthreads();
    int const pos = s.pos;
    int const posRow = req * RPR + pos;
    bool const bonus = pos == K;
    float const scale = s.rowScale[pos];
    float const rowMax = s.rowMax[pos];
    float const tempInv = s.tempInv[pos];
    float const* const draftRow = draftBase + (bonus ? 0 : pos) * p.draftStepStride;

    if (stamps && tid == 0)
    {
        s.stamp[2] = globalTimerNs();
    }
    // --- Stage 3: this rank's chunks of the residual: group sums, boundary lanes, last valid index.
    long long const lo = static_cast<long long>(p.rank) * p.shard;
    long long const hiOwn = p.rank == p.ranks - 1 ? static_cast<long long>(numChunks) * kChunk : lo + p.shard;
    int const cBegin = static_cast<int>(lo / kChunk);
    int const cEnd = static_cast<int>((hiOwn - 1) / kChunk);
    for (int c = cBegin; c <= cEnd; ++c)
    {
        float items[kVec];
        bool owned;
        residualItems(p, posRow, scale, rowMax, tempInv, draftRow, bonus, c, tid, items, owned);
        float const partial = cub::ThreadReduce(items, ::cuda::std::plus<>{});
        unsigned const ownMask = __ballot_sync(0xffffffffu, owned);
        long long const groupStart = static_cast<long long>(c) * kChunk + warp * 128;
        if (groupStart < V)
        {
            if (ownMask == 0xffffffffu)
            {
                float const agg = cub::WarpReduce<float>(warpTmp[warp]).Sum(partial);
                if (lane == 0)
                {
                    for (int i = 0; i < p.numPublish; ++i)
                    {
                        p.publish[i][L.agg + (static_cast<long long>(req) * kFullChunks + c) * 32 + warp] = __float_as_uint(agg);
                    }
                }
            }
            else if (ownMask != 0u && owned)
            {
                // A group split by the shard boundary k * shard inside it: each side's lanes.
                int const k = static_cast<int>((groupStart + 127) / p.shard);
                for (int i = 0; i < p.numPublish; ++i)
                {
                    p.publish[i][L.lanes + (static_cast<long long>(req) * kMaxRanks + k) * 32 + lane] = __float_as_uint(partial);
                }
            }
        }
        __syncwarp();
    }

    if (stamps && tid == 0)
    {
        s.stamp[3] = globalTimerNs();
    }
    // --- Stage 4: every chunk's sum (warp per chunk; lane g reads group g), the running sum, u, the crossing chunk.
    for (int c = warp; c < numChunks; c += kVerifyThreads / 32)
    {
        long long const cs = static_cast<long long>(c) * kChunk;
        long long const gs = cs + lane * 128;
        // The group a shard boundary splits, if any: the boundary's index k (0: none).
        long long const bnd = (gs / p.shard + 1) * static_cast<long long>(p.shard);
        bool const split = gs < V && bnd > gs && bnd < gs + 128 && bnd < static_cast<long long>(p.ranks) * p.shard;
        float agg = 0.0f;
        if (gs < V && !split)
        {
            uint32_t* const w = p.copy + L.agg + (static_cast<long long>(req) * kFullChunks + c) * 32 + lane;
            agg = __uint_as_float(await(w, p.status, p.timeoutNs));
            *w = kSentinel;
        }
        unsigned splitMask = __ballot_sync(0xffffffffu, split);
        while (splitMask)
        {
            int const g = __ffs(splitMask) - 1;
            splitMask &= splitMask - 1u;
            long long const gsg = cs + g * 128;
            int const k = static_cast<int>((gsg + 127) / p.shard);
            uint32_t* const w = p.copy + L.lanes + (static_cast<long long>(req) * kMaxRanks + k) * 32 + lane;
            float const part = __uint_as_float(await(w, p.status, p.timeoutNs));
            *w = kSentinel;
            float const ga = cub::WarpReduce<float>(warpTmp[warp]).Sum(part);
            __syncwarp();
            float const gav = __shfl_sync(0xffffffffu, ga, 0);
            if (lane == g)
            {
                agg = gav;
            }
        }
        float total = 0.0f;
        for (int g = 0; g < 32; ++g)
        {
            float const a = __shfl_sync(0xffffffffu, agg, g);
            total = g == 0 ? a : total + a;
        }
        if (lane == 0)
        {
            s.chunkSum[c] = total;
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        float sum = 0.0f;
        for (int c = 0; c < numChunks; ++c)
        {
            sum += s.chunkSum[c];
        }
        float const u = curand_uniform(&state) * sum;
        s.total = sum;
        s.u = u;
        float aggregate = 0.0f;
        int cross = -1;
        for (int c = 0; c < numChunks; ++c)
        {
            if (aggregate + s.chunkSum[c] > u)
            {
                cross = c;
                break;
            }
            aggregate += s.chunkSum[c];
        }
        s.aggBefore = aggregate;
        s.crossChunk = cross;
        s.sampled = V;
        s.lastValid = -1;
    }
    __syncthreads();

    if (stamps && tid == 0)
    {
        s.stamp[4] = globalTimerNs();
    }
    // --- Stage 5: the crossing chunk's values from their holders, then the deterministic scan.
    int const cross = s.crossChunk;
    if (cross >= 0)
    {
        {
            float items[kVec];
            bool owned;
            residualItems(p, posRow, scale, rowMax, tempInv, draftRow, bonus, cross, tid, items, owned);
            if (owned)
            {
                uint4 const v = make_uint4(__float_as_uint(items[0]), __float_as_uint(items[1]), __float_as_uint(items[2]),
                    __float_as_uint(items[3]));
                for (int i = 0; i < p.numPublish; ++i)
                {
                    *reinterpret_cast<uint4*>(p.publish[i] + L.cross + static_cast<long long>(req) * kChunk + tid * kVec) = v;
                }
            }
        }
        float in[kVec];
        bool valid[kVec];
        uint32_t* const w = p.copy + L.cross + static_cast<long long>(req) * kChunk + tid * kVec;
#pragma unroll
        for (int q = 0; q < kVec; ++q)
        {
            float const x = __uint_as_float(await(w + q, p.status, p.timeoutNs));
            w[q] = kSentinel;
            in[q] = x > 0 ? x : 0;
            valid[q] = x > 0 && cross * kChunk + tid * kVec + q < V;
        }
        float cdf[kVec];
        deterministicInclusiveSum(in, cdf, s.scanPrefix);
        float const aggregate = s.aggBefore;
        float const u = s.u;
#pragma unroll
        for (int q = 0; q < kVec; ++q)
        {
            if ((cdf[q] + aggregate > u) && valid[q])
            {
                atomicMin(&s.sampled, cross * kChunk + tid * kVec + q);
            }
        }
        __syncthreads();
    }
    // --- Stage 6 (rare: the scan found no crossing, or u reached the total): the chain kernel falls back to
    // the last valid index of the chunks it walked; each rank sends its largest one, every rank takes the max.
    if (s.sampled == V)
    {
        int const lastChunk = cross >= 0 ? cross : numChunks - 1;
        int best = -1;
        for (int c = cBegin; c <= min(cEnd, lastChunk); ++c)
        {
            float items[kVec];
            bool owned;
            residualItems(p, posRow, scale, rowMax, tempInv, draftRow, bonus, c, tid, items, owned);
#pragma unroll
            for (int j = 0; j < kVec; ++j)
            {
                long long const e = static_cast<long long>(c) * kChunk + tid * kVec + j;
                if (owned && items[j] > 0 && e < V)
                {
                    best = static_cast<int>(e);
                }
            }
        }
        int const rankBest = BlockReduceI(tempI).Reduce(best, MaxIntOp());
        if (tid == 0)
        {
            for (int i = 0; i < p.numPublish; ++i)
            {
                p.publish[i][L.lastv + static_cast<long long>(req) * kFullChunks * 2 + p.rank]
                    = static_cast<uint32_t>(rankBest + 1);
            }
        }
        __syncthreads();
        if (tid < p.ranks)
        {
            uint32_t* const w = p.copy + L.lastv + static_cast<long long>(req) * kFullChunks * 2 + tid;
            int const v = static_cast<int>(await(w, p.status, p.timeoutNs)) - 1;
            *w = kSentinel;
            atomicMax(&s.lastValid, v);
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        int sampled = s.sampled;
        if (sampled == V)
        {
            sampled = s.lastValid;
        }
        if (sampled < 0)
        {
            atomicAdd(p.status + kStatusFlaggedRows, 1);
            sampled = 0;
        }
        p.outputTokens[req * RPR + pos] = sampled;
        for (int i = pos + 1; i < RPR; ++i)
        {
            p.outputTokens[req * RPR + i] = -1;
        }
        p.outputAccepted[req] = s.accepted;
        int emitted = pos + 1;
        if (p.forceMode != 0)
        {
            for (int i = 0; i < K; ++i)
            {
                p.outputTokens[req * RPR + 1 + i] = p.draftTokens[req * K + i];
            }
            emitted = p.forceBase;
            if (p.forceMode == 2)
            {
                long long const index
                    = (s.forceCount * kForceCounterStride + static_cast<long long>(req) * kForceSlotStride)
                    & p.forcePoolMask;
                int const extra = p.forcePool[index] < p.forceFrac ? 1 : 0;
                emitted = min(p.forceBase + extra, p.forceMax);
                // Every CTA has read the counter at its start; the last one to finish advances it.
                __threadfence();
                if (atomicAdd(p.ticket, 1) == static_cast<int>(gridDim.x) - 1)
                {
                    p.forceCounter[0] = s.forceCount;
                    *p.ticket = 0;
                    __threadfence();
                }
            }
        }
        p.outputEmitted[req] = emitted;
        if (p.debugRequest != nullptr)
        {
            float* const d = p.debugRequest + static_cast<long long>(req) * kDebugRequestWords;
            d[0] = s.total;
            d[1] = s.u;
            d[2] = s.aggBefore;
            d[3] = __int_as_float(cross);
            d[4] = __int_as_float(pos);
            d[5] = __int_as_float(0);
            unsigned long long const now = globalTimerNs();
            d[8] = static_cast<float>(s.stamp[1] - s.stamp[0]);
            d[9] = static_cast<float>(s.stamp[2] - s.stamp[1]);
            d[10] = static_cast<float>(s.stamp[3] - s.stamp[2]);
            d[11] = static_cast<float>(s.stamp[4] - s.stamp[3]);
            d[12] = static_cast<float>(now - s.stamp[4]);
        }
    }
    gridDependencyTrigger();
}

struct FilteredProbsParams
{
    //! The built-in target-distribution call of the step: logits = the FP32 capped rows [rows, vocab] this kernel
    //! writes (filtered requests only), outputProbs = [rows, vocab], the step's per-row parameters, numRows = rows.
    tensorrt_llm::kernels::FusedSamplingParams fs;
    uint2 const* stagingOf[kMaxRanks]; //!< every rank's staging rows [maxRows][shardVecs], in rank order
    long long const* slotIds;           //!< [requests]
    long long dummySlot;                //!< <= 0: no padding requests
    int shardVecs;
    int rowsPerRequest;
    Cap cap;
};

//! Vectors each thread of svFilteredProbs loads per batch from the ranks' staging rows (all in flight together).
constexpr int kFilteredGatherBatch = 4;

//! One CTA of the fused sampler's block per row: a row of a filtered request gathered from the ranks' staging rows,
//! soft-capped into the FP32 row, then the shipped body's target distribution of it (the built-in
//! fusedSamplingKernel<float, BLOCK, false, true>, which, like this entry point, carries no launch bounds). Every
//! CTA waits for the kernel before it (svFullVerify, whose reads of the fold states order the staged rows) and lets
//! the chain kernel after it launch at once (it waits for this grid's completion).
template <int BLOCK>
__global__ void svFilteredProbsKernel(FilteredProbsParams p)
{
    __shared__ tensorrt_llm::kernels::fusedSampling::FusedSamplingShared<BLOCK> shared;
    gridDependencyTrigger();
    int const row = blockIdx.x;
    int const vocab = p.fs.vocabSize;
    // The parameters were complete before svFold began: read them before the wait. A CUDA-graph padding request
    // (nobody reads its outputs; the built-in zeroes its rows) keeps svFullVerify's.
    int const req = row / p.rowsPerRequest;
    bool const filtered = requestFiltered(p.fs.topKs, p.fs.topPs, p.fs.minPs, req, p.rowsPerRequest, vocab)
        && !(p.dummySlot > 0 && p.slotIds[req] == p.dummySlot);
    gridDependencyWait();
    if (!filtered)
    {
        return;
    }
    int const sv = p.shardVecs;
    int const vecCount = vocab / 4;
    float4* const dst
        = reinterpret_cast<float4*>(const_cast<void*>(p.fs.logits)) + static_cast<long long>(row) * vecCount;
    for (int v0 = threadIdx.x; v0 < vecCount; v0 += kFilteredGatherBatch * BLOCK)
    {
        uint2 buf[kFilteredGatherBatch];
#pragma unroll
        for (int u = 0; u < kFilteredGatherBatch; ++u)
        {
            int const v = v0 + u * BLOCK;
            if (v < vecCount)
            {
                int const r = v / sv;
                buf[u] = loadRelaxedSys2(p.stagingOf[r] + static_cast<long long>(row) * sv + (v - r * sv));
            }
        }
#pragma unroll
        for (int u = 0; u < kFilteredGatherBatch; ++u)
        {
            int const v = v0 + u * BLOCK;
            if (v < vecCount)
            {
                __nv_bfloat16 const* e = reinterpret_cast<__nv_bfloat16 const*>(&buf[u]);
                dst[v] = make_float4(capOf(__bfloat162float(e[0]), p.cap), capOf(__bfloat162float(e[1]), p.cap),
                    capOf(__bfloat162float(e[2]), p.cap), capOf(__bfloat162float(e[3]), p.cap));
            }
        }
    }
    __syncthreads();
    tensorrt_llm::kernels::fusedSampling::fusedSamplingBody<float, BLOCK, false, true>(p.fs, shared);
}

//! Whether the fallback serves row `row`'s request: a filter on one of its rows, and not a CUDA-graph padding request.
//! Called by every thread of the CTA (requestFiltered's warp vote); the parameters were complete before svFold began.
__device__ __forceinline__ bool fallbackRow(FilteredProbsParams const& p, int row)
{
    int const req = row / p.rowsPerRequest;
    return requestFiltered(p.fs.topKs, p.fs.topPs, p.fs.minPs, req, p.rowsPerRequest, p.fs.vocabSize)
        && !(p.dummySlot > 0 && p.slotIds[req] == p.dummySlot);
}

// The fallback's target distributions of a call of at most kSmallBatchSplitMaxRows rows: the built-in launcher's three
// multi-CTA kernels (launchFusedSamplingMultiCta, probabilities only), each body the shipped one
// (fusedSamplingMultiCta.cuh) with the same grid and block, on the rows of the requests the fallback serves. Each CTA
// lets the next kernel launch at once, reads the parameters, waits for the kernel before it (svFullVerify, whose reads
// of the slice states order the staged rows, then each other), and returns on a row it does not serve.

//! Grid rows * kSmallBatchSplits, block kSmallBatchSplitBlock: slice s of the row -- rank s's shard -- gathered from
//! rank s's staging row and soft-capped into the FP32 row, then smallBatchSplitStatsKernel's body.
__global__ void svFilteredSplitStatsKernel(FilteredProbsParams p)
{
    namespace fs = tensorrt_llm::kernels::fusedSampling;
    gridDependencyTrigger();
    int const row = blockIdx.x / fs::kSmallBatchSplits;
    int const split = blockIdx.x % fs::kSmallBatchSplits;
    bool const serve = fallbackRow(p, row);
    gridDependencyWait();
    if (!serve)
    {
        return;
    }
    int const sv = p.shardVecs;
    float4* const dst = reinterpret_cast<float4*>(const_cast<void*>(p.fs.logits))
        + static_cast<long long>(row) * (p.fs.vocabSize / 4) + static_cast<long long>(split) * sv;
    uint2 const* const src = p.stagingOf[split] + static_cast<long long>(row) * sv;
    for (int v0 = threadIdx.x; v0 < sv; v0 += kFilteredGatherBatch * fs::kSmallBatchSplitBlock)
    {
        uint2 buf[kFilteredGatherBatch];
#pragma unroll
        for (int u = 0; u < kFilteredGatherBatch; ++u)
        {
            int const v = v0 + u * fs::kSmallBatchSplitBlock;
            if (v < sv)
            {
                buf[u] = loadRelaxedSys2(src + v);
            }
        }
#pragma unroll
        for (int u = 0; u < kFilteredGatherBatch; ++u)
        {
            int const v = v0 + u * fs::kSmallBatchSplitBlock;
            if (v < sv)
            {
                __nv_bfloat16 const* e = reinterpret_cast<__nv_bfloat16 const*>(&buf[u]);
                dst[v] = make_float4(capOf(__bfloat162float(e[0]), p.cap), capOf(__bfloat162float(e[1]), p.cap),
                    capOf(__bfloat162float(e[2]), p.cap), capOf(__bfloat162float(e[3]), p.cap));
            }
        }
    }
    __syncthreads();
    fs::smallBatchSplitStatsBody<float>(p.fs);
}

//! Grid rows * kSmallBatchSplits, block kSmallBatchSplitBlock: smallBatchSplitOutputKernel<float, false>'s body.
__global__ void svFilteredSplitOutputKernel(FilteredProbsParams p)
{
    namespace fs = tensorrt_llm::kernels::fusedSampling;
    gridDependencyTrigger();
    bool const serve = fallbackRow(p, static_cast<int>(blockIdx.x) / fs::kSmallBatchSplits);
    gridDependencyWait();
    if (!serve)
    {
        return;
    }
    fs::smallBatchSplitOutputBody<float, false>(p.fs);
}

//! Grid rows, block kWideBlock: smallBatchSplitFinalizeKernel<float, false>'s body.
__global__ void svFilteredSplitFinalizeKernel(FilteredProbsParams p)
{
    namespace fs = tensorrt_llm::kernels::fusedSampling;
    gridDependencyTrigger();
    bool const serve = fallbackRow(p, static_cast<int>(blockIdx.x));
    gridDependencyWait();
    if (!serve)
    {
        return;
    }
    fs::smallBatchSplitFinalizeBody<float, false>(p.fs);
}

// ---------------------------------------------------------------------------------------
// Host launchers (torch ops).

void select(at::Tensor const& local, at::Tensor const& topKs, at::Tensor const& topPs, at::Tensor const& minPs,
    std::optional<at::Tensor> const& slotIds, int64_t dummySlot, int64_t rank, int64_t rowsPerRequest, int64_t maxRows,
    int64_t vocab, int64_t publish0, int64_t publish1, std::optional<at::Tensor> const& forceCounter, bool pdl)
{
    TORCH_CHECK(local.is_cuda() && local.scalar_type() == at::kBFloat16 && local.dim() == 2, "local: [rows, shard] BF16");
    TORCH_CHECK(local.stride(1) == 1, "local: unit column stride");
    int const rows = static_cast<int>(local.size(0));
    int const shard = static_cast<int>(local.size(1));
    TORCH_CHECK(shard % 8 == 0 && (local.stride(0) % 8) == 0, "shard and row stride must be multiples of 8");
    TORCH_CHECK(rows <= maxRows, "rows above the exchange's capacity");
    if (rows == 0)
    {
        return;
    }
    at::cuda::CUDAGuard guard(local.device());
    SelectParams p{};
    p.local = reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr());
    p.localStride = local.stride(0);
    p.rows = rows;
    p.shard = shard;
    p.rank = static_cast<int>(rank);
    p.rowsPerRequest = static_cast<int>(rowsPerRequest);
    p.maxRows = static_cast<int>(maxRows);
    p.vocab = static_cast<int>(vocab);
    p.topKs = topKs.data_ptr<int>();
    p.topPs = topPs.data_ptr<float>();
    p.minPs = minPs.data_ptr<float>();
    p.slotIds = slotIds.has_value() ? reinterpret_cast<long long const*>(slotIds->data_ptr<int64_t>()) : nullptr;
    p.dummySlot = dummySlot;
    p.publish[0] = reinterpret_cast<uint32_t*>(publish0);
    p.publish[1] = reinterpret_cast<uint32_t*>(publish1);
    p.numPublish = publish1 != 0 ? 2 : 1;
    p.forceCounter = forceCounter.has_value() ? reinterpret_cast<long long*>(forceCounter->data_ptr<int64_t>()) : nullptr;
    size_t const smemBytes = ((shard * 2 + 15) / 16) * 16 + kSelectWarps * 256 * sizeof(int);
    static size_t configured = 0;
    if (smemBytes > configured)
    {
        C10_CUDA_CHECK(cudaFuncSetAttribute(svSelectKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes)));
        configured = smemBytes;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows);
    cfg.blockDim = dim3(kSelectThreads);
    cfg.dynamicSmemBytes = smemBytes;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svSelectKernel, p));
}

void verify(int64_t copy, int64_t ranks, int64_t maxRows, int64_t rowsPerRequest, int64_t vocab, int64_t probsBlock,
    double multiplier, double invCap, double cap, at::Tensor const& temperatures, at::Tensor const& topKs,
    at::Tensor const& draftTokens, at::Tensor const& draftProbs, at::Tensor const& slotIds, int64_t dummySlot,
    at::Tensor const& seed, at::Tensor const& offset, at::Tensor& outputTokens, at::Tensor& outputAccepted,
    at::Tensor& outputEmitted, at::Tensor& status, int64_t timeoutMs, std::optional<at::Tensor> debugKeptIdx,
    std::optional<at::Tensor> debugKeptP, std::optional<at::Tensor> debugKeptCount,
    std::optional<at::Tensor> debugRequest, int64_t forceMode, int64_t forceBase, int64_t forceMax, double forceFrac,
    std::optional<at::Tensor> const& forcePool, std::optional<at::Tensor> const& forceCounter, bool pdl)
{
    int const requests = static_cast<int>(draftTokens.size(0));
    if (requests == 0)
    {
        return;
    }
    TORCH_CHECK(rowsPerRequest >= 2 && rowsPerRequest <= kMaxRowsPerRequest, "rows per request out of range");
    TORCH_CHECK(ranks >= 1 && ranks <= kMaxRanks, "ranks out of range");
    TORCH_CHECK(draftTokens.scalar_type() == at::kInt && draftTokens.is_contiguous(), "draft tokens: int32 contiguous");
    TORCH_CHECK(draftTokens.size(1) == rowsPerRequest - 1, "draft tokens: [requests, K]");
    TORCH_CHECK(draftProbs.scalar_type() == at::kFloat && draftProbs.dim() == 3 && draftProbs.stride(2) == 1,
        "draft probs: [slots, steps, vocab] FP32");
    TORCH_CHECK(draftProbs.size(2) == vocab, "draft probs: vocabulary width");
    TORCH_CHECK(probsBlock == 1024 || probsBlock == 512, "probs block");
    at::cuda::CUDAGuard guard(draftTokens.device());
    VerifyParams p{};
    p.copy = reinterpret_cast<uint32_t*>(copy);
    p.ranks = static_cast<int>(ranks);
    p.maxRows = static_cast<int>(maxRows);
    p.requests = requests;
    p.rowsPerRequest = static_cast<int>(rowsPerRequest);
    p.vocab = static_cast<int>(vocab);
    p.probsBlock = static_cast<int>(probsBlock);
    p.cap = Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    p.temperatures = temperatures.data_ptr<float>();
    p.topKs = topKs.data_ptr<int>();
    p.draftTokens = draftTokens.data_ptr<int>();
    p.draftProbs = draftProbs.data_ptr<float>();
    p.draftSlotStride = draftProbs.stride(0);
    p.draftStepStride = draftProbs.stride(1);
    p.slotIds = reinterpret_cast<long long const*>(slotIds.data_ptr<int64_t>());
    p.dummySlot = dummySlot;
    p.seedArr = reinterpret_cast<unsigned long long const*>(seed.data_ptr<int64_t>());
    p.offsetArr = reinterpret_cast<unsigned long long const*>(offset.data_ptr<int64_t>());
    p.outputTokens = outputTokens.data_ptr<int>();
    p.outputAccepted = outputAccepted.data_ptr<int>();
    p.outputEmitted = outputEmitted.data_ptr<int>();
    p.status = status.data_ptr<int>();
    p.timeoutNs = static_cast<unsigned long long>(timeoutMs) * 1000000ull;
    p.debugKeptIdx = debugKeptIdx.has_value() ? debugKeptIdx->data_ptr<int>() : nullptr;
    p.debugKeptP = debugKeptP.has_value() ? debugKeptP->data_ptr<float>() : nullptr;
    p.debugKeptCount = debugKeptCount.has_value() ? debugKeptCount->data_ptr<int>() : nullptr;
    p.debugRequest = debugRequest.has_value() ? debugRequest->data_ptr<float>() : nullptr;
    p.forceMode = static_cast<int>(forceMode);
    p.forceBase = static_cast<int>(forceBase);
    p.forceMax = static_cast<int>(forceMax);
    p.forceFrac = static_cast<float>(forceFrac);
    p.forcePool = forcePool.has_value() ? forcePool->data_ptr<float>() : nullptr;
    p.forcePoolMask = forcePool.has_value() ? forcePool->numel() - 1 : 0;
    p.forceCounter = forceCounter.has_value() ? reinterpret_cast<long long const*>(forceCounter->data_ptr<int64_t>()) : nullptr;
    TORCH_CHECK(forceMode != 2 || (p.forcePool != nullptr && p.forceCounter != nullptr), "fractional forced acceptance needs the pool and counter");
    TORCH_CHECK((vocab + kChunk - 1) / kChunk <= kMaxChunks, "vocabulary above the chunk table");
    size_t const smemBytes = sizeof(VerifyShared);
    static bool configured = false;
    if (!configured)
    {
        C10_CUDA_CHECK(cudaFuncSetAttribute(svVerifyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes)));
        configured = true;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(requests);
    cfg.blockDim = dim3(kVerifyThreads);
    cfg.dynamicSmemBytes = smemBytes;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svVerifyKernel, p));
}

int64_t fullWords(int64_t maxRows, int64_t maxRequests)
{
    return fullLayout(0, static_cast<int>(maxRows), static_cast<int>(maxRequests)).words;
}

//! Whether the built-in target distribution of a call of `rows` rows over `vocab` runs the multi-CTA family
//! (shouldUseMultiCta with the probabilities requested): fold and full_verify then take the slice path.
bool splitCall(int64_t rows, int64_t vocab)
{
    namespace fs = tensorrt_llm::kernels::fusedSampling;
    return rows <= fs::kSmallBatchSplitMaxRows && vocab >= fs::kSmallBatchSplitMinVocab;
}

void fold(at::Tensor const& local, at::Tensor const& temperatures, at::Tensor const& topKs, at::Tensor const& topPs,
    at::Tensor const& minPs, at::Tensor const& draftTokens, int64_t rank, int64_t ranks, int64_t rowsPerRequest,
    int64_t maxRows, int64_t maxRequests, int64_t base, double multiplier, double invCap, double cap, int64_t copy,
    int64_t next, at::IntArrayRef publish, int64_t staging, at::Tensor& status, int64_t timeoutMs,
    std::optional<at::Tensor> const& forceCounter, bool pdl)
{
    TORCH_CHECK(local.is_cuda() && local.scalar_type() == at::kBFloat16 && local.dim() == 2 && local.stride(1) == 1,
        "local: [rows, shard] BF16");
    int const rows = static_cast<int>(local.size(0));
    int const shard = static_cast<int>(local.size(1));
    TORCH_CHECK(shard % 4 == 0 && (local.stride(0) % 4) == 0, "shard and row stride must be multiples of 4");
    TORCH_CHECK(rows <= maxRows && rows / rowsPerRequest <= maxRequests, "rows above the exchange's capacity");
    TORCH_CHECK((next == 0) == (rank == ranks - 1), "next copy: every rank but the last");
    TORCH_CHECK(topKs.scalar_type() == at::kInt && topPs.scalar_type() == at::kFloat && minPs.scalar_type() == at::kFloat
            && topKs.numel() >= rows && topPs.numel() >= rows && minPs.numel() >= rows && topKs.is_contiguous()
            && topPs.is_contiguous() && minPs.is_contiguous(),
        "top_ks int32, top_ps / min_ps FP32, [>= rows] contiguous");
    TORCH_CHECK(staging % 8 == 0, "staging rows must be 8-byte aligned");
    if (rows == 0)
    {
        return;
    }
    at::cuda::CUDAGuard guard(local.device());
    FoldParams p{};
    p.local = reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr());
    p.localStride = local.stride(0);
    p.rows = rows;
    p.shard = shard;
    p.rank = static_cast<int>(rank);
    p.ranks = static_cast<int>(ranks);
    p.rowsPerRequest = static_cast<int>(rowsPerRequest);
    p.maxRows = static_cast<int>(maxRows);
    p.maxRequests = static_cast<int>(maxRequests);
    p.base = base;
    p.cap = Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    p.temperatures = temperatures.data_ptr<float>();
    p.topKs = topKs.data_ptr<int>();
    p.topPs = topPs.data_ptr<float>();
    p.minPs = minPs.data_ptr<float>();
    p.draftTokens = draftTokens.data_ptr<int>();
    p.staging = reinterpret_cast<uint2*>(staging);
    p.copy = reinterpret_cast<uint32_t*>(copy);
    p.next = reinterpret_cast<uint32_t*>(next);
    TORCH_CHECK(publish.size() >= 1 && publish.size() <= static_cast<size_t>(kMaxRanks), "1..8 publish targets");
    p.numPublish = static_cast<int>(publish.size());
    for (size_t i = 0; i < publish.size(); ++i)
    {
        p.publish[i] = reinterpret_cast<uint32_t*>(publish[i]);
    }
    p.status = status.data_ptr<int>();
    p.timeoutNs = static_cast<unsigned long long>(timeoutMs) * 1000000ull;
    p.forceCounter = forceCounter.has_value() ? reinterpret_cast<long long*>(forceCounter->data_ptr<int64_t>()) : nullptr;
    bool const split = splitCall(rows, ranks * shard);
    int const block = split ? kSplitThreads : rows <= 128 ? 1024 : 512;
    if (split)
    {
        TORCH_CHECK(ranks == tensorrt_llm::kernels::fusedSampling::kSmallBatchSplits
                && shard <= kSplitElems * kSplitThreads,
            "a call of at most 32 rows needs 8 ranks (the built-in's 8 slices) and a shard of at most ",
            kSplitElems * kSplitThreads);
    }
    else
    {
        TORCH_CHECK((shard / 4 + block - 1) / block <= (block == 1024 ? 8 : 16), "shard too wide for the fold");
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (split)
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svSplitFoldKernel, p));
    }
    else if (block == 1024)
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFoldKernel<1024>, p));
    }
    else
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFoldKernel<512>, p));
    }
}

void fullVerify(at::Tensor const& local, int64_t rank, int64_t ranks, int64_t rowsPerRequest, int64_t maxRows,
    int64_t maxRequests, int64_t base, int64_t vocab, double multiplier, double invCap, double cap,
    at::Tensor const& temperatures, at::Tensor const& topKs, at::Tensor const& topPs, at::Tensor const& minPs,
    at::Tensor const& draftTokens, at::Tensor const& draftProbs, at::Tensor const& slotIds, at::Tensor const& seed,
    at::Tensor const& offset, int64_t copy, at::IntArrayRef publish, at::Tensor& outputTokens, at::Tensor& outputAccepted,
    at::Tensor& outputEmitted, at::Tensor& status, int64_t timeoutMs, std::optional<at::Tensor> debugRequest,
    int64_t forceMode, int64_t forceBase, int64_t forceMax, double forceFrac, std::optional<at::Tensor> const& forcePool,
    std::optional<at::Tensor> const& forceCounter, std::optional<at::Tensor> const& ticket, bool pdl)
{
    int const requests = static_cast<int>(draftTokens.size(0));
    if (requests == 0)
    {
        return;
    }
    TORCH_CHECK(rowsPerRequest >= 2 && rowsPerRequest <= kMaxRowsPerRequest, "rows per request out of range");
    TORCH_CHECK(draftTokens.scalar_type() == at::kInt && draftTokens.is_contiguous(), "draft tokens: int32 contiguous");
    TORCH_CHECK(draftProbs.scalar_type() == at::kFloat && draftProbs.dim() == 3 && draftProbs.stride(2) == 1
            && draftProbs.size(2) == vocab,
        "draft probs: [slots, steps, vocab] FP32");
    TORCH_CHECK((vocab + kChunk - 1) / kChunk <= kFullChunks, "vocabulary above the chunk table");
    TORCH_CHECK(requests <= maxRequests, "requests above the exchange's capacity");
    at::cuda::CUDAGuard guard(draftTokens.device());
    FullParams p{};
    p.local = reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr());
    p.localStride = local.stride(0);
    p.shard = static_cast<int>(local.size(1));
    p.rank = static_cast<int>(rank);
    p.ranks = static_cast<int>(ranks);
    p.rowsPerRequest = static_cast<int>(rowsPerRequest);
    p.maxRows = static_cast<int>(maxRows);
    p.maxRequests = static_cast<int>(maxRequests);
    p.vocab = static_cast<int>(vocab);
    p.base = base;
    p.cap = Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    p.temperatures = temperatures.data_ptr<float>();
    p.topKs = topKs.data_ptr<int>();
    p.topPs = topPs.data_ptr<float>();
    p.minPs = minPs.data_ptr<float>();
    p.draftTokens = draftTokens.data_ptr<int>();
    p.draftProbs = draftProbs.data_ptr<float>();
    p.draftSlotStride = draftProbs.stride(0);
    p.draftStepStride = draftProbs.stride(1);
    p.slotIds = reinterpret_cast<long long const*>(slotIds.data_ptr<int64_t>());
    p.seedArr = reinterpret_cast<unsigned long long const*>(seed.data_ptr<int64_t>());
    p.offsetArr = reinterpret_cast<unsigned long long const*>(offset.data_ptr<int64_t>());
    p.copy = reinterpret_cast<uint32_t*>(copy);
    TORCH_CHECK(publish.size() >= 1 && publish.size() <= static_cast<size_t>(kMaxRanks), "1..8 publish targets");
    p.numPublish = static_cast<int>(publish.size());
    for (size_t i = 0; i < publish.size(); ++i)
    {
        p.publish[i] = reinterpret_cast<uint32_t*>(publish[i]);
    }
    p.outputTokens = outputTokens.data_ptr<int>();
    p.outputAccepted = outputAccepted.data_ptr<int>();
    p.outputEmitted = outputEmitted.data_ptr<int>();
    p.status = status.data_ptr<int>();
    p.timeoutNs = static_cast<unsigned long long>(timeoutMs) * 1000000ull;
    p.forceMode = static_cast<int>(forceMode);
    p.forceBase = static_cast<int>(forceBase);
    p.forceMax = static_cast<int>(forceMax);
    p.forceFrac = static_cast<float>(forceFrac);
    p.forcePool = forcePool.has_value() ? forcePool->data_ptr<float>() : nullptr;
    p.forcePoolMask = forcePool.has_value() ? forcePool->numel() - 1 : 0;
    p.forceCounter = forceCounter.has_value() ? reinterpret_cast<long long*>(forceCounter->data_ptr<int64_t>()) : nullptr;
    p.ticket = ticket.has_value() ? ticket->data_ptr<int>() : nullptr;
    TORCH_CHECK(forceMode != 2 || (p.forcePool != nullptr && p.forceCounter != nullptr && p.ticket != nullptr),
        "fractional forced acceptance needs the pool, the counter and the ticket");
    p.debugRequest = debugRequest.has_value() ? debugRequest->data_ptr<float>() : nullptr;
    bool const split = splitCall(static_cast<int64_t>(requests) * rowsPerRequest, vocab);
    if (split)
    {
        TORCH_CHECK(ranks == tensorrt_llm::kernels::fusedSampling::kSmallBatchSplits && ranks * p.shard == vocab,
            "a call of at most 32 rows needs 8 ranks (the built-in's 8 slices) and vocab = 8 * shard");
    }
    size_t const smemBytes = sizeof(FullShared);
    static bool configured[2] = {false, false};
    if (!configured[split])
    {
        C10_CUDA_CHECK(cudaFuncSetAttribute(split ? svFullVerifyKernel<true> : svFullVerifyKernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes)));
        configured[split] = true;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(requests);
    cfg.blockDim = dim3(kVerifyThreads);
    cfg.dynamicSmemBytes = smemBytes;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (split)
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFullVerifyKernel<true>, p));
    }
    else
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFullVerifyKernel<false>, p));
    }
}

void filteredProbs(at::Tensor const& temperatures, at::Tensor const& topKs, at::Tensor const& topPs,
    at::Tensor const& minPs, at::Tensor const& slotIds, int64_t dummySlot, at::IntArrayRef stagingOf, int64_t shard,
    int64_t rowsPerRequest, int64_t vocab, double multiplier, double invCap, double cap, at::Tensor& capped,
    at::Tensor& probs, bool pdl)
{
    namespace fs = tensorrt_llm::kernels::fusedSampling;
    int const rows = static_cast<int>(capped.size(0));
    if (rows == 0)
    {
        return;
    }
    int const ranks = static_cast<int>(stagingOf.size());
    TORCH_CHECK(ranks >= 1 && ranks <= kMaxRanks && static_cast<int64_t>(ranks) * shard == vocab && shard % 4 == 0,
        "one staging address per rank, vocab = ranks * shard, shard a multiple of 4");
    TORCH_CHECK(capped.scalar_type() == at::kFloat && capped.dim() == 2 && capped.size(1) == vocab
            && capped.is_contiguous() && probs.scalar_type() == at::kFloat && probs.dim() == 2
            && probs.size(0) == rows && probs.size(1) == vocab && probs.is_contiguous(),
        "capped / probs: [rows, vocab] FP32 contiguous");
    TORCH_CHECK(rows % rowsPerRequest == 0, "whole requests only");
    TORCH_CHECK(slotIds.scalar_type() == at::kLong && slotIds.is_contiguous() && slotIds.numel() >= rows / rowsPerRequest,
        "slot ids: [>= requests] int64 contiguous");
    // The built-in target distribution of at most kSmallBatchSplitMaxRows rows runs the multi-CTA family on 8 slices,
    // slice s gathered from rank s's staging rows.
    TORCH_CHECK(!splitCall(rows, vocab) || ranks == fs::kSmallBatchSplits,
        "the built-in runs 8 slices per row at this row count: 8 staging addresses");
    TORCH_CHECK(temperatures.scalar_type() == at::kFloat && topKs.scalar_type() == at::kInt
            && topPs.scalar_type() == at::kFloat && minPs.scalar_type() == at::kFloat && temperatures.numel() >= rows
            && topKs.numel() >= rows && topPs.numel() >= rows && minPs.numel() >= rows && temperatures.is_contiguous()
            && topKs.is_contiguous() && topPs.is_contiguous() && minPs.is_contiguous(),
        "per-row parameters: [>= rows] contiguous");
    at::cuda::CUDAGuard guard(capped.device());
    FilteredProbsParams p{};
    p.fs.logits = capped.data_ptr<float>();
    p.fs.temperatures = temperatures.data_ptr<float>();
    p.fs.topKs = topKs.data_ptr<int>();
    p.fs.topPs = topPs.data_ptr<float>();
    p.fs.minPs = minPs.data_ptr<float>();
    p.fs.outputProbs = probs.data_ptr<float>();
    p.fs.numRows = rows;
    p.fs.vocabSize = static_cast<int32_t>(vocab);
    for (int r = 0; r < ranks; ++r)
    {
        TORCH_CHECK(stagingOf[r] % 8 == 0, "staging rows must be 8-byte aligned");
        p.stagingOf[r] = reinterpret_cast<uint2 const*>(stagingOf[r]);
    }
    p.slotIds = reinterpret_cast<long long const*>(slotIds.data_ptr<int64_t>());
    p.dummySlot = dummySlot;
    p.shardVecs = static_cast<int>(shard / 4);
    p.rowsPerRequest = static_cast<int>(rowsPerRequest);
    p.cap = Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    int const block = rows <= fs::kWideBlockMaxRows ? fs::kWideBlock : fs::kNarrowBlock;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (fs::shouldUseMultiCta(p.fs))
    {
        // launchFusedSamplingMultiCta's grids (probabilities only).
        cfg.gridDim = dim3(rows * fs::kSmallBatchSplits);
        cfg.blockDim = dim3(fs::kSmallBatchSplitBlock);
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFilteredSplitStatsKernel, p));
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFilteredSplitOutputKernel, p));
        cfg.gridDim = dim3(rows);
        cfg.blockDim = dim3(fs::kWideBlock);
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFilteredSplitFinalizeKernel, p));
    }
    else if (block == fs::kWideBlock)
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFilteredProbsKernel<fs::kWideBlock>, p));
    }
    else
    {
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, svFilteredProbsKernel<fs::kNarrowBlock>, p));
    }
}

int64_t blockWords()
{
    return kBlockWords;
}

int64_t capacity()
{
    return kCap;
}

int64_t keptMax()
{
    return kKeptMax;
}

int64_t verifySmemBytes()
{
    return static_cast<int64_t>(sizeof(VerifyShared));
}

// ---- Test helpers -------------------------------------------------------------------------

//! keys -> capped FP32 values of every BF16 bit pattern (monotonicity check of the cap).
__global__ void capTableKernel(float* out, Cap c)
{
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536)
    {
        out[i] = capOf(valueOfKey(static_cast<uint32_t>(i)), c);
    }
}

at::Tensor capTable(double multiplier, double invCap, double cap)
{
    auto out = at::empty({65536}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    capTableKernel<<<256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(),
        Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

//! Counts inversions of __expf over consecutive FP32 arguments in [lo, hi] (bit order).
__global__ void expfMonotoneKernel(uint32_t loBits, uint32_t count, bool negative, unsigned long long* inversions)
{
    unsigned long long local = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    {
        uint32_t const b = loBits + i;
        float const x = __uint_as_float(b);
        float const y = __uint_as_float(b + 1u);
        float const ex = __expf(x);
        float const ey = __expf(y);
        // Increasing bits of a negative float decrease the value.
        if (negative ? (ey > ex) : (ey < ex))
        {
            ++local;
        }
    }
    if (local)
    {
        atomicAdd(inversions, local);
    }
}

int64_t expfInversions(int64_t loBits, int64_t count, bool negative)
{
    auto out = at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(at::kCUDA));
    expfMonotoneKernel<<<2048, 256, 0, at::cuda::getCurrentCUDAStream()>>>(static_cast<uint32_t>(loBits),
        static_cast<uint32_t>(count), negative, reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.item<int64_t>();
}

//! cub::BlockReduce<float, 1024>::Sum<4> over a dense [chunks, 4096] array (one CTA per chunk),
//! for the emulation tests.
__global__ void denseChunkSumKernel(float const* in, float* out)
{
    using BlockReduceF = cub::BlockReduce<float, kVerifyThreads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
    __shared__ typename BlockReduceF::TempStorage temp;
    float items[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j)
    {
        items[j] = in[static_cast<long long>(blockIdx.x) * kChunk + threadIdx.x * kVec + j];
    }
    float const s = BlockReduceF(temp).Sum<kVec>(items);
    if (threadIdx.x == 0)
    {
        out[blockIdx.x] = s;
    }
}

at::Tensor denseChunkSums(at::Tensor const& in)
{
    int const chunks = static_cast<int>(in.numel() / kChunk);
    auto out = at::empty({chunks}, in.options());
    denseChunkSumKernel<<<chunks, kVerifyThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        in.data_ptr<float>(), out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

} // namespace musespark_sv

TORCH_LIBRARY(musespark_open_sharded_verify, m)
{
    m.def(
        "select(Tensor local, Tensor top_ks, Tensor top_ps, Tensor min_ps, Tensor? slot_ids, int dummy_slot, int rank, "
        "int rows_per_request, int max_rows, int vocab, int publish0, int publish1, Tensor? force_counter, bool pdl) -> ()");
    m.def(
        "verify(int copy, int ranks, int max_rows, int rows_per_request, int vocab, int probs_block, float multiplier, "
        "float inv_cap, float cap, Tensor temperatures, Tensor top_ks, Tensor draft_tokens, Tensor draft_probs, "
        "Tensor slot_ids, int dummy_slot, Tensor seed, Tensor offset, Tensor(a!) output_tokens, "
        "Tensor(b!) output_accepted, Tensor(c!) output_emitted, Tensor(d!) status, int timeout_ms, "
        "Tensor? debug_kept_idx, Tensor? debug_kept_p, Tensor? debug_kept_count, Tensor? debug_request, "
        "int force_mode, int force_base, int force_max, float force_frac, Tensor? force_pool, Tensor? force_counter, "
        "bool pdl) -> ()");
    m.def("block_words() -> int", &musespark_sv::blockWords);
    m.def("capacity() -> int", &musespark_sv::capacity);
    m.def("kept_max() -> int", &musespark_sv::keptMax);
    m.def("verify_smem_bytes() -> int", &musespark_sv::verifySmemBytes);
    m.def("cap_table(float multiplier, float inv_cap, float cap) -> Tensor", &musespark_sv::capTable);
    m.def("expf_inversions(int lo_bits, int count, bool negative) -> int", &musespark_sv::expfInversions);
    m.def("dense_chunk_sums(Tensor x) -> Tensor");
    m.def("full_words(int max_rows, int max_requests) -> int", &musespark_sv::fullWords);
    m.def(
        "fold(Tensor local, Tensor temperatures, Tensor top_ks, Tensor top_ps, Tensor min_ps, Tensor draft_tokens, "
        "int rank, int ranks, int rows_per_request, int max_rows, int max_requests, int base, float multiplier, "
        "float inv_cap, float cap, int copy, int next, int[] publish, int staging, Tensor(a!) status, int timeout_ms, "
        "Tensor? force_counter, bool pdl) -> ()");
    m.def(
        "filtered_probs(Tensor temperatures, Tensor top_ks, Tensor top_ps, Tensor min_ps, Tensor slot_ids, "
        "int dummy_slot, int[] staging_of, int shard, int rows_per_request, int vocab, float multiplier, float inv_cap, float cap, Tensor(a!) capped, "
        "Tensor(b!) probs, bool pdl) -> ()");
    m.def(
        "full_verify(Tensor local, int rank, int ranks, int rows_per_request, int max_rows, int max_requests, int base, "
        "int vocab, float multiplier, float inv_cap, float cap, Tensor temperatures, Tensor top_ks, Tensor top_ps, "
        "Tensor min_ps, Tensor draft_tokens, Tensor draft_probs, Tensor slot_ids, Tensor seed, Tensor offset, int copy, "
        "int[] publish, Tensor(a!) output_tokens, Tensor(b!) output_accepted, Tensor(c!) output_emitted, "
        "Tensor(d!) status, int timeout_ms, Tensor? debug_request, int force_mode, int force_base, int force_max, "
        "float force_frac, Tensor? force_pool, Tensor? force_counter, Tensor? ticket, bool pdl) -> ()");
}

TORCH_LIBRARY_IMPL(musespark_open_sharded_verify, CUDA, m)
{
    m.impl("select", &musespark_sv::select);
    m.impl("verify", &musespark_sv::verify);
    m.impl("dense_chunk_sums", &musespark_sv::denseChunkSums);
    m.impl("fold", &musespark_sv::fold);
    m.impl("full_verify", &musespark_sv::fullVerify);
    m.impl("filtered_probs", &musespark_sv::filteredProbs);
}
