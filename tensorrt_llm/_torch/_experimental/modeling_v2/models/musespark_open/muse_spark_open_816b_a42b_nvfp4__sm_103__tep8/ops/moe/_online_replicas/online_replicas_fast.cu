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

// assignKernel (online_replicas.cu) for TEP8 without tile pricing (split 1, cost 0), with the placement run by all
// eight warps instead of warp 0 alone (MUSESPARK_OPEN_TEP8_ONLINE_ASSIGN_FAST, ops/moe/online_replica_assign.py).
//
// The placement is the route tail's fast placement (../_route_tail/place_online_fast.cuh, included unchanged): warp q
// holds block q (experts 32 q + lane), so
//   * the table's holder bit planes are staged per block by warp q before the dependency wait (pof_stage's values,
//     one block per warp instead of all eight in one warp);
//   * pof_p1 (warp q), pof_p2 (warp 0: the start in rounds, then the repair), pof_p3 (warp q: which experts of a pair
//     move, the id in this rank's stack, the rows per local expert) and pof_count (warp q: the placed experts per
//     rank), with CTA barriers between them.
// Every output equals assignKernel's at split 1 and cost 0: the local ids, the BF16 weights, the stats and the counts
// element for element (place_online_fast.cuh equals place_online.cuh's placement), the prerouted tables with the same
// CTA layout and the same rows per expert (a slot's position inside its expert's tiles is by arrival, as in
// assignKernel). The census, the id rewrite and the table writer are assignKernel's statements.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include "place_online_fast.cuh"

namespace
{

constexpr int kExperts = 256;
constexpr int kRanks = 8;
constexpr int kBlock = 32;
constexpr int kTopK = 8;
constexpr int kThreads = 256;
constexpr int kMaxWindow = 64;
constexpr int kMaxPerThread = 8;
constexpr int kStats = 20;

__global__ void __launch_bounds__(kThreads) assignFastKernel(int const* __restrict__ selected,
    float const* __restrict__ weights, int const* __restrict__ table, int* __restrict__ counts,
    int* __restrict__ localIds, __nv_bfloat16* __restrict__ weightsBf16, int* __restrict__ stats,
    int* __restrict__ e2p, int* __restrict__ p2t, int* __restrict__ c2b, int* __restrict__ c2m,
    int* __restrict__ nnc, int* __restrict__ tnp, int numSlots, int rank, int window, int tile, bool trigger)
{
    __shared__ int cnt[kExperts];
    __shared__ int tab[kExperts];        // the table, staged before the dependency wait
    __shared__ unsigned pl[4 * kRanks];  // holder bit planes per block (pof_stage)
    __shared__ unsigned S[kExperts];     // the placement's scratch (place_online_fast.cuh)
    __shared__ unsigned info[kExperts];  // per expert: rank among its block's two-holder experts on its holder, ...
    __shared__ short lid[kExperts];      // every selected expert's id in this rank's stack id space
    __shared__ int tStar;
    __shared__ int augs;
    __shared__ int lcnt[kMaxWindow + 1];
    __shared__ int ctaOff[kMaxWindow + 1];
    __shared__ int pos[kMaxWindow + 1];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;

    // Before the dependency wait: the host writes the table between forwards. Warp q stages block q (pof_stage's
    // values for that block).
    {
        int const entry = __ldcg(table + tid);
        int h = entry < 0 ? -1 : ((entry >> 8) & 0xff);
        if (h == warp || h >= kRanks)
        {
            h = -1;
        }
        tab[tid] = entry;
        unsigned const has = __ballot_sync(0xffffffffu, h >= 0);
        unsigned const b0 = __ballot_sync(0xffffffffu, h >= 0 && (h & 1));
        unsigned const b1 = __ballot_sync(0xffffffffu, h >= 0 && (h & 2));
        unsigned const b2 = __ballot_sync(0xffffffffu, h >= 0 && (h & 4));
        if (lane == 0)
        {
            pl[warp] = has;
            pl[8 + warp] = b0;
            pl[16 + warp] = b1;
            pl[24 + warp] = b2;
        }
    }
    cnt[tid] = 0;
    if (tid <= kMaxWindow)
    {
        lcnt[tid] = 0;
        pos[tid] = 0;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    int gs[kMaxPerThread];
    float ws[kMaxPerThread];
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
    {
        int const s = tid + k * kThreads;
        gs[k] = s < numSlots ? selected[s] : -1;
        ws[k] = s < numSlots ? weights[s] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
    {
        if (gs[k] >= 0 && gs[k] < kExperts)
        {
            atomicAdd(&cnt[gs[k]], 1);
        }
    }
    __syncthreads();

    int const e = tid;
    int const cntv = cnt[e];
    if (counts != nullptr && cntv > 0)
    {
        atomicAdd(&counts[e], 1); // fire and forget
    }
    pof_p1(warp, cntv, pl, S, info);
    __syncthreads();
    if (warp == 0)
    {
        int const ts = pof_p2(S, nullptr);
        if (lane == 0)
        {
            tStar = ts >> 8;
            augs = ts & 0xff;
        }
    }
    __syncthreads();
    int loc;
    int const dq = pof_p3(warp, cntv, rank, window, tab, S, info, lcnt, &loc);
    lid[e] = static_cast<short>(loc);
    pof_count(warp, dq, S);
    __syncthreads();

    // The step's ids in this rank's stack id space (assignKernel's statements from here on).
    int ls[kMaxPerThread];
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
    {
        int const s = tid + k * kThreads;
        int const g = gs[k];
        int const local = (g >= 0 && g < kExperts) ? lid[g] : window;
        ls[k] = local;
        if (s < numSlots)
        {
            localIds[s] = local;
            weightsBf16[s] = __float2bfloat16(ws[k]);
        }
    }

    if (e2p != nullptr)
    {
        int const tileShift = __ffs(tile) - 1;
        if (warp == 0)
        {
            int const t0 = lane < window ? (lcnt[lane] + tile - 1) >> tileShift : 0;
            int const t1 = lane + 32 < window ? (lcnt[lane + 32] + tile - 1) >> tileShift : 0;
            int s0 = t0;
            int s1 = t1;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const a0 = __shfl_up_sync(0xffffffffu, s0, off);
                int const a1 = __shfl_up_sync(0xffffffffu, s1, off);
                if (lane >= off)
                {
                    s0 += a0;
                    s1 += a1;
                }
            }
            int const total0 = __shfl_sync(0xffffffffu, s0, 31);
            ctaOff[lane] = s0 - t0;
            ctaOff[lane + 32] = total0 + s1 - t1;
            if (lane == 31)
            {
                *nnc = total0 + s1;
                *tnp = (total0 + s1) * tile;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kMaxPerThread; ++k)
        {
            int const s = tid + k * kThreads;
            if (s < numSlots)
            {
                int const l = ls[k];
                int p = -1;
                if (l < window)
                {
                    p = ctaOff[l] * tile + atomicAdd(&pos[l], 1);
                    p2t[p] = s / kTopK;
                }
                e2p[s] = p;
            }
        }
        if (tid < window)
        {
            int const tiles = (lcnt[tid] + tile - 1) >> tileShift;
            int const end = ctaOff[tid] * tile + lcnt[tid];
            for (int k = 0; k < tiles; ++k)
            {
                int const cta = ctaOff[tid] + k;
                c2b[cta] = tid;
                c2m[cta] = min((cta + 1) * tile, end);
            }
        }
    }

    // stats: [0, 8) the block's present experts (every expert on its owner), [8, 16) the placed experts per rank
    // (pof_count's S[192 + 8 q + rank] summed over the blocks), 16 T*, 17 augmenting paths, 18 distinct, 19 busiest.
    if (tid < kRanks)
    {
        stats[tid] = static_cast<int>(S[32 + tid] + S[40 + tid]);
        int a = 0;
#pragma unroll
        for (int q = 0; q < kRanks; ++q)
        {
            a += static_cast<int>(S[192 + 8 * q + tid]);
        }
        stats[kRanks + tid] = a;
    }
    if (tid == 0)
    {
        int d = 0;
        int busiest = 0;
        for (int g = 0; g < kRanks; ++g)
        {
            int a = 0;
            for (int q = 0; q < kRanks; ++q)
            {
                a += static_cast<int>(S[192 + 8 * q + g]);
            }
            d += a;
            busiest = max(busiest, a);
        }
        stats[16] = tStar;
        stats[17] = augs;
        stats[18] = d;
        stats[19] = busiest;
    }
    if (trigger)
    {
        __threadfence();
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

void checkInt32(at::Tensor const& t, char const* name)
{
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous(), name,
        " must be a contiguous int32 CUDA tensor");
}

void assignFast(at::Tensor const& selected, at::Tensor const& weights, at::Tensor const& table,
    c10::optional<at::Tensor> const& counts, at::Tensor& localIds, at::Tensor& weightsBf16, at::Tensor& stats,
    c10::optional<at::Tensor> const& e2p, c10::optional<at::Tensor> const& p2t, c10::optional<at::Tensor> const& c2b,
    c10::optional<at::Tensor> const& c2m, c10::optional<at::Tensor> const& nnc, c10::optional<at::Tensor> const& tnp,
    int64_t rank, int64_t window, int64_t tile, bool pdl, bool trigger)
{
    checkInt32(selected, "selected");
    checkInt32(table, "table");
    checkInt32(localIds, "local_ids");
    checkInt32(stats, "stats");
    TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat && weights.is_contiguous(),
        "weights must be contiguous float32");
    TORCH_CHECK(weightsBf16.is_cuda() && weightsBf16.scalar_type() == at::kBFloat16 && weightsBf16.is_contiguous(),
        "weights_bf16 must be contiguous bfloat16");
    TORCH_CHECK(table.numel() == kExperts, "the table holds one word per expert");
    TORCH_CHECK(stats.numel() >= kStats, "stats needs ", kStats, " words");
    TORCH_CHECK(window > kBlock && window <= kMaxWindow, "the window is 32 own experts plus 1..32 replica slots");
    TORCH_CHECK(rank >= 0 && rank < kRanks, "rank in [0, 8)");
    int64_t const numSlots = selected.numel();
    TORCH_CHECK(numSlots <= kThreads * kMaxPerThread, "at most ", kThreads * kMaxPerThread, " slots (256 rows)");
    TORCH_CHECK(weights.numel() == numSlots && localIds.numel() == numSlots && weightsBf16.numel() == numSlots,
        "one slot shape");
    int* countsPtr = nullptr;
    if (counts.has_value())
    {
        checkInt32(*counts, "counts");
        TORCH_CHECK(counts->numel() == kExperts, "one count per expert");
        countsPtr = counts->data_ptr<int>();
    }
    bool const meta = e2p.has_value();
    int* metaPtr[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    if (meta)
    {
        TORCH_CHECK(p2t.has_value() && c2b.has_value() && c2m.has_value() && nnc.has_value() && tnp.has_value(),
            "the routing tables come together");
        TORCH_CHECK(tile == 8 || tile == 16 || tile == 32 || tile == 64, "tiles of 8..64 tokens");
        at::Tensor const* tensors[6] = {&*e2p, &*p2t, &*c2b, &*c2m, &*nnc, &*tnp};
        char const* names[6] = {"e2p", "p2t", "c2b", "c2m", "nnc", "tnp"};
        for (int k = 0; k < 6; ++k)
        {
            checkInt32(*tensors[k], names[k]);
            metaPtr[k] = tensors[k]->data_ptr<int>();
        }
        TORCH_CHECK(e2p->numel() == numSlots, "e2p holds one entry per slot");
    }
    if (numSlots == 0)
    {
        return;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = 0;
    config.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    config.attrs = attribute;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, assignFastKernel, selected.data_ptr<int>(), weights.data_ptr<float>(),
        table.data_ptr<int>(), countsPtr, localIds.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(weightsBf16.data_ptr<at::BFloat16>()), stats.data_ptr<int>(), metaPtr[0],
        metaPtr[1], metaPtr[2], metaPtr[3], metaPtr[4], metaPtr[5], static_cast<int>(numSlots),
        static_cast<int>(rank), static_cast<int>(window), static_cast<int>(tile), trigger && meta));
}

} // namespace

TORCH_LIBRARY(musespark_open_online_replicas_fast, m)
{
    m.def(
        "assign(Tensor selected, Tensor weights, Tensor table, Tensor(a!)? counts, Tensor(b!) local_ids, "
        "Tensor(c!) weights_bf16, Tensor(d!) stats, Tensor(e!)? e2p, Tensor(f!)? p2t, Tensor(g!)? c2b, "
        "Tensor(h!)? c2m, Tensor(i!)? nnc, Tensor(j!)? tnp, int rank, int window, int tile, bool pdl, bool trigger) "
        "-> ()");
}

TORCH_LIBRARY_IMPL(musespark_open_online_replicas_fast, CUDA, m)
{
    m.impl("assign", &assignFast);
}
