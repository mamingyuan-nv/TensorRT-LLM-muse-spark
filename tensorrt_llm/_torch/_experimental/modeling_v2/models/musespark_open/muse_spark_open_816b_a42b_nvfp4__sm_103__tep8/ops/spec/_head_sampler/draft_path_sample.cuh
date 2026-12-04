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

// The DFlash 2 sampled path walk (ops/spec/draft_path_sample.py), one CTA per request.
//
// The built-in sampled walk (dflash2_sample_candidate_paths with DFlashWorker's
// sample_step) runs, per draft position t: a gather of the row edge_scores[b, t, pred, :]
// (unary + bilinear), nan_to_num, the rows' Philox offsets, and
// fusedSamplingKernel<float, BLOCK, true, true> over the [B, top_k] rows (one CTA of BLOCK
// threads per row: 1024 up to kWideBlockMaxRows rows, else 512), then the clamp of the
// drawn index, which is the next position's predecessor. Afterwards it gathers the drawn
// candidates' vocabulary ids and scatters each position's distribution into the
// slot-indexed draft_probs rows.
//
// Here one CTA of the same BLOCK threads per request runs every position: it writes the
// position's row (the same single FP32 add, then nan_to_num) and the rows' offsets to
// scratch laid out as the built-in's tensors, calls the shipped kernel body on them with
// the same parameters, and keeps the drawn index for the next position. Row b of the body
// is blockIdx.x == b in both, so the body reads, reduces, draws and writes exactly what
// the shipped kernel does for that row.

#pragma once

#include "fusedSamplingKernelsCommon.cuh"

namespace tensorrt_llm
{
namespace kernels
{
namespace fusedSampling
{

struct DraftPathSampleParams
{
    //! [B, K, top_k, top_k] FP32 bilinear scores (no unary term), contiguous.
    float const* edges{nullptr};
    //! [B, K, top_k] FP32 unary logits, contiguous.
    float const* unary{nullptr};
    //! [B, K, top_k] int64 vocabulary ids, contiguous.
    int64_t const* ids{nullptr};
    //! [>= B] per-request sampling parameters, as the built-in passes them.
    float const* temperatures{nullptr};
    int32_t const* topKs{nullptr};
    float const* topPs{nullptr};
    float const* minPs{nullptr};
    //! [B] per-request Philox seed and offset-window base.
    int64_t const* seed{nullptr};
    int64_t const* offset{nullptr};
    //! The window slot of draft position 0 and the slot span: position t draws at
    //! offset + (slotBase + t) * slotSpan.
    int64_t slotBase{0};
    int64_t slotSpan{0};
    //! Scratch, position-major as the built-in's per-position tensors: [K, B, top_k] rows
    //! and probabilities, [K, B] offsets and drawn indices.
    float* rows{nullptr};
    float* probs{nullptr};
    int64_t* offsets{nullptr};
    int32_t* picks{nullptr};
    //! [B, K] int32 draft tokens.
    int32_t* tokens{nullptr};
    //! Optional slot-indexed draft distributions [slots, >= K, >= vocab] and [B] slot ids.
    float* draftProbs{nullptr};
    int64_t const* slots{nullptr};
    int64_t draftProbsSlotStride{0};
    int64_t draftProbsStepStride{0};
    int32_t numRows{0};
    int32_t numSteps{0};
    int32_t topK{0};
};

//! The step's last bookkeeping, written by draftPathSampleWarpKernel after a request's walk (all optional):
//! the next input tokens accepted[batchIndices[b], numAccepted[b] - 1] followed by the request's K draft tokens
//! (SpecWorkerBase._prepare_next_new_tokens), and kvLens[b] = max(kvLens[b] - rewind[b], 0)
//! (DFlashWorker._apply_kv_rewind_after_draft). Integer moves; torch's wrap of a negative index included.
struct DraftPathTailParams
{
    //! Whether unfiltered requests take the one-warp walk (else every request runs the block loop).
    bool warpWalk{true};
    int32_t const* accepted{nullptr};
    int64_t acceptedStride{0};
    int64_t acceptedRows{0};
    int32_t acceptedWidth{0};
    int32_t const* numAccepted{nullptr};
    int32_t const* batchIndices{nullptr};
    int32_t* nextTokens{nullptr};
    int32_t* kvLens{nullptr};
    int32_t const* rewind{nullptr};
};

//! One request's DraftPathTailParams writes, by one thread, after its draft tokens are stored.
__device__ inline void draftPathTail(DraftPathSampleParams const& p, DraftPathTailParams const& tail, int b)
{
    if (tail.nextTokens != nullptr)
    {
        long long row = tail.batchIndices[b];
        row = row < 0 ? row + tail.acceptedRows : row;
        long long col = static_cast<long long>(tail.numAccepted[b]) - 1;
        col = col < 0 ? col + tail.acceptedWidth : col;
        int32_t* const out = tail.nextTokens + static_cast<size_t>(b) * (p.numSteps + 1);
        out[0] = tail.accepted[row * tail.acceptedStride + col];
        for (int t = 0; t < p.numSteps; ++t)
        {
            out[1 + t] = p.tokens[static_cast<size_t>(b) * p.numSteps + t];
        }
    }
    if (tail.kvLens != nullptr)
    {
        int32_t const v = tail.kvLens[b] - tail.rewind[b];
        tail.kvLens[b] = v < 0 ? 0 : v;
    }
}

template <int BLOCK>
__global__ void draftPathSampleKernel(DraftPathSampleParams p)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int sPredecessor;
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;
    if (tid == 0)
    {
        // Position 0 replicates the anchor across the predecessor axis; the built-in reads row 0.
        sPredecessor = 0;
    }
    __syncthreads();
    for (int t = 0; t < p.numSteps; ++t)
    {
        int const predecessor = sPredecessor;
        size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
        size_t const stepRows = static_cast<size_t>(t) * p.numRows;
        float* const rows = p.rows + stepRows * topK;
        if (tid < topK)
        {
            float score = p.unary[cell * topK + tid] + p.edges[(cell * topK + predecessor) * topK + tid];
            // nan_to_num(nan=0, posinf=0, neginf=0).
            if (isnan(score) || isinf(score))
            {
                score = 0.0f;
            }
            rows[static_cast<size_t>(b) * topK + tid] = score;
        }
        if (tid == 0)
        {
            p.offsets[stepRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
        }
        __syncthreads();

        FusedSamplingParams fs;
        fs.logits = rows;
        fs.temperatures = p.temperatures;
        fs.topKs = p.topKs;
        fs.topPs = p.topPs;
        fs.minPs = p.minPs;
        fs.seed = reinterpret_cast<uint64_t const*>(p.seed);
        fs.offset = reinterpret_cast<uint64_t const*>(p.offsets + stepRows);
        // The built-in passes one seed and offset per row.
        fs.perRowRng = true;
        fs.outputTokens = p.picks + stepRows;
        fs.outputProbs = p.probs + stepRows * topK;
        fs.numRows = p.numRows;
        fs.vocabSize = topK;
        fusedSamplingBody<float, BLOCK, true, true>(fs, shared);
        __syncthreads();

        int index = p.picks[stepRows + b];
        // A degenerate row may yield an out-of-range draw; the built-in clamps before its gather.
        index = index < 0 ? 0 : (index > topK - 1 ? topK - 1 : index);
        if (tid == 0)
        {
            sPredecessor = index;
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
        }
        if (p.draftProbs != nullptr && tid < topK)
        {
            float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
            dst[p.ids[cell * topK + tid]] = p.probs[(stepRows + b) * topK + tid];
        }
        __syncthreads();
    }
}

// The same walk with each position's sampler run by one warp, for requests whose row is an unfiltered
// distribution: no top-k below the row width, top-p 1, min-p 0, and a row of at most 32 four-wide vectors.
//
// On such a row fusedSamplingBody<float, BLOCK, true, true> takes these steps, and only threads 0 .. topK/4 - 1
// hold elements (thread v holds elements 4v .. 4v + 3 of the 16-byte aligned row, forEachLogit's vector v):
//   pass 1 -- each thread's online softmax over its elements in order, then
//             cub::BlockReduce<OnlineSoftmax, BLOCK> (warp reductions: cub::WarpReduce per warp, then thread 0
//             folds the other warps' aggregates in order; every other warp's aggregate is the identity
//             {-FLT_MAX, 0, 0});
//   pass 5 -- w = __expf(__fmul_rn(x, tempInv) - max), p = w >= 0 ? w * (1 / total) : 0, and each thread's sum of
//             its w >= 0 in order (canReuseOutputMass: FP32 rows, both rows 16-byte aligned);
//   pass 6 -- target = curand_uniform(row stream) * total; cub::BlockScan<float, BLOCK> (raking) exclusive sum of
//             the threads' sums, whose first raking segment (threads 0 .. 31) gives thread v the sequential sum
//             ((0 + s_0) + s_1) + ... + s_{v-1}; the thread whose [base, base + s) holds the target re-walks its
//             elements and takes the first whose running sum passes it, else the argmax.
// Warp 0 computes exactly these values here, with the same cub::WarpReduce, the same expressions and the same
// order; the identity folds are skipped only where they are exact (an aggregate max >= -FLT_MAX). Any other
// request runs draftPathSampleKernel's loop. The draws, distributions, scratch rows and draft_probs writes are
// that kernel's.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK, 1) draftPathSampleWarpKernel(DraftPathSampleParams p, DraftPathTailParams tail)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int sPredecessor;
    __shared__ typename cub::WarpReduce<OnlineSoftmax>::TempStorage warpTemp;
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;

    FusedSamplingParams rowView;
    rowView.temperatures = p.temperatures;
    rowView.topKs = p.topKs;
    rowView.topPs = p.topPs;
    rowView.minPs = p.minPs;
    rowView.vocabSize = topK;
    RowParams const rp = loadRowParams(rowView, b);
    bool const fast
        = tail.warpWalk && !rp.needTopK && !rp.needTopP && !rp.needMinP && (topK % 4) == 0 && topK / 4 <= 32;

    if (!fast)
    {
        // draftPathSampleKernel's loop, statement for statement.
        if (tid == 0)
        {
            sPredecessor = 0;
        }
        __syncthreads();
        for (int t = 0; t < p.numSteps; ++t)
        {
            int const predecessor = sPredecessor;
            size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
            size_t const stepRows = static_cast<size_t>(t) * p.numRows;
            float* const rows = p.rows + stepRows * topK;
            if (tid < topK)
            {
                float score = p.unary[cell * topK + tid] + p.edges[(cell * topK + predecessor) * topK + tid];
                if (isnan(score) || isinf(score))
                {
                    score = 0.0f;
                }
                rows[static_cast<size_t>(b) * topK + tid] = score;
            }
            if (tid == 0)
            {
                p.offsets[stepRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
            }
            __syncthreads();

            FusedSamplingParams fs;
            fs.logits = rows;
            fs.temperatures = p.temperatures;
            fs.topKs = p.topKs;
            fs.topPs = p.topPs;
            fs.minPs = p.minPs;
            fs.seed = reinterpret_cast<uint64_t const*>(p.seed);
            fs.offset = reinterpret_cast<uint64_t const*>(p.offsets + stepRows);
            fs.perRowRng = true;
            fs.outputTokens = p.picks + stepRows;
            fs.outputProbs = p.probs + stepRows * topK;
            fs.numRows = p.numRows;
            fs.vocabSize = topK;
            fusedSamplingBody<float, BLOCK, true, true>(fs, shared);
            __syncthreads();

            int index = p.picks[stepRows + b];
            index = index < 0 ? 0 : (index > topK - 1 ? topK - 1 : index);
            if (tid == 0)
            {
                sPredecessor = index;
                p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
            }
            if (p.draftProbs != nullptr && tid < topK)
            {
                float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
                dst[p.ids[cell * topK + tid]] = p.probs[(stepRows + b) * topK + tid];
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            draftPathTail(p, tail, b);
        }
        return;
    }
    if (tid >= 32)
    {
        return;
    }

    int const lane = tid;
    int const nv = topK / 4;
    bool const holds = lane < nv;
    int predecessor = 0;
    for (int t = 0; t < p.numSteps; ++t)
    {
        size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
        size_t const stepRows = static_cast<size_t>(t) * p.numRows;
        // The row: the single FP32 add and nan_to_num, this lane's four elements.
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            x[j] = 0.0f;
        }
        if (holds)
        {
            float4 out;
            float* const outElems = reinterpret_cast<float*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int const i = lane * 4 + j;
                float score = p.unary[cell * topK + i] + p.edges[(cell * topK + predecessor) * topK + i];
                if (isnan(score) || isinf(score))
                {
                    score = 0.0f;
                }
                x[j] = score;
                outElems[j] = score;
            }
            reinterpret_cast<float4*>(p.rows + (stepRows + b) * topK)[lane] = out;
        }

        // Pass 1.
        OnlineSoftmax local{-FLT_MAX, 0.0f, 0};
        if (holds)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                local = combineOnlineSoftmax(local, OnlineSoftmax{__fmul_rn(x[j], rp.tempInv), 1.0f, lane * 4 + j});
            }
        }
        OnlineSoftmax agg = cub::WarpReduce<OnlineSoftmax>(warpTemp).Reduce(local, OnlineSoftmaxOp());
        if (lane == 0 && !(agg.max >= -FLT_MAX))
        {
            for (int w = 1; w < BLOCK / 32; ++w)
            {
                agg = combineOnlineSoftmax(agg, OnlineSoftmax{-FLT_MAX, 0.0f, 0});
            }
        }
        float const maxScaled = __shfl_sync(0xffffffffu, agg.max, 0);
        float const totalMass = __shfl_sync(0xffffffffu, agg.sum, 0);
        int const argmax = __shfl_sync(0xffffffffu, agg.argmax, 0);

        // Pass 5 (keptMass is the total: no filter ran).
        float const keptMass = totalMass;
        float const scale = 1.0f / keptMass;
        float localKept = 0.0f;
        float probsOut[4];
        if (holds)
        {
            float4 out;
            float* const outElems = reinterpret_cast<float*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float const w = __expf(__fmul_rn(x[j], rp.tempInv) - maxScaled);
                outElems[j] = w >= 0.0f ? w * scale : 0.0f;
                if (w >= 0.0f)
                {
                    localKept += w;
                }
                probsOut[j] = outElems[j];
            }
            reinterpret_cast<float4*>(p.probs + (stepRows + b) * topK)[lane] = out;
        }

        // Pass 6.
        float target = 0.0f;
        if (lane == 0)
        {
            p.offsets[stepRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
            FusedSamplingParams rng;
            rng.seed = reinterpret_cast<uint64_t const*>(p.seed);
            rng.offset = reinterpret_cast<uint64_t const*>(p.offsets + stepRows);
            rng.perRowRng = true;
            curandStatePhilox4_32_10_t state;
            initRowRng(rng, b, &state);
            target = curand_uniform(&state) * keptMass;
        }
        target = __shfl_sync(0xffffffffu, target, 0);
        // The raking scan's first segment: ((0 + s_0) + s_1) + ... + s_{lane-1}.
        float base = 0.0f;
        for (int v = 0; v < nv; ++v)
        {
            float const s = __shfl_sync(0xffffffffu, localKept, v);
            if (v < lane)
            {
                base = base + s;
            }
        }
        int token = -1;
        if (holds && target >= base && target < base + localKept)
        {
            float running = base;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float const w = __expf(__fmul_rn(x[j], rp.tempInv) - maxScaled);
                if (token < 0 && !(w < 0.0f))
                {
                    running += w;
                    if (running > target)
                    {
                        token = lane * 4 + j;
                    }
                }
            }
        }
        unsigned const found = __ballot_sync(0xffffffffu, token >= 0);
        int pick = found != 0u ? __shfl_sync(0xffffffffu, token, __ffs(found) - 1) : argmax;
        if (lane == 0)
        {
            p.picks[stepRows + b] = pick;
        }
        int index = pick < 0 ? 0 : (pick > topK - 1 ? topK - 1 : pick);
        predecessor = index;
        if (lane == 0)
        {
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
        }
        if (p.draftProbs != nullptr && holds)
        {
            float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                dst[p.ids[cell * topK + lane * 4 + j]] = probsOut[j];
            }
        }
        __syncwarp();
    }
    if (lane == 0)
    {
        draftPathTail(p, tail, b);
    }
}

} // namespace fusedSampling
} // namespace kernels
} // namespace tensorrt_llm
