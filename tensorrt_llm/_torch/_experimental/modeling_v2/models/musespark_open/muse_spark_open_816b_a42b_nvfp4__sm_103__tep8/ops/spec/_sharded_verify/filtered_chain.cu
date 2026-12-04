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

// The sharded verify's chain for requests with a sampling filter (ops/spec/sharded_verify.py, the fallback after
// svFullVerify): flashinfer's ChainSpeculativeSampling (include/flashinfer/sampling.cuh) with the draft row of
// batch row b read from row slot_ids[b] of the slot buffer [slots, max_draft_len, d], on the target distributions
// svFilteredProbs wrote. Its template arguments (BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, VEC_SIZE,
// DETERMINISTIC), launch geometry (one CTA per request), Philox stream (seed_arr[0], subsequence = request,
// offset_arr[0]) and every arithmetic statement are the stock kernel's, and it is built through flashinfer's own
// JIT spec (the sampling module's nvcc flags), so a filtered request gets the stock tokens and counts.
//
// The differences are where the results go and which requests run:
//   * a request none of whose rows carries a filter (the fused sampler's test: 0 < top_k < d, top_p < 1 or
//     min_p > 0), or a CUDA-graph padding request (slot dummy_slot > 0; nobody reads its outputs), returns at
//     once: svFullVerify's outputs for it stand;
//   * the tokens are collected in shared memory and stored once: all K + 1 positions, the emitted count + 1 and
//     the accepted count (rejection_sampling_one_model's outputs; the stock kernel adds the counts onto zeros);
//     under a forced acceptance only position 0 and the accepted count (svFullVerify wrote the drafts into
//     positions 1..K and the forced count);
//   * every CTA waits for the kernel before it (griddepcontrol.wait; a no-op without a programmatic launch), so
//     the grid completes only after the filtered-probabilities kernel has.

#include <flashinfer/sampling.cuh>

#include "tvm_ffi_utils.h"

namespace musespark_sv_filtered_chain {

using namespace flashinfer;
using namespace flashinfer::sampling;

//! Most verify rows per request (K + 1).
constexpr uint32_t kMaxRowsPerRequest = 8;

template <uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM,
          BlockReduceAlgorithm REDUCE_ALGORITHM, uint32_t VEC_SIZE, bool DETERMINISTIC,
          typename DType, typename IdType>
__global__ FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS) void FilteredChainSpeculativeSampling(
    DType* draft_slot_probs, const int64_t* slot_ids, uint64_t slot_stride, IdType* draft_token_ids,
    DType* target_probs, const int32_t* top_ks, const float* top_ps, const float* min_ps, int64_t dummy_slot,
    IdType* output_token_ids, IdType* output_accepted_token_num, IdType* output_emitted_plus_one,
    uint32_t num_speculative_tokens, uint32_t d, uint64_t* seed_arr, uint64_t seed_val,
    uint64_t* offset_arr, uint64_t offset_val, int force_mode) {
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;
  const uint32_t row_idx = bx;

  // The parameters were complete before the sharded verify's first kernel began: read them before the wait, all
  // loads issued before any test (rows past the request's last read the last row again), no short circuits.
  int32_t ks[kMaxRowsPerRequest];
  float tps[kMaxRowsPerRequest], mps[kMaxRowsPerRequest];
#pragma unroll
  for (uint32_t j = 0; j < kMaxRowsPerRequest; ++j) {
    const uint32_t row = row_idx * (num_speculative_tokens + 1) + min(j, num_speculative_tokens);
    ks[j] = __ldg(top_ks + row);
    tps[j] = __ldg(top_ps + row);
    mps[j] = __ldg(min_ps + row);
  }
  bool filtered = false;
#pragma unroll
  for (uint32_t j = 0; j < kMaxRowsPerRequest; ++j) {
    filtered = filtered | ((ks[j] > 0) & (ks[j] < static_cast<int32_t>(d))) | (tps[j] < 1.0f) |
               (mps[j] > 0.0f);
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  if (!filtered || (dummy_slot > 0 && slot_ids[row_idx] == dummy_slot)) {
    return;
  }
  __shared__ IdType tokens[kMaxRowsPerRequest];

  DType* draft_probs = draft_slot_probs + static_cast<uint64_t>(slot_ids[row_idx]) * slot_stride;

  uint64_t philox_seed = seed_arr ? seed_arr[0] : seed_val;
  uint64_t philox_offset = offset_arr ? offset_arr[0] : offset_val;

  curandStatePhilox4_32_10_t curand_state;
  curand_init(philox_seed, bx, philox_offset, &curand_state);

  extern __shared__ __align__(
      alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
      uint8_t smem_sampling[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(
          smem_sampling);

  uint32_t pos = num_speculative_tokens;
  for (uint32_t i = 0; i < num_speculative_tokens; ++i) {
    IdType draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
    float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
          p = draft_probs[i * d + draft_id];
    float u = curand_uniform(&curand_state);
    if (u * p < q) {
      tokens[i] = draft_id;
    } else {
      pos = i;
      break;
    }
  }

  uint32_t emitted_token_num = pos;
  uint32_t accepted_token_num = pos;
  for (uint32_t i = pos; i < num_speculative_tokens; ++i) {
    int draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
    float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
          p = draft_probs[i * d + draft_id];
    float u = curand_uniform(&curand_state);
    if (u * p < q) {
      ++accepted_token_num;
    }
  }

  float sum_relu_q_minus_p = 0;
  vec_t<float, VEC_SIZE> q_vec, p_vec;
  float relu_q_minus_p[VEC_SIZE];
#pragma unroll 2
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    q_vec.fill(0);
    p_vec.fill(0);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d +
                      i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      if (pos != num_speculative_tokens) {
        p_vec.cast_load(draft_probs + pos * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], 0.0f);
    }
    sum_relu_q_minus_p +=
        BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
            .Sum<VEC_SIZE>(relu_q_minus_p);
    __syncthreads();
  }
  if (tx == 0) {
    temp_storage.block_aggregate.value = sum_relu_q_minus_p;
  }
  temp_storage.sampled_id = d;
  __syncthreads();
  sum_relu_q_minus_p = temp_storage.block_aggregate.value;
  float u = curand_uniform(&curand_state) * sum_relu_q_minus_p;

  float aggregate_relu_q_minus_p(0);
#pragma unroll 2
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    q_vec.fill(0);
    p_vec.fill(0);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d +
                      i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      if (pos != num_speculative_tokens) {
        p_vec.cast_load(draft_probs + pos * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
    }

    vec_t<float, VEC_SIZE> relu_q_minus_p_vec;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], 0.0f);
    }

    DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM,
                           DETERMINISTIC>(
        i, d, [&](float x) { return x > 0; }, u, relu_q_minus_p_vec, aggregate_relu_q_minus_p,
        &temp_storage);
    if (aggregate_relu_q_minus_p > u) {
      break;
    }
  }
  __syncthreads();
  int sampled_id = temp_storage.sampled_id;
  if (sampled_id == d) {
    sampled_id = temp_storage.last_valid_id;
  }
  tokens[pos] = sampled_id;
  pos++;

  for (; pos < num_speculative_tokens + 1; ++pos) {
    tokens[pos] = -1;
  }
  __syncthreads();

  if (tx == 0) {
    const uint32_t base = row_idx * (num_speculative_tokens + 1);
    if (force_mode == 0) {
      for (uint32_t i = 0; i <= num_speculative_tokens; ++i) {
        output_token_ids[base + i] = tokens[i];
      }
      output_emitted_plus_one[row_idx] = static_cast<IdType>(emitted_token_num) + 1;
    } else {
      output_token_ids[base] = tokens[0];
    }
    output_accepted_token_num[row_idx] = static_cast<IdType>(accepted_token_num);
  }
}

// Host launcher: the stock ChainSpeculativeSampling's dispatch on the kernel above, with the programmatic
// stream serialization attribute when `pdl`. Pointers come as int64 device addresses (the Python side checks
// dtypes, shapes, strides and devices before the call). Returns the CUDA error code.
int64_t filtered_chain(int64_t draft_slot_probs, int64_t slot_ids, int64_t slot_stride, int64_t draft_token_ids,
                       int64_t target_probs, int64_t top_ks, int64_t top_ps, int64_t min_ps, int64_t dummy_slot,
                       int64_t output_token_ids, int64_t output_accepted_token_num,
                       int64_t output_emitted_plus_one, int64_t batch_size_i, int64_t num_speculative_tokens_i,
                       int64_t d_i, int64_t seed_arr_i, int64_t offset_arr_i, int64_t force_mode_i, bool pdl,
                       int64_t stream_i) {
  using DType = float;
  using IdType = int;
  float* draft = reinterpret_cast<float*>(draft_slot_probs);
  const int64_t* slots = reinterpret_cast<const int64_t*>(slot_ids);
  uint64_t sstride = static_cast<uint64_t>(slot_stride);
  int* draft_ids = reinterpret_cast<int*>(draft_token_ids);
  float* target = reinterpret_cast<float*>(target_probs);
  const int32_t* ks = reinterpret_cast<const int32_t*>(top_ks);
  const float* ps = reinterpret_cast<const float*>(top_ps);
  const float* mps = reinterpret_cast<const float*>(min_ps);
  int* out_ids = reinterpret_cast<int*>(output_token_ids);
  int* out_acc = reinterpret_cast<int*>(output_accepted_token_num);
  int* out_emit = reinterpret_cast<int*>(output_emitted_plus_one);
  uint32_t batch_size = static_cast<uint32_t>(batch_size_i);
  uint32_t num_speculative_tokens = static_cast<uint32_t>(num_speculative_tokens_i);
  uint32_t d = static_cast<uint32_t>(d_i);
  uint64_t* seed_arr = reinterpret_cast<uint64_t*>(seed_arr_i);
  uint64_t seed_val = 0;
  uint64_t* offset_arr = reinterpret_cast<uint64_t*>(offset_arr_i);
  uint64_t offset_val = 0;
  int force_mode = static_cast<int>(force_mode_i);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i);
  if (batch_size == 0) {
    return 0;
  }
  if (num_speculative_tokens + 1 > kMaxRowsPerRequest) {
    return static_cast<int64_t>(cudaErrorInvalidValue);
  }

  const uint32_t vec_size = std::gcd(16 / sizeof(DType), d);
  auto compute_capacity = GetCudaComputeCapability();
  cudaError_t status = cudaSuccess;
  DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
    const uint32_t smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
    DISPATCH_ALIGNED_VEC_SIZE(
        vec_size, VEC_SIZE, {DISPATCH_DETERMINISTIC(true, DETERMINISTIC, {
          auto kernel = FilteredChainSpeculativeSampling<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO,
                                                         VEC_SIZE, DETERMINISTIC, DType, IdType>;
          status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        smem_size);
          if (status == cudaSuccess) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(batch_size);
            cfg.blockDim = dim3(BLOCK_THREADS);
            cfg.dynamicSmemBytes = smem_size;
            cfg.stream = stream;
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            status = cudaLaunchKernelEx(&cfg, kernel, draft, slots, sstride, draft_ids, target, ks, ps,
                                        mps, dummy_slot, out_ids, out_acc, out_emit, num_speculative_tokens, d,
                                        seed_arr, seed_val, offset_arr, offset_val, force_mode);
          }
        })});
  });
  return static_cast<int64_t>(status);
}

}  // namespace musespark_sv_filtered_chain

TVM_FFI_DLL_EXPORT_TYPED_FUNC(filtered_chain, musespark_sv_filtered_chain::filtered_chain);
