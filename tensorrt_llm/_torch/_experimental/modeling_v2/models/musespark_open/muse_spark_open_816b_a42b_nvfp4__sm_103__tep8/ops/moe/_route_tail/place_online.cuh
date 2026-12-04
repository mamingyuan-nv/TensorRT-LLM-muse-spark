// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The route tail's online-replica placement (S4, route_tail_cuda PLACE_MODE 1): a warp-level port of the online
// replicas' assignKernel steps 2-5 (ops/moe/_online_replicas/online_replicas.cu of the online-replicas branch:
// T* from ceil(D / 8) up, the start in rounds, the flow, the repair along shortest residual paths, which experts of a
// pair move), for split = 1 and without tile pricing. Provisional: the online-replica side replaces it with its own
// header of the same function, shared with assignKernel.
//
// Run by one full warp. Lane l holds experts l + 32 q (block q, local index l): cnt = the step's slots per expert
// (> 0: present); table[e] = -1 or (holder << 8) | slot. Out: loc = the expert's local id in this rank's stack
// [own 32 | R replica slots] (own e - 32 rank, replica 32 + slot) when this rank runs it, else window + e % (256 -
// window); lanes 0..7: st_load = the block's present experts, st_after = the experts placed on the rank.
#pragma once

__device__ __forceinline__ void place_online(const int cnt[8], const int* __restrict__ table, int rank, int window,
                                             int loc[8], int* st_load, int* st_after) {
  __shared__ int po_holder[256];
  __shared__ unsigned po_dmask[8][8];  // [owner][holder]: present experts of owner's block replicated on holder
  __shared__ __align__(16) int po_flow[64];
  __shared__ unsigned po_moved[8];
  __shared__ int po_ld[8], po_fixed[8], po_two[8], po_placed[8];
  const int lane = threadIdx.x & 31;
  int holder[8], slot[8];
  bool present[8], two[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int e = 32 * q + lane;
    const int entry = table[e];
    int h = entry < 0 ? -1 : ((entry >> 8) & 0xff);
    if (h == q || h >= 8) h = -1;
    holder[q] = h;
    slot[q] = entry & 0xff;
    po_holder[e] = h;
    present[q] = cnt[q] > 0;
    two[q] = present[q] && h >= 0;
  }
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const unsigned single = __ballot_sync(0xffffffffu, present[q] && !two[q]);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const unsigned m = __ballot_sync(0xffffffffu, two[q] && holder[q] == h);
      if (lane == 0) po_dmask[q][h] = m;
    }
    const unsigned twoMask = __ballot_sync(0xffffffffu, two[q]);
    if (lane == 0) {
      po_fixed[q] = __popc(single);
      po_two[q] = __popc(twoMask);
      po_placed[q] = 0;
    }
  }
  __syncwarp();
  // the start, in rounds (lane g < 8 is owner g)
  {
    unsigned bits = 0u, moved = 0u;
    int load = 0;
    if (lane < 8) {
      load = po_fixed[lane];
#pragma unroll
      for (int h = 0; h < 8; ++h) bits |= po_dmask[lane][h];
    }
    while (__any_sync(0xffffffffu, bits != 0u)) {
      const bool has = bits != 0u;
      int i = 0, h = 0;
      if (has) {
        i = __ffs(bits) - 1;
        bits &= bits - 1u;
        h = po_holder[lane * 32 + i];
      }
      const int holderLoad = __shfl_sync(0xffffffffu, load, h);
      unsigned add = 0u;
      if (has) {
        const bool move = holderLoad < load;
        moved |= static_cast<unsigned>(move) << i;
        add = 1u << (4 * (move ? h : lane));
      }
      const unsigned sum = __reduce_add_sync(0xffffffffu, add);
      load += lane < 8 ? static_cast<int>((sum >> (4 * lane)) & 0xfu) : 0;
    }
    if (lane < 8) {
      po_moved[lane] = moved;
      po_ld[lane] = load;
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = lane + 32 * k;
      const int g = idx >> 3, h = idx & 7;
      po_flow[idx] = __popc(po_dmask[g][h] & ~po_moved[g]) + __popc(po_dmask[h][g] & po_moved[h]);
    }
    __syncwarp();
  }
  // T* and the repair (lane 0)
  if (lane == 0) {
    unsigned long long packed = 0ull;
    int d = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      packed |= static_cast<unsigned long long>(po_ld[g]) << (8 * g);
      d += po_two[g] + po_fixed[g];
    }
    int t = (d + 7) / 8;
    unsigned long long adj = 0ull;
#pragma unroll
    for (int k = 0; k < 64; ++k) adj |= static_cast<unsigned long long>(po_flow[k] > 0) << k;
    int n = 0;
    while (n < 64) {
      unsigned over = 0u, under = 0u;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int l = static_cast<int>((packed >> (8 * g)) & 0xffull);
        over |= static_cast<unsigned>(l > t) << g;
        under |= static_cast<unsigned>(l < t) << g;
      }
      if (over == 0u) break;
      unsigned seen = over, frontier = over, prev = 0xffffffffu;
      int found = -1;
      for (int level = 0; level < 8 && frontier != 0u && found < 0; ++level) {
        unsigned next = 0u;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          if ((frontier >> g) & 1u) {
            unsigned nb = static_cast<unsigned>((adj >> (8 * g)) & 0xffull) & ~seen & ~next;
            next |= nb;
            while (nb != 0u) {
              const int h = __ffs(nb) - 1;
              nb &= nb - 1u;
              prev = (prev & ~(0xfu << (4 * h))) | (static_cast<unsigned>(g) << (4 * h));
            }
          }
        }
        seen |= next;
        const unsigned hit = next & under;
        if (hit != 0u) found = __ffs(hit) - 1;
        frontier = next;
      }
      if (found < 0) {
        ++t;
        continue;
      }
      int dd = t - static_cast<int>((packed >> (8 * found)) & 0xffull);
      int c = found;
      for (int p = (prev >> (4 * c)) & 0xf; p != 0xf; p = (prev >> (4 * c)) & 0xf) {
        dd = min(dd, po_flow[p * 8 + c]);
        c = p;
      }
      const int source = c;
      dd = min(dd, static_cast<int>((packed >> (8 * source)) & 0xffull) - t);
      c = found;
      for (int p = (prev >> (4 * c)) & 0xf; p != 0xf; p = (prev >> (4 * c)) & 0xf) {
        const int fw = po_flow[p * 8 + c] - dd;
        po_flow[p * 8 + c] = fw;
        po_flow[c * 8 + p] += dd;
        if (fw == 0) adj &= ~(1ull << (p * 8 + c));
        adj |= 1ull << (c * 8 + p);
        c = p;
      }
      packed -= static_cast<unsigned long long>(dd) << (8 * source);
      packed += static_cast<unsigned long long>(dd) << (8 * found);
      ++n;
    }
  }
  __syncwarp();
  // which experts of a pair move: of the owner's experts replicated on h, the first flow[owner][h] by id stay
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int e = 32 * q + lane;
    int d = -1;
    if (present[q]) {
      if (!two[q]) {
        d = q;
      } else {
        const unsigned mine = po_dmask[q][holder[q]];
        const int rankInSet = __popc(mine & ((1u << lane) - 1u));
        d = rankInSet < po_flow[q * 8 + holder[q]] ? q : holder[q];
      }
      atomicAdd(&po_placed[d], 1);
    }
    const int here = q == rank ? lane : 32 + slot[q];
    loc[q] = d == rank ? here : window + e % (256 - window);
  }
  __syncwarp();
  if (lane < 8) {
    *st_load = po_fixed[lane] + po_two[lane];
    *st_after = po_placed[lane];
  }
}
