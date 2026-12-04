// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The online replicas' placement (ops/moe/_online_replicas/place_online.cuh: steps 2-5 of
// ops/moe/online_replica_assign.py::reference) for the fused route tail's MUSESPARK_OPEN_TEP8_ONLINE_PLACE_FAST build
// (route_tail_cuda PLACE_MODE 1 with PLACE_FAST), run by warps 0..7 of the last CTA instead of warp 0 alone. Every
// output equals place_online's; the steps and their order are place_online's:
//   pof_stage  (warp 1 of every CTA, while warp 0 selects): the layer's table and its holder bit planes per block --
//              the experts with a replica (holder h != owner, h < 8), the holder's bits 0, 1, 2;
//   pof_last   (warps 0..7, named barrier 2): warp 0's "this CTA is the last to arrive" to every warp;
//   pof_p1     (warp q, block q): the block's present / two-holder masks, the owner x holder masks, each expert's rank
//              among the block's present experts on its holder, the block's counts;
//   pof_p2     (warp 0): the start in rounds (every lane holds all eight loads, a byte each, ranks 0 2 4 6 in one
//              word, 1 3 5 7 in the other; a round's placements summed by one warp reduction, four bits per rank),
//              then -- only if a rank is above T -- the flows and the repair (shortest residual paths from the ranks
//              above T, one node per lane; no path: T + 1);
//   pof_p3     (warp q): which experts of a pair move (of the owner's experts replicated on h, the first
//              flow[owner][h] by id stay), the expert's id in this rank's stack, the step's rows per local expert;
//   pof_count  (warp q, after the placement is out): the block's placed experts per rank (the stats).
// Scratch S (u32, 256 words, the route tail's selection keys, dead after the selection): [0, 8) two-holder masks,
// [8, 32) holder planes of the present two-holder experts, [32, 40) fixed counts, [40, 48) two-holder counts, [48, 56)
// moved masks, 56 flows-in-memory flag, [64, 128) owner x holder masks, [128, 192) flows, [192, 256)
// placed[block][rank].
// POF_TIMING: warp 0's lane 0 writes globaltimer stamps of the phases to tb[0..4], clock64 to tb[5..9], the rounds to
// tb[10], the augmenting paths to tb[11] (tb != nullptr).
#pragma once

#ifndef POF_TIMING
#define POF_TIMING 0
#endif
#if POF_TIMING
#define POF_T(k) do { if (tb != nullptr && lane == 0) { unsigned long long g_; \
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); tb[(k)] = g_; tb[5 + (k)] = clock64(); } } while (0)
#else
#define POF_T(k) do { } while (0)
#endif

__device__ __forceinline__ unsigned pof_match(unsigned m0, unsigned m1, unsigned m2, int r) {
  return ((r & 1) ? m0 : ~m0) & ((r & 2) ? m1 : ~m1) & ((r & 4) ? m2 : ~m2);
}

// rank k's byte in the pair of load words (byte_perm index) and its nibble in a round's sum
__device__ __forceinline__ unsigned pof_bsel(int k) { return static_cast<unsigned>((k >> 1) | ((k & 1) << 2)); }
__device__ __forceinline__ unsigned pof_nib(int k) { return 1u << (8 * (k >> 1) + 4 * (k & 1)); }
// bits h, 8 + h, 16 + h, 24 + h of b as bits 0..3 (multiplier: four disjoint shifts, no carries)
__device__ __forceinline__ unsigned pof_col(unsigned b, int h) {
  return (((b >> h) & 0x01010101u) * 0x00204081u >> 21) & 0xfu;
}

// Warps 0..7, named barrier 2: the OR of `v` over the warps (warp 0 passes last, warps 1..7 false).
__device__ __forceinline__ bool pof_last(bool v) {
  unsigned r;
  asm volatile("{\n\t.reg .pred p, q;\n\tsetp.ne.u32 q, %1, 0;\n\tbar.red.or.pred p, 2, 256, q;\n\t"
               "selp.u32 %0, 1, 0, p;\n\t}" : "=r"(r) : "r"(v ? 1u : 0u) : "memory");
  return r != 0u;
}

// One warp: tab[e] = table[e]; pl[8 k + q] = plane k of block q (k 0: has a holder, 1..3: the holder's bits 0..2).
__device__ __forceinline__ void pof_stage(const int* __restrict__ table, int* tab, unsigned* pl) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int entry = __ldcg(table + 32 * q + lane);
    int h = entry < 0 ? -1 : ((entry >> 8) & 0xff);
    if (h == q || h >= 8) h = -1;
    tab[32 * q + lane] = entry;
    const unsigned has = __ballot_sync(0xffffffffu, h >= 0);
    const unsigned b0 = __ballot_sync(0xffffffffu, h >= 0 && (h & 1));
    const unsigned b1 = __ballot_sync(0xffffffffu, h >= 0 && (h & 2));
    const unsigned b2 = __ballot_sync(0xffffffffu, h >= 0 && (h & 4));
    if (lane == 0) {
      pl[q] = has;
      pl[8 + q] = b0;
      pl[16 + q] = b1;
      pl[24 + q] = b2;
    }
  }
}

// Warp q, block q (cntv = the census count of expert 32 q + lane).
__device__ __forceinline__ void pof_p1(int q, int cntv, const unsigned* pl, unsigned* S, unsigned* info) {
  const int lane = threadIdx.x & 31;
  const unsigned below = (1u << lane) - 1u;
  const unsigned pw = __ballot_sync(0xffffffffu, cntv > 0);
  const unsigned has = pl[q], c0 = pl[8 + q], c1 = pl[16 + q], c2 = pl[24 + q];
  const unsigned tw = has & pw, b0 = c0 & tw, b1 = c1 & tw, b2 = c2 & tw;
  const int hq = static_cast<int>(((c0 >> lane) & 1u) | (((c1 >> lane) & 1u) << 1) | (((c2 >> lane) & 1u) << 2));
  const unsigned mine = tw & pof_match(b0, b1, b2, hq);
  info[32 * q + lane] = static_cast<unsigned>(__popc(mine & below)) | (static_cast<unsigned>(hq) << 5) |
                        (((tw >> lane) & 1u) << 8) | (((pw >> lane) & 1u) << 9);
  if (lane < 8) S[64 + 8 * q + lane] = tw & pof_match(b0, b1, b2, lane);
  if (lane == 0) {
    S[q] = tw;
    S[8 + q] = b0;
    S[16 + q] = b1;
    S[24 + q] = b2;
    S[32 + q] = static_cast<unsigned>(__popc(pw & ~tw));
    S[40 + q] = static_cast<unsigned>(__popc(tw));
  }
}

// Warp 0: the start, then (a rank above T) the flows and the repair; returns (T* << 8) | augmenting paths.
__device__ __forceinline__ int pof_p2(unsigned* S, unsigned long long* tb) {
  const int lane = threadIdx.x & 31;
  unsigned bits = 0u, p0 = 0u, p1 = 0u, p2 = 0u;
  if (lane < 8) {
    bits = S[lane];
    p0 = S[8 + lane];
    p1 = S[16 + lane];
    p2 = S[24 + lane];
  }
  // the owner x holder masks of the flows lane holds (flow[lane], flow[32 + lane]: g = lane >> 3 (+ 4), h = lane & 7)
  const int fg = lane >> 3, fh = lane & 7;
  const unsigned dA0 = S[64 + 8 * fg + fh], dB0 = S[64 + 8 * fh + fg];
  const unsigned dA1 = S[64 + 8 * (fg + 4) + fh], dB1 = S[64 + 8 * fh + fg + 4];
  unsigned le = 0u, lo = 0u;  // the loads: rank k in byte k >> 1 of le (k even) / lo (k odd); a rank holds <= 64
  int dTotal = 0;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const unsigned f = S[32 + g];
    if (g & 1) lo |= f << (8 * (g >> 1)); else le |= f << (8 * (g >> 1));
    dTotal += static_cast<int>(f + S[40 + g]);
  }
  // the start, in rounds (lane g < 8 is owner g): round r takes every owner's r-th two-holder expert (id order),
  // decided on the loads at the round's start. The compared words hold the rank's byte in byte 0 and le's byte 0
  // above it, so they compare as the bytes do.
  const unsigned msel = pof_bsel(lane & 7), mnib = pof_nib(lane & 7);
  unsigned moved = 0u;
  const int rounds = static_cast<int>(__reduce_max_sync(0xffffffffu, static_cast<unsigned>(__popc(bits))));
#if POF_TIMING
  if (tb != nullptr && lane == 0) tb[10] = rounds;
#endif
  for (int r = 0; r < rounds; ++r) {
    const unsigned lb = bits & (0u - bits);  // the owner's next two-holder expert (0: none left)
    bits ^= lb;
    const int h = ((p0 & lb) != 0u ? 1 : 0) | ((p1 & lb) != 0u ? 2 : 0) | ((p2 & lb) != 0u ? 4 : 0);
    const unsigned stay = lb != 0u ? mnib : 0u, go = lb != 0u ? pof_nib(h) : 0u;
    const bool move = __byte_perm(le, lo, pof_bsel(h)) < __byte_perm(le, lo, msel);
    if (move) moved |= lb;
    const unsigned s = __reduce_add_sync(0xffffffffu, move ? go : stay);
    le += s & 0x0f0f0f0fu;
    lo += (s >> 4) & 0x0f0f0f0fu;
  }
  if (lane < 8) S[48 + lane] = moved;
  POF_T(2);
  // T* and the repair, lane h < 8 is node h (its load in `load`, its predecessor in `pred`, in `col` the nodes g
  // with an edge g -> h)
  int load = lane < 8 ? static_cast<int>(__byte_perm(le, lo, msel) & 0xffu) : 0;
  int t = (dTotal + 7) / 8;
  int n = 0;
  unsigned over = __ballot_sync(0xffffffffu, lane < 8 && load > t) & 0xffu;
  if (lane == 0) S[56] = over != 0u ? 1u : 0u;
  if (over != 0u) {
    // the flows (flow[g][h]: g's experts on h plus h's experts moved to g), in registers and in S
    int* flow = reinterpret_cast<int*>(S + 128);
    const unsigned mh = __shfl_sync(0xffffffffu, moved, fh);
    const unsigned mg0 = __shfl_sync(0xffffffffu, moved, fg), mg1 = __shfl_sync(0xffffffffu, moved, fg + 4);
    const int f0 = __popc(dA0 & ~mg0) + __popc(dB0 & mh), f1 = __popc(dA1 & ~mg1) + __popc(dB1 & mh);
    flow[lane] = f0;
    flow[32 + lane] = f1;
    const unsigned e0 = __ballot_sync(0xffffffffu, f0 > 0), e1 = __ballot_sync(0xffffffffu, f1 > 0);
    unsigned col = lane < 8 ? pof_col(e0, lane) | (pof_col(e1, lane) << 4) : 0u;
    __syncwarp();
    while (n < 64 && over != 0u) {
      const unsigned under = __ballot_sync(0xffffffffu, lane < 8 && load < t) & 0xffu;
      unsigned seen = over, frontier = over;
      int pred = -1, found = -1;
      int bn = load - t;  // the bottleneck of the path found to this node (a source: its excess)
      for (int level = 0; level < 8 && frontier != 0u && found < 0; ++level) {
        const unsigned cand = col & frontier;
        const bool in = lane < 8 && !((seen >> lane) & 1u) && cand != 0u;
        if (in) pred = __ffs(cand) - 1;
        const int bp = __shfl_sync(0xffffffffu, bn, in ? pred : 0);
        if (in) {
          const int f = flow[pred * 8 + lane];
          bn = f < bp ? f : bp;
        }
        const unsigned next = __ballot_sync(0xffffffffu, in) & 0xffu;
        seen |= next;
        const unsigned hit = next & under;
        if (hit != 0u) found = __ffs(hit) - 1;
        frontier = next;
      }
      if (found < 0) {
        ++t;
      } else {
        // the bottleneck: the target's need, the path's flows, the source's excess
        int dd = t - __shfl_sync(0xffffffffu, load, found);
        const int bf = __shfl_sync(0xffffffffu, bn, found);
        dd = bf < dd ? bf : dd;
        int c = found;
        int p = __shfl_sync(0xffffffffu, pred, c);
        while (p >= 0) {
          const int fw = flow[p * 8 + c] - dd;
          const int bw = flow[c * 8 + p] + dd;
          __syncwarp();
          if (lane == 0) {
            flow[p * 8 + c] = fw;
            flow[c * 8 + p] = bw;
          }
          __syncwarp();
          if (fw == 0 && lane == c) col &= ~(1u << p);
          if (lane == p) col |= 1u << c;
          c = p;
          p = __shfl_sync(0xffffffffu, pred, c);
        }
        const int source = c;
        if (lane == source) load -= dd;
        if (lane == found) load += dd;
        ++n;
      }
      over = __ballot_sync(0xffffffffu, lane < 8 && load > t) & 0xffu;
    }
  }
  __syncwarp();
#if POF_TIMING
  if (tb != nullptr && lane == 0) tb[11] = n;
#endif
  return (t << 8) | n;
}

// Warp q, block q: the expert's placed rank (returned; -1 not present), its id in this rank's stack (*loc), the step's
// rows per local expert (lcnt, zeroed before).
__device__ __forceinline__ int pof_p3(int q, int cntv, int rank, int window, const int* tab, const unsigned* S,
                                      const unsigned* info, int* lcnt, int* loc) {
  const int lane = threadIdx.x & 31;
  const unsigned v = info[32 * q + lane];
  const int rk = static_cast<int>(v & 31u), hq = static_cast<int>((v >> 5) & 7u);
  const bool two = (v >> 8) & 1u, present = (v >> 9) & 1u;
  // flow[q][hq]: the repaired flows, else the start's (no repair: unchanged)
  const int fl = S[56] != 0u ? reinterpret_cast<const int*>(S + 128)[8 * q + hq]
                             : __popc(S[64 + 8 * q + hq] & ~S[48 + q]) + __popc(S[64 + 8 * hq + q] & S[48 + hq]);
  const int pair = rk < fl ? q : hq;
  const int dq = !present ? -1 : (two ? pair : q);
  const int e = 32 * q + lane;
  const int other = 256 - window;  // e % other == (e < other ? e : e - other): e < 256 < 2 other
  const int l = dq == rank ? (q == rank ? lane : 32 + (tab[e] & 0xff)) : window + (e < other ? e : e - other);
  if (l < window) lcnt[l] = cntv;
  *loc = l;
  return dq;
}

// Warp q: block q's placed experts per rank (S[192 + 8 q + rank]).
__device__ __forceinline__ void pof_count(int q, int dq, unsigned* S) {
  const int lane = threadIdx.x & 31;
  const unsigned pm = __ballot_sync(0xffffffffu, dq >= 0);
  const unsigned d0 = __ballot_sync(0xffffffffu, dq >= 0 && (dq & 1));
  const unsigned d1 = __ballot_sync(0xffffffffu, dq >= 0 && (dq & 2));
  const unsigned d2 = __ballot_sync(0xffffffffu, dq >= 0 && (dq & 4));
  if (lane < 8) S[192 + 8 * q + lane] = static_cast<unsigned>(__popc(pm & pof_match(d0, d1, d2, lane)));
}

// Warp 0 of the last CTA (warps 1..7: pof_p1 / pof_p3 / pof_count of blocks 1..7 around the named barriers 3, 4,
// 5 (arrive), 6 (arrive)): block 0's ids in this rank's stack (*loc0); lcnt complete on return; returns block 0's
// placed ranks for pof_after0.
__device__ __forceinline__ int pof_place0(int cnt0, int rank, int window, const int* tab, const unsigned* pl,
                                          unsigned* S, unsigned* info, int* lcnt, int* loc0,
                                          unsigned long long* tb = nullptr) {
  const int lane = threadIdx.x & 31;
  POF_T(0);
  lcnt[lane] = 0;
  lcnt[32 + lane] = 0;
  pof_p1(0, cnt0, pl, S, info);
  asm volatile("bar.sync 3, 256;" ::: "memory");
  POF_T(1);
  pof_p2(S, tb);
  POF_T(3);
  asm volatile("bar.sync 4, 256;" ::: "memory");
  const int dq = pof_p3(0, cnt0, rank, window, tab, S, info, lcnt, loc0);
  asm volatile("bar.sync 5, 256;" ::: "memory");
  POF_T(4);
  return dq;
}

// Warp 0, after the placement is out: the experts placed on rank `lane` (lanes 0..7).
__device__ __forceinline__ int pof_after0(int dq, unsigned* S) {
  const int lane = threadIdx.x & 31;
  pof_count(0, dq, S);
  asm volatile("bar.sync 6, 256;" ::: "memory");
  int a = 0;
  if (lane < 8) {
#pragma unroll
    for (int q = 0; q < 8; ++q) a += static_cast<int>(S[192 + 8 * q + lane]);
  }
  return a;
}
