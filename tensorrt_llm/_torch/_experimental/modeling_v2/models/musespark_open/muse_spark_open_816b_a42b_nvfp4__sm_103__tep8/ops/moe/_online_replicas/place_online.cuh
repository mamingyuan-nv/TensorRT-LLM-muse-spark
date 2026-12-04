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

// place_online: the online replicas' placement (ops/moe/online_replica_assign.py, steps 2-5 of its kernel) as one
// warp-level device function, shared by that kernel (online_replicas.cu) and the fused routing tail (gen_tep8 README
// §10.15 / §11.9). Plain CUDA: no torch or host headers, so NVRTC can take it as a header. The Python reference
// (online_replica_assign.reference) is the specification; tools/oreps_assign_test.py checks every implementation.
//
// TEP8: rank r owns experts [32 r, 32 r + 32); table[e] (int32 [256], the same on every rank) is -1 or
// (holder << 8) | slot, at most one replica per expert, holder != owner. Called by all 32 lanes of one warp, lane l
// holding experts e = l + 32 q, q = 0..7 (owner q, local index l):
//   cnt[q]       in   slots of the step selecting expert l + 32 q (only cnt > 0 matters: the expert is present);
//   table        in   the layer's table (global or shared memory);
//   rank, window in   this rank; its stack window 32 + R (R <= 32);
//   loc[q]       out  expert l + 32 q in this rank's stack id space: own e -> e - 32 r, replica slot k -> 32 + k,
//                     not run here -> window + e % (256 - window);
//   st_load[g]   out  (lanes 0..7) rank g's distinct experts with every expert on its owner;
//   st_after[g]  out  (lanes 0..7) rank g's distinct experts as placed;
//   split, member in  EP16 dealing (TEP8: 1, 0): the experts placed on rank are dealt in id order, the k-th to
//                     member k mod split;
//   dest         out  (optional, int16 [256]) every expert's placed rank (-1: not present).
// Returns (T* << 8) | augmenting paths (T* = the Hall bound = the busiest placed load). Every step is an integer
// function of the present set and the table, so every rank derives the same placement.
//
// The algorithm (as the kernel's header comment describes it):
//  2. start: owner-only experts on their owner; in round r every owner's r-th two-holder expert (id order) goes to its
//     holder when the holder's load at the round's start is below the owner's, else stays;
//  3. repair: T from ceil(D / 8); while a rank is above T, push the bottleneck along a shortest path of the 8-rank
//     residual graph (edge g -> h while flow[g][h] > 0) from the ranks above T (a node's predecessor is the
//     lowest-index frontier node reaching it, the target the lowest-index rank below T of the first level reaching
//     one); no path: T += 1. The first T reached is T*;
//  4. expansion: of the owner's experts replicated on h, the lowest-id flow[owner][h] stay on the owner;
//  5. EP16 dealing.

#pragma once

namespace musespark_online
{

constexpr int kPlaceRanks = 8;
constexpr int kPlaceBlock = 32;
constexpr int kPlaceExperts = 256;
constexpr int kPlaceMaxAug = 64;

// A word of the 64-entry [g * 8 + h] arrays the warp keeps two per lane (lane l: entries l and l + 32), read by
// every lane at a per-lane index.
__device__ __forceinline__ int placeMin(int a, int b)
{
    return a < b ? a : b;
}

__device__ __forceinline__ unsigned placeWordAt(unsigned w0, unsigned w1, int idx)
{
    unsigned const a = __shfl_sync(0xffffffffu, w0, idx & 31);
    unsigned const b = __shfl_sync(0xffffffffu, w1, idx & 31);
    return (idx >> 5) ? b : a;
}

__device__ __forceinline__ int place_online(int const cnt[8], int const* table, int rank, int window, int loc[8],
    int* st_load, int* st_after, int split = 1, int member = 0, short* dest = nullptr)
{
    unsigned const full = 0xffffffffu;
    int const lane = static_cast<int>(threadIdx.x & 31u);
    unsigned const below = (1u << lane) - 1u;

    int holder[8];
    int slot[8];
    bool present[8];
    bool two[8];
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        int const entry = table[q * kPlaceBlock + lane];
        int h = entry < 0 ? -1 : ((entry >> 8) & 0xff);
        if (h == q || h >= kPlaceRanks)
        {
            h = -1;
        }
        holder[q] = h;
        slot[q] = entry & 0xff;
        present[q] = cnt[q] > 0;
        two[q] = present[q] && h >= 0;
    }

    // dmask[g][h] (present experts of owner g replicated on h): lane l keeps entries l (dm0) and l + 32 (dm1).
    unsigned dm0 = 0u;
    unsigned dm1 = 0u;
    int fixedOwn = 0; // lane g < 8: owner g's present experts without a replica
    int loadOwn = 0;  // lane g < 8: owner g's present experts
    int nPresent = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        unsigned const pres = __ballot_sync(full, present[q]);
        unsigned const single = __ballot_sync(full, present[q] && !two[q]);
        nPresent += __popc(pres);
        if (lane == q)
        {
            fixedOwn = __popc(single);
            loadOwn = __popc(pres);
        }
#pragma unroll
        for (int h = 0; h < 8; ++h)
        {
            unsigned const m = __ballot_sync(full, two[q] && holder[q] == h);
            int const idx = q * 8 + h;
            if (lane == (idx & 31))
            {
                if (idx < 32)
                {
                    dm0 = m;
                }
                else
                {
                    dm1 = m;
                }
            }
        }
    }

    // The start, in rounds (lane g < 8 is owner g), loads in registers; a round's placements come back in one warp
    // sum of per-rank nibbles (at most 8 per rank per round).
    unsigned row[8];
#pragma unroll
    for (int h = 0; h < 8; ++h)
    {
        row[h] = placeWordAt(dm0, dm1, (lane & 7) * 8 + h); // lane g < 8: dmask[g][h]
    }
    unsigned bits = 0u;
    int load = 0;
    if (lane < kPlaceRanks)
    {
        load = fixedOwn;
#pragma unroll
        for (int h = 0; h < 8; ++h)
        {
            bits |= row[h];
        }
    }
    unsigned moved = 0u;
    while (__any_sync(full, bits != 0u))
    {
        bool const has = bits != 0u;
        int i = 0;
        int h = 0;
        if (has)
        {
            i = __ffs(bits) - 1;
            bits &= bits - 1u;
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
            {
                h = ((row[hh] >> i) & 1u) ? hh : h;
            }
        }
        int const holderLoad = __shfl_sync(full, load, h);
        unsigned add = 0u;
        if (has)
        {
            bool const move = holderLoad < load;
            moved |= static_cast<unsigned>(move) << i;
            add = 1u << (4 * (move ? h : lane));
        }
        unsigned const sum = __reduce_add_sync(full, add);
        load += lane < kPlaceRanks ? static_cast<int>((sum >> (4 * lane)) & 0xfu) : 0;
    }

    // flow[g * 8 + h]: g's experts replicated on h the start left on g, plus h's experts replicated on g it moved to g
    // (lane l: entries l (f0) and l + 32 (f1)).
    int f0;
    int f1;
    {
        int const g0 = lane >> 3;
        int const g1 = 4 + (lane >> 3);
        int const h = lane & 7;
        unsigned const t0 = placeWordAt(dm0, dm1, h * 8 + g0); // dmask[h][g0]
        unsigned const t1 = placeWordAt(dm0, dm1, h * 8 + g1); // dmask[h][g1]
        unsigned const mg0 = __shfl_sync(full, moved, g0);
        unsigned const mg1 = __shfl_sync(full, moved, g1);
        unsigned const mh = __shfl_sync(full, moved, h);
        f0 = __popc(dm0 & ~mg0) + __popc(t0 & mh);
        f1 = __popc(dm1 & ~mg1) + __popc(t1 & mh);
    }

    // The repair, uniform over the warp (every lane runs the same bit-mask BFS; flow words by shuffle).
    unsigned long long packed = 0ull;
#pragma unroll
    for (int g = 0; g < 8; ++g)
    {
        packed |= static_cast<unsigned long long>(__shfl_sync(full, load, g)) << (8 * g);
    }
    int t = (nPresent + kPlaceRanks - 1) / kPlaceRanks;
    unsigned long long adj = static_cast<unsigned long long>(__ballot_sync(full, f0 > 0))
        | (static_cast<unsigned long long>(__ballot_sync(full, f1 > 0)) << 32);
    int n = 0;
    while (n < kPlaceMaxAug)
    {
        unsigned over = 0u;
        unsigned under = 0u;
#pragma unroll
        for (int g = 0; g < 8; ++g)
        {
            int const l = static_cast<int>((packed >> (8 * g)) & 0xffull);
            over |= static_cast<unsigned>(l > t) << g;
            under |= static_cast<unsigned>(l < t) << g;
        }
        if (over == 0u)
        {
            break;
        }
        unsigned seen = over;
        unsigned frontier = over;
        unsigned prev = 0xffffffffu; // nibble per node: its predecessor (0xf: none)
        int found = -1;
        for (int level = 0; level < kPlaceRanks && frontier != 0u && found < 0; ++level)
        {
            unsigned next = 0u;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                if ((frontier >> g) & 1u)
                {
                    unsigned nb = static_cast<unsigned>((adj >> (8 * g)) & 0xffull) & ~seen & ~next;
                    next |= nb;
                    while (nb != 0u)
                    {
                        int const hh = __ffs(nb) - 1;
                        nb &= nb - 1u;
                        prev = (prev & ~(0xfu << (4 * hh))) | (static_cast<unsigned>(g) << (4 * hh));
                    }
                }
            }
            seen |= next;
            unsigned const hit = next & under;
            if (hit != 0u)
            {
                found = __ffs(hit) - 1;
            }
            frontier = next;
        }
        if (found < 0)
        {
            ++t; // no augmenting path: t is infeasible
            continue;
        }
        int d = t - static_cast<int>((packed >> (8 * found)) & 0xffull);
        int c = found;
        for (int p = (prev >> (4 * c)) & 0xf; p != 0xf; p = (prev >> (4 * c)) & 0xf)
        {
            int const idx = p * 8 + c;
            d = placeMin(d, __shfl_sync(full, (idx >> 5) ? f1 : f0, idx & 31));
            c = p;
        }
        int const source = c;
        d = placeMin(d, static_cast<int>((packed >> (8 * source)) & 0xffull) - t);
        c = found;
        for (int p = (prev >> (4 * c)) & 0xf; p != 0xf; p = (prev >> (4 * c)) & 0xf)
        {
            int const fwd = p * 8 + c;
            int const bwd = c * 8 + p;
            int fw = 0;
            if (lane == (fwd & 31))
            {
                if (fwd >> 5)
                {
                    f1 -= d;
                    fw = f1;
                }
                else
                {
                    f0 -= d;
                    fw = f0;
                }
            }
            fw = __shfl_sync(full, fw, fwd & 31);
            if (lane == (bwd & 31))
            {
                if (bwd >> 5)
                {
                    f1 += d;
                }
                else
                {
                    f0 += d;
                }
            }
            if (fw == 0)
            {
                adj &= ~(1ull << fwd);
            }
            adj |= 1ull << bwd;
            c = p;
        }
        packed -= static_cast<unsigned long long>(d) << (8 * source);
        packed += static_cast<unsigned long long>(d) << (8 * found);
        ++n;
    }

    // Expansion: the lowest-id flow[owner][holder] of a pair's experts stay on the owner; then this rank's experts
    // (EP16: dealt in id order) in its stack id space.
    unsigned sumLo = 0u; // ranks 0..3, 8 bits each (a rank places at most 64 experts)
    unsigned sumHi = 0u; // ranks 4..7
    int before = 0;      // this rank's placed experts of lower owners (id order)
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        int const idx = two[q] ? q * 8 + holder[q] : 0;
        unsigned const mine = placeWordAt(dm0, dm1, idx);
        int const fl = static_cast<int>(placeWordAt(static_cast<unsigned>(f0), static_cast<unsigned>(f1), idx));
        int d = -1;
        if (present[q])
        {
            d = !two[q] ? q : (__popc(mine & below) < fl ? q : holder[q]);
            if (d < 4)
            {
                sumLo += 1u << (8 * d);
            }
            else
            {
                sumHi += 1u << (8 * (d - 4));
            }
        }
        if (dest != nullptr)
        {
            dest[q * kPlaceBlock + lane] = static_cast<short>(d);
        }
        unsigned const here = __ballot_sync(full, d == rank);
        int const k = before + __popc(here & below);
        before += __popc(here);
        bool const runs = d == rank && (split <= 1 || k % split == member);
        int const e = q * kPlaceBlock + lane;
        loc[q] = runs ? (q == rank ? lane : kPlaceBlock + slot[q]) : window + e % (kPlaceExperts - window);
    }
    sumLo = __reduce_add_sync(full, sumLo);
    sumHi = __reduce_add_sync(full, sumHi);
    if (lane < kPlaceRanks)
    {
        st_load[lane] = loadOwn;
        st_after[lane] = static_cast<int>(((lane < 4 ? sumLo : sumHi) >> (8 * (lane & 3))) & 0xffu);
    }
    return (t << 8) | n;
}

} // namespace musespark_online
