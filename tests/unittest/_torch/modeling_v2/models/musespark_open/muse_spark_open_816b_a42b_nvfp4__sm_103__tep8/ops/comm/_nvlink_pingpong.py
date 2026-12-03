# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVLink ping-pong between two GPUs of a TP group, and a CTA-to-CTA flag hand-off on one GPU (lab-run).

    srun -N1 --ntasks-per-node=4 --mpi=pmix python3 _nvlink_pingpong.py --out DIR          (one tray)
    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _nvlink_pingpong.py --out DIR          (+ across two trays)

Not collected by pytest (leading underscore): an MPI world of one rank per GPU. The measured floors of the
exchanges the transport kernels and the scheme-A team kernels make (one-way latency and bandwidth of a payload
followed by its arrival flag), for the designs of gen_tep8 README section 5.10.

One multicast buffer over the whole group (``_make_mnnvl_mcast_buffer``, the allocation the transport kernels
use: POSIX handles on one node, fabric handles across nodes), with every rank's unicast view and the multicast
view. A pair (ping, pong) runs ``iters`` round trips; the ping CTAs meet at a grid barrier before each round, each
records when it started sending and when its chunk's reply arrived, and one way is half of (last end - first start).
Per CTA a chunk of the payload is written with 16-byte stores. Protocols: ``flag_sc`` -- the CTA's threads
synchronize, thread 0 fences at system scope (``fence.sc.sys``) and stores the chunk's flag (the round's sequence
number) with ``st.release.sys``, the receiver's thread 0 polls its copy with ``ld.acquire.sys``; ``flag_rel`` -- the
same without the fence; ``lamport`` -- the payload is the flag (every word of every vector holds the sequence
number; each receiving thread polls its own vectors with ``ld.relaxed.sys`` until all four words hold it), the
transport kernels' protocol. Modes:

* ``uc``: payload and flag stored to the peer's buffer through its unicast mapping;
* ``mc``: payload and flag stored to the multicast address with plain stores (the fabric writes every member);
* ``multimem``: payload with ``multimem.st.relaxed.sys.global.v4.f32``, the flag as in ``mc``;
* ``cta``: on one GPU, CTA 0 and CTA 1 hand a flag (and a payload) back and forth through global memory at GPU scope.

Pairs: same tray = ranks 0 and 1; across trays = rank 0 and rank 4 (two-node runs). Payloads: 8 B (1 CTA),
128 KiB (16 and 64 CTAs), 2 MiB (64 and 128 CTAs). Output: rank 0 prints ``RESULT {json}`` lines and writes
``pingpong.json`` (p50 / p99 / mean one-way microseconds and GB/s per row).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK, WORLD = COMM.Get_rank(), COMM.Get_size()
LOCAL = int(os.environ.get("SLURM_LOCALID", RANK % max(1, torch.cuda.device_count())))
torch.cuda.set_device(LOCAL % torch.cuda.device_count())

FLAG_WORDS = 4096  # two areas (ping, pong) of 2048 flags
PAYLOAD_BYTES = 4 << 20  # per area
AREA_PAYLOAD = PAYLOAD_BYTES // 4  # words
BUFFER_WORDS = FLAG_WORDS + 2 * AREA_PAYLOAD

CUDA_SRC = r"""
#include <cstdint>
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_v4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void multimem_st_v4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(__uint_as_float(a)), "f"(__uint_as_float(b)), "f"(__uint_as_float(c)),
                    "f"(__uint_as_float(d)) : "memory");
}

__device__ __forceinline__ void ld_relaxed_sys_v4(const void* p, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p) : "memory");
}
__device__ __forceinline__ void ld_relaxed_sys_v2(const void* p, uint32_t& a, uint32_t& b) {
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
    uint32_t v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

// mode: 0 uc (dst = peer unicast base), 1 mc (dst = multicast base, plain stores), 2 multimem (dst = multicast base)
// proto: 0 flag_sc (payload, CTA barrier, thread 0 fence.sc.sys + st.release.sys flag; receiver ld.acquire.sys),
//        1 flag_rel (the same without the fence: the release store alone), 2 lamport (every 16-byte vector carries
//        the round's sequence number in all four words; each receiving thread polls its own vectors with
//        ld.relaxed.sys until all four words hold it; no flag, no fence: the transport kernels' protocol).
// role: 0 ping, 1 pong. Area 0 carries ping -> pong, area 1 pong -> ping. The ping CTAs meet at a grid barrier
// (bar, zeroed per launch) before each round, so a round's CTAs send together; one way = (last CTA's end - first
// CTA's start) / 2.
extern "C" __global__ void pingpong_kernel(uint32_t* mine, uint32_t* dst, int mode, int proto, int role, int bytes,
                                           int iters, uint32_t seq0, unsigned long long* start,
                                           unsigned long long* end, uint32_t* bar) {
    const int c = blockIdx.x, G = gridDim.x, tid = threadIdx.x, T = blockDim.x;
    const int chunk = (bytes + G - 1) / G;                 // bytes per CTA
    const int lo = c * chunk, hi = min(bytes, lo + chunk);
    for (int it = 0; it < iters; ++it) {
        const uint32_t seq = seq0 + (uint32_t)it + 1u;
        if (role == 0 && G > 1) {
            if (tid == 0) {
                atomicAdd(bar, 1u);
                while (ld_volatile_u32(bar) < (uint32_t)(G * (it + 1))) {}
            }
            __syncthreads();
        }
        for (int phase = 0; phase < 2; ++phase) {
            const int area = phase;                         // phase 0: ping sends, phase 1: pong sends
            const bool sending = (phase == role);
            uint32_t* flag_mine = mine + area * 2048 + c;
            uint8_t* local = reinterpret_cast<uint8_t*>(mine + 4096 + area * (4 << 20) / 4);
            if (sending) {
                if (role == 0 && tid == 0) start[(size_t)it * G + c] = gtimer();
                uint8_t* base = reinterpret_cast<uint8_t*>(dst + 4096 + area * (4 << 20) / 4);
                const uint32_t w1 = proto == 2 ? seq : (uint32_t)c, w2 = proto == 2 ? seq : (uint32_t)it;
                for (int off = lo + tid * 16; off + 16 <= hi; off += T * 16) {
                    const uint32_t w0 = seq, w3 = proto == 2 ? seq : (uint32_t)off;
                    if (mode == 2) multimem_st_v4(base + off, w0, w1, w2, w3);
                    else st_v4(base + off, w0, w1, w2, w3);
                }
                if (hi - lo < 16 && hi > lo && tid == 0) {  // the 8-byte payload
                    uint32_t* w = reinterpret_cast<uint32_t*>(base + lo);
                    asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(w), "r"(seq), "r"(proto == 2 ? seq : (uint32_t)it) : "memory");
                }
                if (proto != 2) {
                    __syncthreads();
                    if (tid == 0) {
                        if (proto == 0) __threadfence_system();
                        st_release_sys(dst + area * 2048 + c, seq);
                    }
                }
            } else {
                if (proto == 2) {
                    for (int off = lo + tid * 16; off + 16 <= hi; off += T * 16) {
                        uint32_t a, b, x, y;
                        do { ld_relaxed_sys_v4(local + off, a, b, x, y); } while (a != seq || b != seq || x != seq || y != seq);
                    }
                    if (hi - lo < 16 && hi > lo && tid == 0) {
                        uint32_t a, b;
                        do { ld_relaxed_sys_v2(local + lo, a, b); } while (a != seq || b != seq);
                    }
                    __syncthreads();
                    if (role == 0 && tid == 0) end[(size_t)it * G + c] = gtimer();
                } else {
                    if (tid == 0) {
                        while (ld_acquire_sys(flag_mine) != seq) {}
                        if (role == 0) end[(size_t)it * G + c] = gtimer();
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// One GPU: CTA 0 (ping) and CTA 1 (pong) hand a flag back and forth through global memory; payload bytes as above.
extern "C" __global__ void cta_kernel(uint32_t* buf, int bytes, int iters, uint32_t seq0,
                                      unsigned long long* start, unsigned long long* end) {
    const int role = blockIdx.x, tid = threadIdx.x, T = blockDim.x;
    for (int it = 0; it < iters; ++it) {
        const uint32_t seq = seq0 + (uint32_t)it + 1u;
        for (int phase = 0; phase < 2; ++phase) {
            uint32_t* flag = buf + phase;
            if (phase == role) {
                if (role == 0 && tid == 0) start[it] = gtimer();
                uint8_t* base = reinterpret_cast<uint8_t*>(buf + 4096 + phase * (4 << 20) / 4);
                for (int off = tid * 16; off + 16 <= bytes; off += T * 16) st_v4(base + off, seq, off, 0, it);
                __syncthreads();
                if (tid == 0) { __threadfence(); st_release_gpu(flag, seq); }
            } else {
                if (tid == 0) {
                    while (ld_acquire_gpu(flag) != seq) {}
                    if (role == 0) end[it] = gtimer();
                }
                __syncthreads();
            }
        }
    }
}

void launch_pingpong(int64_t mine, int64_t dst, int64_t mode, int64_t proto, int64_t role, int64_t bytes,
                     int64_t iters, int64_t seq0, int64_t start, int64_t end, int64_t bar, int64_t ctas,
                     int64_t threads, int64_t stream) {
    pingpong_kernel<<<(unsigned)ctas, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (uint32_t*)mine, (uint32_t*)dst, (int)mode, (int)proto, (int)role, (int)bytes, (int)iters, (uint32_t)seq0,
        (unsigned long long*)start, (unsigned long long*)end, (uint32_t*)bar);
}

void launch_cta(int64_t buf, int64_t bytes, int64_t iters, int64_t seq0, int64_t start, int64_t end,
                int64_t threads, int64_t stream) {
    cta_kernel<<<2, (unsigned)threads, 0, (cudaStream_t)stream>>>((uint32_t*)buf, (int)bytes, (int)iters,
                                                                (uint32_t)seq0, (unsigned long long*)start,
                                                                (unsigned long long*)end);
}
"""

CPP_SRC = r"""
#include <cstdint>
void launch_pingpong(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                     int64_t, int64_t, int64_t, int64_t);
void launch_cta(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
"""


def build():
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    return load_inline(
        name=f"g8s_pingpong2_sm{major}{minor}a",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["launch_pingpong", "launch_cta"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a"],
        verbose=False,
    )


MODES = {"uc": 0, "mc": 1, "multimem": 2}
PROTOS = {"flag_sc": 0, "flag_rel": 1, "lamport": 2}
SIZES = [(8, 1), (128 << 10, 16), (128 << 10, 64), (2 << 20, 64), (2 << 20, 128)]


def stats(start, end, nbytes):
    """One-way microseconds per round trip (max over CTAs of end - min of start, halved)."""
    s = start.view(start.shape[0], -1).min(dim=1).values
    e = end.view(end.shape[0], -1).max(dim=1).values
    one_way = ((e - s).double() / 2000.0).tolist()
    one_way.sort()
    p50 = one_way[len(one_way) // 2]
    p99 = one_way[min(len(one_way) - 1, int(0.99 * len(one_way)))]
    mean = statistics.mean(one_way)
    return dict(
        p50_us=round(p50, 3),
        p99_us=round(p99, 3),
        mean_us=round(mean, 3),
        gbps_p50=round(nbytes / (p50 * 1e3), 2) if nbytes > 64 else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--threads", type=int, default=512)
    args = ap.parse_args()
    from tensorrt_llm._mnnvl_utils import MnnvlMemory
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
    )
    from tensorrt_llm.mapping import Mapping

    MnnvlMemory.initialize()
    # GB300: 4 GPUs per node (tray); a world of 8 spans two trays, so the buffer takes fabric handles.
    mapping = Mapping(
        world_size=WORLD, rank=RANK, tp_size=WORLD, gpus_per_node=torch.cuda.device_count()
    )
    ext = build() if RANK == 0 else None
    COMM.Barrier()
    if RANK != 0:
        ext = build()
    comm = _get_mnnvl_workspace_comm(mapping)
    handle = _make_mnnvl_mcast_buffer(comm, BUFFER_WORDS * 4, mapping, mapping.is_multi_node())
    uc = [handle.get_uc_buffer(p, (BUFFER_WORDS,), torch.int32, 0) for p in range(WORLD)]
    mc = handle.get_mc_buffer((BUFFER_WORDS,), torch.int32, 0)
    uc[RANK].zero_()
    torch.cuda.synchronize()
    COMM.Barrier()
    stream = torch.cuda.current_stream().cuda_stream
    pairs = [("same_tray", 0, 1)]
    if WORLD >= 8:
        pairs.append(("cross_tray", 0, 4))
    results = []
    seq = [0]

    def run_pair(label, a, b, mode, proto, nbytes, ctas):
        n = args.warmup + args.iters
        role = 0 if RANK == a else 1 if RANK == b else -1
        start = torch.zeros(n * ctas, dtype=torch.int64, device="cuda")
        end = torch.zeros(n * ctas, dtype=torch.int64, device="cuda")
        bar = torch.zeros(4, dtype=torch.int32, device="cuda")
        COMM.Barrier()
        if role >= 0:
            peer = b if role == 0 else a
            dst = uc[peer].data_ptr() if mode == "uc" else mc.data_ptr()
            ext.launch_pingpong(
                uc[RANK].data_ptr(),
                dst,
                MODES[mode],
                PROTOS[proto],
                role,
                nbytes,
                n,
                seq[0],
                start.data_ptr(),
                end.data_ptr(),
                bar.data_ptr(),
                ctas,
                args.threads,
                stream,
            )
            torch.cuda.synchronize()
        seq[0] += n
        COMM.Barrier()
        if RANK == a:
            st = stats(start.view(n, ctas)[args.warmup :], end.view(n, ctas)[args.warmup :], nbytes)
            row = dict(
                pair=label, ranks=[a, b], mode=mode, proto=proto, bytes=nbytes, ctas=ctas, **st
            )
            print(f"RESULT {json.dumps(row)}", flush=True)
            return row
        return None

    for label, a, b in pairs:
        for proto in PROTOS:
            for mode in MODES:
                for nbytes, ctas in SIZES:
                    row = run_pair(label, a, b, mode, proto, nbytes, ctas)
                    rows = COMM.gather(row, root=0)
                    if RANK == 0:
                        results.extend(r for r in rows if r)
    # one GPU: CTA hand-off
    if RANK == 0:
        for nbytes in (8, 128 << 10):
            n = args.warmup + args.iters
            start = torch.zeros(n, dtype=torch.int64, device="cuda")
            end = torch.zeros(n, dtype=torch.int64, device="cuda")
            buf = torch.zeros(BUFFER_WORDS, dtype=torch.int32, device="cuda")
            ext.launch_cta(
                buf.data_ptr(), nbytes, n, 0, start.data_ptr(), end.data_ptr(), args.threads, stream
            )
            torch.cuda.synchronize()
            st = stats(start.view(n, 1)[args.warmup :], end.view(n, 1)[args.warmup :], nbytes)
            row = dict(pair="cta_same_gpu", ranks=[0], mode="cta", bytes=nbytes, ctas=1, **st)
            print(f"RESULT {json.dumps(row)}", flush=True)
            results.append(row)
        os.makedirs(args.out, exist_ok=True)
        json.dump(
            dict(
                world=WORLD, device=torch.cuda.get_device_name(), iters=args.iters, results=results
            ),
            open(os.path.join(args.out, "pingpong.json"), "w"),
            indent=1,
        )
        print(f"[pingpong] wrote {os.path.join(args.out, 'pingpong.json')}", flush=True)
    COMM.Barrier()


if __name__ == "__main__":
    sys.exit(main())
