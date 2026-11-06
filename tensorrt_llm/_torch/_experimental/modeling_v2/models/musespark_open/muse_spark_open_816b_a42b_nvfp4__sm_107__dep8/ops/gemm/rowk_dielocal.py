# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 ``y = x @ weight.T`` for 17..32 rows on the die-local row-balanced kernel (``_rowk_dielocal``).

At M <= 32 the dep8 dense projections only stream their weights. On sm_107 each die's HBM serves its own SMs; a
weight read by every SM in address order crosses the die-to-die fabric for half its bytes. ``DLWeight`` keeps a
second copy of a projection's weight split by rows into one buffer per die (that die's LOCALITY_DOMAIN memory pool,
equal bytes per die), and ``dl_gemm`` runs the die-local kernel on it: the SMs of die ``d`` take the row slabs of
die ``d``'s buffer (per-die tickets; a die whose slabs are gone takes the other die's). Every output element is
computed as the row-balanced kernel at split 1 computes it (the same per-element K order, one rounding), so the
result is bitwise that kernel's, and the split-K kernel's of the o_proj cell (split_k 1) -- the lab gates of
``V/p2/dense_dielocal`` (72/72, 54/54, 108/108 cases) and this fast path's install self-check.

The die of each SM comes from the two LOCALITY_DOMAIN green-context SM sets (authoritative) and, for SMs in neither
set, a DRAM pointer-walk latency probe against 1 GiB of each die's pool (``die_table``, a byte copy of the lab's).

Host state per call site (``Aux``): one int32[1536] buffer (done counter, one debug word per CTA), one ticket word
per die in that die's pool, the die bitmask as four 64-bit kernel parameters. Two per site (layer parity), so two
launches of a site in consecutive layers never share ticket words.
"""

from __future__ import annotations

import functools
import statistics
from typing import Any, Dict, List, Optional, Tuple

import torch

#: The rows the kernel serves (the dense table's 17..32-row bucket: mma_n 32).
MIN_ROWS = 17
MAX_ROWS = 32
AUX_INTS = 1536
DBG0 = 1028


def _kernel():
    from ._rowk_dielocal import kernel

    return kernel


def _base():
    from ._rowk import kernel

    return kernel


@functools.lru_cache(maxsize=None)
def runtime():
    """The LOCALITY_DOMAIN runtime (two partitions), or raise if the device has none."""
    from tensorrt_llm._torch.locality_domain.runtime import LocalityDomainRuntime
    from tensorrt_llm._torch.locality_domain_utils import (
        is_locality_domain_enabled,
        is_locality_domain_supported,
    )

    if not is_locality_domain_supported() or not is_locality_domain_enabled():
        raise RuntimeError("LOCALITY_DOMAIN localization is not supported or disabled on this device")
    rt = LocalityDomainRuntime(2)
    from tensorrt_llm._torch.locality_domain_utils import initialize_locality_domain_resources

    initialize_locality_domain_resources()
    return rt


def _s64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


def die_table(rt, nprog_per_sm: int = 4, nit: int = 64):
    """SM -> die (int32[1024], -1 = no SM): the two LOCALITY_DOMAIN green-context SM sets (authoritative) plus a DRAM
    pointer-walk latency probe against 1 GiB in each die's pool for the remainder SMs. Byte copy of the lab's
    ``die_table`` (``V/p2/dense_dielocal/tools/dd_kernels.py``, from ``V/decode3/x4_experts/scripts/dlk_ops.py``)."""
    import triton
    import triton.language as tl

    @triton.jit
    def k_smid(out_ptr):
        pid = tl.program_id(0)
        s = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [pid], dtype=tl.int32, is_pure=False, pack=1)
        tl.store(out_ptr + pid, s)

    @triton.jit
    def k_lat(b0, b1, out_ptr, seed, NIT: tl.constexpr, MASK: tl.constexpr):
        pid = tl.program_id(0)
        s = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [pid], dtype=tl.int32, is_pure=False, pack=1)
        i0 = (pid.to(tl.int64) * 2654435761 + seed) & MASK
        t0 = tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,l", [i0], dtype=tl.int64, is_pure=False, pack=1)
        for _ in range(NIT):
            v = tl.load(b0 + i0, volatile=True)
            i0 = (i0 * 6364136223846793005 + 1442695040888963407 + v) & MASK
        t1 = tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,l", [i0], dtype=tl.int64, is_pure=False, pack=1)
        i1 = i0
        for _ in range(NIT):
            v = tl.load(b1 + i1, volatile=True)
            i1 = (i1 * 6364136223846793005 + 1442695040888963407 + v) & MASK
        t2 = tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,l", [i1], dtype=tl.int64, is_pure=False, pack=1)
        tl.store(out_ptr + pid * 4 + 0, s.to(tl.int64))
        tl.store(out_ptr + pid * 4 + 1, t1 - t0)
        tl.store(out_ptr + pid * 4 + 2, t2 - t1)
        tl.store(out_ptr + pid * 4 + 3, i1)

    device = torch.cuda.current_device()
    nsm = torch.cuda.get_device_properties(device).multi_processor_count
    gc = {}
    for p in range(2):
        o = torch.full((8 * nsm,), -1, dtype=torch.int32, device="cuda")
        with rt.partition_context(p):
            k_smid[(o.numel(),)](o, num_warps=1)
        torch.cuda.synchronize()
        gc[p] = sorted(set(o.tolist()) - {-1})
    n = 1 << 27
    bufs = []
    for p in range(2):
        with rt.partition_weight_context(p):
            bufs.append(torch.zeros(n, dtype=torch.int64, device="cuda"))
    nprog = nprog_per_sm * nsm
    out = torch.zeros(nprog * 4, dtype=torch.int64, device="cuda")
    for it in range(2):
        k_lat[(nprog,)](bufs[0], bufs[1], out, 1000003 * (it + 1), NIT=nit, MASK=n - 1, num_warps=1)
    torch.cuda.synchronize()
    o = out.view(nprog, 4).cpu()
    per: Dict[int, Tuple[list, list]] = {}
    for s, a, b, _ in o.tolist():
        per.setdefault(int(s), ([], []))
        per[int(s)][0].append(a / nit)
        per[int(s)][1].append(b / nit)
    tab = torch.full((1024,), -1, dtype=torch.int32)
    lat = {}
    for s, (a, b) in per.items():
        la, lb = statistics.median(a), statistics.median(b)
        lat[s] = (la, lb)
        tab[s] = 0 if la < lb else 1
    lat_tab = tab.clone()
    for p in range(2):
        for sm in gc[p]:
            tab[sm] = p
    seps = [abs(a - b) for a, b in lat.values()]
    agree = sum(1 for p in range(2) for s in gc[p] if s in lat and int(lat_tab[s]) == p)
    rep = {"nsm": nsm, "sms_probed": len(lat), "gc0": len(gc[0]), "gc1": len(gc[1]),
           "die0": int((tab == 0).sum()), "die1": int((tab == 1).sum()),
           "gc_agree": agree, "gc_total": len(gc[0]) + len(gc[1]),
           "remainder_sms": {str(sm): int(tab[sm]) for sm in sorted(set(lat) - set(gc[0]) - set(gc[1]))},
           "lat_near_med": statistics.median(min(v) for v in lat.values()),
           "lat_far_med": statistics.median(max(v) for v in lat.values()),
           "min_sep_cycles": min(seps)}
    del bufs
    torch.cuda.empty_cache()
    return tab.cuda(), rep


class DLWeight:
    """One [N, K] BF16 weight split by rows into one buffer per die (LOCALITY_DOMAIN pool d), equal bytes per die
    ("eq": rows [0, N/2) on die 0), with one tensor map per buffer (stored as desc, desc + 128)."""

    def __init__(self, w: torch.Tensor, split: Tuple[int, int], rt) -> None:
        kern, base = _kernel(), _base()
        n, k = w.shape
        s0, s1 = split
        n0 = n // 2
        self.n, self.k, self.n0, self.n1, self.s0, self.s1 = n, k, n0, n - n0, s0, s1
        self.rb = (-(-n0 // s0), -(-(n - n0) // s1))
        self.rows_box = max(self.rb)
        if not 1 <= self.rows_box <= 128:
            raise ValueError(f"rows per CTA {self.rows_box} outside 1..128 for N {n} on {s0}+{s1} SMs")
        self.mma_m = 64 if self.rows_box <= 64 else 128
        if k % kern.CTA_K:
            raise ValueError(f"K {k} is not a multiple of {kern.CTA_K}")
        self.parts: List[torch.Tensor] = []
        for d, (a, b) in enumerate(((0, n0), (n0, n))):
            with rt.partition_weight_context(d):
                t = torch.empty((b - a, k), dtype=w.dtype, device=w.device)
            t.copy_(w[a:b])
            self.parts.append(t)
        raw = (base._dep8_encode_weight_tmap(self.parts[0], self.rb[0])
               + base._dep8_encode_weight_tmap(self.parts[1], self.rb[1]))
        self.desc_buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(w.device)
        torch.cuda.synchronize()
        self.desc = self.desc_buf.data_ptr()
        if self.desc % 64:
            raise ValueError("tensor map buffer is not 64-byte aligned")

    def nbytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parts)


class Aux:
    """Per call site and layer parity: int32[1536] (done counter at 1026, debug word per CTA from 1028), one ticket
    word per die in that die's LOCALITY_DOMAIN pool, the die bitmask as 4 x 64-bit kernel parameters (bit s = 1 <=>
    SM s on die 1 or unknown: the lab's rule)."""

    def __init__(self, tab: torch.Tensor, rt) -> None:
        self.buf = torch.zeros(AUX_INTS, dtype=torch.int32, device="cuda")
        self.buf[:1024].copy_(tab[:1024].to(torch.int32))
        self.tk = []
        for d in range(2):
            with rt.partition_weight_context(d):
                self.tk.append(torch.zeros(64, dtype=torch.int32, device="cuda"))
        t = tab.cpu().tolist()
        self.masks = [_s64(sum((1 if t[s] != 0 else 0) << (s - 64 * w) for s in range(64 * w, 64 * w + 64)))
                      for w in range(4)]

    def tickets(self) -> List[int]:
        return [int(self.tk[0][0]), int(self.tk[1][0]), int(self.buf[1026])]

    def clear_debug(self) -> None:
        self.buf[DBG0:].zero_()

    def check(self, dw: DLWeight) -> Dict[str, Any]:
        """After a launch: every (die, slab) claimed exactly once, tickets back to zero, steals counted."""
        total = dw.s0 + dw.s1
        v = self.buf.cpu().tolist()
        dbg = v[DBG0:DBG0 + total]
        seen: Dict[int, list] = {0: [], 1: []}
        stole = cross = 0
        for x in dbg:
            die, dd, st, slab = (x >> 12) & 1, (x >> 13) & 1, (x >> 14) & 1, (x >> 16) & 0xFFFF
            seen[dd].append(slab)
            stole += st
            cross += int(die != dd)
        ok = sorted(seen[0]) == list(range(dw.s0)) and sorted(seen[1]) == list(range(dw.s1))
        return {"coverage_ok": ok, "tickets_after": self.tickets(), "stole": stole, "cross_die": cross}


def dl_gemm(x: torch.Tensor, dw: DLWeight, aux: Aux, pf: int, pdl: bool, out: Optional[torch.Tensor] = None):
    """``x [M, K] @ W.T`` on the die-local kernel; ``M`` in 17..32, ``x`` contiguous BF16. Claim 3 (die bitmask)."""
    kern, base = _kernel(), _base()
    m = int(x.shape[0])
    if not (MIN_ROWS <= m <= MAX_ROWS and x.shape[1] == dw.k and x.is_contiguous()):
        raise ValueError(f"dl_gemm takes [{MIN_ROWS}..{MAX_ROWS}, {dw.k}] contiguous, got {tuple(x.shape)}")
    if out is None:
        out = torch.empty((m, dw.n), dtype=x.dtype, device=x.device)
    mma_n = base._dep8_mma_n_for(m)
    stages = kern.stages_for(dw.mma_m, mma_n)
    if dw.k // kern.CTA_K <= stages:
        raise ValueError("K too short for the pipeline")
    tens, lds = base._dep8_swap(x, dw.parts[0].t(), out)
    fn = kern._dd_compiled(x.dtype, dw.mma_m, mma_n, stages, dw.rows_box, bool(pdl), int(pf), lds, 3)
    from cutlass import Int32, Int64

    stream = base._dep8_cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    fn(*tens, Int64(dw.desc), Int64(aux.buf.data_ptr()), Int64(aux.tk[0].data_ptr()), Int64(aux.tk[1].data_ptr()),
       *[Int64(v) for v in aux.masks], Int32(dw.n0), Int32(dw.n1), Int32(dw.s0), Int32(dw.s1),
       Int32(dw.rb[0]), Int32(dw.rb[1]), Int32(dw.s0 + dw.s1), stream)
    return out
