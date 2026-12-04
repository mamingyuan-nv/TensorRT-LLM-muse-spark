# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The expert exchange of tep4x2_ep8 / tep4x4_ep16: two or four TP4 instances (the executor's twin lockstep group,
``TRTLLM_TWIN_GROUP``) run the MoE over 8 or 16 ranks.

Each instance keeps its attention, its schedule and its TEP4 expert weights (every rank its owner-only window of 64
experts); on a lockstep decode step (both instances pure generation at one padded batch, ``twin_lockstep.Step``)
every NVFP4 MoE layer instead

1. ``dispatch``: sends its group's routed expert input (FP4 rows, block scales, top-8 ids, routing weights) to the
   same TP rank of every other instance, so all hold the step's G R rows (instance order);
2. ``place``: places every selected expert on one of the W = G x 4 ranks and writes this rank's slots in its
   64-expert window's id space. TP rank p of every instance holds the same block of 64 experts, so an expert of block p
   runs on rank p of any instance and no weight moves (``Partition``: the block's G fixed parts, or for a pair the
   per-step halves of the experts the step selects in the block);
3. runs the stacked expert call over the G R rows (``kernels/replicated_experts``' NVFP4 call on the owner window);
4. ``finalize``: the production per-rank partial (per-slot RMSNorm, routing weight, FP32 sum, BF16) fused into the
   combine: only the (row, rank) pairs that hold a slot travel, to the row's owner, which adds them in rank order and
   writes the sum once to its group's multicast address.

Rounding-different from TEP4 (the partials group other slots); expert selection, weights and the per-expert math are
the same. The kernels are ``_twin_ep/twin_ep.cu`` (built with torch's extension loader at first use); the W-rank
fabric memory is allocated over the lockstep group's W-process gloo group, the group multicast memory over the
instance's TP group. The kernels are written for TP groups of 4 or 8 ranks; this target installs them at TP4.
"""

from __future__ import annotations

import enum
import hashlib
import os
import pathlib
import threading
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.logger import logger

#: The partition switch: ``TRTLLM_TWIN_EP=builtin`` or ``pair`` (unset or ``off``: no twin expert exchange).
PARTITION_ENV = "TRTLLM_TWIN_EP"
#: The rows (batch x 8) a lockstep forward runs the exchange at: ``lo:hi`` (default 56:248, b7..b31).
ROWS_ENV = "TRTLLM_TWIN_EP_ROWS"
#: CTAs of the finalize kernel (all resident: at most the SM count).
GRID_ENV = "TRTLLM_TWIN_EP_GRID"

HIDDEN = 4096
TOP_K = 8
EXPERTS = 256
NBUF = 3
HV = HIDDEN // 8  # 16-byte vectors per BF16 row
DV = 148  # dispatch vectors per row: FP4 128, scales 16, ids 2, weights 2
GROUPS = (4,)  # the TP sizes this target installs the exchange at

SOURCE_DIR = pathlib.Path(__file__).resolve().parent / "_twin_ep"
SOURCES = ("twin_ep.cu",)


class Partition(enum.Enum):
    """Where each selected expert of a twin step runs (both ranks p of the pair hold block p)."""

    #: The block's first half on instance 0, its second half on instance 1 (plain EP over the 2T ranks).
    BUILTIN = "builtin"
    #: Per step, the block's selected experts in index order: the first ceil(n / 2) on instance 0, the rest on
    #: instance 1 (the pair's two copies are the instances' own TEP weights; nothing is replicated).
    PAIR = "pair"


def partition() -> Optional[Partition]:
    raw = os.environ.get(PARTITION_ENV, "off").strip().lower()
    if raw in ("", "off", "0"):
        return None
    try:
        return Partition(raw)
    except ValueError:
        raise ValueError(f"{PARTITION_ENV}={raw!r}: builtin, pair or off") from None


def row_band() -> Tuple[int, int]:
    raw = os.environ.get(ROWS_ENV, "56:248").strip()
    lo, hi = (int(x) for x in raw.split(":"))
    if not (8 <= lo <= hi <= 248 and lo % 8 == 0):
        raise ValueError(f"{ROWS_ENV}={raw!r}: lo:hi with 8 <= lo <= hi <= 248, lo a multiple of 8")
    return lo, hi


_LOCK = threading.Lock()
_EXT = None


def _ext():
    """The kernels, built once per process under torch's extension root (name keyed by the source digest)."""
    global _EXT
    with _LOCK:
        if _EXT is None:
            from torch.utils.cpp_extension import load

            digest = hashlib.sha256()
            for name in SOURCES:
                digest.update((SOURCE_DIR / name).read_bytes())
            major, minor = torch.cuda.get_device_capability()
            target = f"{major}{minor}a"
            _EXT = load(
                name=f"musespark_twin_ep_sm{target}_{digest.hexdigest()[:12]}",
                sources=[str(SOURCE_DIR / SOURCES[0])],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{target},code=sm_{target}"],
                verbose=False,
            )
        return _EXT


class TwinEpWorkspace:
    """The 2T-rank exchange memory and state of one process (every NVFP4 layer shares it; calls are sequential).

    Construction is collective over both instances (the fabric allocation over the twin's gloo group) and over this
    instance's TP group (its multicast allocation).
    """

    def __init__(self, twin, mapping, part: Partition, max_rows: int = 248, pdl: bool = True) -> None:
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
        )
        from tensorrt_llm._utils import torch_pybind11_abi
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

        group = int(mapping.tp_size)
        if group not in GROUPS or twin.local_size != group:
            raise ValueError(f"twin_ep groups TP{GROUPS} instances, got TP{mapping.tp_size} "
                             f"(twin local size {twin.local_size})")
        self.group = group
        #: Instances in the lockstep group (2 or 4).
        self.size = int(getattr(twin, "size", 2))
        if part is Partition.PAIR and self.size != 2:
            raise ValueError(f"twin_ep: the pair placement is for 2 instances, the group has {self.size}")
        self.world = self.size * group
        self.twin = twin
        self.part = part
        self.instance = twin.instance
        self.tp_rank = mapping.tp_rank
        self.rank2 = twin.rank16  # instance * group + tp_rank
        self.max_rows = int(max_rows)
        self.pdl = bool(pdl)
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        nsm = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.fin_grid = min(int(os.environ.get(GRID_ENV, "128")), nsm)
        self.ext = _ext()
        rmax = self.max_rows
        # dispatch inbox: one slot of rmax rows per source instance; finalize inbox: q rows x W sources
        self.slot = rmax * DV
        n_p, n_1 = self.size * self.slot, (rmax // group) * self.world * HV
        self._off_p, self._off_1 = 0, NBUF * n_p
        total = NBUF * (n_p + n_1)
        self._handle = McastGPUBuffer(total * 16, self.world, self.rank2, self.device.index, True,
                                      process_group=twin.group16(), pybind11_abi=torch_pybind11_abi())
        words = total * 4
        self._base = [self._handle.get_uc_buffer(p, (words,), torch.int32, 0).data_ptr() for p in range(self.world)]
        mine = self._handle.get_uc_buffer(self.rank2, (words,), torch.int32, 0)
        self.stride_p, self.stride_1 = n_p * 16, n_1 * 16
        gvec = NBUF * rmax * HV
        self._ghandle = _make_mnnvl_mcast_buffer(_get_mnnvl_workspace_comm(mapping), gvec * 16, mapping, True)
        gmine = self._ghandle.get_uc_buffer(self.tp_rank, (gvec * 4,), torch.int32, 0)
        self._gmc = self._ghandle.get_mc_buffer((gvec * 4,), torch.int32, 0)
        self._gmine = gmine
        self.stride_2 = rmax * HV * 16
        with torch.cuda.device(self.device):
            mine.fill_(-1)
            gmine.fill_(-1)
            self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
            self.ctrl_d = torch.zeros(2, dtype=torch.int32, device=self.device)
            self.ctrl_f = torch.zeros(2, dtype=torch.int32, device=self.device)
            self.in1 = torch.tensor([self._base[p] + self._off_1 * 16 for p in range(self.world)], dtype=torch.int64,
                                    device=self.device)
            self.dst0 = torch.tensor([self._base[p] + self._off_p * 16 for p in twin.peers16], dtype=torch.int64,
                                     device=self.device)
            torch.cuda.synchronize(self.device)
        twin.barrier("twin_ep_workspace")
        self.peer2 = twin.peer16
        #: (routing weights [2R, 8] FP32, row masks [2R], rows R) of the expert call whose finalize comes next.
        self.pending = None
        self.calls = 0

    def takes(self, rows: int) -> bool:
        return rows % self.group == 0 and 0 < rows <= self.max_rows

    def dispatch(self, x: Fp4QuantizedTensor, ids: torch.Tensor, weights: torch.Tensor):
        """All instances' G R rows (this instance's at rows [instance * R, ...)): (x2, ids2, weights2)."""
        rows = x.fp4_tensor.shape[0]
        fp4 = x.fp4_tensor.view(torch.uint8).reshape(rows, HIDDEN // 2)
        sf = x.scaling_factor.view(torch.uint8).reshape(rows, HIDDEN // 16)
        if not (fp4.is_contiguous() and sf.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()):
            raise ValueError("twin_ep dispatch: contiguous expert inputs expected")
        n = self.size * rows
        fp4_2 = torch.empty((n, HIDDEN // 2), dtype=torch.uint8, device=fp4.device)
        sf_2 = torch.empty((n, HIDDEN // 16), dtype=torch.uint8, device=fp4.device)
        ids_2 = torch.empty((n, TOP_K), dtype=torch.int32, device=fp4.device)
        w_2 = torch.empty((n, TOP_K), dtype=torch.float32, device=fp4.device)
        self.ext.disp(fp4, sf, ids, weights, self.dst0, self._base[self.rank2] + self._off_p * 16, self.stride_p,
                      self.slot, fp4_2, sf_2, ids_2, w_2, rows, self.instance, self.size, self.ctrl_d, self.err, 128,
                      int(self.pdl))
        x2 = Fp4QuantizedTensor(fp4_2.view(x.fp4_tensor.dtype), sf_2.view(x.scaling_factor.dtype).reshape(-1)
                                if x.scaling_factor.dim() == 1 else sf_2.view(x.scaling_factor.dtype),
                                is_sf_swizzled=False)
        return x2, ids_2, w_2

    def place(self, ids2: torch.Tensor, w2: torch.Tensor):
        """This rank's slot ids in its window's id space, the BF16 weights and the row masks of the G R rows."""
        rows2 = ids2.shape[0]
        local = torch.empty_like(ids2)
        wbf16 = torch.empty(ids2.shape, dtype=torch.bfloat16, device=ids2.device)
        mask = torch.empty(rows2, dtype=torch.int32, device=ids2.device)
        self.ext.place(ids2, w2, rows2, self.group, self.tp_rank, self.instance, self.size,
                       int(self.part is Partition.PAIR), local, wbf16, mask, int(self.pdl))
        return local, wbf16, mask

    def finalize(self, gemm2_output: torch.Tensor, indices: torch.Tensor, w2: torch.Tensor, norm_weight, eps: float,
                 mask: torch.Tensor, rows: int) -> torch.Tensor:
        """This group's R finalized rows (BF16), on every rank of the group."""
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=gemm2_output.device)
        nrows = gemm2_output.shape[0]
        stride_v = (gemm2_output.stride(0) if nrows > 1 else HIDDEN) // 8
        gemm = gemm2_output if nrows > 0 else torch.zeros((1, HIDDEN), dtype=torch.bfloat16,
                                                          device=gemm2_output.device)
        self.ext.fin(gemm, stride_v, nrows, indices.reshape(-1), w2.reshape(-1), norm_weight, mask, self.in1,
                     self.stride_1, self._base[self.rank2] + self._off_1 * 16, self._gmc.data_ptr(),
                     self._gmine.data_ptr(), self.stride_2, out, rows, self.group, self.size, self.rank2, float(eps),
                     self.ctrl_f, self.err, self.fin_grid, int(self.pdl))
        self.calls += 1
        return out

    def error(self) -> int:
        """Nonzero once an exchange timed out (the other instance stopped exchanging)."""
        return int(self.err.item())


class TwinEpFinalizeWorkspace:
    """The layers' ``_finalize_ar_workspace`` under tep4x2_ep8: the call right after a twin expert call finalizes on
    the exchange (``TwinEpWorkspace.finalize``); every other call goes to the workspace it wraps."""

    def __init__(self, wrapped, ep: TwinEpWorkspace) -> None:
        self.wrapped = wrapped
        self.ep = ep
        self._wrapped_chunked = getattr(wrapped, "finalize_chunked", None) is not None

    @property
    def finalize_chunked(self):
        """What the built-in MoE forward calls for 129..``_finalize_ar_max_tokens`` tokens: the wrapped workspace's
        (twin calls go to the exchange), or -- when the wrapped workspace has none -- the exchange right after a twin
        expert call and None otherwise, so every other such call keeps the path it took without the exchange."""
        if self._wrapped_chunked:
            return self._chunked
        return self._ep_only if self.ep.pending is not None else None

    def __getattr__(self, name):  # the wrapped workspace's other state (active flags, max tokens, ...)
        return getattr(self.wrapped, name)

    def _take(self, num_tokens: int):
        pending = self.ep.pending
        if pending is None:
            return None
        self.ep.pending = None
        if pending[3] != num_tokens:
            raise RuntimeError(f"tep4x2_ep8: the finalize of {num_tokens} tokens follows an expert call of "
                               f"{pending[3]}")
        return pending

    def finalize(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        pending = self._take(num_tokens)
        if pending is None:
            return self.wrapped.finalize(gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens)
        w2, mask, _, rows = pending
        return self.ep.finalize(gemm2_output, indices, w2, norm_weight, eps, mask, rows)

    def _chunked(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        pending = self._take(num_tokens)
        if pending is None:
            return self.wrapped.finalize_chunked(gemm2_output, indices, routing_weights, norm_weight, eps,
                                                 num_tokens)
        w2, mask, _, rows = pending
        return self.ep.finalize(gemm2_output, indices, w2, norm_weight, eps, mask, rows)

    def _ep_only(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        pending = self._take(num_tokens)
        if pending is None:
            raise RuntimeError("tep4x2_ep8: a chunked finalize without a twin expert call before it")
        w2, mask, _, rows = pending
        return self.ep.finalize(gemm2_output, indices, w2, norm_weight, eps, mask, rows)


def log_once(layers: int, part: Partition, band: Tuple[int, int], ws: TwinEpWorkspace) -> None:
    if ws.rank2 == 0:
        logger.info(f"[musespark_open] tep{ws.group}x{ws.size}_ep{ws.world}: {layers} NVFP4 MoE layers run their "
                    f"lockstep decode steps of {band[0]}..{band[1]} rows over {ws.world} ranks ({part.value} placement, "
                    f"finalize grid {ws.fin_grid}, PDL {'on' if ws.pdl else 'off'})")
