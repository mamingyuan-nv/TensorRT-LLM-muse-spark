# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The expert exchange of tep8x2_ep16: two TP8 instances (the executor's twin lockstep) run the MoE over 16 ranks.

Each instance keeps its attention, its schedule and its TEP8 expert stacks; on a lockstep decode step (both
instances pure generation at one padded batch, ``twin_lockstep.Step``) every NVFP4 MoE layer instead

1. ``dispatch``: swaps its group's routed expert input (FP4 rows, block scales, top-8 ids, routing weights) with the
   same TP rank of the other instance, so both hold the step's 2R rows (instance 0's first);
2. ``place``: places every selected expert on one of the 16 ranks (``Partition``: the built-in order, or the balanced
   owner/successor ring) and writes this rank's slots in its two-window stack's id space -- the 16-ring
   ``r' = 2 * tp_rank + instance`` makes every EP16 block (and its ring predecessor's) part of the stack the TEP8
   ring buddy already holds, so no weight moves;
3. runs the stacked expert call over the 2R rows (``kernels/replicated_experts``' NVFP4 call);
4. ``finalize``: the production per-rank partial (per-slot RMSNorm, routing weight, FP32 sum, BF16) fused into the
   combine: only the (row, rank) pairs that hold a slot travel, to the row's owner, which adds them in rank order and
   writes the sum once to its group's multicast address.

Rounding-different from TEP8 (the partials group other slots, like every balanced placement); expert selection,
weights and the per-expert math are the same. The kernels are ``_twin_ep16/twin_ep16.cu`` (built with torch's
extension loader at first use); the 16-rank fabric memory is allocated over the twin's 16-process gloo group, the group
multicast memory over the instance's TP group.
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

#: The partition switch: ``TRTLLM_TWIN_EP16=builtin`` or ``ring`` (unset or ``off``: no EP16).
PARTITION_ENV = "TRTLLM_TWIN_EP16"
#: The rows (batch x 8) a lockstep forward runs EP16 at: ``lo:hi`` (default 64:248, b8..b31).
ROWS_ENV = "TRTLLM_TWIN_EP16_ROWS"
#: CTAs of the finalize kernel (all resident: at most the SM count).
GRID_ENV = "TRTLLM_TWIN_EP16_GRID"
#: ``TRTLLM_TWIN_EP16_PREROUTED=1`` (default off): the placement also writes the expert op's routing tables and FC1 /
#: FC2 run on them (``fp4_block_scale_moe_prerouted``, the stock call's tactic) without the runner's routing kernel.
#: Every expert row is the stock call's; only the order of an expert's rows in the permuted space differs.
PREROUTED_ENV = "TRTLLM_TWIN_EP16_PREROUTED"

HIDDEN = 4096
TOP_K = 8
EXPERTS = 256
GROUP = 8
WORLD = 16
NBUF = 3
HV = HIDDEN // 8  # 16-byte vectors per BF16 row
#: The 2R rows the placement writes routing tables for (k_place16 keeps 8 slots per thread of 512 in registers).
PLACE_TABLE_MAX_ROWS = 512
DV = 148  # dispatch vectors per row: FP4 128, scales 16, ids 2, weights 2

SOURCE_DIR = pathlib.Path(__file__).resolve().parent / "_twin_ep16"
SOURCES = ("twin_ep16.cu",)


class Partition(enum.Enum):
    """Where each selected expert of an EP16 step runs (``ExpertPartition`` of opt README 15.12)."""

    #: Expert e on the 16-ring rank e // 16 (an online-EPLB table would replace this map).
    BUILTIN = "builtin"
    #: The owner or its ring successor, balanced per step (needs the two-window stacks of replicated_experts).
    RING = "ring"
    #: An external balancer's tables (the two-level online EPLB line): each EP16 layer's ``_twin_ep16_tables``, two
    #: int32 device tensors of 256 entries updated in place between steps -- ``owner`` (the 16-ring rank
    #: r' = 2 * tp_rank + instance that runs expert e this step) and ``local`` (this rank's id of expert e in the
    #: layer's stack, -1 where the stack does not hold it). Every expert a rank owns must be in its stack.
    TABLE = "table"


def partition() -> Optional[Partition]:
    raw = os.environ.get(PARTITION_ENV, "off").strip().lower()
    if raw in ("", "off", "0"):
        return None
    try:
        return Partition(raw)
    except ValueError:
        raise ValueError(f"{PARTITION_ENV}={raw!r}: builtin, ring or off") from None


def row_band() -> Tuple[int, int]:
    raw = os.environ.get(ROWS_ENV, "64:248").strip()
    lo, hi = (int(x) for x in raw.split(":"))
    # From 16 rows: at 8 rows (one request) pool_into_route's routed pool kernel places the experts itself, keyed by
    # the ring placement state an armed EP16 forward switches off (a variant no warmup built).
    if not (16 <= lo <= hi <= 248 and lo % 8 == 0):
        raise ValueError(f"{ROWS_ENV}={raw!r}: lo:hi with 16 <= lo <= hi <= 248, lo a multiple of 8")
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
                name=f"musespark_twin_ep16_sm{target}_{digest.hexdigest()[:12]}",
                sources=[str(SOURCE_DIR / SOURCES[0])],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{target},code=sm_{target}"],
                verbose=False,
            )
        return _EXT


class TwinEp16Workspace:
    """The 16-rank exchange memory and state of one process (every NVFP4 layer shares it; calls are sequential).

    Construction is collective over both instances (the 16-rank fabric allocation over the twin's gloo group) and
    over this instance's TP group (its multicast allocation).
    """

    def __init__(self, twin, mapping, part: Partition, max_rows: int = 248, pdl: bool = True) -> None:
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
        )
        from tensorrt_llm._utils import torch_pybind11_abi
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

        if twin.local_size != GROUP or mapping.tp_size != GROUP:
            raise ValueError(f"tep8x2_ep16 pairs two TP{GROUP} instances, got TP{mapping.tp_size}")
        self.twin = twin
        self.part = part
        self.instance = twin.instance
        self.tp_rank = mapping.tp_rank
        self.rank16 = twin.rank16
        self.max_rows = int(max_rows)
        self.pdl = bool(pdl)
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        nsm = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.fin_grid = min(int(os.environ.get(GRID_ENV, "128")), nsm)
        self.ext = _ext()
        rmax = self.max_rows
        n_p, n_1 = rmax * DV, (rmax // GROUP) * WORLD * HV
        self._off_p, self._off_1 = 0, NBUF * n_p
        total = NBUF * (n_p + n_1)
        self._handle = McastGPUBuffer(total * 16, WORLD, self.rank16, self.device.index, True,
                                      process_group=twin.group16(), pybind11_abi=torch_pybind11_abi())
        words = total * 4
        self._base = [self._handle.get_uc_buffer(p, (words,), torch.int32, 0).data_ptr() for p in range(WORLD)]
        mine = self._handle.get_uc_buffer(self.rank16, (words,), torch.int32, 0)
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
            self.in1 = torch.tensor([self._base[p] + self._off_1 * 16 for p in range(WORLD)], dtype=torch.int64,
                                    device=self.device)
            torch.cuda.synchronize(self.device)
        twin.barrier("ep16_workspace")
        self.peer16 = twin.peer16
        #: (routing weights [2R, 8] FP32, row masks [2R], rows R) of the expert call whose finalize comes next.
        self.pending = None
        self.calls = 0

    def takes(self, rows: int) -> bool:
        return rows % GROUP == 0 and 0 < rows <= self.max_rows

    def dispatch(self, x: Fp4QuantizedTensor, ids: torch.Tensor, weights: torch.Tensor):
        """Both groups' 2R rows (this instance's at rows [instance * R, ...)): (x2, ids2, weights2)."""
        rows = x.fp4_tensor.shape[0]
        fp4 = x.fp4_tensor.view(torch.uint8).reshape(rows, HIDDEN // 2)
        sf = x.scaling_factor.view(torch.uint8).reshape(rows, HIDDEN // 16)
        if not (fp4.is_contiguous() and sf.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()):
            raise ValueError("tep8x2_ep16 dispatch: contiguous expert inputs expected")
        fp4_2 = torch.empty((2 * rows, HIDDEN // 2), dtype=torch.uint8, device=fp4.device)
        sf_2 = torch.empty((2 * rows, HIDDEN // 16), dtype=torch.uint8, device=fp4.device)
        ids_2 = torch.empty((2 * rows, TOP_K), dtype=torch.int32, device=fp4.device)
        w_2 = torch.empty((2 * rows, TOP_K), dtype=torch.float32, device=fp4.device)
        self.ext.disp16(fp4, sf, ids, weights, self._base[self.peer16] + self._off_p * 16,
                        self._base[self.rank16] + self._off_p * 16, self.stride_p, fp4_2, sf_2, ids_2, w_2, rows,
                        self.instance, self.ctrl_d, self.err, 128, int(self.pdl))
        x2 = Fp4QuantizedTensor(fp4_2.view(x.fp4_tensor.dtype), sf_2.view(x.scaling_factor.dtype).reshape(-1)
                                if x.scaling_factor.dim() == 1 else sf_2.view(x.scaling_factor.dtype),
                                is_sf_swizzled=False)
        return x2, ids_2, w_2

    def place(self, ids2: torch.Tensor, w2: torch.Tensor, tables=None, tile: int = 0):
        """This rank's slot ids in the stack's id space, the BF16 weights and the row masks of the 2R rows; with
        ``tile`` also the routing tables of the 64-expert window call for ``tile``-row tiles (``meta``: what
        ``fp4_block_scale_moe_prerouted`` reads, as ``ring_buddy_assign``'s META), else ``meta`` None.

        ``tables``: ``(owner, local)`` of the TABLE partition (see ``Partition.TABLE``), else None."""
        rows2 = ids2.shape[0]
        local = torch.empty_like(ids2)
        wbf16 = torch.empty(ids2.shape, dtype=torch.bfloat16, device=ids2.device)
        mask = torch.empty(rows2, dtype=torch.int32, device=ids2.device)
        meta = None
        mptr = [0] * 6
        if tile:
            from .ring_buddy_assign import META_FIELDS, meta_sizes

            if rows2 > PLACE_TABLE_MAX_ROWS:
                raise ValueError(f"tep8x2_ep16: routing tables for {rows2} rows (the placement keeps <= "
                                 f"{PLACE_TABLE_MAX_ROWS})")
            sizes = meta_sizes(rows2, 64, tile)
            meta = {name: torch.empty(sizes[name], dtype=torch.int32, device=ids2.device) for name in META_FIELDS}
            mptr = [meta[name].data_ptr() for name in META_FIELDS]
            meta["e2p"] = meta["e2p"].view(rows2, TOP_K)
            meta["rows"], meta["tile"] = rows2, int(tile)
        owner_ptr = local_ptr = 0
        if tables is not None:
            owner, local_tab = tables
            if owner.dtype != torch.int32 or local_tab.dtype != torch.int32 or owner.numel() != EXPERTS \
                    or local_tab.numel() != EXPERTS:
                raise ValueError("tep8x2_ep16 table partition: two int32 tensors of 256 entries expected")
            owner_ptr, local_ptr = owner.data_ptr(), local_tab.data_ptr()
        self.ext.place16(ids2, w2, rows2, self.tp_rank, self.instance, int(self.part is Partition.RING), local, wbf16,
                         mask, int(self.pdl), owner_ptr, local_ptr, int(tile), *mptr)
        return local, wbf16, mask, meta

    def finalize(self, gemm2_output: torch.Tensor, indices: torch.Tensor, w2: torch.Tensor, norm_weight, eps: float,
                 mask: torch.Tensor, rows: int) -> torch.Tensor:
        """This group's R finalized rows (BF16), on every rank of the group."""
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=gemm2_output.device)
        nrows = gemm2_output.shape[0]
        stride_v = (gemm2_output.stride(0) if nrows > 1 else HIDDEN) // 8
        gemm = gemm2_output if nrows > 0 else torch.zeros((1, HIDDEN), dtype=torch.bfloat16,
                                                          device=gemm2_output.device)
        self.ext.fin16(gemm, stride_v, nrows, indices.reshape(-1), w2.reshape(-1), norm_weight, mask, self.in1,
                       self.stride_1, self._base[self.rank16] + self._off_1 * 16, self._gmc.data_ptr(),
                       self._gmine.data_ptr(), self.stride_2, out, rows, self.rank16, float(eps), self.ctrl_f,
                       self.err, self.fin_grid, int(self.pdl))
        self.calls += 1
        return out

    def error(self) -> int:
        """Nonzero once an exchange timed out (the other instance stopped exchanging)."""
        return int(self.err.item())


class Ep16FinalizeWorkspace:
    """The layers' ``_finalize_ar_workspace`` under tep8x2_ep16: the call right after an EP16 expert call finalizes on
    the 16-rank exchange (``TwinEp16Workspace.finalize``); every other call goes to the workspace it wraps."""

    def __init__(self, wrapped, ep16: TwinEp16Workspace) -> None:
        self.wrapped = wrapped
        self.ep16 = ep16
        self._wrapped_chunked = getattr(wrapped, "finalize_chunked", None) is not None

    @property
    def finalize_chunked(self):
        """What the built-in MoE forward calls for 129..``_finalize_ar_max_tokens`` tokens: the wrapped workspace's
        (EP16 calls go to the exchange), or -- when the wrapped workspace has none (no finalize_two_shot) -- the exchange
        right after an EP16 expert call and None otherwise, so every other such call keeps the unfused finalize it
        took without tep8x2_ep16 (a context step in warmup, a BF16 layer, a step outside the band)."""
        if self._wrapped_chunked:
            return self._chunked
        return self._ep16_only if self.ep16.pending is not None else None

    def __getattr__(self, name):  # the wrapped workspace's other state (active flags, max tokens, ...)
        return getattr(self.wrapped, name)

    def _take(self, num_tokens: int):
        pending = self.ep16.pending
        if pending is None:
            return None
        self.ep16.pending = None
        if pending[3] != num_tokens:
            raise RuntimeError(f"tep8x2_ep16: the finalize of {num_tokens} tokens follows an expert call of "
                               f"{pending[3]}")
        return pending

    def finalize(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        pending = self._take(num_tokens)
        if pending is None:
            return self.wrapped.finalize(gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens)
        w2, mask, _, rows = pending
        return self.ep16.finalize(gemm2_output, indices, w2, norm_weight, eps, mask, rows)

    def _chunked(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        pending = self._take(num_tokens)
        if pending is None:
            return self.wrapped.finalize_chunked(gemm2_output, indices, routing_weights, norm_weight, eps,
                                                 num_tokens)
        w2, mask, _, rows = pending
        return self.ep16.finalize(gemm2_output, indices, w2, norm_weight, eps, mask, rows)

    def _ep16_only(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        pending = self._take(num_tokens)
        if pending is None:
            raise RuntimeError("tep8x2_ep16: a chunked finalize without an EP16 expert call before it")
        w2, mask, _, rows = pending
        return self.ep16.finalize(gemm2_output, indices, w2, norm_weight, eps, mask, rows)


def log_once(layers: int, part: Partition, band: Tuple[int, int], ws: TwinEp16Workspace) -> None:
    if ws.rank16 == 0:
        logger.info(f"[musespark_open] tep8x2_ep16: {layers} NVFP4 MoE layers run their lockstep decode steps of "
                    f"{band[0]}..{band[1]} rows over 16 ranks ({part.value} placement, finalize grid "
                    f"{ws.fin_grid}, PDL {'on' if ws.pdl else 'off'})")
