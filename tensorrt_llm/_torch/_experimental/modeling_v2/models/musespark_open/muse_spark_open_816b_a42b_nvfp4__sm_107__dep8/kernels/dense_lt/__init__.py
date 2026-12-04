# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dense_lt`` (ctx lever): the context step's BF16 dense projections on cuBLASLt's 256x256 tile.

Why. The checkpoint keeps qkv+gate (18432 x 8192), o_proj (8192 x 8192) and the MoE pooler / unpooler (4096 x 8192,
8192 x 4096) in BF16. A context step computes them through ``F.linear``, whose cuBLAS heuristic picks the 128x256 tile
of the nvjet family. On GB300 these GEMMs run at the 1.4 kW power cap: with all four GPUs of a node busy the SM clock
sits near 1.35-1.4 GHz during them, so their time is set by joules per GEMM, not by the tensor cores' rate. The 256x256
tile of the same family reads fewer operand bytes per FLOP (shared memory and L2), so it does the same work for fewer
joules and the clock the GPU holds goes up.

Measured (``opt/sol/tools/denselt_bench.py``, GB300, all four GPUs of a node at the cap, ABBA x 2):
qkv+gate / o_proj / pooler / unpooler at 8,192 rows (one ctx rank's full chunk; the unpooler on F.linear in both arms)
2.78-2.92 -> 2.74-2.85 ms a set (-1.5 .. -2.2 %), -1.7 .. -2.2 % joules, clock +110-130 MHz; with one 8,192-row
context FMHA call (the served MI kernel, 109 k-key prefix) per five sets -0.6 .. -1.1 % per iteration.

Bitwise. Every algo of the family computes each output with the same K order and no split-K, so the result is the
built-in path's bit for bit: the same benchmark compared every policy shape at rows 2,048 .. 16,384 (and the odd counts
2,047 / 3,000 / 7,001 / 8,191) on four GPUs, all equal. In the server the first call of each shape on each rank is also
computed by the built-in method and compared; a shape that differs runs the built-in method from then on.

``DenseLtMethod`` is the built-in ``UnquantizedLinearMethod`` whose ``apply`` takes a call of a policy shape at or above
its row threshold, outside any CUDA-graph capture, to ``cublasLtMatmul`` with the 256x256 algo (the first one the
heuristic lists for the shape at 16,384 rows). Every other call runs the built-in method. The library is the cuBLASLt
this process already loaded (the one ``F.linear`` uses). Rank-local; nothing is exchanged.
"""

from __future__ import annotations

import ctypes
import glob
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
from tensorrt_llm.logger import logger

from ...dispatch import TAG

#: ``(N, K) -> fewest rows`` (``N x K`` the weight): qkv+gate and the pooler from 2,048 rows, o_proj from 8,192; the
#: unpooler (8192 x 4096) stays on F.linear (no consistent joule gain on its shape at the cap).
#: ``TRTLLM_DENSE_LT_POLICY`` (``NxK:rows,...``) overrides it.
DEFAULT_POLICY = "18432x8192:2048,4096x8192:2048,8192x8192:8192"
POLICY_ENV = "TRTLLM_DENSE_LT_POLICY"
#: The GPUs the policy was measured on (GB300).
MEASURED_SM = (103,)
#: cuBLASLt's tile id of the 256x256 tile (``CUBLASLT_MATMUL_TILE_256x256``).
TILE_256X256 = 513
WORKSPACE_BYTES = 32 << 20
#: Seconds between a rank's call-count lines.
LOG_EVERY_S = 60.0


def parse_policy(text: str) -> Dict[Tuple[int, int], int]:
    """``"NxK:rows,..."`` -> ``{(N, K): rows}``."""
    out: Dict[Tuple[int, int], int] = {}
    for item in (x.strip() for x in text.split(",")):
        if not item:
            continue
        nk, rows = item.split(":")
        n, k = nk.lower().split("x")
        out[(int(n), int(k))] = int(rows)
    return out


def policy_from_env(environ=None) -> Dict[Tuple[int, int], int]:
    env = os.environ if environ is None else environ
    return parse_policy(env.get(POLICY_ENV, "") or DEFAULT_POLICY)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heuristic(ctypes.Structure):
    _fields_ = [("algo", _Algo), ("workspaceSize", ctypes.c_size_t), ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float), ("reserved", ctypes.c_int * 4)]


_VP = ctypes.c_void_p
# cuBLASLt enums: CUBLAS_COMPUTE_32F, CUDA_R_32F (scale type); CUBLASLT_MATMUL_DESC_TRANSA / TRANSB; CUDA_R_16BF;
# CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES; CUBLASLT_ALGO_CONFIG_TILE_ID.
_COMPUTE_32F, _R_32F, _TRANSA, _TRANSB, _R_16BF, _PREF_WS, _CFG_TILE = 68, 0, 3, 4, 14, 1, 1


def loaded_cublaslt_paths() -> List[str]:
    """cuBLASLt libraries already mapped into this process (the built-in GEMMs' own), then the usual places."""
    paths: List[str] = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                parts = line.split()
                if len(parts) >= 6 and "libcublasLt.so" in os.path.basename(parts[-1]) and parts[-1] not in paths:
                    paths.append(parts[-1])
    except OSError:
        pass
    return paths + sorted(glob.glob("/usr/local/cuda/lib64/libcublasLt.so*"))


class CublasLt:
    """One cuBLASLt handle; per ``(N, K)`` the 256x256 algo, per ``(M, N, K)`` its checked descriptors."""

    def __init__(self) -> None:
        self.lib, self.path = None, ""
        for path in loaded_cublaslt_paths() + ["libcublasLt.so"]:
            try:
                self.lib, self.path = ctypes.CDLL(path), path
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError(f"{TAG} dep8 dense_lt: no libcublasLt")
        self.handle = _VP()
        self._check(self.lib.cublasLtCreate(ctypes.byref(self.handle)), "cublasLtCreate")
        self.workspace: Dict[int, torch.Tensor] = {}
        self.plans: Dict[Tuple[int, int, int], Optional[tuple]] = {}
        self.algos: Dict[Tuple[int, int], Optional[_Algo]] = {}
        self.one, self.zero = ctypes.c_float(1.0), ctypes.c_float(0.0)

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{TAG} dep8 dense_lt: {what} returned {rc}")

    def reserve(self, device: torch.device) -> None:
        """The workspace of ``device``, allocated once (at install, before the KV cache takes the memory)."""
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index not in self.workspace:
            self.workspace[index] = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)

    def _layouts(self, m: int, n: int, k: int):
        """``y[m, n] = x[m, k] @ w[n, k]^T`` in cuBLASLt's column-major terms: C(n, m) = A(k, n)^T B(k, m)."""
        lib = self.lib
        desc = _VP()
        self._check(lib.cublasLtMatmulDescCreate(ctypes.byref(desc), _COMPUTE_32F, _R_32F), "MatmulDescCreate")
        ta, tb = ctypes.c_int32(1), ctypes.c_int32(0)
        self._check(lib.cublasLtMatmulDescSetAttribute(desc, _TRANSA, ctypes.byref(ta), 4), "TRANSA")
        self._check(lib.cublasLtMatmulDescSetAttribute(desc, _TRANSB, ctypes.byref(tb), 4), "TRANSB")
        a, b, c = _VP(), _VP(), _VP()
        u64, i64 = ctypes.c_uint64, ctypes.c_int64
        self._check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(a), _R_16BF, u64(k), u64(n), i64(k)), "layout A")
        self._check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(b), _R_16BF, u64(k), u64(m), i64(k)), "layout B")
        self._check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(c), _R_16BF, u64(n), u64(m), i64(n)), "layout C")
        return desc, a, b, c

    def _tile(self, algo: _Algo) -> Optional[int]:
        buf, written = ctypes.c_uint64(0), ctypes.c_size_t(0)
        if self.lib.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), _CFG_TILE, ctypes.byref(buf),
                                                          ctypes.c_size_t(4), ctypes.byref(written)) != 0:
            return None
        return int(buf.value) & 0xFFFFFFFF

    def algo(self, n: int, k: int) -> Optional[_Algo]:
        """The 256x256 algo for ``(n, k)`` from the heuristic list at 16,384 rows, or None."""
        if (n, k) in self.algos:
            return self.algos[(n, k)]
        desc, a, b, c = self._layouts(16384, n, k)
        pref = _VP()
        self._check(self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "PreferenceCreate")
        ws = ctypes.c_uint64(WORKSPACE_BYTES)
        self._check(self.lib.cublasLtMatmulPreferenceSetAttribute(pref, _PREF_WS, ctypes.byref(ws), 8), "pref ws")
        results, count = (_Heuristic * 16)(), ctypes.c_int()
        self._check(self.lib.cublasLtMatmulAlgoGetHeuristic(self.handle, desc, a, b, c, c, pref, 16, results,
                                                            ctypes.byref(count)), "AlgoGetHeuristic")
        chosen = None
        for i in range(count.value):
            if results[i].state == 0 and self._tile(results[i].algo) == TILE_256X256:
                chosen = _Algo()
                ctypes.memmove(ctypes.byref(chosen), ctypes.byref(results[i].algo), ctypes.sizeof(_Algo))
                break
        self.algos[(n, k)] = chosen
        logger.info(f"{TAG} dep8 dense_lt: ({n}, {k}) 256x256 algo {'found' if chosen is not None else 'NOT found'} "
                    f"among {count.value} heuristics ({self.path})")
        return chosen

    def plan(self, m: int, n: int, k: int) -> Optional[tuple]:
        key = (m, n, k)
        if key not in self.plans:
            algo, out = self.algo(n, k), None
            if algo is not None:
                desc, a, b, c = self._layouts(m, n, k)
                res = _Heuristic()
                rc = self.lib.cublasLtMatmulAlgoCheck(self.handle, desc, a, b, c, c, ctypes.byref(algo),
                                                      ctypes.byref(res))
                if rc == 0 and res.state == 0 and res.workspaceSize <= WORKSPACE_BYTES:
                    out = (desc, a, b, c, algo, int(res.workspaceSize))
            self.plans[key] = out
        return self.plans[key]

    def gemm(self, x2: torch.Tensor, w: torch.Tensor, plan: tuple) -> torch.Tensor:
        desc, a, b, c, algo, ws_bytes = plan
        dev = x2.device
        self.reserve(dev)
        ws = self.workspace[dev.index if dev.index is not None else torch.cuda.current_device()]
        y = torch.empty(x2.shape[0], w.shape[0], dtype=torch.bfloat16, device=dev)
        rc = self.lib.cublasLtMatmul(self.handle, desc, ctypes.byref(self.one), _VP(w.data_ptr()), a,
                                     _VP(x2.data_ptr()), b, ctypes.byref(self.zero), _VP(y.data_ptr()), c,
                                     _VP(y.data_ptr()), c, ctypes.byref(algo), _VP(ws.data_ptr()),
                                     ctypes.c_size_t(ws_bytes), _VP(torch.cuda.current_stream(dev).cuda_stream))
        self._check(rc, "cublasLtMatmul")
        return y


_LT: Optional[CublasLt] = None
_LOCK = threading.Lock()


def cublaslt() -> CublasLt:
    global _LT
    with _LOCK:
        if _LT is None:
            _LT = CublasLt()
    return _LT


class DenseLtMethod(UnquantizedLinearMethod):
    """The built-in unquantized method with the policy shapes on the 256x256 algo (re-classed per instance)."""

    #: ``(N, K) -> fewest rows`` (set by the installer, shared by the re-classed instances).
    policy: Dict[Tuple[int, int], int] = {}
    #: Shapes whose first call matched the built-in result, and those that did not (they run the built-in method).
    checked: set = set()
    refused: set = set()
    calls = 0
    _last_log = 0.0

    def apply(self, module, input, bias):
        w = module.weight
        rows_min = DenseLtMethod.policy.get(tuple(w.shape)) if w.dim() == 2 else None
        if (rows_min is None or bias is not None or input.dtype != torch.bfloat16 or w.dtype != torch.bfloat16
                or not input.is_cuda or input.shape[-1] != w.shape[1] or not w.is_contiguous()
                or torch.cuda.is_current_stream_capturing()):
            return super().apply(module, input, bias)
        n, k = w.shape
        m = input.numel() // k
        if m < rows_min or (n, k) in DenseLtMethod.refused:
            return super().apply(module, input, bias)
        lt = cublaslt()
        plan = lt.plan(m, n, k)
        if plan is None:
            return super().apply(module, input, bias)
        x2 = input.reshape(m, k)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        y = lt.gemm(x2, w, plan)
        if (n, k) not in DenseLtMethod.checked:
            ref = super().apply(module, input, bias).reshape(m, n)
            same = bool(torch.equal(y.view(torch.int16), ref.view(torch.int16)))
            DenseLtMethod.checked.add((n, k))
            logger.info(f"{TAG} dep8 dense_lt: first call ({m}, {n}, {k}): bitwise vs the built-in method "
                        f"{'OK' if same else 'MISMATCH (this shape runs the built-in method from now on)'}")
            if not same:
                DenseLtMethod.refused.add((n, k))
                return ref.reshape(*input.shape[:-1], n)
        DenseLtMethod.calls += 1
        now = time.monotonic()
        if now - DenseLtMethod._last_log >= LOG_EVERY_S:
            DenseLtMethod._last_log = now
            logger.info(f"{TAG} dep8 dense_lt: {DenseLtMethod.calls} calls on the 256x256 tile so far "
                        f"(shapes checked {sorted(DenseLtMethod.checked)}, refused {sorted(DenseLtMethod.refused)})")
        return y.reshape(*input.shape[:-1], n)


def sites(text_model, policy: Dict[Tuple[int, int], int]) -> List[Tuple[str, object]]:
    """The built-in BF16 ``Linear`` modules of ``text_model`` whose ``(N, K)`` the policy names and whose method is
    the built-in ``UnquantizedLinearMethod`` (construction facts: the module's out / in features and dtype)."""
    from tensorrt_llm._torch.modules.linear import Linear

    found = []
    for name, module in text_model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(module, Linear) or type(method) is not UnquantizedLinearMethod:
            continue
        if getattr(module, "bias", None) is not None or getattr(module, "use_custom_cublas_mm", False) \
                or getattr(module, "use_cute_dsl_bf16_gemm", False):
            continue
        shape = (int(getattr(module, "out_features", -1)), int(getattr(module, "in_features", -1)))
        dtype = getattr(module, "dtype", None)
        if shape in policy and (dtype is None or dtype == torch.bfloat16):
            found.append((name, module))
    return found


def install(text_model, sm: int, environ=None) -> Tuple[int, List[Tuple[int, int]]]:
    """Re-class the policy projections' methods; returns (how many modules, their shapes).

    Raises:
        ValueError: off the measured GPUs, or when no module matches the policy.
    """
    if sm not in MEASURED_SM:
        raise ValueError(f"{TAG} dep8 ctx lever dense_lt: measured on sm{MEASURED_SM}, this GPU is sm{sm}")
    policy = policy_from_env(environ)
    found = sites(text_model, policy)
    if not found:
        raise ValueError(f"{TAG} dep8 ctx lever dense_lt: no built-in BF16 Linear of the policy shapes {sorted(policy)}")
    DenseLtMethod.policy = policy
    # F.linear's cuBLASLt is loaded lazily: one tiny BF16 GEMM maps it into the process before the handle is made.
    probe = torch.zeros(8, 8, dtype=torch.bfloat16, device="cuda")
    torch.nn.functional.linear(probe, probe)
    lt = cublaslt()
    lt.reserve(torch.device("cuda", torch.cuda.current_device()))
    for _, module in found:
        module.quant_method.__class__ = DenseLtMethod
    shapes = sorted({(int(m.out_features), int(m.in_features)) for _, m in found})
    for n, k in shapes:
        if lt.algo(n, k) is None:
            raise ValueError(f"{TAG} dep8 ctx lever dense_lt: no 256x256 algo for ({n}, {k}) in {lt.path}")
    return len(found), shapes
