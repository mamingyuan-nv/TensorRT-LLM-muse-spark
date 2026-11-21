# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rejection path's target distribution, padding-row zeroing and NaN-guard sanitizer in one launch.

``TRTLLM_RS_FUSED_PROBS=1`` (default off). Replaces, in ``_sample_and_accept_draft_tokens_rejection``, the chain

    _zero_padding_rows(gen_logits, inplace=True)       _zero_masked_rows_kernel
    _compute_probs_from_logits(...)                     fusedSamplingKernel<float, BLOCK, false, true>
    rs_guard.sanitize_target_probs(target_probs, ...)   _rs_sanitize_kernel

by ``rs_fused_probs.cu`` (see its header): the same logits rows zeroed, the same probabilities bit for bit, the
same row flags and rewritten rows. On the served sampling parameters (top_k 64 from the checkpoint's
generation_config, top_p 1) the probabilities skip two of the stock kernel's five row sweeps, and the sanitizer's
read of the whole [rows, vocab] FP32 tensor is gone (~175 MB per step at 29 requests).

Taken only where the stock op runs its single-CTA family (more than 32 rows, the op's own rule) on FP32 contiguous
logits with the fused sampler mode; anything else keeps the three launches. Built at the first eager call with the
library's own nvcc flags (``-O3``, no fast math: ``FAST_MATH`` is off in cpp/CMakeLists.txt) into a per-source,
per-SM cache directory, never inside a CUDA-graph capture.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

ENV = "TRTLLM_RS_FUSED_PROBS"
CACHE_ENV = "TRTLLM_RS_FUSED_CACHE"
#: The stock op's multi-CTA family takes calls of at most this many rows (fusedSamplingKernelsInternal.h).
SMALL_BATCH_SPLIT_MAX_ROWS = 32
_HERE = Path(__file__).resolve().parent
_SOURCES = ("rs_fused_probs.cu", "fusedSamplingKernelsCommon.cuh", "fusedSamplingKernels.h",
            "fusedSamplingKernelsInternal.h")
_LOCK = threading.Lock()
_LIB = None


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


#: nvcc flags of the build (part of the cache key): the library's -O3 Release flags, no fast math.
_NVCC_FLAGS = ("-O3", "-DNDEBUG", "-lineinfo", "-std=c++17", "--expt-extended-lambda", "--expt-relaxed-constexpr")


def _cache_dir(cc: Tuple[int, int]) -> Path:
    h = hashlib.sha256(" ".join(_NVCC_FLAGS).encode())
    for name in _SOURCES:
        h.update((_HERE / name).read_bytes())
    base = os.environ.get(CACHE_ENV) or os.path.join(os.path.expanduser("~"), ".cache", "tensorrt_llm", "rs_fused")
    return Path(base) / f"{h.hexdigest()[:16]}-sm{cc[0]}{cc[1]}"


def _nvcc() -> str:
    for cand in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if cand and os.path.exists(os.path.join(cand, "bin", "nvcc")):
            return os.path.join(cand, "bin", "nvcc")
    return "nvcc"


def _build(device: torch.device) -> ctypes.CDLL:
    cc = torch.cuda.get_device_capability(device)
    out_dir = _cache_dir(cc)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = out_dir / "librs_fused_probs.so"
    with open(out_dir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.exists():
            arch = f"{cc[0]}{cc[1]}a"
            tmp = out_dir / f"librs_fused_probs.so.{os.getpid()}.tmp"
            cmd = [_nvcc(), *_NVCC_FLAGS, f"-gencode=arch=compute_{arch},code=sm_{arch}", "-Xcompiler", "-fPIC", "-shared",
                   "-o", str(tmp), str(_HERE / "rs_fused_probs.cu")]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"rs_fused_probs: nvcc failed ({' '.join(cmd)}):\n{res.stderr[-4000:]}")
            os.replace(tmp, lib)
    so = ctypes.CDLL(str(lib))
    so.rs_fused_probs_launch.restype = ctypes.c_int
    so.rs_fused_probs_launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int32, ctypes.c_int32] + \
        [ctypes.c_void_p] * 3 + [ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    return so


def _lib(device: torch.device) -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("rs_fused_probs: first call inside a CUDA-graph capture (call prepare() first)")
                _LIB = _build(device)
    return _LIB


def prepare(device=None) -> None:
    """Build and load the kernel (eagerly, outside any capture)."""
    _lib(torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device()))


def usable(logits: torch.Tensor) -> bool:
    """Whether the fused launch takes these logits (host-side checks only: capture safe)."""
    return (enabled() and logits.is_cuda and logits.dtype == torch.float32 and logits.dim() == 2
            and logits.is_contiguous() and int(logits.shape[0]) > SMALL_BATCH_SPLIT_MAX_ROWS)


def fused_probs(logits: torch.Tensor,
                temperatures: torch.Tensor,
                top_ks: torch.Tensor,
                top_ps: torch.Tensor,
                min_ps: torch.Tensor,
                pad_rows: Optional[torch.Tensor],
                draft_tokens: Optional[torch.Tensor],
                sanitize: bool,
                stats: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(probs [rows, vocab] fp32, row_bad [rows] int8 or None)``; ``logits`` rows flagged in ``pad_rows`` (bool
    [rows] or None) are zeroed in place first. ``draft_tokens`` int32 [rows / (K + 1), K] (unit last stride) is
    needed when ``sanitize``. ``stats`` (int32 [2], diagnostic): += rows that took the top-k fast path, rows."""
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    dev = logits.device
    for t, dt in ((temperatures, torch.float32), (top_ks, torch.int32), (top_ps, torch.float32),
                  (min_ps, torch.float32)):
        assert t.is_cuda and t.dtype == dt and t.dim() == 1 and t.numel() >= rows and t.is_contiguous()
    probs = torch.empty_like(logits)
    row_bad = None
    draft_ptr, draft_stride, num_drafts = 0, 0, 0
    if sanitize:
        assert draft_tokens is not None and draft_tokens.dtype == torch.int32 and draft_tokens.dim() == 2
        assert draft_tokens.stride(-1) == 1 and draft_tokens.shape[1] >= 1
        num_drafts = int(draft_tokens.shape[1])
        assert rows % (num_drafts + 1) == 0 and rows // (num_drafts + 1) == int(draft_tokens.shape[0])
        row_bad = torch.empty(rows, dtype=torch.int8, device=dev)
        draft_ptr, draft_stride = draft_tokens.data_ptr(), int(draft_tokens.stride(0))
    pad_ptr = 0
    if pad_rows is not None:
        assert pad_rows.dtype == torch.bool and pad_rows.numel() == rows and pad_rows.is_contiguous()
        pad_ptr = pad_rows.data_ptr()
    rc = _lib(dev).rs_fused_probs_launch(
        logits.data_ptr(), temperatures.data_ptr(), top_ks.data_ptr(), top_ps.data_ptr(), min_ps.data_ptr(),
        probs.data_ptr(), rows, vocab, pad_ptr, row_bad.data_ptr() if row_bad is not None else 0, draft_ptr,
        draft_stride, num_drafts, stats.data_ptr() if stats is not None else 0,
        torch.cuda.current_stream(dev).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"rs_fused_probs: launch returned {rc}")
    return probs, row_bad
