# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vocab-parallel head's CUDA library (``lm_head_vp.cu``): JIT build, C ABI binding, agreed load.

Built with ``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's
extension build root (``TORCH_EXTENSIONS_DIR``); the library name carries a digest of the
source and the flags, so a changed source never loads a stale build. The C ABI is bound
with ``ctypes`` and checked against the library's own report (ABI version, argument struct
sizes). ``load_agreed`` loads it on every rank of the TP group and agrees on the outcome,
so a rank whose build fails does not leave its peers waiting in the head's first exchange.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Any, Optional

import torch

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
SOURCES = ("lm_head_vp.cu",)
LIBRARY_NAME = "musespark_open_dep8_lm_head_vp"
#: nvcc flags (the campaign overlay's build, without the static runtime: torch's loader links
#: the shared one). The arch flag is added per device (``arch_target``).
NVCC_FLAGS = ("-O3", "-std=c++17", "-lineinfo")
ABI = 2

_LOCK = threading.Lock()
_LOADED: Optional[SimpleNamespace] = None


def arch_target() -> str:
    capability = torch.cuda.get_device_capability()
    if capability == (10, 7):
        return "107a"
    raise RuntimeError(
        f"the dep8 vocab-parallel head is built for sm_107a, not sm_{capability[0]}{capability[1]}"
    )


@functools.lru_cache(maxsize=None)
def source_digest() -> str:
    """12 hex digits of SHA-256 over the sources and ``NVCC_FLAGS``."""
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    digest.update("\0".join(NVCC_FLAGS).encode())
    return digest.hexdigest()[:12]


def build(verbose: bool = False) -> str:
    """Compile (if needed) under torch's extension build root; the library's path."""
    from torch.utils.cpp_extension import load

    target = arch_target()
    name = f"{LIBRARY_NAME}_sm{target}_{source_digest()}"
    path = load(
        name=name,
        sources=[str(SOURCE_DIR / s) for s in SOURCES],
        extra_cuda_cflags=list(NVCC_FLAGS) + [f"-gencode=arch=compute_{target},code=sm_{target}"],
        is_python_module=False,
        verbose=verbose,
    )
    return str(path) if path else name


def _bind(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class GatherArgs(ctypes.Structure):
        _fields_ = [("hidden", c_vp), ("hidden_ld", c_i64), ("seq_lens", c_vp), ("idx", c_vp),
                    ("row_off", c_i64), ("mode", c_i), ("rows", c_i), ("S", c_i), ("H", c_i),
                    ("ws0", c_vp), ("ws_stride", c_i64), ("x_off", c_i64), ("tp", c_i), ("me", c_i),
                    ("nchunk", c_i), ("pad", c_i), ("timeout", c_i64)]

    class PullArgs(ctypes.Structure):
        _fields_ = [("ws0", c_vp), ("ws_stride", c_i64), ("y_off", c_i64), ("out", c_vp),
                    ("out_ld", c_i64), ("lut", c_vp), ("S", c_i), ("Vs", c_i), ("tp", c_i), ("me", c_i),
                    ("rows", c_i), ("out_mode", c_i), ("sig_fence", c_i), ("ctas_per_src", c_i),
                    ("timeout", c_i64)]

    class PushArgs(ctypes.Structure):
        _fields_ = [("ws0", c_vp), ("ws_stride", c_i64), ("y_off", c_i64), ("z_off", c_i64),
                    ("out", c_vp), ("out_ld", c_i64), ("lut", c_vp), ("S", c_i), ("Vs", c_i),
                    ("tp", c_i), ("me", c_i), ("rows", c_i), ("out_mode", c_i), ("nchunk", c_i),
                    ("pad", c_i), ("timeout", c_i64)]

    lib = ctypes.CDLL(path)
    lib.dep8_lmvp_abi.restype = c_i
    lib.dep8_lmvp_layout.restype = c_i
    lib.dep8_lmvp_layout.argtypes = [ctypes.POINTER(c_i64), c_i]
    for fn, args in (("dep8_lmvp_gather", GatherArgs), ("dep8_lmvp_pull", PullArgs),
                     ("dep8_lmvp_push", PushArgs)):
        f = getattr(lib, fn)
        f.restype = c_i
        f.argtypes = [ctypes.POINTER(args), c_vp]
    if lib.dep8_lmvp_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_lmvp_abi()}, expected {ABI}")
    lay = (c_i64 * 7)()
    lib.dep8_lmvp_layout(lay, 7)
    sizes = (ctypes.sizeof(GatherArgs), ctypes.sizeof(PullArgs), ctypes.sizeof(PushArgs))
    if (lay[0], lay[1], lay[6]) != sizes:
        raise RuntimeError(f"{path}: argument struct sizes {list(lay)} do not match {sizes}")
    return SimpleNamespace(
        path=path, lib=lib, GatherArgs=GatherArgs, PullArgs=PullArgs, PushArgs=PushArgs,
        header=int(lay[2]), max_tp=int(lay[3]), max_chunks=int(lay[4]),
        max_rows_per_chunk=int(lay[5]),
    )


def library() -> SimpleNamespace:
    """Build, load and bind the library once per process."""
    global _LOADED
    with _LOCK:
        if _LOADED is None:
            _LOADED = _bind(build())
        return _LOADED


def load_agreed(mapping: Any) -> SimpleNamespace:
    """``library`` on every rank of ``mapping``'s TP group, then an agreement (collective)."""
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _mnnvl_workspace_all_succeeded,
    )

    comm = _get_mnnvl_workspace_comm(mapping)
    error: Optional[BaseException] = None
    lib = None
    try:
        lib = library()
    except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
        error = exc
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError(
            "[musespark_open] dep8 vocab_parallel_head: the head library failed to load on at least "
            f"one rank{f' (this rank: {error!r})' if error is not None else ''}"
        ) from error
    return lib
