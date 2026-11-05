# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The owned context FMHA's CUDA library: JIT build, C ABI binding.

``dep8_fuse_fmha.cu`` (the translation unit: the served knob settings and the C ABI) + ``fuse_fmha.cuh``
(the kernel) beside this file are built with ``torch.utils.cpp_extension.load(..., is_python_module=False)``
under torch's extension build root (``TORCH_EXTENSIONS_DIR``), once per MMA K: ``mma_k=64`` adds
``-DK64ID=0x20000000u`` (the sm_107a FP8 MMA with K = 64 per instruction, instruction-descriptor bit 29)
and the register split of ``K64_DEFINES``, ``mma_k=32`` builds the K = 32 instructions every earlier owned FMHA used. The nvcc flags are those of the
lab builds that measured the kernel (``NVCC_FLAGS``; its register allocation, and so its speed, depends on
them). The library name carries a digest of the sources, the flags and the MMA K, so a changed source never
loads a stale build. The C ABI is bound with ``ctypes`` and checked against the library's own report (ABI
version); the kernel's compiled resources are read back and must be the measured build's
(``check_kernel``: ``KERNEL_REGISTERS`` / ``KERNEL_LOCAL_BYTES`` per MMA K).
"""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import torch

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
#: The translation unit first, then every file it includes.
SOURCES: Tuple[str, ...] = ("dep8_fuse_fmha.cu", "fuse_fmha.cuh")
#: nvcc flags of the lab builds that measured the kernel; the arch flag is added per device (``arch_target``).
NVCC_FLAGS: Tuple[str, ...] = ("-O3", "-std=c++17", "-lineinfo", "-Xptxas=-v")
#: Host compiler flags.
CFLAGS: Tuple[str, ...] = ("-O2", "-std=c++17")
#: The instruction-descriptor bit of the K = 64 FP8 MMA.
K64_DEFINE = "-DK64ID=0x20000000u"
#: The K = 64 build's flags: the MMA and the register split of p5/B3_fmha_ring (``setmaxnreg``: the two softmax
#: warpgroups get 224 registers, warpgroup 2 = PV / QK / producer keeps 56; bitwise equal to the build without it,
#: isolated rate +5.3 %, in the lab prefill step -7.4 ms). The K = 32 build has neither.
K64_DEFINES: Tuple[str, ...] = (K64_DEFINE, "-DREGBAL=1", "-DREGHI=224", "-DREGLO=56")
#: ABI version the bindings below are written for (``kAbi`` in the translation unit).
ABI = 1
LIBRARY_NAME = "musespark_open_dep8_fuse_fmha"
#: The measured kernel's compiled resources per MMA K. K = 32: 161 registers (the 384-thread, one-CTA-per-SM
#: bound leaves 170; 159 before the key-tile order KORD 2), no local memory. K = 64 (REGBAL): 168 registers at
#: launch (setmaxnreg needs 168 x 384 = 56 x 128 + 2 x 224 x 128) and 24 B of local memory (spill at the 56 / 224
#: register limits; the S6d REGBAL task rbdev's reading of this build, V/jobs/s6drb; the research build, REV 1, had 40).
KERNEL_REGISTERS: Dict[int, int] = {32: 161, 64: 168}
KERNEL_LOCAL_BYTES: Dict[int, int] = {32: 0, 64: 24}
#: Dynamic shared memory of the served configuration: 4 Q tiles of 8 KiB, 6 K/V stages of 16 KiB, 1 KiB align.
KERNEL_DYNAMIC_SMEM = 132096
MMA_KS = (32, 64)

_LOCK = threading.Lock()
_LOADED: Dict[int, SimpleNamespace] = {}


def arch_target() -> str:
    capability = torch.cuda.get_device_capability()
    if capability == (10, 7):
        return "107a"
    raise RuntimeError(
        f"the dep8 owned context FMHA is built for sm_107a, not sm_{capability[0]}{capability[1]}"
    )


def _flags(mma_k: int) -> Tuple[str, ...]:
    if mma_k not in MMA_KS:
        raise ValueError(f"the owned context FMHA is built with MMA K 32 or 64, not {mma_k}")
    return NVCC_FLAGS + (K64_DEFINES if mma_k == 64 else ())


def source_digest(mma_k: int) -> str:
    """12 hex digits of SHA-256 over the sources and the flags of the ``mma_k`` build."""
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    digest.update("\0".join(_flags(mma_k) + CFLAGS).encode())
    return digest.hexdigest()[:12]


def build(mma_k: int, verbose: bool = False) -> str:
    """Compile the ``mma_k`` library (if needed) under torch's extension build root; its path."""
    from torch.utils.cpp_extension import load

    target = arch_target()
    name = f"{LIBRARY_NAME}_k{mma_k}_sm{target}_{source_digest(mma_k)}"
    path = load(
        name=name,
        sources=[str(SOURCE_DIR / SOURCES[0])],
        extra_cuda_cflags=list(_flags(mma_k)) + [f"-gencode=arch=compute_{target},code=sm_{target}"],
        extra_cflags=list(CFLAGS),
        extra_include_paths=[str(SOURCE_DIR)],
        is_python_module=False,
        verbose=verbose,
    )
    return str(path) if path else name


def _bind(path: str, mma_k: int) -> SimpleNamespace:
    c_vp, c_i, c_ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    lib = ctypes.CDLL(path)
    lib.dep8_fuse_abi.restype = c_i
    lib.dep8_fuse_last_error.restype = ctypes.c_char_p
    lib.dep8_fuse_kernel_info.restype = c_i
    lib.dep8_fuse_kernel_info.argtypes = [ctypes.POINTER(c_ll), c_i]
    lib.dep8_fuse_attn.restype = c_i
    lib.dep8_fuse_attn.argtypes = [
        c_vp, c_i, c_vp, c_ll, c_vp, c_i, c_vp, c_vp, c_i, c_vp, c_vp, c_vp, c_i, c_vp, c_i, c_vp,
    ]
    lib.dep8_fuse_fold_q.restype = c_i
    lib.dep8_fuse_fold_q.argtypes = [c_vp, c_ll, c_vp, c_i, c_vp, c_vp, c_vp]
    if lib.dep8_fuse_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_fuse_abi()}, expected {ABI}")

    def error() -> str:
        return (lib.dep8_fuse_last_error() or b"").decode(errors="replace")

    def kernel_info() -> Tuple[int, ...]:
        """(registers, local bytes, static smem, dynamic smem, max threads, MMA K, SMs) of the kernel
        on the current device."""
        out = (c_ll * 7)()
        if lib.dep8_fuse_kernel_info(out, 7):
            raise RuntimeError(f"dep8 fuse kernel_info: {error()}")
        return tuple(int(v) for v in out)

    built_k = kernel_info()[5]
    if built_k != mma_k:
        raise RuntimeError(f"{path}: built with MMA K {built_k}, loaded as {mma_k}")
    return SimpleNamespace(path=path, lib=lib, error=error, kernel_info=kernel_info, mma_k=mma_k)


def library(mma_k: int) -> SimpleNamespace:
    """Build, load and bind the ``mma_k`` library once per process."""
    with _LOCK:
        loaded = _LOADED.get(mma_k)
        if loaded is None:
            loaded = _bind(build(mma_k), mma_k)
            loaded.digest = source_digest(mma_k)
            _LOADED[mma_k] = loaded
        return loaded


def check_kernel(lib: SimpleNamespace) -> Optional[str]:
    """Why the loaded kernel is not the measured build (registers, local memory, dynamic shared
    memory), or None."""
    regs, local, _, dyn, *_ = lib.kernel_info()
    want_regs, want_local = KERNEL_REGISTERS[lib.mma_k], KERNEL_LOCAL_BYTES[lib.mma_k]
    if regs != want_regs or local != want_local or dyn != KERNEL_DYNAMIC_SMEM:
        return (
            f"the owned context FMHA (MMA K {lib.mma_k}) compiled to {regs} registers, {local} B of local "
            f"memory and {dyn} B of dynamic shared memory, the measured build to {want_regs}, "
            f"{want_local} and {KERNEL_DYNAMIC_SMEM}"
        )
    return None
