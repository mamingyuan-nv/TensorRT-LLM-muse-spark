# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE all-to-all CUDA libraries of this target: JIT build, C ABI binding, agreed load.

One library per kernel family, each built from the ``.cu`` / ``.cuh`` sources beside this file:

* ``a2a_v2`` (``dep8_a2a_v2.cu`` + ``a2a_v2.cuh``): the one-kernel dispatch (LL rows, routing per
  CTA, fused sanitize) and the pull combine of decode-sized rounds, with their epoch resync;
* ``a2a_ctx`` (``dep8_ctx_a2a.cu`` + ``ctx_a2a.cuh``): the persistent-grid combine of the stock
  protocol's large rounds (its prepare: ``flag_val += 1``), on the stock flags and workspace words.

Each is built with ``torch.utils.cpp_extension.load(..., is_python_module=False)`` under torch's
extension build root (``TORCH_EXTENSIONS_DIR``); the library name carries a digest of its sources
and the flags, so a changed source never loads a stale build. The C ABI is bound with ``ctypes`` and
checked against the library's own report (ABI version, argument struct sizes). ``load_agreed``
loads one on every rank of the TP group and agrees on the outcome, so a rank whose build fails does
not leave its peers spinning in the first round of a protocol it cannot run.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import pathlib
import threading
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Tuple

import torch

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
#: nvcc flags (the campaign overlays' build, without the static runtime: torch's loader links the
#: shared one). The arch flag is added per device (``arch_target``).
NVCC_FLAGS = ("-O3", "-std=c++17", "-lineinfo")

_LOCK = threading.Lock()
_LOADED: Dict[str, SimpleNamespace] = {}


@dataclasses.dataclass(frozen=True)
class Spec:
    """One library: its name, its sources (the first is the translation unit), its ABI version and
    the binder that checks and describes its C ABI."""

    key: str
    library_name: str
    sources: Tuple[str, ...]
    abi: int
    bind: Callable[[str], SimpleNamespace]


def arch_target() -> str:
    capability = torch.cuda.get_device_capability()
    if capability == (10, 7):
        return "107a"
    raise RuntimeError(
        f"the dep8 all-to-all kernels are built for sm_107a, not sm_{capability[0]}{capability[1]}"
    )


def source_digest(spec: Spec) -> str:
    """12 hex digits of SHA-256 over the sources and ``NVCC_FLAGS``."""
    digest = hashlib.sha256()
    for name in spec.sources:
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_DIR / name).read_bytes())
    digest.update("\0".join(NVCC_FLAGS).encode())
    return digest.hexdigest()[:12]


def build(spec: Spec, verbose: bool = False) -> str:
    """Compile ``spec`` (if needed) under torch's extension build root; the library's path."""
    from torch.utils.cpp_extension import load

    target = arch_target()
    name = f"{spec.library_name}_sm{target}_{source_digest(spec)}"
    path = load(
        name=name,
        sources=[str(SOURCE_DIR / spec.sources[0])],
        extra_cuda_cflags=list(NVCC_FLAGS) + [f"-gencode=arch=compute_{target},code=sm_{target}"],
        extra_include_paths=[str(SOURCE_DIR)],
        is_python_module=False,
        verbose=verbose,
    )
    return str(path) if path else name


# --------------------------------------------------------------------------------------------------
# a2a_v2
# --------------------------------------------------------------------------------------------------


def _bind_a2a_v2(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class DispatchArgs(ctypes.Structure):
        _fields_ = [("experts", c_vp), ("src", c_vp * 4), ("bytes", c_i * 4), ("vec_begin", c_i * 5),
                    ("recv_off", c_i64 * 4), ("ws0", c_vp), ("ws_stride", c_i64), ("sy0", c_vp),
                    ("sy_stride", c_i64), ("off_topk_target", c_i64), ("off_topk_send", c_i64), ("np", c_i),
                    ("ep", c_i), ("me", c_i), ("L", c_i), ("rmax", c_i), ("ep_base", c_i), ("ep_rem", c_i),
                    ("expert_payload", c_i), ("invalid_id", c_i), ("timeout", c_i64), ("stamps", c_vp)]

    class CombineArgs(ctypes.Structure):
        _fields_ = [("ws0", c_vp), ("ws_stride", c_i64), ("sy0", c_vp), ("sy_stride", c_i64), ("comb_off", c_i64),
                    ("off_topk_target", c_i64), ("off_topk_send", c_i64), ("out", c_vp), ("ep", c_i), ("me", c_i),
                    ("L", c_i), ("rmax", c_i), ("hidden", c_i), ("split", c_i), ("sig_fence", c_i),
                    ("timeout", c_i64), ("stamps", c_vp)]

    lib = ctypes.CDLL(path)
    lib.dep8_a2a_v2_abi.restype = c_i
    lib.dep8_a2a_v2_sizes.restype = c_i
    lib.dep8_a2a_v2_sizes.argtypes = [ctypes.POINTER(c_i64), c_i]
    lib.dep8_a2a_v2_dispatch.restype = c_i
    lib.dep8_a2a_v2_dispatch.argtypes = [ctypes.POINTER(DispatchArgs), c_i, c_vp]
    lib.dep8_a2a_v2_combine.restype = c_i
    lib.dep8_a2a_v2_combine.argtypes = [ctypes.POINTER(CombineArgs), c_i, c_vp]
    lib.dep8_a2a_v2_epoch_resync.restype = c_i
    lib.dep8_a2a_v2_epoch_resync.argtypes = [c_vp, c_vp]
    if lib.dep8_a2a_v2_abi() != A2A_V2.abi:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_a2a_v2_abi()}, expected {A2A_V2.abi}")

    def sizes(ep: int) -> Tuple[int, ...]:
        """The library's layout report for ``ep`` ranks: (sizeof DispatchArgs, sizeof CombineArgs,
        fence-protocol sync bytes, LL sync bytes, max tokens per rank, max ep, LL dispatch row bytes,
        LL combine row bytes)."""
        out = (c_i64 * 8)()
        lib.dep8_a2a_v2_sizes(out, c_i(ep))
        return tuple(int(v) for v in out)

    report = sizes(8)
    if report[0] != ctypes.sizeof(DispatchArgs) or report[1] != ctypes.sizeof(CombineArgs):
        raise RuntimeError(f"{path}: argument struct sizes {list(report[:2])} do not match "
                           f"{[ctypes.sizeof(DispatchArgs), ctypes.sizeof(CombineArgs)]}")
    return SimpleNamespace(
        path=path, lib=lib, ctypes=ctypes, DispatchArgs=DispatchArgs, CombineArgs=CombineArgs, sizes=sizes,
        max_tokens=report[4], max_ep=report[5], ll_row_bytes=report[6], llc_row_bytes=report[7],
    )


A2A_V2 = Spec("a2a_v2", "musespark_open_dep8_a2a_v2", ("dep8_a2a_v2.cu", "a2a_v2.cuh"), 2, _bind_a2a_v2)


# --------------------------------------------------------------------------------------------------
# a2a_ctx
# --------------------------------------------------------------------------------------------------


def _bind_a2a_ctx(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class CombineArgs(ctypes.Structure):
        _fields_ = [("ws0", c_vp), ("ws_stride", c_i64), ("comb_off", c_i64), ("off_flag_val", c_i64),
                    ("off_combine_flags", c_i64), ("off_topk_target", c_i64), ("off_topk_send", c_i64),
                    ("out", c_vp), ("ep", c_i), ("me", c_i), ("L", c_i), ("rmax", c_i), ("hidden", c_i),
                    ("timeout", c_i64), ("stamps", c_vp)]

    lib = ctypes.CDLL(path)
    lib.dep8_ctx_a2a_abi.restype = c_i
    lib.dep8_ctx_a2a_sizes.restype = c_i
    lib.dep8_ctx_a2a_sizes.argtypes = [ctypes.POINTER(c_i64)]
    lib.dep8_ctx_a2a_combine.restype = c_i
    lib.dep8_ctx_a2a_combine.argtypes = [ctypes.POINTER(CombineArgs), c_i, c_vp]
    if lib.dep8_ctx_a2a_abi() != A2A_CTX.abi:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_ctx_a2a_abi()}, expected {A2A_CTX.abi}")
    report = (c_i64 * 3)()
    lib.dep8_ctx_a2a_sizes(report)
    if report[0] != ctypes.sizeof(CombineArgs) or report[2] != 8:
        raise RuntimeError(f"{path}: argument struct size / top_k {list(report)} do not match "
                           f"{[ctypes.sizeof(CombineArgs), 8]}")
    return SimpleNamespace(path=path, lib=lib, ctypes=ctypes, CombineArgs=CombineArgs, max_ep=int(report[1]))


A2A_CTX = Spec("a2a_ctx", "musespark_open_dep8_a2a_ctx", ("dep8_ctx_a2a.cu", "ctx_a2a.cuh"), 2, _bind_a2a_ctx)

#: Every library, by key.
SPECS: Dict[str, Spec] = {spec.key: spec for spec in (A2A_V2, A2A_CTX)}


def library(key: str) -> SimpleNamespace:
    """Build, load and bind library ``key`` once per process."""
    with _LOCK:
        loaded = _LOADED.get(key)
        if loaded is None:
            spec = SPECS[key]
            loaded = spec.bind(build(spec))
            loaded.digest = source_digest(spec)
            _LOADED[key] = loaded
        return loaded


def a2a_v2() -> SimpleNamespace:
    """The ``a2a_v2`` library (built and bound on first use)."""
    return library("a2a_v2")


def a2a_ctx() -> SimpleNamespace:
    """The ``a2a_ctx`` library (built and bound on first use)."""
    return library("a2a_ctx")


def load_agreed(mapping: Any, key: str) -> SimpleNamespace:
    """``library(key)`` on every rank of ``mapping``'s TP group, then an agreement (collective).

    Raises:
        RuntimeError: on every rank when the library failed to build or load on any rank.
    """
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _mnnvl_workspace_all_succeeded,
    )

    comm = _get_mnnvl_workspace_comm(mapping)
    error: Optional[BaseException] = None
    lib = None
    try:
        lib = library(key)
    except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
        error = exc
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError(
            f"[musespark_open] dep8 all-to-all: the {key} library failed to load on at least one rank"
            f"{f' (this rank: {error!r})' if error is not None else ''}"
        ) from error
    return lib
