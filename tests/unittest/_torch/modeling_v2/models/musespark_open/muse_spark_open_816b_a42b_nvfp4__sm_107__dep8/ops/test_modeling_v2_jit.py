# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared JIT machinery (``ops/_jit``) builds each library with exactly its own flags.

CPU only: ``torch.utils.cpp_extension.load`` is stood in and records its arguments. For each of the
four libraries (a2a_v2, a2a_ctx, the vocab-parallel head, the die-local attention and its test
build) the recorded call is the one the library's own loader made before the machinery was shared
(sources, nvcc flags then the arch flag then defines, host flags, include path), and the library
name and digest follow the same formula (SHA-256 over each source's name and bytes, then the
flags joined by NUL), so an unchanged source keeps its library name.
"""

from __future__ import annotations

import hashlib
import importlib

import pytest

D8 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"


def _old_digest(source_dir, sources, flags):
    digest = hashlib.sha256()
    for name in sources:
        digest.update(name.encode() + b"\0")
        digest.update((source_dir / name).read_bytes())
    digest.update("\0".join(flags).encode())
    return digest.hexdigest()[:12]


@pytest.fixture
def recorded(monkeypatch):
    from torch.utils import cpp_extension

    jit = importlib.import_module(f"{D8}.ops._jit")
    calls = []
    monkeypatch.setattr(jit, "arch_target", lambda what: "107a")
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: calls.append(kwargs) or f"/x/{kwargs['name']}.so")
    return calls


GENCODE = "-gencode=arch=compute_107a,code=sm_107a"


def test_the_a2a_libraries_keep_their_build(recorded):
    lib = importlib.import_module(f"{D8}.ops.comm._a2a.library")
    for spec, tu in ((lib.A2A_V2, "dep8_a2a_v2.cu"), (lib.A2A_CTX, "dep8_ctx_a2a.cu")):
        digest = _old_digest(lib.SOURCE_DIR, spec.sources, ("-O3", "-std=c++17", "-lineinfo"))
        assert lib.source_digest(spec) == digest
        assert lib.build(spec) == f"/x/{spec.library_name}_sm107a_{digest}.so"
        assert recorded[-1] == dict(
            name=f"{spec.library_name}_sm107a_{digest}",
            sources=[str(lib.SOURCE_DIR / tu)],
            extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo", GENCODE],
            is_python_module=False,
            verbose=False,
            extra_include_paths=[str(lib.SOURCE_DIR)],
        )


def test_the_head_library_keeps_its_build(recorded):
    lib = importlib.import_module(f"{D8}.ops.head._lm_head.library")
    digest = _old_digest(lib.SOURCE_DIR, ("lm_head_vp.cu",), ("-O3", "-std=c++17", "-lineinfo"))
    assert lib.source_digest() == digest
    lib.build()
    assert recorded[-1] == dict(
        name=f"musespark_open_dep8_lm_head_vp_sm107a_{digest}",
        sources=[str(lib.SOURCE_DIR / "lm_head_vp.cu")],
        extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo", GENCODE],
        is_python_module=False,
        verbose=False,
    )


@pytest.mark.parametrize("test_build", [False, True])
def test_the_dielocal_library_keeps_its_build(recorded, test_build):
    lib = importlib.import_module(f"{D8}.ops.attention._dielocal.library")
    nvcc = ("-O3", "-std=c++20", "-lineinfo", "-Xptxas=-v")
    host = ("-O2", "-std=c++20")
    define = ("-DDEP8_DIELOCAL_TEST_KERNELS",) if test_build else ()
    digest = _old_digest(lib.SOURCE_DIR, ("dep8_dielocal.cu", "dielocal.cuh"), nvcc + host + define)
    assert lib.source_digest(test_build) == digest
    lib.build(test=test_build)
    assert recorded[-1] == dict(
        name=f"musespark_open_dep8_dielocal{'_test' if test_build else ''}_sm107a_{digest}",
        sources=[str(lib.SOURCE_DIR / "dep8_dielocal.cu")],
        extra_cuda_cflags=list(nvcc) + [GENCODE] + list(define),
        is_python_module=False,
        verbose=False,
        extra_cflags=list(host),
        extra_include_paths=[str(lib.SOURCE_DIR)],
    )


def test_a_failed_build_is_agreed_on_every_rank(monkeypatch):
    """``load_agreed`` reaches the agreement with the local outcome and raises on every rank when
    any rank failed (here: a peer, through the stood-in agreement)."""
    jit = importlib.import_module(f"{D8}.ops._jit")
    from tensorrt_llm._torch.distributed import ops as dist_ops

    outcomes = []
    monkeypatch.setattr(dist_ops, "_get_mnnvl_workspace_comm", lambda mapping: "comm")
    monkeypatch.setattr(dist_ops, "_mnnvl_workspace_all_succeeded", lambda comm, ok: outcomes.append(ok) or False)
    with pytest.raises(RuntimeError, match=r"\[musespark_open\] dep8 x: the y library failed to load on at least one rank"):
        jit.load_agreed(None, lambda: "lib", "dep8 x: the y library")
    assert outcomes == [True]
    monkeypatch.setattr(dist_ops, "_mnnvl_workspace_all_succeeded", lambda comm, ok: outcomes.append(ok) or ok)
    assert jit.load_agreed(None, lambda: "lib", "dep8 x: the y library") == "lib"
    with pytest.raises(RuntimeError, match=r"this rank: RuntimeError\('boom'\)"):
        jit.load_agreed(None, lambda: (_ for _ in ()).throw(RuntimeError("boom")), "dep8 x: the y library")


@pytest.mark.parametrize("capability, target", [((10, 3), "103a"), ((10, 7), "107a")], ids=["sm103", "sm107"])
def test_the_arch_target_is_the_devices_entry(monkeypatch, capability, target):
    """sm103 builds sm_103a and sm107 sm_107a (the VR name and gencode unchanged); the a2a library's
    name and gencode follow the device."""
    import torch
    from torch.utils import cpp_extension

    jit = importlib.import_module(f"{D8}.ops._jit")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    assert jit.arch_target("x") == target
    calls = []
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: calls.append(kwargs) or f"/x/{kwargs['name']}.so")
    lib = importlib.import_module(f"{D8}.ops.comm._a2a.library")
    digest = lib.source_digest(lib.A2A_V2)
    assert lib.build(lib.A2A_V2) == f"/x/{lib.A2A_V2.library_name}_sm{target}_{digest}.so"
    assert f"-gencode=arch=compute_{target},code=sm_{target}" in calls[-1]["extra_cuda_cflags"]


@pytest.mark.parametrize("capability", [(10, 0), (9, 0), (12, 0)], ids=["sm100", "sm90", "sm120"])
def test_an_unlisted_gpu_is_refused(monkeypatch, capability):
    import torch

    jit = importlib.import_module(f"{D8}.ops._jit")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    with pytest.raises(RuntimeError, match=f"not sm_{capability[0]}{capability[1]}"):
        jit.arch_target("the dep8 kernels")
