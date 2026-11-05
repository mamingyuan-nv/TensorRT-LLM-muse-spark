# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host code of the context_fuse_fmha fast path: the cost model and the context route's FUSE-first
re-class (``route``), the kernel choice with its prepare / attend and device tables (``kernel``)."""


def jit_toolchain_available() -> bool:
    """``ninja`` and ``nvcc`` (``CUDA_HOME/bin/nvcc``), which torch's extension loader builds the owned
    context FMHA's library with (``ops/attention/_fuse_fmha/library.py``)."""
    import pathlib

    from torch.utils import cpp_extension

    home = cpp_extension.CUDA_HOME
    return bool(
        cpp_extension.is_ninja_available() and home and (pathlib.Path(home) / "bin" / "nvcc").is_file()
    )
