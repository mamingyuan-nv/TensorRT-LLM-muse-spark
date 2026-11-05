# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host code of the global_decode_dielocal fast path (``decode``, ``die_tables``)."""

from __future__ import annotations


def jit_toolchain_available() -> bool:
    """``ninja`` and ``nvcc`` (``CUDA_HOME/bin/nvcc``), which torch's extension loader builds the
    die-local kernel's library with (``ops/attention/_dielocal/library.py``)."""
    import pathlib

    from torch.utils import cpp_extension

    home = cpp_extension.CUDA_HOME
    return bool(
        cpp_extension.is_ninja_available() and home and (pathlib.Path(home) / "bin" / "nvcc").is_file()
    )
