# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP8 drafter's 33..128-row GEMMs on the split-K kernel at per-shape tactics with their own ``split_k``.

Opt-in, default off: ``MUSESPARK_OPEN_SM103_TEP8_DRAFTER_TOL_GEMMS=1`` (sm_103 TEP8 under
``MUSESPARK_OPEN_SM103_TEP8_F11=1``; read at import by ``fixed_low_m_gemm``) adds ``TOL_TACTICS`` to the sm_103
TP8 drafter table: the convolution coefficient projections, ``qkv_proj``, ``o_proj``, ``gate_up_proj`` and
``down_proj`` at the decode blocks of 5..16 requests (K + 1 = 8 rows each), where the table otherwise lists the
64-wide tiles at the 8-row cell's ``split_k`` (33..64 rows) or nothing (65..128 rows: ``F.linear``, cuBLAS).

A tactic here is a ``TolTactic``: the split-K kernel's tile (``mma_m`` x ``mma_n``, any multiple of 8 up to 128
public rows in one tile), its ``split_k`` (1, 2, 4, or 8 with the reduce-scatter epilogue), its stage count, and
whether the launch requests only the bytes the tactic allocates (plus 1 KiB) so that two CTAs share an SM
(``pair``) instead of the whole opt-in capacity. Each was the fastest of that space on GB300 for its shape and row
count, over cold weights behind a plain predecessor.

Numerics: fp32 accumulation, one rounding to bf16, as the 8-row cells; the K slices are this tactic's
``split_k``'s, so a row's bits differ from its one-request bits (and from cuBLAS's above 64 rows) in the last bf16
place on some elements: a tolerance-class change that moves draft tokens only.

The kernel is ``ops/gemm/splitk_gemm.SplitKDenseGemmKernel`` unchanged (its device code and the producer census
keyed on it stay the stack's); only the tile widths, the cluster size and the launch's shared-memory request
differ. No CuTe import at module load: the table is read by ``fixed_low_m_gemm`` at import.
"""

from __future__ import annotations

import dataclasses
import functools

import torch

#: The switch (default off).
TOL_ENV = "MUSESPARK_OPEN_SM103_TEP8_DRAFTER_TOL_GEMMS"

#: The most public rows a call takes (16 requests at K + 1 = 8).
MAX_ROWS = 128

_CTA_K = 128
_OPTIN_SMEM_BYTES = 232448
_SUPPORTED_SPLIT_K = (1, 2, 4, 8)


@dataclasses.dataclass(frozen=True)
class TolTactic:
    """One launch of the split-K kernel: ``mma_m`` carries public N, ``mma_n`` public M (rows)."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int
    #: The reduce-scatter epilogue (``splitk_gemm``'s ``rs``): each cluster rank reduces and stores
    #: 1 / split_k of the tile. Required at split_k 8.
    rs: bool = False
    #: Request the allocation plus 1 KiB instead of the whole opt-in capacity (two CTAs per SM when it fits).
    pair: bool = False

    def __str__(self) -> str:
        return (
            f"{self.mma_m}x{self.mma_n}/k{self.split_k}/s{self.ab_stages}"
            f"{'/rs' if self.rs else ''}{'/pair' if self.pair else ''}"
        )


def _align(value: int, alignment: int) -> int:
    return -(-value // alignment) * alignment


def smem_bytes(t: TolTactic) -> int:
    """The bytes the kernel allocates for ``t`` (``splitk_gemm._smem_bytes``, with the epilogue explicit)."""
    cursor = _align(t.mma_m * _CTA_K * 2 * t.ab_stages, 1024) + t.mma_n * _CTA_K * 2 * t.ab_stages
    cursor = _align(cursor, 8) + 2 * t.ab_stages * 8 + 3 * 8
    cursor = _align(cursor, 4) + 4
    if t.split_k == 1:
        return cursor
    mailbox = (t.split_k - 1) * t.mma_m * t.mma_n * 4
    if t.rs:
        mailbox //= t.split_k
    return _align(_align(cursor, 128) + mailbox, 8) + 8


def launch_smem(t: TolTactic) -> int:
    """The launch's dynamic shared-memory request: the opt-in capacity, or with ``pair`` the allocation + 1 KiB."""
    if t.pair:
        return _align(smem_bytes(t), 1024) + 1024
    return _OPTIN_SMEM_BYTES


def max_stages(
    mma_m: int, mma_n: int, split_k: int, rs: bool, budget: int = _OPTIN_SMEM_BYTES
) -> int:
    """The deepest stage count (at most 12) whose allocation fits ``budget`` bytes, 0 if none."""
    for stages in range(12, 0, -1):
        if smem_bytes(TolTactic(mma_m, mma_n, split_k, stages, rs)) <= budget:
            return stages
    return 0


#: Per-CTA budget of a tactic with ``pair`` whose two CTAs share an SM's 233472 B (1 KiB reserved per CTA, and the
#: request's own 1 KiB margin).
PAIR_BUDGET = 233472 // 2 - 2048 - 1024


def unsupported_reason(t: TolTactic, m: int, n: int, k: int) -> str | None:
    """Why the kernel cannot serve ``[m, k] @ [k, n]`` at ``t``, or None."""
    if t.mma_m not in (64, 128):
        return f"mma_m {t.mma_m}"
    if t.mma_n % (16 if t.mma_m == 128 else 8) or not 8 <= t.mma_n <= 128:
        return f"mma_n {t.mma_n} with mma_m {t.mma_m}"
    if (t.mma_m * t.mma_n // 128) % 4:
        return f"tile {t.mma_m}x{t.mma_n}: epilogue values per thread not a multiple of 4"
    if t.split_k not in _SUPPORTED_SPLIT_K or (t.split_k == 8 and not t.rs):
        return f"split_k {t.split_k} (rs {t.rs})"
    if t.rs and t.split_k == 1:
        return "rs at split_k 1"
    if not 1 <= t.ab_stages <= 12:
        return f"ab_stages {t.ab_stages}"
    if smem_bytes(t) > _OPTIN_SMEM_BYTES:
        return f"{smem_bytes(t)} B of shared memory"
    if not 1 <= m <= MAX_ROWS:
        return f"rows {m}"
    if n <= 0 or k <= 0 or k % (_CTA_K * t.split_k):
        return f"K {k} over split_k {t.split_k}"
    return None


@functools.cache
def _compiled(dtype, tactic: TolTactic, use_pdl: bool, leading_dims: tuple):
    import cuda.bindings.driver as _cuda
    from cutlass.cute import experimental as cute_ext

    from .splitk_gemm import (
        SplitKDenseGemmKernel,
        SplitKTactic,
        _bmm_no_bias,
        _make_compile_repr_tensors,
    )

    kernel = SplitKDenseGemmKernel(
        tactic=SplitKTactic(tactic.mma_m, tactic.mma_n, tactic.split_k, tactic.ab_stages),
        use_pdl=use_pdl,
        has_bias=False,
        mailbox_v4=True,
        rs=tactic.rs,
    )
    kernel.launch_smem = launch_smem(tactic)
    compile_tensors = _make_compile_repr_tensors(dtype, False, *leading_dims)
    stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors[:3], stream)


def run_tol(
    x: torch.Tensor, weight: torch.Tensor, tactic: TolTactic, enable_pdl: bool
) -> torch.Tensor:
    """``x [M, K] @ weight [N, K].T -> [M, N]`` bf16 on the split-K kernel at ``tactic``; allocates the output.

    The first call of a tactic compiles it (not inside a CUDA-graph capture).
    """
    import cuda.bindings.driver as _cuda

    from .splitk_gemm import _to_cute_swap, _validate_runtime_tensors

    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    a = x.detach()
    b = weight.detach().t()
    m, n, k = _validate_runtime_tensors(a, b, None, out)
    reason = unsupported_reason(tactic, m, n, k)
    if reason is not None:
        raise ValueError(
            f"[musespark_open] drafter_tol_gemm: {tactic} cannot serve M={m} N={n} K={k}: {reason}"
        )
    cute_tensors = _to_cute_swap(a, b, out, None)
    compiled = _compiled(x.dtype, tactic, bool(enable_pdl), cute_tensors[4])
    compiled(*cute_tensors[:3], _cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
    return out


#: ``(K, N)`` of each drafter site per TP8 rank.
SITES = {
    "conv_coef": (8192, 2048),
    "qkv": (8192, 1280),
    "o_proj": (1024, 8192),
    "gate_up": (8192, 7168),
    "down": (3584, 8192),
}

#: site -> (mma_m, split_k, rs, row counts): the tactic family each site takes, with the tile as wide as the call's
#: rows (rounded up to the MMA's N granularity) and the deepest stage count that fits. The fastest of the space on
#: GB300 at 48 / 64 / 80 / 96 / 128 rows behind a plain predecessor over cold weights (us, this family vs the
#: path the table runs without the switch):
#:   conv_coef  8.50 / 8.78 / 9.59 / 9.94 / 10.85 vs 9.32 / 9.39 / 10.46 / 10.56 / 11.48 (split-K 64x64 k4; cuBLAS)
#:   qkv        7.19 / 7.52 / 8.27 / 8.74         vs 7.99 / 8.15 / 8.44 / 9.19 (split-K 64x64 k4; cuBLAS)
#:   gate_up   21.59 / 22.47                      vs 24.53 / 24.89 (split-K 64x64 k2)
#:   down      11.56 / 11.82                      vs 11.81 / 11.88 (split-K 64x64 k1)
#: At 40..64 rows conv_coef, qkv and down keep the split_k of the table without the switch (4, 4, 1): the same bits.
#: Rows a site does not list keep their entry of the table without the switch (cuBLAS above 64 rows for o_proj,
#: gate_up and down, and for conv_coef at 104 / 112 rows and qkv above 96, where it is as fast or faster).
_SPECS: dict[str, tuple[int, int, bool, tuple[int, ...]]] = {
    "conv_coef": (64, 4, True, (*range(40, 97, 8), 120, 128)),
    "qkv": (64, 4, True, tuple(range(40, 97, 8))),
    "gate_up": (64, 1, False, tuple(range(40, 65, 8))),
    "down": (64, 1, False, tuple(range(40, 65, 8))),
}


def _family(mma_m: int, split_k: int, rs: bool, rows: int) -> TolTactic:
    mma_n = _align(rows, 16 if mma_m == 128 else 8)
    return TolTactic(mma_m, mma_n, split_k, max_stages(mma_m, mma_n, split_k, rs), rs)


#: site -> rows -> tactic.
_TABLE: dict[str, dict[int, TolTactic]] = {
    site: {rows: _family(mma_m, split_k, rs, rows) for rows in row_counts}
    for site, (mma_m, split_k, rs, row_counts) in _SPECS.items()
}

#: ``(rows, K, N) -> TolTactic``: the entries the switch adds to the sm_103 TP8 drafter table.
TOL_TACTICS: dict[tuple[int, int, int], TolTactic] = {
    (rows, *SITES[site]): tactic for site, cells in _TABLE.items() for rows, tactic in cells.items()
}
