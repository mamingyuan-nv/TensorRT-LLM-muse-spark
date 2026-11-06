# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host code of the ``dense_dielocal`` fast path: die-local copies of every layer's qkv+gate and o_proj weights and
the die-local kernel at 17..32 rows (``ops/gemm/rowk_dielocal``).

``install`` (load hook, collective over the eight ranks through ``agreed_install``) runs on a shell whose weights
are final and whose dense projections are ``Dep8DenseLinear`` (``dense_gemm_table``):

1. the refusal: every layer's site projection is a ``Dep8DenseLinear`` with a contiguous BF16 CUDA weight of the
   table's shape, and the device has two LOCALITY_DOMAIN partitions (a call with LoRA parameters never reaches the
   die-local kernel: ``apply_linear`` takes the table path only without them);
2. the die table (``rowk_dielocal.die_table``): every green-context SM agrees with the latency probe, both dies have
   SMs;
3. per layer and site a ``DLWeight`` (the weight's rows split in two halves, one per die's LOCALITY_DOMAIN pool; the
   original weight stays and keeps serving prefill and the 1..16-row cells); one ``Aux`` pair per site (layer parity);
4. the self-check, on this rank's real weights of the first and the last layer, both sites, at 17, 24 and 32 rows:
   the die-local kernel's output equals the table's kernel of the cell bit for bit (int16 views), every (die, slab)
   is claimed once and the tickets are back to zero. Any difference refuses the path on every rank.

``Dep8DenseLinear.apply_linear`` then runs a 17..32-row call of a site with die-local state on ``dl_gemm`` (the
table's kernel otherwise). Idempotent: a shell whose sites all carry die-local state is left as it is.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Tuple

import torch

#: The sites served and the pre-wait L2 prefetch depth of each (the lab's measured package: qkv pf 8, o_proj none).
SITES: Tuple[str, ...] = ("qkv", "o_proj", "unpool")
PREFETCH: Dict[str, int] = {"qkv": 8, "o_proj": 0, "unpool": 0}
#: The self-check's rows.
CHECK_ROWS: Tuple[int, ...] = (17, 24, 32)


@dataclasses.dataclass
class DieLocal:
    """A site's die-local state: the per-die weight copy, the call site's aux (by layer parity), the prefetch."""

    weight: Any
    aux: Any
    pf: int

    def __call__(self, x: torch.Tensor, pdl: bool) -> torch.Tensor:
        from ...ops.gemm.rowk_dielocal import dl_gemm

        return dl_gemm(x, self.weight, self.aux, self.pf, pdl)


def _sites(text_model: Any) -> List[Tuple[int, str, Any]]:
    from ..dense_gemm_table.linear import sites_of

    return [(index, site, linear) for index, site, linear in sites_of(text_model) if site in SITES]


def refusal(text_model: Any) -> Any:
    """Why this rank cannot serve ``dense_dielocal``, or None (construction and loaded-weight facts only)."""
    from ..dense_gemm_table import table as _table
    from ..dense_gemm_table.linear import Dep8DenseLinear

    sites = _sites(text_model)
    if not sites:
        return "no layer"
    for index, site, linear in sites:
        if type(linear) is not Dep8DenseLinear:
            return f"layer {index} {site}: not a dense_gemm_table projection"
        w = getattr(linear, "weight", None)
        if w is None or not w.is_cuda or w.dtype != torch.bfloat16 or not w.is_contiguous():
            return f"layer {index} {site}: the weight is not a contiguous BF16 CUDA tensor"
        if tuple(w.shape) != _table.SITE_SHAPES[site]:
            return f"layer {index} {site}: weight {tuple(w.shape)}, the table's is {_table.SITE_SHAPES[site]}"
    return None


@torch.inference_mode()
def _self_check(sites: List[Tuple[int, str, Any]]) -> List[str]:
    """The die-local kernel vs the table's kernel of the cell, bit for bit, on real weights; coverage and tickets.

    Under inference mode, as serving runs: ``Dep8DenseLinear`` declines a call made with autograd enabled (it then runs
    the built-in Linear, not the table's kernel), so a reference taken with grad enabled is not the cell's kernel."""
    from ..dense_gemm_table.linear import Dep8DenseLinear

    problems = []
    first, last = min(i for i, _, _ in sites), max(i for i, _, _ in sites)
    gen = torch.Generator(device="cuda").manual_seed(20261105)
    for index, site, linear in sites:
        if index not in (first, last):
            continue
        state = linear._d8_dl
        k = int(linear.weight.shape[1])
        for rows in CHECK_ROWS:
            x = torch.randn((rows, k), generator=gen, device="cuda", dtype=torch.float32).to(torch.bfloat16)
            x[0, :: 97] *= 64  # outliers, as the lab's "1 % outliers" set
            linear._d8_dl = None
            try:
                ref = Dep8DenseLinear.apply_linear(linear, x, None)
            finally:
                linear._d8_dl = state
            state.aux.clear_debug()
            out = state(x, linear._d8_pdl)
            torch.cuda.synchronize()
            diff = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
            cov = state.aux.check(state.weight)
            if diff or not cov["coverage_ok"] or cov["tickets_after"] != [0, 0, 0]:
                problems.append(f"layer {index} {site} rows {rows}: {diff} differing elements, coverage {cov}")
    return problems


def install(shell: Any, plan: Any) -> None:
    """Install ``dense_dielocal`` on the loaded shell (collective; agreed refusal). Idempotent."""
    from tensorrt_llm.logger import logger

    from ... import dispatch as _dispatch
    from ...ops.gemm import rowk_dielocal as _dl

    text_model = shell.llm.model
    sites = _sites(text_model)
    if sites and all(getattr(linear, "_d8_dl", None) is not None for _, _, linear in sites):
        return
    mapping = getattr(getattr(shell, "model_config", None), "mapping", None)

    def install_fn():
        why = refusal(text_model)
        if why is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 dense_dielocal cannot serve: {why}")
        try:
            rt = _dl.runtime()
            tab, rep = _dl.die_table(rt)
        except Exception as error:  # no LOCALITY_DOMAIN, or the probe failed on this rank: agreed below
            raise ValueError(f"{_dispatch.TAG} dep8 dense_dielocal: the die table failed: {error!r}")
        s0, s1 = rep["die0"], rep["die1"]
        if s0 <= 0 or s1 <= 0 or rep["gc_agree"] != rep["gc_total"] or s0 + s1 > rep["nsm"]:
            raise ValueError(f"{_dispatch.TAG} dep8 dense_dielocal: die table not usable: {rep}")
        try:
            auxes = {site: (_dl.Aux(tab, rt), _dl.Aux(tab, rt)) for site in SITES}
            nbytes = 0
            for index, site, linear in sites:
                weight = _dl.DLWeight(linear.weight.data, (s0, s1), rt)
                nbytes += weight.nbytes()
                linear._d8_dl = DieLocal(weight, auxes[site][index % 2], PREFETCH[site])
            torch.cuda.synchronize()
            problems = _self_check(sites)
        except ValueError:
            raise
        except Exception as error:  # a build, launch or allocation failure on this rank: agreed below
            for _, _, linear in sites:
                linear._d8_dl = None
            raise ValueError(f"{_dispatch.TAG} dep8 dense_dielocal: install failed: {error!r}")
        if problems:
            for _, _, linear in sites:
                linear._d8_dl = None
            raise ValueError(f"{_dispatch.TAG} dep8 dense_dielocal: self-check failed: " + "; ".join(problems[:4]))
        return (s0, s1, rep, nbytes)

    s0, s1, rep, nbytes = _dispatch.agreed_install(mapping, install_fn)
    layers = sorted({index for index, _, _ in sites})
    logger.info(
        f"{_dispatch.TAG} dep8 dense_dielocal installed: the qkv+gate, o_proj and unpool projections of the {len(layers)} "
        f"layers at 17..32 rows run the die-local row-balanced kernel (claim 3, equal-bytes split, qkv prefetch "
        f"{PREFETCH['qkv']}, o_proj / unpool prefetch {PREFETCH['o_proj']}) on per-die weight copies ({nbytes / 2**30:.2f} GiB "
        f"in the two LOCALITY_DOMAIN pools); SMs per die {s0} / {s1} (green contexts {rep['gc0']} / {rep['gc1']}, "
        f"{rep['gc_agree']}/{rep['gc_total']} agree with the probe, remainder {rep['remainder_sms']}); self-check "
        f"bitwise vs the table's kernels at rows {list(CHECK_ROWS)} on layers {layers[0]} and {layers[-1]}: pass"
    )
