# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``context_mxfp8_dense``: the dense projections of large context calls on the Rubin MXFP8 GEMM (sm107).

A lossy lever (``levers``: on only when ``levers.ENV`` names it, never part of a composition):
MXFP8, E4M3 values with one UE8M0 scale per 1x32 block of weights and of activations. It is the
port of the sm107 TEP target's ``context_fp8_dense`` lever (same quantization, same GEMM, same
dispatch rule) to this target's shapes; ``context_fp8_attn_gather`` has no counterpart here (this
target has no sequence-parallel gather).

Every decoder layer's QKV+gate projection, output projection, pooler and unpooler (the BF16
``Linear`` modules ``SITES`` names) keeps its BF16 weight, which every decode path, every
``dense_gemm_table`` call of 1..32 rows and every other small call still reads, and gets an
MXFP8 copy of it. A call through the module's quant method (``Linear.apply_linear``, also the
``Dep8DenseLinear`` path above 32 rows) with at least ``min_rows`` rows -- a context step's rows
on this rank -- quantizes its BF16 activation (``quant.mxfp8_quantize``, one pass at HBM speed;
the same bits as ``trtllm::mxfp8_quantize``) and runs the Rubin CuTe DSL MXFP8 GEMM
(``CuteDSLMXFP8RubinLinear``) at the tactic ``TACTICS`` lists for its weight shape and rows;
every other call runs the BF16 GEMM unchanged. The tactics are fixed, so no server start
profiles the runner's tactics; ``install`` compiles the listed ones before any capture.

The quant method stays an ``UnquantizedLinearMethod`` (a subclass), so every check that gates a
fast path on a BF16 projection still passes and still reads the BF16 weight.

Numerics: lossy (MXFP8 activations and weights on the context calls), never on by default. The
copies cost 1.03 bytes per weight element on top of the BF16 weights: on this target's shapes
(qkv+gate 18432 x 8192, o_proj 8192 x 8192, pooler 4096 x 8192, unpooler 8192 x 4096) that is
~17 GiB per rank for all 62 layers (``install`` logs the total), which the KV-cache sizing after
the load sees -- a context-server lever.

The same copies serve ``decode_qkv_mxfp8`` (``levers``): the QKV+gate calls of 33..448 rows of
layers 1..61 -- verify / decode steps -- through a second row window of the QKV copy (``windows``;
the small-row entries of the QKV table). The TEP lever fuses that quantization into the previous
layer's join and keeps layer 0 in BF16 because its input comes from elsewhere; here the
quantization is the same separate pass (one extra launch, ~2 us at these rows), and layer 0 keeps
BF16 as there.

Install after the weights are final and before the KV cache is sized and any CUDA graph is
captured. Agreed over the TP group (``dispatch.agreed_install``). Idempotent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod
from tensorrt_llm.logger import logger

from ... import dispatch as _dispatch
from . import quant as _quant

#: The log name of this lever.
NAME = "context_mxfp8_dense"
#: The projections a copy is installed on, in ``dense_gemm_table``'s site names.
SITES = ("qkv", "o_proj", "pool", "unpool")
#: The SM version this lever is written for: the GEMM is the Rubin (sm107) CuTe DSL one.
SERVED_SM = 107
#: The fewest rows of a call that runs MXFP8 by default (the TEP lever's default).
DEFAULT_MIN_ROWS = 1024
#: The attribute of a ``Linear`` that holds its copy.
ATTRIBUTE = "_d8_context_mxfp8"

_BASE_256_21_CLC = ("base", (256, 256, 128), (256, 256, 64), (2, 1), False, False, "clc_dynamic", "m", 1)
_BASE_256_22_CLC = ("base", (256, 256, 128), (256, 256, 64), (2, 2), False, False, "clc_dynamic", "m", 1)
_BASE_256_42 = ("base", (256, 256, 128), (256, 256, 64), (4, 2), False, False, "static", "m", 1)
_BASE_512_21 = ("base", (512, 256, 128), (256, 256, 64), (2, 1), False, False, "static", "m", 1)
_BASE_512_22_N = ("base", (512, 256, 128), (256, 256, 64), (2, 2), False, False, "static", "n", 1)
_MIXED_256 = ("mixed_clusters", (256, 256, 128), (256, 256, 64), (4, 2), (2, 1), False, False, "static", "m")
_MIXED_512 = ("mixed_clusters", (512, 256, 128), (256, 256, 64), (4, 2), (2, 1), False, False, "static", "m")
_BASE_512_21_CLC_N = ("base", (512, 256, 128), (256, 256, 64), (2, 1), False, False, "clc_dynamic", "n", 1)
_BASE_512X192_21 = ("base", (512, 192, 128), (256, 192, 64), (2, 1), False, False, "static", "m", 1)
_BASE_512X192_21_CLC_N = ("base", (512, 192, 128), (256, 192, 64), (2, 1), False, False, "clc_dynamic", "n", 1)

#: The named tactics a sweep chooses from (the TEP lever's whole vocabulary), by name.
CANDIDATES: Dict[str, Tuple[Any, ...]] = {
    "base_256_21_clc": _BASE_256_21_CLC,
    "base_256_22_clc": _BASE_256_22_CLC,
    "base_256_42": _BASE_256_42,
    "base_512_21": _BASE_512_21,
    "base_512_22_n": _BASE_512_22_N,
    "mixed_256": _MIXED_256,
    "mixed_512": _MIXED_512,
    "base_512_21_clc_n": _BASE_512_21_CLC_N,
    "base_512x192_21": _BASE_512X192_21,
    "base_512x192_21_clc_n": _BASE_512X192_21_CLC_N,
}

#: ``(out_features, in_features) -> ((fewest rows, tactic), ...)``, rows ascending: a call of M
#: rows runs the tactic of the last entry with ``fewest rows <= M``. Pooler and unpooler are the
#: TEP lever's entries (the same weight shapes; its sweep on one Rubin GPU under CUDA-graph
#: replay). QKV+gate and o_proj are this target's own shapes; their entries are a sweep of every
#: ``CANDIDATES`` tactic at 1024..8192 rows on one Rubin GPU under CUDA-graph replay, segmented
#: so that each bucket keeps one tactic (within 1 % of the per-row-count best on average). Every
#: tactic is split-K 1 and unswapped, so every entry of a shape gives the same bits (checked at
#: every measured row count).
TACTICS: Dict[Tuple[int, int], Tuple[Tuple[int, Tuple[Any, ...]], ...]] = {
    (18432, 8192): (  # qkv+gate: decode_qkv_mxfp8 rows (33..448), then context rows
        (0, _BASE_256_22_CLC),
        (320, _BASE_512X192_21),
        (1024, _MIXED_256),
        (1280, _BASE_256_21_CLC),
        (1792, _MIXED_512),
        (2048, _BASE_512_21),
    ),
    (8192, 8192): (  # o_proj
        (0, _BASE_512X192_21_CLC_N),
        (1280, _BASE_512_21_CLC_N),
        (1792, _BASE_256_42),
        (2560, _BASE_512_21),
        (3584, _MIXED_256),
        (5120, _BASE_256_21_CLC),
        (8192, _MIXED_512),
    ),
    (4096, 8192): (  # pooler
        (0, _MIXED_256),
        (1024, _BASE_256_21_CLC),
        (1281, _MIXED_256),
        (1537, _BASE_512X192_21),
        (2049, _BASE_512_22_N),
        (3072, _MIXED_512),
        (4096, _BASE_256_42),
        (6144, _BASE_512_21),
        (8192, _BASE_256_21_CLC),
    ),
    (8192, 4096): (  # unpooler
        (0, _BASE_512_21),
        (1537, _BASE_256_42),
        (3072, _MIXED_512),
        (4096, _MIXED_256),
        (8192, _BASE_512_21),
    ),
}
#: Any other weight shape: the runner's default tactic.
DEFAULT_TACTIC = -1
#: The open upper end of a row window.
UNBOUNDED = 1 << 62


def sites_of(text_model: Any) -> List[Tuple[int, str, Any]]:
    """``(layer index, site, Linear)`` of every layer's four projections."""
    found = []
    for index, layer in enumerate(text_model.layers):
        attention, moe = layer.self_attn, layer.feed_forward
        modules = {
            "qkv": getattr(attention, "qkv_proj", None),
            "o_proj": getattr(attention, "o_proj", None),
            "pool": getattr(moe, "pooler", None),
            "unpool": getattr(moe, "unpooler", None),
        }
        for site in SITES:
            found.append((index, site, modules[site]))
    return found


def _runner():
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    return (
        cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear(output_dtype=torch.bfloat16, use_tvm_ffi=True),
        cute_dsl_custom_ops._get_mxfp8_gemm_alpha,
    )


def normalize_windows(windows) -> Tuple[Tuple[int, int], ...]:
    """Sorted, merged inclusive ``(lo, hi)`` row windows.

    Raises:
        ValueError: for an empty set, ``lo < 1`` or ``hi < lo``.
    """
    out: List[List[int]] = []
    for lo, hi in sorted((int(lo), int(hi)) for lo, hi in windows):
        if lo < 1 or hi < lo:
            raise ValueError(f"{_dispatch.TAG} dep8 {NAME}: bad row window ({lo}, {hi})")
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    if not out:
        raise ValueError(f"{_dispatch.TAG} dep8 {NAME}: no row window")
    return tuple((lo, hi) for lo, hi in out)


def probe_rows(tactics: Sequence[Tuple[int, Any]], windows: Sequence[Tuple[int, int]]) -> List[Tuple[int, Any]]:
    """``(rows, tactic)`` of one call per table entry some window reaches: the entry's fewest rows
    inside the windows (the entry covers ``[fewest, next fewest)``)."""
    out = []
    for i, (fewest, tactic) in enumerate(tactics):
        end = tactics[i + 1][0] - 1 if i + 1 < len(tactics) else UNBOUNDED
        for lo, hi in windows:
            start, stop = max(fewest, lo), min(end, hi)
            if start <= stop:
                out.append((start, tactic))
                break
    return out


def choose(tactics: Sequence[Tuple[int, Any]], rows: int) -> Any:
    """The tactic of the last entry of ``tactics`` with ``fewest rows <= rows``."""
    chosen = tactics[0][1]
    for fewest, tactic in tactics:
        if rows >= fewest:
            chosen = tactic
    return chosen


class Mxfp8Projection:
    """One projection's MXFP8 weight copy and its GEMM: ``(rows, K)`` BF16 in, ``(rows, N)`` BF16 out.

    ``windows``: the inclusive row ranges whose calls it takes (``((min_rows, UNBOUNDED),)`` for a
    context lever alone; ``decode_qkv_mxfp8`` adds a decode window).
    """

    def __init__(self, weight: torch.Tensor, min_rows: int = DEFAULT_MIN_ROWS, windows=None) -> None:
        if weight.dim() != 2 or weight.dtype != torch.bfloat16 or weight.shape[1] % _quant.BLOCK_K:
            raise ValueError(
                f"needs a 2-D BF16 weight with K a multiple of {_quant.BLOCK_K}, got "
                f"{weight.dtype} {tuple(weight.shape)}"
            )
        self.windows = normalize_windows(windows if windows is not None else ((min_rows, UNBOUNDED),))
        self.min_rows = self.windows[0][0]
        self.out_features, self.in_features = (int(d) for d in weight.shape)
        self.tactics: Sequence[Tuple[int, Any]] = TACTICS.get(
            (self.out_features, self.in_features), ((0, DEFAULT_TACTIC),)
        )
        self._runner, get_alpha = _runner()
        self._alpha = get_alpha(weight.device)
        with torch.no_grad():
            self.weight, self.scale = _quant.mxfp8_quantize(weight.contiguous())

    def nbytes(self) -> int:
        return self.weight.numel() * self.weight.element_size() + self.scale.numel()

    def tactic(self, rows: int) -> Any:
        return choose(self.tactics, rows)

    def takes(self, input: torch.Tensor, bias: Optional[torch.Tensor]) -> bool:
        return (
            bias is None
            and isinstance(input, torch.Tensor)
            and input.dim() == 2
            and any(lo <= input.shape[0] <= hi for lo, hi in self.windows)
            and input.shape[1] == self.in_features
            and input.dtype == torch.bfloat16
            and input.stride(1) == 1
            and not torch.compiler.is_compiling()
        )

    def __call__(self, input: torch.Tensor, tactic: Any = None) -> torch.Tensor:
        values, scale = _quant.mxfp8_quantize(input)
        if tactic is None:
            tactic = self.tactic(values.shape[0])
        return self._runner([values, self.weight, scale, self.scale, self._alpha], tactic=tactic)


class ContextMxfp8LinearMethod(UnquantizedLinearMethod):
    """``UnquantizedLinearMethod`` whose calls of at least the copy's ``min_rows`` rows run MXFP8."""

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        copy = module.__dict__.get(ATTRIBUTE)
        if copy is not None and copy.takes(input, bias):
            return copy(input)
        if module.__dict__.get(RELEASED):
            if copy is not None and isinstance(input, torch.Tensor) and input.dim() > 2:
                flat = input.reshape(-1, input.shape[-1])
                if copy.takes(flat, bias):
                    out = copy(flat)
                    return out.view(*input.shape[:-1], out.shape[-1])
            raise RuntimeError(
                f"{_dispatch.TAG} dep8 {NAME}: a call the MXFP8 copy does not take "
                f"({tuple(getattr(input, 'shape', ()))} {getattr(input, 'dtype', None)}, bias={bias is not None}) on a "
                "projection whose BF16 weight was released (gen_qkv_mxfp8_only)"
            )
        return super().apply(module, input, bias)


#: The attribute set on a ``Linear`` whose BF16 weight ``release_bf16`` released.
RELEASED = "_d8_bf16_released"


def release_bf16(text_model: Any, sites: Sequence[str]) -> Dict[str, Any]:
    """Release the BF16 weight of every ``sites`` projection whose MXFP8 copy takes every row count
    (a ``(1, UNBOUNDED)`` window): the parameter becomes a one-element zero tensor expanded to the
    weight's shape (shape kept for construction-fact readers; never contiguous, so no BF16 kernel
    takes it), and the module is marked so that a call the copy refuses raises. Returns
    ``{"projections", "gib"}``. Idempotent.
    """
    import gc

    freed = 0
    count = 0
    device = None
    for _, site, linear in sites_of(text_model):
        if site not in sites or linear is None or linear.__dict__.get(RELEASED):
            continue
        copy = linear.__dict__.get(ATTRIBUTE)
        if copy is None or not any(lo <= 1 and hi >= UNBOUNDED for lo, hi in copy.windows):
            continue
        weight = linear.weight
        freed += weight.numel() * weight.element_size()
        device = weight.device
        sentinel = torch.zeros(1, dtype=weight.dtype, device=weight.device).expand(weight.shape)
        linear.weight = torch.nn.Parameter(sentinel, requires_grad=False)
        linear.__dict__[RELEASED] = True
        count += 1
        del weight
    if device is not None and device.type == "cuda":
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    logger.info(
        f"{_dispatch.TAG} dep8 {NAME}: released the BF16 weights of {count} projections {list(sites)} "
        f"({freed / 2**30:.2f} GiB; gen_qkv_mxfp8_only: their calls run only the MXFP8 copies)"
    )
    return {"projections": count, "gib": freed / 2**30}


def installed(text_model: Any, windows: Dict[Tuple[int, str], Tuple[Tuple[int, int], ...]]) -> bool:
    """Whether every ``(layer, site)`` of ``windows`` carries a copy with exactly those windows."""
    by_key = {(index, site): linear for index, site, linear in sites_of(text_model)}
    return bool(windows) and all(
        by_key.get(key) is not None
        and by_key[key].__dict__.get(ATTRIBUTE) is not None
        and by_key[key].__dict__[ATTRIBUTE].windows == normalize_windows(rows)
        for key, rows in windows.items()
    )


def refusals(text_model: Any, sites: Sequence[str], keys=None) -> List[str]:
    """Why each of ``sites`` of each layer (only the ``(layer, site)`` in ``keys`` when given) cannot
    take a copy (empty when every one can).

    Construction and load facts only: a built-in ``Linear`` (or ``Dep8DenseLinear``) whose quant
    method is exactly ``UnquantizedLinearMethod`` (or this lever's, on a re-install), BF16, no
    bias, K a multiple of ``quant.BLOCK_K``.
    """
    out = []
    for index, site, linear in sites_of(text_model):
        if site not in sites or (keys is not None and (index, site) not in keys):
            continue
        why = None
        if not isinstance(linear, Linear):
            why = f"not a built-in Linear ({type(linear).__name__})"
        elif type(linear.quant_method) not in (UnquantizedLinearMethod, ContextMxfp8LinearMethod):
            why = f"quant method {type(linear.quant_method).__name__}"
        elif linear.bias is not None:
            why = "carries a bias"
        elif linear.weight.dtype != torch.bfloat16 or linear.weight.dim() != 2:
            why = f"weight {linear.weight.dtype} {tuple(linear.weight.shape)}"
        elif int(linear.weight.shape[1]) % _quant.BLOCK_K:
            why = f"K={int(linear.weight.shape[1])} is not a multiple of {_quant.BLOCK_K}"
        if why is not None:
            out.append(f"layer {index} {site}: {why}")
    return out


def install(
    text_model: Any,
    mapping: Any,
    compute_capability: Optional[Tuple[int, int]],
    min_rows: int = DEFAULT_MIN_ROWS,
    sites: Sequence[str] = SITES,
    windows: Optional[Dict[Tuple[int, str], Sequence[Tuple[int, int]]]] = None,
) -> Dict[str, Any]:
    """Give projections MXFP8 copies; returns ``{"sites", "layers", "gib"}``.

    ``windows`` maps ``(layer index, site)`` to the row windows its copy takes; without it every
    layer's ``sites`` take the calls of ``min_rows`` rows or more. Collective over the TP group (the
    outcome is agreed): raises ValueError on every rank alike when some rank cannot serve the
    request (not sm107, no Rubin CuTe DSL GEMM, a projection ``refusals`` names, or a failing build
    or first call). Every projection is checked and every copy built and run once before any quant
    method is swapped. Idempotent; a copy that exists gets the requested windows without a rebuild.
    """
    if windows is None:
        windows = {(index, site): ((min_rows, UNBOUNDED),) for index, site, _ in sites_of(text_model) if site in sites}
    wanted = {key: normalize_windows(rows) for key, rows in windows.items()}
    named = [s for s in SITES if any(site == s for _, site in wanted)]
    layers = sorted({index for index, _ in wanted})
    if installed(text_model, wanted):
        return {"sites": named, "layers": len(layers), "gib": None}
    sm = _dispatch.sm_of(compute_capability)

    def build() -> Dict[str, Any]:
        if sm != SERVED_SM:
            raise ValueError(f"{_dispatch.TAG} dep8 {NAME}: written for sm{SERVED_SM}, got sm{sm}")
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

        if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            raise ValueError(f"{_dispatch.TAG} dep8 {NAME}: the Rubin CuTe DSL package is not available")
        by_key = {(index, site): linear for index, site, linear in sites_of(text_model)}
        unknown = sorted({site for _, site in wanted} - set(SITES)) + sorted(str(k) for k in wanted if k not in by_key)
        if unknown or not wanted:
            raise ValueError(f"{_dispatch.TAG} dep8 {NAME}: projections {unknown or 'none'} are not {list(SITES)} of a layer")
        problems = refusals(text_model, named, wanted)
        if problems:
            raise ValueError(f"{_dispatch.TAG} dep8 {NAME} cannot serve " + "; ".join(problems))
        added = 0
        try:
            copies = []
            for key, rows in wanted.items():
                linear = by_key[key]
                copy = linear.__dict__.get(ATTRIBUTE)
                if copy is None:
                    copy = Mxfp8Projection(linear.weight.data, windows=rows)
                    added += copy.nbytes()
                copies.append((linear, copy, rows))
            # Compile every table entry a window reaches, per weight shape (and create the GEMM's
            # alpha), before any CUDA graph capture.
            reach: Dict[Tuple[int, int], Any] = {}
            for linear, copy, rows in copies:
                key = (copy.out_features, copy.in_features)
                reach.setdefault(key, (linear, copy, set()))[2].update(rows)
            for (n, k), (linear, copy, rows) in reach.items():
                for count, tactic in probe_rows(copy.tactics, normalize_windows(rows)):
                    probe = torch.zeros((count, k), dtype=torch.bfloat16, device=linear.weight.device)
                    copy(probe, tactic)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception as error:  # noqa: BLE001 - the failure must reach the agreement
            raise RuntimeError(f"{_dispatch.TAG} dep8 {NAME}: could not build the MXFP8 copies: {error!r}") from error
        for linear, copy, rows in copies:
            copy.windows = rows
            copy.min_rows = rows[0][0]
            if type(linear.quant_method) is not ContextMxfp8LinearMethod:
                method = ContextMxfp8LinearMethod.__new__(ContextMxfp8LinearMethod)
                method.__dict__.update(linear.quant_method.__dict__)
                linear.quant_method = method
            linear.__dict__[ATTRIBUTE] = copy
        return {"sites": named, "layers": len(layers), "gib": added / 2**30}

    done = _dispatch.agreed_install(mapping, build, (ValueError, RuntimeError))
    described = sorted({rows for rows in wanted.values()})
    logger.info(
        f"{_dispatch.TAG} dep8 {NAME} installed (LOSSY LEVER): {done['sites']} of {done['layers']} layers run "
        f"their calls in the row windows {described} on the Rubin MXFP8 GEMM; the copies add "
        f"{done['gib']:.2f} GiB per rank"
    )
    return done
