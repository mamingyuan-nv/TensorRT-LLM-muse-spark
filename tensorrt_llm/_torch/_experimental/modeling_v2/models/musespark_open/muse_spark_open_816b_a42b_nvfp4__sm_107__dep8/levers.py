# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossy levers: numerics-changing installs that no composition serves, each on only when named.

A lever is not a fast path: it is in no ``dispatch.FAST_PATHS`` entry, no ``TARGET_PATHS``
composition and no ``Plan``, so the plan, the composition log line and every gate of the
accepted compositions are the same with or without it. It is on only for a deployment whose
environment names it::

    MUSESPARK_OPEN_DEP8_LOSSY_LEVERS=<lever>[,<lever>...]   unset or empty: no lever
    MUSESPARK_OPEN_DEP8_SERVER_ROLE=ctx|gen|agg              what kind of server this is
    MUSESPARK_OPEN_DEP8_CONTEXT_MXFP8_MIN_ROWS=<int>         context_mxfp8_dense's threshold (1024)
    MUSESPARK_OPEN_DEP8_CONTEXT_MXFP8_SITES=<site>[,...]     its projections (qkv,o_proj,pool,unpool)
    MUSESPARK_OPEN_DEP8_L061_FC2_AMAX=<layer>=<amax>[,...]   l061_experts_nvfp4's FC2 amax (0=2345,61=279)

Every lever here is one the sm107 TEP target of this model engages in its AgentX deployment
(the comparison's parity rule allows exactly those):

* ``context_mxfp8_dense`` (``kernels.context_mxfp8_dense``): the qkv+gate, o_proj, pooler and
  unpooler GEMMs of calls of at least ``MIN_ROWS`` rows on the Rubin MXFP8 GEMM. A context-server
  lever: it needs ``MUSESPARK_OPEN_DEP8_SERVER_ROLE=ctx``, or a deployment whose decode step
  cannot reach ``MIN_ROWS`` rows (``max_batch_size * (1 + max_draft_len)`` below it), and is
  refused on a ``gen`` server (it would only cost memory there).
* ``l061_experts_nvfp4``: the experts of the layers the checkpoint keeps whole in BF16 (layers 0
  and 61) are built NVFP4 (``construct_levers``, before the built-in constructor: their
  ``exclude_modules`` entries are dropped, attention keeps its own exclusion) and quantized from
  the BF16 checkpoint at load (``l061_expert_weights``): per expert and projection an NVFP4
  weight with its per-tensor global scale, activation scales from the pre-expert norm's bound
  (FC1) and the TEP deployment's calibrated FC2 amax (``L061_FC2_AMAX``). Every flat-chain fast
  path then serves those layers as it serves the other 60. Both servers; needs the placed loader
  (``static_expert_placement``).
* ``decode_qkv_mxfp8``: the QKV+gate calls of ``DECODE_QKV_ROWS`` (33..448) rows of layers 1..61 --
  decode / verify steps -- on the MXFP8 GEMM (an MXFP8 copy of each QKV weight, ~8.9 GiB per rank;
  the copy ``context_mxfp8_dense`` builds when both are named). Refused on a ``ctx`` server.
* ``gen_qkv_mxfp8_only`` (generation servers only: needs ``MUSESPARK_OPEN_DEP8_SERVER_ROLE=gen``): every
  layer's QKV+gate call of ANY row count on the MXFP8 GEMM, and the BF16 QKV weights released after
  their MXFP8 copies are built (+~8.5 GiB per rank for the KV cache: 17.4 GiB BF16 out, 8.9 GiB MXFP8
  in). The same per-token numerics as ``decode_qkv_mxfp8`` (per-row 1x32 MXFP8 blocks, no global
  scale, one GEMM family whose tactics give the same bits: a row's result does not depend on the
  call's row count), applied also to calls of <= 32 and > 448 rows and to layer 0. Why the TEP
  lever's band is 33..448: its MXFP8 activations come from its ``projection_publish`` join, armed only
  there -- not an accuracy limit (V/e2e_agentx/GEN_VERIFY_B.md 4b). A BF16 call of a released
  projection raises (it never runs on zero weights).

An unknown lever, role, site or a malformed number raises, and so does a lever's knob set while its lever
is not named (``check_knobs``); nothing is silently ignored. The
load-time installs run from ``weights.install_loaded_features`` after the plan's load-hook fast
paths, collectively and idempotently like them; the construct-time one from the shell's
constructor. A process with no lever named runs no lever code and no collective here.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_LOSSY_LEVERS"
ROLE_ENV = "MUSESPARK_OPEN_DEP8_SERVER_ROLE"
CONTEXT_MXFP8_MIN_ROWS_ENV = "MUSESPARK_OPEN_DEP8_CONTEXT_MXFP8_MIN_ROWS"
CONTEXT_MXFP8_SITES_ENV = "MUSESPARK_OPEN_DEP8_CONTEXT_MXFP8_SITES"
L061_FC2_AMAX_ENV = "MUSESPARK_OPEN_DEP8_L061_FC2_AMAX"

#: Every lever, in install order.
LEVERS: Tuple[str, ...] = ("context_mxfp8_dense", "l061_experts_nvfp4", "decode_qkv_mxfp8", "gen_qkv_mxfp8_only")
#: The rows of a QKV call ``decode_qkv_mxfp8`` takes (the TEP lever's published decode steps).
DECODE_QKV_ROWS: Tuple[int, int] = (33, 448)
#: The FC2-input (SwiGLU product) amax of the checkpoint's BF16-expert layers that the TEP
#: deployment calibrated and serves with; the FC2 input has no bound that follows from the weights.
L061_FC2_AMAX: Dict[int, float] = {0: 2345.0, 61: 279.0}
#: E2M1 max (6) times E4M3 max (448): an NVFP4 global scale maps a tensor's amax onto it, and the
#: checkpoint stores the inverse (``amax / 2688``) as ``weight_scale_2`` / ``input_scale``.
NVFP4_GLOBAL_RANGE = 6.0 * 448.0
#: Elements per NVFP4 block scale.
NVFP4_BLOCK = 16
#: ``id(quant_config) -> (quant_config, layers)`` of every quant config ``construct_levers`` changed.
_L061_DONE: Dict[int, Tuple[Any, List[int]]] = {}


def l061_layers(quant_config: Any) -> Optional[List[int]]:
    """The layers whose experts ``construct_levers`` turned NVFP4 in ``quant_config``, or None."""
    entry = _L061_DONE.get(id(quant_config))
    return list(entry[1]) if entry is not None and entry[0] is quant_config else None
ROLES: Tuple[str, ...] = ("ctx", "gen", "agg")


def _items(value: Optional[str]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(part.strip().lower() for part in (value or "").split(",") if part.strip()))


def requested(environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The levers ``ENV`` names, in ``LEVERS`` order.

    Raises:
        ValueError: for a name that is not a lever.
    """
    names = _items(environ.get(ENV))
    unknown = sorted(set(names) - set(LEVERS))
    if unknown:
        raise ValueError(f"{_dispatch.TAG} dep8 {ENV}: not lossy levers {unknown}; the levers are {list(LEVERS)}")
    return tuple(name for name in LEVERS if name in names)


def role(environ: Mapping[str, str] = os.environ) -> Optional[str]:
    """The server role ``ROLE_ENV`` states, or None when unset.

    Raises:
        ValueError: for a value that is not a role.
    """
    value = (environ.get(ROLE_ENV) or "").strip().lower()
    if not value:
        return None
    if value not in ROLES:
        raise ValueError(f"{_dispatch.TAG} dep8 {ROLE_ENV}={value!r}: not one of {list(ROLES)}")
    return value


def context_mxfp8_params(environ: Mapping[str, str] = os.environ) -> Dict[str, Any]:
    """``{"min_rows", "sites"}`` of ``context_mxfp8_dense``.

    Raises:
        ValueError: for a malformed or non-positive row count, an unknown or empty site list.
    """
    from .kernels.context_mxfp8_dense import install as _install

    raw = (environ.get(CONTEXT_MXFP8_MIN_ROWS_ENV) or "").strip()
    try:
        min_rows = int(raw) if raw else _install.DEFAULT_MIN_ROWS
    except ValueError as error:
        raise ValueError(f"{_dispatch.TAG} dep8 {CONTEXT_MXFP8_MIN_ROWS_ENV}={raw!r}: not an integer") from error
    if min_rows < 1:
        raise ValueError(f"{_dispatch.TAG} dep8 {CONTEXT_MXFP8_MIN_ROWS_ENV}={min_rows}: must be positive")
    sites = _items(environ.get(CONTEXT_MXFP8_SITES_ENV)) or _install.SITES
    unknown = sorted(set(sites) - set(_install.SITES))
    if unknown:
        raise ValueError(f"{_dispatch.TAG} dep8 {CONTEXT_MXFP8_SITES_ENV}: not sites {unknown} of {list(_install.SITES)}")
    return {"min_rows": min_rows, "sites": tuple(s for s in _install.SITES if s in sites)}


def decode_rows(max_batch_size: Optional[int], spec_config: Any) -> Optional[int]:
    """The most rows a decode step of this rank can run: ``max_batch_size * (1 + max_draft_len)``;
    None when ``max_batch_size`` is unknown."""
    if not max_batch_size:
        return None
    draft = int(getattr(spec_config, "max_draft_len", 0) or 0) if spec_config is not None else 0
    return int(max_batch_size) * (1 + draft)


def context_mxfp8_refusal(server_role: Optional[str], min_rows: int, decode_reach: Optional[int]) -> Optional[str]:
    """Why ``context_mxfp8_dense`` may not run on this server, or None."""
    if server_role == "gen":
        return f"a context-server lever, and {ROLE_ENV}=gen"
    if server_role == "ctx":
        return None
    if decode_reach is None or decode_reach >= min_rows:
        return (
            f"a decode step of this server can reach {decode_reach if decode_reach is not None else 'unknown'} "
            f"rows, not below MIN_ROWS {min_rows}; set {ROLE_ENV}=ctx on a context server"
        )
    return None


def l061_fc2_amax(environ: Mapping[str, str] = os.environ) -> Dict[int, float]:
    """``{layer: FC2 amax}``: ``L061_FC2_AMAX``, or the table ``L061_FC2_AMAX_ENV`` states.

    Raises:
        ValueError: for a malformed entry or a non-positive amax.
    """
    raw = (environ.get(L061_FC2_AMAX_ENV) or "").strip()
    if not raw:
        return dict(L061_FC2_AMAX)
    table: Dict[int, float] = {}
    for item in raw.split(","):
        layer, sep, value = item.partition("=")
        try:
            if not sep:
                raise ValueError(item)
            table[int(layer)] = float(value)
        except ValueError as error:
            raise ValueError(f"{_dispatch.TAG} dep8 {L061_FC2_AMAX_ENV}: {item!r} is not <layer>=<amax>") from error
        if not table[int(layer)] > 0.0:
            raise ValueError(f"{_dispatch.TAG} dep8 {L061_FC2_AMAX_ENV}: the amax of layer {layer} must be > 0")
    return table


#: Each lever knob and the lever it belongs to (``check_knobs``).
KNOB_LEVER: Dict[str, str] = {
    CONTEXT_MXFP8_MIN_ROWS_ENV: "context_mxfp8_dense",
    CONTEXT_MXFP8_SITES_ENV: "context_mxfp8_dense",
    L061_FC2_AMAX_ENV: "l061_experts_nvfp4",
}


def check_knobs(names: Tuple[str, ...], environ: Mapping[str, str] = os.environ) -> None:
    """Refuse a lever's knob set (non-empty) while its lever is not in ``names``.

    Raises:
        ValueError: naming each such knob and its lever.
    """
    stray = [f"{knob} (lever {lever})" for knob, lever in KNOB_LEVER.items()
             if (environ.get(knob) or "").strip() and lever not in names]
    if stray:
        raise ValueError(f"{_dispatch.TAG} dep8 lossy lever knobs set without their lever in {ENV}: {stray}")


def unexclude_layer_experts(quant_config: Any, num_layers: int) -> List[int]:
    """Drop the ``exclude_modules`` entries that keep whole layers' experts out of quantization.

    The entries are first normalized as the built-in constructor normalizes them
    (``normalize_exclude_modules``: the checkpoint's bare ``layers.0.`` becomes a glob). Every entry
    that matches some layer's ``model.layers.<i>.feed_forward.experts`` is removed; returns the
    layers whose experts changed format (none on a second call).

    Raises:
        ValueError: if a removed entry was also what excluded some layer's attention, which must
            stay in the format the checkpoint stores.
    """
    from tensorrt_llm._torch.models.modeling_musespark_open import normalize_exclude_modules
    from tensorrt_llm.models.modeling_utils import QuantConfig

    patterns = normalize_exclude_modules(list(quant_config.exclude_modules or []))

    def matches(entries: List[str], name: str) -> bool:
        return bool(entries) and QuantConfig(exclude_modules=entries).is_module_excluded_from_quantization(name)

    experts = [f"model.layers.{index}.feed_forward.experts" for index in range(num_layers)]
    attention = [f"model.layers.{index}.self_attn" for index in range(num_layers)]
    kept = [entry for entry in patterns if not any(matches([entry], name) for name in experts)]
    changed = [i for i, name in enumerate(experts) if matches(patterns, name) and not matches(kept, name)]
    if [matches(kept, name) for name in attention] != [matches(patterns, name) for name in attention]:
        raise ValueError(
            f"{_dispatch.TAG} dep8 l061_experts_nvfp4: dropping {sorted(set(patterns) - set(kept))} would also "
            "change the format of some layer's attention"
        )
    quant_config.exclude_modules = kept
    return changed


def construct_levers(model_config: Any, environ: Mapping[str, str] = os.environ) -> Dict[str, Any]:
    """The construct-time levers ``ENV`` names, applied to ``model_config`` before the built-in
    constructor runs; returns what each did. Idempotent (the quant config records it).

    Raises:
        ValueError: for a malformed knob or a knob without its lever; ``l061_experts_nvfp4`` without an
            NVFP4 checkpoint that keeps whole layers' experts in BF16, or without an FC2 amax for one of them.
    """
    names = requested(environ)
    check_knobs(names, environ)
    if "l061_experts_nvfp4" not in names:
        return {}
    from tensorrt_llm.logger import logger
    from tensorrt_llm.quantization.mode import QuantAlgo

    quant_config = getattr(model_config, "quant_config", None)
    done = l061_layers(quant_config)
    if done is not None:
        return {"l061_experts_nvfp4": done}
    if quant_config is None or quant_config.quant_algo != QuantAlgo.NVFP4 or not quant_config.exclude_modules:
        raise ValueError(
            f"{_dispatch.TAG} dep8 lossy lever l061_experts_nvfp4 refused: needs an NVFP4 checkpoint that "
            f"excludes whole layers (quant_algo {getattr(quant_config, 'quant_algo', None)})"
        )
    num_layers = int(model_config.pretrained_config.num_hidden_layers)
    amax = l061_fc2_amax(environ)
    before = list(quant_config.exclude_modules)
    layers = unexclude_layer_experts(quant_config, num_layers)
    missing = [layer for layer in layers if layer not in amax]
    if not layers or missing:
        quant_config.exclude_modules = before
        raise ValueError(
            f"{_dispatch.TAG} dep8 lossy lever l061_experts_nvfp4 refused: BF16-expert layers {layers}, "
            f"no FC2 amax for {missing} ({L061_FC2_AMAX_ENV})"
        )
    _L061_DONE[id(quant_config)] = (quant_config, list(layers))
    logger.info(
        f"{_dispatch.TAG} dep8 l061_experts_nvfp4 (LOSSY LEVER): the experts of layers {layers} run NVFP4, "
        f"quantized from the BF16 checkpoint at load (FC2 amax {[amax[layer] for layer in layers]}); "
        f"exclude_modules is now {quant_config.exclude_modules}"
    )
    return {"l061_experts_nvfp4": layers}


def pre_expert_norm_amax(norm_weight: Any, hidden_size: int) -> float:
    """An upper bound on ``|RMSNorm(x)|`` of the Gemma-style pre-expert norm, the FC1 activation
    amax of a layer quantized at load: ``|x_i| <= sqrt(n) * rms(x)``, so every output element is
    at most ``sqrt(n) * max|bf16(weight + 1)|`` and no input can saturate the block scales."""
    import torch

    gain = (norm_weight.float() + 1.0).to(torch.bfloat16).float()
    return float(hidden_size**0.5 * gain.abs().max().item())


def nvfp4_quantize_weight(weight: Any) -> Tuple[Any, Any, Any]:
    """One ``[rows, cols]`` BF16 weight in the checkpoint's NVFP4 layout: ``(packed uint8 [rows,
    cols / 2], row-major E4M3 block scales [rows, cols / 16], FP32 0-d weight_scale_2 = amax /
    2688)``; dequantization is ``e2m1 * block_scale * weight_scale_2`` like the checkpoint's."""
    import torch

    rows, cols = weight.shape
    source = weight.to(device="cuda", dtype=torch.bfloat16).contiguous()
    amax = source.abs().amax().float().clamp_min(torch.finfo(torch.float32).tiny)
    global_scale = (NVFP4_GLOBAL_RANGE / amax).reshape(1)
    packed, block_scale = torch.ops.trtllm.fp4_quantize(source, global_scale, NVFP4_BLOCK, False, False)
    block_scale = block_scale.view(torch.uint8).reshape(rows, cols // NVFP4_BLOCK)
    return packed.reshape(rows, cols // 2), block_scale.view(torch.float8_e4m3fn), (amax / NVFP4_GLOBAL_RANGE).cpu().reshape([])


def l061_expert_weights(
    w13: Any,
    w2: Any,
    expert_ids: range,
    num_experts: int,
    intermediate_size: int,
    fc1_amax: float,
    fc2_amax: float,
) -> Dict[str, Any]:
    """The entries the built-in ``build_expert_weights`` yields for a quantized layer, from this
    rank's BF16 experts ``w13 [E_local, 2 I, H]`` / ``w2 [E_local, H, I]`` (already in the
    placement's order): per expert and projection an E2M1 weight, its E4M3 block scales and its
    FP32 ``weight_scale_2``, gate (``w1``) and up (``w3``) scaled separately; every expert's input
    scales ``fc1_amax / 2688`` (both FC1 halves) and ``fc2_amax / 2688`` (FC2)."""
    import torch

    entries: Dict[str, Any] = {}
    for local, expert_id in enumerate(expert_ids):
        for name, weight in (
            ("w1", w13[local, :intermediate_size]),
            ("w3", w13[local, intermediate_size:]),
            ("w2", w2[local]),
        ):
            packed, block_scale, weight_scale_2 = nvfp4_quantize_weight(weight)
            entries[f"{expert_id}.{name}.weight"] = packed
            entries[f"{expert_id}.{name}.weight_scale"] = block_scale
            entries[f"{expert_id}.{name}.weight_scale_2"] = weight_scale_2
    fc1 = torch.tensor(fc1_amax / NVFP4_GLOBAL_RANGE, dtype=torch.float32)
    fc2 = torch.tensor(fc2_amax / NVFP4_GLOBAL_RANGE, dtype=torch.float32)
    for expert_id in range(num_experts):
        entries[f"{expert_id}.w1.input_scale"] = fc1
        entries[f"{expert_id}.w3.input_scale"] = fc1
        entries[f"{expert_id}.w2.input_scale"] = fc2
    return entries


def gen_qkv_only_refusal(server_role: Optional[str]) -> Optional[str]:
    """Why ``gen_qkv_mxfp8_only`` may not run on this server, or None: generation servers only (it
    releases the BF16 QKV weights, which a context server's prefill would otherwise run)."""
    if server_role != "gen":
        return f"releases the BF16 QKV weights; needs {ROLE_ENV}=gen, got {server_role!r}"
    return None


def decode_qkv_refusal(server_role: Optional[str]) -> Optional[str]:
    """Why ``decode_qkv_mxfp8`` may not run on this server, or None."""
    if server_role == "ctx":
        return f"a decode lever, and {ROLE_ENV}=ctx"
    return None


def install_loaded_levers(shell: Any, plan: "_dispatch.Plan", environ: Mapping[str, str] = os.environ) -> Dict[str, Any]:
    """Install the levers ``ENV`` names on a shell whose weights are final; returns what each did.

    Collective (agreed over the TP group) only when a lever is named. Idempotent.

    Raises:
        ValueError: for a malformed knob or a knob without its lever, or a lever this deployment refuses (agreed).
    """
    names = requested(environ)
    check_knobs(names, environ)
    if not names:
        return {}
    done: Dict[str, Any] = {}
    server_role = role(environ)
    model_config = getattr(shell, "model_config", None)
    mapping = getattr(model_config, "mapping", None)
    text_model = shell.llm.model
    if "l061_experts_nvfp4" in names:
        layers = l061_layers(getattr(model_config, "quant_config", None))
        if layers is None:
            raise ValueError(
                f"{_dispatch.TAG} dep8 lossy lever l061_experts_nvfp4: named at load, but the shell was built "
                "without it (construct_levers)"
            )
        built = [
            index
            for index in layers
            if getattr(getattr(text_model.layers[index].feed_forward.experts, "backend", None), "has_nvfp4", False)
            or getattr(text_model.layers[index].feed_forward.experts, "has_nvfp4", False)
        ]
        if built != list(layers):
            raise ValueError(
                f"{_dispatch.TAG} dep8 lossy lever l061_experts_nvfp4: layers {layers} should run NVFP4 experts, "
                f"only {built} do"
            )
        done["l061_experts_nvfp4"] = list(layers)
    windows: Dict[Tuple[int, str], List[Tuple[int, int]]] = {}
    if "context_mxfp8_dense" in names:
        from tensorrt_llm._torch._experimental.modeling_v2._router_index import resolved_max_batch_size

        from .kernels.context_mxfp8_dense import install as _context_mxfp8

        params = context_mxfp8_params(environ)
        reach = decode_rows(resolved_max_batch_size(type(shell)), getattr(model_config, "spec_config", None))
        why = context_mxfp8_refusal(server_role, params["min_rows"], reach)
        if why is not None:
            # Refused before any collective: every rank reads the same knobs and facts.
            raise ValueError(f"{_dispatch.TAG} dep8 lossy lever context_mxfp8_dense refused: {why}")
        for index in range(len(text_model.layers)):
            for site in params["sites"]:
                windows.setdefault((index, site), []).append((params["min_rows"], _context_mxfp8.UNBOUNDED))
    if "decode_qkv_mxfp8" in names:
        why = decode_qkv_refusal(server_role)
        if why is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 lossy lever decode_qkv_mxfp8 refused: {why}")
        for index in range(1, len(text_model.layers)):  # layer 0 keeps BF16, as in the TEP lever
            windows.setdefault((index, "qkv"), []).append(DECODE_QKV_ROWS)
    if "gen_qkv_mxfp8_only" in names:
        from .kernels.context_mxfp8_dense import install as _context_mxfp8

        why = gen_qkv_only_refusal(server_role)
        if why is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 lossy lever gen_qkv_mxfp8_only refused: {why}")
        for index in range(len(text_model.layers)):
            windows.setdefault((index, "qkv"), []).append((1, _context_mxfp8.UNBOUNDED))
    if windows:
        from .kernels.context_mxfp8_dense import install as _context_mxfp8
        from .modeling import device_compute_capability

        result = _context_mxfp8.install(text_model, mapping, device_compute_capability(), windows=windows)
        for name in ("context_mxfp8_dense", "decode_qkv_mxfp8"):
            if name in names:
                done[name] = result
        if "gen_qkv_mxfp8_only" in names:
            done["gen_qkv_mxfp8_only"] = dict(result, released=_context_mxfp8.release_bf16(text_model, ("qkv",)))
    return done
