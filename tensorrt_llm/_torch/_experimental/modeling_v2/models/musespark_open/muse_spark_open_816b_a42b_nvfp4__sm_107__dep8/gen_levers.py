# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen levers: verify-step speed levers of the DFlash gen side, each on only when named.

A gen lever is not a fast path (the contract of ``levers``' lossy levers): it is in no
``dispatch.FAST_PATHS`` entry, no ``TARGET_PATHS`` composition and no ``Plan``, so the plan, the
composition log line and every gate of the accepted compositions are the same with or without it.
It is on only for a deployment whose environment names it::

    MUSESPARK_OPEN_DEP8_GEN_LEVERS=<lever>[,<lever>...]   unset or empty: no gen lever
    MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_MIN_REQUESTS=<int>  global_verify_split_kv's fewest sequences (2..; default 6)
    MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_RING=<int>          its one-term (E4M3 Q) ring depth in pages (multiple of 4; 16)
    MUSESPARK_OPEN_DEP8_GEN_ADP_REQUEST_TOKENS=<int>       kv_balanced_adp's KV tokens per request (>= 0; 68000)

The levers (lossless in kind: no new low-precision format; the AgentX parity rule's lossy levers
live in ``levers``):

* ``global_verify_split_kv`` (K1a, ``kernels/global_verify_split_kv``): on the 16 global layers'
  pure decode steps of ``MIN_REQUESTS`` (6) or more requests under DFlash (verify steps of 8 query
  rows per request) the built-in attention runs with its trtllm-gen decode FMHA call intercepted
  and replaced by ``multi_request_split_kv`` (the colleague's sm_107 TEP CuTe tcgen05 kernel,
  served on cv2b's verify steps, copied at 16 KV heads) on the call's own E4M3 Q, pool view, block
  tables and lengths. Not bitwise the built-in FMHA (E4M3 P after a 2^7 scale-up; the verify
  call's K/V append and Q quantization run flashinfer's generation preprocess). DFlash
  (``dflash7``) deployments only: named elsewhere it raises. Installed at construction (its kernel
  builds compile before any capture), collectively over the TP group like a construct fast path.
* ``a2a_verify_256`` (K2, tag ``v2s8df-k2``): the MoE rounds of 129..256 tokens per rank (DFlash
  verify steps of 17..32 requests x 8 rows) run the target's one-hop a2a protocols (``a2a_stack``
  20..256, ``a2a_decode``'s v2 1..256) instead of the stock dispatch + ``a2a_context_combine``.
  The kernels, their regions and buffers are always built for 256 tokens per rank (K2's layout,
  bitwise equal to the 128-token one on 1..128-token rounds: EP4/EP8 op matrices); without this
  lever the protocols take rounds of at most ``A2A_DEFAULT_MAX_TOKENS`` (128) tokens per rank,
  the envelope before K2.
* ``drafter_arena_inplace`` (``ops/spec/arena_relocate``): the DFlash drafter's windowed (VANILLA)
  context arena keeps each generation slot's window in place and moves a per-slot column offset,
  instead of shifting every slot's whole 2,064-column window left every verify step
  (``speculative/dflash.py`` ``WindowArenaInplace``); a slot's storage gets ``ARENA_RUNWAY``
  spare columns and is relocated to column 0 by ``arena_relocate`` when its offset passes them.
  The drafter reads the same values at the same relative columns through a one-column-stride
  view: bitwise the shifted arena's drafting. DFlash (``dflash7``) deployments only: named
  elsewhere it raises. Engages only on a windowed arena (``TRTLLM_DFLASH_WINDOWED_CTX_ARENA=1``,
  VANILLA drafter attention); otherwise the engine logs a warning and keeps the shifted arena.
* ``prep_rows``: every layer's pre-attention prep (the catalog ``preattn_prep``, already this
  target's at every row count) runs its 16-rows-per-program kernel from 33 rows on
  (``row_kernel_min_rows`` = the catalog's ``VERIFY_ROW_KERNEL_MIN_ROWS``) instead of from 513:
  the per-(row, head) grid of a 208-row verify step is 30k one-warp programs. The two kernels
  compute every row bit for bit alike (the catalog cells and its kernel-switch test).
* ``route_fused``: the MoE routing of steps above 128 rows (DFlash verify steps of 17..32 requests; this
  target's ``fast_route`` band ends at 128) runs the image's own fused ``_full_routing_kernel`` in its
  Torch-order mode (the built-in switches ``MUSESPARK_OPEN_FULL_ROUTING_ALL_BATCHES`` /
  ``_TORCH_ORDER``, set per routing method here) instead of sigmoid + bias, ``torch.topk(sorted=False)``
  and ``_routing_weights``: the same expert ids in the same order and the same weights, bit for bit
  (jobs/s8gvb/route_bench.py), in one launch.
* ``router_pool_overlap_512`` (construct): ``router_pool_overlap``'s band (the router and top-8 on the side
  stream beside the pool and pre-expert quant) from 1..128 to 1..512 local rows (``moe.OVERLAP_LARGE_MAX_ROWS``),
  so DFlash verify steps of 17..64 requests overlap them too, as the built-in does under xiaow's
  ``MUSESPARK_OPEN_LARGE_PREPARE_OVERLAP`` (inert there under DEP8). Placement only: the same kernels on the
  same rows, bitwise the one-stream chain. Needs the ``router_pool_overlap`` fast path (raises otherwise).
* ``expert_tactic_rows`` (load, after ``expert_tactics``): the dispatched-row spans named by
  ``MUSESPARK_OPEN_DEP8_EXPERT_TACTIC_ROWS`` (``<first>-<last>:<tile>,<config>``, ``;``-separated) take that
  tactic instead of their tuning bucket's, on every flat MoE layer (``ExpertTactics.overrides``; the one-hop
  dispatch's metadata and the expert call both read ``tactic(rows)``). For the decode hump of 9..15 requests
  per rank (bucket 64 names tile 16 up to 1,016 dispatched rows). Checked at load on every rank, refusal
  agreed: each pair listed by the runner at every multiple of 8 in its span and its tile one the dispatch
  writes. Lossless only for a pair measured bitwise the bucket's tactic at those rows (the lab bench); the
  lever does not check bits.
* ``kv_balanced_adp`` (construct; attention DP only): the attention-DP request placement (the engine's
  ``DefaultADPRouter``) places by step cost instead of by request count (``scheduler/adp_router.py``
  ``set_step_cost_placement``): a rank's load is the KV its active requests hold (prompt + generated tokens) plus
  ``ADP_REQUEST_TOKENS_ENV`` (68,000) tokens per request, the served DFlash verify step's per-request cost over its
  per-busiest-rank-KV-token cost (D2x 995857: 0.182 ms per request, 2.67 ms per M tokens; GEN_WALL.md section 1), and
  each new request goes, longest first, to the least-loaded rank below ``max_num_active_requests``. The default
  placement fills the ranks with the fewest requests and leaves the busiest rank at 1.17-1.22x the mean KV, which sets
  the K1a step and the KV wall. Placement only: no request, kernel or arithmetic changes; the router stays a
  ``DefaultADPRouter`` (the light broadcast's router check). Ignored by a server whose configuration selects another
  router (conversation affinity, KV-cache-aware routing): only ``DefaultADPRouter`` reads it.
* ``drafter_conv_fused`` (``ops/spec/dflash2_block_conv``, the colleague's TEP entry copied): the DFlash 2
  drafter's block convolutions (4 per drafter layer, 20 per verify step) run as one Triton launch each
  instead of the image's torch chain of ~8 elementwise launches, bitwise (the op rounds where the chain
  rounds). Installed by replacing ``modeling_dflash.dflash2_grouped_conv`` (the module function every
  ``DFlash2BlockConv._convolve`` calls) for every call the op takes; others run the original. DFlash
  (``dflash7``) deployments only.
* ``drafter_topk_fused`` (``ops/spec/vocab_topk``): the DFlash 2 selector's top-16 over the drafter's full-
  vocabulary logits (``7 x B`` rows x 202,048 per verify step under attention DP) in two Triton launches
  instead of PyTorch's multi-block radix select; bit for bit ``torch.topk`` (values and indices, ties in its
  bitonic-sort order). Installed through
  ``speculative/dflash.py`` ``set_draft_topk``. DFlash (``dflash7``) deployments only.
* ``softcap_fused`` (``ops/head/softcap``, campaign C2b): the logits epilogue of ``MuseSparkOpenLogitsProcessor``
  (the base processor's FP32 cast -- a non-vectorized copy of ``[rows, 202,048]`` -- then ``* multiplier``, ``/ soft_cap``,
  ``tanh``, ``soft_cap *``) runs as the one-kernel ``softcap`` op, bitwise the five-op chain on every BF16 value. Under
  DFlash the composition leaves ``fused_softcap`` out because the drafter scores its drafts through the target's head AND
  its logits processor (a parallel-draft mode hands the drafter the target's processor): bitwise, the op changes neither,
  so this lever brings it back for both calls of a verify step (target 8 x B rows, drafter 7 x B). The patched forward is
  the base processor's row selection and head call verbatim, then the op -- so it composes with
  ``vocab_parallel_head_dflash`` (whose head returns the raw BF16 full-vocabulary logits) as with the full head.
  Installed on the processor class (process-wide; the gen role only); a re-classed processor keeps its own path. DFlash
  (``dflash7``) deployments only.

``global_verify_split_kv``'s two parameters (only with the lever named; set without it, they raise): the fewest
sequences of a verify step it takes (the decision is per CUDA-graph batch size, at capture: the kernel needs 2, the
measured crossover at uniform 32k / 136k contexts is 6 / 2; with heavy-tailed contexts one long sequence on a rank of a
few requests is the case to take), and the ring depth of the served one-term build (``multi_request_split_kv.configure``,
the colleague's ``split_kv_deep_rings``: 20 is bitwise 16 and -3..-7 % per layer at 512k-1M contexts on sm107).

An unknown lever raises; nothing is silently ignored. A process with no gen lever named runs no
gen lever code and no collective here.

The memory levers (``mem_levers``; lossless: they move or drop bytes, never change arithmetic beyond the stated
class) give gen-rank memory back to the KV cache:

* ``free_stale_attn_scales`` (construct, ``construct_mem_levers``): the stale uint8 NVFP4 block scales left on the
  BF16 ``self_attn.qkv_proj`` / ``o_proj`` of every layer by the quant-config exclusion (0.79 GiB per rank).
* ``vocab_parallel_embed`` (load, ``load_gen_levers``): the token table's vocab shard per rank in MNNVL memory, read in
  place over NVLink (+2.7 GiB per rank); the drafter shares the module. A copy: bitwise the built-in embedding. (Withdrawn
  on 11-06 for a non-bitwise pair check; the cause was the image's DLPack typing of BF16 as float16, fixed by typing
  the segments through bytes, ``kernels/vocab_parallel_embed`` ``typed_segments``.)
* ``vocab_parallel_head_dflash`` (load, ``load_gen_levers``; ``dflash7`` only): the S8 vocab-parallel head
  collective as the LM head the target and the DFlash drafter share, raw BF16 out (bitwise the built-in head
  GEMM at the certified row counts; +2.7 GiB per rank).
* ``drafter_tp8`` (post-load, ``load_gen_levers(stage="post")``, once the drafter's weights are loaded; ``dflash7``
  only): the DFlash drafter's ``mem_levers.DRAFTER_TP8_SITES`` projections column-split over the eight ranks
  (``kernels/adp_column_linear``: the head's collective with 256 slot rows per round), bitwise where the built-in
  GEMM has no split-K; the DFlash worker makes a rank that drafts nothing take part with 0 rows.
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Tuple

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_GEN_LEVERS"

#: Every gen lever, in install order.
LEVERS: Tuple[str, ...] = ("global_verify_split_kv", "a2a_verify_256", "drafter_arena_inplace", "prep_rows", "route_fused",
                            "router_pool_overlap_512", "expert_tactic_rows", "drafter_conv_fused",
                            "drafter_topk_fused", "kv_balanced_adp", "free_stale_attn_scales", "vocab_parallel_embed",
                            "vocab_parallel_head_dflash", "drafter_tp8", "softcap_fused")
#: The one-hop a2a protocols' round envelope without ``a2a_verify_256`` (tokens per rank; the pre-K2 envelope).
A2A_DEFAULT_MAX_TOKENS = 128
#: The speculative key ``global_verify_split_kv`` needs (``dispatch.speculation_of`` of DFlash, 7 drafts).
DFLASH_KEY = "dflash7"
#: Spare columns per drafter arena slot under ``drafter_arena_inplace`` (a slot relocates about once
#: per ARENA_RUNWAY / accepted-tokens-per-step verify steps; +12 % arena memory at the 2,064-column window).
ARENA_RUNWAY = 256
MIN_REQUESTS_ENV = "MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_MIN_REQUESTS"
RING_ENV = "MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_RING"
ADP_REQUEST_TOKENS_ENV = "MUSESPARK_OPEN_DEP8_GEN_ADP_REQUEST_TOKENS"
#: kv_balanced_adp's KV tokens per request: the served verify step's 0.182 ms per request / 2.67 ms per M tokens.
ADP_REQUEST_TOKENS = 68_000


def _items(value) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(part.strip().lower() for part in (value or "").split(",") if part.strip()))


def requested(environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The gen levers ``ENV`` names, in ``LEVERS`` order.

    Raises:
        ValueError: for a name that is not a gen lever.
    """
    names = _items(environ.get(ENV))
    unknown = sorted(set(names) - set(LEVERS))
    if unknown:
        raise ValueError(f"{_dispatch.TAG} dep8 {ENV}: not gen levers {unknown}; the gen levers are {list(LEVERS)}")
    return tuple(name for name in LEVERS if name in names)


def enabled(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Whether ``ENV`` names the gen lever ``name``."""
    if name not in LEVERS:
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever {name!r} does not exist; the gen levers are {list(LEVERS)}")
    return name in requested(environ)


def a2a_round_max(kernel_max: int, environ: Mapping[str, str] = os.environ) -> int:
    """The largest round (tokens per rank) a one-hop a2a protocol takes, given its kernels' ``kernel_max``:
    all of it with ``a2a_verify_256``, else at most ``A2A_DEFAULT_MAX_TOKENS``."""
    kernel_max = int(kernel_max)
    if enabled("a2a_verify_256", environ):
        return kernel_max
    return min(kernel_max, A2A_DEFAULT_MAX_TOKENS)


def _int_env(environ: Mapping[str, str], name: str) -> Optional[int]:
    raw = (environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{_dispatch.TAG} dep8 {name}={raw!r}: not an integer") from None


def verify_params(environ: Mapping[str, str] = os.environ) -> dict:
    """``{"min_requests", "ring"}`` of ``global_verify_split_kv`` (None = the kernel module's default).

    Raises:
        ValueError: a malformed value, min_requests < 2, a ring that is not a positive multiple of 4, or either set
            while ``global_verify_split_kv`` is not named.
    """
    min_requests, ring = _int_env(environ, MIN_REQUESTS_ENV), _int_env(environ, RING_ENV)
    if min_requests is not None and min_requests < 2:
        raise ValueError(f"{_dispatch.TAG} dep8 {MIN_REQUESTS_ENV}={min_requests}: the kernel needs >= 2 sequences")
    if ring is not None and (ring <= 0 or ring % 4):
        raise ValueError(f"{_dispatch.TAG} dep8 {RING_ENV}={ring}: a positive multiple of 4 pages")
    if (min_requests is not None or ring is not None) and not enabled("global_verify_split_kv", environ):
        raise ValueError(f"{_dispatch.TAG} dep8 {MIN_REQUESTS_ENV} / {RING_ENV} set without the gen lever "
                         "global_verify_split_kv")
    return {"min_requests": min_requests, "ring": ring}


def adp_request_tokens(environ: Mapping[str, str] = os.environ) -> Optional[int]:
    """``kv_balanced_adp``'s KV tokens per request (``ADP_REQUEST_TOKENS`` unless ``ADP_REQUEST_TOKENS_ENV`` sets it);
    None when the lever is not named.

    Raises:
        ValueError: a malformed or negative value, or the value set while ``kv_balanced_adp`` is not named.
    """
    value = _int_env(environ, ADP_REQUEST_TOKENS_ENV)
    named = enabled("kv_balanced_adp", environ)
    if value is not None and not named:
        raise ValueError(f"{_dispatch.TAG} dep8 {ADP_REQUEST_TOKENS_ENV} set without the gen lever kv_balanced_adp")
    if value is not None and value < 0:
        raise ValueError(f"{_dispatch.TAG} dep8 {ADP_REQUEST_TOKENS_ENV}={value}: a non-negative token count")
    if not named:
        return None
    return ADP_REQUEST_TOKENS if value is None else value


def construct_gen_levers(text_model: Any, model_config: Any, plan: Any, environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The construct-time gen levers ``ENV`` names, on the adopted text model (after the plan's construct
    installers). Returns the names it installed; logs one INFO line when any is named.

    Raises:
        ValueError: for an unknown lever; ``global_verify_split_kv`` named on a deployment that is not
            DFlash with 7 drafts, or refused by its installer (agreed over the TP group).
    """
    names = requested(environ)
    params = verify_params(environ)
    row_overrides(environ)  # a malformed value or the value without its lever raises at construction
    request_tokens = adp_request_tokens(environ)  # likewise
    if not names:
        return ()
    installed = []
    if "global_verify_split_kv" in names:
        spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
        if spec != DFLASH_KEY:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever global_verify_split_kv needs DFlash with 7 drafts ({DFLASH_KEY}); "
                f"this deployment's speculation is {spec!r}"
            )
        from . import layers as _layers

        if params["ring"] is not None:
            from .ops.attention import multi_request_split_kv as _mr

            _mr.configure(sm107_stages=params["ring"])
        kwargs = {} if params["min_requests"] is None else {"min_requests": params["min_requests"]}
        _layers.install_global_verify_split_kv(text_model, plan, **kwargs)
        installed.append("global_verify_split_kv")
    if "drafter_arena_inplace" in names:
        install_drafter_arena_inplace(model_config)
        installed.append("drafter_arena_inplace")
    if "prep_rows" in names:
        install_prep_rows(text_model)
        installed.append("prep_rows")
    if "route_fused" in names:
        install_route_fused(text_model)
        installed.append("route_fused")
    if "router_pool_overlap_512" in names:
        install_router_pool_overlap_512(text_model)
        installed.append("router_pool_overlap_512")
    if "drafter_conv_fused" in names:
        install_drafter_conv_fused(model_config)
        installed.append("drafter_conv_fused")
    if "drafter_topk_fused" in names:
        install_drafter_topk_fused(model_config)
        installed.append("drafter_topk_fused")
    if "kv_balanced_adp" in names:
        install_kv_balanced_adp(model_config, request_tokens)
        installed.append("kv_balanced_adp")
    if "softcap_fused" in names:
        install_softcap_fused(model_config)
        installed.append("softcap_fused")
    logger.info(
        f"{_dispatch.TAG} dep8 gen levers ({ENV}): named {list(names)}; installed at construction {installed} "
        f"(verify split-KV min_requests {params['min_requests'] or 'default'}, ring {params['ring'] or 'default'}); "
        f"a2a round envelope {a2a_round_max(256, environ)} tokens per rank (GEN LEVER, not a fast path)"
    )
    return tuple(installed)


def install_kv_balanced_adp(model_config: Any, request_tokens: int) -> None:
    """Turn on the engine router's step-cost placement in this process (``kv_balanced_adp``).

    Raises:
        ValueError: the deployment is not attention DP (there is no attention-DP placement to change).
    """
    mapping = getattr(model_config, "mapping", None)
    if mapping is None or not getattr(mapping, "enable_attention_dp", False):
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever kv_balanced_adp needs attention DP")
    from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as _adp_router

    _adp_router.set_step_cost_placement(int(request_tokens))
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever kv_balanced_adp: attention-DP placement by step cost (held KV tokens + "
        f"{int(request_tokens)} tokens per request) in DefaultADPRouter (GEN LEVER, not a fast path)"
    )


def install_drafter_arena_inplace(model_config: Any) -> None:
    """``drafter_arena_inplace``: hand ``speculative/dflash.py`` the in-place windowed arena with this
    target's relocation op (process-wide; read when the drafter arena is allocated, at the first
    forward).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_arena_inplace needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from tensorrt_llm._torch.speculative import dflash as _dflash

    from .ops.spec.arena_relocate import arena_relocate

    _dflash.set_window_arena_inplace(
        arena_relocate, ARENA_RUNWAY, source=f"{_dispatch.TAG} dep8 gen lever drafter_arena_inplace"
    )


def install_prep_rows(text_model: Any) -> int:
    """``prep_rows``: set the catalog ``preattn_prep`` kernel switch on every attention module that runs
    the op (``Dep8Attention._d8_prep``). Returns how many.

    Raises:
        ValueError: when no attention module of the model runs the op (the lever would do nothing).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        VERIFY_ROW_KERNEL_MIN_ROWS,
    )

    count = 0
    for layer in getattr(text_model, "layers", ()):
        attention = getattr(layer, "self_attn", None)
        if getattr(attention, "_d8_prep", None) is not None:
            attention._d8_prep_min_rows = VERIFY_ROW_KERNEL_MIN_ROWS
            count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever prep_rows: no attention module runs preattn_prep "
            "(the composition has no prep fast path)"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever prep_rows: {count} attention modules run preattn_prep's 16-row "
        f"kernel from {VERIFY_ROW_KERNEL_MIN_ROWS + 1} rows (GEN LEVER, bitwise the per-row kernel)"
    )
    return count


def install_router_pool_overlap_512(text_model: Any) -> int:
    """``router_pool_overlap_512``: every flat MoE layer that runs ``router_pool_overlap`` (its side stream set)
    overlaps up to ``moe.OVERLAP_LARGE_MAX_ROWS`` local rows. Returns how many.

    Raises:
        ValueError: when no MoE layer runs ``router_pool_overlap`` (the lever would do nothing).
    """
    from .moe import OVERLAP_LARGE_MAX_ROWS, Dep8MoE

    count = 0
    for layer in getattr(text_model, "layers", ()):
        moe = getattr(layer, "feed_forward", None)
        if isinstance(moe, Dep8MoE) and moe._d8_overlap is not None:
            moe._d8_overlap_max_rows = OVERLAP_LARGE_MAX_ROWS
            count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever router_pool_overlap_512: no MoE layer runs router_pool_overlap "
            "(the composition has no overlap fast path)"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever router_pool_overlap_512: {count} MoE layers overlap the router with the "
        f"pool at 1..{OVERLAP_LARGE_MAX_ROWS} local rows (GEN LEVER, placement only, bitwise)"
    )
    return count


def row_overrides(environ: Mapping[str, str] = os.environ) -> tuple:
    """The spans of ``expert_tactic_rows`` (``table.ROW_OVERRIDES_ENV``); () when the lever is not named.

    Raises:
        ValueError: a malformed value, the lever named without spans, or spans without the lever.
    """
    from .kernels.expert_tactics.table import ROW_OVERRIDES_ENV, parse_row_overrides

    spans = parse_row_overrides(environ.get(ROW_OVERRIDES_ENV, ""))
    named = "expert_tactic_rows" in requested(environ)
    if named and not spans:
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows needs {ROW_OVERRIDES_ENV}")
    if spans and not named:
        raise ValueError(f"{_dispatch.TAG} dep8 {ROW_OVERRIDES_ENV} set without the gen lever expert_tactic_rows")
    return spans


def install_expert_tactic_rows(shell: Any, environ: Mapping[str, str] = os.environ) -> int:
    """``expert_tactic_rows``: every flat MoE layer's expert tactics take the named row spans (idempotent).
    Collective over the TP group (the check runs on every rank, the refusal agreed). Returns how many layers.

    Raises:
        ValueError: no layer has expert tactics installed, or a span the served call cannot take
            (``table.check_row_overrides``).
    """
    import dataclasses

    from .kernels.a2a_stack import transport as _transport
    from .kernels.expert_tactics.table import check_row_overrides
    from .kernels.flat_moe import expert_arguments
    from .moe import Dep8MoE

    spans = row_overrides(environ)
    moes = [layer.feed_forward for layer in shell.llm.model.layers if isinstance(layer.feed_forward, Dep8MoE)]
    moes = [moe for moe in moes if moe._d8_tactics is not None]
    if moes and all(moe._d8_tactics.overrides == spans for moe in moes):
        return len(moes)

    def install():
        if not moes:
            raise ValueError(f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows: no layer has expert tactics")
        checked: dict = {}
        refusals = []
        for moe in moes:
            arguments = expert_arguments(moe.experts.backend)
            geometry = (moe.expert_hidden_size, moe.top_k) + tuple(
                (name, int(value)) for name, value in sorted(arguments.items()) if isinstance(value, (bool, int))
            )
            if geometry not in checked:
                checked[geometry] = check_row_overrides(arguments, moe.expert_hidden_size, moe.top_k, spans,
                                                        tuple(_transport.TILES))
            refusals.extend(checked[geometry])
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows cannot serve: " + "; ".join(sorted(set(refusals))))
        for moe in moes:
            moe._d8_tactics = dataclasses.replace(moe._d8_tactics, overrides=spans)
        return len(moes)

    count = _dispatch.agreed_install(_weights_mapping(shell), install)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows: {count} flat MoE layers take "
        + ", ".join(f"rows {a}-{b} -> {list(t)}" for a, b, t in spans)
        + " (GEN LEVER; lossless only where the lab bench measured the pair bitwise the bucket's tactic)"
    )
    return count


def _weights_mapping(shell: Any):
    from .weights import _mapping

    return _mapping(shell)


def install_route_fused(text_model: Any) -> int:
    """``route_fused``: turn on the image routing method's fused Torch-order path above 128 rows on every
    MoE layer (``feed_forward.experts.routing_method``). Returns how many.

    Raises:
        ValueError: when a MoE layer's routing method lacks the built-in switches, or no layer has one.
    """
    count = 0
    for index, layer in enumerate(getattr(text_model, "layers", ())):
        experts = getattr(getattr(layer, "feed_forward", None), "experts", None)
        routing = getattr(experts, "routing_method", None)
        if routing is None:
            continue
        if not (hasattr(routing, "_full_routing_all_batches") and hasattr(routing, "_full_routing_torch_order")):
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever route_fused: layer {index}'s routing method "
                f"{type(routing).__name__} has no fused large-batch switches"
            )
        routing._full_routing_all_batches = True
        routing._full_routing_torch_order = True
        count += 1
    if not count:
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever route_fused: the model has no MoE routing method")
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever route_fused: {count} MoE routing methods route steps above 128 rows "
        "with the fused Torch-order kernel (GEN LEVER, bitwise the torch.topk path)"
    )
    return count


def install_drafter_conv_fused(model_config: Any) -> None:
    """``drafter_conv_fused``: route the image drafter's ``dflash2_grouped_conv`` through this target's
    ``dflash2_block_conv`` for every call it takes (process-wide, idempotent).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_conv_fused needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from tensorrt_llm._torch.models import modeling_dflash as _md

    from .ops.spec.dflash2_block_conv import dflash2_block_conv

    original = getattr(_md.dflash2_grouped_conv, "_d8_original", _md.dflash2_grouped_conv)

    def fused(hidden_states, delta, base_kernel, block_size, group_size):
        try:
            dflash2_block_conv.is_valid(hidden_states, delta, base_kernel, block_size, group_size)
        except AssertionError:
            return original(hidden_states, delta, base_kernel, block_size, group_size)
        return dflash2_block_conv(hidden_states, delta, base_kernel, block_size, group_size)

    fused._d8_original = original
    _md.dflash2_grouped_conv = fused
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_conv_fused: the drafter's dflash2_grouped_conv runs the "
        "dflash2_block_conv Triton launch (GEN LEVER, bitwise the torch chain)"
    )


def install_drafter_topk_fused(model_config: Any) -> None:
    """``drafter_topk_fused``: hand ``speculative/dflash.py`` this target's exact full-vocabulary top-k.

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_topk_fused needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    import torch

    from tensorrt_llm._torch.speculative import dflash as _dflash

    from .ops.spec.vocab_topk import vocab_topk

    def topk(logits, k):
        try:
            vocab_topk.is_valid(logits, k)
        except ValueError:
            return torch.topk(logits, k, dim=-1)
        return vocab_topk(logits, k)

    _dflash.set_draft_topk(topk, source=f"{_dispatch.TAG} dep8 gen lever drafter_topk_fused")
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_topk_fused: the DFlash 2 selector's full-vocabulary top-16 runs "
        "vocab_topk (GEN LEVER, bitwise torch.topk)"
    )


def construct_mem_levers(text_model: Any, model_config: Any, environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The construct-time memory levers ``ENV`` names (``mem_levers``), on the adopted text model; the names it
    applied. Also refuses, at construction, a load-time memory lever the deployment cannot take.

    Raises:
        ValueError: ``vocab_parallel_head_dflash`` named on a deployment that is not DFlash with 7 drafts.
    """
    names = requested(environ)
    for lever in ("vocab_parallel_head_dflash", "drafter_tp8"):
        if lever not in names:
            continue
        spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
        if spec != DFLASH_KEY:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever {lever} needs DFlash with 7 drafts ({DFLASH_KEY}); "
                f"this deployment's speculation is {spec!r}"
            )
    done = []
    if "free_stale_attn_scales" in names:
        from . import mem_levers as _mem

        freed = _mem.free_stale_attn_scales(text_model)
        done.append("free_stale_attn_scales")
        logger.info(
            f"{_dispatch.TAG} dep8 gen lever free_stale_attn_scales: unregistered the stale uint8 weight_scale of "
            f"{freed['modules']} unquantized Linear modules ({freed['bytes'] / 2**30:.3f} GiB on device now; "
            "0 if not yet materialized) (GEN LEVER, not a fast path)"
        )
    return tuple(done)


def load_gen_levers(shell: Any, environ: Mapping[str, str] = os.environ, stage: str = "load") -> Tuple[str, ...]:
    """The load-time memory levers ``ENV`` names (``mem_levers``), after the plan's load-hook fast paths; the names
    installed now (an already installed lever is skipped: idempotent). ``stage`` "load" (the target's
    ``load_weights``) or "post" (the post-load walk, after the drafter's weights): ``drafter_tp8`` installs only at
    "post". Collective over the TP group when a load-time lever is named: every rank calls this at the same point."""
    if stage not in ("load", "post"):
        raise ValueError(f"{_dispatch.TAG} dep8 load_gen_levers: stage {stage!r}")
    names = requested(environ)
    done = []
    if "expert_tactic_rows" in names and install_expert_tactic_rows(shell, environ):
        done.append("expert_tactic_rows")
    if {"vocab_parallel_head_dflash", "vocab_parallel_embed", "drafter_tp8"} & set(names):
        from . import mem_levers as _mem

        if "vocab_parallel_head_dflash" in names and _mem.install_vocab_parallel_head_dflash(shell) is not None:
            done.append("vocab_parallel_head_dflash")
        if "vocab_parallel_embed" in names and _mem.install_vocab_parallel_embed(shell) is not None:
            done.append("vocab_parallel_embed")
        if stage == "post" and "drafter_tp8" in names and _mem.install_drafter_tp8(shell) is not None:
            done.append("drafter_tp8")
    return tuple(done)


def install_softcap_fused(model_config: Any) -> None:
    """``softcap_fused``: ``MuseSparkOpenLogitsProcessor`` (the target's processor, shared with the DFlash drafter) runs
    the base processor's row selection and head call verbatim, then the ``softcap`` op instead of the FP32 cast and the
    four-op epilogue (process-wide, idempotent). The head may be the full head or ``vocab_parallel_head_dflash``'s
    (raw BF16 full-vocabulary logits either way).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever softcap_fused needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    import torch

    from tensorrt_llm._torch.models import modeling_musespark_open as _mso
    from tensorrt_llm._utils import nvtx_range

    from .ops.head.softcap import softcap

    cls = _mso.MuseSparkOpenLogitsProcessor
    if getattr(cls, "_d8_softcap_fused", False):
        return
    original = cls.forward

    def fused_forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
        # Only the built-in class itself: a processor the dep8 fast paths re-classed keeps its own path (which may call
        # this class's forward explicitly: no recursion through the lever).
        if type(self) is not cls:
            return original(self, hidden_states, lm_head, attn_metadata, return_context_logits)
        # The base LogitsProcessor.forward's selection and head call, statement for statement, without its FP32 cast
        # (folded into the softcap op, which reads the BF16 logits).
        with nvtx_range("LogitsProcessor"):
            if not return_context_logits:
                if attn_metadata is not None:
                    last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                    hidden_states = hidden_states[last_tokens]
                else:
                    hidden_states = hidden_states[-1]
            logits = lm_head(hidden_states)
        return softcap(logits, self.logit_multiplier, self.soft_cap)

    fused_forward._d8_original = original
    cls.forward = fused_forward
    cls._d8_softcap_fused = True
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever softcap_fused: the logits epilogue of MuseSparkOpenLogitsProcessor (target and "
        "DFlash drafter calls) runs the one-kernel softcap op (GEN LEVER, bitwise the five-op chain)"
    )
