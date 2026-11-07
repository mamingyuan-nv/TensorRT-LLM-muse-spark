# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen levers: verify-step speed levers of the DFlash gen side, each on only when named.

A gen lever is not a fast path (the contract of ``levers``' lossy levers): it is in no
``dispatch.FAST_PATHS`` entry, no ``TARGET_PATHS`` composition and no ``Plan``, so the plan, the
composition log line and every gate of the accepted compositions are the same with or without it.
It is on only for a deployment whose environment names it::

    MUSESPARK_OPEN_DEP8_GEN_LEVERS=<lever>[,<lever>...]   unset or empty: no gen lever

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

An unknown lever raises; nothing is silently ignored. A process with no gen lever named runs no
gen lever code and no collective here.

The memory levers (``mem_levers``; lossless: they move or drop bytes, never change arithmetic beyond the stated
class) give gen-rank memory back to the KV cache:

* ``free_stale_attn_scales`` (construct, ``construct_mem_levers``): the stale uint8 NVFP4 block scales left on the
  BF16 ``self_attn.qkv_proj`` / ``o_proj`` of every layer by the quant-config exclusion (0.79 GiB per rank).
* ``vocab_parallel_embed`` (load, ``load_gen_levers``): the token table's vocab shard per rank in MNNVL memory,
  read in place over NVLink (bitwise; +2.7 GiB per rank).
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
from typing import Any, Mapping, Tuple

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_GEN_LEVERS"

#: Every gen lever, in install order.
LEVERS: Tuple[str, ...] = ("global_verify_split_kv", "a2a_verify_256", "free_stale_attn_scales",
                           "vocab_parallel_embed", "vocab_parallel_head_dflash", "drafter_tp8")
#: The one-hop a2a protocols' round envelope without ``a2a_verify_256`` (tokens per rank; the pre-K2 envelope).
A2A_DEFAULT_MAX_TOKENS = 128
#: The speculative key ``global_verify_split_kv`` needs (``dispatch.speculation_of`` of DFlash, 7 drafts).
DFLASH_KEY = "dflash7"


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


def construct_gen_levers(text_model: Any, model_config: Any, plan: Any, environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The construct-time gen levers ``ENV`` names, on the adopted text model (after the plan's construct
    installers). Returns the names it installed; logs one INFO line when any is named.

    Raises:
        ValueError: for an unknown lever; ``global_verify_split_kv`` named on a deployment that is not
            DFlash with 7 drafts, or refused by its installer (agreed over the TP group).
    """
    names = requested(environ)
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

        _layers.install_global_verify_split_kv(text_model, plan)
        installed.append("global_verify_split_kv")
    logger.info(
        f"{_dispatch.TAG} dep8 gen levers ({ENV}): named {list(names)}; installed at construction {installed}; "
        f"a2a round envelope {a2a_round_max(256, environ)} tokens per rank (GEN LEVER, not a fast path)"
    )
    return tuple(installed)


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
    if {"vocab_parallel_head_dflash", "vocab_parallel_embed", "drafter_tp8"} & set(names):
        from . import mem_levers as _mem

        if "vocab_parallel_head_dflash" in names and _mem.install_vocab_parallel_head_dflash(shell) is not None:
            done.append("vocab_parallel_head_dflash")
        if "vocab_parallel_embed" in names and _mem.install_vocab_parallel_embed(shell) is not None:
            done.append("vocab_parallel_embed")
        if stage == "post" and "drafter_tp8" in names and _mem.install_drafter_tp8(shell) is not None:
            done.append("drafter_tp8")
    return tuple(done)
