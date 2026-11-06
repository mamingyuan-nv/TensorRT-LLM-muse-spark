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

Every lever here is one the sm107 TEP target of this model engages in its AgentX deployment
(the comparison's parity rule allows exactly those):

* ``context_mxfp8_dense`` (``kernels.context_mxfp8_dense``): the qkv+gate, o_proj, pooler and
  unpooler GEMMs of calls of at least ``MIN_ROWS`` rows on the Rubin MXFP8 GEMM. A context-server
  lever: it needs ``MUSESPARK_OPEN_DEP8_SERVER_ROLE=ctx``, or a deployment whose decode step
  cannot reach ``MIN_ROWS`` rows (``max_batch_size * (1 + max_draft_len)`` below it), and is
  refused on a ``gen`` server (it would only cost memory there).

An unknown lever, role, site or a malformed number raises; nothing is silently ignored. The
installs run from ``weights.install_loaded_features`` after the plan's load-hook fast paths,
collectively and idempotently like them. A process with no lever named runs no lever code and
no collective here.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Tuple

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_LOSSY_LEVERS"
ROLE_ENV = "MUSESPARK_OPEN_DEP8_SERVER_ROLE"
CONTEXT_MXFP8_MIN_ROWS_ENV = "MUSESPARK_OPEN_DEP8_CONTEXT_MXFP8_MIN_ROWS"
CONTEXT_MXFP8_SITES_ENV = "MUSESPARK_OPEN_DEP8_CONTEXT_MXFP8_SITES"

#: Every lever, in install order.
LEVERS: Tuple[str, ...] = ("context_mxfp8_dense",)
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


def install_loaded_levers(shell: Any, plan: "_dispatch.Plan", environ: Mapping[str, str] = os.environ) -> Dict[str, Any]:
    """Install the levers ``ENV`` names on a shell whose weights are final; returns what each did.

    Collective (agreed over the TP group) only when a lever is named. Idempotent.

    Raises:
        ValueError: for a malformed knob, or a lever this deployment refuses (agreed).
    """
    names = requested(environ)
    if not names:
        return {}
    done: Dict[str, Any] = {}
    server_role = role(environ)
    model_config = getattr(shell, "model_config", None)
    mapping = getattr(model_config, "mapping", None)
    text_model = shell.llm.model
    if "context_mxfp8_dense" in names:
        from tensorrt_llm._torch._experimental.modeling_v2._router_index import resolved_max_batch_size

        from .kernels.context_mxfp8_dense import install as _context_mxfp8

        params = context_mxfp8_params(environ)
        reach = decode_rows(resolved_max_batch_size(type(shell)), getattr(model_config, "spec_config", None))
        why = context_mxfp8_refusal(server_role, params["min_rows"], reach)
        if why is not None:
            # Refused before any collective: every rank reads the same knobs and facts.
            raise ValueError(f"{_dispatch.TAG} dep8 lossy lever context_mxfp8_dense refused: {why}")
        from .modeling import device_compute_capability

        done["context_mxfp8_dense"] = _context_mxfp8.install(
            text_model, mapping, device_compute_capability(), min_rows=params["min_rows"], sites=params["sites"]
        )
    return done
