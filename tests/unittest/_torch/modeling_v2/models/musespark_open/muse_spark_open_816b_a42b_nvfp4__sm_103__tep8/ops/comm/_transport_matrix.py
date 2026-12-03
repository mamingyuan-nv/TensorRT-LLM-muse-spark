# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transport segments of the sm_103 TEP8 target, byte for byte and timed, over 8..1024 rows (lab-run).

    srun -N1 --ntasks-per-node=4 --mpi=pmix python3 _transport_matrix.py --out DIR            (TP4, one tray)
    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _transport_matrix.py --out DIR            (TP8, two trays)

Not collected by pytest (leading underscore): an MPI world of one rank per GPU is one TP group. Run under the
F11 environment (``MUSESPARK_OPEN_SM103_TEP8_F11=1`` and the F11 recipe's switches, ``TRTLLM_ENABLE_PDL=1``):
the modules read their served configuration from it at import.

Each segment has a reference (what the target runs) and a counterpart that must give the same bytes; both are
segment objects of ``_transport_harness`` (``inputs``, ``set_inputs``, ``__call__`` -> outputs, ``clean``,
``align``). Inputs are random, a pure function of (seed, segment, rank, rows, variant); variant A is plain normal
data, variant B adds exact and negative zeros, larger magnitudes and (finalize) invalid slots. Tensors every rank
holds alike in the model (the residual, norm weights, routing weights) are generated alike on every rank.

* ``finalize``: the fused expert finalize + all-reduce. Reference: the built-in ``FinalizeIpcWorkspace.finalize``
  (fabric workspace at TP8, IPC at TP4; ``finalize_chunked`` above 128 rows). Counterpart: the target's
  ``FinalizeTransportWorkspace`` (``finalize_transport``: TP8 layout ``TP8_MAX_TOKENS``, the F11 recipe's 128;
  TP4 16 rows plus the 32-row wide workspace). Output: the BF16 ``[rows, 4096]`` sum.
* ``hop8``: the post-attention hop, 1..8 rows. Reference: ``PostAttnHopWorkspace`` (the partial published by the
  kernel). Counterpart: ``PostAttnDirectWorkspace`` (``attention_output_into_hop``: the partial stored into the
  slot first, here by ``publish_copy``). Outputs: FP32 residual, BF16 normalized.
* ``hop_wide``: the post-attention hop, 9..1024 rows. Reference: ``WideHopWorkspace`` as served (one-shot below
  32 rows, two-shot from 32; the 1024-row capacity above 512). Counterpart: ``WideDirectWorkspace`` as F11 builds
  it (direct hop, ``HOP_DIRECT128``: 9..128 rows here, served at 33..128; TP8 only), the partial stored by its
  ``scatter_copy``.
* ``unpool``: the post-FFN boundary, 1..32 rows. Reference: ``unpool_gather_boundary`` on a ``ProjectionInbox``
  (8 rows, or the 32-row wide inbox). Counterpart: ``unpool_direct_boundary`` (``unpool_into_boundary``, and
  ``UNPOOL_DIRECT_WIDE`` at 9..32) with the slice stored into the slot by ``publish_copy``. Outputs: FP32 residual,
  BF16 next attention input, BF16 capture (``capture_fold``).
* ``s2``: the chain after the experts, 1..32 rows -- the M1 reference. Reference (F11 as served):
  ``FinalizeTransportWorkspace`` -> unpool GEMM (``dense_gemm``, the dispatcher's tactic for the row count:
  flashinfer's split-K or direct kernel) storing into the direct unpool slot -> ``unpool_direct_boundary``.
  Counterpart: built-in finalize -> the same GEMM into a fresh tensor -> ``unpool_gather_boundary``. Outputs:
  finalize output ``fin_x``, FP32 residual, BF16 next attention input, BF16 capture. The unpool weight is random
  (``[8192 / TP, 4096]`` per rank, fixed across variants).

``--candidate path.py:harness_build`` adds a third object per (segment, rows): ``harness_build(h, segment, rows,
ref)`` returns a segment object reading ``ref.inputs`` (or None to skip), compared with the reference like the
counterpart and timed (``--candidate-segments`` limits the segments it is asked for).

Rows default to 8, then 16 / 32 / 64 / 128, then 24 / 40 / 256 / 1024, then 1 / 3 (each segment runs the rows it
takes). ``--time`` times every object (graph of 20 calls x 50 replays x 5; median per call, max over ranks);
``--skew-cycles N`` adds a run with a ``torch.cuda._sleep(N)`` before each call on rank 0 only. Rank 0 writes
``results.jsonl`` and ``VERDICT.json`` under ``--out``.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _transport_harness import Alternating, Harness, load_candidate  # noqa: E402

F11 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
#: text_config.rms_norm_eps of the checkpoint (every norm of the decoder layers).
EPS = 1e-5
#: MUSESPARK_OPEN_PREQKV_NORM_FP32_RESIDUAL is not set by the F11 recipe.
NORM_FP32 = False
EXPERT_WIDTH = 4096
HIDDEN = 8192
TOP_K = 8
BF16, F32, I32 = torch.bfloat16, torch.float32, torch.int32


def f11(name: str):
    return importlib.import_module(f"{F11}.{name}")


_CACHE: dict = {}


def cached(key, make):
    """One workspace per key for the whole run (collective constructors run once, on every rank alike)."""
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


# ---------------------------------------------------------------------------------------------- inputs
def _gen(
    h: Harness, case: str, rows: int, variant: int, name: str, shared: bool
) -> torch.Generator:
    return h.generator(f"{case}|{name}", rows, variant, rank=-1 if shared else None)


def _normal(h, case, rows, variant, name, shape, scale=1.0, shift=0.0, shared=False):
    g = _gen(h, case, rows, variant, name, shared)
    return torch.randn(shape, generator=g, device=h.device) * scale + shift


def _specials(t: torch.Tensor, variant: int) -> torch.Tensor:
    """Variant B: exact zeros and negative zeros on a sparse lattice, and one element in 61 scaled by 64."""
    if variant % 2 == 0:
        return t
    flat = t.view(-1)
    n = flat.numel()
    lattice = torch.arange(0, n, 97, device=t.device)
    flat[lattice[0::2]] = 0.0
    flat[lattice[1::2]] = -0.0
    flat[torch.arange(5, n, 61, device=t.device)] *= 64.0
    return t


class Segment:
    """Static inputs, a fill per variant, and the host-chosen buffer bookkeeping of a direct transport."""

    case = ""

    def __init__(self, h: Harness, rows: int, inputs=None):
        self.h, self.rows = h, rows
        self.alt = None
        if inputs is None:
            inputs = self.allocate()
            self.owner = True
        else:
            self.owner = False
        self.inputs = inputs

    def allocate(self) -> dict:
        raise NotImplementedError

    def fill(self, variant: int) -> None:
        raise NotImplementedError

    def set_inputs(self, variant: int) -> None:
        self.fill(variant)

    def align(self) -> None:
        if self.alt is not None:
            self.alt.align(self)


def residual_inputs(h, rows) -> dict:
    return dict(
        residual=torch.empty(rows, HIDDEN, dtype=F32, device=h.device),
        alpha=torch.empty(HIDDEN, dtype=F32, device=h.device),
        beta=torch.empty(HIDDEN, dtype=F32, device=h.device),
        weight=torch.empty(HIDDEN, dtype=BF16, device=h.device),
        gain=torch.empty(HIDDEN, dtype=BF16, device=h.device),
    )


def fill_residual(h, case, rows, variant, inp) -> None:
    """The replicated tensors of a residual join: the same on every rank."""

    def n(name, shape, scale, shift=0.0):
        return _normal(h, case, rows, variant, name, shape, scale, shift, shared=True)

    inp["residual"].copy_(
        _specials(n("residual", (rows, HIDDEN), 2.0 if variant % 2 else 1.0), variant)
    )
    inp["alpha"].copy_(n("alpha", (HIDDEN,), 0.05, 1.0))
    inp["beta"].copy_(n("beta", (HIDDEN,), 0.1, 0.5))
    inp["weight"].copy_(n("weight", (HIDDEN,), 0.05).to(BF16))
    inp["gain"].copy_(n("gain", (HIDDEN,), 0.05, 1.0).to(BF16))


def finalize_inputs(h, rows) -> dict:
    local = max(1, -(-rows * TOP_K // h.world))
    return dict(
        gemm2=torch.empty(local, EXPERT_WIDTH, dtype=BF16, device=h.device),
        indices=torch.empty(rows, TOP_K, dtype=I32, device=h.device),
        routing=torch.empty(rows, TOP_K, dtype=F32, device=h.device),
        norm=torch.empty(EXPERT_WIDTH, dtype=BF16, device=h.device),
    )


def fill_finalize(h, case, rows, variant, inp) -> None:
    """Ring placement: slot ``j`` (token ``j // 8``) is computed on rank ``j % TP`` at local row ``j // TP``.

    Variant B also drops slot 7 of every third token on every rank (an invalid slot) and every slot of token 1
    when there is one (a token with no valid slot)."""
    g = _gen(h, case, rows, variant, "routing", shared=True)
    w = torch.rand(rows, TOP_K, generator=g, device=h.device) + 0.05
    inp["routing"].copy_(w / w.sum(-1, keepdim=True))
    inp["norm"].copy_(
        _normal(h, case, rows, variant, "norm", (EXPERT_WIDTH,), 0.03, shared=True).to(BF16)
    )
    slots = torch.arange(rows * TOP_K, device=h.device, dtype=I32).view(rows, TOP_K)
    index = torch.where(slots % h.world == h.rank, slots // h.world, torch.full_like(slots, -1))
    if variant % 2:
        token = torch.arange(rows, device=h.device).view(rows, 1)
        drop = (token % 3 == 2) & (torch.arange(TOP_K, device=h.device).view(1, TOP_K) == TOP_K - 1)
        if rows > 1:
            drop = drop | (token == 1)
        index = torch.where(drop, torch.full_like(index, -1), index)
    inp["indices"].copy_(index)
    gemm = _normal(
        h, case, rows, variant, "gemm2", tuple(inp["gemm2"].shape), 4.0 if variant % 2 else 1.0
    )
    inp["gemm2"].copy_(_specials(gemm, variant).to(BF16))


def hop_inputs(h, rows) -> dict:
    d = residual_inputs(h, rows)
    d["partial"] = torch.empty(rows, HIDDEN, dtype=BF16, device=h.device)
    return d


def fill_hop(h, case, rows, variant, inp) -> None:
    fill_residual(h, case, rows, variant, inp)
    p = _normal(h, case, rows, variant, "partial", (rows, HIDDEN), 2.0 if variant % 2 else 0.5)
    inp["partial"].copy_(_specials(p, variant).to(BF16))


def unpool_inputs(h, rows) -> dict:
    d = residual_inputs(h, rows)
    d["local"] = torch.empty(rows, HIDDEN // h.world, dtype=BF16, device=h.device)
    return d


def fill_unpool(h, case, rows, variant, inp) -> None:
    fill_residual(h, case, rows, variant, inp)
    x = _normal(
        h, case, rows, variant, "local", (rows, HIDDEN // h.world), 2.0 if variant % 2 else 0.5
    )
    inp["local"].copy_(_specials(x, variant).to(BF16))


# ---------------------------------------------------------------------------------------------- finalize
def builtin_finalize(h):
    mod = importlib.import_module("tensorrt_llm._torch.models.musespark_open_finalize_ar")
    return cached(
        "finalize_builtin", lambda: mod.FinalizeIpcWorkspace(h.mapping, use_mnnvl=h.world == 8)
    )


def transport_finalize(h):
    fat = f11("ops.moe.finalize_allreduce_transport")

    def make():
        ws = fat.FinalizeTransportWorkspace(builtin_finalize(h), h.mapping, fat.DEFAULT, None)
        if h.world == 4:
            ws.serve_wide_calls(h.mapping)
        return ws

    return cached("finalize_transport", make)


def transport_clean(ws) -> dict:
    """Every peer slab of both buffers holds the sentinel (the own slab is written by the multicast, never read)."""
    out = {}
    for name, w in (("transport", ws), ("wide", ws.wide)):
        if w is None:
            continue
        words = w._uc[w.rank].view(2, w.ranks, -1)
        peers = [p for p in range(w.ranks) if p != w.rank]
        out[name] = bool((words[:, peers] == -(2**31)).all())
    return out


class FinalizeBuiltin(Segment):
    case = "finalize"

    def __init__(self, h, rows, inputs=None):
        super().__init__(h, rows, inputs)
        self.ws = builtin_finalize(h)

    def allocate(self):
        return finalize_inputs(self.h, self.rows)

    def fill(self, variant):
        fill_finalize(self.h, "finalize", self.rows, variant, self.inputs)

    def __call__(self):
        i = self.inputs
        fn = self.ws.finalize if self.rows <= 128 else self.ws.finalize_chunked
        return dict(out=fn(i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows))

    def describe(self):
        return f"builtin FinalizeIpcWorkspace({'fabric' if self.h.world == 8 else 'ipc'})" + (
            ".finalize_chunked" if self.rows > 128 else ".finalize"
        )


class FinalizeTransport(FinalizeBuiltin):
    @staticmethod
    def takes(h, rows):
        return transport_finalize(h).serves(rows)

    def __init__(self, h, rows, inputs=None):
        super().__init__(h, rows, inputs)
        self.ws = transport_finalize(h)

    def __call__(self):
        i = self.inputs
        return dict(
            out=self.ws.finalize(i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows)
        )

    def clean(self):
        return transport_clean(self.ws)

    def describe(self):
        w = self.ws if self.ws.takes(self.rows) else self.ws.wide
        return f"FinalizeTransportWorkspace(layout {w.max_tokens}, {w.transport.label()})"


# ---------------------------------------------------------------------------------------------- hops
def _variants():
    return [(EPS, EPS, NORM_FP32)]


class Hop8(Segment):
    case = "hop8"

    def __init__(self, h, rows, inputs=None):
        super().__init__(h, rows, inputs)
        hop = f11("ops.allreduce.post_attn_hop")
        self.ws = cached(
            "hop8",
            lambda: hop.shared_workspace(
                h.mapping, multicast=True, variants=_variants(), early_trigger=hop._ENTRY_TRIGGER
            ),
        )

    def allocate(self):
        return hop_inputs(self.h, self.rows)

    def fill(self, variant):
        fill_hop(self.h, "hop", self.rows, variant, self.inputs)

    def __call__(self):
        i = self.inputs
        updated, normalized = self.ws.launch(
            i["partial"], i["residual"], i["alpha"], i["beta"], i["weight"], EPS, EPS, NORM_FP32
        )
        return dict(updated=updated, normalized=normalized)

    def describe(self):
        return f"PostAttnHopWorkspace(multicast={self.ws.multicast})"


class Hop8Direct(Hop8):
    @staticmethod
    def takes(h, rows):
        return 1 <= rows <= 8

    def __init__(self, h, rows, inputs=None):
        Segment.__init__(self, h, rows, inputs)
        hop = f11("ops.allreduce.post_attn_hop")
        self.hop = hop
        self.ws = cached(
            "hop8_direct",
            lambda: hop.shared_direct_workspace(
                h.mapping, variants=_variants(), early_trigger=hop._ENTRY_TRIGGER
            ),
        )
        self.alt = Alternating(self.ws)

    def __call__(self):
        i = self.inputs
        parity = self.alt.parity()
        self.hop.publish_copy(self.ws.slot(parity, self.rows), i["partial"])
        updated, normalized = self.ws.launch(
            i["residual"], i["alpha"], i["beta"], i["weight"], EPS, EPS, NORM_FP32, parity
        )
        return dict(updated=updated, normalized=normalized)

    def clean(self):
        return dict(direct=bool((self.ws._receive == self.hop._DIRECT_SENTINEL_I32).all()))

    def describe(self):
        return "PostAttnDirectWorkspace + publish_copy"


class HopWide(Hop8):
    case = "hop_wide"

    def __init__(self, h, rows, inputs=None):
        Segment.__init__(self, h, rows, inputs)
        wide = f11("ops.allreduce.post_attn_hop_wide")
        tep8 = h.world == 8
        self.ws = wide.shared_wide_workspace(
            h.mapping,
            multicast=wide.SERVED_MULTICAST and tep8,
            variants=_variants(),
            early_launch=wide.SERVED_EARLY_LAUNCH and tep8,
            max_rows=wide.capacity_for(rows),
        )

    def describe(self):
        two_shot, kind, pad = self.ws.variant(self.rows)
        return (
            f"WideHopWorkspace(capacity {self.ws.max_rows}, {'two' if two_shot else 'one'}-shot, rows/CTA kind "
            f"{kind}, pad {pad}, multicast={self.ws.multicast}, early={self.ws.early_launch})"
        )


def wide_direct(h):
    wide = f11("ops.allreduce.post_attn_hop_wide")
    return cached(
        "hop_wide_direct",
        lambda: wide.WideDirectWorkspace(
            h.mapping,
            multicast=True,
            variants=_variants(),
            early_launch=True,
            max_rows=wide.DIRECT128_MAX_ROWS if wide.DIRECT128 else 64,
            wide_min_rows=wide.SERVED_DIRECT_WIDE_MIN_ROWS,
            smem_pad=wide.SERVED_DIRECT_PAD,
            pad_rows=wide.DIRECT128_PAD_ROWS if wide.DIRECT128 else (0, 1024),
            wait_first=True,
            fb_layout=True,
        ),
    )


class HopWideDirect(Hop8):
    @staticmethod
    def takes(h, rows):
        # TP8 only: the producer addresses the group's unicast mappings as one evenly strided window, which the
        # fabric allocation over two trays gives and the single-tray IPC one does not (the workspace refuses).
        wide = f11("ops.allreduce.post_attn_hop_wide")
        top = wide.DIRECT128_MAX_ROWS if wide.DIRECT128 else 64
        return h.world == 8 and wide.MIN_ROWS <= rows <= top

    def __init__(self, h, rows, inputs=None):
        Segment.__init__(self, h, rows, inputs)
        self.wide = f11("ops.allreduce.post_attn_hop_wide")
        self.ws = wide_direct(h)
        self.alt = Alternating(self.ws)

    def __call__(self):
        i = self.inputs
        parity = self.alt.parity()
        self.ws.scatter_copy(i["partial"], parity)
        updated, normalized = self.ws.launch(
            i["residual"], i["alpha"], i["beta"], i["weight"], EPS, EPS, NORM_FP32, parity
        )
        return dict(updated=updated, normalized=normalized)

    def describe(self):
        lo, hi = self.wide.SERVED_DIRECT_ROWS
        served = max(lo, self.wide.MIN_ROWS) <= self.rows <= min(hi, self.ws.max_rows)
        wide_cta, pad = self.ws.variant(self.rows)
        return (
            f"WideDirectWorkspace(max_rows {self.ws.max_rows}, 2-row CTAs {wide_cta}, pad {pad}) + scatter_copy"
            f"{'' if served else ' [not a served row count]'}"
        )


# ---------------------------------------------------------------------------------------------- unpool
def _unpool_capacity(rows):
    return 8 if rows <= 8 else 32


def gather_inbox(h, rows):
    pi = f11("ops.comm.projection_inbox")
    cap = _unpool_capacity(rows)
    return cached(
        ("unpool_inbox", cap),
        lambda: pi.ProjectionInbox(h.mapping, pi.row_words_of(HIDDEN, h.world), cap),
    )


def direct_unpool(h, rows):
    udb = f11("ops.comm.unpool_direct_boundary")
    cap = _unpool_capacity(rows)
    return cached(
        ("unpool_direct", cap), lambda: udb.UnpoolDirectWorkspace(h.mapping, max_rows=cap)
    )


TRIGGER = "entry"


class UnpoolGather(Segment):
    case = "unpool"

    def __init__(self, h, rows, inputs=None):
        super().__init__(h, rows, inputs)
        self.ugb = f11("ops.comm.unpool_gather_boundary")
        self.inbox = gather_inbox(h, rows)
        self.capture = torch.empty(rows, HIDDEN, dtype=BF16, device=h.device)

    def allocate(self):
        return unpool_inputs(self.h, self.rows)

    def fill(self, variant):
        fill_unpool(self.h, "unpool", self.rows, variant, self.inputs)

    def boundary(self, local):
        i = self.inputs
        updated, normalized = self.ugb.unpool_gather_boundary(
            local,
            self.inbox,
            i["residual"],
            i["gain"],
            i["alpha"],
            i["beta"],
            i["weight"],
            EPS,
            EPS,
            NORM_FP32,
            TRIGGER,
            self.capture,
        )
        return dict(updated=updated, normalized=normalized, capture=self.capture)

    def __call__(self):
        return self.boundary(self.inputs["local"])

    def describe(self):
        return (
            f"unpool_gather_boundary(inbox {self.inbox.max_rows} rows, trigger {TRIGGER}, capture)"
        )


class UnpoolDirect(UnpoolGather):
    @staticmethod
    def takes(h, rows):
        return 1 <= rows <= 32

    def __init__(self, h, rows, inputs=None):
        Segment.__init__(self, h, rows, inputs)
        self.udb = f11("ops.comm.unpool_direct_boundary")
        self.ws = direct_unpool(h, rows)
        self.alt = Alternating(self.ws)
        self.capture = torch.empty(rows, HIDDEN, dtype=BF16, device=h.device)

    def boundary_into(self, buffer):
        i = self.inputs
        updated, normalized = self.udb.unpool_direct_boundary(
            self.ws.slot(buffer, self.rows),
            self.ws,
            buffer,
            i["residual"],
            i["gain"],
            i["alpha"],
            i["beta"],
            i["weight"],
            EPS,
            EPS,
            NORM_FP32,
            TRIGGER,
            self.capture,
        )
        return dict(updated=updated, normalized=normalized, capture=self.capture)

    def __call__(self):
        buffer = self.alt.parity()
        self.udb.publish_copy(self.ws.slot(buffer, self.rows), self.inputs["local"])
        return self.boundary_into(buffer)

    def clean(self):
        return dict(direct=self.ws.is_clean())

    def describe(self):
        return f"unpool_direct_boundary(slots {self.ws.max_rows} rows, trigger {TRIGGER}, capture) + publish_copy"


# ---------------------------------------------------------------------------------------------- S2
def unpool_kernel(world: int, rows: int) -> str:
    """The dense GEMM dispatcher's unpool kernel for ``rows`` rows (sm103: TP8 ``DEFAULT_KERNELS``, TP4
    ``TP4_KERNELS``; 9..32 rows ``wide_steps``)."""
    d = f11("kernels.dense_gemms.dispatcher")
    if rows <= 8:
        table = (d.DEFAULT_KERNELS if world == 8 else d.TP4_KERNELS)["unpool"]
    else:
        table = d.wide_steps(world)["unpool"]
    for last, kernel in table:
        if rows <= last:
            return kernel
    raise ValueError(f"no unpool kernel for {rows} rows")


def s2_inputs(h, rows) -> dict:
    d = finalize_inputs(h, rows)
    d.update(residual_inputs(h, rows))
    d["unpool_weight"] = torch.empty(HIDDEN // h.world, EXPERT_WIDTH, dtype=BF16, device=h.device)
    g = h.generator("s2|unpool_weight", 0, 0)
    d["unpool_weight"].copy_(
        (
            torch.randn(d["unpool_weight"].shape, generator=g, device=h.device) * EXPERT_WIDTH**-0.5
        ).to(BF16)
    )
    return d


class S2Direct(Segment):
    """F11 as served at 1..32 rows: finalize transport -> unpool GEMM into the direct slot -> direct boundary."""

    case = "s2"

    def __init__(self, h, rows, inputs=None):
        Segment.__init__(self, h, rows, inputs)
        self.dg = f11("ops.gemm.dense_gemm")
        self.udb = f11("ops.comm.unpool_direct_boundary")
        self.kernel = unpool_kernel(h.world, rows)
        self.fin = transport_finalize(h)
        self.ws = direct_unpool(h, rows)
        self.alt = Alternating(self.ws)
        self.capture = torch.empty(rows, HIDDEN, dtype=BF16, device=h.device)

    def allocate(self):
        return s2_inputs(self.h, self.rows)

    def fill(self, variant):
        fill_finalize(self.h, "s2", self.rows, variant, self.inputs)
        fill_residual(self.h, "s2", self.rows, variant, self.inputs)

    def finalize(self):
        i = self.inputs
        return self.fin.finalize(i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows)

    def __call__(self):
        i = self.inputs
        fin_x = self.finalize()
        buffer = self.alt.parity()
        slot = self.ws.slot(buffer, self.rows)
        if self.dg.parse_kernel(self.kernel)[0] == self.dg.CUBLAS:
            self.udb.publish_copy(slot, self.dg.dense_gemm(fin_x, i["unpool_weight"], self.kernel))
        else:
            self.dg.dense_gemm(fin_x, i["unpool_weight"], self.kernel, True, slot)
        updated, normalized = self.udb.unpool_direct_boundary(
            slot,
            self.ws,
            buffer,
            i["residual"],
            i["gain"],
            i["alpha"],
            i["beta"],
            i["weight"],
            EPS,
            EPS,
            NORM_FP32,
            TRIGGER,
            self.capture,
        )
        return dict(fin_x=fin_x, updated=updated, normalized=normalized, capture=self.capture)

    def clean(self):
        d = dict(unpool=self.ws.is_clean())
        d.update({f"finalize_{k}": v for k, v in transport_clean(self.fin).items()})
        return d

    def describe(self):
        return f"FinalizeTransport -> dense_gemm({self.kernel}) into slot -> unpool_direct_boundary(trigger {TRIGGER})"


class S2Gather(S2Direct):
    """The same chain on the built-in finalize, a fresh GEMM output and the gather boundary."""

    @staticmethod
    def takes(h, rows):
        return 1 <= rows <= 32

    def __init__(self, h, rows, inputs=None):
        Segment.__init__(self, h, rows, inputs)
        self.dg = f11("ops.gemm.dense_gemm")
        self.ugb = f11("ops.comm.unpool_gather_boundary")
        self.kernel = unpool_kernel(h.world, rows)
        self.builtin = builtin_finalize(h)
        self.inbox = gather_inbox(h, rows)
        self.capture = torch.empty(rows, HIDDEN, dtype=BF16, device=h.device)

    def __call__(self):
        i = self.inputs
        fin_x = self.builtin.finalize(
            i["gemm2"], i["indices"], i["routing"], i["norm"], EPS, self.rows
        )
        local = self.dg.dense_gemm(fin_x, i["unpool_weight"], self.kernel)
        updated, normalized = self.ugb.unpool_gather_boundary(
            local,
            self.inbox,
            i["residual"],
            i["gain"],
            i["alpha"],
            i["beta"],
            i["weight"],
            EPS,
            EPS,
            NORM_FP32,
            TRIGGER,
            self.capture,
        )
        return dict(fin_x=fin_x, updated=updated, normalized=normalized, capture=self.capture)

    def clean(self):
        return {}

    def describe(self):
        return f"builtin finalize -> dense_gemm({self.kernel}) -> unpool_gather_boundary(trigger {TRIGGER})"


#: segment -> (rows it takes at a world size, reference class, counterpart class)
SEGMENTS = {
    "finalize": (lambda world, rows: rows >= 1, FinalizeBuiltin, FinalizeTransport),
    "s2": (lambda world, rows: 1 <= rows <= 32, S2Direct, S2Gather),
    "unpool": (lambda world, rows: 1 <= rows <= 32, UnpoolGather, UnpoolDirect),
    "hop8": (lambda world, rows: 1 <= rows <= 8, Hop8, Hop8Direct),
    "hop_wide": (lambda world, rows: 9 <= rows <= 1024, HopWide, HopWideDirect),
}
DEFAULT_ROWS = "8,16,32,64,128,24,40,256,1024,1,3"


def agreed(h: Harness, fn, label: str):
    """``fn()`` on every rank; the object, or None on every rank when it raised on any (reported once)."""
    obj, err = None, None
    try:
        obj = fn()
    except Exception as exc:  # noqa: BLE001
        err = f"{exc!r}"[:800]
        traceback.print_exc()
    errs = [e for e in h.allgather(err) if e]
    if errs:
        h.emit(dict(what="build_failed", label=label, error=errs[0]))
        h.failures.append(dict(case=label, rows=None, failures=[errs[0]], ok=False))
        return None
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", default=",".join(SEGMENTS))
    ap.add_argument("--rows", default=DEFAULT_ROWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--replays", type=int, default=50)
    ap.add_argument("--skew-cycles", type=int, default=0)
    ap.add_argument("--candidate", default="")
    ap.add_argument("--candidate-segments", default="")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    h = Harness(seed=args.seed, tag="matrix")
    if h.rank == 0:
        os.makedirs(args.out, exist_ok=True)
        env = {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(("MUSESPARK_OPEN_", "TRTLLM_ENABLE_PDL", "NCCL_MNNVL", "NCCL_CUMEM"))
        }
        h.emit(
            dict(
                what="setup",
                world=h.world,
                device=torch.cuda.get_device_name(),
                env=env,
                multi_node=h.mapping.is_multi_node(),
            )
        )
    plug = load_candidate(args.candidate) if args.candidate else None
    plug_segments = set(filter(None, args.candidate_segments.split(","))) or set(SEGMENTS)
    rows_list = [int(r) for r in args.rows.split(",") if r]
    for seg in [s for s in args.segments.split(",") if s]:
        takes_rows, ref_cls, cand_cls = SEGMENTS[seg]
        for rows in rows_list:
            if not takes_rows(h.world, rows):
                continue
            label = f"{seg}@{rows}"
            ref = agreed(h, lambda: ref_cls(h, rows), f"{label} ref")
            if ref is None:
                continue
            cand = None
            takes = agreed(h, lambda: cand_cls.takes(h, rows), f"{label} takes")
            if takes:
                cand = agreed(h, lambda: cand_cls(h, rows, ref.inputs), f"{label} cand")
            pc = None
            if plug is not None and seg in plug_segments:
                pc = agreed(h, lambda: plug(h, seg, rows, ref), f"{label} candidate")
            if cand is not None:
                h.compare(seg, rows, ref, cand, extra=dict(pair="ref/counterpart"))
            if pc is not None:
                h.compare(seg, rows, ref, pc, extra=dict(pair="ref/candidate"))
            if cand is None and pc is None:
                h.compare(seg, rows, ref, ref, extra=dict(pair="ref/ref"))
            if args.time:
                for name, obj in (("ref", ref), ("counterpart", cand), ("candidate", pc)):
                    if obj is None:
                        continue
                    try:
                        h.time(seg, rows, name, obj, reps=args.reps, replays=args.replays)
                        if args.skew_cycles:
                            h.time(
                                seg,
                                rows,
                                name,
                                obj,
                                reps=args.reps,
                                replays=args.replays,
                                skew_rank=0,
                                gap_cycles=args.skew_cycles,
                            )
                    except Exception as exc:  # noqa: BLE001
                        h.emit(
                            dict(
                                what="time_failed",
                                case=seg,
                                rows=rows,
                                name=name,
                                error=f"{exc!r}"[:600],
                            )
                        )
            ref = cand = pc = None
            gc.collect()
            torch.cuda.synchronize()
            h.comm.Barrier()
    if h.rank == 0:
        with open(os.path.join(args.out, "results.jsonl"), "w") as f:
            for row in h.results:
                f.write(json.dumps(row, default=str) + "\n")
    ok = h.verdict(args.out)
    h.comm.Barrier()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
