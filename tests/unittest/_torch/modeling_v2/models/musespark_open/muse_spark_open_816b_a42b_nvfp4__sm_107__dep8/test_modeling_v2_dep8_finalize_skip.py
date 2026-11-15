# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 ctx lever finalize_skip (GPU-free): no combine reads a row the finalize does not store.

The proof is over the stock one-sided protocol's contract, emulated per round (``Round``):

* dispatch: source ``s`` sends its token ``t`` once to every distinct target rank of its 8 slot ids, in slot order
  (an id outside ``[0, E)`` targets rank 0, as the stock dispatch does); ``topk_target[t, k]`` is that rank and ``topk_send[t, k]`` the receive slot ``j`` on it, -1 for a
  repeated target; slots no source filled keep the sanitized invalid ids;
* the finalize with ``skip_unrouted`` stores row ``s * rmax + j`` of rank ``r`` iff it has an id in ``r``'s window
  (the C14 SKIP kernel's predicate, ``finalize_c14.unrouted_rows`` on the runner's index);
* every combine -- ``ctx_a2a.cuh`` ``ctx_combine_kernel``, the stock combine, the v2 pull combine -- reads, for source
  ``s``'s token ``t`` and slot ``k`` with ``topk_send[t, k] >= 0``, row ``s * rmax + topk_send[t, k]`` on rank
  ``topk_target[t, k]``.

Asserted for EP 4 / 8 / 16 (DEP4 / DEP8 / DEP16: 64 / 32 / 16 local experts): over every routing pattern the served
chain produces (no invalid id), every read row is stored. Plus ``FinalizeSkip`` (the stock-round condition, the
first-use line), the installer's refusals (no finalize_c14, the SKIP kernel's resources) and the flat chain passing ``skip_unrouted`` only for
an in-workspace round. The real kernels are the multi-rank lab ``ops/comm/_a2a_op_matrix.py --finalize-skip``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    ctx_levers,
    dispatch,
    layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    finalize_c14 as c14,
)

E, TOP_K = 256, 8
INVALID = -1  # the sanitized invalid id of a receive slot no source filled


class Round:
    """One stock-protocol round over ``ep`` ranks: ``ids[s]`` is source ``s``'s ``[n_s, 8]`` slot ids."""

    def __init__(self, ids, rmax):
        self.ep, self.rmax, self.local = len(ids), rmax, E // len(ids)
        self.ids = ids
        self.target, self.send = [], []
        self.recv = torch.zeros(self.ep, self.ep, dtype=torch.int32)  # recv[r, s]
        self.rows = [torch.full((self.ep * rmax, TOP_K), INVALID, dtype=torch.int32) for _ in range(self.ep)]
        for s, x in enumerate(ids):
            assert x.shape[0] <= rmax
            target = torch.full((x.shape[0], TOP_K), -1, dtype=torch.int32)
            send = torch.full((x.shape[0], TOP_K), -1, dtype=torch.int32)
            for t in range(x.shape[0]):
                seen = set()
                for k in range(TOP_K):
                    e = int(x[t, k])
                    r = e // self.local if 0 <= e < E else 0
                    if r in seen:
                        continue
                    seen.add(r)
                    j = int(self.recv[r, s])
                    self.recv[r, s] += 1
                    target[t, k], send[t, k] = r, j
                    self.rows[r][s * rmax + j] = x[t]
            self.target.append(target)
            self.send.append(send)

    def index(self, r):
        """The runner's ``expanded_idx_to_permuted_idx`` on rank ``r`` (any id >= 0 for a local slot, else -1)."""
        x = self.rows[r]
        local = (x >= r * self.local) & (x < (r + 1) * self.local)
        return torch.where(local, torch.arange(x.numel(), dtype=torch.int32).view_as(x), -1)

    def stored(self, r):
        """Rows rank ``r``'s finalize stores with ``skip_unrouted`` (bool ``[ep * rmax]``)."""
        return ~c14.unrouted_rows(self.index(r), self.rows[r].numel())

    def filled(self, r):
        """Rows of rank ``r`` some source filled this round."""
        return torch.arange(self.ep * self.rmax).remainder(self.rmax) < self.recv[r].repeat_interleave(self.rmax)

    def reads(self):
        """Every ``(rank, row)`` any combine reads."""
        out = set()
        for s in range(self.ep):
            t_, k_ = (self.send[s] >= 0).nonzero(as_tuple=True)
            for t, k in zip(t_.tolist(), k_.tolist()):
                out.add((int(self.target[s][t, k]), s * self.rmax + int(self.send[s][t, k])))
        return out


def _topk(gen, n, weights=None):
    """``n`` rows of 8 distinct experts (uniform, or drawn from ``weights``)."""
    w = torch.ones(E) if weights is None else weights
    if n == 0:
        return torch.empty(0, TOP_K, dtype=torch.int32)
    return torch.stack([torch.multinomial(w, TOP_K, replacement=False, generator=gen) for _ in range(n)]).to(torch.int32)


def _pattern(name, ep, gen):
    local = E // ep
    counts = {"uniform": [37] * ep, "uneven": [0] + [int(c) for c in torch.randint(1, 61, (ep - 1,), generator=gen)],
              "padded": [48] * ep}
    n = counts.get(name, [29] * ep)
    if name in ("uniform", "uneven", "padded"):
        ids = [_topk(gen, c) for c in n]
    elif name == "one_rank":  # every slot on one rank: one target, 7 repeated
        ids = [(torch.stack([torch.randperm(local, generator=gen)[:TOP_K] for _ in range(c)]) + local * ((s + 1) % ep))
               .to(torch.int32) for s, c in enumerate(n)]
    elif name == "repeated_expert":  # the same expert in several slots of a token
        ids = []
        for c in n:
            x = _topk(gen, c)
            x[:, 3] = x[:, 0]
            x[:, 7] = x[:, 0]
            ids.append(x)
    elif name == "hot":
        w = torch.ones(E)
        w[:local] = 40.0  # rank 0's experts hot
        ids = [_topk(gen, c, w) for c in n]
    else:
        raise AssertionError(name)
    rmax = max(max(x.shape[0] for x in ids), 1)
    return ids, rmax


#: The patterns the served chain produces: no invalid id (the router writes ids in [0, 256), the placement permutes
#: the router rows, padding rows are routed normally).
PATTERNS = ("uniform", "uneven", "padded", "one_rank", "repeated_expert", "hot")


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("ep", [4, 8, 16], ids=["dep4", "dep8", "dep16"])
def test_no_combine_reads_a_row_the_finalize_does_not_store(ep, pattern):
    gen = torch.Generator().manual_seed(1000 * ep + PATTERNS.index(pattern))
    ids, rmax = _pattern(pattern, ep, gen)
    rnd = Round(ids, rmax)
    reads = rnd.reads()
    dropped = [(r, row) for r, row in reads if not bool(rnd.stored(r)[row])]
    for r in range(ep):
        # stored rows are filled slots: an unfilled slot keeps the sanitized invalid ids
        assert bool((rnd.stored(r) <= rnd.filled(r)).all())
        # every read row is a filled slot and every filled slot is read
        assert {row for rr, row in reads if rr == r} == set(rnd.filled(r).nonzero().flatten().tolist())
    assert not dropped, f"{len(dropped)} read rows are not stored"
    for r in range(ep):
        assert torch.equal(rnd.stored(r), rnd.filled(r))  # skip_unrouted skips exactly the unfilled slots


def test_unrouted_rows_is_the_kernels_predicate():
    index = torch.tensor([[-1] * 8, [5] + [-1] * 7, [-1] * 7 + [9], [10] + [-1] * 7, [-1, 3, -1, -1, -1, -1, -1, -1]],
                         dtype=torch.int32)
    # gemm2 rows 10: index 10 is out of range (the kernel's ids[z] < g2_rows)
    assert c14.unrouted_rows(index, 10).tolist() == [True, False, False, True, False]


class _Comm:
    def __init__(self, ep=8):
        self.ep_size, self.ep_rank = ep, 3
        self._dispatch_state = {"phase": "dispatched", "d8_protocol": None, "runtime_max_tokens_per_rank": 7}


def test_finalize_skip_condition_and_first_use_line(monkeypatch):
    lines = []
    monkeypatch.setattr(ctx_levers.logger, "info", lambda msg, *a, **k: lines.append(msg))
    comm, fs = _Comm(), ctx_levers.FinalizeSkip()
    index = torch.tensor([[-1] * 8, [0] + [-1] * 7, [-1] * 8, [-1] * 7 + [1]], dtype=torch.int32)
    assert fs(comm, index, 2, 5) is True
    assert len(lines) == 1 and "layer 5 first use: 4 rows, 2 rows" in lines[0]
    fs(comm, index, 2, 5)
    fs(comm, index, 2, 6)
    assert len(lines) == 2  # once per layer
    comm._dispatch_state["d8_protocol"] = object()  # a round protocol took the dispatch
    assert fs(comm, index, 2, 5) is False
    comm._dispatch_state.update(d8_protocol=None, phase="idle")
    assert fs(comm, index, 2, 5) is False


def _fake_c14_lib(monkeypatch, skip_info=(128, 0, 4, 6, 3, 49664, 8)):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe._finalize_c14 import (  # noqa: E501
        library as c14lib,
    )

    measured = SimpleNamespace(kernel_info=lambda skip=False: skip_info if skip else (128, 0, 4, 6, 3, 49664, 8))
    monkeypatch.setattr(c14lib, "load_agreed", lambda mapping: measured)
    monkeypatch.setattr(dispatch, "agreed_install", lambda mapping, install, *a, **k: install())
    monkeypatch.setattr(layers, "_mapping", lambda model: None)


def test_install_sets_skip_on_the_c14_flat_layers_only(monkeypatch):
    _fake_c14_lib(monkeypatch)
    flat = SimpleNamespace(_d8_finalize=c14.finalize_c14, _d8_finalize_skip=None, layer_idx=1)
    other = SimpleNamespace(_d8_finalize=None, _d8_finalize_skip=None, layer_idx=2)
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=m) for m in (flat, other)])
    assert ctx_levers.install_finalize_skip(model) == 1
    assert isinstance(flat._d8_finalize_skip, ctx_levers.FinalizeSkip) and other._d8_finalize_skip is None
    with pytest.raises(ValueError, match="no flat-chain layer runs finalize_c14"):
        ctx_levers.install_finalize_skip(SimpleNamespace(layers=[SimpleNamespace(feed_forward=other)]))


def test_install_refuses_a_foreign_kernel(monkeypatch):
    _fake_c14_lib(monkeypatch)
    flat = SimpleNamespace(_d8_finalize=c14.finalize_c14, _d8_finalize_skip=None, layer_idx=1)
    model = SimpleNamespace(layers=[SimpleNamespace(feed_forward=flat)])
    _fake_c14_lib(monkeypatch, skip_info=(160, 0, 3, 6, 3, 49664, 8))
    with pytest.raises(ValueError, match="SKIP kernel"):
        ctx_levers.install_finalize_skip(model)
    assert flat._d8_finalize_skip is None  # refused: nothing changed


def test_finalize_skip_needs_finalize_c14():
    with pytest.raises(ValueError, match="needs finalize_c14"):
        ctx_levers.construct_ctx_levers(object(), SimpleNamespace(), SimpleNamespace(paths=()),
                                        {ctx_levers.ENV: "finalize_skip"})
    assert ctx_levers.requested({ctx_levers.ENV: "finalize_skip,finalize_c14"}) == ("finalize_c14", "finalize_skip")


def test_the_flat_chain_passes_skip_only_for_an_in_workspace_round(monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        moe,
    )

    calls = []

    def op(*args, **kwargs):
        calls.append(kwargs)
        return args[5] if args[5] is not None else torch.zeros(1)

    comm = _Comm()
    comm.use_low_precision_combine = False
    comm.use_cft_for_combine = lambda rmax: False
    region = torch.zeros(56, 4096, dtype=torch.bfloat16)
    comm.get_combine_payload_tensor_in_workspace = lambda rmax, hidden, dtype: region
    this = SimpleNamespace(
        _d8_finalize=op, _d8_finalize_skip=ctx_levers.FinalizeSkip(), _d8_pdl=False, layer_idx=4,
        experts=SimpleNamespace(comm=comm), expert_hidden_size=4096, post_expert_norm_weight=None,
        post_expert_norm_eps=1e-6, _large_finalize_sparse=True, _large_finalize_4warps=False,
    )
    monkeypatch.setattr(ctx_levers.logger, "info", lambda *a, **k: None)
    triple = (torch.zeros(1, 4096, dtype=torch.bfloat16), None, torch.zeros(56, 8, dtype=torch.int32))
    payload, in_ws = moe.Dep8MoE._d8_finalize_rows(this, triple, None, torch.zeros(56, 8), torch.bfloat16)
    assert in_ws and calls[-1] == {"skip_unrouted": True}
    comm._dispatch_state["runtime_max_tokens_per_rank"] = 6  # not this round's layout: no workspace, no skip
    moe.Dep8MoE._d8_finalize_rows(this, triple, None, torch.zeros(56, 8), torch.bfloat16)
    assert calls[-1] == {}
    comm._dispatch_state.update(runtime_max_tokens_per_rank=7, d8_protocol=object())  # a protocol round
    moe.Dep8MoE._d8_finalize_rows(this, triple, None, torch.zeros(56, 8), torch.bfloat16)
    assert calls[-1] == {}
    comm._dispatch_state["d8_protocol"] = None
    this._d8_finalize_skip = None  # lever not named
    moe.Dep8MoE._d8_finalize_rows(this, triple, None, torch.zeros(56, 8), torch.bfloat16)
    assert calls[-1] == {}
