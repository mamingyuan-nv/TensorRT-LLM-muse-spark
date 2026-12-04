# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 ctx lever ctx_seq_split (row lending): the real Layout / Step bookkeeping, on CPU, four ranks in threads.

The all-gather is a barrier over the four threads (rank order, the given sizes). A toy forward stands in for the model:
row-local layers around an attention whose output for a request's row is the causal prefix sum of that request's Q rows
(so a row out of place or from the wrong rank changes the result), a capture tap on two layers, and the final rows. With
a plan from ``seq_split_plan.build_plan`` every rank's output and capture buffer must equal the unlent run exactly, for
one owner, two owners, a helper with a dummy row, and an owner whose lent chunk is not its first request.
"""

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import \
    seq_split as ss
from tensorrt_llm._torch.pyexecutor import seq_split_plan as ssp
from tensorrt_llm._torch.pyexecutor.head_split_plan import ROW_FIELDS

pytestmark = pytest.mark.cpu_only

W, H, LAYERS, CAPTURE = 4, 8, 3, {0: 0, 2: 1}


class _Gather:
    """A collective all-gather over W threads: call i of every rank meets call i of the others."""

    def __init__(self):
        self.barrier = threading.Barrier(W)
        self.slots = {}
        self.calls = [0] * W
        self.lock = threading.Lock()

    def __call__(self, rank, x, sizes):
        i = self.calls[rank]
        self.calls[rank] += 1
        assert x.shape[0] == sizes[rank]
        with self.lock:
            self.slots.setdefault(i, [None] * W)[rank] = x.clone()
        self.barrier.wait()
        out = torch.cat(self.slots[i], dim=0) if sum(sizes) else x[:0]
        self.barrier.wait()
        return out


class _P2P:
    """Blocking point-to-point over W threads: a queue per (src, dst)."""

    def __init__(self):
        import queue
        self.q = {(a, b): queue.Queue() for a in range(W) for b in range(W)}

    def send(self, src, t, dst):
        self.q[(src, dst)].put(t.clone())

    def recv(self, dst, t, src):
        t.copy_(self.q[(src, dst)].get(timeout=30))


class _Spec:
    def __init__(self, rows):
        self.hidden_size = H
        self._layer_to_idx = dict(CAPTURE)
        self.captured_hidden_states = torch.zeros(rows + 64, H * len(CAPTURE))

    def maybe_capture_hidden_states(self, layer_id, hidden_states, residual=None):
        i = self._layer_to_idx.get(layer_id)
        if i is not None:
            self.captured_hidden_states[:hidden_states.shape[0], i * H:(i + 1) * H] = hidden_states


class _Attn:
    """Causal prefix sum per context request over the metadata's rows (the real backend slices q[:num_tokens])."""

    num_heads, head_dim = 1, H

    def _attn_impl(self, q, k, v, md, *args, **kwargs):
        q = q[:md.num_tokens]
        out, row = torch.empty_like(q), 0
        for n in md.prompt_lens_cpu_runtime.tolist():
            out[row:row + n] = torch.cumsum(q[row:row + n], dim=0)
            row += n
        return out, None


def _batch(rank, reqs):
    """reqs: [(req_id, new_len, prefix_len)] of this rank's context call (a dummy is (id, 1, 0))."""
    g = torch.Generator().manual_seed(100 + rank)
    n = sum(r[1] for r in reqs)
    md = SimpleNamespace(num_contexts=len(reqs), request_ids=[r[0] for r in reqs],
                         prompt_lens_cpu_runtime=torch.tensor([r[1] for r in reqs]),
                         kv_lens_runtime=torch.tensor([r[2] + r[1] for r in reqs]), num_tokens=n,
                         all_rank_num_tokens=None)
    emb = torch.randn(n, H, generator=g, dtype=torch.float64)
    pos = torch.cat([torch.arange(p, p + m) for _, m, p in reqs]).view(1, -1)
    return md, emb, pos


def _forward(rank, md, emb, pos, spec, step):
    attn = _Attn()
    if step is not None:
        emb = step.lend_rows(emb)
        pos = step.positions(pos)
        undo = step.wrap_capture(spec)
        md.all_rank_num_tokens = list(step.layout.planned)
    h = emb + 0.001 * pos.reshape(-1, 1).to(emb.dtype)
    for layer in range(LAYERS):
        q = torch.tanh(h * 1.5) + 0.01 * pos.reshape(-1, 1).to(h.dtype)
        out, _ = step.attention(attn, q, None, None, md, (), {}) if step is not None else attn._attn_impl(q, None, None, md)
        h = h + 0.1 * out
        spec.maybe_capture_hidden_states(layer, h)
    out = h * 2.0
    if step is not None:
        undo()
        out = step.return_rows(out, spec)
    return out


def _run(batches, plan, transport="ag"):
    gather = _Gather()
    p2p = _P2P()
    results = [None] * W
    errors = []
    counts = [b[1].shape[0] for b in batches]

    def body(rank):
        try:
            md, emb, pos = batches[rank]
            md = SimpleNamespace(**vars(md))
            md.all_rank_num_tokens = list(counts)
            spec = _Spec(emb.shape[0])
            step = None
            if plan is not None:
                rt = SimpleNamespace(mapping=None, rank=rank, transport=transport,
                                     send=lambda t, dst, r=rank: p2p.send(r, t, dst),
                                     recv=lambda t, src, r=rank: p2p.recv(r, t, src),
                                     on_comm=lambda *t: contextlib.nullcontext(), join_comm=lambda: None)
                row0 = ss.SeqSplitRuntime._row0(SimpleNamespace(rank=rank), plan, md)
                step = ss.Step(rt, ss.Layout(plan, rank, W, counts, row0), md)
            out = _forward(rank, md, emb, pos, spec, step)
            results[rank] = (out, spec.captured_hidden_states[:emb.shape[0]].clone())
        except Exception as exc:  # noqa: BLE001
            errors.append((rank, exc))
            gather.barrier.abort()

    orig = ss._allgather
    ss._allgather = lambda x, mapping, sizes: gather(threading.current_thread().rank, x, sizes)
    try:
        threads = []
        for r in range(W):
            t = threading.Thread(target=body, args=(r,))
            t.rank = r
            threads.append(t)
            t.start()
        for t in threads:
            t.join()
    finally:
        ss._allgather = orig
    assert not errors, errors
    return results


def _rows(batches):
    rows = []
    for md, emb, _ in batches:
        r = [0] * len(ROW_FIELDS)
        real = [(i, n, p) for i, n, p in zip(md.request_ids, md.prompt_lens_cpu_runtime.tolist(),
                                              (md.kv_lens_runtime - md.prompt_lens_cpu_runtime).tolist()) if i >= 0]
        if real:
            deepest = max(real, key=lambda x: (x[1] * (x[2] + x[1] / 2), x[2]))
            r[ssp.REQ], r[ssp.NEW_LEN], r[ssp.PREFIX_LEN] = deepest
        else:
            r[ssp.REQ] = -1
        r[ssp.TOKENS] = sum(x[1] for x in real)
        rows.append(r)
    return rows


@pytest.mark.parametrize("calls", [
    # one owner (a long chunk), two helpers with work, one idle rank with a dummy row
    [[(7, 6000, 50_000)], [(1, 700, 10)], [(2, 300, 0)], [(-5, 1, 0)]],
    # two owners
    [[(7, 6000, 9_000)], [(8, 5000, 3_000)], [(2, 200, 0)], [(-5, 1, 0)]],
    # the lent chunk is the owner's second request
    [[(3, 400, 100), (7, 6400, 20_000)], [(-5, 1, 0)], [(2, 900, 0)], [(-6, 1, 0)]],
])
@pytest.mark.parametrize("transport", ["ag", "p2p"])
def test_lending_is_exact(calls, transport):
    batches = [_batch(r, c) for r, c in enumerate(calls)]
    plan = ssp.build_plan(1, _rows(batches), min_excess=512, align=32)
    assert plan is not None
    base = _run(batches, None)
    lent = _run(batches, plan, transport)
    for r in range(W):
        assert lent[r][0].shape == base[r][0].shape
        assert torch.equal(lent[r][0], base[r][0]), f"rank {r} output"
        assert torch.equal(lent[r][1], base[r][1]), f"rank {r} capture"


def test_layout_counts_move_rows_between_ranks():
    batches = [_batch(r, c) for r, c in enumerate([[(7, 6000, 50_000)], [(1, 700, 10)], [(2, 300, 0)], [(-5, 1, 0)]])]
    plan = ssp.build_plan(1, _rows(batches), min_excess=512, align=32)
    counts = [b[1].shape[0] for b in batches]
    lo = ss.Layout(plan, 0, W, counts, 0)
    assert sum(lo.planned) == sum(counts)
    assert lo.planned[0] == counts[0] - lo.lent and lo.lent == plan.lent
    assert lo.up_sizes[0] == 0 and lo.down_sizes[0] == plan.lent
