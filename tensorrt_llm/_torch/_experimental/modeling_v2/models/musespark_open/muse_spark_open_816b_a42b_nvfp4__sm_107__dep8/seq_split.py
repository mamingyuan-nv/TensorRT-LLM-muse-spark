# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ctx lever ``ctx_seq_split``: row lending on a disaggregated context server (attention DP; opt README 21).

The executor's per-step plan (``pyexecutor/seq_split_plan.SeqSplitPlan``, ``RuntimeHooks.seq_split``) names, per owner
rank, the leading ``lent`` rows of its deepest context chunk and the helper ranks that run them. In a planned forward:

* inputs: every owner drops its lent rows' embeddings and positions; every helper appends the rows it borrows (their
  embeddings come from the owners in one exchange; their positions are the chunk's ``prefix_len + offset + i``);
* MoE: ``attn_metadata.all_rank_num_tokens`` is the planned per-rank row count for the forward (restored after), so
  every MoE layer's dispatch / combine treats a borrowed row as one of the helper's rows;
* attention (every layer, ``Dep8Attention._attn_impl``): helpers send the borrowed rows' fused Q/K/V (after the prep:
  per-head norms, query scale, RoPE) to the owners, which put them back in their chunk's place and run the layer's
  attention unchanged (KV append, head split, FUSE / MI); the owners send the lent rows' attention output back;
* DFlash capture: an owner captures its rows with the lent rows' place left empty; the helpers capture their own rows
  as before and keep the borrowed rows' capture aside;
* output: after the layers the helpers send the borrowed rows' final hidden state and captures to the owners, which
  put them in place, so the forward's output and capture buffer match the attention metadata on every rank.

The exchanges are variable-size all-gathers over the attention-DP group (NCCL broadcasts in one group): two per layer,
three per forward. Every rank holds the same plan and the same ``all_rank_num_tokens``, so every rank issues the same
collectives; a rank whose batch does not match the plan raises (a plan / batch mismatch is a bug, never a load state).
Without a plan the forward is today's, untouched.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

REQ_ID_MASK = (1 << 63) - 1
LOG_S = 60.0


def _allgather(x: torch.Tensor, mapping: Any, sizes: Sequence[int]) -> torch.Tensor:
    from tensorrt_llm._torch.distributed import allgather

    if sum(sizes) == 0:
        return x[:0]
    return allgather(x.contiguous(), mapping, dim=0, sizes=list(sizes))


class Layout:
    """Host-side bookkeeping of one planned forward on one rank (pure: plan + this rank's batch facts).

    ``up`` exchanges carry the borrowed rows, helper -> owner (sizes ``up_sizes``: rows each rank borrows, in the
    helper's order: its segments sorted by (owner, offset)); ``down`` exchanges carry the lent rows, owner -> helper
    (sizes ``down_sizes``: rows each rank lends, in chunk order)."""

    def __init__(self, plan: Any, rank: int, world: int, counts: Sequence[int], row0: Optional[int]):
        self.rank = rank
        self.counts = [int(c) for c in counts]
        segs = list(plan.segments)
        self.up_sizes = [sum(s.length for s in segs if s.helper_rank == r) for r in range(world)]
        self.down_sizes = [sum(s.length for s in segs if s.owner_rank == r) for r in range(world)]
        self.planned = list(self.counts)
        for s in segs:
            self.planned[s.owner_rank] -= s.length
            self.planned[s.helper_rank] += s.length
        lend = plan.lend_of(rank)
        self.lent = int(lend.lent) if lend is not None else 0
        self.row0 = row0 if self.lent else None
        # the rows this rank borrows, in its order, and their positions
        self.borrowed = [s for s in segs if s.helper_rank == rank]
        self.own_rows = self.counts[rank] - self.lent  # rows of this rank's own batch it runs
        self.positions: List[int] = []
        for s in self.borrowed:
            lend_s = plan.lend_of(s.owner_rank)
            self.positions.extend(range(lend_s.prefix_len + s.offset, lend_s.prefix_len + s.offset + s.length))
        # where each of this owner's segments sits in an up-gather (rows), in chunk order
        up_start = [sum(self.up_sizes[:r]) for r in range(world)]
        self.owner_pieces: List[Tuple[int, int]] = []
        if self.lent:
            for s in sorted((s for s in segs if s.owner_rank == rank), key=lambda s: s.offset):
                inner = sum(t.length for t in segs if t.helper_rank == s.helper_rank
                            and (t.owner_rank, t.offset) < (s.owner_rank, s.offset))
                self.owner_pieces.append((up_start[s.helper_rank] + inner, s.length))
        # where each of this helper's segments sits in a down-gather (rows), in the helper's order
        down_start = [sum(self.down_sizes[:r]) for r in range(world)]
        self.helper_pieces = [(down_start[s.owner_rank] + s.offset, s.length) for s in self.borrowed]

    @property
    def borrowed_rows(self) -> int:
        return self.up_sizes[self.rank]


def _take(rows: torch.Tensor, pieces: Sequence[Tuple[int, int]]) -> List[torch.Tensor]:
    return [rows[a:a + n] for a, n in pieces]


class Step:
    """One planned forward on this rank: the layout plus the tensors the hooks need."""

    def __init__(self, rt: "SeqSplitRuntime", layout: Layout, md: Any):
        self.rt = rt
        self.layout = layout
        self.md = md
        self.side: Optional[torch.Tensor] = None  # borrowed rows' captures [borrowed, H x layers]

    # -- inputs --------------------------------------------------------------------------------------------------
    def lend_rows(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` [rows, ...] of this rank's batch -> the rows it runs: an owner drops its lent rows, a helper appends
        the rows it borrows (from the owners' lent rows of ``x``'s kind: one down exchange)."""
        lo = self.layout
        lent_part = x[lo.row0:lo.row0 + lo.lent] if lo.lent else x[:0]
        gathered = _allgather(lent_part, self.rt.mapping, lo.down_sizes)
        if lo.lent:
            x = torch.cat([x[:lo.row0], x[lo.row0 + lo.lent:]], dim=0)
        if lo.borrowed_rows:
            x = torch.cat([x] + _take(gathered, lo.helper_pieces), dim=0)
        return x

    def positions(self, position_ids: torch.Tensor) -> torch.Tensor:
        lo = self.layout
        flat = position_ids.reshape(-1)
        if lo.lent:
            flat = torch.cat([flat[:lo.row0], flat[lo.row0 + lo.lent:]])
        if lo.borrowed_rows:
            flat = torch.cat([flat, torch.tensor(lo.positions, dtype=flat.dtype, device=flat.device)])
        return flat.view(1, -1) if position_ids.dim() == 2 else flat

    # -- attention -----------------------------------------------------------------------------------------------
    def attention(self, attn: Any, q: torch.Tensor, k: Any, v: Any, md: Any, args: tuple, kwargs: dict):
        lo, mapping = self.layout, self.rt.mapping
        up = _allgather(q[q.shape[0] - lo.borrowed_rows:] if lo.borrowed_rows else q[:0], mapping, lo.up_sizes)
        if lo.lent:
            q = torch.cat([q[:lo.row0]] + _take(up, lo.owner_pieces) + [q[lo.row0:]], dim=0)
        out, out_sf = attn._attn_impl(q, k, v, md, *args, **kwargs)
        if out_sf is not None:
            raise RuntimeError(f"{_dispatch.TAG} dep8 ctx_seq_split: a quantized attention output is not lent")
        lent_out = out[lo.row0:lo.row0 + lo.lent] if lo.lent else out[:0]
        down = _allgather(lent_out, mapping, lo.down_sizes)
        if lo.lent:
            out = torch.cat([out[:lo.row0], out[lo.row0 + lo.lent:]], dim=0)
        if lo.borrowed_rows:
            out = torch.cat([out] + _take(down, lo.helper_pieces), dim=0)
        return out, None

    # -- DFlash capture ------------------------------------------------------------------------------------------
    def wrap_capture(self, spec: Any):
        """Replace ``spec.maybe_capture_hidden_states`` on the instance for this forward; returns the undo."""
        had = "maybe_capture_hidden_states" in vars(spec)
        orig = spec.maybe_capture_hidden_states
        buf = getattr(spec, "captured_hidden_states", None)
        if buf is None:
            return lambda: None
        lo = self.layout
        width = buf.shape[1]
        hidden = int(spec.hidden_size)
        if lo.borrowed_rows:
            self.side = torch.zeros(lo.borrowed_rows, width, dtype=buf.dtype, device=buf.device)

        def capture(layer_id, hidden_states, residual=None):
            h = hidden_states + residual if residual is not None else hidden_states
            if lo.lent:
                gap = h.new_zeros((lo.lent,) + tuple(h.shape[1:]))
                h = torch.cat([h[:lo.row0], gap, h[lo.row0:]], dim=0)
            elif lo.borrowed_rows:
                i = spec._layer_to_idx.get(layer_id)
                if i is not None:
                    self.side[:, i * hidden:(i + 1) * hidden] = h[h.shape[0] - lo.borrowed_rows:].to(buf.dtype)
                h = h[:h.shape[0] - lo.borrowed_rows]
            return orig(layer_id, h, None)

        spec.maybe_capture_hidden_states = capture

        def undo():
            if had:
                spec.maybe_capture_hidden_states = orig
            else:
                del spec.maybe_capture_hidden_states

        return undo

    # -- output --------------------------------------------------------------------------------------------------
    def return_rows(self, out: torch.Tensor, spec: Any) -> torch.Tensor:
        """After the layers: the borrowed rows' final hidden state (and captures) go back to their owners."""
        lo, mapping = self.layout, self.rt.mapping
        buf = getattr(spec, "captured_hidden_states", None) if spec is not None else None
        width = out.shape[1] + (buf.shape[1] if buf is not None else 0)
        if lo.borrowed_rows:
            mine = out[out.shape[0] - lo.borrowed_rows:]
            if buf is not None:
                mine = torch.cat([mine, self.side.to(mine.dtype)], dim=1)
            out = out[:out.shape[0] - lo.borrowed_rows]
        else:
            mine = out.new_zeros(0, width)
        back = _allgather(mine, mapping, lo.up_sizes)
        if lo.lent:
            pieces = _take(back, lo.owner_pieces)
            rows = torch.cat(pieces, dim=0)
            out = torch.cat([out[:lo.row0], rows[:, :out.shape[1]].to(out.dtype), out[lo.row0:]], dim=0)
            if buf is not None:
                buf[lo.row0:lo.row0 + lo.lent].copy_(rows[:, out.shape[1]:].to(buf.dtype))
        return out


class SeqSplitRuntime:
    """``RuntimeHooks.seq_split`` and the per-forward driver (``Dep8Core.forward`` hands planned steps here)."""

    def __init__(self, mapping: Any):
        self.mapping = mapping
        self.rank = int(mapping.tp_rank)
        self.world = int(mapping.tp_size)
        self._plan = None
        self.step: Optional[Step] = None
        self.stats: Counter = Counter()
        self._t_log = time.monotonic()

    # RuntimeHooks.seq_split
    def set_plan(self, plan: Optional[Any]) -> None:
        self._plan = plan

    @property
    def pending(self) -> bool:
        return self._plan is not None

    def _row0(self, plan: Any, md: Any) -> Optional[int]:
        lend = plan.lend_of(self.rank)
        if lend is None:
            return None
        count = int(md.num_contexts)
        ids = [int(x) & REQ_ID_MASK for x in (md.request_ids or [])[:count]]
        q_lens = [int(x) for x in md.prompt_lens_cpu_runtime[:count].tolist()]
        kv_lens = [int(x) for x in md.kv_lens_runtime[:count].tolist()]
        rid = int(lend.req_id) & REQ_ID_MASK
        if rid not in ids:
            raise RuntimeError(f"{_dispatch.TAG} dep8 ctx_seq_split: step {plan.step}: lent request {rid} is not in this "
                               f"rank's context call {ids}")
        i = ids.index(rid)
        if q_lens[i] != lend.new_len or kv_lens[i] != lend.prefix_len + lend.new_len:
            raise RuntimeError(f"{_dispatch.TAG} dep8 ctx_seq_split: step {plan.step}: request {rid} has (new {q_lens[i]}, "
                               f"kv {kv_lens[i]}) in the call, the plan says (new {lend.new_len}, kv "
                               f"{lend.prefix_len + lend.new_len})")
        return sum(q_lens[:i])

    def forward(self, core: Any, md: Any, input_ids, position_ids, inputs_embeds, kwargs: dict) -> torch.Tensor:
        plan, self._plan = self._plan, None
        counts = [int(c) for c in md.all_rank_num_tokens]
        layout = Layout(plan, self.rank, self.world, counts, self._row0(plan, md))
        step = Step(self, layout, md)
        if inputs_embeds is None:
            inputs_embeds = core.embed_tokens(input_ids)
        if inputs_embeds.shape[0] != counts[self.rank]:
            raise RuntimeError(f"{_dispatch.TAG} dep8 ctx_seq_split: step {plan.step}: {inputs_embeds.shape[0]} input rows, "
                               f"all_rank_num_tokens says {counts[self.rank]}")
        embeds = step.lend_rows(inputs_embeds)
        positions = step.positions(position_ids) if position_ids is not None else None
        spec = kwargs.get("spec_metadata")
        undo = step.wrap_capture(spec) if spec is not None else (lambda: None)
        saved = md.all_rank_num_tokens
        md.all_rank_num_tokens = list(layout.planned)
        self.step = step
        try:
            out = core._prefill.forward(md, input_ids=None, position_ids=positions, inputs_embeds=embeds, **kwargs)
        finally:
            self.step = None
            md.all_rank_num_tokens = saved
            undo()
        out = step.return_rows(out, spec)
        st = self.stats
        st["steps"] += 1
        st["lent" if layout.lent else "borrowed" if layout.borrowed_rows else "idle"] += 1
        st["rows"] += layout.lent + layout.borrowed_rows
        now = time.monotonic()
        if now - self._t_log >= LOG_S:
            logger.info(f"{_dispatch.TAG} dep8 ctx_seq_split: rank {self.rank}: last {now - self._t_log:.0f} s "
                        f"{st['steps']} planned forwards (lent {st['lent']}, borrowed {st['borrowed']}, idle "
                        f"{st['idle']}), {st['rows']} rows moved")
            st.clear()
            self._t_log = now
        return out


def install(text_model: Any, mapping: Any) -> SeqSplitRuntime:
    """Arm row lending on the text model: the runtime as ``RuntimeHooks.seq_split`` and on every attention layer."""
    rt = SeqSplitRuntime(mapping)
    text_model._d8_seq_split = rt
    extra = dict(getattr(text_model, "_d8_runtime_extra", None) or {})
    extra["seq_split"] = rt
    text_model._d8_runtime_extra = extra
    for layer in text_model.layers:
        layer.self_attn._d8_seq_split = rt
    return rt
