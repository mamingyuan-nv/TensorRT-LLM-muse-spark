# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``prep_append_fold`` (``kernels/prep_append_fold``): the host routing in ``Dep8Attention`` and the
padding-page guard.

CPU, with a stand-in fold: ``forward`` arms the call's metadata only on a step the fold takes and clears every per-call
field afterwards (also on an exception); ``preprocess_qkv`` returns the fold's operand and gate and leaves the folded call
for ``_attn_impl``, and serves the built-in prep on a decline or when the op refuses the operands; ``_attn_impl`` runs the
built-in method inside the fold's scope and reports the outcome; the install refusals; the lever order and the
gen_pad_route step observers. CUDA: the padding-page guard (a padding row must never append onto a page a live row owns).
The fold's kernel and the eliding swap are the colleague's TEP pieces, called unchanged. The bitwise evidence on served
state (graph-shadow arm mg10s2, 0 live-owned differences over 70,180 calls) came from diagnostics that stay on s8gb300
(7667aa6..08d1abd) and are not part of this lever.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    attention as d8attn,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.prep_append_fold import (  # noqa: E501
    layer as fold_layer,
)

Dep8Attention = d8attn.Dep8Attention


class _Fold:
    def __init__(self, takes=True, decline=None, refuse=False):
        self._takes, self._decline, self._refuse = takes, decline, refuse
        self.calls = []
        self.mr = SimpleNamespace(_is_shape_decline=lambda r: r.startswith("shape"))

    def takes(self, md):
        return self._takes

    def decline(self, attention, qkv, md):
        return self._decline

    def prep(self, attention, qkv, position_ids, md):
        if self._refuse:
            raise ValueError("refused")
        self.calls.append("prep")
        return "fold_qkv", "fold_gate", "FOLDED"

    def declined(self, reason):
        self.calls.append(("declined", reason))

    def scope(self, folded):
        self.calls.append(("scope", folded))
        return contextlib.nullcontext()

    def after(self, layer_idx, folded):
        self.calls.append(("after", folded))


def _attention(fold):
    a = Dep8Attention.__new__(Dep8Attention)
    torch.nn.Module.__init__(a)
    a._d8_fold = fold
    a._d8_prep = object()
    a.layer_idx = 3
    a._fits_prep = lambda qkv, pos: True
    a._d8_prep_call = lambda qkv, pos: ("builtin_qkv", None, None, "builtin_gate")
    return a


def test_preprocess_folds_and_leaves_the_call_for_attn_impl():
    fold = _Fold()
    a = _attention(fold)
    a._d8_fold_md = "md"
    assert a.preprocess_qkv(torch.empty(16, 4), None) == ("fold_qkv", None, None, "fold_gate")
    assert a._d8_folded == "FOLDED" and fold.calls == ["prep"]


@pytest.mark.parametrize("kw, logged", [({"decline": "no KV cache manager"}, True), ({"decline": "shape 9 rows"}, False),
                                        ({"refuse": True}, True)])
def test_preprocess_serves_the_builtin_prep_otherwise(kw, logged):
    fold = _Fold(**kw)
    a = _attention(fold)
    a._d8_fold_md = "md"
    assert a.preprocess_qkv(torch.empty(16, 4), None) == ("builtin_qkv", None, None, "builtin_gate")
    assert a._d8_folded is None
    assert any(isinstance(c, tuple) and c[0] == "declined" for c in fold.calls) == logged


def test_preprocess_without_armed_metadata_is_the_builtin_prep():
    fold = _Fold()
    a = _attention(fold)
    assert a.preprocess_qkv(torch.empty(16, 4), None) == ("builtin_qkv", None, None, "builtin_gate")
    assert fold.calls == []


def _attn_args():
    return (None, None, "md", None, None, None, None, None)


def test_attn_impl_runs_inside_the_scope_and_reports(monkeypatch):
    fold = _Fold()
    a = _attention(fold)
    seen = []
    monkeypatch.setattr(d8attn.MuseSparkOpenAttention, "_attn_impl",
                        lambda self, *args, **kw: seen.append(self._d8_folded) or ("out", None))
    a._d8_folded = "FOLDED"
    # the inner call takes the plain path: no swa_persist / decode / context / verify set on this module
    assert a._attn_impl("q", *_attn_args()) == ("out", None)
    assert seen == [None]
    assert fold.calls == [("scope", "FOLDED"), ("after", "FOLDED")]


@pytest.mark.parametrize("takes", [True, False])
def test_forward_arms_only_steps_the_fold_takes_and_clears_after(monkeypatch, takes):
    fold = _Fold(takes=takes)
    a = _attention(fold)
    seen = []

    def fake_forward(self, position_ids, hidden_states, attn_metadata, **kw):
        seen.append(self._d8_fold_md)
        self._d8_folded = "left over"
        raise RuntimeError("boom")

    monkeypatch.setattr(d8attn.MuseSparkOpenAttention, "forward", fake_forward)
    with pytest.raises(RuntimeError):
        a.forward(None, torch.empty(1), "md")
    assert seen == (["md"] if takes else [None])
    if takes:
        assert a._d8_fold_md is None and a._d8_folded is None


def test_install_refuses_a_layer_without_preattn_prep(monkeypatch):
    a = _attention(None)
    a._d8_prep = None
    a.attn_backend, a.support_fused_qkv, a.head_dim = "TRTLLM", True, 64
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=a)])
    with pytest.raises(ValueError, match="no preattn_prep"):
        fold_layer.install(model)


def test_install_refuses_a_model_without_dep8_attention():
    with pytest.raises(ValueError, match="no Dep8Attention"):
        fold_layer.install(SimpleNamespace(layers=[SimpleNamespace(self_attn=None)]))


def test_the_lever_list_keeps_gen_pad_route_last():
    assert gen_levers.LEVERS[-1] == "gen_pad_route" and "prep_append_fold" in gen_levers.LEVERS


def test_gen_pad_route_writer_calls_the_step_observers():
    w = gen_levers.RealRowsWriter(8, device="cpu")
    seen = []
    w.observers = [seen.append]
    batch = SimpleNamespace(context_requests=[], generation_requests=[])
    w.before_forward(batch)
    w.before_forward(batch)
    assert seen == [1, 2]


def _guard_fold(real_rows):
    fold = fold_layer.PrepAppendFold.__new__(fold_layer.PrepAppendFold)
    fold.guard = torch.zeros(2, dtype=torch.int64, device="cuda")
    fold.guard_layer = 0
    fold._guard_logged = False
    fold._guard_host = None
    fold._guard_event = None
    fold._guard_off_logged = False
    model = SimpleNamespace(_d8_forward_rows=SimpleNamespace(rows=torch.tensor([real_rows], dtype=torch.int32, device="cuda")))
    fold.model_ref = lambda: model
    return fold


def _guard_md(lens):
    return SimpleNamespace(tokens_per_block=32, kv_lens_cuda_runtime=torch.tensor(lens, dtype=torch.int32, device="cuda"))


def _tables(k_pages_by_block):
    t = torch.tensor(k_pages_by_block, dtype=torch.int32, device="cuda")  # [seqs, blocks] K pages
    return torch.stack((t, t + 1), 1)  # [seqs, 2 (K, V), blocks]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device guard")
def test_padding_page_guard_counts_steps_and_flags_a_live_page_written_by_padding():
    seqs, q = 4, 8  # sequences 0, 1 live (16 real rows); 2, 3 padding on the reserved dummy page 90
    fold = _guard_fold(real_rows=16)
    md = _guard_md([100, 40, 15, 15])
    fold._guard_pages(_tables([[10, 11, 12, 13], [20, 21, 22, 23], [90, 0, 0, 0], [90, 0, 0, 0]]), md, seqs * q, seqs)
    assert fold.guard.tolist() == [1, 0]  # padding rows share only the dummy page
    fold._guard_pages(_tables([[10, 11, 12, 13], [20, 21, 22, 23], [21, 0, 0, 0], [90, 0, 0, 0]]), md, seqs * q, seqs)
    assert fold.guard.tolist() == [2, 1]  # padding sequence 2 writes live sequence 1's page 21
    fold.poll_guard(101)  # issues the non-blocking copy; nothing read yet (no host sync)
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match="padding row wrote a page a live"):
        fold.poll_guard(201)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
def test_padding_page_guard_is_capturable_and_polls_quietly_without_overlap(monkeypatch):
    seqs, q = 4, 8
    fold = _guard_fold(real_rows=16)
    md = _guard_md([100, 40, 15, 15])
    tables = _tables([[10, 11, 12, 13], [20, 21, 22, 23], [90, 0, 0, 0], [90, 0, 0, 0]])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fold._guard_pages(tables, md, seqs * q, seqs)  # warm-up outside capture
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    fold.guard.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fold._guard_pages(tables, md, seqs * q, seqs)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert fold.guard.tolist() == [3, 0]
    lines = []
    monkeypatch.setattr(fold_layer.logger, "info", lines.append)
    fold.poll_guard(50)  # not a poll step
    fold.poll_guard(101)  # copy issued
    torch.cuda.synchronize()
    fold.poll_guard(201)  # read: 3 checked, 0 overlaps -> one engagement line
    torch.cuda.synchronize()
    fold.poll_guard(301)
    assert len(lines) == 1 and "3 steps checked" in lines[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device guard")
def test_padding_page_guard_covers_every_row_position_when_q_spans_pages(monkeypatch):
    seqs, q = 3, 8  # live sequence 0 writes positions 28..35 = pages of blocks 0 and 1 (32-token pages)
    fold = _guard_fold(real_rows=8)
    md = _guard_md([36, 15, 15])
    fold._guard_pages(_tables([[10, 11, 0], [11, 0, 0], [90, 0, 0]]), md, seqs * q, seqs)
    assert fold.guard.tolist() == [1, 1]  # padding sequence 1 writes page 11, which live sequence 0 writes too
    warnings = []
    monkeypatch.setattr(fold_layer.logger, "warning", warnings.append)
    fold.guard.zero_()
    fold.model_ref = lambda: SimpleNamespace()  # no gen_pad_route writer: the guard is off, said once
    for step in (101, 201, 301, 401):
        fold.poll_guard(step)
        torch.cuda.synchronize()
    assert len(warnings) == 1 and "gen_pad_route is not installed" in warnings[0]
