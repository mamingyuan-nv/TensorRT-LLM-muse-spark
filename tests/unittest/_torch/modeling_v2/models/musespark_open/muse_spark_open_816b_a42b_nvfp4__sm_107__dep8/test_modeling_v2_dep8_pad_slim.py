# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pad rank's slim forward (``pad_slim``, MUSESPARK_OPEN_DEP8_PAD_SLIM): host-only.

* the opt-in and the target choice: off, every step takes the built-in target; on, only a forward whose every row
  is the padding reserve (outside a capture) takes ``PadTarget`` -- a rank with any real request takes exactly the
  target it takes with the switch off, so its own forward is unchanged;
* ``PadTarget.forward`` issues, per decoder layer and in layer order, the head-split helper duties of the global
  layers (the order ``attention._attn_impl`` gives a non-owner) before that layer's MoE round, one MoE round per
  layer on the same attention metadata, never an attention module; a pad named as an owner falls back.
No GPU, no model: the core, its layers, the MoE and the head-split runtime are recording fakes.
"""

import types

import pytest

pad_slim = pytest.importorskip(
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.pad_slim")

RESERVE = pad_slim.ADP_PAD_RESERVE_REQUEST_ID


def _md(num_contexts=0, ids=(RESERVE,)):
    return types.SimpleNamespace(num_contexts=num_contexts, request_ids=list(ids))


@pytest.mark.parametrize("raw, armed", [(None, False), ("0", False), ("1", True), (" 1 ", True)])
def test_opt_in(raw, armed):
    env = {} if raw is None else {pad_slim.ENV: raw}
    assert pad_slim.enabled(env) is armed


def test_opt_in_rejects_other_values():
    with pytest.raises(ValueError):
        pad_slim.enabled({pad_slim.ENV: "yes"})


def test_choice_off_is_the_built_in_choice():
    prefill, decode = object(), object()
    for md in (_md(), _md(ids=(17,)), _md(num_contexts=1, ids=(17,))):
        expected = prefill if md.num_contexts else decode
        assert pad_slim.choose(prefill, decode, None, md) is expected


def test_choice_on(monkeypatch):
    prefill, decode, pad = object(), object(), object()
    monkeypatch.setattr(pad_slim.torch.cuda, "is_current_stream_capturing", lambda: False)
    assert pad_slim.choose(prefill, decode, pad, _md()) is pad
    assert pad_slim.choose(prefill, decode, pad, _md(ids=(RESERVE, RESERVE))) is pad
    # any real request: the target the rank takes with the switch off
    assert pad_slim.choose(prefill, decode, pad, _md(ids=(17,))) is decode
    assert pad_slim.choose(prefill, decode, pad, _md(ids=(RESERVE, 17))) is decode
    assert pad_slim.choose(prefill, decode, pad, _md(num_contexts=1, ids=(RESERVE, 17))) is prefill
    # the empty-batch dummy and the warm-up dummies use id 0, never the reserve's
    assert pad_slim.choose(prefill, decode, pad, _md(ids=(0,))) is decode
    assert pad_slim.choose(prefill, decode, pad, _md(ids=())) is decode
    monkeypatch.setattr(pad_slim.torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pad_slim.choose(prefill, decode, pad, _md()) is decode


class _Rec:
    def __init__(self):
        self.events = []


class _HS:
    """A head-split runtime fake: global layers 1 and 5 of 8."""

    def __init__(self, rec, role):
        self.rec = rec
        self.sink = types.SimpleNamespace(role=role)
        self.gidx = {1: 0, 5: 1}

    def log_digest(self, role):
        self.rec.events.append(("log_digest",))

    def set_owner_call(self, call):
        assert call is None
        self.rec.events.append(("set_owner_call", None))

    def helper_run(self, role, gidx):
        self.rec.events.append(("helper_run", gidx))

    def parity_free(self, role, gidx):
        self.rec.events.append(("parity_free", gidx))

    def end_step(self):
        self.rec.events.append(("end_step",))
        self.sink.role = None


class _T:
    """A tensor fake: dtype casts and scaling keep a tag."""

    def __init__(self, tag):
        self.tag = tag

    def to(self, dtype):
        return _T(f"{self.tag}.to({dtype})")

    def __mul__(self, k):
        return _T(f"{self.tag}*{k}")


def _core(rec, hs, m_emb=1.0):
    def attention_called(*a, **k):
        raise AssertionError("the pad target ran an attention module")

    layers = []
    for i in range(8):
        attn = types.SimpleNamespace(_d8_head_split=hs if i in (1, 5) else None, forward=attention_called)
        attn.__call__ = attention_called
        ff = (lambda i: lambda x, md: rec.events.append(("moe", i, x.tag, md)))(i)
        pre = {1: (lambda m, args: rec.events.append(("pre_hook", m.layer_idx, args)))}
        post = {2: (lambda m, args, out: rec.events.append(("post_hook", m.layer_idx, args))),
                3: (lambda m, args, kwargs, out: rec.events.append(("post_hook_kw", m.layer_idx, args, kwargs)))}
        layers.append(types.SimpleNamespace(layer_idx=i, self_attn=attn, feed_forward=ff, _forward_pre_hooks=pre,
                                            _forward_hooks=post, _forward_pre_hooks_with_kwargs={},
                                            _forward_hooks_with_kwargs={3: True}))
    return types.SimpleNamespace(
        layers=layers,
        dtype="bf16",
        m_emb=m_emb,
        embed_tokens=lambda ids: _T(f"embed({ids})"),
        embed_norm=lambda t: _T(f"norm({t.tag})"),
        norm=lambda t: _T(f"final({t.tag})"),
    )


def _incoming():
    return types.SimpleNamespace(chunk=None, incoming=("share",))


def test_forward_order_with_a_helper_role():
    rec = _Rec()
    hs = _HS(rec, _incoming())
    md = _md()
    spec = types.SimpleNamespace(maybe_capture_hidden_states=lambda i, h, r: rec.events.append(("capture", i)))
    out = pad_slim.PadTarget(_core(rec, hs), fallback=None).forward(md, input_ids="ids", spec_metadata=spec)
    moe = [e for e in rec.events if e[0] == "moe"]
    assert [e[1] for e in moe] == list(range(8))                      # one MoE round per layer, in layer order
    assert all(e[3] is md for e in moe)                               # on the step's own metadata
    assert len({e[2] for e in moe}) == 1                              # the same (normalized embedding) input
    order = [e for e in rec.events if e[0] not in ("capture", "pre_hook", "post_hook", "post_hook_kw")]
    assert order == [
        ("set_owner_call", None),
        ("moe", 0, moe[0][2], md),
        ("log_digest",), ("helper_run", 0), ("parity_free", 0),       # global layer 1's attention break ...
        ("moe", 1, moe[0][2], md),                                    # ... before its MoE round
        ("moe", 2, moe[0][2], md), ("moe", 3, moe[0][2], md), ("moe", 4, moe[0][2], md),
        ("helper_run", 1), ("parity_free", 1), ("end_step",),          # the last global layer closes the step
        ("moe", 5, moe[0][2], md), ("moe", 6, moe[0][2], md), ("moe", 7, moe[0][2], md),
    ]
    assert [e[1] for e in rec.events if e[0] == "capture"] == list(range(8))
    assert out.tag.startswith("final(")


def test_forward_without_incoming_shares_still_frees_its_parity():
    rec = _Rec()
    hs = _HS(rec, types.SimpleNamespace(chunk=None, incoming=()))
    pad_slim.PadTarget(_core(rec, hs), fallback=None).forward(_md(), input_ids="ids")
    assert [e for e in rec.events if e[0] in ("helper_run",)] == []
    assert [e for e in rec.events if e[0] in ("parity_free", "end_step")] == [("parity_free", 0), ("parity_free", 1),
                                                                             ("end_step",)]


def test_forward_without_a_plan_runs_only_the_moe_rounds():
    rec = _Rec()
    hs = _HS(rec, None)
    pad_slim.PadTarget(_core(rec, hs), fallback=None).forward(_md(), input_ids="ids")
    assert [e[0] for e in rec.events if e[0] == "moe" or "hook" not in e[0]] == ["moe"] * 8


def test_a_pad_named_owner_falls_back():
    rec = _Rec()
    hs = _HS(rec, types.SimpleNamespace(chunk=(1, 2, 3), incoming=()))
    fallback = types.SimpleNamespace(forward=lambda md, **kw: ("fallback", md))
    md = _md()
    assert pad_slim.PadTarget(_core(rec, hs), fallback).forward(md, input_ids="ids") == ("fallback", md)
    assert rec.events == []


def test_input_ids_xor_embeds():
    rec = _Rec()
    target = pad_slim.PadTarget(_core(rec, _HS(rec, None)), fallback=None)
    with pytest.raises(ValueError):
        target.forward(_md())
    with pytest.raises(ValueError):
        target.forward(_md(), input_ids="ids", inputs_embeds=_T("e"))


def test_layer_hooks_wrap_each_layer_body():
    """The KV connector's per-layer hooks (and any others) run around each layer's slim body, as the module call does."""
    rec = _Rec()
    hs = _HS(rec, _incoming())
    pad_slim.PadTarget(_core(rec, hs), fallback=None).forward(_md(), input_ids="ids")
    for i in range(8):
        ev = [e for e in rec.events if len(e) > 1 and e[1] == i and e[0] in ("pre_hook", "moe", "post_hook", "post_hook_kw")]
        assert [e[0] for e in ev] == ["pre_hook", "moe", "post_hook", "post_hook_kw"], ev
        assert ev[0][2] == () and ev[2][2] == () and ev[3][3] == {}
    # a global layer's helper duties sit inside its hooks, before its MoE round
    i1 = [k for k, e in enumerate(rec.events) if e[0] == "pre_hook" and e[1] == 1][0]
    assert [e[0] for e in rec.events[i1:i1 + 5]] == ["pre_hook", "log_digest", "helper_run", "parity_free", "moe"]
