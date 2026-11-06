# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 ``static_expert_placement`` loader (``weights.load_layer_placed``) on a synthetic layer.

A port of the v1 dep8_eplb loader test to the target's own text loader, on a synthetic
checkpoint layer with recording stand-in load targets (the real checkpoint runs in the lab):

* with the identity placement every load target receives bitwise what the built-in
  ``load_layer`` hands it, and the consumed keys are the same;
* with the shipped placement the router rows and the expert bias are the built-in's permuted by
  ``new_to_old``, every non-MoE target is the built-in's, and every expert tensor of new id ``j``
  (this rank's weights and block scales, every expert's global and input scales) is checkpoint
  expert ``new_to_old[j]``'s; a BF16-expert layer (no scales) is relabelled the same way;
* a layer the placement cannot apply to (EP 4 under an EP-8 file) is refused, not loaded
  silently in the checkpoint's order; a malformed file is refused;
* the shipped file: 62 layers, 256 experts over 8 ranks, every layer a permutation with 32
  experts per rank.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    weights as d8_weights,
)
from tensorrt_llm._torch.models.checkpoints.hf import musespark_open_weight_mapper as wm

pytestmark = pytest.mark.cpu_only

E, H, EH, I, HEADS, KV, HD, LAYER = 256, 16, 16, 8, 4, 2, 4, 13
CONFIG = SimpleNamespace(
    head_dim=HD, num_attention_heads=HEADS, num_experts=E, hidden_size=H, intermediate_size=I,
    num_hidden_layers=62,
)


class Rec:
    """A load target that records what a loader hands it."""

    def __init__(self):
        self.dtype = torch.float32
        self.data = self
        self.got = []

    def copy_(self, value):
        self.got.append(value.detach().clone())
        return self

    def load_weights(self, ws, *args, **kwargs):
        self.got.append({k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in ws[0].items()})


def stub_layer(ep_size, ep_rank):
    per = E // ep_size
    experts = SimpleNamespace(
        ep_size=ep_size, ep_rank=ep_rank, num_slots=E, layer_load_balancer=None,
        slot_start=ep_rank * per, slot_end=(ep_rank + 1) * per,
        initial_local_expert_ids=list(range(ep_rank * per, (ep_rank + 1) * per)), got=[],
    )
    experts.load_weights = lambda ws: experts.got.append(dict(ws[0]))
    moe = SimpleNamespace(
        router=Rec(), expert_bias=Rec(), pooler=Rec(), unpooler=Rec(),
        pre_expert_norm=SimpleNamespace(weight=Rec()), post_expert_norm_weight=Rec(), experts=experts,
    )
    attn = SimpleNamespace(qkv_proj=Rec(), o_proj=Rec(), prepare_qkv_weight_layout=lambda: None)
    return SimpleNamespace(
        pre_qkv_proj_norm=SimpleNamespace(weight=Rec()), self_attn=attn,
        add_attn=SimpleNamespace(gate=Rec()), add_ffn=SimpleNamespace(gate=Rec()),
        pre_ffn_norm=SimpleNamespace(weight=Rec()), post_ffn_norm=SimpleNamespace(weight=Rec()),
        feed_forward=moe,
    )


def checkpoint_layer(layer, quantized=True, seed=0):
    gen = torch.Generator().manual_seed(seed)
    p = f"model.layers.{layer}"
    r = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    w = {
        f"{p}.self_attn.pre_qkv_proj_norm.weight": r(H),
        f"{p}.self_attn.q_proj.weight": r(HEADS * HD, H),
        f"{p}.self_attn.o_gate_proj.weight": r(HEADS * HD, H),
        f"{p}.self_attn.k_proj.weight": r(KV * HD, H),
        f"{p}.self_attn.v_proj.weight": r(KV * HD, H),
        f"{p}.self_attn.o_proj.weight": r(H, HEADS * HD),
        f"{p}.add_attn.gate": r(1),
        f"{p}.add_ffn.gate": r(1),
        f"{p}.pre_ffn_norm.weight": r(H),
        f"{p}.post_ffn_norm.weight": r(H),
        f"{p}.feed_forward.router.weight": r(E, H),
        f"{p}.feed_forward.expert_bias": r(E),
        f"{p}.feed_forward.pooler.weight": r(EH, H),
        f"{p}.feed_forward.unpooler.weight": r(H, EH),
        f"{p}.feed_forward.pre_expert_norm.weight": r(EH),
        f"{p}.feed_forward.post_expert_norm.weight": r(EH),
        f"{p}.feed_forward.experts.w13_weight": torch.randint(0, 255, (E, 2 * I, EH // 2), generator=gen, dtype=torch.uint8),
        f"{p}.feed_forward.experts.w2_weight": torch.randint(0, 255, (E, EH, I // 2), generator=gen, dtype=torch.uint8),
    }
    if quantized:
        w.update({
            f"{p}.feed_forward.experts.w13_weight_scale": r(E, 2 * I, EH // 16 + 1),
            f"{p}.feed_forward.experts.w2_weight_scale": r(E, EH, 1),
            f"{p}.feed_forward.experts.w13_weight_scale_2": r(E, 2),
            f"{p}.feed_forward.experts.w2_weight_scale_2": r(E),
            f"{p}.feed_forward.experts.w13_input_scale": r(E, 2),
            f"{p}.feed_forward.experts.w2_input_scale": r(E),
        })
    return w


def flatten(layer):
    out = {}
    moe = layer.feed_forward
    targets = (
        ("pre_qkv_proj_norm", layer.pre_qkv_proj_norm.weight), ("qkv_proj", layer.self_attn.qkv_proj),
        ("o_proj", layer.self_attn.o_proj), ("add_attn", layer.add_attn.gate), ("add_ffn", layer.add_ffn.gate),
        ("pre_ffn_norm", layer.pre_ffn_norm.weight), ("post_ffn_norm", layer.post_ffn_norm.weight),
        ("router", moe.router), ("expert_bias", moe.expert_bias), ("pooler", moe.pooler),
        ("unpooler", moe.unpooler), ("pre_expert_norm", moe.pre_expert_norm.weight),
        ("post_expert_norm", moe.post_expert_norm_weight),
    )
    for name, rec in targets:
        for i, v in enumerate(rec.got):
            if isinstance(v, dict):
                for k, t in v.items():
                    out[f"{name}[{i}].{k}"] = t
            else:
                out[f"{name}[{i}]"] = v
    assert len(moe.experts.got) == 1
    for k, t in moe.experts.got[0].items():
        out[f"experts.{k}"] = t
    return out


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def run_builtin(weights, layer_idx, ep, rank):
    layer = stub_layer(ep, rank)
    acc = wm.classify_keys(list(weights.keys()), CONFIG.num_hidden_layers)
    wm.load_layer(SimpleNamespace(config=CONFIG), layer, layer_idx, weights, acc, open_format=False)
    return flatten(layer), set(acc.consumed)


def run_placed(weights, layer_idx, ep, rank, placement):
    layer = stub_layer(ep, rank)
    acc = wm.classify_keys(list(weights.keys()), CONFIG.num_hidden_layers)
    relabelled = d8_weights.load_layer_placed(
        SimpleNamespace(config=CONFIG), layer, layer_idx, weights, acc, placement, open_format=False
    )
    return flatten(layer), set(acc.consumed), relabelled


def placement_of(new_to_old, layer=LAYER, ep_size=8):
    return d8_weights.Placement(sha256="test", ep_size=ep_size, num_experts=E, new_to_old={layer: new_to_old})


def test_the_shipped_placement():
    placement = d8_weights.read_placement()
    assert placement.ep_size == 8 and placement.num_experts == 256
    assert sorted(placement.new_to_old) == list(range(62))
    for layer, n2o in placement.new_to_old.items():
        assert sorted(n2o.tolist()) == list(range(256)), layer
        for r in range(8):
            ids = n2o[32 * r : 32 * r + 32].tolist()
            assert ids == sorted(ids), (layer, r)


def test_a_malformed_placement_is_refused(tmp_path):
    owner = [0] * 33 + [1] * 31 + [r for r in range(2, 8) for _ in range(32)]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": "dep8_eplb/v1", "num_experts": 256, "ep_size": 8, "layers": {"13": owner}}))
    with pytest.raises(ValueError, match="every rank must own 32"):
        d8_weights.read_placement(path)


@pytest.mark.parametrize("rank", [0, 5])
@pytest.mark.parametrize("quantized", [True, False])
def test_the_identity_placement_is_the_builtin_load(rank, quantized):
    weights = checkpoint_layer(LAYER, quantized)
    ref, ref_consumed = run_builtin(weights, LAYER, 8, rank)
    got, consumed, relabelled = run_placed(weights, LAYER, 8, rank, placement_of(torch.arange(E)))
    assert relabelled and got.keys() == ref.keys() and consumed == ref_consumed
    assert all(same(got[k], ref[k]) for k in ref)


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize("quantized", [True, False])
def test_the_shipped_placement_relabels_router_bias_and_experts(rank, quantized):
    weights = checkpoint_layer(LAYER, quantized, seed=rank)
    n2o = d8_weights.read_placement().new_to_old[LAYER]
    ref, ref_consumed = run_builtin(weights, LAYER, 8, rank)
    got, consumed, relabelled = run_placed(weights, LAYER, 8, rank, placement_of(n2o))
    assert relabelled and consumed == ref_consumed
    assert same(got["router[0].weight"], ref["router[0].weight"][n2o])
    assert same(got["expert_bias[0]"], ref["expert_bias[0]"][n2o])
    assert all(same(got[k], ref[k]) for k in ref if not k.startswith(("experts.", "router", "expert_bias")))
    p = f"model.layers.{LAYER}.feed_forward.experts"
    for j in range(32 * rank, 32 * rank + 32):
        o = int(n2o[j])
        assert same(got[f"experts.{j}.w1.weight"], weights[f"{p}.w13_weight"][o, :I])
        assert same(got[f"experts.{j}.w3.weight"], weights[f"{p}.w13_weight"][o, I:])
        assert same(got[f"experts.{j}.w2.weight"], weights[f"{p}.w2_weight"][o])
        if quantized:
            assert same(got[f"experts.{j}.w1.weight_scale"], weights[f"{p}.w13_weight_scale"][o, :I])
            assert same(got[f"experts.{j}.w2.weight_scale"], weights[f"{p}.w2_weight_scale"][o])
    if quantized:
        for j in range(E):
            o = int(n2o[j])
            assert same(got[f"experts.{j}.w3.weight_scale_2"], weights[f"{p}.w13_weight_scale_2"][o, 1])
            assert same(got[f"experts.{j}.w2.input_scale"], weights[f"{p}.w2_input_scale"][o])
    assert {k for k in got if k.startswith("experts.")} == {k for k in ref if k.startswith("experts.")}


def test_a_layer_the_placement_cannot_apply_to_is_refused():
    weights = checkpoint_layer(LAYER)
    with pytest.raises(ValueError, match="moe ep_size 4 != placement ep_size 8"):
        run_placed(weights, LAYER, 4, 1, placement_of(d8_weights.read_placement().new_to_old[LAYER]))


def test_a_layer_the_placement_does_not_list_loads_as_the_builtin():
    weights = checkpoint_layer(LAYER)
    ref, _ = run_builtin(weights, LAYER, 8, 2)
    got, _, relabelled = run_placed(weights, LAYER, 8, 2, placement_of(torch.arange(E), layer=LAYER + 1))
    assert not relabelled and all(same(got[k], ref[k]) for k in ref)
