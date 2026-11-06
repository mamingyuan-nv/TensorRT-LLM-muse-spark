"""S8 latent-issue guards (CPU).

- context_fuse_fmha takes only layers whose FP8 KV scale is 1 (S6d review item 3);
- cute_experts refuses activations, biases and activation constants its kernels do not compute (S7d review item 1);
- a2a_stack gives a round back when its dispatch launch raises (S7c review S5 (i)).
"""

from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    a2a_stack as stack,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    cute_experts as ce,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
    route as fuse_route,
)

pytestmark = pytest.mark.cpu_only


def _attention(scale):
    attn = SimpleNamespace() if scale is None else SimpleNamespace(kv_scale_quant_orig=torch.tensor([scale]))
    return SimpleNamespace(attn=attn, layer_idx=5)


@pytest.mark.parametrize("scale, ok", [(None, True), (1.0, True), (0.5, False), (2.0, False)])
def test_fuse_takes_only_unit_kv_scale_layers(scale, ok):
    assert fuse_route.kv_scale_is_one(_attention(scale)) is ok


def test_fuse_route_declines_a_scaled_layer(monkeypatch):
    route = object.__new__(fuse_route.LayerContextFmhaFuse)
    calls = []
    bound = SimpleNamespace(name="fuse_k64")
    route.fuse = SimpleNamespace(decide=lambda *a: calls.append(a) or bound)
    route.fused, route.reporter, route.kv_scale_one = 0, False, None
    monkeypatch.setattr(fuse_route.LayerContextFmhaFuse, "eligible", lambda self, *a: True)
    sentinel = object()
    monkeypatch.setattr(fuse_route._gen_route.LayerContextFmha, "choose", lambda self, *a: sentinel)
    md = SimpleNamespace(num_contexts=1, prompt_lens_cpu_runtime=torch.tensor([64]),
                         kv_lens_runtime=torch.tensor([64]), num_tokens=64)
    assert route.choose(_attention(0.5), None, md, None) is sentinel
    assert route.kv_scale_one is False and calls == [] and route.fused == 0
    route.kv_scale_one = None
    assert route.choose(_attention(1.0), None, md, None) is bound
    assert route.kv_scale_one is True and len(calls) == 1 and route.fused == 1


def _backend(**over):
    be = SimpleNamespace(
        num_slots=256, expert_size_per_partition=32, slot_start=96,
        w3_w1_weight=torch.empty(32, 8192, 2048, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(32, 4096, 2048, dtype=torch.uint8, device="meta"),
        fc31_alpha=torch.ones(32), fc31_scale_c=torch.ones(32), fc2_alpha=torch.ones(32),
        activation_type=SimpleNamespace(name="Swiglu"), bias=False,
        act_alpha=None, act_beta=None, act_clamp=None, act_clamp_after_silu=False,
    )
    be.__dict__.update(over)
    return be


def _moe(be):
    return SimpleNamespace(experts=SimpleNamespace(backend=be), expert_hidden_size=4096, top_k=8)


def test_cute_experts_refuses_what_its_kernels_do_not_compute():
    assert ce.refusal(_moe(_backend())) is None
    assert "not SwiGLU" in ce.refusal(_moe(_backend(activation_type=SimpleNamespace(name="Geglu"))))
    assert "expert biases" in ce.refusal(_moe(_backend(bias=True)))
    for name in ("act_alpha", "act_beta", "act_clamp"):
        assert f"{name} set" in ce.refusal(_moe(_backend(**{name: torch.ones(32)})))
    assert "act_clamp_after_silu set" in ce.refusal(_moe(_backend(act_clamp_after_silu=True)))
    assert ce.refusal(_moe(_backend(act_clamp_after_silu=None))) is None


def test_the_default_moe_activation_passes_the_guards():
    """The served Muse MoE takes the image's default activation (its create_moe call passes none): plain SwiGLU
    whose materialized constants are all None, so the cute_experts guards leave it alone."""
    act = importlib.import_module("tensorrt_llm._torch.moe.fused_moe.activation")
    iface = importlib.import_module("tensorrt_llm._torch.moe.fused_moe.interface")
    default = inspect.signature(iface.MoE.__init__).parameters["activation"].default
    kind = iface.ActivationType(default.kind)
    assert kind.name == "Swiglu"
    base = importlib.import_module("tensorrt_llm._torch.moe.fused_moe.trtllm_gen.base")
    leaf = type("Leaf", (), {"activation_support": base.TrtllmGenFusedMoEBase.activation_support})
    module = leaf()
    module.activation, module.expert_size_per_partition = default, 32
    params = act.materialize_activation_params(default, act.resolve_activation_support(module),
                                               num_local_experts=32, device="cpu", owner="test")
    assert (params.alpha, params.beta, params.clamp) == (None, None, None) and not params.clamp_after_silu
    assert ce.refusal(_moe(_backend(activation_type=kind, act_alpha=params.alpha, act_beta=params.beta,
                                    act_clamp=params.clamp, act_clamp_after_silu=params.clamp_after_silu))) is None


def test_stack_dispatch_gives_the_round_back_when_the_launch_raises(monkeypatch):
    op_mod = importlib.import_module(stack.__name__.rsplit(".kernels.", 1)[0] + ".ops.comm.a2a_stack_dispatch")
    state = SimpleNamespace(rounds=6, lx=None, hy=None,
                            buffers={k: None for k in ("e2p", "p2t", "cta_batch", "cta_mnlim", "num_nonexit",
                                                       "perm_size")})

    def next_parity():
        par = state.rounds & 1
        state.rounds += 1
        return par

    state.next_parity = next_parity
    proto = object.__new__(stack.StackProtocol)
    proto.state, proto.timeout_cycles, proto.pdl = state, 0, False
    monkeypatch.setattr(stack.StackProtocol, "tactic", lambda self, rows: (128, 0))

    def boom(*a, **k):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(op_mod, "a2a_stack_dispatch", boom)
    monkeypatch.setattr(stack, "_topk_offsets", lambda comm: (0, 0))
    comm = SimpleNamespace(ep_size=8, ep_rank=0, num_experts=256, workspace=None, _dispatch_state={})
    with pytest.raises(RuntimeError, match="launch failed"):
        proto.dispatch(comm, None, [], 32, 2)
    assert state.rounds == 6 and "d8_stack_round" not in comm._dispatch_state
    assert next_parity() == 0  # the next round keeps the parity the device expects
