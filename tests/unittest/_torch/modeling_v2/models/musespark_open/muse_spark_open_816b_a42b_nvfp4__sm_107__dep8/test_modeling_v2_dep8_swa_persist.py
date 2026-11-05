# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 swa_persist fast path on a real sliding-window MuseSparkOpenAttention layer, one GPU.

The module is the built-in ``MuseSparkOpenAttention`` of a sliding-window (GPT-J RoPE) layer with the
checkpoint's attention geometry, FP8 KV cache, random weights, re-classed by the target's own
installers (``preattn_prep``, ``attention_norm_gate``, then ``swa_persist``). Its decode steps run on a
real ``KVCacheManagerV2`` (one layer; full retention, and a manager with the layer's 2,048-token window,
which marks the pages before the window ``BAD_PAGE_INDEX``) through ``module.forward`` -- QKV projection,
the fast path, output projection -- and are compared with the same module on the S1 path (the fast path
off for that call): the K/V bytes appended at slot ``L - 1`` bitwise, the output projection's input
against float64 (the window bytes after the append, the e4m3 queries of the catalog prep, the float64
norm-gate) not above the S1 path's error, pooled and for the worst request.

Also: the installer (sliding-window layers only, refusals before any change, the depends_on paths
first); a context step, a step inside a breakable prefill graph and a batch above 32 take the S1 path;
the critic's refusal batches (a short request among long ones, four short ones) through the module; a
decode CUDA graph captured from the module replays bitwise the eager fused forward; the engagement
counters (device launches with replays, eager launches, captures).
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    attention as d8_attention,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.swa_persist import (  # noqa: E501
    layer as swaf_layer,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    swa_persist as swa_module,
)

assert torch.cuda.is_available(), "the dep8 swa_persist fast path needs a CUDA device"

HEADS, KV_HEADS, HEAD_DIM, PAGE, WINDOW = 128, 16, 64, 32, 2048
WIDTH = 2 * (HEADS + KV_HEADS) * HEAD_DIM
MAX_SEQ = 147456
PLAN = dispatch.plan_of("swa_persist")


def _config():
    from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    config = MuseSparkOpenConfig(num_hidden_layers=4, max_position_embeddings=1 << 18)
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        attn_backend="TRTLLM",
    )
    return config, model_config


CONFIG, MODEL_CONFIG = _config()
SWA_LAYER = next(i for i, uses in enumerate(CONFIG.use_rope_per_layer) if uses)
GLOBAL_LAYER = next(i for i, uses in enumerate(CONFIG.use_rope_per_layer) if not uses)


def _attention(layer: int, seed: int):
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention

    with torch.device("cuda"):
        attention = MuseSparkOpenAttention(MODEL_CONFIG, layer)
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for p in attention.parameters():
            if p.dtype in (torch.bfloat16, torch.float16, torch.float32) and p.dim() == 2:
                p.copy_(torch.randn(p.shape, device="cuda", generator=g) * (1.0 / math.sqrt(p.shape[1])))
    return attention.cuda().eval()


def _stand_in(*attentions):
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=a) for a in attentions], model_config=SimpleNamespace(mapping=None)
    )


def _install(*attentions):
    model = _stand_in(*attentions)
    plan = dispatch.plan_of("preattn_prep", "attention_norm_gate", "swa_persist")
    for name, install in layers.CONSTRUCT_INSTALLERS:
        if plan.enabled(name):
            install(model, plan)
    return model


_MODULES: dict = {}


def _module():
    if "swa" not in _MODULES:
        attention = _attention(SWA_LAYER, 5)
        _install(attention)
        _MODULES["swa"] = attention
    return _MODULES["swa"]


def _manager(max_tokens: int, window=None, max_batch: int = 40):
    import tensorrt_llm as tl
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    cache_type = tl.bindings.internal.batch_manager.CacheType
    mask = [i == SWA_LAYER for i in range(CONFIG.num_hidden_layers)]
    extra = {} if window is None else {"max_attention_window": [window]}
    return KVCacheManagerV2(
        KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=False, **extra),
        cache_type.SELF,
        num_layers=1,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        tokens_per_block=PAGE,
        max_seq_len=MAX_SEQ,
        max_batch_size=max_batch,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.float8_e4m3fn),
        layer_mask=mask,
    )


def _metadata(manager, request_ids, cached, context_lens=None, max_req: int = 40):
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.metadata import KVCacheParams

    cls = get_attention_backend("TRTLLM")
    n = len(request_ids)
    q_lens = context_lens if context_lens is not None else [1] * n
    md = cls.Metadata(
        num_contexts=0 if context_lens is None else n,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached)),
        seq_lens=torch.tensor(q_lens, dtype=torch.int),
        max_num_requests=max_req,
        max_num_tokens=16384,
        kv_cache_manager=manager,
        request_ids=list(request_ids),
        prompt_lens=[c + q for c, q in zip(cached, q_lens)],
        kv_layout="HND",
    )
    md.prepare()
    return md


def _fill(manager, seed: int):
    flat = manager.get_buffers(SWA_LAYER, kv_layout="HND").view(torch.uint8).reshape(-1)
    g = torch.Generator(device="cuda").manual_seed(seed)
    chunk = 1 << 28
    for start in range(0, flat.numel(), chunk):
        end = min(start + chunk, flat.numel())
        flat[start:end] = torch.randn(end - start, device="cuda", dtype=torch.bfloat16, generator=g).to(torch.float8_e4m3fn).view(torch.uint8)


class Step:
    """A pure decode step of ``lens`` (KV lengths including this step's token) on a fresh manager.

    Full retention: the requests are dummy context requests of their whole length (every page backed). With
    ``window``: dummy generation requests with their history hinted, so the sliding-window pool backs only
    the window's pages (the served decode state; the pages before it read ``BAD_PAGE_INDEX``)."""

    def __init__(self, lens, seed: int, window=None):
        self.lens = [int(n) for n in lens]
        self.batch = len(lens)
        top = max(self.lens)
        if window is None:
            self.manager = _manager(self.batch * (top + 2 * PAGE) + 4096, None)
            self.manager.add_dummy_requests(list(range(self.batch)), token_nums=list(self.lens))
        else:
            # max_tokens below max_seq_len would clamp max_seq_len and so the block-offset row's width
            self.manager = _manager(max(MAX_SEQ + 4096, self.batch * (window + 8 * PAGE) + 4096), window)
            self.manager.add_dummy_requests(list(range(self.batch)), token_nums=list(self.lens), is_gen=True)
        _fill(self.manager, seed)
        self.md = _metadata(self.manager, list(range(self.batch)), [n - 1 for n in self.lens])
        self.positions = torch.tensor([n - 1 for n in self.lens], dtype=torch.int32, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        self.hidden = (torch.randn(self.batch, CONFIG.hidden_size, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
        local = self.manager.layer_offsets[SWA_LAYER]
        self.pool = int(self.manager.kv_cache_pool_mapping[local].tolist()[0])
        self.halves = self.manager.get_buffers(SWA_LAYER, kv_layout="HND").reshape(-1, KV_HEADS, PAGE, HEAD_DIM).view(torch.uint8)

    def block_offsets(self):
        return self.md.kv_cache_block_offsets[self.pool, : self.batch]

    def slots(self):
        bo = self.block_offsets()
        rows = []
        for b, n in enumerate(self.lens):
            page, slot = (n - 1) // PAGE, (n - 1) % PAGE
            rows.append(torch.stack([self.halves[int(bo[b, 0, page]), :, slot], self.halves[int(bo[b, 1, page]), :, slot]]))
        return torch.stack(rows).clone()

    def set_slots(self, value):
        bo = self.block_offsets()
        for b, n in enumerate(self.lens):
            page, slot = (n - 1) // PAGE, (n - 1) % PAGE
            self.halves[int(bo[b, 0, page]), :, slot] = value[b, 0]
            self.halves[int(bo[b, 1, page]), :, slot] = value[b, 1]

    def close(self):
        del self.md
        self.manager.shutdown()


def _run(attention, step: Step, fused: bool):
    """``module.forward`` on the step: (output, the output projection's input, the QKV projection)."""
    seen = {}
    hooks = [
        attention.o_proj.register_forward_pre_hook(lambda m, a: seen.__setitem__("o_in", a[0].detach().clone())),
        attention.qkv_proj.register_forward_hook(lambda m, a, o: seen.__setitem__("qkv", o.detach().clone())),
    ]
    saved = attention._d8_swaf
    if not fused:
        attention._d8_swaf = None
    try:
        out = attention.forward(step.positions, step.hidden, step.md)
    finally:
        attention._d8_swaf = saved
        for h in hooks:
            h.remove()
    torch.cuda.synchronize()
    return out, seen["o_in"], seen["qkv"]


def _fp64(attention, step: Step, qkv):
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep

    prepped, gate = preattn_prep(
        qkv, attention.rotary_emb.rotary_cos_sin, step.positions, HEADS, KV_HEADS,
        attention.q_norm.variance_epsilon, attention.scale_query_by, False,
    )
    q8 = swa_module._e4m3(prepped[:, : HEADS * HEAD_DIM]).view(step.batch, HEADS, HEAD_DIM)
    sm_scale = attention.head_dim**-0.5 / attention.attn.q_scaling
    attn = swa_module._fp64_window_attention(q8, step.halves, step.block_offsets(), step.lens, WINDOW, sm_scale)
    return swa_module.fp64_norm_gate(attn, gate, attention.o_head_norm.variance_epsilon)


def _errors(x, ref):
    def rel(a, b):
        a, b = a.double(), b.double()
        return float((a - b).norm() / b.norm().clamp_min(1e-300))

    return rel(x, ref), max(rel(x[b], ref[b]) for b in range(x.shape[0]))


def _parity(lens, seed, window=None):
    attention = _module()
    step = Step(lens, seed, window)
    try:
        before = step.slots()
        out_s1, o_in_s1, qkv = _run(attention, step, fused=False)
        bytes_s1 = step.slots()
        step.set_slots(before)
        calls = attention._d8_swaf.calls
        out_f, o_in_f, qkv_f = _run(attention, step, fused=True)
        bytes_f = step.slots()
        assert attention._d8_swaf.calls == calls + 1, "the fused path did not run"
        assert torch.equal(qkv, qkv_f)
        assert torch.equal(bytes_f, bytes_s1), f"{int((bytes_f != bytes_s1).sum())} appended bytes differ from the S1 path's"
        exact = _fp64(attention, step, qkv)
        e_s1, e_f = _errors(o_in_s1, exact), _errors(o_in_f, exact)
        result = {"lens": [min(lens), max(lens)], "batch": len(lens), "window": window, "s1": e_s1, "swa_persist": e_f}
        print("RESULT " + json.dumps(result))
        assert bool(torch.isfinite(out_f.float()).all()) and bool(torch.isfinite(o_in_f.float()).all())
        assert e_f[0] <= e_s1[0] and e_f[1] <= e_s1[1], result
        assert not bool(attention._d8_swaf.workspace.cnt.any())
        return result
    finally:
        step.close()


# --------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------


def test_installs_on_the_sliding_window_layers_only():
    swa, glob = _attention(SWA_LAYER, 1), _attention(GLOBAL_LAYER, 2)
    _install(swa, glob)
    assert isinstance(swa._d8_swaf, swaf_layer.LayerSwaf)
    assert getattr(glob, "_d8_swaf", None) is None
    assert type(glob) is d8_attention.Dep8Attention  # preattn_prep / attention_norm_gate re-class it


def test_install_refuses_before_changing_any_layer():
    good, bad = _attention(SWA_LAYER, 3), _attention(SWA_LAYER, 4)
    model = _stand_in(good, bad)
    for name in ("preattn_prep", "attention_norm_gate"):
        dict(layers.CONSTRUCT_INSTALLERS)[name](model, PLAN)
    bad.attention_window_size = 4096
    with pytest.raises(ValueError, match="window is not 2048"):
        layers.install_swa_persist(model, PLAN)
    assert getattr(good, "_d8_swaf", None) is None
    bare = _attention(SWA_LAYER, 6)
    with pytest.raises(ValueError, match="preattn_prep is not installed"):
        layers.install_swa_persist(_stand_in(bare), PLAN)


def test_swa_persist_needs_the_s1_paths():
    assert dispatch.closure(("swa_persist",)) == {"swa_persist", "preattn_prep", "attention_norm_gate"}


# --------------------------------------------------------------------------
# decode parity against the S1 path, through module.forward
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lens",
    (
        tuple(2100 + i for i in range(32)),
        tuple(141616 + i for i in range(32)),
        (141632,),
        (141632, 141633, 141663, 141600, 141601, 141631, 141634),
    ),
    ids=("B32-lab-L", "B32-production-L", "B1-page-boundary", "B7-slots"),
)
def test_decode_matches_the_s1_path(lens):
    _parity(lens, 11)


@pytest.mark.parametrize(
    "lens",
    (
        tuple(100 if i == 7 else 2100 + i for i in range(32)),
        tuple(512 if i == 20 else 2100 + i for i in range(32)),
        tuple((40, 77, 300, 1500)[i // 8] if i % 8 == 3 else 2100 + i for i in range(32)),
        tuple(range(1, 33)),
        (33,),
    ),
    ids=("short-100-among-long", "short-512-among-long", "four-short", "one-page-windows", "B1-two-pages"),
)
def test_the_critics_refusal_batches_are_served(lens):
    """The batches the study kernel refused (more than 8 pieces on a CTA): every row written, within the
    S1 path's error, the counters zero."""
    grid = swa_module.grid_for(torch.cuda.current_device())
    assert max(swa_module.pieces_per_cta(lens, WINDOW, grid)) > swa_module.STUDY_MAX_PIECES
    _parity(lens, 23)


def test_decode_on_a_windowed_manager_matches_the_s1_path():
    """The served manager keeps only the layer's window: its block-offset rows are by absolute page ordinal,
    every page of the window is backed and the pages before it are not (the record prints the counts)."""
    step = Step(tuple(141616 + i for i in range(32)), 36, WINDOW)
    try:
        bo = step.block_offsets()
        entries = step.halves.shape[0]
        in_window = before = 0
        for b, n in enumerate(step.lens):
            first, last = max(n - WINDOW, 0) // PAGE, (n - 1) // PAGE
            used = bo[b, :, first : last + 1].long()
            assert bool((used >= 0).all()) and bool((used < entries).all()), (b, n)
            in_window += used.numel()
            before += int(((bo[b, :, :first] < 0) | (bo[b, :, :first] >= entries)).sum())
        print(f"windowed manager: {in_window} window page entries backed; {before} entries before the windows unbacked")
    finally:
        step.close()
    _parity(tuple(141616 + i for i in range(32)), 37, window=WINDOW)
    _parity(tuple(100 if i == 7 else 141616 + i for i in range(32)), 38, window=WINDOW)


# --------------------------------------------------------------------------
# where the S1 path runs
# --------------------------------------------------------------------------


def test_a_context_step_takes_the_s1_path():
    attention = _module()
    manager = _manager(4 * 4096)
    try:
        manager.add_dummy_requests([0], token_nums=[100])
        md = _metadata(manager, [0], [0], context_lens=[100])
        hidden = (torch.randn(100, CONFIG.hidden_size, device="cuda") * 0.5).to(torch.bfloat16)
        pos = torch.arange(100, dtype=torch.int32, device="cuda")
        assert attention._d8_swaf.plan(attention, pos, hidden, md, {}) is None
    finally:
        manager.shutdown()


def test_a_breakable_prefill_graph_takes_the_s1_path():
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    attention = _module()
    step = Step(tuple(2100 + i for i in range(4)), 3)
    try:
        assert attention._d8_swaf.plan(attention, step.positions, step.hidden, step.md, {}) is not None
        before = swaf_layer.ENGAGEMENT.s1.get("breakable_prefill_graph", 0)
        with enable_breakable_cuda_graph():
            assert attention._d8_swaf.plan(attention, step.positions, step.hidden, step.md, {}) is None
        assert swaf_layer.ENGAGEMENT.s1["breakable_prefill_graph"] == before + 1
    finally:
        step.close()


def test_a_batch_above_32_takes_the_s1_path():
    attention = _module()
    step = Step(tuple(2100 + i for i in range(33)), 4)
    try:
        assert attention._d8_swaf.plan(attention, step.positions, step.hidden, step.md, {}) is None
        assert swaf_layer.ENGAGEMENT.s1.get("batch_above_32", 0) >= 1
        out, _, _ = _run(attention, step, fused=True)
        assert bool(torch.isfinite(out.float()).all())
    finally:
        step.close()


# --------------------------------------------------------------------------
# a decode CUDA graph, determinism, engagement
# --------------------------------------------------------------------------


def test_decode_graph_replays_equal_the_eager_fused_forward():
    attention = _module()
    step = Step(tuple(2100 + i for i in range(31)) + (100,), 51)
    try:
        hidden = step.hidden.clone()
        slots0 = step.slots()
        attention.forward(step.positions, hidden, step.md)  # eager warm-up (as the engine's)
        launches0 = int(attention._d8_swaf.workspace.launches.item())
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        captures = dict(swaf_layer.ENGAGEMENT.captures)
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph):
                out = attention.forward(step.positions, hidden, step.md)
        torch.cuda.current_stream().wait_stream(stream)
        assert swaf_layer.ENGAGEMENT.captures.get(32, 0) == captures.get(32, 0) + 1
        for r in range(6):
            g = torch.Generator(device="cuda").manual_seed(900 + r)
            hidden.copy_((torch.randn(hidden.shape, device="cuda", generator=g) * 0.5).to(torch.bfloat16))
            step.set_slots(slots0)
            graph.replay()
            torch.cuda.synchronize()
            replayed, appended = out.clone(), step.slots()
            step.set_slots(slots0)
            eager = attention.forward(step.positions, hidden.clone(), step.md)
            torch.cuda.synchronize()
            assert torch.equal(replayed.view(torch.int16), eager.view(torch.int16)), f"replay {r}"
            assert torch.equal(appended, step.slots()), f"replay {r}: appended bytes"
        # 6 replays + 6 eager calls (+ the capture itself launched nothing)
        assert int(attention._d8_swaf.workspace.launches.item()) == launches0 + 12
        line = swaf_layer.engagement_line()
        assert "device_launches=" in line and "captured_layer_batches=32:" in line
    finally:
        step.close()


def test_deterministic_through_the_module():
    attention = _module()
    step = Step(tuple(141616 + i for i in range(32)), 61)
    try:
        slots0 = step.slots()
        first = None
        for _ in range(5):
            step.set_slots(slots0)
            out = attention.forward(step.positions, step.hidden, step.md)
            torch.cuda.synchronize()
            if first is None:
                first = out.clone()
            assert torch.equal(out.view(torch.int16), first.view(torch.int16))
    finally:
        step.close()
