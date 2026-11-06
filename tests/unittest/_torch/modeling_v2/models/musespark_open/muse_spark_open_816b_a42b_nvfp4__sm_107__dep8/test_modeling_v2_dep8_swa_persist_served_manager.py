# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""swa_persist on the KV cache manager the served executor builds, one GPU.

The served executor's final manager is ``kv_slot_colocate``'s ``KVCacheManagerV2`` subclass over all 62 layers
(46 sliding-window layers with the 2,048-token window, 16 global layers), FP8, 32-token pages, block and partial
reuse, a host tier. With the rebuilt engine libraries (E1 / E2) it co-locates the global pool (16 layers, G = 4)
and keeps the sliding-window pool (46 layers) in the image's order; it then writes a third pool-mapping column to
every row (-1 for the sliding-window layers). The served S8 runs showed the earlier ``_kv_view`` unpacking two
columns and falling back to the S1 path on every decode step (the profiling pass's manager co-located no pool, so
its two-column mapping engaged the path; the final one did not).

This file builds that manager (the served ``kv_cache_config`` except the memory amounts: ``max_tokens`` instead of
``free_gpu_memory_fraction`` 0.9 and an 8 GiB host tier instead of 200 GiB) and checks, on a real sliding-window
``MuseSparkOpenAttention`` re-classed by the target's installers:

* the manager is the served layout: three mapping columns, the global pool co-located, the sliding-window rows'
  column 2 = -1, the layer's K view at the pool pointer + position x 2 pages (what the attention op addresses);
* ``_kv_view`` resolves the layer (no S1 fallback), its base / strides equal ``get_buffers``' for the layer;
* decode steps through ``module.forward`` run ``k_swaf``: the device launch counter grows by one per eager step and
  by one per CUDA-graph replay, ``s1_path_calls`` gains nothing; the appended K/V bytes equal the S1 path's and the
  output projection's input is no further from float64 than the S1 path's (as test_modeling_v2_dep8_swa_persist).

Needs the rebuilt libraries mounted (the S8 lab task mounts them; without them the manager co-locates nothing and
the layout assertion fails, by design: this test is about the served layout).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    kv_slot_colocate,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.swa_persist import (  # noqa: E501
    layer as swaf_layer,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
    swa_persist as swa_module,
)

assert torch.cuda.is_available(), "the dep8 swa_persist fast path needs a CUDA device"

HEADS, KV_HEADS, HEAD_DIM, PAGE, WINDOW = 128, 16, 64, 32, 2048
NUM_LAYERS = 62
MAX_SEQ = 147456
HOST_CACHE = 8 << 30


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
#: The checkpoint's layer pattern: every fourth layer from 1 is global.
GLOBAL = [i % 4 == 1 for i in range(NUM_LAYERS)]
assert not GLOBAL[SWA_LAYER]


def _module():
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention

    with torch.device("cuda"):
        attention = MuseSparkOpenAttention(MODEL_CONFIG, SWA_LAYER)
    g = torch.Generator(device="cuda").manual_seed(7)
    with torch.no_grad():
        for p in attention.parameters():
            if p.dtype in (torch.bfloat16, torch.float16, torch.float32) and p.dim() == 2:
                p.copy_(torch.randn(p.shape, device="cuda", generator=g) * (1.0 / math.sqrt(p.shape[1])))
    attention = attention.cuda().eval()
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)], model_config=SimpleNamespace(mapping=None))
    plan = dispatch.plan_of("preattn_prep", "attention_norm_gate", "swa_persist")
    for name, install in layers.CONSTRUCT_INSTALLERS:
        if plan.enabled(name):
            install(model, plan)
    assert attention._d8_swaf is not None
    return attention


def _served_manager(max_batch: int, lens=()):
    import tensorrt_llm as tl
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    cls = kv_slot_colocate.KvSlotColocate()(KVCacheManagerV2, SimpleNamespace(enable_kv_pool_rebalance=False))
    windows = [MAX_SEQ if g else WINDOW for g in GLOBAL]
    cfg = KvCacheConfig(
        # the global layers keep every request's whole history (the sliding-window layers its window)
        max_tokens=max(MAX_SEQ, sum(lens)) + max_batch * (WINDOW + 8 * PAGE) + 4096,
        enable_block_reuse=True,
        enable_partial_reuse=True,
        host_cache_size=HOST_CACHE,
        max_attention_window=windows,
    )
    return cls(
        cfg,
        tl.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=NUM_LAYERS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        tokens_per_block=PAGE,
        max_seq_len=MAX_SEQ,
        max_batch_size=max_batch,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.float8_e4m3fn),
    )


def _metadata(manager, request_ids, cached, max_req: int):
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.metadata import KVCacheParams

    cls = get_attention_backend("TRTLLM")
    n = len(request_ids)
    md = cls.Metadata(
        num_contexts=0,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached)),
        seq_lens=torch.tensor([1] * n, dtype=torch.int),
        max_num_requests=max_req,
        max_num_tokens=16384,
        kv_cache_manager=manager,
        request_ids=list(request_ids),
        prompt_lens=[c + 1 for c in cached],
        kv_layout="HND",
    )
    md.prepare()
    return md


class Step:
    """A pure decode step of ``lens`` on the served manager (generation dummies with their history hinted)."""

    def __init__(self, lens, seed: int):
        self.lens = [int(n) for n in lens]
        self.batch = len(self.lens)
        self.manager = _served_manager(max(32, self.batch), self.lens)
        self.manager.add_dummy_requests(list(range(self.batch)), token_nums=list(self.lens), is_gen=True)
        local = self.manager.layer_offsets[SWA_LAYER]
        self.row = [int(x) for x in self.manager.kv_cache_pool_mapping[local].tolist()]
        self.pool = self.row[0]
        self.buffer = self.manager.get_buffers(SWA_LAYER, kv_layout="HND")
        self.halves = self.buffer.reshape(-1, KV_HEADS, PAGE, HEAD_DIM).view(torch.uint8)
        g = torch.Generator(device="cuda").manual_seed(seed)
        flat = self.buffer.view(torch.uint8).reshape(-1)
        flat.copy_(torch.randn(flat.numel(), device="cuda", dtype=torch.bfloat16, generator=g)
                   .to(torch.float8_e4m3fn).view(torch.uint8))
        self.md = _metadata(self.manager, list(range(self.batch)), [n - 1 for n in self.lens], max(32, self.batch))
        self.positions = torch.tensor([n - 1 for n in self.lens], dtype=torch.int32, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        self.hidden = (torch.randn(self.batch, CONFIG.hidden_size, device="cuda", generator=g) * 0.5).to(torch.bfloat16)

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


_MOD: dict = {}


def _attention():
    if "a" not in _MOD:
        _MOD["a"] = _module()
    return _MOD["a"]


def _launches(attention) -> int:
    torch.cuda.synchronize()
    return int(attention._d8_swaf.workspace.launches.item())


def _forward(attention, step, fused=True):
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


def test_the_served_manager_layout():
    """Three mapping columns, the global pool co-located, the sliding-window pool in the image's order, and the
    layer's buffer at pool pointer + position x 2 pages with the image's contiguous strides."""
    step = Step([3000] * 4, 11)
    try:
        m = step.manager
        mapping = m.kv_cache_pool_mapping
        assert mapping.shape[1] == 3, f"the served manager writes three columns; got {tuple(mapping.shape)}"
        colocated = m.kv_colocated_pools()
        global_pools = {int(mapping[m.layer_offsets[i]][0]) for i in range(NUM_LAYERS) if GLOBAL[i]}
        assert global_pools and set(colocated) == global_pools, (colocated, global_pools)
        assert step.pool not in colocated and step.row[2] == -1 and int(m.kv_offset[step.pool]) == 1, step.row
        base0 = int(m.kv_cache_pool_pointers[step.pool].reshape(-1)[0])
        assert step.buffer.data_ptr() == base0 + step.row[1] * 2 * PAGE * KV_HEADS * HEAD_DIM
        assert tuple(step.buffer.stride()[1:]) == (KV_HEADS * PAGE * HEAD_DIM, PAGE * HEAD_DIM, HEAD_DIM, 1)
        for i in range(NUM_LAYERS):  # every co-located row: the K view at pool pointer + column 2 pages
            row = [int(x) for x in mapping[m.layer_offsets[i]].tolist()]
            if row[0] in colocated:
                b = m.get_buffers(i, kv_layout="HND")
                assert row[2] >= 0
                assert b.data_ptr() == int(m.kv_cache_pool_pointers[row[0]].reshape(-1)[0]) + row[2] * PAGE * KV_HEADS * HEAD_DIM
    finally:
        step.close()


def test_kv_view_resolves_the_layer_on_the_served_manager():
    attention = _attention()
    step = Step([3000] * 4, 13)
    try:
        s1 = dict(swaf_layer.ENGAGEMENT.s1)
        view = attention._d8_swaf._kv_view(attention, step.manager)
        assert view, "swa_persist did not resolve the served manager's KV view (the S1 path would run)"
        local, pool, halves = view
        assert pool == step.pool and local == step.manager.layer_offsets[SWA_LAYER]
        assert halves.data_ptr() == step.buffer.data_ptr() and halves.stride() == step.halves.stride()
        assert swaf_layer.ENGAGEMENT.s1 == s1
    finally:
        step.close()


@pytest.mark.parametrize("lens", [(2100,) * 32, tuple(2100 + 97 * i for i in range(31)) + (100,), (16384,) * 8])
def test_decode_engages_and_matches_the_s1_path_on_the_served_manager(lens):
    attention = _attention()
    step = Step(lens, 17)
    try:
        before = step.slots()
        out_s1, o_in_s1, qkv = _forward(attention, step, fused=False)
        bytes_s1 = step.slots()
        s1 = dict(swaf_layer.ENGAGEMENT.s1)
        for k in range(3):  # three eager decode steps: one device launch each, no S1 fallback
            step.set_slots(before)
            l0, calls = _launches(attention), attention._d8_swaf.calls
            out_f, o_in_f, qkv_f = _forward(attention, step, fused=True)
            assert attention._d8_swaf.calls == calls + 1, f"step {k}: the fused path did not run"
            assert _launches(attention) == l0 + 1, f"step {k}: the device launch counter did not grow"
            assert swaf_layer.ENGAGEMENT.s1 == s1, f"step {k}: S1 fallback {swaf_layer.ENGAGEMENT.s1} (was {s1})"
            assert torch.equal(qkv, qkv_f)
            assert torch.equal(step.slots(), bytes_s1), "appended K/V bytes differ from the S1 path's"
        exact = swa_module.fp64_norm_gate(
            swa_module._fp64_window_attention(
                swa_module._e4m3(_prepped(attention, step, qkv)[0][:, : HEADS * HEAD_DIM]).view(step.batch, HEADS, HEAD_DIM),
                step.halves, step.block_offsets(), step.lens, WINDOW,
                attention.head_dim**-0.5 / attention.attn.q_scaling),
            _prepped(attention, step, qkv)[1], attention.o_head_norm.variance_epsilon)

        def rel(a, b):
            a, b = a.double(), b.double()
            return float((a - b).norm() / b.norm().clamp_min(1e-300))

        assert rel(o_in_f, exact) <= rel(o_in_s1, exact), (rel(o_in_f, exact), rel(o_in_s1, exact))
        assert bool(torch.isfinite(out_f.float()).all())
    finally:
        step.close()


def _prepped(attention, step, qkv):
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import preattn_prep

    return preattn_prep(qkv, attention.rotary_emb.rotary_cos_sin, step.positions, HEADS, KV_HEADS,
                        attention.q_norm.variance_epsilon, attention.scale_query_by, False)


def test_decode_graph_replays_launch_on_the_served_manager():
    """The engine's form: eager warm-up, capture, replays. Each replay is one more device launch."""
    attention = _attention()
    step = Step(tuple(2100 + i for i in range(31)) + (100,), 23)
    try:
        hidden = step.hidden.clone()
        slots0 = step.slots()
        attention.forward(step.positions, hidden, step.md)
        s1 = dict(swaf_layer.ENGAGEMENT.s1)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph):
                out = attention.forward(step.positions, hidden, step.md)
        torch.cuda.current_stream().wait_stream(stream)
        l0 = _launches(attention)
        for r in range(5):
            step.set_slots(slots0)
            graph.replay()
            assert _launches(attention) == l0 + r + 1, f"replay {r}: no k_swaf launch"
        replayed = out.clone()
        step.set_slots(slots0)
        eager = attention.forward(step.positions, hidden.clone(), step.md)
        torch.cuda.synchronize()
        assert torch.equal(replayed.view(torch.int16), eager.view(torch.int16))
        assert swaf_layer.ENGAGEMENT.s1 == s1, f"S1 fallback during capture / replay: {swaf_layer.ENGAGEMENT.s1}"
    finally:
        step.close()
