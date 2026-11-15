# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``context_gen_fmha`` on the co-located K/V slot order of ``kv_slot_colocate`` (engine edits E1/E2).

The context route takes the layer's pool view and page table from the engine's own fused context
preprocess (``thop.trtllm_gen_context_preprocess``), which also appends the chunk's K/V, and hands
them to flashinfer's trtllm-gen kernel. Under ``kv_slot_colocate`` the global layers' pages are in
the co-located order (V = K + 128 KiB, ``kv_offset`` 4, a layer's K page from the pool mapping's
third column), not the image's (V = K + 32 KiB, K page = 2 x the layer's index in the pool). This
test runs the route on two real KV cache managers V2 of the checkpoint's 16 global layers, FP8,
32-token pages: the image's class (image order) and the target's co-located class (with the
rebuilt libraries; skipped on the image's), each pool filled with different random bytes, then
the same logical K/V of the layer under test written through each manager's own page view
(``get_buffers``, the K/V axis) at its own block ids. For each case -- context steps with long
cached prefixes, the routed and the declined side of the cost model, a mixed batch, layers 5
(K page 1 co-located, 2 in the image order) and 61 (K page 27 vs 30) -- the route's output on the
co-located manager is bit for bit its output on the image-order manager, the chunk's appended
K/V bytes are logically the same in both (and, on the co-located manager, the built-in method's
append), and the route ran (or declined) the same way on both. A route reading or writing the
image's addresses on the co-located pool would read the other manager's random bytes.

S8 (the merge of S6d's ``context_fuse_fmha`` with S6a's co-located order, S6d's merge note, semantic item 1): the same
check with the FUSE re-class installed on top of the route (``layers.install_context_fuse_fmha``): FUSE reads K and V
through the preprocess's own pool view and page table (rows K / V), so on the co-located manager its output must be bit
for bit its output on the image-order manager, on the calls it takes and on the calls it leaves to the route.
"""

from __future__ import annotations

import types
import zlib

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    kv_slot_colocate,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
    route,
)

NUM_LAYERS = 62
GLOBAL_LAYERS = [i for i in range(NUM_LAYERS) if i % 4 == 1]
HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 32
FP8 = torch.float8_e4m3fn

#: (case, layer): eight cases of the S4 route's 33 (six with a cached prefix; 5x16@139008 the
#: longest prefix with the shortest routed chunk; 2x256@512 and 1x1024@0 declined by the cost
#: model), on layer 5, and two of them on layer 61.
CASES = [
    ("5x16@139008", 5),
    ("1x1600@139008", 5),
    ("5x200@139008", 5),
    ("2x300@4096", 5),
    ("1x800@20000", 5),
    ("1600:139008+700:2000+1:500+333:64+1024:0", 5),
    ("2x256@512", 5),
    ("1x1024@0", 5),
    ("5x16@139008", 61),
    ("2x300@4096", 61),
]


def _parse(case: str):
    if "@" in case:
        rn, prefix = case.split("@")
        reqs, new = (int(x) for x in rn.split("x"))
        return [new] * reqs, [int(prefix)] * reqs
    pairs = [tuple(int(x) for x in t.split(":")) for t in case.split("+")]
    return [n for n, _ in pairs], [p for _, p in pairs]


_ATTENTION: dict = {}


def _global_layer(layer: int):
    """A built-in global (NoPE) attention module of the checkpoint geometry, FP8 KV cache, the
    route installed by the target's installer (built once per layer index)."""
    if layer not in _ATTENTION:
        from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
        from tensorrt_llm.mapping import Mapping
        from tensorrt_llm.models.modeling_utils import QuantConfig
        from tensorrt_llm.quantization.mode import QuantAlgo

        config = MuseSparkOpenConfig(num_hidden_layers=NUM_LAYERS, max_position_embeddings=1 << 18)
        assert not config.use_rope_per_layer[layer], f"layer {layer} is not a NoPE layer"
        model_config = ModelConfig(
            pretrained_config=config,
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            attn_backend="TRTLLM",
            skip_create_weights_in_init=True,
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        )
        with torch.device("cuda"):
            attention = MuseSparkOpenAttention(model_config, layer)
            attention.create_weights()
        attention = attention.cuda()
        stand_in = types.SimpleNamespace(
            layers=[types.SimpleNamespace(self_attn=attention)], model_config=types.SimpleNamespace(mapping=None)
        )
        layers.install_context_gen_fmha(stand_in, dispatch.plan_of("context_gen_fmha"))
        _ATTENTION[layer] = attention
    return _ATTENTION[layer]


_FUSE_ATTENTION: dict = {}


def _global_layer_fuse(layer: int):
    """As ``_global_layer``, a separate module with ``context_fuse_fmha`` installed on top of the route (the FUSE
    re-class, the served MMA K, the warm-up), as the construct installers do in the served composition."""
    if layer not in _FUSE_ATTENTION:
        from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
        from tensorrt_llm.mapping import Mapping
        from tensorrt_llm.models.modeling_utils import QuantConfig
        from tensorrt_llm.quantization.mode import QuantAlgo

        config = MuseSparkOpenConfig(num_hidden_layers=NUM_LAYERS, max_position_embeddings=1 << 18)
        model_config = ModelConfig(
            pretrained_config=config,
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            attn_backend="TRTLLM",
            skip_create_weights_in_init=True,
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        )
        with torch.device("cuda"):
            attention = MuseSparkOpenAttention(model_config, layer)
            attention.create_weights()
        attention = attention.cuda()
        stand_in = types.SimpleNamespace(
            layers=[types.SimpleNamespace(self_attn=attention)], model_config=types.SimpleNamespace(mapping=None)
        )
        plan = dispatch.plan_of("context_gen_fmha", "context_fuse_fmha")
        layers.install_context_gen_fmha(stand_in, plan)
        layers.install_context_fuse_fmha(stand_in, plan)
        _FUSE_ATTENTION[layer] = attention
    return _FUSE_ATTENTION[layer]


#: (case, layer, FUSE takes it): the S6d module test's six shapes (two FUSE takes, two it leaves to the route's
#: generation kernel, two both leave to the built-in), on layer 5, and one FUSE call on layer 61 (K page 27 vs 30).
FUSE_CASES = [
    ("1x800@20000", 5, True),
    ("2x1024@16384", 5, True),
    ("2x64@4096", 5, False),
    ("2x300@4096", 5, False),
    ("2x256@512", 5, False),
    ("1x1024@0", 5, False),
    ("2x1024@16384", 61, True),
]


def _colocated_class():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    return kv_slot_colocate.KvSlotColocate()(KVCacheManagerV2, types.SimpleNamespace(enable_kv_pool_rebalance=False))


class _Side:
    """One KV cache manager V2 (16 global layers) holding the case's requests; every K and V page of
    their blocks, of all 16 layers, filled with random bytes (``noise`` seed); then the layer's logical
    K/V written at its own pages. Pages are addressed as the engine addresses them: from a layer's K
    base, the K page of block ``b`` is page ``2 b`` and its V page ``2 b + kv_offset`` (1 in the image
    order, 4 co-located; ``get_buffers``' axis 1 is (K, V) of one block only in the image order).
    """

    def __init__(self, cls, attention, news, prefixes, logical, noise: int):
        import tensorrt_llm
        from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
        from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
        from tensorrt_llm._torch.metadata import KVCacheParams
        from tensorrt_llm._utils import torch_dtype_to_binding
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig
        from tensorrt_llm.mapping import Mapping

        totals = [n + p for n, p in zip(news, prefixes)]
        reqs = len(news)
        pages = sum(-(-t // PAGE) for t in totals) + 2 * reqs
        cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType
        self.layer, self.news, self.prefixes = attention.layer_idx, news, prefixes
        self.mgr = cls(
            KvCacheConfig(max_tokens=pages * PAGE, enable_block_reuse=False),
            cache_type.SELF,
            num_layers=len(GLOBAL_LAYERS),
            num_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            tokens_per_block=PAGE,
            max_seq_len=max(-(-t // PAGE) for t in totals) * PAGE + PAGE,
            max_batch_size=reqs,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=torch_dtype_to_binding(FP8),
            layer_mask=[i in GLOBAL_LAYERS for i in range(NUM_LAYERS)],
        )
        self.req = list(range(reqs))
        self.mgr.add_dummy_requests(self.req, totals)
        self.kv_offset = int(self.mgr.kv_offset[0])
        g = torch.Generator(device="cuda").manual_seed(noise)
        for layer in GLOBAL_LAYERS:  # the requests' K and V pages of every layer: noise
            pages = self.pages(layer)
            for block_ids in self.mgr.get_batch_cache_indices(self.req, layer_idx=layer):
                k = 2 * torch.tensor(block_ids, dtype=torch.long, device="cuda")
                for idx in (k, k + self.kv_offset):
                    pages[idx] = torch.randint(0, 256, (idx.numel(),) + tuple(pages.shape[1:]), dtype=torch.uint8,
                                               device="cuda", generator=g)
        self.blocks = self.mgr.get_batch_cache_indices(self.req, layer_idx=self.layer)
        pages = self.pages(self.layer)
        for r, block_ids in enumerate(self.blocks):
            k = 2 * torch.tensor(block_ids[: logical[r].shape[0]], dtype=torch.long, device="cuda")
            pages[k] = logical[r][:, 0].view(torch.uint8)
            pages[k + self.kv_offset] = logical[r][:, 1].view(torch.uint8)
        Cls = get_attention_backend("TRTLLM")
        self.md = Cls.Metadata(
            num_contexts=reqs,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(prefixes)),
            seq_lens=torch.tensor(news, dtype=torch.int),
            max_num_requests=reqs,
            max_num_tokens=max(8192, sum(news)),
            kv_cache_manager=self.mgr,
            request_ids=self.req,
            prompt_lens=list(news),
            kv_layout="HND",
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True, cache_reuse=False),
        )
        self.md.prepare()

    def pages(self, layer: int) -> torch.Tensor:
        """Layer ``layer``'s pages ``[2 x blocks, G, page, D]`` from its K base, as bytes."""
        view = self.mgr.get_buffers(layer, kv_layout="HND").view(torch.uint8)
        return view.reshape(-1, *view.shape[2:])

    def _slots(self, r: int, pos: int):
        b = self.blocks[r][pos // PAGE]
        return 2 * b, 2 * b + self.kv_offset, pos % PAGE

    def chunk(self) -> list:
        """The chunk's K/V bytes per request, ``[2, G, new, D]``, at the engine's addresses."""
        pages = self.pages(self.layer)
        out = []
        for r, (n, p) in enumerate(zip(self.news, self.prefixes)):
            rows = []
            for pos in range(p, p + n):
                k, v, t = self._slots(r, pos)
                rows.append(torch.stack([pages[k, :, t, :], pages[v, :, t, :]]))
            out.append(torch.stack(rows, dim=2).clone())
        return out

    def poison_chunk(self) -> None:
        pages = self.pages(self.layer)
        for r, (n, p) in enumerate(zip(self.news, self.prefixes)):
            for pos in range(p, p + n):
                k, v, t = self._slots(r, pos)
                pages[k, :, t, :] = 0x7F
                pages[v, :, t, :] = 0x7F

    def close(self) -> None:
        shutdown = getattr(self.mgr, "shutdown", None)
        if shutdown is not None:
            shutdown()


def _call(impl, attention, q, md):
    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask

    result = impl(attention, q, None, None, md, PredefinedAttentionMask.CAUSAL, None, None,
                  attention.attention_window_size, None, output=None)
    return result[0] if isinstance(result, tuple) else result


def _builtin(attention, q, md):
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention

    return _call(MuseSparkOpenAttention._attn_impl, attention, q, md)


def _dep8(attention, q, md):
    return _call(type(attention)._attn_impl, attention, q, md)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("case, layer", CASES)
def test_the_route_on_the_colocated_order_is_bitwise_the_image_order(case, layer):
    if not kv_slot_colocate.engine_reads_k_page_offset():
        pytest.skip("the image's libth_common.so is loaded: the co-located order needs the rebuilt libraries")
    attention = _global_layer(layer)
    ctx = attention._d8_ctx_fmha
    news, prefixes = _parse(case)
    seed = 20261105 + zlib.crc32(f"{case}/{layer}".encode())
    g = torch.Generator(device="cuda").manual_seed(seed)
    logical = []
    for n, p in zip(news, prefixes):
        pages = -(-(n + p) // PAGE)
        logical.append(torch.randn(pages, 2, KV_HEADS, PAGE, HEAD_DIM, device="cuda", generator=g).to(FP8))
    width = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    qkv = (torch.randn(sum(news), width, device="cuda", generator=g) * 2.0).to(torch.bfloat16)
    routed = route.GENERATION_ROUTE_FOR_CONTEXT and route.prefers_generation_kernel(*route.call_maxima(types.SimpleNamespace(
        num_contexts=len(news), prompt_lens_cpu_runtime=torch.tensor(news),
        kv_lens_runtime=torch.tensor([n + p for n, p in zip(news, prefixes)]))))
    image = _Side(_image_class(), attention, news, prefixes, logical, noise=seed + 1)
    colocated = None
    try:
        colocated = _Side(_colocated_class(), attention, news, prefixes, logical, noise=seed + 2)
        assert colocated.mgr.kv_colocated_pools() == {0: 4}
        local = GLOBAL_LAYERS.index(layer)
        assert colocated.mgr.kv_layer_k_page_offset(local) == 8 * (local // 4) + local % 4
        assert int(image.mgr.kv_offset[0]) == 1 and int(colocated.mgr.kv_offset[0]) == 4
        outs, chunks, calls = [], [], []
        for side in (image, colocated):
            assert ctx.eligible(attention, qkv, side.md, None)
            side.poison_chunk()
            before = ctx.calls
            outs.append(_dep8(attention, qkv, side.md).clone())
            calls.append(ctx.calls - before)
            chunks.append(side.chunk())
        assert calls == ([1, 1] if routed else [0, 0]), calls
        assert not torch.isnan(outs[0].float()).any() and not torch.isnan(outs[1].float()).any()
        assert torch.equal(_bits(outs[1]), _bits(outs[0])), f"{case} layer {layer}: the route's output differs"
        for r, (a, b) in enumerate(zip(*chunks)):
            assert torch.equal(a, b), f"{case} layer {layer} request {r}: the appended K/V differ"
        colocated.poison_chunk()
        _builtin(attention, qkv, colocated.md)
        for r, (a, b) in enumerate(zip(chunks[1], colocated.chunk())):
            assert torch.equal(a, b), f"{case} layer {layer} request {r}: the route's append is not the built-in's"
        print(f"{case} layer {layer}: {'routed' if routed else 'declined by the cost model'}, "
              f"co-located == image order bitwise ({outs[0].numel()} outputs)")
    finally:
        image.close()
        if colocated is not None:
            colocated.close()


def _image_class():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    return KVCacheManagerV2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("case, layer, fused", FUSE_CASES)
def test_fuse_on_the_colocated_order_is_bitwise_the_image_order(case, layer, fused):
    if not kv_slot_colocate.engine_reads_k_page_offset():
        pytest.skip("the image's libth_common.so is loaded: the co-located order needs the rebuilt libraries")
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
        route as fuse_route,
    )

    attention = _global_layer_fuse(layer)
    ctx = attention._d8_ctx_fmha
    assert type(ctx) is fuse_route.LayerContextFmhaFuse
    news, prefixes = _parse(case)
    seed = 20261108 + zlib.crc32(f"fuse/{case}/{layer}".encode())
    g = torch.Generator(device="cuda").manual_seed(seed)
    logical = []
    for n, p in zip(news, prefixes):
        pages = -(-(n + p) // PAGE)
        logical.append(torch.randn(pages, 2, KV_HEADS, PAGE, HEAD_DIM, device="cuda", generator=g).to(FP8))
    width = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    qkv = (torch.randn(sum(news), width, device="cuda", generator=g) * 2.0).to(torch.bfloat16)
    image = _Side(_image_class(), attention, news, prefixes, logical, noise=seed + 1)
    colocated = None
    try:
        colocated = _Side(_colocated_class(), attention, news, prefixes, logical, noise=seed + 2)
        assert colocated.mgr.kv_colocated_pools() == {0: 4}
        assert int(image.mgr.kv_offset[0]) == 1 and int(colocated.mgr.kv_offset[0]) == 4
        outs, chunks, took = [], [], []
        for side in (image, colocated):
            side.poison_chunk()
            before = ctx.fused
            outs.append(_dep8(attention, qkv, side.md).clone())
            took.append(ctx.fused - before)
            chunks.append(side.chunk())
        assert took == ([1, 1] if fused else [0, 0]), took
        assert not torch.isnan(outs[0].float()).any() and not torch.isnan(outs[1].float()).any()
        assert torch.equal(_bits(outs[1]), _bits(outs[0])), f"{case} layer {layer}: FUSE's output differs"
        for r, (a, b) in enumerate(zip(*chunks)):
            assert torch.equal(a, b), f"{case} layer {layer} request {r}: the appended K/V differ"
        colocated.poison_chunk()
        _builtin(attention, qkv, colocated.md)
        for r, (a, b) in enumerate(zip(chunks[1], colocated.chunk())):
            assert torch.equal(a, b), f"{case} layer {layer} request {r}: the append is not the built-in's"
        print(f"{case} layer {layer}: {'FUSE' if fused else 'not FUSE'}, co-located == image order bitwise "
              f"({outs[0].numel()} outputs)")
    finally:
        image.close()
        if colocated is not None:
            colocated.close()
