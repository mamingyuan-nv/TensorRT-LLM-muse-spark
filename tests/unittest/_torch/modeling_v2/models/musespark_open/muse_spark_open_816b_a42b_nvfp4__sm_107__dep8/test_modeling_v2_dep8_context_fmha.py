# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 context_gen_fmha fast path on a real built-in global attention module, one GPU.

The module is a built-in ``MuseSparkOpenAttention`` NoPE (full-attention) layer of the
checkpoint's attention geometry (128 query and 16 key-value heads of width 64) with an FP8 KV
cache, its weights created, installed with the target's own installer. Each call runs
``_attn_impl`` on a chunked-prefill context step of a real KV cache manager (one layer's
pages filled with unit-variance e4m3 values, the chunk's slots poisoned with NaN bytes before
every call, so every byte the call leaves there is the call's append) and compares it with the
built-in method on the same module, cache and inputs:

* the cost model reproduces the dep8_ctx_fmha overlay's choice on its 33 cases (pure function);
* a routed call runs the target's context library once (the kernel choice ran), appends the
  chunk's K/V bytes equal to the built-in's, and its output is no farther from the softmax
  reference of the e4m3 queries and cache values than 1.25 x the built-in's (the overlay
  measured the generation kernel nearer on every routed case; the lab job gates it strictly);
* a call the cost model declines, and a decode step, are the built-in bitwise and never reach
  the library;
* T-BCG-1 (single GPU): the context rows of a prefill bucket -- the call's queries padded to
  the bucket with junk rows, written by a captured CUDA-graph segment, the attention eager
  between captured segments on the live metadata, as the breakable prefill graph runs it --
  equal the eager unpadded call bitwise on every real row, on two replays with fresh data;
* the installer serves the global layers only and refuses a model without one.
"""

from __future__ import annotations

import math
import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    layers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
    route,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.context_gen_fmha import (  # noqa: E501
    LOG2E,
    context_gen_fmha,
)

assert torch.cuda.is_available(), "the dep8 context_gen_fmha fast path needs a CUDA device"

HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 32
FP8 = torch.float8_e4m3fn

#: The dep8_ctx_fmha overlay's choice (``TRTLLM_FMHA_CTX_GEN_KERNEL=1``) on its 33 cases.
OVERLAY_CHOICE = {
    "5x1600@139008": "gen", "1x1600@139008": "gen", "5x1536@139008": "ctx", "5x1664@139008": "gen",
    "5x1700@139008": "ctx", "5x1792@139008": "ctx", "5x2048@139008": "ctx", "5x1100@139008": "gen",
    "5x1000@139008": "ctx", "5x500@139008": "ctx", "5x200@139008": "gen", "5x64@139008": "gen",
    "5x16@139008": "gen", "5x3000@100000": "ctx", "5x1600@16384": "gen", "5x1600@6400": "gen",
    "5x1600@2000": "ctx", "2x4000@60000": "ctx", "3x1001@4097": "ctx", "1x8192@0": "ctx",
    "1600:139008+700:2000+1:500+333:64+1024:0": "gen", "5x1680@6720": "ctx", "5x960@139008": "gen",
    "5x1440@139008": "gen", "5x240@139008": "gen", "5x480@16000": "gen", "2x1600@139008": "gen",
    "8x1000@139008": "ctx", "5x1600@60000": "gen", "5x1664@16384": "gen", "5x1700@20000": "ctx",
    "5x800@139008": "gen", "5x1300@139008": "gen",
}  # fmt: skip


def parse(case: str):
    if "@" in case:
        rn, prefix = case.split("@")
        reqs, new = (int(x) for x in rn.split("x"))
        return [new] * reqs, [int(prefix)] * reqs
    pairs = [tuple(int(x) for x in t.split(":")) for t in case.split("+")]
    return [n for n, _ in pairs], [p for _, p in pairs]


@pytest.mark.parametrize("case", sorted(OVERLAY_CHOICE))
def test_the_cost_model_is_the_overlays(case):
    news, prefixes = parse(case)
    q_len, kv_len = max(news), max(n + p for n, p in zip(news, prefixes))
    assert route.prefers_generation_kernel(q_len, kv_len) == (OVERLAY_CHOICE[case] == "gen")


#: GB300 (sm103): the context kernel and the generation-kernel route per call, ms (whole ``_attn_impl`` call, both
#: kernels forced through this route on a real layer; OCI lab 1715835, ``r4/lab_route_r4.py``).
SM103_CTX_GEN_MS = {
    "1600:139008+700:2000+1:500+333:64+1024:0": (6.235, 6.782), "1x1024@0": (0.329, 0.311),
    "1x1600@139008": (6.235, 6.763), "1x2048@139008": (7.229, 8.640), "1x4096@139008": (13.603, 16.689),
    "1x512@139008": (2.118, 2.517), "1x800@20000": (0.676, 0.652), "1x8192@0": (1.028, 1.258),
    "1x8192@131072": (25.104, 31.910), "1x8192@65536": (13.120, 16.723), "1x8192@8192": (2.588, 3.272),
    "2x1024@16384": (0.994, 1.183), "2x1600@139008": (12.238, 13.414), "2x256@139008": (2.134, 2.512),
    "2x256@512": (0.337, 0.342), "2x300@4096": (0.369, 0.352), "2x4000@60000": (11.754, 14.658),
    "2x4096@120000": (22.787, 28.873), "3x1001@4097": (0.514, 0.571), "3x2730@90000": (17.945, 21.824),
    "4x2000@30000": (6.107, 7.508), "4x2048@100000": (19.154, 23.997), "5x1000@139008": (17.432, 20.692),
    "5x1600@139008": (30.145, 32.327), "5x1600@16384": (3.872, 4.310), "5x1600@2000": (0.866, 0.917),
    "5x1600@60000": (12.837, 14.370), "5x1600@6400": (1.770, 1.969), "5x16@139008": (5.107, 0.691),
    "5x200@139008": (5.160, 4.333), "5x2048@139008": (34.010, 41.436), "5x3000@100000": (35.515, 44.020),
    "5x480@16000": (1.201, 1.299), "5x500@139008": (9.226, 10.400), "5x64@139008": (5.108, 1.892),
    "5x800@139008": (17.397, 16.440), "6x1365@120000": (27.091, 28.992), "7x1170@50000": (10.934, 12.489),
    "8x1000@139008": (27.520, 32.758), "8x150@750": (0.353, 0.340), "8x900@0": (0.370, 0.360),
}  # fmt: skip


@pytest.mark.parametrize("case", sorted(SM103_CTX_GEN_MS))
def test_the_sm103_cost_model_picks_the_measured_faster_kernel(case):
    news, prefixes = parse(case)
    q_len, kv_len = max(news), max(n + p for n, p in zip(news, prefixes))
    ctx_ms, gen_ms = SM103_CTX_GEN_MS[case]
    if q_len < route.MIN_Q or kv_len - q_len < 4 * q_len:  # never considered (both GPUs)
        assert not route.prefers_generation_kernel(q_len, kv_len, sm=103)
        return
    assert route.prefers_generation_kernel(q_len, kv_len, sm=103) == (gen_ms < ctx_ms), (ctx_ms, gen_ms)


def test_sm103_runs_the_context_kernel_where_sm107_would_take_the_generation_kernel():
    for case in ("1x1600@139008", "1600:139008+700:2000+1:500+333:64+1024:0", "5x1600@6400"):
        news, prefixes = parse(case)
        q_len, kv_len = max(news), max(n + p for n, p in zip(news, prefixes))
        assert route.prefers_generation_kernel(q_len, kv_len) and route.prefers_generation_kernel(q_len, kv_len, sm=107)
        assert not route.prefers_generation_kernel(q_len, kv_len, sm=103)
        ctx_ms, gen_ms = SM103_CTX_GEN_MS[case]
        assert ctx_ms < gen_ms


def test_the_cost_model_bounds():
    assert not route.prefers_generation_kernel(15, 15 + 10_000)  # chunks below 16
    assert not route.prefers_generation_kernel(1600, 1600 + 4 * 1600 - 1)  # prefix below 4 q
    assert route.prefers_generation_kernel(1600, 1600 + 139_008)


# --------------------------------------------------------------------------
# a real global layer
# --------------------------------------------------------------------------


def stand_in_model(*attentions):
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=a) for a in attentions],
        model_config=SimpleNamespace(mapping=None),
    )


def built_in_attention(rope: bool):
    """A built-in ``MuseSparkOpenAttention`` of the checkpoint geometry with an FP8 KV cache and
    its weights created (the backend's KV quantization is set there); returns (module, layers)."""
    from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    config = MuseSparkOpenConfig(num_hidden_layers=4, max_position_embeddings=1 << 18)
    layer = next(i for i, uses in enumerate(config.use_rope_per_layer) if uses == rope)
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
    return attention.cuda(), config.num_hidden_layers


_LAYER: dict = {}


def global_layer():
    """The installed global layer (built once: the installer builds flashinfer's module)."""
    if "layer" not in _LAYER:
        attention, num_layers = built_in_attention(rope=False)
        layers.install_context_gen_fmha(stand_in_model(attention), dispatch.plan_of("context_gen_fmha"))
        _LAYER["layer"] = (attention, num_layers)
    return _LAYER["layer"]


class Step:
    """A context step (``case`` chunks on prefixes) of a KV cache manager holding the global layer
    only (``layer_mask``), its pages filled with unit-variance e4m3 values. ``decode`` makes it
    the decode step of the same requests (one new token each)."""

    def __init__(self, attention, num_layers: int, case: str, seed: int, decode: bool = False):
        import tensorrt_llm
        from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
        from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
        from tensorrt_llm._torch.metadata import KVCacheParams
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
        from tensorrt_llm._utils import torch_dtype_to_binding
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig
        from tensorrt_llm.mapping import Mapping

        news, prefixes = parse(case)
        if decode:
            prefixes = [n + p - 1 for n, p in zip(news, prefixes)]
            news = [1] * len(news)
        self.news, self.prefixes, self.layer = news, prefixes, attention.layer_idx
        totals = [n + p for n, p in zip(news, prefixes)]
        reqs = len(news)
        blocks = sum(-(-t // PAGE) for t in totals) + reqs
        cache_types = tensorrt_llm.bindings.internal.batch_manager.CacheType
        self.mgr = KVCacheManager(
            KvCacheConfig(max_tokens=blocks * PAGE),
            cache_types.SELF,
            num_layers=1,
            layer_mask=[i == attention.layer_idx for i in range(num_layers)],
            num_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            tokens_per_block=PAGE,
            max_seq_len=max(-(-t // PAGE) for t in totals) * PAGE,
            max_batch_size=reqs,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=torch_dtype_to_binding(FP8),
        )
        self.req = list(range(reqs))
        self.mgr.add_dummy_requests(self.req, totals)
        g = torch.Generator(device="cuda").manual_seed(seed)
        flat = self.buffer().view(torch.uint8).view(-1)
        for i in range(0, flat.numel(), 1 << 28):
            j = min(i + (1 << 28), flat.numel())
            flat[i:j] = torch.randn(j - i, device="cuda", generator=g).to(FP8).view(torch.uint8)
        Cls = get_attention_backend("TRTLLM")
        self.md = Cls.Metadata(
            num_contexts=0 if decode else reqs,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(prefixes)),
            seq_lens=torch.tensor(news, dtype=torch.int),
            max_num_requests=reqs,
            max_num_tokens=max(8192, sum(news)),
            kv_cache_manager=self.mgr,
            request_ids=self.req,
            prompt_lens=list(totals) if decode else list(news),
            kv_layout="HND",
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=not decode, cache_reuse=False),
        )
        self.md.prepare()
        width = (HEADS + 2 * KV_HEADS) * HEAD_DIM
        self.qkv = (torch.randn(sum(news), width, device="cuda", generator=g) * 2.0).to(torch.bfloat16)
        self.blocks = self.mgr.get_batch_cache_indices(self.req, layer_idx=self.layer)

    def buffer(self) -> torch.Tensor:
        """The global layer's ``[blocks, 2, G, page, D]`` pages."""
        return self.mgr.get_buffers(self.layer, kv_layout="HND")

    def poison_chunk(self) -> None:
        """NaN bytes in every slot this step appends (K and V of each new token)."""
        u8 = self.buffer().view(torch.uint8)
        for r, (n, p) in enumerate(zip(self.news, self.prefixes)):
            for pos in range(p, p + n):
                u8[self.blocks[r][pos // PAGE], :, :, pos % PAGE, :] = 0x7F

    def reference(self, q_scaling: float) -> torch.Tensor:
        """Softmax attention of the e4m3 queries over the cache as it stands (true fp32), at the
        backend's softmax scale ``1 / (sqrt(D) * q_scaling)``."""
        kv = self.buffer().view(FP8) if self.buffer().dtype == torch.uint8 else self.buffer()
        halves = kv.reshape(-1, KV_HEADS, PAGE, HEAD_DIM)
        pages = max(len(b) for b in self.blocks)
        table = torch.zeros(len(self.req), 2, pages, dtype=torch.int32, device="cuda")
        for r, row in enumerate(self.blocks):
            ids = torch.tensor(row, dtype=torch.int32, device="cuda")
            table[r, 0, : len(row)] = 2 * ids
            table[r, 1, : len(row)] = 2 * ids + 1
        cu = torch.zeros(len(self.news) + 1, dtype=torch.int32, device="cuda")
        cu[1:] = torch.cumsum(torch.tensor(self.news, dtype=torch.int32, device="cuda"), 0)
        scale = HEAD_DIM**-0.5 / q_scaling
        q = self.qkv[:, : HEADS * HEAD_DIM].float().to(FP8).view(-1, HEADS, HEAD_DIM)
        return context_gen_fmha.reference(
            q,
            halves,
            table,
            torch.tensor([n + p for n, p in zip(self.news, self.prefixes)], dtype=torch.int32, device="cuda"),
            cu,
            max(self.news),
            0,
            torch.tensor([scale, scale * LOG2E], device="cuda"),
            torch.ones(1, device="cuda"),
            None,
            None,
            None,
            False,
        ).reshape(-1, HEADS * HEAD_DIM)

    def close(self) -> None:
        self.mgr.shutdown()


def call(impl, attention, q, md, output=None):
    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask

    result = impl(
        attention, q, None, None, md, PredefinedAttentionMask.CAUSAL, None, None,
        attention.attention_window_size, None, output=output,
    )
    return result[0] if isinstance(result, tuple) else result


def builtin(attention, q, md, output=None):
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenAttention

    return call(MuseSparkOpenAttention._attn_impl, attention, q, md, output)


def dep8(attention, q, md, output=None):
    return call(type(attention)._attn_impl, attention, q, md, output)


def rel(a, b) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("case", ["2x64@4096", "2x300@4096", "1x800@20000"])
def test_a_routed_call_is_the_generation_kernel_on_the_engine_append(case, monkeypatch):
    monkeypatch.setattr(route, "GENERATION_ROUTE_FOR_CONTEXT", True)  # the route itself (off when served)
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        assert route.prefers_generation_kernel(*route.call_maxima(step.md), sm=route.device_sm())
        step.poison_chunk()
        ours_calls, lib_calls = ctx.calls, ctx.lib.d8_calls if ctx.lib else 0
        theirs = builtin(attention, step.qkv, step.md).clone()
        theirs_pool = step.buffer().view(torch.uint8).clone()
        step.poison_chunk()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.calls == ours_calls + 1 and ctx.lib.d8_calls == lib_calls + 1
        assert torch.equal(step.buffer().view(torch.uint8), theirs_pool), "the append differs"
        ref = step.reference(attention.attn.q_scaling)
        e_ours, e_theirs = rel(ours, ref), rel(theirs, ref)
        print(f"{case}: rel-L2 vs the reference: route {e_ours:.4%}, built-in {e_theirs:.4%}; "
              f"route vs built-in {rel(ours, theirs):.4%}")
        assert not torch.isnan(ours).any()
        assert e_ours <= 1.25 * e_theirs, (e_ours, e_theirs)
        again = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(again), bits(ours))
    finally:
        step.close()


@pytest.mark.parametrize("case", ["2x64@4096", "1x800@20000"])
def test_the_generation_route_is_off_for_context_calls_by_default(case):
    """Precision parity (main 11-11): a call the cost model would give the generation kernel runs the built-in context
    kernel, bitwise, and counts as declined."""
    assert route.GENERATION_ROUTE_FOR_CONTEXT is False
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        assert route.prefers_generation_kernel(*route.call_maxima(step.md), sm=route.device_sm())
        assert ctx.choose(attention, step.qkv, step.md, None) is None
        calls = ctx.calls
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(ours), bits(theirs)) and ctx.calls == calls
    finally:
        step.close()


@pytest.mark.parametrize("case", ["2x256@512", "1x1024@0"])
def test_a_call_the_cost_model_declines_is_the_builtin_bitwise(case):
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        assert not route.prefers_generation_kernel(*route.call_maxima(step.md), sm=route.device_sm())
        calls, declined = ctx.calls, ctx.declined
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(ours), bits(theirs))
        assert ctx.calls == calls and ctx.declined == declined + 1
    finally:
        step.close()


def test_a_decode_step_is_not_routed():
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, "4x1@8192", 7, decode=True)
    try:
        assert not ctx.eligible(attention, step.qkv, step.md, None)
        calls, declined = ctx.calls, ctx.declined
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(ours), bits(theirs))
        assert (ctx.calls, ctx.declined) == (calls, declined)
    finally:
        step.close()


@pytest.mark.parametrize("case, bucket", [("2x64@4096", 256), ("3x200@6000", 768)])
def test_bcg_context_rows_replayed_equal_eager(case, bucket, monkeypatch):
    """T-BCG-1: segments before and after the attention captured, the attention eager between
    them on the live metadata and the bucket-padded queries; two replays with fresh queries."""
    monkeypatch.setattr(route, "GENERATION_ROUTE_FOR_CONTEXT", True)  # the route itself (off when served)
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        tokens, width = step.qkv.shape
        assert bucket >= tokens
        source = torch.zeros(bucket, width, dtype=torch.bfloat16, device="cuda")
        queries = torch.zeros_like(source)
        output = torch.zeros(bucket, HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        result = torch.zeros_like(output)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            queries.copy_(source)
            result.copy_(output)
        torch.cuda.current_stream().wait_stream(stream)
        before, after = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(before):
            queries.copy_(source)
        with torch.cuda.graph(after):
            result.copy_(output)
        for trial in range(2):
            g = torch.Generator(device="cuda").manual_seed(100 + trial)
            fresh = (torch.randn(tokens, width, device="cuda", generator=g) * 2.0).to(torch.bfloat16)
            source[:tokens] = fresh
            source[tokens:] = 1e4  # junk rows of the bucket
            calls = ctx.calls
            before.replay()
            dep8(attention, queries, step.md, output)
            after.replay()
            torch.cuda.synchronize()
            assert ctx.calls == calls + 1
            eager = dep8(attention, fresh, step.md).clone()
            assert torch.equal(bits(result[:tokens]), bits(eager)), f"replay {trial}"
    finally:
        step.close()


# --------------------------------------------------------------------------
# the installer
# --------------------------------------------------------------------------


def test_the_installer_serves_the_global_layers_only():
    attention, _ = global_layer()
    assert isinstance(attention._d8_ctx_fmha, route.LayerContextFmha)
    sliding, _ = built_in_attention(rope=True)
    with pytest.raises(ValueError, match="no global layer"):
        layers.install_context_gen_fmha(stand_in_model(sliding), dispatch.plan_of("context_gen_fmha"))
    assert getattr(sliding, "_d8_ctx_fmha", None) is None
    assert route.context_refusal(sliding).startswith("not a global NoPE layer")
    assert route.context_refusal(attention) is None


def test_the_manager_hands_over_only_an_armed_call():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
        library,
    )
    from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager

    attention, _ = global_layer()
    lib = library.arm_manager(attention.attn)
    manager = attention.attn._fmha_manager
    assert type(manager) is library.Dep8FmhaManager and isinstance(manager, FmhaManager)
    assert library.arm_manager(attention.attn) is lib  # idempotent
    assert lib.d8_kernel is None
    assert not lib.is_supported(
        torch.empty(1, 1, device="cuda"), None, None, SimpleNamespace(), SimpleNamespace(
            sparse_runtime_params=SimpleNamespace(block_sparse_inputs=None)
        )
    )
    assert library.missing_engine_entries() is None
    assert math.isclose(LOG2E, 1.0 / math.log(2.0), rel_tol=1e-15)
