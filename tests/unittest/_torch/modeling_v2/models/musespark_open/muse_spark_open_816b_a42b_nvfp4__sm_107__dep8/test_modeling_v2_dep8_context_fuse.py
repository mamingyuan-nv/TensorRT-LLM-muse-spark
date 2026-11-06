# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 context_fuse_fmha fast path on a real built-in global attention module, one GPU.

The module is a built-in ``MuseSparkOpenAttention`` NoPE (full-attention) layer of the checkpoint's
attention geometry (128 query and 16 key-value heads of width 64) with an FP8 KV cache, its weights
created, installed with the target's own installers (``context_gen_fmha``, then
``context_fuse_fmha``). Each call runs ``_attn_impl`` on a chunked-prefill context step of a real KV
cache manager (one layer's pages filled with unit-variance e4m3 values, the chunk's slots poisoned
with NaN bytes before every call, so every byte the call leaves there is the call's append) and
compares it with the built-in method on the same module, cache and inputs:

* the cost model: its decision on the 33 cases of the context route's verification and on the
  shapes of this file, pinned; its FUSE term against the measured cycle counts it was fitted on;
* a call FUSE takes runs the target's context library once with the FUSE choice, appends the
  chunk's K/V bytes equal to the built-in's (the engine's own preprocess), equals bitwise the op on
  the queries folded on the host (``e4m3(f32(Q) * c)``) with the engine's page table -- so the served
  path computes exactly the entry the op tests gate -- and its output is no farther from an fp64
  softmax of the true BF16 queries than 1.05 x the built-in's (the lab gates it strictly);
* with a key dominating late in the visible range (the first new token), FUSE's error against an
  fp64 softmax of its own e4m3 queries stays within 1.05 x the built-in's (the tile order);
* a call FUSE declines is the context route's own choice (the generation kernel or the built-in),
  bitwise as without this path; a decode step is the built-in bitwise and never reaches the library;
* T-BCG-1 (single GPU) for a FUSE call: the bucket-padded queries written by a captured segment, the
  attention eager between captured segments, equal the eager unpadded call bitwise, twice;
* the installer re-classes the global layers' context routes only, needs ``context_gen_fmha``
  installed first, loads the measured kernel build, and counts the steps it serves.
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
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
    kernel as fuse_kernel,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_fuse_fmha import (  # noqa: E501
    route as fuse_route,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
    route as gen_route,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._fuse_fmha import (  # noqa: E501
    library as fuse_library,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.context_fuse_fmha import (  # noqa: E501
    context_fuse_fmha,
    tables,
)

HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 32
FP8 = torch.float8_e4m3fn
SMS = 212


def parse(case: str):
    if "@" in case:
        rn, prefix = case.split("@")
        reqs, new = (int(x) for x in rn.split("x"))
        return [new] * reqs, [int(prefix)] * reqs
    pairs = [tuple(int(x) for x in t.split(":")) for t in case.split("+")]
    return [n for n, _ in pairs], [p for _, p in pairs]


def lengths(case: str):
    news, prefixes = parse(case)
    return news, [n + p for n, p in zip(news, prefixes)]


# --------------------------------------------------------------------------
# the cost model (pure host arithmetic)
# --------------------------------------------------------------------------

#: The decision at 212 SMs, MMA K 64: the 33 cases of the context route's verification and the shapes
#: below. FUSE stays off where few long units leave SMs idle (short chunks on a long prefix) and where
#: short units' fixed cost dominates (no or short prefixes).
DECISION = {
    "5x1600@139008": True, "1x1600@139008": True, "5x1536@139008": True, "5x1664@139008": True,
    "5x1700@139008": True, "5x1792@139008": True, "5x2048@139008": True, "5x1100@139008": True,
    "5x1000@139008": True, "5x500@139008": False, "5x200@139008": False, "5x64@139008": False,
    "5x16@139008": False, "5x3000@100000": True, "5x1600@16384": True, "5x1600@6400": True,
    "5x1600@2000": True, "2x4000@60000": True, "3x1001@4097": False, "1x8192@0": False,
    "1600:139008+700:2000+1:500+333:64+1024:0": True, "5x1680@6720": True, "5x960@139008": True,
    "5x1440@139008": True, "5x240@139008": False, "5x480@16000": True, "2x1600@139008": True,
    "8x1000@139008": True, "5x1600@60000": True, "5x1664@16384": True, "5x1700@20000": True,
    "5x800@139008": True, "5x1300@139008": True,
    "1x8192@8192": True, "1x8192@131072": True, "8x900@0": False, "8x150@750": False,
    "1x800@20000": True, "2x1024@16384": True, "2x64@4096": False, "2x300@4096": False,
    "2x256@512": False, "1x1024@0": False,
}  # fmt: skip

#: Lab-measured cycles of FUSE's slowest CTA (the kernel's clock64 record; MMA K 32), the cost model's fit.
MEASURED_CYCLES = {
    "5x1600@139008": 26266636, "1x64@256": 12942, "1x100@1000": 22142, "3x1001@4097": 436962,
    "2x40@64": 10169, "1x8192@0": 1087284, "1600:139008+700:2000+1:500+333:64+1024:0": 5636705,
}  # fmt: skip


@pytest.mark.parametrize("case", sorted(DECISION))
def test_the_cost_model_decision(case):
    news, kv = lengths(case)
    assert fuse_route.prefers_fuse(news, kv, SMS) == DECISION[case]


@pytest.mark.parametrize("case", sorted(MEASURED_CYCLES))
def test_the_fuse_term_is_within_its_fit(case):
    news, kv = lengths(case)
    model = fuse_route.fuse_us(news, kv, SMS, 32) * fuse_route.CLOCK_MHZ
    ratio = model / MEASURED_CYCLES[case]
    assert 0.94 <= ratio <= 1.04, ratio


def test_the_alternative_is_the_context_routes_work_at_its_best_rate():
    # 5 x 1,600 on 139,008: the generation kernel's work (the cheaper one), at 10.7 key rows per us
    q, prefix = 1600, 139008
    gen = q * (prefix + (q + 1) / 2) * (1.045 + 0.25 * q / prefix)
    assert math.isclose(fuse_route.alternative_us([q] * 5, [q + prefix] * 5), 5 * gen * 128 / 10.7e6, rel_tol=1e-12)
    assert not fuse_route.prefers_fuse([], [], SMS)
    assert not fuse_route.prefers_fuse([0, 5], [0, 5], SMS)


# --------------------------------------------------------------------------
# a real global layer
# --------------------------------------------------------------------------


def stand_in_model(*attentions):
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=a) for a in attentions],
        model_config=SimpleNamespace(mapping=None),
    )


def built_in_attention(rope: bool):
    """A built-in ``MuseSparkOpenAttention`` of the checkpoint geometry with an FP8 KV cache and its
    weights created; returns (module, layers)."""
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
    """The installed global layer (context_gen_fmha, then context_fuse_fmha; built once)."""
    if "layer" not in _LAYER:
        attention, num_layers = built_in_attention(rope=False)
        model = stand_in_model(attention)
        plan = dispatch.plan_of("context_fuse_fmha")
        layers.install_context_gen_fmha(model, plan)
        layers.install_context_fuse_fmha(model, plan)
        _LAYER["layer"] = (attention, num_layers)
    return _LAYER["layer"]


class Step:
    """A context step (``case`` chunks on prefixes) of a KV cache manager holding the global layer
    only (``layer_mask``), its pages filled with unit-variance e4m3 values. ``decode`` makes it the
    decode step of the same requests (one new token each)."""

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

    def halves_and_table(self):
        """The layer's sub-page pool view and the ``[B, 2, pages]`` table the context preprocess builds
        from the manager's blocks (K sub-page ``2 b``, V ``2 b + 1``)."""
        kv = self.buffer().view(FP8) if self.buffer().dtype == torch.uint8 else self.buffer()
        halves = kv.reshape(-1, KV_HEADS, PAGE, HEAD_DIM)
        pages = max(len(b) for b in self.blocks)
        table = torch.zeros(len(self.req), 2, pages, dtype=torch.int32, device="cuda")
        for r, row in enumerate(self.blocks):
            ids = torch.tensor(row, dtype=torch.int32, device="cuda")
            table[r, 0, : len(row)] = 2 * ids
            table[r, 1, : len(row)] = 2 * ids + 1
        return halves, table

    def true_reference(self, q_scaling: float, queries=None) -> torch.Tensor:
        """fp64 softmax attention of the BF16 queries (not rounded to e4m3) over the cache as it
        stands, at the backend's softmax scale ``1 / (sqrt(D) * q_scaling)``: the rounding points of
        every kernel (where Q becomes e4m3, how P is rounded) are inside its error. ``queries``
        (``[tokens, >= 8,192]``, any dtype) replaces the BF16 queries, e.g. a kernel's own e4m3 ones."""
        source = self.qkv if queries is None else queries
        halves, table = self.halves_and_table()
        scale = HEAD_DIM**-0.5 / q_scaling
        out = torch.empty(sum(self.news), HEADS * HEAD_DIM, dtype=torch.float64, device="cuda")
        first = 0
        for r, (n, p) in enumerate(zip(self.news, self.prefixes)):
            length = n + p
            pages = -(-length // PAGE)
            k = halves[table[r, 0, :pages].long()].double().permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)[:, :length]
            v = halves[table[r, 1, :pages].long()].double().permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)[:, :length]
            keys = torch.arange(length, device="cuda")
            for start in range(0, n, 64):
                stop = min(n, start + 64)
                rows = stop - start
                q = source[first + start : first + stop, : HEADS * HEAD_DIM].double()
                q = q.view(rows, KV_HEADS, HEADS // KV_HEADS, HEAD_DIM).permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)
                s = torch.bmm(q, k.transpose(1, 2)) * scale
                limit = p + torch.arange(start, stop, device="cuda")
                mask = (keys[None, :] > limit[:, None])[:, None, :].expand(rows, HEADS // KV_HEADS, length)
                s = s.masked_fill(mask.reshape(1, -1, length), float("-inf"))
                o = torch.bmm(torch.softmax(s, dim=-1), v)
                out[first + start : first + stop] = o.view(KV_HEADS, rows, -1, HEAD_DIM).permute(1, 0, 2, 3).reshape(rows, -1)
            first += n
            del k, v
        return out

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
    a, b = a.double().reshape(b.shape), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("case", ["1x800@20000", "2x1024@16384"])
def test_a_fuse_call_is_the_op_on_the_engine_append(case, monkeypatch):
    attention, num_layers = global_layer()
    seen = []
    preprocess = fuse_kernel.engine_context_preprocess

    def spy(lib, params):  # the operands the engine preprocess handed FUSE (copied before reuse)
        prepared = preprocess(lib, params)
        seen.append((prepared.bmm1_scale.clone(), prepared.bmm2_scale.clone(), prepared.block_tables.clone(), prepared.kv_pool))
        return prepared

    monkeypatch.setattr(fuse_kernel, "engine_context_preprocess", spy)
    ctx = attention._d8_ctx_fmha
    assert isinstance(ctx, fuse_route.LayerContextFmhaFuse)
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        news, kv = lengths(case)
        assert fuse_route.prefers_fuse(news, kv, ctx.fuse.sms, ctx.fuse.mma_k)
        step.poison_chunk()
        fused, calls = ctx.fused, ctx.calls
        lib_calls = ctx.lib.d8_calls if ctx.lib else 0
        engaged = fuse_route.ENGAGEMENT.steps[ctx.fuse.name]
        theirs = builtin(attention, step.qkv, step.md).clone()
        theirs_pool = step.buffer().view(torch.uint8).clone()
        step.poison_chunk()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.fused == fused + 1 and ctx.calls == calls + 1 and ctx.lib.d8_calls == lib_calls + 1
        assert fuse_route.ENGAGEMENT.steps[ctx.fuse.name] == engaged + 1
        assert torch.equal(step.buffer().view(torch.uint8), theirs_pool), "the append differs"
        assert not torch.isnan(ours).any()
        # the served path is the op on the queries folded with the preprocess's own word, on the
        # engine's pool view and page table (which are the manager's blocks, K 2 b and V 2 b + 1)
        assert len(seen) == 1
        bmm1, bmm2, table, pool = seen[0]
        halves, rebuilt = step.halves_and_table()
        assert torch.equal(table[:, :, : rebuilt.shape[-1]], rebuilt)
        assert pool.data_ptr() == halves.data_ptr() and tuple(pool.shape[1:]) == (KV_HEADS, PAGE, HEAD_DIM)
        q8 = (step.qkv[:, : HEADS * HEAD_DIM].float() * bmm1[1]).clamp(-448, 448).to(FP8).view(-1, HEADS, HEAD_DIM)
        reqs, units = tables(news, kv)
        direct = torch.full_like(ours.reshape(-1, HEADS * HEAD_DIM), float("nan"))
        context_fuse_fmha(
            q8.contiguous(), pool, table.contiguous(), reqs.cuda(), units.cuda(),
            torch.stack([bmm1[0] / bmm1[1], torch.ones_like(bmm1[1])]), bmm2,
            direct, ctx.fuse.mma_k,
        )
        assert torch.equal(bits(direct), bits(ours.reshape(direct.shape))), "the served path is not the op"
        ref = step.true_reference(attention.attn.q_scaling)
        e_ours, e_theirs = rel(ours, ref), rel(theirs, ref)
        print(f"{case}: rel-L2 vs the fp64 BF16-query reference: FUSE {e_ours:.4%}, built-in {e_theirs:.4%}; "
              f"FUSE vs built-in {rel(ours, theirs.double()):.4%}")
        assert e_ours <= 1.05 * e_theirs, (e_ours, e_theirs)
        again = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(again), bits(ours))
    finally:
        step.close()


def plant_a_dominant_key_in_the_chunk(step: Step, mass: float, seed: int) -> None:
    """Make the first new token of each request a key that takes about ``mass`` of every row's softmax (the S6d
    review's construction, its set s4's regime): the queries are rescaled to unit variance (halved), the key's K is
    ``8 u_h`` for KV head ``h`` (``u_h`` a seeded unit vector), every query of head group ``h`` gets ``+ beta u_h``, so
    the key's logit margin is ``beta``, solved from ``mass = e^beta / (e^beta + N e^(var / 2))`` over a request's ``N``
    visible keys; ``var = 1 + beta^2 / 64`` is the other logits' variance at the softmax scale 1 / 8 (unit-variance
    queries and cache keys). With unit-variance logits the other keys' softmax mass sits about 13 log2 units under the
    dominant key, where P rounded against it falls into e4m3's subnormal range (queries of variance 4 put that mass
    only about 9.5 units under it, in e4m3's normal range, and do not show the effect)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    u = torch.randn(KV_HEADS, HEAD_DIM, device="cuda", generator=g)
    u = u / u.norm(dim=1, keepdim=True)
    width = HEADS * HEAD_DIM
    step.qkv[:, :width] = (step.qkv[:, :width].float() * 0.5).to(torch.bfloat16)
    first = 0
    for n in step.news:
        step.qkv[first, width : width + KV_HEADS * HEAD_DIM] = (8.0 * u).reshape(-1).to(torch.bfloat16)
        first += n
    visible = sum(p + n / 2.0 for n, p in zip(step.news, step.prefixes)) / len(step.news)
    beta = 10.0
    for _ in range(4):
        var = 1.0 + beta * beta / HEAD_DIM
        beta = math.log(mass / (1.0 - mass) * visible) + var / 2.0
    bias = (beta * u).repeat_interleave(HEADS // KV_HEADS, dim=0).reshape(-1)
    step.qkv[:, :width] = (step.qkv[:, :width].float() + bias[None, :]).to(torch.bfloat16)


@pytest.mark.parametrize("case", ["1x2000@60000", "2x1400@70000"])
def test_a_dominant_key_in_the_chunk_keeps_fuse_within_the_builtin(case, monkeypatch):
    """A key that dominates late in the visible range (the first new token, half of every row's softmax mass) must
    not coarsen more of FUSE's P than of the built-in's: FUSE's error against an fp64 softmax of its own e4m3 queries
    ``e4m3(Q c) / c`` is at most 1.05 x the built-in's against ``e4m3(Q)``. Under the former last-to-first tile order
    the key set the running max before every older key was rounded (S6d review: 1.35 x on its set s4)."""
    attention, num_layers = global_layer()
    words = []
    preprocess = fuse_kernel.engine_context_preprocess

    def spy(lib, params):  # the preprocess's scale words: bmm1[1] = c, the fold's multiplier
        prepared = preprocess(lib, params)
        words.append(prepared.bmm1_scale.clone())
        return prepared

    monkeypatch.setattr(fuse_kernel, "engine_context_preprocess", spy)
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()) + 1)
    try:
        plant_a_dominant_key_in_the_chunk(step, 0.5, zlib.crc32(case.encode()) + 2)
        news, kv = lengths(case)
        assert fuse_route.prefers_fuse(news, kv, ctx.fuse.sms, ctx.fuse.mma_k)
        fused = ctx.fused
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.fused == fused + 1 and len(words) == 1
        assert not torch.isnan(ours).any()
        c = words[0][1].float()
        q = step.qkv[:, : HEADS * HEAD_DIM].float()
        own_fuse = (q * c).clamp(-448, 448).to(FP8).double() / c.double()
        own_builtin = q.clamp(-448, 448).to(FP8).double()
        scaling = attention.attn.q_scaling
        e_ours = rel(ours, step.true_reference(scaling, own_fuse))
        e_theirs = rel(theirs, step.true_reference(scaling, own_builtin))
        e_true = rel(ours, step.true_reference(scaling)), rel(theirs, step.true_reference(scaling))
        print(f"{case}: own-query rel-L2 FUSE {e_ours:.5f}, built-in {e_theirs:.5f} ({e_ours / e_theirs:.3f} x); "
              f"BF16-query reference FUSE {e_true[0]:.5f}, built-in {e_true[1]:.5f}")
        assert e_ours <= 1.05 * e_theirs, (e_ours, e_theirs)
    finally:
        step.close()


@pytest.mark.parametrize("case", ["2x64@4096", "2x300@4096"])
def test_a_call_fuse_declines_runs_the_generation_route_as_before(case):
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        assert gen_route.prefers_generation_kernel(*gen_route.call_maxima(step.md))
        chosen = ctx.choose(attention, step.qkv, step.md, None)
        assert chosen is ctx.kernel and chosen.name == "gen_route"
        fused = ctx.fused
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.fused == fused
        with ctx.armed(attention, ctx.kernel):
            s4 = builtin(attention, step.qkv, step.md).clone()
        assert torch.equal(bits(ours), bits(s4))
    finally:
        step.close()


@pytest.mark.parametrize("case", ["2x256@512", "1x1024@0"])
def test_a_call_both_decline_is_the_builtin_bitwise(case):
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        assert ctx.choose(attention, step.qkv, step.md, None) is None
        calls, fused = ctx.calls, ctx.fused
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(ours), bits(theirs))
        assert (ctx.calls, ctx.fused) == (calls, fused)
    finally:
        step.close()


def test_a_decode_step_is_not_routed():
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, "4x1@8192", 7, decode=True)
    try:
        assert not ctx.eligible(attention, step.qkv, step.md, None)
        calls, fused = ctx.calls, ctx.fused
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md)
        assert torch.equal(bits(ours), bits(theirs))
        assert (ctx.calls, ctx.fused) == (calls, fused)
    finally:
        step.close()


@pytest.mark.parametrize("case, bucket", [("1x800@20000", 1024)])
def test_bcg_fuse_rows_replayed_equal_eager(case, bucket):
    """T-BCG-1: segments before and after the attention captured, the attention eager between them on
    the live metadata and the bucket-padded queries; two replays with fresh queries."""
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
            fused = ctx.fused
            before.replay()
            dep8(attention, queries, step.md, output)
            after.replay()
            torch.cuda.synchronize()
            assert ctx.fused == fused + 1
            eager = dep8(attention, fresh, step.md).clone()
            assert torch.equal(bits(result[:tokens]), bits(eager)), f"replay {trial}"
    finally:
        step.close()


# --------------------------------------------------------------------------
# the installer
# --------------------------------------------------------------------------


def test_the_installer_reclasses_the_global_routes_and_loads_the_measured_build():
    attention, _ = global_layer()
    ctx = attention._d8_ctx_fmha
    assert type(ctx) is fuse_route.LayerContextFmhaFuse and isinstance(ctx, gen_route.LayerContextFmha)
    assert ctx.reporter and ctx.fuse.mma_k == fuse_route.SERVED_MMA_K
    assert ctx.fuse.name == ("fuse_k64" if fuse_route.SERVED_MMA_K == 64 else "fuse")
    lib = fuse_library.library(fuse_route.SERVED_MMA_K)
    assert fuse_library.check_kernel(lib) is None, lib.kernel_info()
    other = fuse_library.library(96 - fuse_route.SERVED_MMA_K)
    assert fuse_library.check_kernel(other) is None, other.kernel_info()
    assert lib.kernel_info()[5] == fuse_route.SERVED_MMA_K and other.kernel_info()[5] == 96 - fuse_route.SERVED_MMA_K


def test_the_installer_needs_the_context_route_first():
    bare, _ = built_in_attention(rope=False)
    with pytest.raises(ValueError, match="without the context route"):
        layers.install_context_fuse_fmha(stand_in_model(bare), dispatch.plan_of("context_fuse_fmha"))
    assert getattr(bare, "_d8_ctx_fmha", None) is None
    sliding, _ = built_in_attention(rope=True)
    with pytest.raises(ValueError, match="without the context route"):
        layers.install_context_fuse_fmha(stand_in_model(sliding), dispatch.plan_of("context_fuse_fmha"))
    assert dispatch.closure({"context_fuse_fmha"}) == {"context_fuse_fmha", "context_gen_fmha"}


def test_the_decision_cache_shares_tables_across_layers():
    attention, _ = global_layer()
    fuse = attention._d8_ctx_fmha.fuse
    news, kv = lengths("2x1024@16384")
    first = fuse.decide(tuple(news), tuple(kv), sum(news))
    assert isinstance(first, fuse_kernel.BoundFuse)
    assert fuse.decide(tuple(news), tuple(kv), sum(news)) is first
    assert fuse.decide(tuple(news), tuple(kv), sum(news) + 1) is first  # cached on the lengths
    reqs, units = tables(news, kv)
    assert torch.equal(first.reqs.cpu(), reqs) and torch.equal(first.units.cpu(), units)
    assert fuse.decide((64, 64), (4160, 4160), 128) is None


def test_the_attend_refuses_a_pool_view_the_kernel_would_misread():
    """The kernel addresses the pool as contiguous 32 KiB sub-pages from its base; a strided view (another layer's
    pages interleaved) is refused loudly, a strided page table is copied, the output rows must be 8,192 BF16 values."""
    pool = torch.empty(8, KV_HEADS, PAGE, HEAD_DIM, dtype=FP8)
    table = torch.zeros(2, 2, 4, dtype=torch.int32)
    rows = torch.empty(3, HEADS * HEAD_DIM, dtype=torch.bfloat16)
    assert fuse_kernel.operand_layout_refusal(pool, table, rows) is None
    interleaved = torch.empty(8, 2, KV_HEADS, PAGE, HEAD_DIM, dtype=FP8)[:, 0]
    assert "strides" in fuse_kernel.operand_layout_refusal(interleaved, table, rows)
    assert "page table" in fuse_kernel.operand_layout_refusal(pool, table.long(), rows)
    assert fuse_kernel.operand_layout_refusal(pool, torch.zeros(2, 2, 8, dtype=torch.int32)[:, :, :4], rows) is None
    assert "output rows" in fuse_kernel.operand_layout_refusal(pool, table, rows[:, : HEADS * HEAD_DIM // 2])


def test_the_warm_up_under_the_engines_meta_init_runs_on_device_memory():
    """The engine constructs the model under ``MetaInitMode`` (``pyexecutor/model_loader.py``), which
    turns ``torch.empty`` into meta tensors; the installer's warm-up keeps its own tensors on the device
    (a meta tensor's null data pointer reached the kernels: every rank of the served S8 preview hit an
    illegal address at construction), and leaves the mode in force for the rest of the construction."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention.fold_q8 import (  # noqa: E501
        fold_q8,
    )
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    lib = fuse_library.library(fuse_route.SERVED_MMA_K)
    with MetaInitMode():
        assert torch.empty(1, device="cuda").is_meta
        fuse_kernel.warm_up(context_fuse_fmha, fold_q8, lib.mma_k)
        assert torch.empty(1, device="cuda").is_meta
    torch.cuda.synchronize()
