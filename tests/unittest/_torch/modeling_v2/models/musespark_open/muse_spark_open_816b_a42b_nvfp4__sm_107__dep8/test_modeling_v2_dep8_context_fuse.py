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
  the preprocess's own e4m3 queries and scale words (the built-in's) with the engine's page table --
  so the served path computes exactly the entry the op tests gate -- and its output is no farther
  from an fp64 softmax of the true BF16 queries than 1.05 x the built-in's;
* on short chunks over deep prefixes (a few rows carry the error) FUSE's error tracks the built-in's
  within 1 % (both read the same queries: the accuracy census 1774677);
* with a key dominating late in the visible range (the first new token), FUSE's error against an
  fp64 softmax of the e4m3 queries both kernels read stays within 1.05 x the built-in's (the tile order);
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

import numpy as np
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
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    context_mi_fmha as mi_lever,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mi_fmha import (  # noqa: E501
    plan as mi_plan,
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
#: The GPU under test (SM number) and the calls its cost model routes to FUSE, for the plumbing tests: on sm103
#: (GB300) against the built-in context kernel alone (``SM103_DECISION``).
SM = 10 * torch.cuda.get_device_capability()[0] + torch.cuda.get_device_capability()[1]
FUSED_CASES = {107: ["1x800@20000", "2x1024@16384"],
               103: ["2x1600@139008", "5x1600@16384", "1x1024@300000", "2x512@500000", "2048:0+512:260000"]}[SM]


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
    assert fuse_route.prefers_fuse(news, kv, SMS, 64, 107) == DECISION[case]


@pytest.mark.parametrize("case", sorted(MEASURED_CYCLES))
def test_the_fuse_term_is_within_its_fit(case):
    news, kv = lengths(case)
    model = fuse_route.fuse_us(news, kv, SMS, 32, 107) * fuse_route.constants(107).clock_mhz
    ratio = model / MEASURED_CYCLES[case]
    assert 0.94 <= ratio <= 1.04, ratio


#: GB300 (sm103, 152 SMs): (built-in context kernel, FUSE) per call, ms, fuse4 build (REGBAL + RSUM2, round-LPT order, the
#: built-in's e4m3 queries). OCI labs M1 1776441 / M2 1776821 (the r15c refit's data) and M3 1776945 (held out: 742:158336,
#: 1x128@49152): one GB300, CUDA-event median per call; FUSE as the bound call runs it, the built-in's FMHA kernel time from
#: torch.profiler, both on the engine preprocess's operands (lab_mi_r15c.py). Chosen calls are FUSE's; declined ones the
#: built-in's: deep and multi-request calls go to FUSE, fresh and shallow long chunks and short single chunks below ~50 k
#: keys stay on the built-in. The two calls FUSE wins by more than 1 % that the margin declines are the last two.
SM103_SMS = 152
SM103_MEASURED_MS = {
    "5x16@139008": (5.0131, 0.9580), "5x200@139008": (5.0289, 3.7378), "1x64@139008": (1.0137, 0.9578),
    "1x512@139008": (2.0357, 1.8939), "1x1024@131072": (3.8429, 3.5582), "5x1000@139008": (17.2128, 15.9145),
    "5x1600@139008": (30.1876, 25.1960), "8x1000@139008": (27.3008, 25.2470), "1x4096@139008": (13.4752, 13.2453),
    "1x8192@131072": (24.8545, 24.5871), "1x5489@200000": (26.5348, 25.6689), "2x4096@100000": (18.9535, 18.5542),
    "1x8192@65536": (12.9720, 12.8176), "2x1024@60000": (3.1038, 2.9084), "1x2048@32768": (1.7069, 1.6662),
    "1x512@49152": (0.7296, 0.7070), "5x480@16000": (1.1002, 0.9591), "5x1600@6400": (1.6236, 1.4892),
    "2x300@4096": (0.1327, 0.1277), "1x8192@300000": (58.3639, 54.5569), "1x2048@700000": (35.8692, 32.2331),
    "1x512@700000": (10.1559, 9.2307), "8192:0+2048:150000+1024:300000": (17.1551, 14.8839),
    "6144:0+2048:131072": (7.0878, 6.7122), "742:158336": (3.4598, 3.2111),
    "3x1001@4097": (0.4054, 0.4249), "1x8192@0": (0.8893, 0.9002), "1x8192@8192": (2.4442, 2.4668),
    "1x4096@8192": (1.0550, 1.0713), "1x6144@32768": (5.1542, 5.2087), "1x8192@4096": (1.6758, 1.6948),
    "2x2048@0": (0.1523, 0.1730), "1x2048@0": (0.0824, 0.1020), "1x1024@0": (0.0314, 0.0506),
    "1x128@16384": (0.1177, 0.1475), "1x128@32768": (0.2383, 0.2559), "2x256@16384": (0.2558, 0.2661),
    "1x4096@16384": (1.8401, 1.8571), "4x2048@8192": (1.8583, 1.8776), "1x128@49152": (0.3628, 0.3678),
    "8x900@0": (0.1869, 0.1788), "1280:216384+4834:54016": (13.1052, 12.9744),
}  # fmt: skip
#: The cost model's choice on those calls (True = FUSE).
SM103_DECISION = {case: True for case in list(SM103_MEASURED_MS)[:25]}
SM103_DECISION.update({case: False for case in list(SM103_MEASURED_MS)[25:]})


@pytest.mark.parametrize("case", sorted(SM103_MEASURED_MS))
def test_the_sm103_fuse_term_is_within_its_fit(case):
    """The FUSE term (busiest CTA of the served order) within the refit's band, -6.3 / +9.7 %."""
    news, kv = lengths(case)
    ratio = fuse_route.fuse_us(news, kv, SM103_SMS, 32, 103) / (SM103_MEASURED_MS[case][1] * 1e3)
    assert 0.93 <= ratio <= 1.10, ratio


@pytest.mark.parametrize("case", sorted(SM103_MEASURED_MS))
def test_the_sm103_builtin_estimate_is_within_its_fit(case):
    """The built-in estimate within the refit's band, -31 / +15 % (the extremes are fresh short chunks, decided by far)."""
    news, kv = lengths(case)
    ratio = fuse_route.alternative_us(news, kv, 103, SM103_SMS) / (SM103_MEASURED_MS[case][0] * 1e3)
    assert 0.68 <= ratio <= 1.16, ratio


@pytest.mark.parametrize("case", sorted(SM103_DECISION))
def test_the_sm103_cost_model_decision(case):
    """The decision on each measured call; no chosen call has the built-in more than 1 % faster, and a declined call is
    the built-in's within 1 % or one of the two the margin gives up (FUSE 1.0 / 4.3 % faster)."""
    news, kv = lengths(case)
    assert fuse_route.prefers_fuse(news, kv, SM103_SMS, 32, 103) == SM103_DECISION[case]
    ctx, fuse = SM103_MEASURED_MS[case]
    if SM103_DECISION[case]:
        assert ctx >= fuse / 1.01
    elif case not in ("8x900@0", "1280:216384+4834:54016"):
        assert fuse >= ctx / 1.01


def test_sm103_alternative_is_the_builtin_estimate():
    """On sm103 the alternative is the built-in context kernel's estimate (``alt_estimate``) on the call's SM count; the
    busiest-SM rows equal a plain-Python dealing (each tile's 128 head items: whole rounds over all SMs, the rest one each
    to the least-loaded SMs), at 152 SMs and at 100 (fewer SMs than heads)."""
    per_row, per_call, reuse, reuse_tiles = fuse_route.constants(103).alt_estimate
    assert fuse_route.constants(107).alt_estimate is None

    def reference(q_lens, kv_lens, sms):
        load = [0.0] * sms
        for n, kv in zip(q_lens, kv_lens):
            tiles = (n + 255) // 256
            weight = 1.0 - reuse * min(tiles, reuse_tiles) / reuse_tiles
            for i in range(tiles):
                rows = 256.0 * (kv - n + min(256 * (i + 1), n)) * weight
                load = [x + (HEADS // sms) * rows for x in load]
                for j in sorted(range(sms), key=lambda j: load[j])[: HEADS % sms]:
                    load[j] += rows
        return max(load)

    for case in ["5x16@139008", "1x8192@65536", "2048:0+512:260000", "742:158336", "3x1001@4097", "8x900@0"]:
        news, kv = lengths(case)
        for sms in (SM103_SMS, 100):
            mine = fuse_route.builtin_busiest_rows(news, kv, sms, reuse, reuse_tiles)
            assert math.isclose(mine, reference(news, kv, sms), rel_tol=1e-12), (case, sms)
        assert math.isclose(fuse_route.alternative_us(news, kv, 103, SM103_SMS),
                            per_row * fuse_route.builtin_busiest_rows(news, kv, SM103_SMS, reuse, reuse_tiles) + per_call,
                            rel_tol=1e-12)
    with pytest.raises(ValueError, match="SM count"):
        fuse_route.alternative_us([16], [139024], 103)


#: GB300 calls of 250-700 k-deep requests (OCI lab_r6d 1725282, the served busiest rank's shapes: (context kernel,
#: generation kernel, FUSE) ms per call with the SM32 FUSE build, FUSE faster than both on each); fuse4 is 6-14 % faster
#: still. The r15c cost model chooses FUSE on every one (the former deep band is gone).
SM103_DEEP_MS = {
    "1x2048@700000": (35.79, 42.04, 34.69), "1x2048@400000": (20.54, 24.23, 19.95), "1x1024@700000": (20.38, 21.05, 19.77),
    "1x512@700000": (10.23, 12.08, 9.99), "1x3008@300000": (24.13, 26.02, 21.41), "1x3264@250000": (20.25, 23.93, 19.80),
    "1x4096@300000": (30.76, 35.23, 30.06), "2x1504@500000": (40.06, 43.01, 35.49), "2x1600@300000": (26.45, 28.53, 23.57),
    "3x1050@400000": (37.82, 36.09, 31.15), "1x2720@350000": (25.66, 27.21, 22.44), "2x1024@600000": (30.55, 35.99, 29.71),
    "1x2560@500000": (32.98, 36.58, 31.91),
}  # fmt: skip


@pytest.mark.parametrize("case", sorted(SM103_DEEP_MS))
def test_sm103_deep_calls_run_fuse(case):
    news, kv = lengths(case)
    assert fuse_route.prefers_fuse(news, kv, SM103_SMS, 32, 103)
    ctx, gen, fuse = SM103_DEEP_MS[case]
    assert fuse < ctx and fuse < gen


def test_constants_are_per_gpu():
    assert fuse_route.constants(107).served_mma_k == 64 and fuse_route.constants(103).served_mma_k == 32
    assert fuse_route.constants(107).min_gain == 0.05 and fuse_route.constants(103).min_gain == 0.025
    assert not fuse_route.constants(107).fuse_served_order and fuse_route.constants(103).fuse_served_order
    with pytest.raises(ValueError, match="sm100"):
        fuse_route.constants(100)


def test_the_engagement_line_reports_the_fuse_share():
    """The periodic engagement line (one per 1,024 pure context steps per rank) carries the FUSE-routed share of the
    global layers' steps and tokens (r15c: the arm's engagement check of the route refit)."""
    tally = fuse_route.Engagement(every=1 << 30)
    for choice, tokens in (("fuse", 1000), ("fuse", 3000), ("builtin", 4000), ("gen_route", 2000)):
        tally.note(choice, tokens)
    line = tally.describe()
    assert line.startswith("4 pure context steps of the global layers: ")
    assert line.endswith("; FUSE-routed share 50.0% of steps, 40.0% of tokens"), line
    assert fuse_route.Engagement().describe() == "0 pure context steps of the global layers: "


def test_the_alternative_is_the_context_routes_work_at_its_best_rate():
    # 5 x 1,600 on 139,008: the generation kernel's work (the cheaper one), at 10.7 key rows per us
    q, prefix = 1600, 139008
    gen = q * (prefix + (q + 1) / 2) * (1.045 + 0.25 * q / prefix)
    assert math.isclose(fuse_route.alternative_us([q] * 5, [q + prefix] * 5, 107), 5 * gen * 128 / 10.7e6, rel_tol=1e-12)
    assert not fuse_route.prefers_fuse([], [], SMS, 64, 107)
    assert not fuse_route.prefers_fuse([0, 5], [0, 5], SMS, 64, 107)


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


@pytest.mark.parametrize("case", FUSED_CASES)
def test_a_fuse_call_is_the_op_on_the_engine_append(case, monkeypatch):
    attention, num_layers = global_layer()
    seen = []
    preprocess = fuse_kernel.engine_context_preprocess

    def spy(lib, params):  # the operands the engine preprocess handed FUSE (copied before reuse)
        prepared = preprocess(lib, params)
        seen.append((prepared.bmm1_scale.clone(), prepared.bmm2_scale.clone(), prepared.block_tables.clone(), prepared.kv_pool,
                     prepared.q.clone()))
        return prepared

    monkeypatch.setattr(fuse_kernel, "engine_context_preprocess", spy)
    ctx = attention._d8_ctx_fmha
    assert isinstance(ctx, fuse_route.LayerContextFmhaFuse)
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        news, kv = lengths(case)
        assert fuse_route.prefers_fuse(news, kv, ctx.fuse.sms, ctx.fuse.mma_k, ctx.fuse.sm)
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
        # the served path is the op on the preprocess's own e4m3 queries and scale words (the built-in's), on
        # the engine's pool view and page table (which are the manager's blocks, K 2 b and V 2 b + 1)
        assert len(seen) == 1
        bmm1, bmm2, table, pool, q8 = seen[0]
        halves, rebuilt = step.halves_and_table()
        assert torch.equal(table[:, :, : rebuilt.shape[-1]], rebuilt)
        assert pool.data_ptr() == halves.data_ptr() and tuple(pool.shape[1:]) == (KV_HEADS, PAGE, HEAD_DIM)
        assert q8.dtype == FP8 and tuple(q8.shape) == (sum(news), HEADS, HEAD_DIM)
        reqs, units = tables(news, kv)
        direct = torch.full_like(ours.reshape(-1, HEADS * HEAD_DIM), float("nan"))
        context_fuse_fmha(
            q8.contiguous(), pool, table.contiguous(), reqs.cuda(), units.cuda(), bmm1, bmm2,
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


@pytest.mark.parametrize("case", ["1x2000@60000", "2x1400@70000", "2x1600@139008"])
def test_a_dominant_key_in_the_chunk_keeps_fuse_within_the_builtin(case, monkeypatch):
    """A key that dominates late in the visible range (the first new token, half of every row's softmax mass) must
    not coarsen more of FUSE's P than of the built-in's: FUSE's error against an fp64 softmax of the e4m3 queries both
    kernels read, ``e4m3(Q)``, is at most 1.05 x the built-in's. Under the former last-to-first tile order
    the key set the running max before every older key was rounded (S6d review: 1.35 x on its set s4).
    A case the route does not give FUSE on this GPU is skipped (on sm103 1 x 2,000 @ 60,000 and 2 x 1,400 @ 70,000 run
    the context kernel); 2 x 1,600 @ 139,008 is FUSE's on both GPUs, so the property is checked on each."""
    news, kv = lengths(case)
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    if not fuse_route.prefers_fuse(news, kv, ctx.fuse.sms, ctx.fuse.mma_k, ctx.fuse.sm):
        pytest.skip(f"the route does not give {case} to FUSE on sm{ctx.fuse.sm}")
    words = []
    preprocess = fuse_kernel.engine_context_preprocess

    def spy(lib, params):  # the preprocess's e4m3 queries, which FUSE reads (the built-in's own)
        prepared = preprocess(lib, params)
        words.append(prepared.q.clone())
        return prepared

    monkeypatch.setattr(fuse_kernel, "engine_context_preprocess", spy)
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()) + 1)
    try:
        plant_a_dominant_key_in_the_chunk(step, 0.5, zlib.crc32(case.encode()) + 2)
        fused = ctx.fused
        theirs = builtin(attention, step.qkv, step.md).clone()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.fused == fused + 1 and len(words) == 1
        assert not torch.isnan(ours).any()
        q = step.qkv[:, : HEADS * HEAD_DIM].float()
        own = q.clamp(-448, 448).to(FP8)
        assert torch.equal(words[0].reshape(own.shape).view(torch.uint8), own.view(torch.uint8)), "FUSE's queries are e4m3(Q)"
        own = own.double()
        scaling = attention.attn.q_scaling
        reference = step.true_reference(scaling, own)
        e_ours, e_theirs = rel(ours, reference), rel(theirs, reference)
        e_true = rel(ours, step.true_reference(scaling)), rel(theirs, step.true_reference(scaling))
        print(f"{case}: own-query rel-L2 FUSE {e_ours:.5f}, built-in {e_theirs:.5f} ({e_ours / e_theirs:.3f} x); "
              f"BF16-query reference FUSE {e_true[0]:.5f}, built-in {e_true[1]:.5f}")
        assert e_ours <= 1.05 * e_theirs, (e_ours, e_theirs)
    finally:
        step.close()


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("case", ["5x16@139008", "4x16@32768", "1x64@300000", "1x1024@300000"])
def test_fuse_reads_the_builtins_queries_so_its_error_tracks_the_builtins(case, seed, monkeypatch):
    """FUSE reads the preprocess's e4m3 queries (the built-in's own), so the two kernels' errors vs the fp64 BF16-query
    reference differ only by their arithmetic: within 1 % of each other. With FUSE's former fold ``e4m3(Q c)`` the
    rounding points differed and single calls landed up to 1.4 x on either side (accuracy census 1774677,
    1x16@700000; the query rounding is ~99 % of either error, labs 1774716 / 1775046). Short chunks on deep prefixes,
    where a few rows carry the error, plus a long one; FUSE forced as for a split owner."""
    monkeypatch.setattr(fuse_route, "prefers_fuse", lambda *a, **k: True)
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()) + 7919 * seed)
    try:
        step.poison_chunk()
        theirs = builtin(attention, step.qkv, step.md).clone()
        fused = ctx.fused
        step.poison_chunk()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.fused == fused + 1 and not torch.isnan(ours).any()
        ref = step.true_reference(attention.attn.q_scaling)
        e_ours, e_theirs = rel(ours, ref), rel(theirs, ref)
        print(f"{case} seed {seed}: rel-L2 vs fp64 FUSE {e_ours:.5f}, built-in {e_theirs:.5f} ({e_ours / e_theirs:.4f} x)")
        assert e_ours <= 1.01 * e_theirs, (e_ours, e_theirs)
    finally:
        step.close()


#: Calls FUSE declines that the generation route takes when it is on: on sm107 short chunks over a short prefix; on sm103
#: (r15c refit) short single chunks over 8-16 k (FUSE measured 25-84 % slower than the built-in there).
GEN_ROUTE_CASES = {107: ["2x64@4096", "2x300@4096"], 103: ["1x64@16384", "1x128@8192"]}[SM]


@pytest.mark.parametrize("case", GEN_ROUTE_CASES)
def test_a_call_fuse_declines_runs_the_generation_route_as_before(case, monkeypatch):
    monkeypatch.setattr(gen_route, "GENERATION_ROUTE_FOR_CONTEXT", True)  # the route itself (off when served)
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        assert gen_route.prefers_generation_kernel(*gen_route.call_maxima(step.md), sm=gen_route.device_sm())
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


def strided_busiest(reqs, units, grid, sm, mma_k):
    """The busiest CTA's cost when the kernel walks ``units`` strided (CTA b: rows b, b + grid, ...)."""
    c = fuse_route.constants(sm)
    tiles = fuse_route.request_unit_tiles(reqs.numpy(), units.numpy()).tolist()
    load = [0.0] * grid
    for i, t in enumerate(tiles):
        load[i % grid] += c.tile_cycles[mma_k] * t + c.unit_cycles
    return max(load)


@pytest.mark.parametrize("sm, mma_k", [(103, 32), (107, 64)])
@pytest.mark.parametrize("case", ["5x1600@139008", "2x4096@100000", "1x2048@131072", "3x2048@60000", "5x16@139008",
                                  "2048:60000+8192:65536", "1600:139008+700:2000+1:500+333:64+1024:0",
                                  "8192:0+2048:150000+1024:300000", "4096:20000+1000:120000+1000:120000+1000:120000",
                                  "6144:90000+6144:90000+512:200000", "2048:0+512:260000", "1x32@0", "158:64+2:9000"])
def test_the_unit_order_is_a_permutation_never_slower_than_request_major(case, sm, mma_k):
    """``order_units`` (the table the bound call holds) is a permutation of ``tables``' units; walked strided its busiest
    CTA is ``round_lpt``'s and never above the request-major walk's, which ``fuse_us`` (the routing term, fitted on the
    request-major table) keeps; where it does not beat it the order is request-major itself."""
    news, kv = lengths(case)
    reqs, units = tables(news, kv)
    sms = 152 if sm == 103 else SMS
    grid = min(sms, units.shape[0])
    ordered = fuse_route.order_units(reqs, units, sms, mma_k, sm)
    assert sorted(map(tuple, ordered.tolist())) == sorted(map(tuple, units.tolist()))
    c = fuse_route.constants(sm)
    _, busiest = fuse_route.round_lpt(fuse_route.unit_tiles(news, kv), grid, c.tile_cycles[mma_k], c.unit_cycles)
    mine, theirs = strided_busiest(reqs, ordered, grid, sm, mma_k), strided_busiest(reqs, units, grid, sm, mma_k)
    assert math.isclose(mine, busiest, rel_tol=1e-9), (mine, busiest)
    assert mine <= theirs * (1 + 1e-12), (mine, theirs)
    if not mine < theirs:
        assert torch.equal(ordered, units)
    fitted = mine if c.fuse_served_order else theirs  # sm103: the served order's busiest CTA; sm107: request-major
    assert math.isclose(fuse_route.fuse_us(news, kv, sms, mma_k, sm), (fitted + c.launch_cycles) / c.clock_mhz)
    print(f"{case} sm{sm}: busiest CTA {mine / theirs - 1:+.2%} vs request-major")


def test_round_lpt_keeps_its_last_order_without_aliasing():
    """The decision and the binding of a FUSE call share one round-LPT computation (``route._LAST_ORDER``); a caller that
    writes into its order never changes the next caller's, and the kept result is the computed one."""
    c = fuse_route.constants(103)
    tiles = fuse_route.unit_tiles([2048, 512, 64], [62048, 300512, 64])
    first, busiest = fuse_route.round_lpt(tiles, 152, c.tile_cycles[32], c.unit_cycles)
    fresh = fuse_route._round_lpt(tiles, 152, c.tile_cycles[32], c.unit_cycles)
    assert np.array_equal(first, fresh[0]) and busiest == fresh[1]
    first[:] = -1
    again, busiest_again = fuse_route.round_lpt(tiles, 152, c.tile_cycles[32], c.unit_cycles)
    assert np.array_equal(again, fresh[0]) and busiest_again == busiest
    other, _ = fuse_route.round_lpt(tiles, 151, c.tile_cycles[32], c.unit_cycles)
    assert np.array_equal(other, fuse_route._round_lpt(tiles, 151, c.tile_cycles[32], c.unit_cycles)[0])


@pytest.mark.parametrize("sm", [103, 107])
def test_fuse_ratio_is_the_cost_models_comparison(sm):
    """``route.fuse_ratio`` (ctx_head_split's plan charges a split owner at max(1, ratio)): the two terms
    ``prefers_fuse`` compares, so prefers_fuse == (ratio <= 1 - the GPU's min_gain)."""
    sms, mma_k = (152, 32) if sm == 103 else (SMS, 64)
    cases = ["1x2048@32768", "1x8192@65536", "1x4096@131072", "2x4096@100000", "2048:60000+8192:65536", "3x2048@60000",
             "1x8192@0", "1x1024@100000", "5x16@139008", "2x1600@139008", "1x1024@300000", "2x512@500000"]
    for case in cases:
        news, kv = lengths(case)
        ratio = fuse_route.fuse_ratio(news, kv, sms, mma_k, sm)
        expect = fuse_route.fuse_us(news, kv, sms, mma_k, sm) / fuse_route.alternative_us(news, kv, sm, sms)
        assert ratio == expect, case
        assert fuse_route.prefers_fuse(news, kv, sms, mma_k, sm) == (ratio <= 1.0 - fuse_route.constants(sm).min_gain), case
    assert fuse_route.fuse_ratio([], [], sms, mma_k, sm) == 1.0


#: Calls the sm103 cost model declines (r15c refit: fresh and shallow long chunks, where the built-in measured 0.9-14 %
#: faster; model ratio 0.99-1.37) that a ctx_head_split owner runs on FUSE (GEN r12: the plan forces its owners onto FUSE).
FORCED_CASES = ["1x8192@0", "1x8192@4096", "1x4096@8192", "1x6144@8192", "1x8192@8192", "2x2048@0"]


class _SplitOwner:
    """``head_split.runtime.ACTIVE`` stand-in: this rank holds an owner call of the step's plan, without a role (so the
    FUSE call runs unsplit: no push, every head kept) -- the forced choice and its numerics in isolation."""

    def __init__(self) -> None:
        self.counters = {"forced_fuse": 0}
        self.sink = SimpleNamespace(role=None)
        self._call = object()

    def owner_call(self):
        return self._call


def sampled_reference(step: "Step", q_scaling: float):
    """fp64 softmax attention of the BF16 queries (as ``Step.true_reference``) on the first and the last 64 rows of every
    request only (deep calls: the full reference costs tens of fp64 TFLOP); returns (rows [k, 8,192] fp64, row index)."""
    halves, table = step.halves_and_table()
    scale = HEAD_DIM**-0.5 / q_scaling
    outs, index, first = [], [], 0
    for r, (n, p) in enumerate(zip(step.news, step.prefixes)):
        length = n + p
        pages = -(-length // PAGE)
        k = halves[table[r, 0, :pages].long()].double().permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)[:, :length]
        v = halves[table[r, 1, :pages].long()].double().permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)[:, :length]
        keys = torch.arange(length, device="cuda")
        for start in sorted({0, max(0, n - 64)}):
            stop = min(n, start + 64)
            rows = stop - start
            q = step.qkv[first + start : first + stop, : HEADS * HEAD_DIM].double()
            q = q.view(rows, KV_HEADS, HEADS // KV_HEADS, HEAD_DIM).permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)
            s = torch.bmm(q, k.transpose(1, 2)) * scale
            limit = p + torch.arange(start, stop, device="cuda")
            mask = (keys[None, :] > limit[:, None])[:, None, :].expand(rows, HEADS // KV_HEADS, length)
            s = s.masked_fill(mask.reshape(1, -1, length), float("-inf"))
            o = torch.bmm(torch.softmax(s, dim=-1), v)
            outs.append(o.view(KV_HEADS, rows, -1, HEAD_DIM).permute(1, 0, 2, 3).reshape(rows, -1))
            index.extend(range(first + start, first + stop))
            del s, o
        first += n
        del k, v
    return torch.cat(outs), torch.tensor(index, device="cuda")


@pytest.mark.parametrize("case", FORCED_CASES)
def test_a_split_owner_call_runs_fuse_where_the_cost_model_declines(case, monkeypatch):
    """GEN r12: on a call the cost model keeps on the context kernel, (1) without a split owner the route's
    choice is unchanged (the built-in bitwise, FUSE not counted); (2) as this rank's owner call of a split, the route runs
    FUSE (``forced_for_split_owner``, counted), the served path is the op on the engine's append (bitwise), and its error
    against an fp64 softmax of the BF16 queries stays within 1.05 x the built-in's; (3) afterwards the unsplit verdict is
    still the context kernel."""
    if SM != 103:
        pytest.skip("the forced cases are the sm103 cost model's declines")
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split import (  # noqa: E501
        runtime as hs_runtime,
    )

    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    news, kv = lengths(case)
    assert not fuse_route.prefers_fuse(news, kv, ctx.fuse.sms, ctx.fuse.mma_k, ctx.fuse.sm)
    seen = []
    preprocess = fuse_kernel.engine_context_preprocess

    def spy(lib, params):
        prepared = preprocess(lib, params)
        seen.append((prepared.bmm1_scale.clone(), prepared.bmm2_scale.clone(), prepared.block_tables.clone(), prepared.kv_pool,
                     prepared.q.clone()))
        return prepared

    monkeypatch.setattr(fuse_kernel, "engine_context_preprocess", spy)
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        assert ctx.eligible(attention, step.qkv, step.md, None)
        monkeypatch.setattr(hs_runtime, "ACTIVE", None)
        assert ctx.choose(attention, step.qkv, step.md, None) is None
        fused = ctx.fused
        step.poison_chunk()
        theirs = builtin(attention, step.qkv, step.md).clone()
        theirs_pool = step.buffer().view(torch.uint8).clone()
        step.poison_chunk()
        plain = dep8(attention, step.qkv, step.md).clone()
        assert torch.equal(bits(plain), bits(theirs)) and ctx.fused == fused and not seen
        owner = _SplitOwner()
        monkeypatch.setattr(hs_runtime, "ACTIVE", owner)
        step.poison_chunk()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert ctx.fused == fused + 1 and owner.counters["forced_fuse"] == 1 and len(seen) == 1
        assert torch.equal(step.buffer().view(torch.uint8), theirs_pool), "the append differs"
        assert not torch.isnan(ours).any()
        bmm1, bmm2, table, pool, q8 = seen[0]
        reqs, units = tables(news, kv)
        direct = torch.full_like(ours.reshape(-1, HEADS * HEAD_DIM), float("nan"))
        context_fuse_fmha(
            q8.contiguous(), pool, table.contiguous(), reqs.cuda(), units.cuda(), bmm1, bmm2,
            direct, ctx.fuse.mma_k,
        )
        assert torch.equal(bits(direct), bits(ours.reshape(direct.shape))), "the forced path is not the op"
        ref, index = sampled_reference(step, attention.attn.q_scaling)
        e_ours = rel(ours.reshape(-1, HEADS * HEAD_DIM)[index], ref)
        e_theirs = rel(theirs.reshape(-1, HEADS * HEAD_DIM)[index], ref)
        print(f"{case} (forced): rel-L2 vs fp64 on {index.numel()} rows: FUSE {e_ours:.4%}, built-in {e_theirs:.4%}")
        assert e_ours <= 1.05 * e_theirs, (e_ours, e_theirs)
        monkeypatch.setattr(hs_runtime, "ACTIVE", None)
        assert ctx.choose(attention, step.qkv, step.md, None) is None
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
    if not fuse_route.prefers_fuse(*lengths(case), torch.cuda.get_device_properties(0).multi_processor_count,
                                   fuse_route.constants(SM).served_mma_k, SM):
        pytest.skip(f"sm{SM}'s cost model routes no call of at most {bucket} tokens to FUSE")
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
    sm = 10 * torch.cuda.get_device_capability()[0] + torch.cuda.get_device_capability()[1]
    served = fuse_route.constants(sm).served_mma_k
    assert ctx.reporter and ctx.fuse.mma_k == served and ctx.fuse.sm == sm
    assert ctx.fuse.name == ("fuse_k64" if served == 64 else "fuse")
    for k in fuse_library.mma_ks_here():  # every build of this GPU is the measured one
        lib = fuse_library.library(k)
        assert fuse_library.check_kernel(lib) is None, lib.kernel_info()
        assert lib.kernel_info()[5] == k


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
    news, kv = lengths(FUSED_CASES[1] if SM == 107 else FUSED_CASES[0])
    first = fuse.decide(tuple(news), tuple(kv), sum(news))
    assert isinstance(first, fuse_kernel.BoundFuse)
    assert fuse.decide(tuple(news), tuple(kv), sum(news)) is first
    assert fuse.decide(tuple(news), tuple(kv), sum(news) + 1) is first  # cached on the lengths
    reqs, units = tables(news, kv)
    assert torch.equal(first.reqs.cpu(), reqs) and torch.equal(first.units_host, units)
    assert torch.equal(first.units.cpu(), fuse_route.order_units(reqs, units, fuse.sms, fuse.mma_k, fuse.sm))
    # a call the cost model declines: 2 x 64 @ 4,096 on sm107; on sm103 (r15c refit) FUSE takes that one, a fresh 2,048 chunk
    # stays on the built-in (measured 24 % faster there)
    declined = ((64, 64), (4160, 4160)) if SM == 107 else ((2048,), (2048,))
    assert fuse.decide(*declined, sum(declined[0])) is None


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
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    lib = fuse_library.library(fuse_route.constants(10 * torch.cuda.get_device_capability()[0] + torch.cuda.get_device_capability()[1]).served_mma_k)
    with MetaInitMode():
        assert torch.empty(1, device="cuda").is_meta
        fuse_kernel.warm_up(context_fuse_fmha, lib.mma_k)
        assert torch.empty(1, device="cuda").is_meta
    torch.cuda.synchronize()


# --------------------------------------------------------------------------
# the context_mi_fmha ctx lever (kernels/context_mi_fmha): sm103
# --------------------------------------------------------------------------

#: (the refit route's kernel, MI) per call, ms (OCI labs M1 1776441 / M2 1776821 / M3 1776945; the route's kernel is FUSE
#: where the refit takes FUSE, the built-in otherwise), and MI's choice there: chosen calls measured MI faster; the
#: fresh-prefix declines are calls the MI term over-predicts (MI 5-9 % faster, given up by the margin) or MI loses.
MI_MEASURED_MS = {
    "5x1600@139008": (25.1960, 22.8731), "1x8192@131072": (24.5871, 21.9929), "1x2048@700000": (32.2331, 27.5629),
    "2x4096@100000": (18.5542, 16.6508), "1x512@139008": (1.8939, 1.4727), "1x64@139008": (0.9578, 0.4131),
    "742:158336": (3.2111, 2.4568), "8192:0+2048:150000+1024:300000": (14.8839, 12.9142), "5x480@16000": (0.9591, 0.9500),
    "1x2048@32768": (1.6662, 1.4887), "1x8192@0": (0.8893, 0.8137),
    "1x1024@4096": (0.1455, 0.1516), "1x4096@0": (0.2594, 0.2375), "1x6144@0": (0.5272, 0.4800), "2x2048@0": (0.1523, 0.1435),
    "1x512@0": (0.0149, 0.0312), "1x128@0": (0.0060, 0.0281),
}  # fmt: skip
MI_CHOSEN = {case: i < 11 for i, case in enumerate(MI_MEASURED_MS)}
_MI: dict = {}


@pytest.fixture
def armed_mi():
    """The installed global layer with the ``context_mi_fmha`` kernel attached to its route (one MiKernel, compiled and
    warmed once), detached again afterwards so the other tests see the route without the lever."""
    if SM not in mi_lever.SERVED_SMS:
        pytest.skip(f"context_mi_fmha is built and certified for sm{mi_lever.SERVED_SMS}")
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    if "kernel" not in _MI:
        device = torch.device("cuda", torch.cuda.current_device())
        _MI["kernel"] = mi_lever.MiKernel(torch.cuda.get_device_properties(device).multi_processor_count, SM, device)
        mi_lever.warm_up(_MI["kernel"])
    ctx.mi = _MI["kernel"]
    try:
        yield attention, num_layers, ctx
    finally:
        ctx.mi = None


def _leader_items(q_lens, kv_lens, num_heads, num_inst, tile_n):
    """The leader's ``_items`` (6e65e07), nested loops, verbatim."""
    groups = num_heads // num_inst
    items = []
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        if ql <= 0 or kl <= 0:
            continue
        off = kl - ql
        last_tile_req = (kl - 1) // tile_n
        for m in range(-(-ql // mi_plan.M_TILE)):
            t_end = min(last_tile_req, (off + m * mi_plan.M_TILE + mi_plan.M_TILE - 1) // tile_n) + 1
            first_masked = (off + m * mi_plan.M_TILE + 1) // tile_n
            for hg in range(groups):
                items.append((b, m, hg, t_end, min(first_masked, t_end)))
    return items


@pytest.mark.parametrize("case", ["1x8192@0", "5x1600@139008", "742:158336", "8192:0+2048:150000+1024:300000", "1x1@0",
                                  "3x1001@4097", "1x16@700000", "2x40@64"])
def test_the_mi_items_are_the_leaders_nested_loops(case):
    """``plan._items`` (numpy) is the leader's nested loops item for item, in the same order (the plan follows)."""
    news, kv = lengths(case)
    assert mi_plan._items(news, kv, HEADS, KV_HEADS, mi_plan.NUM_INST, mi_plan.TILE_N) == _leader_items(
        news, kv, HEADS, mi_plan.NUM_INST, mi_plan.TILE_N)
    assert mi_plan._items([0, 64], [100, 64], HEADS, KV_HEADS, 4, 64) == _leader_items([0, 64], [100, 64], HEADS, 4, 64)


def _leader_plan_host(q_lens, kv_lens, num_ctas):
    """The leader's ``plan_context_fmha`` host buffer (6e65e07: its item list sorted, ``_lpt`` then ``_stream_k`` kept if
    its busiest CTA is lighter, units packed through ``np.asarray``) and its makespan."""
    items = _leader_items(q_lens, kv_lens, HEADS, mi_plan.NUM_INST, mi_plan.TILE_N)
    items.sort(key=lambda it: -it[3])
    per_cta, loads, pieces, num_slots = mi_plan._lpt(items, num_ctas, mi_plan.ITEM_OVERHEAD)
    total = sum(it[3] + mi_plan.ITEM_OVERHEAD for it in items)
    if items:
        per_cut = max(2.0 * mi_plan.PIECE_OVERHEAD - mi_plan.ITEM_OVERHEAD, 0.0)
        share = max((total + per_cut * (num_ctas - 1)) / num_ctas, 2.0 * 16 + mi_plan.PIECE_OVERHEAD)
        sk = mi_plan._stream_k(items, num_ctas, share, mi_plan.ITEM_OVERHEAD, mi_plan.PIECE_OVERHEAD, 16)
        if max(sk[1]) < max(loads):
            per_cta, loads, pieces, num_slots = sk
    units, cta_off = [], [0]
    for k in range(num_ctas):
        units.extend(per_cta[k])
        cta_off.append(len(units))
    merges = [(items[i][0], items[i][1], items[i][2], sl) for i, sl in pieces.items()]
    max_pieces = max((len(sl) for *_, sl in merges), default=0)
    meta = np.asarray([(b, m, hg, len(sl)) for b, m, hg, sl in merges], dtype=np.int32).reshape(-1, 4)
    slots = np.full((len(merges), max_pieces), -1, dtype=np.int32)
    for i, (*_, sl) in enumerate(merges):
        slots[i, : len(sl)] = sl
    return np.asarray(units, dtype=np.int32).reshape(-1, 7), np.asarray(cta_off, dtype=np.int32), meta, slots, max(loads), num_slots


@pytest.mark.parametrize("case", ["1x8192@0", "5x1600@139008", "742:158336", "8192:0+2048:150000+1024:300000", "1x64@64",
                                  "3x1001@4097", "1x16@700000", "2x40@64", "1600:220896+1450:79488+1449:79488+1449:79488"])
def test_the_mi_plan_is_the_leaders(case):
    """``plan.plan_context_fmha`` (numpy items, LPT loads first, numpy packing) gives the leader's plan: the same unit
    table, CTA offsets, merge table, slots and makespan (152 CTAs and a small grid of 7)."""
    news, kv = lengths(case)
    for ctas in (152, 7):
        plan = mi_plan.plan_context_fmha(news, kv, num_ctas=ctas, num_heads=HEADS, num_kv_heads=KV_HEADS,
                                         device=torch.device("cpu"))
        units, cta_off, meta, slots, makespan, num_slots = _leader_plan_host(news, kv, ctas)
        assert torch.equal(plan.units[: plan.num_units, :7], torch.from_numpy(units)), (case, ctas)
        assert torch.equal(plan.cta_off, torch.from_numpy(cta_off)) and plan.makespan == makespan and plan.num_slots == num_slots
        if len(meta):
            assert torch.equal(plan.merge_meta, torch.from_numpy(meta)) and torch.equal(plan.merge_slots, torch.from_numpy(slots))
        else:
            assert plan.merge_meta is None


def test_the_certified_domain_is_every_chunk_of_at_least_32():
    assert mi_lever.MIN_CHUNK == 32 and "1776750" in mi_lever.CERTIFICATION and "1777252" in mi_lever.CERTIFICATION
    assert "every chunk >= 32" in mi_lever.CERTIFICATION
    assert mi_lever.in_domain((32,)) and mi_lever.in_domain((4096, 32, 8192))
    assert not mi_lever.in_domain((31,)) and not mi_lever.in_domain((4096, 16)) and not mi_lever.in_domain(())


@pytest.mark.parametrize("case", ["1x16@4096", "5x16@139008", "8192:65536+16:4096", "1x31@200000", "4096:32768+31:4096",
                                  "1x1@700000", "1600:139008+700:2000+1:500+333:64+1024:0"])
def test_the_route_never_sends_a_call_with_a_chunk_below_32_to_mi(case, armed_mi):
    """Outside the certified domain MI is never chosen, however slow the route's own choice is predicted to be; on the
    engine path the route's choice is FUSE's or the context route's, never MI's."""
    attention, num_layers, ctx = armed_mi
    news, kv = lengths(case)
    assert min(news) < 32
    assert ctx.mi.decide(tuple(news), tuple(kv), sum(news), lambda: 1e12) is None
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
    try:
        chosen = ctx.choose(attention, step.qkv, step.md, None)
        assert not isinstance(chosen, mi_lever.BoundMi)
    finally:
        step.close()


@pytest.mark.parametrize("case", sorted(MI_MEASURED_MS))
def test_the_mi_decision_on_measured_calls(case, armed_mi):
    """MI's choice against the refit route's own choice on measured calls; no chosen call has the route's kernel more
    than 1 % faster."""
    _, _, ctx = armed_mi
    news, kv = lengths(case)
    bound = ctx.mi.decide(tuple(news), tuple(kv), sum(news),
                          lambda: fuse_route.served_us(news, kv, ctx.fuse.sms, ctx.fuse.mma_k, ctx.fuse.sm))
    assert (bound is not None) == MI_CHOSEN[case], (case, None if bound is None else bound.plan.makespan)
    route_ms, mi_ms = MI_MEASURED_MS[case]
    if bound is not None:
        assert mi_ms <= 1.01 * route_ms


@pytest.mark.parametrize("case", ["2x1600@139008", "1x2048@32768", "742:158336"])
def test_an_mi_call_is_the_kernel_on_the_engine_append(case, armed_mi, monkeypatch):
    """A call MI takes runs the engine's own preprocess (the append equals the built-in's), then the vendored kernel on
    that preprocess's e4m3 queries and scale words, bitwise the kernel called directly on those operands with a fresh
    plan; its error vs an fp64 softmax of the BF16 queries is at most 1.005 x the built-in's (the census's line 2)."""
    attention, num_layers, ctx = armed_mi
    seen = []
    preprocess = mi_lever.engine_context_preprocess

    def spy(lib, params):
        prepared = preprocess(lib, params)
        seen.append((prepared.bmm1_scale.clone(), prepared.bmm2_scale.clone(), prepared.block_tables.clone(), prepared.kv_pool,
                     prepared.q.clone()))
        return prepared

    monkeypatch.setattr(mi_lever, "engine_context_preprocess", spy)
    news, kv = lengths(case)
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()) + 3)
    try:
        assert isinstance(ctx.choose(attention, step.qkv, step.md, None), mi_lever.BoundMi)
        step.poison_chunk()
        theirs = builtin(attention, step.qkv, step.md).clone()
        theirs_pool = step.buffer().view(torch.uint8).clone()
        step.poison_chunk()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert len(seen) == 1, "the call did not run MI"
        assert torch.equal(step.buffer().view(torch.uint8), theirs_pool), "the append differs"
        assert torch.isfinite(ours).all()
        bmm1, bmm2, table, pool, q8 = seen[0]
        device = q8.device
        plan = mi_plan.plan_context_fmha(news, kv, num_ctas=ctx.mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS, device=device)
        cu_q = torch.tensor([0] + list(np.cumsum(news)), dtype=torch.int32, device=device)
        direct = torch.full((sum(news), HEADS, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        mi_plan.paged_context_fmha_multi_instance(q8.contiguous(), pool, table.contiguous(), cu_q,
                                                  torch.tensor(kv, dtype=torch.int32, device=device), plan, bmm1.reshape(-1)[1:2],
                                                  bmm2.reshape(-1)[0:1], direct, ctx.mi.workspace)
        assert torch.equal(bits(direct.reshape(-1, HEADS * HEAD_DIM)), bits(ours.reshape(-1, HEADS * HEAD_DIM)))
        ref = step.true_reference(attention.attn.q_scaling)
        e_ours, e_theirs = rel(ours, ref), rel(theirs, ref)
        print(f"{case}: rel-L2 vs fp64: MI {e_ours:.5f}, built-in {e_theirs:.5f} ({e_ours / e_theirs:.4f} x)")
        assert e_ours <= 1.005 * e_theirs, (e_ours, e_theirs)
    finally:
        step.close()


def test_mi_device_copies_survive_cache_eviction_and_pinned_reuse_on_a_delayed_stream(armed_mi):
    """The plan buffer and the call's cu_q / kv_lens reach the device by non_blocking copies from pinned host blocks that
    torch frees right after the copy is queued; torch's caching host allocator records an event on the copy's stream and
    hands a block out again only after it (Copy.cu's CachingHostAllocator record_event). Here 12 distinct in-domain
    tuples are decided (8-entry cache: 4 evictions) while the current stream is held by a ~1 s sleep, so every copy is still
    pending when the next tuple's pinned blocks are allocated; after the stream runs, every bound's device lengths and
    plan table equal what was planned."""
    _, _, ctx = armed_mi
    mi = ctx.mi
    side = torch.cuda.Stream()
    cases = [((1024 + 32 * i, 2048), (1024 + 32 * i + 4096, 2048 + 8192 * i)) for i in range(12)]
    # the same sequence once on a fresh kernel, unhurried: the host allocator then holds freed pinned blocks of these sizes
    # (a new cudaHostAlloc below could wait for the device), and the timed pass reuses them
    warm = mi_lever.MiKernel(mi.sms, mi.sm, mi.device)
    for q, kv in cases:
        warm.decide(q, kv, sum(q), lambda: 1e12)
    torch.cuda.synchronize()
    del warm
    with torch.cuda.stream(side):
        torch.cuda._sleep(2_000_000_000)
        bounds = [mi.decide(q, kv, sum(q), lambda: 1e12) for q, kv in cases]
        assert not side.query(), "the stream finished before the copies were queued: the test proves nothing"
    side.synchronize()
    assert all(b is not None for b in bounds)
    assert len(mi._cache) == mi_lever.CACHE_ENTRIES
    for (q, kv), bound in zip(cases, bounds):
        assert bound.cu_q.cpu().tolist() == [0, q[0], q[0] + q[1]]
        assert bound.kv_lens.cpu().tolist() == list(kv)
        fresh = mi_plan.plan_context_fmha(q, kv, num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS,
                                          device=torch.device("cpu"))
        assert torch.equal(bound.plan.units.cpu(), fresh.units) and torch.equal(bound.plan.cta_off.cpu(), fresh.cta_off)
        if fresh.merge_meta is not None:
            assert torch.equal(bound.plan.merge_meta.cpu(), fresh.merge_meta)
            assert torch.equal(bound.plan.merge_slots.cpu(), fresh.merge_slots)


def test_mi_warm_up_split_call_plans_pieces_where_the_served_first_split_did():
    """The served failure mode, on the planner alone (no GPU): the warm-up call (64 @ 128) and a fresh chunk (8,192 @ 8,192)
    plan by LPT (no pieces, the merge kernel is not launched), the first prefixed chunk (8,192 @ 16,384) plans stream-K
    pieces (the merge kernel's first launch: bisect arms 1782078 / 1782082 lost every ctx rank there); the first entry of
    ``MERGE_WARM_UP_CALLS`` plans pieces on the served grid (152 CTAs), and some listed call does on every grid of 62..256
    CTAs (``warm_up`` takes the first that does)."""
    cpu = torch.device("cpu")

    def slots(q, kv, ctas=152):
        plan = mi_plan.plan_context_fmha([q], [kv], num_ctas=ctas, num_heads=HEADS, num_kv_heads=KV_HEADS, device=cpu)
        assert (plan.num_slots > 0) == (plan.merge_meta is not None)
        return plan.num_slots

    assert slots(64, 128) == 0 and slots(8192, 8192) == 0
    assert slots(8192, 16384) > 0
    tokens, kv = mi_lever.MERGE_WARM_UP_CALLS[0]
    assert slots(tokens, kv) > 0, "the first warm-up split call plans no pieces on the served grid"
    missing = [ctas for ctas in range(62, 257) if not any(slots(t, k, ctas) > 0 for t, k in mi_lever.MERGE_WARM_UP_CALLS)]
    assert not missing, f"no listed warm-up call splits on {missing} CTAs"


def test_mi_warm_up_compiles_and_runs_the_merge_kernel(armed_mi):
    """``warm_up`` (run by the fixture, as by ``install``) ran a split call: the merge kernel is compiled and the kernel
    records the call's pieces (the installer line prints them)."""
    _, _, ctx = armed_mi
    assert ctx.mi.merge_warmed > 0
    assert mi_plan._MERGE_KERNEL is not None


def _triton_cache_entries(fn):
    """Compiled specializations of a Triton JITFunction on every device (Triton >= 3.3 ``device_caches``: device ->
    (kernel cache, ...); older ``cache``: device -> dict), or None where neither layout is present."""
    caches = getattr(fn, "device_caches", None)
    if isinstance(caches, dict):
        return sum(len(c[0]) if isinstance(c, tuple) else len(c) for c in caches.values())
    caches = getattr(fn, "cache", None)
    if isinstance(caches, dict):
        return sum(len(c) for c in caches.values())
    return None


def test_mi_served_first_split_compiles_no_merge_variant_after_warm_up(armed_mi, monkeypatch):
    """The bisect arms' first split call (8,192 new tokens on 16,384 keys: 248 stream-K pieces), on a served-like output
    (``rows.view`` of a fresh [tokens, 128 x 64] buffer), launches the merge kernel without a new Triton specialization:
    the guard's key is the warm-up's, no compile is counted after the warm-up, and Triton's own cache of the merge kernel
    does not grow (where its layout is readable). A byte-offset output view is a different key and is caught."""
    _, _, ctx = armed_mi
    mi = ctx.mi
    assert mi_plan._MERGE_WARM and mi.merge_warmed > 0
    keys, after = set(mi_plan._MERGE_KEYS), mi_plan.MERGE_COMPILES_AFTER_WARM
    entries = _triton_cache_entries(mi_plan._MERGE_KERNEL)
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, kv = 8192, 16384
    pages = kv // PAGE
    q = torch.zeros(tokens, HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.zeros(2 * pages, KV_HEADS, PAGE, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    blocks = torch.arange(2 * pages, dtype=torch.int32, device=device)
    table = torch.stack([blocks[0::2], blocks[1::2]]).unsqueeze(0).contiguous()
    plan = mi_plan.plan_context_fmha([tokens], [kv], num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS, device=device)
    assert plan.num_slots > 0, "the served first split shape no longer splits: the test proves nothing"
    cu_q = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    rows = torch.full((tokens, HEADS * HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    words = torch.tensor([0.125, 0.125 * 1.4426950408889634], dtype=torch.float32, device=device)
    mi_plan.paged_context_fmha_multi_instance(q, pool, table, cu_q, torch.tensor([kv], dtype=torch.int32, device=device), plan,
                                              words[1:2], torch.ones(1, dtype=torch.float32, device=device),
                                              rows.view(tokens, HEADS, HEAD_DIM), mi.workspace)
    torch.cuda.synchronize()
    assert torch.isfinite(rows).all()
    assert mi_plan._MERGE_KEYS == keys and mi_plan.MERGE_COMPILES_AFTER_WARM == after
    if entries is not None:
        assert _triton_cache_entries(mi_plan._MERGE_KERNEL) == entries
    # a byte-offset output view (2 bytes off the 16-byte grid) is another specialization: one WARNING, one count
    monkeypatch.setattr(mi_plan, "_MERGE_KEYS", set(keys))
    monkeypatch.setattr(mi_plan, "MERGE_COMPILES_AFTER_WARM", after)
    odd = torch.empty(tokens * HEADS * HEAD_DIM + 1, dtype=torch.bfloat16, device=device)[1:].view(tokens, HEADS, HEAD_DIM)
    key = mi_plan.merge_key(odd, mi.workspace.part_o, mi.workspace.part_ml, plan, cu_q, HEADS)
    assert key not in keys
    mi_plan.note_merge_key(key)
    mi_plan.note_merge_key(key)
    assert mi_plan.MERGE_COMPILES_AFTER_WARM == after + 1


@pytest.mark.parametrize("tokens,kv", [(64, 128), (128, 4096)], ids=["merge-free", "stream-K + merge"])
def test_mi_p_scale_is_pareto7s_and_saturating_rows_stay_finite(armed_mi, tokens, kv):
    """MI's P scale is pareto7's (2^log2(448): P <= 448, main 11-14). With all scores equal every P is 2^log2(448), the
    E4M3 maximum (satfinite), on every key of every row: the output must be finite and equal the mean of the visible V
    rows (the prescale cancels against the row sum; P is exact at 448), on the merge-free path and through the stream-K
    pieces and their merge."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mi_fmha import (  # noqa: E501
        cute_kernel as mi_cute,
    )

    assert mi_cute.P_PRESCALE_LOG2 == pytest.approx(math.log2(448.0), abs=1e-12)
    _, _, ctx = armed_mi
    mi = ctx.mi
    device = torch.device("cuda", torch.cuda.current_device())
    pages = -(-kv // PAGE)
    g = torch.Generator(device="cuda").manual_seed(tokens + kv)
    q = torch.zeros(tokens, HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.randn(2 * pages, KV_HEADS, PAGE, HEAD_DIM, device=device, generator=g).to(torch.float8_e4m3fn)
    blocks = torch.arange(2 * pages, dtype=torch.int32, device=device)
    table = torch.stack([blocks[0::2], blocks[1::2]]).unsqueeze(0).contiguous()
    plan = mi_plan.plan_context_fmha([tokens], [kv], num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS, device=device)
    assert (plan.num_slots > 0) == (kv == 4096)
    out = torch.full((tokens, HEADS, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    words = torch.tensor([0.125, 0.125 * 1.4426950408889634], dtype=torch.float32, device=device)
    mi_plan.paged_context_fmha_multi_instance(q, pool, table, torch.tensor([0, tokens], dtype=torch.int32, device=device),
                                              torch.tensor([kv], dtype=torch.int32, device=device), plan, words[1:2],
                                              torch.ones(1, dtype=torch.float32, device=device), out, mi.workspace)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    v = pool[1::2].float().permute(1, 0, 2, 3).reshape(KV_HEADS, pages * PAGE, HEAD_DIM)[:, :kv]   # [kv head, key, d]
    csum = torch.cumsum(v, dim=1)
    vis = torch.arange(kv - tokens, kv, device=device)                                            # row t sees keys [0, kv - tokens + t]
    ref = (csum[:, vis] / (vis + 1).float()[None, :, None]).permute(1, 0, 2)                      # [token, kv head, d]
    ref = ref.repeat_interleave(HEADS // KV_HEADS, dim=1)
    err = (out.float() - ref).abs().max().item()
    assert err <= 1e-2, err


def test_mi_kernel_built_under_the_engines_meta_init_has_a_device_workspace_and_splits():
    """The served construction: the engine builds the model (and ``install`` its MiKernel) under ``MetaInitMode``, which
    turns ``torch.empty`` into meta tensors with a null data pointer. The kernel's stream-K pieces and the merge write the
    partial-result workspace through raw pointers: reserved under the mode it was null, and the first call with pieces hit
    an illegal address (11-12 bisect arms at their first served split; r25c A1c 1840982 at the split warm-up on all 16 ctx
    ranks). The workspace must be device memory BEFORE any launch (checked first, so a regression fails here instead of
    poisoning the CUDA context); then the warm-up's split call runs and the mode stays in force for the construction."""
    if SM not in mi_lever.SERVED_SMS:
        pytest.skip(f"context_mi_fmha is built and certified for sm{mi_lever.SERVED_SMS}")
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    device = torch.device("cuda", torch.cuda.current_device())
    with MetaInitMode():
        assert torch.empty(1, device="cuda").is_meta
        kernel = mi_lever.MiKernel(torch.cuda.get_device_properties(device).multi_processor_count, SM, device)
        for t in (kernel.workspace.part_o, kernel.workspace.part_ml):
            assert not t.is_meta and t.device.type == "cuda" and t.data_ptr() != 0, "the workspace is a meta tensor"
        mi_lever.warm_up(kernel)
        assert torch.empty(1, device="cuda").is_meta
    torch.cuda.synchronize()
    assert kernel.merge_warmed > 0


def test_mi_warm_up_refuses_a_grid_where_no_listed_call_splits(monkeypatch):
    """With no listed split call that plans pieces, ``warm_up`` raises instead of leaving the merge kernel to compile in a
    served step."""
    if SM not in mi_lever.SERVED_SMS:
        pytest.skip(f"context_mi_fmha is built and certified for sm{mi_lever.SERVED_SMS}")
    monkeypatch.setattr(mi_lever, "MERGE_WARM_UP_CALLS", ((64, 128),))
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = mi_lever.MiKernel(torch.cuda.get_device_properties(device).multi_processor_count, SM, device)
    with pytest.raises(RuntimeError, match="the merge kernel would first compile inside a served step"):
        mi_lever.warm_up(kernel)
    assert kernel.merge_warmed == 0


def test_the_engagement_line_reports_the_mi_share():
    tally = fuse_route.Engagement(every=1 << 30)
    for choice, tokens in (("mi", 6000), ("fuse", 3000), ("builtin", 1000), ("mi", 2000)):
        tally.note(choice, tokens)
    assert tally.describe().endswith("; FUSE-routed share 25.0% of steps, 25.0% of tokens; MI-routed share 50.0% of steps, "
                                     "66.7% of tokens"), tally.describe()


# ctx_head_split + context_mi_fmha (both ctx levers on): a split owner's call and the helpers' shares stay on FUSE, every
# other call may run MI; the sink prices an MI call against MI; every rank derives the same plan.


@pytest.mark.parametrize("case", ["2x1600@139008", "1x8192@0"])
def test_a_split_owner_call_stays_on_fuse_and_other_calls_run_mi(case, armed_mi, monkeypatch):
    """With both levers: unsplit, the call runs MI; as this rank's split owner call it runs FUSE (decided where FUSE's model
    takes it, 2 x 1,600 @ 139,008; forced where it declines, the fresh 1 x 8,192, counted), bitwise the FUSE op on the
    preprocess's operands, and MI's preprocess is never reached; afterwards the unsplit call is MI's again."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split import (  # noqa: E501
        runtime as hs_runtime,
    )

    attention, num_layers, ctx = armed_mi
    news, kv = lengths(case)
    fuse_seen, mi_seen = [], []
    fuse_pre, mi_pre = fuse_kernel.engine_context_preprocess, mi_lever.engine_context_preprocess

    def fuse_spy(lib, params):
        prepared = fuse_pre(lib, params)
        fuse_seen.append((prepared.bmm1_scale.clone(), prepared.bmm2_scale.clone(), prepared.block_tables.clone(),
                          prepared.kv_pool, prepared.q.clone()))
        return prepared

    def mi_spy(lib, params):
        mi_seen.append(1)
        return mi_pre(lib, params)

    monkeypatch.setattr(fuse_kernel, "engine_context_preprocess", fuse_spy)
    monkeypatch.setattr(mi_lever, "engine_context_preprocess", mi_spy)
    step = Step(attention, num_layers, case, zlib.crc32(case.encode()) + 5)
    try:
        monkeypatch.setattr(hs_runtime, "ACTIVE", None)
        assert isinstance(ctx.choose(attention, step.qkv, step.md, None), mi_lever.BoundMi)
        owner = _SplitOwner()
        monkeypatch.setattr(hs_runtime, "ACTIVE", owner)
        assert fuse_route.split_owner_call()
        chosen = ctx.choose(attention, step.qkv, step.md, None)
        assert isinstance(chosen, fuse_kernel.BoundFuse)
        forced = not fuse_route.prefers_fuse(news, kv, ctx.fuse.sms, ctx.fuse.mma_k, ctx.fuse.sm)
        assert owner.counters["forced_fuse"] == int(forced)
        step.poison_chunk()
        ours = dep8(attention, step.qkv, step.md).clone()
        assert len(fuse_seen) == 1 and not mi_seen
        bmm1, bmm2, table, pool, q8 = fuse_seen[0]
        reqs, units = tables(news, kv)
        direct = torch.full_like(ours.reshape(-1, HEADS * HEAD_DIM), float("nan"))
        context_fuse_fmha(q8.contiguous(), pool, table.contiguous(), reqs.cuda(), units.cuda(), bmm1, bmm2, direct,
                          ctx.fuse.mma_k)
        assert torch.equal(bits(direct), bits(ours.reshape(direct.shape))), "the owner call is not the FUSE op"
        monkeypatch.setattr(hs_runtime, "ACTIVE", None)
        assert not fuse_route.split_owner_call()
        step.poison_chunk()
        dep8(attention, step.qkv, step.md)
        assert len(mi_seen) == 1 and len(fuse_seen) == 1
    finally:
        step.close()


def test_helper_shares_never_reach_the_route():
    """A helper runs its received shares with the runtime's FUSE op directly, after the layer's own (routed) attention:
    whatever the route chose for the helper's own call, the shares are FUSE's."""
    import inspect

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split import (  # noqa: E501
        runtime as hs_runtime,
    )

    source = inspect.getsource(hs_runtime.HeadSplitRuntime.helper_run)
    assert "self.fuse_op(" in source and "_d8_ctx_fmha" not in source and "choose(" not in source


def test_the_sink_prices_an_mi_call_against_mi_and_every_rank_derives_the_same_plan(armed_mi):
    """``head_split.call_fuse_ratio``: a call MI takes unsplit is FUSE's term over MI's (> 1: a split owner gives up MI),
    any other call the route's FUSE ratio, and without MI the route's ratio everywhere. Rows from 8 ranks' sinks with the
    MI-aware ratio give one plan (the same digest from every rank's build), and the sink accepts it."""
    import random

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        head_split as hs,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.head_split import (  # noqa: E501
        sink as hs_sink,
    )
    from tensorrt_llm._torch.pyexecutor.head_split_plan import build_plan, rank_row

    _, _, ctx = armed_mi
    f = ctx.fuse
    for case in ["2x1600@139008", "1x8192@131072"]:
        q, kv = (tuple(x) for x in lengths(case))
        bound = ctx.mi.decide(q, kv, sum(q), lambda: fuse_route.served_us(q, kv, f.sms, f.mma_k, f.sm))
        assert bound is not None
        ratio = hs.call_fuse_ratio(ctx, q, kv)
        assert ratio == fuse_route.fuse_us(q, kv, f.sms, f.mma_k, f.sm) / mi_lever.mi_us(bound.plan, ctx.mi.sm) and ratio > 1.0
    q, kv = (tuple(x) for x in lengths("5x16@139008"))
    assert hs.call_fuse_ratio(ctx, q, kv) == fuse_route.fuse_ratio(q, kv, f.sms, f.mma_k, f.sm)
    rng = random.Random(7)
    for trial in range(4):
        rows = []
        for r in range(8):
            d, n = rng.choice([(0, 0), (rng.randrange(0, 300_000), rng.choice([512, 2048, 4096, 8000]))])
            reqs = [] if n == 0 else [SimpleNamespace(py_request_id=500 + r, context_current_position=d,
                                                      context_chunk_size=n, is_dummy=False)]
            sink = hs_sink.HeadSplitSink(r, 8, lambda a, b: True, fuse_ratio=lambda a, b: hs.call_fuse_ratio(ctx, a, b))
            rows.append(rank_row(reqs, sink, True))
        plans = [build_plan(10 + trial, rows, hs_sink.HeadSplitSink(r, 8, lambda a, b: True)) for r in range(8)]
        digests = {None if p is None else p.digest for p in plans}
        assert len(digests) == 1, digests
        if plans[0] is not None:
            receiver = hs_sink.HeadSplitSink(0, 8, lambda a, b: True)
            receiver.set_plan(plans[0])
            assert not receiver.refusals, receiver.refusals


def test_the_choice_stamps_read_their_env_and_are_off_by_default(monkeypatch):
    monkeypatch.delenv(fuse_route.STAMPS_ENV, raising=False)
    assert fuse_route.ChoiceStamps().limit == 0 and fuse_route.ChoiceStamps().begin() is None
    monkeypatch.setenv(fuse_route.STAMPS_ENV, "200")
    assert fuse_route.ChoiceStamps().limit == 200
    monkeypatch.setenv(fuse_route.STAMPS_ENV, "x")
    assert fuse_route.ChoiceStamps().limit == 0


def test_the_choice_stamps_time_the_gap_and_report_owner_calls_apart():
    """Three stamped choices around a host wait while the GPU is idle (the gap the stamps exist to see), owner / other;
    the fourth begin is refused; once read, the final line splits owner calls from the others and names the kernels."""
    import time

    stamps = fuse_route.ChoiceStamps(limit=3)
    for owner, wait in ((True, 0.002), (False, 0.0), (True, 0.002)):
        torch.cuda.synchronize()
        start = stamps.begin()
        time.sleep(wait)                     # the host "choosing" while nothing is queued: the GPU idles
        stamps.end(start, owner, 1024, "mi_owner" if owner else "mi")
    assert stamps.begin() is None and stamps.taken == 3
    torch.cuda.synchronize()
    stamps.drain()                           # the last end() may already have read every pair and logged the final line
    line = stamps.describe()
    assert stamps.final and "3/3 stamped, final" in line and "split owner calls: 2 calls" in line
    assert "other calls: 1 calls" in line and stamps.kernels == {"owner mi_owner": 2, "mi": 1}
    assert min(stamps.gaps["owner"]) >= 1500 and stamps.drain() is None   # >= 1.5 ms of a 2 ms host wait; logged once



def test_the_choice_stamps_record_nothing_inside_a_graph_capture(monkeypatch):
    """Stamps on, an eligible reporter-layer call made while the stream captures a CUDA graph (the route's own
    eligibility refuses that already; the bracket is forced past it here): no event is recorded or read, the choice is
    the unbracketed one, and the captured graph replays."""
    attention, _ = global_layer()
    ctx = attention._d8_ctx_fmha
    stamps = fuse_route.ChoiceStamps(limit=4)
    monkeypatch.setattr(fuse_route, "STAMPS", stamps)
    monkeypatch.setattr(ctx, "reporter", True)
    monkeypatch.setattr(ctx, "eligible", lambda *a: True)
    sentinel = SimpleNamespace(name="sentinel")
    monkeypatch.setattr(ctx, "_choose_eligible", lambda *a: sentinel)
    x = torch.zeros(16, device="cuda")
    g = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        with torch.cuda.graph(g, stream=side):
            x.add_(1)
            chosen = ctx.choose(attention, None, SimpleNamespace(num_tokens=64), None)
    torch.cuda.current_stream().wait_stream(side)
    g.replay()
    torch.cuda.synchronize()
    assert chosen is sentinel and stamps.taken == 0 and not stamps.pending and float(x[0]) == 1.0
    assert ctx.choose(attention, None, SimpleNamespace(num_tokens=64), None) is sentinel and stamps.taken == 1

@pytest.mark.parametrize("case", ["2x256@512", "1x1024@0"])
def test_the_choice_stamps_are_decision_neutral_on_the_real_route(case, monkeypatch):
    """The real route, reporter layer, stamps on: the same choice and bitwise the same output as with them off, one
    stamped call."""
    attention, num_layers = global_layer()
    ctx = attention._d8_ctx_fmha
    outs = {}
    for limit in (0, 4):
        stamps = fuse_route.ChoiceStamps(limit=limit)
        monkeypatch.setattr(fuse_route, "STAMPS", stamps)
        monkeypatch.setattr(ctx, "reporter", True)
        step = Step(attention, num_layers, case, zlib.crc32(case.encode()))
        try:
            chosen = ctx.choose(attention, step.qkv, step.md, None)
            outs[limit] = (chosen, bits(dep8(attention, step.qkv, step.md)).clone(), stamps.taken)
        finally:
            step.close()
    assert outs[0][0] is outs[4][0] or type(outs[0][0]) is type(outs[4][0])
    assert torch.equal(outs[0][1], outs[4][1])
    assert outs[0][2] == 0 and outs[4][2] >= 1

# --------------------------------------------------------------------------
# r25c A2: the served-operand capture of the context route (kernels/context_gen_fmha/capture.py; off by default)
# --------------------------------------------------------------------------


def test_attn_capture_is_off_by_default_and_parses_its_spec(tmp_path, monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
        capture as cap,
    )

    monkeypatch.delenv(cap.ENV, raising=False)
    assert cap.from_env() is None
    c = cap.AttnCapture(f"{tmp_path}:ranks=0,4:layers=1,61:max=10:every=3:cap_gib=0.5")
    assert (c.ranks, c.layers, c.max, c.every, c.per_bucket) == ({0, 4}, {1, 61}, 10, 3, 2)
    assert [cap.AttnCapture.bucket(x) for x in (1, 65536, 200000, 300000, 900000)] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        cap.AttnCapture(f"{tmp_path}:rank=0")


def test_attn_capture_writes_every_operand_a_kernel_reads(tmp_path, monkeypatch):
    """A capture holds the call's e4m3 queries, scale words, lengths and, per request, its K and V pages in order: the
    pages read back equal the pool's pages the block table names; layers / ranks outside the spec and the per-bucket quota
    are skipped."""
    from types import SimpleNamespace as NS

    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
        capture as cap,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device="cuda").manual_seed(5)
    q_lens, kv_lens = [64, 33], [4096, 1000]
    pages = [-(-k // PAGE) for k in kv_lens]
    nsub = 2 * sum(pages) + 8
    pool = torch.randn(nsub, KV_HEADS, PAGE, HEAD_DIM, device=device, generator=g).to(torch.float8_e4m3fn)
    perm = torch.randperm(nsub, device=device, generator=g).to(torch.int32)
    table = torch.zeros(2, 2, max(pages), dtype=torch.int32, device=device)
    off = 0
    for r, n in enumerate(pages):
        table[r, 0, :n] = perm[off:off + n]; off += n
        table[r, 1, :n] = perm[off:off + n]; off += n
    cu = lambda xs: torch.tensor([0] + list(np.cumsum(xs)), dtype=torch.int32, device=device)
    base = NS(q=torch.randn(sum(q_lens), HEADS, HEAD_DIM, device=device, generator=g).to(torch.float8_e4m3fn), kv_pool=pool,
              block_tables=table, cu_q_seqlens=cu(q_lens), cu_kv_seqlens=cu(kv_lens),
              bmm1_scale=torch.tensor([0.1, 0.2], device=device), bmm2_scale=torch.tensor([1.5], device=device))
    c = cap.AttnCapture(f"{tmp_path}:ranks={cap._rank()}:layers=29:max=5")
    assert c.maybe(1, base) is None                                  # layer outside the spec
    path = c.maybe(29, base)
    assert path is not None and c.maybe(29, base) is None             # bucket 0's quota (1 of max 5) is used
    d = torch.load(path, weights_only=False)   # our own file (float8 tensors + lists)
    assert (d["layer"], d["q_lens"], d["kv_lens"]) == (29, q_lens, kv_lens)
    assert torch.equal(d["q"].view(torch.uint8), base.q.cpu().view(torch.uint8))
    assert torch.equal(d["bmm1"], base.bmm1_scale.cpu()) and torch.equal(d["bmm2"], base.bmm2_scale.cpu())
    for r, n in enumerate(pages):
        for row, key in ((0, "k_pages"), (1, "v_pages")):
            want = pool.index_select(0, table[r, row, :n].long()).cpu()
            assert torch.equal(d[key][r].view(torch.uint8), want.view(torch.uint8))


# --------------------------------------------------------------------------
# A+ (ctx lever mi_head_split, r25c): MI on A' v1's owner kept-head call and helper 2-KV-head share.
# Bitwise scope. MI cuts the call's work stream-K over its WHOLE item list, so a plan (and the merge rounding of its cut
# items) depends on every item in the call. Where the item list is identical the result is bitwise: a single-request
# owner call's kept-head plan has exactly the items of the compact k = K call (the same (block, head group) items, the
# same order), and a helper share is exactly a k = 2 call -- those are tested bitwise for every K in the served set. A
# multi-request owner call mixes the split request's kept heads with the other requests' 16 heads: no unsplit or compact
# MI call has that item list, so its cuts differ from any reference call BY CONSTRUCTION. There the test is plan identity
# (bitwise to MI on an independently built kept-head plan), a per-row fp64 judge within MI's class, and determinism.
# --------------------------------------------------------------------------


def _aplus_operands(q_lens, kv_lens, seed):
    """e4m3 q [T, 128, 64], pool [blocks, 16, 32, 64] (each request's K pages then V pages), table [B, 2, pages], cu_q,
    kv_lens, the scale words: synthetic but every byte a kernel reads."""
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [-(-k // PAGE) for k in kv_lens]
    pool = (torch.randn(2 * sum(pages), KV_HEADS, PAGE, HEAD_DIM, device=device, generator=g) * 1.5).to(torch.float8_e4m3fn)
    table = torch.zeros(len(pages), 2, max(pages), dtype=torch.int32, device=device)
    off = 0
    for r, n in enumerate(pages):
        table[r, 0, :n] = torch.arange(off, off + n, device=device); off += n
        table[r, 1, :n] = torch.arange(off, off + n, device=device); off += n
    q = (torch.randn(sum(q_lens), HEADS, HEAD_DIM, device=device, generator=g) * 2).to(torch.float8_e4m3fn)
    cu_q = torch.tensor([0] + list(np.cumsum(q_lens)), dtype=torch.int32, device=device)
    kv = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    words = torch.tensor([0.125, 0.125 * 1.4426950408889634, 1.0], dtype=torch.float32, device=device)
    return q, pool, table, cu_q, kv, words


def _mi_run(mi, q, pool, table, cu_q, kv, plan, words):
    out = torch.full((q.shape[0], q.shape[1], HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=q.device)
    mi_plan.paged_context_fmha_multi_instance(q, pool, table, cu_q, kv, plan, words[1:2], words[2:3], out, mi.workspace)
    torch.cuda.synchronize()
    return out


def test_aplus_single_request_kept_plan_is_the_compact_calls_plan():
    """Planner (CPU): one request's kept-head plan (head groups 0 .. 2K - 1 of the 16-head call) has the compact k = K
    call's units, CTA offsets and merge tables, for every served K."""
    cpu = torch.device("cpu")
    for K in mi_lever.OWNER_KEPT:
        for q, kv in ((512, 8192), (2048, 300000), (96, 4096)):
            kept = mi_plan.plan_context_fmha([q], [kv], num_ctas=152, num_heads=HEADS, num_kv_heads=KV_HEADS, device=cpu,
                                             kept_groups=[2 * K])
            comp = mi_plan.plan_context_fmha([q], [kv], num_ctas=152, num_heads=8 * K, num_kv_heads=K, device=cpu)
            assert torch.equal(kept.units, comp.units) and torch.equal(kept.cta_off, comp.cta_off), (K, q, kv)
            assert (kept.merge_meta is None) == (comp.merge_meta is None)
            if kept.merge_meta is not None:
                assert torch.equal(kept.merge_meta, comp.merge_meta) and torch.equal(kept.merge_slots, comp.merge_slots)


def test_aplus_owner_single_request_kept_plan_is_bitwise_the_compact_call(armed_mi):
    """GPU: MI on the full 16-head pool with the kept-head plan equals, bit for bit on the kept heads, MI on the compact
    k = K operands (the leading K KV heads and their 8K query heads), for every served K."""
    _, _, ctx = armed_mi
    mi = ctx.mi
    q_lens, kv_lens = [512], [8192]
    q, pool, table, cu_q, kv, words = _aplus_operands(q_lens, kv_lens, 31)
    for K in mi_lever.OWNER_KEPT:
        kept = mi_plan.plan_context_fmha(q_lens, kv_lens, num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS,
                                         device=q.device, kept_groups=[2 * K])
        full_out = _mi_run(mi, q, pool, table, cu_q, kv, kept, words)
        comp = mi_plan.plan_context_fmha(q_lens, kv_lens, num_ctas=mi.sms, num_heads=8 * K, num_kv_heads=K, device=q.device)
        comp_out = _mi_run(mi, q[:, :8 * K].contiguous(), pool[:, :K].contiguous(), table, cu_q, kv, comp, words)
        assert torch.equal(full_out[:, :8 * K].contiguous().view(torch.int16), comp_out.view(torch.int16)), K


def test_aplus_owner_multi_request_kept_plan_identity_accuracy_and_determinism(armed_mi):
    """GPU, a two-request owner call (request 0 split, K = 6 kept; request 1 whole): (a) bitwise MI on an independently
    built kept-head plan (plan identity); (b) a per-row fp64 judge of every computed row: the kept plan's error is MI's
    unsplit plan's on the same rows (pooled rel-L2 within 5 %, p99 within 10 %: a guard band for a gross fault -- a wrong
    head, a lost piece, a mis-merged row gives O(1) errors; the class itself is A2's census per form); (c) three runs
    bitwise."""
    _, _, ctx = armed_mi
    mi = ctx.mi
    q_lens, kv_lens, K = [256, 128], [4096, 2048], 6
    q, pool, table, cu_q, kv, words = _aplus_operands(q_lens, kv_lens, 37)
    groups = [2 * K, HEADS // mi_plan.NUM_INST]
    p1 = mi_plan.plan_context_fmha(q_lens, kv_lens, num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS, device=q.device,
                                   kept_groups=groups)
    p2 = mi_plan.plan_context_fmha(q_lens, kv_lens, num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS, device=q.device,
                                   kept_groups=groups)
    assert torch.equal(p1.units, p2.units) and torch.equal(p1.cta_off, p2.cta_off)
    o1, o2, o3 = (_mi_run(mi, q, pool, table, cu_q, kv, p, words) for p in (p1, p2, p1))
    assert torch.equal(o1.view(torch.int16), o2.view(torch.int16)) and torch.equal(o1.view(torch.int16), o3.view(torch.int16))
    full = mi_plan.plan_context_fmha(q_lens, kv_lens, num_ctas=mi.sms, num_heads=HEADS, num_kv_heads=KV_HEADS, device=q.device)
    of = _mi_run(mi, q, pool, table, cu_q, kv, full, words)
    # fp64 reference of the computed rows: request 0 heads 0 .. 8K - 1, request 1 every head (scores x c in log2 units)
    errs = {"kept": [], "full": []}
    s2 = float(words[2])
    for r, heads in ((0, 8 * K), (1, HEADS)):
        L, n, start = kv_lens[r], q_lens[r], int(cu_q[r])
        pages = -(-L // PAGE)
        toks = torch.arange(n, device=q.device)
        for h in range(heads // 8):
            k = pool[table[r, 0, :pages].long(), h].double().reshape(-1, HEAD_DIM)[:L]
            v = pool[table[r, 1, :pages].long(), h].double().reshape(-1, HEAD_DIM)[:L]
            qq = q[start + toks, 8 * h:8 * h + 8].double()
            sc = torch.einsum("tgd,ld->tgl", qq, k) * float(words[1]) * math.log(2.0)
            lim = L - n + toks
            sc = sc.masked_fill((torch.arange(L, device=q.device)[None, :] > lim[:, None])[:, None, :], float("-inf"))
            ref = torch.einsum("tgl,ld->tgd", torch.softmax(sc, -1), v) * s2
            for key, o in (("kept", o1), ("full", of)):
                x = o[start + toks, 8 * h:8 * h + 8].double()
                errs[key].append(((x - ref).norm(dim=-1) / ref.norm(dim=-1)).flatten())
    ek, ef = torch.cat(errs["kept"]), torch.cat(errs["full"])
    assert torch.isfinite(o1[:, :8 * K]).all()
    assert float(ek.norm()) <= 1.05 * float(ef.norm()), (float(ek.norm()), float(ef.norm()))
    assert float(torch.quantile(ek, 0.99)) <= 1.10 * float(torch.quantile(ef, 0.99))


def test_aplus_helper_share_on_the_receive_slot_is_bitwise_the_normal_call(armed_mi, monkeypatch):
    """GPU: ``run_helper`` on a share laid out as ``helper_run``'s receive slot (one byte buffer: the 2-KV-head pages, then
    the [n, 16, 64] queries, then the scale words) equals bit for bit MI on the same bytes laid out as a normal k = 2 call;
    a share below MIN_CHUNK or of another width is refused (nothing launched) and counted."""
    _, _, ctx = armed_mi
    mi = ctx.mi
    monkeypatch.setattr(mi, "aplus", True)
    n, d = 384, 8192
    q, pool, table, cu_q, kv, words = _aplus_operands([n], [n + d], 41)
    pages = -(-(n + d) // PAGE)
    kp, vp = pool[table[0, 0, :pages].long(), :2], pool[table[0, 1, :pages].long(), :2]
    share = torch.stack([kp, vp], dim=1).reshape(2 * pages, 2, PAGE, HEAD_DIM).contiguous()   # K even, V odd sub-pages
    qs = q[:, :16].contiguous()
    slot = torch.cat([share.view(torch.uint8).flatten(), qs.view(torch.uint8).flatten(), words.view(torch.uint8)])
    s_pool = slot[:share.numel()].view(torch.float8_e4m3fn).view(2 * pages, 2, PAGE, HEAD_DIM)
    s_q = slot[share.numel():share.numel() + qs.numel()].view(torch.float8_e4m3fn).view(n, 16, HEAD_DIM)
    s_w = slot[share.numel() + qs.numel():].view(torch.float32)
    out = torch.full((n, 1024), float("nan"), dtype=torch.bfloat16, device=q.device)
    assert mi_lever.run_helper(mi, s_q, s_pool, n, d, s_w, out)
    torch.cuda.synchronize()
    bt = torch.zeros(1, 2, pages, dtype=torch.int32, device=q.device)
    bt[0, 0] = torch.arange(0, 2 * pages, 2, device=q.device); bt[0, 1] = bt[0, 0] + 1
    plan = mi_plan.plan_context_fmha([n], [n + d], num_ctas=mi.sms, num_heads=16, num_kv_heads=2, device=q.device)
    ref = _mi_run(mi, qs, share, bt, torch.tensor([0, n], dtype=torch.int32, device=q.device),
                  torch.tensor([n + d], dtype=torch.int32, device=q.device), plan, words)
    assert torch.equal(out.view(n, 16, HEAD_DIM).view(torch.int16), ref.view(torch.int16))
    before = dict(mi.aplus_counts)
    assert not mi_lever.run_helper(mi, s_q[:16], s_pool, 16, d, s_w, out[:16])
    assert mi.aplus_counts["helper_fuse:chunk_below_min"] == before.get("helper_fuse:chunk_below_min", 0) + 1


def test_aplus_helper_form_built_under_meta_init_warms_with_no_served_merge_compile():
    """The served construction: MiKernel, its warm-up and the A+ helper warm-up under the engine's MetaInitMode keep a
    device workspace, compile the (16, 2) form and its merge, and count no merge compile after the warm-up."""
    if SM not in mi_lever.SERVED_SMS:
        pytest.skip(f"context_mi_fmha is built and certified for sm{mi_lever.SERVED_SMS}")
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    device = torch.device("cuda", torch.cuda.current_device())
    after = mi_plan.MERGE_COMPILES_AFTER_WARM
    with MetaInitMode():
        kernel = mi_lever.MiKernel(torch.cuda.get_device_properties(device).multi_processor_count, SM, device)
        assert not kernel.workspace.part_o.is_meta and kernel.workspace.part_o.data_ptr() != 0
        mi_lever.warm_up(kernel)
        info = mi_lever.warm_up_helper(kernel)
        assert torch.empty(1, device="cuda").is_meta
    torch.cuda.synchronize()
    assert info["pieces"] > 0 and info["compile_s"] >= 0
    assert mi_plan.MERGE_COMPILES_AFTER_WARM == after and mi_plan._MERGE_WARM
    assert kernel.aplus is False and not kernel.aplus_counts
