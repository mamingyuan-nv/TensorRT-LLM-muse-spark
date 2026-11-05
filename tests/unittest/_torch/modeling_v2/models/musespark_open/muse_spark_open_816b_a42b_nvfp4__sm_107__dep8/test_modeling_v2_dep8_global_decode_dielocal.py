# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path global_decode_dielocal on real built-in attention modules, one GPU.

* The installer wraps each global layer's split-KV path (installed first) in the die-local path, after
  building the JIT library and checking the loaded kernel is the measured build; without the split-KV
  path it refuses before any layer changes.
* Every call the die-local path does not take runs the split-KV path it holds: a manager without the
  co-located order, a batch outside ``ENGAGED_BATCHES``, a step that is not pure decode, and a 0-row
  step (no request) all reach the fallback with no die-local launch.
* An engaged call on a cached pool verdict launches both ops and reads no pool-mapping row (the
  per-call scan of S6a review finding 5 is gone).
* The boot verdict line, on real co-located KV cache managers (``kv_slot_colocate``'s class): the KV
  estimation's manager (``is_estimating_kv_cache``, 148,480 tokens as in the v2s1 boots) logs one INFO
  line ``not engaged on the profiling pool on this rank`` and allocates the workspace; a serving pool
  below 16 GiB logs the WARNING ``declined on this rank``; a 17 GiB co-located serving pool logs ``die
  tables valid on this rank`` (needs the rebuilt E1/E2 libraries; skipped otherwise). One line per
  manager and pool (the verdict is cached).
Its decode steps on a real co-located KV cache manager are the lab job's (against the split-KV path and
the attention study's kernel, one process); its kernels are the op test's.
"""

from __future__ import annotations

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
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_decode_dielocal import (  # noqa: E501
    decode as dielocal,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.global_decode_splitkv import (  # noqa: E501
    decode as splitkv,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    kv_slot_colocate,
)

assert torch.cuda.is_available(), "the dep8 die-local decode path needs a CUDA device"


def builtin_attention(rope: bool):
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
    return attention.cuda()


def stand_in_model(*attentions):
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=a) for a in attentions],
        model_config=SimpleNamespace(mapping=None),
    )


def test_the_installer_wraps_the_split_kv_path_of_the_global_layers():
    nope, rope = builtin_attention(False), builtin_attention(True)
    model = stand_in_model(rope, nope)
    plan = dispatch.plan_of("global_decode_dielocal")
    layers.install_global_decode_splitkv(model, plan)
    inner = nope._d8_decode
    described = layers.install_global_decode_dielocal(model, plan)
    assert "96 registers, 0 B local" in described
    assert isinstance(nope._d8_decode, dielocal.LayerDecodeDielocal)
    assert nope._d8_decode.fallback is inner and isinstance(inner, splitkv.LayerDecode)
    assert type(rope) is not d8_attention.Dep8Attention


def test_the_installer_refuses_without_the_split_kv_path():
    nope = builtin_attention(False)
    with pytest.raises(ValueError, match="without the split-KV path"):
        layers.install_global_decode_dielocal(stand_in_model(nope), dispatch.plan_of("global_decode_dielocal"))
    assert getattr(nope, "_d8_decode", None) is None


def test_the_engaged_batches():
    assert dielocal.ENGAGED_BATCHES == frozenset(range(16, 33))


class _Fallback:
    """A split-KV path stand-in that records the calls handed to it."""

    sm_scale = 0.125
    kv_scale = 1.0

    def __init__(self):
        self.calls = 0

    def forward(self, attention, q, md, output):
        self.calls += 1
        return "fallback"

    def _kv_view(self, attention, manager):  # pragma: no cover - reached only on a co-located manager
        raise AssertionError("the die-local path asked for a view it should not need")


class _Op:
    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1


def _metadata(num_seqs, num_contexts=0, manager=None, width=8):
    """A ``TrtllmAttentionMetadata`` stand-in: a subclass whose class attributes shadow the fields the
    decode paths read (the real class computes several of them as properties)."""
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    lens = torch.ones(32, dtype=torch.int32)
    fields = dict(
        num_seqs=num_seqs, num_contexts=num_contexts, num_tokens=num_seqs, kv_cache_manager=manager,
        kv_cache_block_offsets=torch.zeros(1, 32, 2, width, dtype=torch.int32), beam_width=1, is_cross=False,
        enable_helix=False, use_spec_decoding=False, kv_cache_params=SimpleNamespace(num_extra_kv_tokens=0),
        max_context_q_len_override=None, kv_lens_cuda=lens, kv_lens_cuda_runtime=lens, max_seq_len=147456,
    )
    stand_in = type("StandInMetadata", (TrtllmAttentionMetadata,), dict(fields))
    return object.__new__(stand_in)


@pytest.mark.parametrize(
    "batch, contexts, colocated",
    [(32, 0, False), (8, 0, True), (32, 1, True), (0, 0, True)],
    ids=["not-colocated", "batch-outside-the-band", "a-context-step", "zero-rows"],
)
def test_every_declined_call_runs_the_split_kv_path(batch, contexts, colocated):
    nope = builtin_attention(False)
    nope.create_weights()
    manager = SimpleNamespace(tokens_per_block=32)
    if colocated:
        manager.kv_colocated_pools = lambda: {0: 4}
    fallback, append, attn = _Fallback(), _Op(), _Op()
    path = dielocal.LayerDecodeDielocal(nope, fallback, append, attn, library=None)
    q = torch.zeros(max(batch, 1), (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
    out = path.forward(nope, q, _metadata(batch, contexts, manager), None)
    assert out == "fallback" and fallback.calls == 1
    assert append.calls == 0 and attn.calls == 0 and path.calls == 0


class _CachedManager:
    """A co-located manager stand-in (one pool, kv_offset 4) whose pool mapping must not be read."""

    tokens_per_block = 32

    def __init__(self):
        self.kv_cache_pool_pointers = torch.tensor([[1 << 40]], dtype=torch.int64)
        self.kv_offset = torch.tensor([4], dtype=torch.int32)
        self.max_attention_window_vec = [None] * 16

    @property
    def kv_cache_pool_mapping(self):
        raise AssertionError("the pool mapping was read although the pool's verdict is cached")

    def kv_colocated_pools(self):
        return {0: 4}

    def kv_layer_k_page_offset(self, local):
        return 9


class _ViewFallback(_Fallback):
    def _kv_view(self, attention, manager):
        return (5, 0, None, None, None)


def test_an_engaged_call_on_a_cached_verdict_reads_no_mapping_row():
    """S6a review finding 5: an eager call whose pool verdict is cached reaches both ops without scanning the
    manager's pool mapping (the scan cost about 60 us per layer call; it now runs only when the tables are learned)."""
    import weakref

    nope = builtin_attention(False)
    nope.create_weights()
    manager = _CachedManager()
    key = (id(manager), 0)
    verdict = SimpleNamespace(valid=True, tables="tables", reason="")
    with dielocal._LOCK:
        dielocal._POOLS[key] = (weakref.ref(manager), 1 << 40, verdict, "flat")
    try:
        fallback, append, attn = _ViewFallback(), _Op(), _Op()
        path = dielocal.LayerDecodeDielocal(nope, fallback, append, attn, library=None)
        q = torch.zeros(32, (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
        out = path.forward(nope, q, _metadata(32, 0, manager, width=4608), None)
        assert tuple(out.shape) == (32, 128 * 64) and path.last_decline == ""
        assert append.calls == 1 and attn.calls == 1 and fallback.calls == 0 and path.calls == 1
    finally:
        with dielocal._LOCK:
            dielocal._POOLS.pop(key, None)


# --------------------------------------------------------------------------
# The boot verdict line of each manager (real co-located managers)
# --------------------------------------------------------------------------

NUM_LAYERS = 62
GLOBAL_LAYERS = [i for i in range(NUM_LAYERS) if i % 4 == 1]
#: (max_tokens, is_estimating_kv_cache): the v2s1 boots' KV estimation built its manager from max_tokens 148,480
#: at 32 KiB per token (16 global layers), a 4.53 GiB pool [derived]; a 2 GiB serving pool; a 17 GiB serving pool.
VERDICT_CASES = {
    "estimation-148480-tokens": (148480, True),
    "serving-65536-tokens": (65536, False),
    "serving-557056-tokens-17GiB": (557056, False),
}


def _colocated_manager(max_tokens: int, estimating: bool):
    import tensorrt_llm
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    cls = kv_slot_colocate.KvSlotColocate()(KVCacheManagerV2, SimpleNamespace(enable_kv_pool_rebalance=False))
    cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType
    return cls(
        KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=False),
        cache_type.SELF,
        num_layers=len(GLOBAL_LAYERS),
        num_kv_heads=16,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=147456,
        max_batch_size=32,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.float8_e4m3fn),
        layer_mask=[i in GLOBAL_LAYERS for i in range(NUM_LAYERS)],
        is_estimating_kv_cache=estimating,
    )


class _Log:
    """The decode module's logger, recorded."""

    def __init__(self):
        self.lines = []

    def info(self, msg, *args, **kwargs):
        self.lines.append(("INFO", msg))

    def warning(self, msg, *args, **kwargs):
        self.lines.append(("WARNING", msg))

    info_once = info
    warning_once = warning


@pytest.mark.parametrize("case", list(VERDICT_CASES), ids=list(VERDICT_CASES))
def test_the_verdict_line_of_each_manager(case, monkeypatch):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention._dielocal import (  # noqa: E501
        library as libmod,
    )

    max_tokens, estimating = VERDICT_CASES[case]
    valid_case = case.endswith("17GiB")
    if valid_case and not kv_slot_colocate.engine_reads_k_page_offset():
        pytest.skip("the valid case needs a co-located pool: mount the rebuilt E1/E2 libraries")
    log = _Log()
    monkeypatch.setattr(dielocal, "logger", log)
    manager = _colocated_manager(max_tokens, estimating)
    pool = 0
    try:
        assert bool(manager.is_estimating_kv_cache) is estimating
        path = dielocal.LayerDecodeDielocal(None, SimpleNamespace(sm_scale=64**-0.5), None, None, libmod.library())
        verdict, flat = path._verdict(manager, pool, False)
        again, _ = path._verdict(manager, pool, False)
        print(f"{case}: pool {flat.numel() / 2**30:.3f} GiB, co-located {manager.kv_colocated_pools()}; lines {log.lines}")
        assert again is verdict and len(log.lines) == 1, log.lines  # one line per manager and pool (cached)
        level, line = log.lines[0]
        if estimating:
            assert level == "INFO", line
            assert "global_decode_dielocal not engaged on the profiling pool on this rank: pool 0, " in line
            assert "declined on this rank" not in line and "die tables valid" not in line
            assert not verdict.valid and verdict.tables is None and verdict.reason == dielocal.PROFILING_POOL
            assert flat.numel() < 16 << 30
            # the estimation's dummy forward sees the workspace the serving decode steps use
            assert torch.cuda.current_device() in dielocal._WORKSPACES
        elif not valid_case:
            assert level == "WARNING", line
            assert "global_decode_dielocal declined on this rank for pool 0: the pool (" in line
            assert "is below the self-test's 16 GiB" in line and not verdict.valid
        else:
            assert manager.kv_colocated_pools() == {0: 4}
            assert flat.numel() >= 16 << 30
            assert level == "INFO", line
            assert "global_decode_dielocal die tables valid on this rank: " in line and verdict.valid
            assert "declined on this rank" not in line
    finally:
        with dielocal._LOCK:
            dielocal._POOLS.pop((id(manager), pool), None)
        manager.shutdown()
