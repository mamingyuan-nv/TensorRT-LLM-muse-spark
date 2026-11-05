# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep8 fast path global_decode_dielocal on real built-in attention modules, one GPU.

* The installer wraps each global layer's split-KV path (installed first) in the die-local path, after
  building the JIT library and checking both loaded kernels are the measured builds; every layer's path
  holds this GPU's prefetch rule, whose per-batch choice and served kernels the install description
  names; without the split-KV path it refuses before any layer changes.
* The prefetch rule (S7b; per (board class, batch) since the S7b fix, ``board``): class-A board SKUs
  0200 / 0202 / 1202 / 2202 -> 2 blocks ahead at batch >= ``PF2_FROM_BATCH["A"]`` (the value round 1 of
  ``V/jobs/s7b_fix`` set), off below; class-B 0201 -> off at every batch; any other or unreadable part
  number -> off; on this GPU the part number read through NVML is the one ``nvidia-smi -q`` reports for
  the same UUID.
* Each engaged call runs the rule's prefetch at its own batch, eagerly and inside a CUDA-graph capture
  (the batch a captured graph fixes), and the first-use line is written once per prefetch value.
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
* The engagement counter (S6a review finding 6 b): the installer registers it as a step observer of the
  co-located managers; each call records its decision per (manager, block-offset buffer, batch); the
  counter sorts forwards (profiling, context, out of band, in band) and resolves graph replays by their
  key's decision; one line every N forwards and a final one at the shutdown of a manager it counted. The
  co-located class runs the image's ``copy_batch_block_offsets`` / ``shutdown`` and then tells its
  observers (an observer that raises never fails the forward); the hook sits where every forward passes
  (``TrtllmAttentionMetadata.prepare``, source pin) with the image method's signature.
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
    board,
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
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate import (  # noqa: E501
    manager as colocate,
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
    choice = board.board_choice()
    print(described)
    served = {choice.prefetch_at(b) for b in dielocal.ENGAGED_BATCHES}
    for prefetch in (0, 2):
        name = f"k2::k_attnK<4, {prefetch}, 0, 0, 0, 1, 1, 0, 0> 96 registers, 0 B local"
        assert (name in described) == (prefetch in served), (prefetch, served)
    assert described.endswith(f"this GPU: {choice.describe(dielocal.ENGAGED_BATCHES)}")
    assert isinstance(nope._d8_decode, dielocal.LayerDecodeDielocal)
    assert nope._d8_decode.choice is choice
    assert nope._d8_decode.fallback is inner and isinstance(inner, splitkv.LayerDecode)
    assert type(rope) is not d8_attention.Dep8Attention
    assert colocate.STEP_OBSERVERS.count(dielocal.ENGAGEMENT) == 1  # the engagement counter, registered once


def test_the_installer_refuses_without_the_split_kv_path():
    nope = builtin_attention(False)
    with pytest.raises(ValueError, match="without the split-KV path"):
        layers.install_global_decode_dielocal(stand_in_model(nope), dispatch.plan_of("global_decode_dielocal"))
    assert getattr(nope, "_d8_decode", None) is None


def test_the_engaged_batches():
    assert dielocal.ENGAGED_BATCHES == frozenset(range(16, 33))


#: The class-A threshold the S7b fix's round 1 set (``V/jobs/s7b_fix/CRITERIA.md`` decision rule); a change of the
#: rule must come with new measurements.
T_A = 21
BAND = range(16, 33)


def test_the_rule_is_the_measured_one():
    assert board.PF2_FROM_BATCH == {"A": T_A, "B": None}
    assert board.PREFETCH == 2 and board.PREFETCH in (0, 2)  # an instantiated prefetch distance
    assert board.CLASS_BY_SKU == {"0200": "A", "0202": "A", "1202": "A", "2202": "A", "0201": "B"}
    assert dielocal.ENGAGED_BATCHES == frozenset(BAND)


@pytest.mark.parametrize(
    "part_number, sku, hbm_class",
    [
        ("699-2G558-0200-RC5", "0200", "A"),
        ("699-2G558-0202-TS6", "0202", "A"),
        ("699-2G558-1202-TS6", "1202", "A"),
        ("699-2G558-2202-TS6", "2202", "A"),
        ("699-2G558-0201-RC2", "0201", "B"),
        ("  699-2G558-0201-RC1\n", "0201", "B"),
        ("699-2G558-0203-XX1", "0203", "unknown"),
        ("699-2G548-0200-RC1", None, "unknown"),
        ("", None, "unknown"),
        (None, None, "unknown"),
    ],
)
def test_the_prefetch_rule_of_a_board(part_number, sku, hbm_class):
    choice = board.choose(part_number, "nvml" if part_number else "NVML: unavailable")
    pf2_from = T_A if hbm_class == "A" else None
    assert (choice.sku, choice.hbm_class, choice.pf2_from) == (sku, hbm_class, pf2_from)
    want = {b: (2 if pf2_from is not None and b >= pf2_from else 0) for b in BAND}
    assert {b: choice.prefetch_at(b) for b in BAND} == want
    runs = []
    for b in BAND:
        if runs and runs[-1][2] == want[b]:
            runs[-1][1] = b
        else:
            runs.append([b, b, want[b]])
    assert choice.by_batch(BAND) == [tuple(r) for r in runs]
    text = choice.describe(BAND)
    table = ", ".join(f"{p} at {a}..{b}" if a != b else f"{p} at {a}" for a, b, p in runs)
    assert f"[prefetch={table}]: " in text, text
    served = set(want.values())
    assert text.startswith("L2 prefetch off [" if served == {0} else
                           "L2 prefetch 2 blocks ahead [" if served == {2} else
                           f"L2 prefetch 2 blocks ahead at batch >= {pf2_from}, off below ["), text
    if hbm_class != "unknown":
        assert f"(SKU {sku}, class {hbm_class})" in text
    else:
        assert "the default" in text


def test_the_board_part_number_of_this_gpu_is_nvidia_smi_s():
    """NVML through the torch device's UUID (independent of CUDA_VISIBLE_DEVICES) against ``nvidia-smi -q``."""
    import shutil
    import subprocess

    choice = board.board_choice()
    print(choice)
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no nvidia-smi to compare with")
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    text = subprocess.run(["nvidia-smi", "-q", "-i", uuid], capture_output=True, text=True, check=True).stdout
    smi = next(line.split(":", 1)[1].strip() for line in text.splitlines() if "Board Part Number" in line)
    assert choice.source == "nvml" and choice.part_number == smi, (choice, smi)
    assert choice is board.board_choice()  # read once per device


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
        self.args = None

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.args = args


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
def test_every_declined_call_runs_the_split_kv_path(batch, contexts, colocated, monkeypatch):
    counter = dielocal.Engagement()
    monkeypatch.setattr(dielocal, "ENGAGEMENT", counter)
    nope = builtin_attention(False)
    nope.create_weights()
    manager = SimpleNamespace(tokens_per_block=32)
    if colocated:
        manager.kv_colocated_pools = lambda: {0: 4}
    fallback, append, attn = _Fallback(), _Op(), _Op()
    path = dielocal.LayerDecodeDielocal(nope, fallback, append, attn, library=None, choice=board.choose(None, "test"))
    q = torch.zeros(max(batch, 1), (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
    out = path.forward(nope, q, _metadata(batch, contexts, manager), None)
    assert out == "fallback" and fallback.calls == 1
    assert append.calls == 0 and attn.calls == 0 and path.calls == 0
    # the decision is recorded for a pure decode call (a context step has no key)
    assert list(counter.decisions.values()) == ([] if contexts else [False])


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


def test_an_engaged_call_on_a_cached_verdict_reads_no_mapping_row(monkeypatch):
    """S6a review finding 5: an eager call whose pool verdict is cached reaches both ops without scanning the
    manager's pool mapping (the scan cost about 60 us per layer call; it now runs only when the tables are learned)."""
    import weakref

    counter = dielocal.Engagement()
    monkeypatch.setattr(dielocal, "ENGAGEMENT", counter)
    nope = builtin_attention(False)
    nope.create_weights()
    manager = _CachedManager()
    key = (id(manager), 0)
    verdict = SimpleNamespace(valid=True, tables="tables", reason="")
    with dielocal._LOCK:
        dielocal._POOLS[key] = (weakref.ref(manager), 1 << 40, verdict, "flat")
    try:
        fallback, append, attn = _ViewFallback(), _Op(), _Op()
        choice = board.choose("699-2G558-1202-TS6")
        path = dielocal.LayerDecodeDielocal(nope, fallback, append, attn, library=None, choice=choice)
        q = torch.zeros(32, (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
        md = _metadata(32, 0, manager, width=4608)
        out = path.forward(nope, q, md, None)
        assert tuple(out.shape) == (32, 128 * 64) and path.last_decline == ""
        assert append.calls == 1 and attn.calls == 1 and fallback.calls == 0 and path.calls == 1
        assert attn.args[-2:] == (0, choice.prefetch_at(32))  # mode 0 (die-local), the rule's prefetch at batch 32
        assert counter.decisions == {(id(manager), md.kv_cache_block_offsets.data_ptr(), 32): True}
    finally:
        with dielocal._LOCK:
            dielocal._POOLS.pop(key, None)


class _OnceLog:
    """The decode module's logger, recorded, honouring ``*_once`` keys as the real logger does."""

    def __init__(self):
        self.lines = []
        self.keys = set()

    def info_once(self, msg, *args, key=None, **kwargs):
        if key not in self.keys:
            self.keys.add(key)
            self.lines.append((key, msg))

    warning_once = info_once

    def info(self, msg, *args, **kwargs):
        self.lines.append((None, msg))

    warning = info


@pytest.mark.parametrize("part_number", ["699-2G558-1202-TS6", "699-2G558-0200-RC5", "699-2G558-0201-RC2", None])
def test_each_call_runs_the_rule_s_prefetch_at_its_batch_eagerly_and_in_a_captured_graph(part_number, monkeypatch):
    """Finding 1 of the S7b review: the prefetch follows (board class, batch). Eager calls at every batch of the band
    pass ``choice.prefetch_at(batch)`` to the op; a call inside a CUDA-graph capture passes the prefetch of the
    captured batch (the value the captured launch carries on every replay); the first-use line is written once per
    prefetch value, with that call's batch."""
    import weakref

    log = _OnceLog()
    monkeypatch.setattr(dielocal, "logger", log)
    monkeypatch.setattr(dielocal, "ENGAGEMENT", dielocal.Engagement())
    nope = builtin_attention(False)
    nope.create_weights()
    manager = _CachedManager()
    key = (id(manager), 0)
    verdict = SimpleNamespace(valid=True, tables="tables", reason="")
    with dielocal._LOCK:
        dielocal._POOLS[key] = (weakref.ref(manager), 1 << 40, verdict, "flat")
    try:
        choice = board.choose(part_number, "nvml" if part_number else "test")
        fallback, append, attn = _ViewFallback(), _Op(), _Op()
        path = dielocal.LayerDecodeDielocal(nope, fallback, append, attn, library=None, choice=choice)
        got = {}
        for batch in BAND:
            q = torch.zeros(batch, (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
            assert path.forward(nope, q, _metadata(batch, 0, manager, width=4608), None) is not None
            got[batch] = attn.args[-1]
        assert got == {b: choice.prefetch_at(b) for b in BAND}
        assert fallback.calls == 0 and path.calls == len(BAND)
        served = sorted(set(got.values()))
        first = {p: min(b for b in BAND if got[b] == p) for p in served}
        uses = [(k, m) for k, m in log.lines if k and ".first_use." in k]
        assert [k for k, _ in uses] == [f"musespark_open.dep8.global_decode_dielocal.first_use.prefetch{p}"
                                        for p in sorted(served, key=lambda p: first[p])]
        for (_, msg), p in zip(uses, sorted(served, key=lambda p: first[p])):
            assert f", batch {first[p]}, " in msg and msg.endswith(f"prefetch {p}"), msg
        # inside a capture: the captured batch decides, no first-use line is written there
        dielocal.workspace_for(torch.device("cuda", torch.cuda.current_device()))  # as an eager step would have
        for batch in (16, 32):
            q = torch.zeros(batch, (128 + 32) * 64, dtype=torch.bfloat16, device="cuda")
            md = _metadata(batch, 0, manager, width=4608)
            graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
            n_lines = len(log.lines)
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                out = path.forward(nope, q, md, None)
                q.add_(0)  # one kernel in the graph (the op stand-ins launch nothing)
            assert out is not None and attn.args[-1] == choice.prefetch_at(batch)
            assert len(log.lines) == n_lines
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
        path = dielocal.LayerDecodeDielocal(None, SimpleNamespace(sm_scale=64**-0.5), None, None, libmod.library(),
                                            choice=board.board_choice())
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


# --------------------------------------------------------------------------
# The engagement counter (S6a review finding 6 b)
# --------------------------------------------------------------------------


class _Dst:
    """A block-offset buffer stand-in (the counter reads its address only)."""

    def __init__(self, ptr: int):
        self.ptr = ptr

    def data_ptr(self) -> int:
        return self.ptr


def _md(manager, dst, batch: int, contexts: int = 0):
    return SimpleNamespace(kv_cache_manager=manager, kv_cache_block_offsets=dst, num_seqs=batch, num_contexts=contexts)


def test_the_engagement_counter_sorts_forwards_and_resolves_graph_replays(monkeypatch):
    log = _Log()
    monkeypatch.setattr(dielocal, "logger", log)
    counter = dielocal.Engagement(every=10)
    serving = SimpleNamespace(is_estimating_kv_cache=False)
    estimation = SimpleNamespace(is_estimating_kv_cache=True)
    eager, graph32, graph20, graph24 = _Dst(1 << 20), _Dst(2 << 20), _Dst(3 << 20), _Dst(4 << 20)
    # the KV estimation's dummy forwards: counted as profiling only, never decided
    for _ in range(3):
        counter.step(estimation, eager, 0, 32)
    counter.decided(_md(estimation, eager, 32), True)
    # the captures decide (16 layer calls each); the replays only pass through the block-offset copy
    for _ in range(16):
        counter.decided(_md(serving, graph32, 32), True)
        counter.decided(_md(serving, graph20, 20), False)  # e.g. a pool first met inside that capture
    for _ in range(4):
        counter.step(serving, graph32, 0, 32)
    for _ in range(2):
        counter.step(serving, graph20, 0, 20)
    counter.step(serving, graph24, 0, 24)  # in band, no decision recorded: unresolved
    counter.step(serving, eager, 1, 33)  # a batch with a context request
    counter.step(serving, eager, 0, 8)  # a pure decode outside the band
    assert log.lines == []
    counter.step(serving, eager, 0, 8)  # the 10th counted forward: the first periodic line
    assert counter.summary() == {
        "forwards": 10, "context": 1, "decode_out_of_band": 2, "decode_in_band": 7, "engaged": 4, "declined": 2,
        "unresolved": 1, "mixed_keys": 0, "engaged_frac_in_band": 4 / 7, "engaged_frac_decode": 4 / 9,
        "engaged_batches": "32..32", "profiling": 3,
    }
    assert [level for level, _ in log.lines] == ["INFO"]
    line = log.lines[0][1]
    assert "dep8 global_decode_dielocal engagement on this rank (host count of forwards, profiling excluded): " in line
    assert line.endswith(
        "final=0 at=every band=16..32 forwards=10 context=1 decode_out_of_band=2 decode_in_band=7 engaged=4 declined=2 "
        "unresolved=1 mixed_keys=0 engaged_frac_in_band=0.5714 engaged_frac_decode=0.4444 engaged_batches=32..32 "
        "profiling=3"
    ), line
    # an eager in-band forward is its own key, decided during that forward (after its copy)
    counter.step(serving, eager, 0, 16)
    counter.decided(_md(serving, eager, 16), True)
    # a key whose decision changes is flagged; its forwards follow the last decision
    counter.decided(_md(serving, graph20, 20), True)
    s = counter.summary()
    got = (s["engaged"], s["declined"], s["unresolved"], s["mixed_keys"], s["engaged_batches"])
    assert got == (7, 0, 1, 1, "16..32"), got
    # the estimation manager's shutdown and that of a manager with no counted forward write nothing; the serving
    # manager's writes the final line once, and nothing is written after it
    counter.shutdown(estimation)
    counter.shutdown(SimpleNamespace(is_estimating_kv_cache=False))
    assert len(log.lines) == 1
    counter.shutdown(serving)
    counter.shutdown(serving)
    counter._at_exit()
    for _ in range(20):
        counter.step(serving, eager, 0, 8)
    assert len(log.lines) == 2, log.lines
    assert " final=1 at=shutdown band=16..32 forwards=11 " in log.lines[1][1]


def test_the_colocated_manager_tells_its_observers_every_block_offset_copy(monkeypatch):
    class _Base:
        def __init__(self):
            self.copies = []
            self.closed = False

        def copy_batch_block_offsets(self, dst_tensor, request_ids, beam_width, num_contexts, num_seqs,
                                     max_blocks=None):
            self.copies.append((len(request_ids), beam_width, num_contexts, num_seqs, max_blocks))
            return "copied"

        def shutdown(self):
            self.closed = True

    class _Observer:
        def __init__(self):
            self.seen = []

        def step(self, manager, dst, num_contexts, num_seqs):
            assert manager.copies, "told before the copy"
            self.seen.append(("step", manager, dst, num_contexts, num_seqs))

        def shutdown(self, manager):
            assert not manager.closed, "told after the manager closed"
            self.seen.append(("shutdown", manager))

    class _Broken:
        def step(self, *args):
            raise RuntimeError("boom")

        def shutdown(self, *args):
            raise RuntimeError("boom")

    log = _Log()
    monkeypatch.setattr(colocate, "logger", log)
    manager = type("Colocated", (colocate.KvColocateMixin, _Base), {})()
    dst = object()
    monkeypatch.setattr(colocate, "STEP_OBSERVERS", [])
    assert manager.copy_batch_block_offsets(dst, [1, 2], 1, 0, 2, max_blocks=7) == "copied"  # no observer
    observer = _Observer()
    monkeypatch.setattr(colocate, "STEP_OBSERVERS", [_Broken(), observer])
    assert manager.copy_batch_block_offsets(dst, [1, 2, 3], 1, 1, 3, max_blocks=None) == "copied"
    assert manager.copy_batch_block_offsets(dst, [1, 2, 3], 1, 0, 3) == "copied"
    manager.shutdown()
    assert manager.copies == [(2, 1, 0, 2, 7), (3, 1, 1, 3, None), (3, 1, 0, 3, None)] and manager.closed
    assert observer.seen == [("step", manager, dst, 1, 3), ("step", manager, dst, 0, 3), ("shutdown", manager)]
    assert len(log.lines) == 3 and all(level == "WARNING" and "_Broken." in line for level, line in log.lines)


def test_the_observer_hook_sits_where_every_forward_passes():
    import inspect

    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    cls = kv_slot_colocate.KvSlotColocate()(KVCacheManagerV2, SimpleNamespace(enable_kv_pool_rebalance=False))
    assert cls.copy_batch_block_offsets is colocate.KvColocateMixin.copy_batch_block_offsets
    assert cls.shutdown is colocate.KvColocateMixin.shutdown
    params = list(inspect.signature(KVCacheManagerV2.copy_batch_block_offsets).parameters)
    assert params[:6] == ["self", "dst_tensor", "request_ids", "beam_width", "num_contexts", "num_seqs"], params
    # prepare() runs on every forward (graph replays included) and copies the block offsets through the manager
    assert "self.kv_cache_manager.copy_batch_block_offsets(" in inspect.getsource(TrtllmAttentionMetadata.prepare)
