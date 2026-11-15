# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 memory gen levers (``mem_levers``), one rank: names, gating, the stale-scale drop, the embedding lookup's
bits, the shared-module re-pointing, the DFlash worker's 0-row head participation, and (GPU) the vocab-parallel
head's per-round arithmetic against the built-in head GEMM at the DFlash verify-step row counts.

The eight-rank collectives (the MNNVL embedding read in place, the head under DFlash row counts and capture) are
``ops/head/test_modeling_v2_mem_levers_8rank.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    mem_levers,
    modeling,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.vocab_parallel_embed import (  # noqa: E501
    embed as vpe,
)

ENV = gen_levers.ENV
MEM = ("free_stale_attn_scales", "vocab_parallel_embed")
CUDA = torch.cuda.is_available()


def _config(spec=None):
    return SimpleNamespace(spec_config=spec)


def _dflash7():
    return SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=7)


def test_the_memory_levers_are_gen_levers_and_no_fast_path():
    for name in MEM:
        assert name in gen_levers.LEVERS
        assert name not in dispatch.FAST_PATH_NAMES
        for paths in modeling.TARGET_PATHS.values():
            assert name not in paths.served
    assert gen_levers.requested({ENV: "vocab_parallel_embed,a2a_verify_256"}) == ("a2a_verify_256", "vocab_parallel_embed")


def test_no_memory_lever_named_does_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(mem_levers, "free_stale_attn_scales", lambda m: calls.append(m))
    monkeypatch.setattr(mem_levers, "install_vocab_parallel_embed", lambda s: calls.append(s))
    for env in ({}, {ENV: "a2a_verify_256"}, {ENV: "global_verify_split_kv"}):
        assert gen_levers.construct_mem_levers(object(), _config(_dflash7()), env) == ()
        assert gen_levers.load_gen_levers(object(), env) == ()
    assert calls == []


def test_load_installs_the_embedding_at_each_stage(monkeypatch):
    order = []
    monkeypatch.setattr(mem_levers, "install_vocab_parallel_embed", lambda s: order.append("embed") or {})
    env = {ENV: "vocab_parallel_embed"}
    assert gen_levers.load_gen_levers(object(), env) == ("vocab_parallel_embed",)
    assert order == ["embed"]
    assert gen_levers.load_gen_levers(object(), env, stage="post") == ("vocab_parallel_embed",)
    assert order == ["embed", "embed"]
    with pytest.raises(ValueError, match="stage"):
        gen_levers.load_gen_levers(object(), env, stage="later")


# ---- the embedding lookup: bitwise the built-in ------------------------------------------------------------------
def _builtin_embedding(ids, weight):
    """The built-in ``Embedding.forward`` under attention DP (tp_mode None): ``pre_comm_embedding_ops``."""
    from tensorrt_llm._torch.modules.embedding import TensorParallelMode, pre_comm_embedding_ops

    return pre_comm_embedding_ops(ids, weight, 8, 0, None, 0, weight.shape[0], False, 0)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
@pytest.mark.parametrize("pad", [0, 3])
def test_the_lookup_is_the_builtin_embedding_bit_for_bit(device, pad):
    V, H, TP = 1024, 64, 8
    g = torch.Generator().manual_seed(1106)
    weight = torch.randn(V, H, generator=g).to(torch.bfloat16).to(device)
    vs = V // TP
    # Segments with a gap after each shard (the MNNVL rank stride exceeds the shard): a strided [tp, Vs, H] view.
    store = torch.full((TP, vs * H + pad * H), float("nan"), dtype=torch.bfloat16, device=device)
    table = store.as_strided((TP, vs, H), (store.stride(0), H, 1))
    for r in range(TP):
        table[r].copy_(weight[r * vs:(r + 1) * vs])
    for shape in [(208,), (1, 27), (8192,)]:
        ids = torch.randint(-3, V + 3, shape, generator=g).to(device)
        ids.view(-1)[:4] = torch.tensor([0, V - 1, -1, V], device=device)
        for dtype in (torch.int32, torch.int64):
            got = vpe.lookup(table, ids.to(dtype), V)
            ref = _builtin_embedding(ids.to(dtype), weight)
            assert got.shape == ref.shape and got.dtype == ref.dtype
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


# ---- shared modules are re-pointed --------------------------------------------------------------------------------
def test_repoint_moves_every_reference_to_the_old_module():
    old, new = object(), object()
    lm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=old),
        lm_head=old,
        draft_model=SimpleNamespace(lm_head=old, draft_model_full=SimpleNamespace(lm_head=object(),
                                                                                  model=SimpleNamespace(embed_tokens=old))),
    )
    embed_paths = ("model.embed_tokens", "draft_model.draft_model_full.model.embed_tokens", "draft_model.model.embed_tokens")
    assert mem_levers._repoint(lm, old, new, embed_paths) == [
        "model.embed_tokens", "draft_model.draft_model_full.model.embed_tokens"]
    assert lm.model.embed_tokens is new and lm.draft_model.draft_model_full.model.embed_tokens is new
    assert mem_levers._repoint(lm, old, new, mem_levers._HEAD_PATHS) == ["lm_head", "draft_model.lm_head"]
    assert lm.draft_model.draft_model_full.lm_head is not new


# ---- the DFlash worker takes part in a collective head with 0 rows ------------------------------------------------
def test_a_rank_with_nothing_to_draft_takes_part_in_every_drafter_collective_in_order():
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    calls = []

    class Collective:
        collective_over_tp = True

        def __init__(self, name, k):
            self.name, self.weight = name, torch.empty(4, k)

        def __call__(self, x):
            calls.append((self.name, tuple(x.shape)))

    hidden = torch.zeros(5, 16, dtype=torch.bfloat16)
    DFlashWorker._take_part_in_drafter_collectives(SimpleNamespace(lm_head=Collective("head", 16)), hidden)
    assert calls == [("head", (0, 16))]
    calls.clear()
    mods = (Collective("qkv0", 16), Collective("o0", 32), Collective("gate_up0", 16))
    draft = SimpleNamespace(collective_modules_in_order=mods, lm_head=Collective("head", 16))
    DFlashWorker._take_part_in_drafter_collectives(draft, hidden)
    assert calls == [("qkv0", (0, 16)), ("o0", (0, 32)), ("gate_up0", (0, 16)), ("head", (0, 16))]
    calls.clear()
    DFlashWorker._take_part_in_drafter_collectives(SimpleNamespace(lm_head=lambda x: calls.append("plain")), hidden)
    DFlashWorker._take_part_in_drafter_collectives(SimpleNamespace(), hidden)
    assert calls == []


# ---- free_stale_attn_scales ---------------------------------------------------------------------------------------
def _stale_linear(n, k, device):
    """A ``Linear`` built NVFP4 and re-created unquantized, as ``apply_quant_config_exclude_modules`` leaves
    ``self_attn.qkv_proj`` / ``o_proj``."""
    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    with torch.device(device):
        lin = Linear(k, n, bias=False, dtype=torch.bfloat16, quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4))
    lin.quant_config = QuantConfig()
    lin._weights_created = False
    with torch.device(device):
        lin.create_weights()
    return lin


@pytest.mark.skipif(not CUDA, reason="the built-in Linear forward runs on CUDA")
def test_free_stale_attn_scales_drops_only_the_stale_block_scale_and_changes_no_bit():
    dev = torch.device("cuda")
    model = torch.nn.Module()
    model.qkv = _stale_linear(256, 512, dev)
    model.o = _stale_linear(512, 256, dev)
    assert type(model.qkv.quant_method).__name__ == "UnquantizedLinearMethod"
    assert model.qkv.weight_scale is not None and model.qkv.weight_scale.element_size() == 1
    kept = {name for name, p in model.qkv.named_parameters() if name != "weight_scale"}
    g = torch.Generator(device=dev).manual_seed(7)
    with torch.no_grad():
        model.qkv.weight.copy_(torch.randn(256, 512, device=dev, generator=g).to(torch.bfloat16))
        model.o.weight.copy_(torch.randn(512, 256, device=dev, generator=g).to(torch.bfloat16))
    x = torch.randn(48, 512, device=dev, generator=g).to(torch.bfloat16)
    before = model.o(model.qkv(x))
    stale = model.qkv.weight_scale.numel() + model.o.weight_scale.numel()
    out = mem_levers.free_stale_attn_scales(model)
    assert out == {"modules": 2, "bytes": stale}
    assert model.qkv.weight_scale is None and model.o.weight_scale is None
    assert {name for name, _ in model.qkv.named_parameters()} == kept
    after = model.o(model.qkv(x))
    assert torch.equal(before.view(torch.int16), after.view(torch.int16))
    assert mem_levers.free_stale_attn_scales(model) == {"modules": 0, "bytes": 0}


# ---- the vocab-parallel head under DFlash row counts: per-round arithmetic vs the built-in head GEMM -------------
V, H, TP, S = 202048, 8192, 8, 32


@pytest.fixture(scope="module")
def head_weight():
    if not CUDA:
        pytest.skip("CUDA")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device=dev).manual_seed(20261106)
    return (torch.randn(V, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)


def _vp_rows(x, weight, me):
    """This rank's full-vocab BF16 logits as ``Dep8VocabParallelHead.run`` computes them (rounds of S slot rows; per
    round and shard j: ``cublas_mm(X[tp*S, H], W_j^T)``, X holding every rank's slot), without the transport."""
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

    n, vs = x.shape[0], V // TP
    out = torch.empty((n, V), dtype=torch.bfloat16, device=x.device)
    g = torch.Generator(device=x.device).manual_seed(n)
    rounds = (n + S - 1) // S
    for k in range(rounds):
        rows = min(S, n - k * S)
        X = (torch.randn(TP * S, H, device=x.device, generator=g) * 0.5).to(torch.bfloat16)  # the peers' slots
        X[me * S: me * S + rows] = x[k * S: k * S + rows]
        if rows < S:
            X[me * S + rows: (me + 1) * S] = 0
        for j in range(TP):
            y = cublas_mm(X, weight[j * vs:(j + 1) * vs].t())
            out[k * S: k * S + rows, j * vs:(j + 1) * vs] = y[me * S: me * S + rows]
    return out


# The DFlash verify step on a rank of B requests: the target's 8 B rows, the drafter's 7 B rows. Above 32 rows the
# built-in head is ``F.linear`` (the low-M dispatch serves 1..32 rows); that is the claimed bitwise domain.
ROWS_BITWISE = [40, 48, 56, 104, 112, 182, 208, 224, 256]


@pytest.mark.parametrize("rows", ROWS_BITWISE)
def test_the_vocab_parallel_head_is_the_builtin_head_bit_for_bit_at_dflash_rows(head_weight, rows):
    dev = head_weight.device
    g = torch.Generator(device=dev).manual_seed(rows)
    x = torch.randn(rows, H, device=dev, generator=g).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, head_weight)
    got = _vp_rows(x, head_weight, me=rows % TP)
    diff = (got.view(torch.int16) != ref.view(torch.int16)).sum().item()
    assert diff == 0, f"{diff} of {ref.numel()} logits differ at {rows} rows"


@pytest.mark.parametrize("rows", [7, 8, 14, 16, 21, 24, 28, 32])
def test_the_vocab_parallel_head_at_low_m_rows_is_close_and_argmax_equal(head_weight, rows):
    """1..32 rows (B <= 4 on a rank): the built-in runs the autotuned low-M runner, whose split-K regroups; report."""
    dev = head_weight.device
    g = torch.Generator(device=dev).manual_seed(1000 + rows)
    x = torch.randn(rows, H, device=dev, generator=g).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x, head_weight)
    got = _vp_rows(x, head_weight, me=3)
    exact = torch.equal(got.view(torch.int16), ref.view(torch.int16))
    rel = ((got.double() - ref.double()).norm() / ref.double().norm()).item()
    print(f"VP_LOWM rows={rows} bitwise_vs_F.linear={exact} rel_l2={rel:.3e}")
    assert rel < 1e-2
    assert torch.equal(got.float().argmax(-1), ref.float().argmax(-1))


def test_vocab_parallel_embed_constructs_nothing_and_installs_at_load():
    assert gen_levers.construct_mem_levers(object(), _config(_dflash7()), {ENV: "vocab_parallel_embed"}) == ()


@pytest.mark.skipif(not CUDA, reason="DLPack packing of device memory needs a CUDA device")
def test_typed_segments_keep_bf16_bits_where_the_dlpack_packing_types_float16():
    from tensorrt_llm._dlpack_utils import pack_strided_memory

    seg_bytes, stride, n = 4096, 8192, 2
    buf = torch.zeros(stride * n, dtype=torch.uint8, device="cuda")
    dev = torch.cuda.current_device()

    def make(dtype):
        return pack_strided_memory(buf.data_ptr(), seg_bytes, stride, n, dtype, dev)

    seg = vpe.typed_segments(make, torch.bfloat16)
    assert hasattr(seg._dep8_dlpack_base, "_capsule_wrapper")  # the capsule stays alive with the view
    assert seg.dtype == torch.bfloat16 and tuple(seg.shape) == (n, seg_bytes // 2) and seg.stride() == (stride // 2, 1)
    src = (torch.randn(n, seg_bytes // 2, device="cuda") * 3).to(torch.bfloat16)
    seg.copy_(src)
    torch.cuda.synchronize()
    raw = buf.view(n, stride)[:, :seg_bytes].contiguous().view(torch.bfloat16)
    assert torch.equal(raw.view(torch.int16), src.view(torch.int16))
    # The bug typed_segments avoids (reported, not required: a fixed image would return BF16 here).
    print(f"pack_strided_memory(torch.bfloat16) gives {make(torch.bfloat16).dtype}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocations")
def test_release_counts_bytes_freed_since_a_sample_taken_before_the_del():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        mem_levers as _ml,
    )

    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.empty(8 * 2**20, dtype=torch.uint8, device=dev)
    before = torch.cuda.memory_allocated(dev)
    del x
    assert _ml._release(dev, before) >= 8 * 2**20



def _dflash_shell(dev):
    shell = torch.nn.Module()
    shell.llm = torch.nn.Module()
    shell.llm.lm_head = torch.nn.Linear(256, 2048, bias=False, device=dev)  # the target's head
    shell.llm.draft_model = torch.nn.Module()
    shell.llm.draft_model.draft_model_full = torch.nn.Module()
    shell.llm.draft_model.draft_model_full.lm_head = torch.nn.Linear(256, 2048, bias=False, device=dev)  # its own
    shell.llm.draft_model.lm_head = shell.llm.draft_model.draft_model_full.lm_head
    return shell



def _ml():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
        mem_levers,
    )

    return mem_levers



def _share(shell):  # load_weights_from_target_model
    shell.llm.draft_model.draft_model_full.lm_head = shell.llm.lm_head
    shell.llm.draft_model.lm_head = shell.llm.lm_head



HEAD_BYTES = 256 * 2048 * 4



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocations")
def test_free_replaced_drafter_head_releases_the_replaced_unreferenced_head_once():
    ml = _ml()
    dev = torch.device("cuda", torch.cuda.current_device())
    shell = _dflash_shell(dev)
    own = shell.llm.draft_model.draft_model_full.lm_head
    assert ml.record_drafter_head(shell) and not ml.record_drafter_head(shell)
    _share(shell)
    holder = [own._parameters]  # loader state keeps the replaced weight alive
    released = ml.free_replaced_drafter_head(shell)
    assert released >= HEAD_BYTES and own.weight.untyped_storage().nbytes() == 0
    assert ml.free_replaced_drafter_head(shell) is None  # once
    assert shell.llm.lm_head.weight.untyped_storage().nbytes() == HEAD_BYTES  # the shared head untouched
    assert holder



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocations")
def test_free_replaced_drafter_head_keeps_a_head_still_in_use_or_still_referenced():
    ml = _ml()
    dev = torch.device("cuda", torch.cuda.current_device())
    shell = _dflash_shell(dev)  # not replaced
    own = shell.llm.draft_model.draft_model_full.lm_head
    assert ml.record_drafter_head(shell)
    assert ml.free_replaced_drafter_head(shell) is None and own.weight.untyped_storage().nbytes() == HEAD_BYTES
    shell = _dflash_shell(dev)  # replaced but still referenced by a module path
    own = shell.llm.draft_model.draft_model_full.lm_head
    assert ml.record_drafter_head(shell)
    _share(shell)
    shell.llm.extra = own
    assert ml.free_replaced_drafter_head(shell) is None and own.weight.untyped_storage().nbytes() == HEAD_BYTES



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocations")
def test_free_replaced_drafter_head_releases_a_storage_kept_only_by_an_alias():
    # review of 9add506: the Parameter may die while a tensor on the same storage lives; the strong storage reference
    # recorded at the load stage still releases it (no false "already released")
    ml = _ml()
    dev = torch.device("cuda", torch.cuda.current_device())
    shell = _dflash_shell(dev)
    assert ml.record_drafter_head(shell)
    alias = shell.llm.draft_model.draft_model_full.lm_head.weight.data
    _share(shell)  # the own head module and its Parameter die here
    assert alias.untyped_storage().nbytes() == HEAD_BYTES
    assert ml.free_replaced_drafter_head(shell) >= HEAD_BYTES and alias.untyped_storage().nbytes() == 0



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocations")
def test_free_replaced_drafter_head_records_nothing_without_an_own_head():
    ml = _ml()
    dev = torch.device("cuda", torch.cuda.current_device())
    shell = _dflash_shell(dev)
    _share(shell)  # already shared at the load stage
    assert not ml.record_drafter_head(shell) and ml.free_replaced_drafter_head(shell) is None
    plain = torch.nn.Module()
    plain.llm = torch.nn.Module()
    assert not ml.record_drafter_head(plain)  # no drafter
