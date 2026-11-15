# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``step_staging`` (``kernels/step_staging``): the attention-DP port of the colleague's TEP step input staging.

CPU (no device needed):
1. The lever: named in ``gen_levers.LEVERS``, DFlash-7 only, installed at construction through
   ``kernels/step_staging.install``; the shell's ``runtime_hooks`` merges its fields (with ``gen_pad_route``'s
   ``forward_rows``) and refuses a field the plan's hooks already set.
2. Eligibility: the colleague's reason order from its attention-DP refusal on is pinned (``TEP_REASONS_FROM_ADP``); an
   attention-DP steady decode step is accepted; every later refusal of the colleague's (overlap scheduler off, beam
   search, helix, pipeline parallelism, no spec metadata) and the port's (context parallelism) is still made; the
   reasons before attention DP pass through unchanged.

GPU (pinned staging blocks and the launch kernel):
3. A window's recorded writes against the built-in statements, on the same buffers: ``copy`` (int32, int64, int64 host
   -> int32 device), the overlap branch (``runner.py`` ``_prepare_tp_inputs``' native branch, copied below) with
   previous slots out of order, extend requests beyond the previous ones and padding rows, and the block offsets against
   the real ``copy_batch_block_offsets_to_device`` with a real ``IndexMapper`` (3 pools with distinct scales and
   V offsets, BAD_PAGE_INDEX pages, rows out of order, capacities that cut the readable columns): bitwise on every
   word the window writes (block offsets: the staged columns), the rest of each buffer untouched.
4. The block-offset guard: a manager that copies on another stream is declined (the write runs natively), and every
   later write of the window is declined too.
5. The static-input mirror: with ``padded_num_tokens`` set (attention-DP padding) the replay copies; without it and
   with full coverage the mirrored static buffers equal the replay's copy.
6. The shadow arm: native statements live, the recorded writes compared on the device -- 0 mismatches when equal; a
   live word changed after its native write is counted; the block-column bound check.
7. The sampler store writer's engagement line wraps the colleague's writer (its result unchanged).
"""

from __future__ import annotations

import inspect
import math
import re
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    gen_levers,
    modeling,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    step_staging,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

GPU = torch.cuda.is_available()
gpu = pytest.mark.skipif(not GPU, reason="pinned staging blocks and the launch kernel need a CUDA device")
ENV = gen_levers.ENV


def _dflash_config(draft_len=7, pp=1):
    mode = SimpleNamespace(name="DFLASH")
    return SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=mode, max_draft_len=draft_len),
                           mapping=SimpleNamespace(pp_size=pp, enable_attention_dp=True))


# ---------------------------------------------------------------------------------------------------------------------
# 1. the lever and the hooks
# ---------------------------------------------------------------------------------------------------------------------


def test_the_lever_is_named_and_installed_at_construction(monkeypatch):
    calls = []
    monkeypatch.setattr(step_staging, "install", lambda text, config, environ: calls.append((text, config)))
    text = SimpleNamespace()
    config = _dflash_config()
    assert "step_staging" in gen_levers.LEVERS
    got = gen_levers.construct_gen_levers(text, config, dispatch.NO_PATHS, {ENV: "step_staging"})
    assert got == ("step_staging",) and calls == [(text, config)]


def test_the_lever_refuses_a_deployment_without_dflash7(monkeypatch):
    monkeypatch.setattr(step_staging, "install", lambda *a: pytest.fail("installed"))
    with pytest.raises(ValueError, match="step_staging needs DFlash"):
        gen_levers.construct_gen_levers(SimpleNamespace(), _dflash_config(draft_len=3), dispatch.NO_PATHS,
                                        {ENV: "step_staging"})


def test_install_is_idempotent_and_reads_the_pipeline_size(monkeypatch):
    built = []
    monkeypatch.setattr(step_staging._sc, "warm_up", lambda: built.append("warm"))
    monkeypatch.setattr(step_staging, "AdpStepInputStaging",
                        lambda pp, shadow: SimpleNamespace(kind="stager", pp=pp, shadow=shadow))
    monkeypatch.setattr(step_staging, "StagedSampleStoreWriter", lambda pp: SimpleNamespace(kind="writer", pp=pp))
    text = SimpleNamespace()
    extra = step_staging.install(text, _dflash_config(pp=1), {step_staging.SHADOW_ENV: "1"})
    assert set(extra) == {"step_input_stager", "sampler_store_writer"} and text._d8_runtime_extra is extra
    assert extra["step_input_stager"].shadow is True and extra["step_input_stager"].pp == 1 and built == ["warm"]
    assert step_staging.install(text, _dflash_config(), {}) is extra and built == ["warm"]


def test_the_shell_merges_the_lever_hooks():
    shell = object.__new__(modeling.ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8)
    shell.llm = SimpleNamespace(model=SimpleNamespace())
    shell._runtime_hooks = None
    assert shell.runtime_hooks is None
    stager, writer, rows = object(), object(), object()
    shell.llm.model._d8_runtime_extra = {"step_input_stager": stager, "sampler_store_writer": writer}
    assert shell.runtime_hooks == RuntimeHooks(step_input_stager=stager, sampler_store_writer=writer)
    shell.llm.model._d8_forward_rows = rows
    admission = object()
    shell._runtime_hooks = RuntimeHooks(context_admission=admission)
    assert shell.runtime_hooks == RuntimeHooks(step_input_stager=stager, sampler_store_writer=writer,
                                               context_admission=admission, forward_rows=rows)
    shell._runtime_hooks = RuntimeHooks(sampler_store_writer=object())
    with pytest.raises(ValueError, match="sampler_store_writer"):
        shell.runtime_hooks


# ---------------------------------------------------------------------------------------------------------------------
# 2. eligibility
# ---------------------------------------------------------------------------------------------------------------------


def test_the_colleague_reason_order_from_attention_dp_on_is_pinned():
    src = inspect.getsource(step_staging._tep.StepInputStaging.ineligible)
    reasons = re.findall(r'^\s*"([^"]+)",?\s*\)?,?\s*$|,\s*"([^"]+)"\),', src, flags=re.M)
    flat = [a or b for a, b in reasons]
    assert "attention DP" in flat
    assert tuple(flat[flat.index("attention DP"):]) == step_staging.TEP_REASONS_FROM_ADP


def _metadata():
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    return object.__new__(TrtllmAttentionMetadata)


def _previous():
    from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateTensorsSpec

    prev = object.__new__(SampleStateTensorsSpec)
    object.__setattr__(prev, "next_draft_tokens", object())
    return prev


def _runner(**cfg):
    config = dict(use_mrope=False, enable_attention_dp=True, disable_overlap_scheduler=False)
    config.update({k: v for k, v in cfg.items() if k in config})
    mapping = SimpleNamespace(has_cp_helix=lambda: cfg.get("helix", False), pp_size=cfg.get("pp", 1),
                              cp_size=cfg.get("cp", 1))
    return SimpleNamespace(_config=SimpleNamespace(**config), guided_decoder=None,
                           use_beam_search=cfg.get("beam", False), mapping=mapping)


def _source(pp=1):
    source = object.__new__(step_staging.AdpStepInputStaging)
    source.pp_size, source.counts, source.shadow = pp, Counter(), False
    return source


def _reason(source=None, runner=None, *, spec=True, graph_replay=True, is_dummy=False, contexts=0):
    source = source or _source()
    return source.ineligible(runner or _runner(), SimpleNamespace(num_context_requests=contexts), _metadata(),
                             object() if spec else None, _previous(), graph_replay=graph_replay, is_dummy=is_dummy,
                             enable_spec_decode=True, promoted=False)


def test_an_attention_dp_steady_decode_step_is_accepted():
    assert _reason() is None


@pytest.mark.parametrize("kwargs, reason", [
    ({"runner": "overlap"}, "overlap scheduler off"),
    ({"runner": "beam"}, "beam search"),
    ({"runner": "helix"}, "helix"),
    ({"runner": "pp"}, "pipeline parallelism"),
    ({"source_pp": 2}, "pipeline parallelism"),
    ({"spec": False}, "no spec metadata"),
    ({"runner": "cp"}, "context parallelism (attention DP)"),
])
def test_every_refusal_after_attention_dp_is_still_made(kwargs, reason):
    runner = {"overlap": _runner(disable_overlap_scheduler=True), "beam": _runner(beam=True),
              "helix": _runner(helix=True), "pp": _runner(pp=2), "cp": _runner(cp=2)}.get(kwargs.get("runner"))
    assert _reason(_source(kwargs.get("source_pp", 1)), runner, spec=kwargs.get("spec", True)) == reason


@pytest.mark.parametrize("kwargs, reason", [
    ({"graph_replay": False}, "no graph replay"),
    ({"is_dummy": True}, "dummy step"),
    ({"contexts": 1}, "context rows"),
])
def test_the_refusals_before_attention_dp_pass_through(kwargs, reason):
    assert _reason(**kwargs) == reason


def test_without_attention_dp_the_colleague_decides_alone():
    assert _reason(runner=_runner(enable_attention_dp=False)) is None
    assert _reason(runner=_runner(enable_attention_dp=False, disable_overlap_scheduler=True)) == "overlap scheduler off"


def test_the_store_writer_wraps_the_colleague_result(monkeypatch):
    out = (object(), object(), object())
    results = iter([None, out, out])
    monkeypatch.setattr(step_staging._tep.SampleStoreWriter, "store_and_copy_out", lambda self, *a: next(results))
    writer = object.__new__(step_staging.StagedSampleStoreWriter)
    writer.writes = 0
    args = (None, [0, 1], None, None, None, None, None)
    assert writer.store_and_copy_out(*args) is None and writer.writes == 0
    assert writer.store_and_copy_out(*args) is out and writer.store_and_copy_out(*args) is out and writer.writes == 2


# ---------------------------------------------------------------------------------------------------------------------
# GPU: a synthetic prepare on real buffers
# ---------------------------------------------------------------------------------------------------------------------

N_TOK, N_DRAFT, SLOTS, T, POOLS, ROWS, NBLK, TPB = 256, 256, 40, 8, 3, 70, 96, 32


def _buffers():
    dev = "cuda"
    runner = SimpleNamespace(
        input_ids_cuda=torch.randint(0, 1 << 20, (N_TOK,), dtype=torch.int32, device=dev),
        position_ids_cuda=torch.randint(0, 1 << 20, (N_TOK,), dtype=torch.int32, device=dev),
        draft_tokens_cuda=torch.randint(0, 1 << 20, (N_DRAFT,), dtype=torch.int32, device=dev),
        previous_pos_id_offsets_cuda=torch.randint(-9, 9, (N_TOK,), dtype=torch.int32, device=dev),
        previous_kv_lens_offsets_cuda=torch.randint(-9, 9, (SLOTS,), dtype=torch.int32, device=dev),
        previous_batch_indices_cuda=torch.randint(0, 99, (SLOTS,), dtype=torch.int32, device=dev),
        previous_pos_indices_cuda=torch.randint(0, 99, (N_TOK,), dtype=torch.int32, device=dev),
        cuda_graph_runner=SimpleNamespace(shared_static_tensors={
            "input_ids": torch.zeros(N_TOK, dtype=torch.int32, device=dev),
            "position_ids": torch.zeros(1, N_TOK, dtype=torch.int32, device=dev)}),
    )
    return runner


def _previous_tensors(gen):
    new_tokens = torch.randint(0, 1 << 20, (T, SLOTS, 1), dtype=torch.int32, device="cuda")
    lens = torch.randint(1, T + 1, (SLOTS,), dtype=torch.int32, device="cuda")
    drafts = torch.randint(0, 1 << 20, (SLOTS, T - 1), dtype=torch.int32, device="cuda")
    return new_tokens, lens, drafts


def _native_overlap(runner, new_tokens_device, new_tokens_lens_device, next_draft_tokens_device, previous_batch_indices,
                    previous_pos_indices, num_tokens, num_draft_tokens, T, num_extend_requests):
    """``_prepare_tp_inputs``' native overlap branch (image fc6d7acc84 runner.py 3940-4014), verbatim in effect."""
    runner.previous_pos_id_offsets_cuda *= 0
    runner.previous_kv_lens_offsets_cuda *= 0
    P = len(previous_batch_indices)
    if P == 0:
        return
    W = T - 1
    previous_slots = runner.previous_batch_indices_cuda[:P]
    previous_slots.copy_(torch.tensor(previous_batch_indices, dtype=torch.int).pin_memory(), non_blocking=True)
    tokens = new_tokens_device.transpose(0, 1)[previous_slots, :T].flatten()
    runner.input_ids_cuda[num_tokens:num_tokens + P * T].copy_(tokens, non_blocking=True)
    if W > 0:
        runner.draft_tokens_cuda[num_draft_tokens:num_draft_tokens + P * W].copy_(
            next_draft_tokens_device[previous_slots, :W].flatten(), non_blocking=True)
    kv_len_offsets_device = new_tokens_lens_device - T
    runner.previous_pos_indices_cuda[0:P * T].copy_(
        torch.tensor(previous_pos_indices, dtype=torch.int).pin_memory(), non_blocking=True)
    E = num_extend_requests
    runner.previous_pos_id_offsets_cuda[(E - P) * T:E * T].copy_(
        new_tokens_lens_device[runner.previous_pos_indices_cuda[0:P * T]], non_blocking=True)
    runner.previous_kv_lens_offsets_cuda[E - P:E].copy_(kv_len_offsets_device[previous_slots], non_blocking=True)


def _clone(runner):
    return SimpleNamespace(**{k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in vars(runner).items()})


def _manager(requests, capacities, stream=None):
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import IndexMapper

    mapper = IndexMapper(ROWS, 1, 1)
    for rid in (900, 901, 902):  # occupied rows before the step's requests: rows out of order
        mapper.add_new_sequence(rid)
    for rid in requests:
        mapper.add_new_sequence(rid)
    mapper.remove_sequence(901)
    host = torch.randint(0, 5000, (POOLS, ROWS, 2, NBLK), dtype=torch.int32).pin_memory()
    host[torch.rand(host.shape) < 0.15] = -1  # BAD_PAGE_INDEX
    scales = torch.tensor([1, 2, 4], dtype=torch.int32).pin_memory()
    kv_offset = torch.tensor([0, 7, 1000], dtype=torch.int32).pin_memory()
    return SimpleNamespace(
        host_kv_cache_block_offsets=host, sparse_metadata_batch=None, _use_per_layer_page_tables=False,
        max_copy_beam_width=1, kv_cache_type=None, tokens_per_block=TPB, index_mapper=mapper,
        kv_cache_map={rid: SimpleNamespace(capacity=cap) for rid, cap in zip(requests, capacities)},
        _index_scale_ints=scales.tolist(), index_scales=scales, kv_offset=kv_offset,
        _stream=stream or torch.cuda.current_stream())


def _native_blocks(manager, dst, requests):
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device,
    )

    copy_idx = manager.index_mapper.get_copy_index(requests, 0, 1, False)
    copy_batch_block_offsets_to_device(manager.host_kv_cache_block_offsets, dst, copy_idx, manager.index_scales,
                                       manager.kv_offset, torch.cuda.current_stream().cuda_stream)


def _real_source(shadow=False):
    return step_staging.AdpStepInputStaging(1, shadow=shadow)


def _window(source, runner, attn=None):
    attn = attn or SimpleNamespace(padded_num_tokens=None, kv_lens=None)
    return step_staging._ShadowStager(source.staging, source.counts, runner, attn, None, source, source._book) \
        if source.shadow else step_staging._StagedPrepareStager(source.staging, source.counts, runner, attn, None,
                                                                source)


def _overlap_kwargs(gen, P, num_tokens, num_draft_tokens, E):
    new_tokens, lens, drafts = _previous_tensors(gen)
    slots = torch.randperm(SLOTS, generator=gen)[:P].tolist()
    return dict(new_tokens_device=new_tokens, new_tokens_lens_device=lens, next_draft_tokens_device=drafts,
                previous_batch_indices=slots, previous_pos_indices=[s for s in slots for _ in range(T)],
                num_tokens=num_tokens, num_draft_tokens=num_draft_tokens, tokens_per_gen_step=T,
                num_extend_requests=E)


@gpu
@pytest.mark.parametrize("P, num_tokens, E", [(28, 8, 30), (32, 0, 32), (0, 16, 2), (5, 24, 9)])
def test_a_window_writes_the_built_in_words(P, num_tokens, E):
    gen = torch.Generator().manual_seed(P * 131 + num_tokens)
    torch.manual_seed(P)
    runner = _buffers()
    native = _clone(runner)
    source = _real_source()
    source.staging.reset()
    window = _window(source, runner)
    # copies: int32, int64 host -> int32 device, int64 -> int64
    ids = torch.randint(0, 1 << 20, (num_tokens,), dtype=torch.int32)
    pos = torch.randint(0, 1 << 20, (num_tokens + P * T,), dtype=torch.int64)
    slot_map = torch.randint(0, 1 << 40, (P + 3,), dtype=torch.int64)
    slot_dst, slot_native = (torch.zeros(SLOTS, dtype=torch.int64, device="cuda") for _ in range(2))
    for dst, nat, src in ((runner.input_ids_cuda[:num_tokens], native.input_ids_cuda[:num_tokens], ids),
                          (runner.position_ids_cuda[:pos.numel()], native.position_ids_cuda[:pos.numel()], pos),
                          (slot_dst[:P + 3], slot_native[:P + 3], slot_map)):
        if src.numel():
            assert window.copy(dst, src.pin_memory())
            nat.copy_(src.pin_memory(), non_blocking=True)
    kw = _overlap_kwargs(gen, P, num_tokens, 3, E)
    assert window.overlap_inputs(runner, **kw)
    _native_overlap(native, kw["new_tokens_device"], kw["new_tokens_lens_device"], kw["next_draft_tokens_device"],
                    kw["previous_batch_indices"], kw["previous_pos_indices"], num_tokens, 3, T, E)
    # block offsets: 12 requests, capacities cutting the readable columns at 41 blocks
    requests = list(range(1000, 1012))
    caps = [int(c) for c in torch.randint(1, 40 * TPB, (len(requests),), generator=gen)]
    manager = _manager(requests, caps)
    dst = torch.randint(-5, 5, (POOLS, ROWS, 2, NBLK), dtype=torch.int32, device="cuda")
    dst_native = dst.clone()
    assert window.block_offsets(manager, dst, requests, 1, 0, len(requests))
    _native_blocks(manager, dst_native, requests)
    window.end({"input_ids": runner.input_ids_cuda[:num_tokens + P * T],
                "position_ids": runner.position_ids_cuda[:num_tokens + P * T].unsqueeze(0)})
    torch.cuda.synchronize()
    assert window.declined == []
    for name in ("input_ids_cuda", "position_ids_cuda", "draft_tokens_cuda", "previous_pos_id_offsets_cuda",
                 "previous_kv_lens_offsets_cuda", "previous_batch_indices_cuda"):
        assert torch.equal(getattr(runner, name), getattr(native, name)), name
    assert torch.equal(runner.previous_pos_indices_cuda[:P * T], native.previous_pos_indices_cuda[:P * T])
    assert torch.equal(slot_dst, slot_native)
    cols = max(math.ceil(c / TPB) + 1 for c in caps)
    assert window.block_cols == cols
    n = len(requests)
    assert torch.equal(dst[:, :n, :, :cols], dst_native[:, :n, :, :cols])
    # rows beyond the step's: untouched by both
    assert torch.equal(dst[:, n:], dst_native[:, n:])


@gpu
def test_a_manager_copying_on_another_stream_is_declined():
    runner = _buffers()
    source = _real_source()
    source.staging.reset()
    window = _window(source, runner)
    requests = [1000, 1001]
    manager = _manager(requests, [100, 200], stream=torch.cuda.Stream())
    dst = torch.zeros(POOLS, ROWS, 2, NBLK, dtype=torch.int32, device="cuda")
    assert not window.block_offsets(manager, dst, requests, 1, 0, 2)
    assert window.declined == ["block offsets: the manager copies on another stream"]
    assert not window.copy(runner.input_ids_cuda[:4], torch.arange(4, dtype=torch.int32).pin_memory())
    window.end({})


@gpu
@pytest.mark.parametrize("padded", [None, 300])
def test_the_static_input_mirror_declines_under_attention_dp_padding(padded):
    runner = _buffers()
    source = _real_source()
    source.staging.reset()
    attn = SimpleNamespace(padded_num_tokens=padded, kv_lens=None)
    window = _window(source, runner, attn)
    n = 64
    ids = torch.randint(0, 1 << 20, (n,), dtype=torch.int32).pin_memory()
    pos = torch.randint(0, 1 << 20, (n,), dtype=torch.int32).pin_memory()
    assert window.copy(runner.input_ids_cuda[:n], ids) and window.copy(runner.position_ids_cuda[:n], pos)
    window.end({"input_ids": runner.input_ids_cuda[:n], "position_ids": runner.position_ids_cuda[:n].unsqueeze(0)})
    torch.cuda.synchronize()
    static = runner.cuda_graph_runner.shared_static_tensors
    if padded is not None:
        assert window.static_inputs() is None
    else:
        assert window.static_inputs() == (runner.input_ids_cuda.data_ptr(), runner.position_ids_cuda.data_ptr(), n)
        assert torch.equal(static["input_ids"][:n].cpu(), ids) and torch.equal(static["position_ids"][0, :n].cpu(), pos)


@gpu
def test_the_shadow_arm_compares_the_recorded_words():
    gen = torch.Generator().manual_seed(7)
    runner = _buffers()
    source = _real_source(shadow=True)
    requests = list(range(1000, 1010))
    caps = [int(c) for c in torch.randint(1, 30 * TPB, (len(requests),), generator=gen)]
    manager = _manager(requests, caps)
    dst = torch.zeros(POOLS, ROWS, 2, NBLK, dtype=torch.int32, device="cuda")

    def step(corrupt=False, short_capacity=False):
        source.staging.reset()
        kv_lens = torch.tensor([min(c, 5 * TPB) for c in caps], dtype=torch.int32)
        if short_capacity:
            kv_lens[0] = (max(caps) // TPB + 4) * TPB
        attn = SimpleNamespace(padded_num_tokens=None, kv_lens=kv_lens)
        window = _window(source, runner, attn)
        ids = torch.randint(0, 1 << 20, (8,), dtype=torch.int32).pin_memory()
        if not window.copy(runner.input_ids_cuda[:8], ids):  # the call site's native statement
            runner.input_ids_cuda[:8].copy_(ids, non_blocking=True)
        kw = _overlap_kwargs(gen, 20, 8, 0, 20)
        if not window.overlap_inputs(runner, **kw):
            _native_overlap(runner, kw["new_tokens_device"], kw["new_tokens_lens_device"],
                            kw["next_draft_tokens_device"], kw["previous_batch_indices"],
                            kw["previous_pos_indices"], 8, 0, T, 20)
        if not window.block_offsets(manager, dst, requests, 1, 0, len(requests)):
            _native_blocks(manager, dst, requests)
        if corrupt:
            runner.input_ids_cuda[3] += 1
            dst[1, 2, 1, 0] += 1
        window.end({})
        torch.cuda.synchronize()
        return window

    w = step()
    assert w.declined == [] and source._book.mismatches() == 0 and source._book.words > 0
    assert source._book.bound_violations == 0
    step(corrupt=True)
    assert source._book.mismatches() == 2
    step(short_capacity=True)
    assert source._book.bound_violations == 1


def test_the_shell_keeps_head_split_and_forward_rows_with_the_lever_hooks():
    """A prefill model (ctx lever ``ctx_head_split``: ``head_split``) and a decode model (gen levers ``gen_pad_route`` +
    ``step_staging``: ``forward_rows``, ``step_input_stager``, ``sampler_store_writer``) each declare all of their
    fields; a model with all three levers declares all four; the plan's hooks are kept."""
    import dataclasses

    def shell(**text):
        s = object.__new__(modeling.ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8)
        s.llm = SimpleNamespace(model=SimpleNamespace(**text))
        s._runtime_hooks = None
        return s

    sink, rows, stager, writer, admission = object(), object(), object(), object(), object()
    prefill = shell(_d8_head_split=SimpleNamespace(sink=sink))
    assert prefill.runtime_hooks == RuntimeHooks(head_split=sink)
    prefill._runtime_hooks = RuntimeHooks(context_admission=admission)
    assert prefill.runtime_hooks == RuntimeHooks(head_split=sink, context_admission=admission)
    decode = shell(_d8_forward_rows=rows, _d8_runtime_extra={"step_input_stager": stager, "sampler_store_writer": writer})
    assert decode.runtime_hooks == RuntimeHooks(forward_rows=rows, step_input_stager=stager, sampler_store_writer=writer)
    assert decode.runtime_hooks.head_split is None
    both = shell(_d8_head_split=SimpleNamespace(sink=sink), _d8_forward_rows=rows,
                 _d8_runtime_extra={"step_input_stager": stager, "sampler_store_writer": writer})
    hooks = both.runtime_hooks
    assert (hooks.head_split, hooks.forward_rows, hooks.step_input_stager, hooks.sampler_store_writer) == (
        sink, rows, stager, writer)
    assert {f.name for f in dataclasses.fields(RuntimeHooks)} >= {"head_split", "forward_rows", "step_input_stager",
                                                                   "sampler_store_writer"}
