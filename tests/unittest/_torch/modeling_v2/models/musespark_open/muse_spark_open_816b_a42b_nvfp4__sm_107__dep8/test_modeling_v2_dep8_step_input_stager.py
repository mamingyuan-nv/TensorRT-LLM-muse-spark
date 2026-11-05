# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``narrow_block_offsets``: the dep8 target's write-through step-input stager (``runtime``).

What is proven here, one GPU:

* the composition: the fast path, its executor installer (``RuntimeHooks.step_input_stager``)
  and its preconditions, including the engine's stager sites read off the loaded modules;
* the protocol contract (``StepInputStager`` in ``runtime_hooks.py``): the window sets and
  clears itself on the runner and both metadata objects; ``copy`` issues the call site's own
  ``dst.copy_(src, non_blocking=True)`` at the call and takes it; nothing is declined before
  ``block_offsets``; after a decline every later write is declined; ``static_inputs`` is None;
  the window does not open with speculation or on another attention metadata;
* every refusal of the narrow copy (speculative width, per-layer page tables, sparse
  metadata, cross KV, beam search, a subclass's own copy, another table, unpinned sources, a
  request without a cache, graph capture) declines before any side effect on the manager;
* on a real ``KVCacheManagerV2`` at the served max_seq_len 147,456 (two pools: sliding window
  2,048 + full attention, 32 tokens per block, FP8, block reuse with SWA endpoint rewind,
  partial reuse, its own execution stream), a 400-step sequence (context chunks, the two
  DEP8 decode lengths 141,632 / 140,608, CUDA-graph padding dummies, an empty attention-DP
  rank, finished requests and reused prefixes): the stager's copy equals the native
  ``copy_batch_block_offsets`` on the whole device table (written rows on every column, the
  other rows untouched) and a CPU ground truth, at every step; then every batch size 1..32,
  a shrink and a grow, two aliased views of one buffer, capture (declined: the native copy is
  captured), and the launch on the manager's stream;
* the real ``TrtllmAttentionMetadata.prepare`` on that manager, with and without the window:
  the device KV lengths, prompt lengths and block table are equal.

Ported in part from the v1 ``dep8_step_host`` overlay's ``test/test_block_copy.py``.
"""

from __future__ import annotations

import dataclasses
import math
import random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    modeling,
    runtime,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor import runtime_hooks
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


class CapLog:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(message)

    warning = info


class Target:
    """A runner or metadata stand-in: the class attribute the engine declares."""

    step_input_stager = None


def staging():
    return runtime.Dep8StepInputStaging(log=CapLog())


# ==========================================================================
# The composition
# ==========================================================================


def test_the_composition_serves_the_stager_as_an_executor_hook():
    assert "narrow_block_offsets" in modeling.DEP8_PATHS
    assert dispatch._BY_NAME["narrow_block_offsets"].hook == "executor"
    hooks = runtime.make_runtime_hooks(object(), dispatch.plan_of("narrow_block_offsets"))
    assert isinstance(hooks.step_input_stager, runtime.Dep8StepInputStaging)
    assert hooks.context_admission is None and hooks.sampler_store_writer is None
    both = runtime.make_runtime_hooks(
        object(), dispatch.plan_of("narrow_block_offsets", "adp_context_admission")
    )
    assert isinstance(both.step_input_stager, runtime.Dep8StepInputStaging)
    assert isinstance(both.context_admission, runtime.AdpContextAdmission)
    assert [name for name, _ in runtime.EXECUTOR_INSTALLERS] == [
        "adp_context_admission",
        "narrow_block_offsets",
    ]


def test_the_stager_implements_the_engine_protocols():
    for protocol, cls in (
        (runtime_hooks.StepInputStagerSource, runtime.Dep8StepInputStaging),
        (runtime_hooks.StepInputStager, runtime.Dep8StepInputStager),
    ):
        names = {n for n, v in vars(protocol).items() if callable(v) and not n.startswith("_")}
        assert names, protocol
        for name in names:
            assert callable(getattr(cls, name, None)), (cls.__name__, name)


def test_the_stager_preconditions():
    needed = {p for p in dispatch.PRECONDITIONS if "narrow_block_offsets" in p.needed_by}
    assert needed == {
        dispatch.KV_CACHE_MANAGER_V2,
        dispatch.STEP_INPUT_STAGER_SITES,
        dispatch.TRTLLM_ATTENTION_BACKEND,
    }
    assert dispatch.STEP_INPUT_STAGER_SITES.holds(None, None)  # the image's engine


def test_an_engine_without_the_stager_field_or_a_site_fails_the_precondition(monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class NoStagerHooks:
        context_admission: object = None

    with monkeypatch.context() as m:
        m.setattr(runtime_hooks, "RuntimeHooks", NoStagerHooks)
        assert not dispatch.STEP_INPUT_STAGER_SITES.holds(None, None)
    for i, (module, qualname, _) in enumerate(dispatch._STEP_INPUT_STAGER_SITES):
        sites = list(dispatch._STEP_INPUT_STAGER_SITES)
        sites[i] = (module, qualname, ".no_such_call_site(")
        with monkeypatch.context() as m:
            m.setattr(dispatch, "_STEP_INPUT_STAGER_SITES", tuple(sites))
            assert not dispatch.STEP_INPUT_STAGER_SITES.holds(None, None), module
    assert dispatch.STEP_INPUT_STAGER_SITES.holds(None, None)


# ==========================================================================
# The window: protocol contract (no device work)
# ==========================================================================


def trtllm_metadata():
    """A real ``TrtllmAttentionMetadata`` instance (no buffers: the window only marks it)."""
    return object.__new__(TrtllmAttentionMetadata)


def test_the_window_sets_and_clears_itself_and_stages_no_static_inputs():
    source = staging()
    for close in ("end", "discard"):
        runner, md = Target(), trtllm_metadata()
        window = source.begin_if_eligible(
            runner, None, md, None, None, graph_replay=True, is_dummy=False,
            enable_spec_decode=False, promoted=False,
        )
        assert isinstance(window, runtime.Dep8StepInputStager)
        assert runner.step_input_stager is window and md.step_input_stager is window
        assert window.static_inputs() is None
        if close == "end":
            window.end({})
        else:
            window.discard()
        assert runner.step_input_stager is None and md.step_input_stager is None
    assert source.counts["windows"] == 2
    assert TrtllmAttentionMetadata.step_input_stager is None  # never set on the class


def test_the_window_opens_on_dummy_eager_and_promoted_steps_too():
    for kw in (dict(is_dummy=True), dict(graph_replay=True), dict(promoted=True)):
        md = trtllm_metadata()
        source = staging()
        window = source.begin_if_eligible(
            None, None, md, None, None,
            **dict(dict(graph_replay=False, is_dummy=False, enable_spec_decode=False, promoted=False), **kw),
        )
        assert window is not None, kw
        window.end({})


def test_the_window_does_not_open_with_speculation_or_on_another_metadata():
    class OwnPrepare(TrtllmAttentionMetadata):
        def prepare(self):  # a backend whose prepare is not the one the stager is written for
            return None

    cases = [
        ("speculative decoding", trtllm_metadata(), None, True),
        ("speculative metadata", trtllm_metadata(), object(), False),
        ("attention metadata SimpleNamespace", SimpleNamespace(), None, False),
        ("attention metadata OwnPrepare", object.__new__(OwnPrepare), None, False),
    ]
    for reason, md, spec, spec_on in cases:
        source = staging()
        runner = Target()
        window = source.begin_if_eligible(
            runner, None, md, spec, None, graph_replay=True, is_dummy=False,
            enable_spec_decode=spec_on, promoted=False,
        )
        assert window is None and runner.step_input_stager is None, reason
        assert source.counts[f"declined: window: {reason}"] == 1, dict(source.counts)
        assert any(reason in line for line in source._log.lines), source._log.lines


class RecordingTensor:
    """A destination that records the statement issued on it."""

    def __init__(self):
        self.calls = []

    def copy_(self, src, non_blocking=False):
        self.calls.append((src, non_blocking))
        return self


def window_on(md=None):
    md = md if md is not None else SimpleNamespace()
    return runtime.Dep8StepInputStager(staging(), Target(), md, None), md


def test_copy_issues_the_call_sites_statement_at_the_call():
    window, _ = window_on()
    src = object()
    dst = RecordingTensor()
    assert window.copy(dst, src) is True
    assert dst.calls == [(src, True)]  # dst.copy_(src, non_blocking=True), once, now
    real_dst = torch.zeros(6, dtype=torch.int32)
    real_src = torch.arange(6, dtype=torch.int32)
    assert window.copy(real_dst, real_src) is True
    assert torch.equal(real_dst, real_src)
    assert window.declined is None  # nothing declined before block_offsets


def test_overlap_inputs_is_declined_and_so_is_every_later_write():
    window, _ = window_on()
    assert window.overlap_inputs(None, num_tokens=1) is False
    assert window.declined.startswith("overlap inputs")
    dst = RecordingTensor()
    assert window.copy(dst, object()) is False and dst.calls == []
    assert window.block_offsets(None, None, [1], 1, 0, 1) is False


# ==========================================================================
# block_offsets: every refusal declines before any side effect (one GPU)
# ==========================================================================


WIDTH = 16  # block columns of the stand-in manager


class SideEffects:
    def __init__(self):
        self.calls = []


def stand_in_manager(effects, rows=8, cls=KVCacheManagerV2, stream=None):
    """A ``KVCacheManagerV2`` (its class, not built) with the plain-path state the narrow copy
    reads, small pinned tables, and recorders on the two calls with side effects."""
    manager = object.__new__(cls)
    manager.sparse_metadata_batch = None
    manager._use_per_layer_page_tables = False
    manager.kv_cache_type = CacheTypeCpp.SELF
    manager.tokens_per_block = 32
    host = torch.full((2, rows, 2, WIDTH), -1, dtype=torch.int32)
    host[:, :, :, :3] = torch.arange(2 * rows * 2 * 3, dtype=torch.int32).view(2, rows, 2, 3) + 7
    manager.host_kv_cache_block_offsets = host.pin_memory()
    manager.index_scales = torch.tensor([2, 2], dtype=torch.int32).pin_memory()
    manager.kv_offset = torch.tensor([1, 1], dtype=torch.int32).pin_memory()
    manager._stream = stream if stream is not None else torch.cuda.current_stream()
    manager.kv_cache_map = {10: SimpleNamespace(num_blocks=3), 11: SimpleNamespace(num_blocks=2)}
    copy_index = torch.tensor([0, 1], dtype=torch.int32).pin_memory()

    def get_copy_index(request_ids, num_contexts, beam_width, replicate):
        effects.calls.append(("get_copy_index", list(request_ids), num_contexts, beam_width, replicate))
        return copy_index[: len(request_ids)]

    manager.index_mapper = SimpleNamespace(get_copy_index=get_copy_index)
    manager._publish_sparse_metadata = lambda: effects.calls.append(("publish",))
    return manager


def plain_metadata(dst, kv_lens=(96, 64)):
    return SimpleNamespace(
        kv_cache_block_offsets=dst,
        kv_lens=torch.tensor(list(kv_lens) + [0] * 6, dtype=torch.int32),
        draft_kv_cache_manager=None,
        is_spec_decoding_enabled=False,
        kv_cache_params=SimpleNamespace(num_extra_kv_tokens=0),
        runtime_features=None,
    )


class OwnCopy(KVCacheManagerV2):
    def copy_batch_block_offsets(self, *args, **kwargs):  # a subclass's own copy
        raise AssertionError("not called")


def _mutations():
    """(case id, mutate(manager, md, dst) -> optional call overrides, expected reason)."""

    def setter(obj_name, attr, value):
        def mutate(manager, md, dst):
            obj = {"manager": manager, "md": md}[obj_name]
            setattr(obj, attr, value)

        return mutate

    def unpin(name):
        def mutate(manager, md, dst):
            pinned = getattr(manager, name)
            pageable = torch.tensor(pinned.tolist(), dtype=pinned.dtype)
            assert not pageable.is_pinned()
            setattr(manager, name, pageable)

        return mutate

    return [
        ("sparse metadata", setter("manager", "sparse_metadata_batch", object()), "sparse metadata"),
        ("per-layer page tables", setter("manager", "_use_per_layer_page_tables", True), "per-layer"),
        ("cross KV", setter("manager", "kv_cache_type", CacheTypeCpp.CROSS), "cross KV"),
        ("draft KV manager", setter("md", "draft_kv_cache_manager", object()), "speculative"),
        ("spec decoding", setter("md", "is_spec_decoding_enabled", True), "speculative"),
        (
            "extra KV tokens",
            setter("md", "kv_cache_params", SimpleNamespace(num_extra_kv_tokens=1)),
            "speculative",
        ),
        (
            "draft tokens",
            setter("md", "runtime_features", SimpleNamespace(has_speculative_draft_tokens=True)),
            "speculative",
        ),
        ("no tokens_per_block", setter("manager", "tokens_per_block", 0), "tokens_per_block"),
        ("unpinned host table", unpin("host_kv_cache_block_offsets"), "pinned int32"),
        ("unpinned scales", unpin("index_scales"), "pinned int32"),
        ("unpinned offsets", unpin("kv_offset"), "pinned int32"),
        ("another table", setter("md", "kv_cache_block_offsets", None), "other than the window"),
        ("missing KV cache", lambda manager, md, dst: manager.kv_cache_map.pop(11), "without a KV cache"),
    ]


@requires_cuda
@pytest.mark.parametrize("case, mutate, reason", _mutations(), ids=[m[0] for m in _mutations()])
def test_a_refused_copy_declines_before_any_side_effect(case, mutate, reason):
    effects = SideEffects()
    manager = stand_in_manager(effects)
    dst = torch.full((2, 4, 2, WIDTH), 5, dtype=torch.int32, device="cuda")
    md = plain_metadata(dst)
    mutate(manager, md, dst)
    window = runtime.Dep8StepInputStager(staging(), Target(), md, None)
    before = dst.clone()
    assert window.block_offsets(manager, dst, [10, 11], 1, 0, 2) is False
    torch.cuda.synchronize()
    assert reason in window.declined, (case, window.declined)
    assert effects.calls == [], effects.calls  # nothing issued: the native method runs it all
    assert torch.equal(dst, before)
    out = RecordingTensor()
    assert window.copy(out, object()) is False and out.calls == []  # declined after the decline


@requires_cuda
def test_beam_search_a_subclass_copy_and_another_layout_decline():
    for case in ("beam", "subclass", "layout"):
        effects = SideEffects()
        manager = stand_in_manager(effects, cls=OwnCopy if case == "subclass" else KVCacheManagerV2)
        width = WIDTH - 4 if case == "layout" else WIDTH
        dst = torch.zeros((2, 4, 2, width), dtype=torch.int32, device="cuda")
        window = runtime.Dep8StepInputStager(staging(), Target(), plain_metadata(dst), None)
        beam = 2 if case == "beam" else 1
        assert window.block_offsets(manager, dst, [10, 11], beam, 0, 2) is False, case
        assert effects.calls == [], (case, effects.calls)


@requires_cuda
def test_a_copy_under_capture_is_declined():
    effects = SideEffects()
    side = torch.cuda.Stream()
    manager = stand_in_manager(effects, stream=side)
    dst = torch.zeros((2, 4, 2, WIDTH), dtype=torch.int32, device="cuda")
    window = runtime.Dep8StepInputStager(staging(), Target(), plain_metadata(dst), None)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        assert window.block_offsets(manager, dst, [10, 11], 1, 0, 2) is False
        dst.add_(1)  # a captured op, so the graph is not empty
    assert window.declined == "CUDA-graph capture" and effects.calls == []


@requires_cuda
def test_the_accepted_copy_is_the_native_method_step_by_step():
    """publish, copy index (no cross replication), the narrow kernel; the native bytes."""
    effects = SideEffects()
    manager = stand_in_manager(effects)
    dst = torch.full((2, 4, 2, WIDTH), 77, dtype=torch.int32, device="cuda")
    source = staging()
    window = runtime.Dep8StepInputStager(source, Target(), plain_metadata(dst), None)
    assert window.block_offsets(manager, dst, [10, 11], 1, 1, 2) is True
    torch.cuda.synchronize()
    assert effects.calls == [("publish",), ("get_copy_index", [10, 11], 1, 1, False)]
    host = manager.host_kv_cache_block_offsets
    want = torch.full_like(dst, 77)
    pages = host[:, :2, 0, :].to(torch.int64)
    bad = pages == -1
    want[:, :2, 0, :] = torch.where(bad, 0, pages * 2).to(torch.int32).cuda()
    want[:, :2, 1, :] = torch.where(bad, 0, pages * 2 + 1).to(torch.int32).cuda()
    assert torch.equal(dst, want)
    assert source.counts["narrow copies"] == 1
    assert any("narrow_block_offsets in use: 2 rows of 2 pools, 3 of 16" in l for l in source._log.lines)


# ==========================================================================
# A real KVCacheManagerV2 at the served max_seq_len (ported from the v1 overlay's test)
# ==========================================================================

TPB = 32
MAX_SEQ = 147456
WINDOW = 2048
LAYER_TYPES = ["s", "f", "s", "s", "s", "f", "s", "s"]
MAX_BATCH = 32
DUMMY_ID = (1 << 64) - 1


@pytest.fixture(scope="module")
def manager():
    import tensorrt_llm.bindings
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    assert torch.cuda.is_available(), "the real KV cache manager needs a CUDA device"
    stream = torch.cuda.Stream()  # the manager's execution stream differs from the current one
    mgr = KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=True,
            enable_partial_reuse=True,
            max_tokens=3_000_000,
            max_attention_window=[WINDOW if t == "s" else MAX_SEQ for t in LAYER_TYPES],
            block_reuse_config=BlockReuseConfig(policy="all_reusable", swa_endpoint_rewind_tokens=1024),
            max_util_for_resume=0.99,
        ),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=len(LAYER_TYPES),
        num_kv_heads=1,
        head_dim=128,
        tokens_per_block=TPB,
        max_seq_len=MAX_SEQ,
        max_batch_size=MAX_BATCH,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=tensorrt_llm.bindings.DataType.FP8,
        vocab_size=202048,
        enable_stats=False,
        execution_stream=stream,
    )
    assert mgr.num_pools == 2 and not mgr._use_per_layer_page_tables and mgr.sparse_metadata_batch is None
    assert mgr.max_blocks_per_seq == 4612, mgr.max_blocks_per_seq  # the served table width
    assert mgr._stream is stream
    yield mgr
    mgr.shutdown()


def garbage_tables(mgr, rows=MAX_BATCH, seed=0, base=None):
    """Two equal device tables of garbage (views of uint8 roots, like Buffers.get_buffer)."""
    shape = [mgr.num_pools, rows, 2, mgr.max_blocks_per_seq]
    nbytes = math.prod(shape) * 4
    gen = torch.Generator(device="cuda").manual_seed(seed)
    fill = torch.randint(-(2**31), 2**31 - 1, shape, generator=gen, device="cuda", dtype=torch.int32)
    out = []
    for root in base or (None, None):
        root = torch.empty(nbytes, dtype=torch.uint8, device="cuda") if root is None else root
        view = root[:nbytes].view(torch.int32).view(shape)
        view.copy_(fill)
        out.append((root, view))
    torch.cuda.synchronize()  # the copies under test run on the manager's own stream
    return out


class Copier:
    """The native copy into one table and the stager's into the other, from equal contents."""

    def __init__(self, mgr):
        self.mgr = mgr
        self.source = staging()
        self.host_equal = 0

    def both(self, rids, num_contexts, kv_lens, dref, dnew):
        mgr = self.mgr
        num_seqs = len(rids)
        mgr.copy_batch_block_offsets(
            dref, rids, 1, num_contexts, num_seqs, max_blocks=math.ceil(max(kv_lens) / TPB)
        )
        md = plain_metadata(dnew, kv_lens=())
        md.kv_lens = torch.tensor(kv_lens, dtype=torch.int32)
        window = runtime.Dep8StepInputStager(self.source, Target(), md, None)
        taken = window.block_offsets(mgr, dnew, rids, 1, num_contexts, num_seqs)
        window.end({})
        mgr._stream.synchronize()
        torch.cuda.synchronize()
        # The CPU ground truth from the pinned host table, independent of both kernels.
        idx = mgr.index_mapper.get_copy_index(rids, num_contexts, 1, False).tolist()
        h = mgr.host_kv_cache_block_offsets[:, idx, 0, :].to(torch.int64)
        sc = mgr.index_scales.to(torch.int64).view(-1, 1, 1)
        ko = mgr.kv_offset.to(torch.int64).view(-1, 1, 1)
        bad = h == -1
        k = torch.where(bad, 0, (h * sc).to(torch.int32).to(torch.int64))
        v = torch.where(bad, 0, (h * sc + ko).to(torch.int32).to(torch.int64))
        truth = torch.stack([k, v], dim=2).to(torch.int32)
        self.host_equal += bool(torch.equal(dnew[:, :num_seqs].cpu(), truth))
        return taken, bool(torch.equal(dref, dnew))


@requires_cuda
def test_a_real_manager_step_sequence_equals_the_native_copy(manager):
    mgr = manager
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    rng = random.Random(1234)
    (_, dref), (_, dnew) = garbage_tables(mgr, seed=1)
    copier = Copier(mgr)
    prefixes = [[rng.randrange(1, 200000) for _ in range(n)] for n in (3000, 5000, 7300)]
    next_id = [1]

    def make_request(prompt_len, osl):
        pre = rng.choice(prefixes + [[]])
        toks = (pre + [rng.randrange(1, 200000) for _ in range(prompt_len)])[:prompt_len]
        r = LlmRequest(
            request_id=next_id[0],
            max_new_tokens=osl,
            input_tokens=toks,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        next_id[0] += 1
        r._osl, r._gen = osl, 0
        return r

    waiting = [make_request(141_632, 70), make_request(139_008 + 1_600, 90)]  # the DEP8 decode lengths
    waiting += [
        make_request(rng.choice([1600, 2049, 4000, 8192, 9000, 12345, 16384, 20000]), rng.randint(20, 160))
        for _ in range(40)
    ]
    ctx_reqs, gen_reqs = [], []
    dummy = mgr.add_dummy_requests([DUMMY_ID], is_gen=True)[0]  # CUDA-graph padding dummy
    steps = equal = taken = 0
    failures = []
    for step in range(400):
        while waiting and len(ctx_reqs) < 2 and len(ctx_reqs) + len(gen_reqs) < MAX_BATCH - 1:
            r = waiting.pop(0)
            if not mgr.prepare_context(r):
                waiting.insert(0, r)
                break
            ctx_reqs.append(r)
        batch = ScheduledRequests()
        kv_lens, rids = [], []
        for r in ctx_reqs:
            r.context_chunk_size = min(8192, r.context_remaining_length)
            assert mgr.resize_context(r, r.context_chunk_size), "resize_context"
            batch.append_context_request(r)
            rids.append(r.py_request_id)
            kv_lens.append(r.context_current_position + r.context_chunk_size)
        for r in gen_reqs:
            assert mgr.try_allocate_generation(r), "try_allocate_generation"
            batch.append_generation_request(r)
            rids.append(r.py_request_id)
            kv_lens.append(r.get_num_tokens(0))
        num_contexts = len(ctx_reqs)
        if num_contexts == 0 and gen_reqs and step % 3 == 0:  # CUDA-graph padding
            target = min(MAX_BATCH, len(gen_reqs) + 1 + step % 4)
            for _ in range(target - len(gen_reqs)):
                rids.append(dummy.py_request_id)
                kv_lens.append(dummy.get_num_tokens(0))
        if not rids:  # an attention-DP rank with no work: the ADP dummy alone
            rids, kv_lens = [dummy.py_request_id], [dummy.get_num_tokens(0)]
        mgr.prepare_resources(batch)
        ok_taken, ok = copier.both(rids, num_contexts, kv_lens, dref, dnew)
        steps += 1
        equal += ok
        taken += ok_taken
        if not (ok and ok_taken):
            failures.append(dict(step=step, num_seqs=len(rids), num_contexts=num_contexts, taken=ok_taken))
        for r in list(ctx_reqs):
            r.move_to_next_context_chunk()
        mgr.update_context_resources(batch)
        for r in list(ctx_reqs):
            if r.context_remaining_length == 0:
                ctx_reqs.remove(r)
                r.state = LlmRequestState.GENERATION_IN_PROGRESS
                r.add_new_token(rng.randrange(1, 200000), 0)
                gen_reqs.append(r)
        for r in batch.generation_requests:
            r.add_new_token(rng.randrange(1, 200000), 0)
            r._gen += 1
        mgr.update_resources(batch)
        for r in list(gen_reqs):
            if r._gen >= r._osl:
                gen_reqs.remove(r)
                r.state = LlmRequestState.GENERATION_COMPLETE
                mgr.free_resources(r)
                if rng.random() < 0.7:  # a follow-up turn re-sends a prefix: block reuse
                    waiting.append(make_request(rng.choice([3000, 5000, 7300, 9001]), rng.randint(20, 120)))
        if not waiting and not ctx_reqs and not gen_reqs:
            break
    print(f"sequence: {steps} steps, {equal} equal, {taken} narrow, host truth {copier.host_equal}")
    assert steps >= 100 and not failures, failures[:5]
    assert equal == taken == copier.host_equal == steps
    assert copier.source.counts["narrow copies"] == steps
    assert not [k for k in copier.source.counts if k.startswith("declined")], copier.source.counts

    # Every batch size 1..32 from the live requests, padded with the dummy.
    live = [r.py_request_id for r in gen_reqs] or [dummy.py_request_id]
    for n in range(1, MAX_BATCH + 1):
        rids = (live + [dummy.py_request_id] * n)[:n]
        kvl = [mgr.kv_cache_map[i].capacity for i in rids]
        assert copier.both(rids, 0, kvl, dref, dnew) == (True, True), n
    # A long row, then short rows only (the stale wide columns), then both, then short again.
    longest = max(live, key=lambda i: mgr.kv_cache_map[i].num_blocks)
    for rids in ([longest], [dummy.py_request_id] * 5, [longest, dummy.py_request_id], [dummy.py_request_id]):
        kvl = [mgr.kv_cache_map[i].capacity for i in rids]
        assert copier.both(rids, 0, kvl, dref, dnew) == (True, True), rids
    # Two views of one buffer with different row counts, alternating (the graph metadata's).
    (root_ref, _), (root_new, _) = garbage_tables(mgr, seed=2)
    (_, ref8), (_, new8) = garbage_tables(mgr, rows=8, seed=3, base=(root_ref, root_new))
    (_, ref32), (_, new32) = garbage_tables(mgr, rows=32, seed=4, base=(root_ref, root_new))
    for dr, dn in ((ref8, new8), (ref32, new32), (ref8, new8), (ref32, new32)):
        rids = live[:5]
        kvl = [mgr.kv_cache_map[i].capacity for i in rids]
        assert copier.both(rids, 0, kvl, dr, dn) == (True, True)
        assert torch.equal(root_ref, root_new)


@requires_cuda
def test_a_real_manager_copy_runs_on_the_managers_stream_and_capture_declines(manager):
    mgr = manager
    rids = [9001, 9002]
    requests = mgr.add_dummy_requests(rids, token_nums=[141632, 1600], is_gen=True)
    try:
        (_, dref), (_, dnew) = garbage_tables(mgr, rows=8, seed=7)
        sentinel = dnew.clone()
        kvl = [141632, 1600]
        md = plain_metadata(dnew, kv_lens=kvl)
        # Hold the manager's stream; the current stream stays free.
        with torch.cuda.stream(mgr._stream):
            torch.cuda._sleep(200_000_000)
        window = runtime.Dep8StepInputStager(staging(), Target(), md, None)
        assert window.block_offsets(mgr, dnew, rids, 1, 0, 2) is True
        torch.cuda.current_stream().synchronize()
        early = dnew.cpu()  # read on the current stream while the manager's stream sleeps
        mgr._stream.synchronize()
        assert torch.equal(early, sentinel.cpu()), "the copy ran on the current stream"
        mgr.copy_batch_block_offsets(dref, rids, 1, 0, 2, max_blocks=math.ceil(141632 / TPB))
        mgr._stream.synchronize()
        assert torch.equal(dref, dnew)
        # Under capture the window declines; the native copy is the one captured.
        window = runtime.Dep8StepInputStager(staging(), Target(), md, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=mgr._stream):
            assert window.block_offsets(mgr, dnew, rids, 1, 0, 2) is False
            mgr.copy_batch_block_offsets(dnew, rids, 1, 0, 2)
        assert window.declined == "CUDA-graph capture"
        dnew[:, :2].fill_(12345)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(dref, dnew)
    finally:
        for request in requests:
            mgr.free_resources(request)


@requires_cuda
def test_the_real_metadata_prepare_is_unchanged_by_the_window(manager):
    """``TrtllmAttentionMetadata.prepare`` on the real manager, natively and inside the window:
    the call sites' device writes (prompt and KV lengths, the block table) are equal."""
    from tensorrt_llm._torch.metadata import KVCacheParams

    mgr = manager
    cases = {
        "decode": (list(range(9101, 9107)), [141632, 140608, 1600, 2049, 33, 1], True),
        "context": (list(range(9201, 9204)), [1600, 1600, 999], False),
    }
    for name, (rids, tokens, is_gen) in cases.items():
        requests = mgr.add_dummy_requests(rids, token_nums=tokens, is_gen=is_gen)
        try:

            def build():
                cached = [t - 1 for t in tokens] if is_gen else [0] * len(tokens)
                return TrtllmAttentionMetadata(
                    seq_lens=torch.tensor([1] * len(tokens) if is_gen else tokens, dtype=torch.int32),
                    num_contexts=0 if is_gen else len(tokens),
                    kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached),
                    kv_cache_manager=mgr,
                    request_ids=rids,
                    prompt_lens=[t - 1 for t in tokens] if is_gen else tokens,
                    max_num_requests=MAX_BATCH,
                    max_num_tokens=8192,
                )

            native_md, staged_md = build(), build()
            gen = torch.Generator(device="cuda").manual_seed(11)
            fill = torch.randint(
                -(2**31), 2**31 - 1, native_md.kv_cache_block_offsets.shape, generator=gen,
                device="cuda", dtype=torch.int32,
            )
            native_md.kv_cache_block_offsets.copy_(fill)
            staged_md.kv_cache_block_offsets.copy_(fill)
            native_md.prepare()
            source = staging()
            window = source.begin_if_eligible(
                Target(), None, staged_md, None, None, graph_replay=False, is_dummy=False,
                enable_spec_decode=False, promoted=False,
            )
            assert window is not None
            try:
                staged_md.prepare()
            finally:
                window.end({})
            assert staged_md.step_input_stager is None
            mgr._stream.synchronize()
            torch.cuda.synchronize()
            n = len(tokens)
            assert window.declined is None, window.declined
            assert source.counts["narrow copies"] == 1, dict(source.counts)
            assert torch.equal(native_md.kv_lens_cuda[:n], staged_md.kv_lens_cuda[:n]), name
            assert torch.equal(native_md.prompt_lens_cuda[:n], staged_md.prompt_lens_cuda[:n]), name
            assert torch.equal(native_md.kv_cache_block_offsets, staged_md.kv_cache_block_offsets), name
        finally:
            for request in requests:
                mgr.free_resources(request)
