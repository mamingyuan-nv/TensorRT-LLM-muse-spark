# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""prefix_trace: the opt-in per-request prefix-reuse line of the dep8 KV cache manager.

Off (the default) nothing is installed and the mixin forwards ``prepare_context_cache``; on, one line per first-chunk
reuse claim with the attention-DP rank, a conversation digest, prompt / claim limit / reused / raw-match tokens, on
both the unpaired path (``prepare_context``) and the scheduler's paired DFlash path (``prepare_context_cache`` called
directly), never for later chunks, dummy requests, refused claims, draft or estimation managers. The executor gets the
trace through ``kv_slot_colocate``'s class when that fast path is engaged and through the trace's own class hook
otherwise. The call graph the hook relies on is read from the image's manager and scheduler. No GPU required.
"""

import inspect
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    runtime,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate import (  # noqa: E501
    KvSlotColocate,
    async_onboard,
    optin,
    prefix_trace,
    refusal_backoff,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate.manager import (  # noqa: E501
    KvColocateMixin,
    colocated_class,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

pytestmark = pytest.mark.cpu_only


class _FakeKvCache:
    def __init__(self, raw):
        self._raw = raw

    def _get_num_reusable_tokens_before_pruning(self):
        return self._raw


class _FakeManager:
    """Mirrors KVCacheManagerV2's two entry points: ``prepare_context_cache`` claims (capped by the limit) and returns
    the claim or None; ``prepare_context`` calls it and settles the cursor."""

    def __init__(self, reuse=4096, raw=9000, admit=True, is_draft=False, estimating=False, tp_rank=3):
        self.calls = 0
        self.reuse, self.raw, self.admit = reuse, raw, admit
        self.is_draft, self.is_estimating_kv_cache = is_draft, estimating
        self.mapping = SimpleNamespace(tp_rank=tp_rank)
        self.kv_cache_map = {}

    def prepare_context_cache(self, req, reuse_limit=None):
        self.calls += 1
        if not self.admit:
            return None
        self.kv_cache_map[req.py_request_id] = _FakeKvCache(self.raw)
        return self.reuse if reuse_limit is None else min(self.reuse, reuse_limit)

    def prepare_context(self, req):
        reused = self.prepare_context_cache(req, None)
        if reused is None:
            return False
        req.context_current_position = reused
        return True


class _Traced(prefix_trace.PrefixTraceMixin, _FakeManager):
    pass


def _req(rid=7, conv="session-a", first=True, dummy=False):
    params = SimpleNamespace(conversation_id=conv) if conv is not None else None
    return SimpleNamespace(py_request_id=rid, py_conversation_params=params, prompt_len=20000,
                           context_current_position=0, is_first_context_chunk=first, is_dummy_request=dummy)


@pytest.fixture
def lines(monkeypatch):
    out = []
    monkeypatch.setattr(prefix_trace.logger, "info", lambda msg, *a, **k: out.append(msg))
    return out


def _trace_lines(lines):
    return [m for m in lines if "dep8 prefix_trace rid=" in m]


def test_off_by_default_forwards_and_logs_nothing(monkeypatch, lines):
    monkeypatch.delenv(prefix_trace.ENV, raising=False)
    m = _Traced()
    req = _req()
    assert m.prepare_context(req) is True and req.context_current_position == 4096
    assert m.prepare_context_cache(_req(rid=8), 1024) == 1024
    assert m.calls == 2 and lines == []


def test_on_unpaired_path_logs_one_line_and_the_init_line(monkeypatch, lines):
    monkeypatch.setenv(prefix_trace.ENV, "1")
    m = _Traced()
    assert lines == ["[musespark_open] dep8 prefix_trace on: _Traced rank=3"]
    assert m.prepare_context(_req()) is True
    (line,) = _trace_lines(lines)
    assert "dep8 prefix_trace rid=7 rank=3" in line
    assert f"conv={prefix_trace.conversation_digest(_req())}" in line
    assert "prompt=20000 lim=- reused=4096 raw=9000" in line
    assert "session-a" not in line  # the id itself is never logged


def test_on_paired_dflash_path_logs_the_direct_claim(monkeypatch, lines):
    # scheduler_v2._prepare_context_pair: target.prepare_context_cache(req, draft_reuse), no prepare_context.
    monkeypatch.setenv(prefix_trace.ENV, "1")
    m = _Traced()
    assert m.prepare_context_cache(_req(), 2048) == 2048
    (line,) = _trace_lines(lines)
    assert "prompt=20000 lim=2048 reused=2048 raw=9000" in line


def test_on_skips_later_chunks_dummies_refusals_drafts_and_estimation(monkeypatch, lines):
    monkeypatch.setenv(prefix_trace.ENV, "1")
    m = _Traced()
    m.prepare_context(_req(first=False))
    m.prepare_context_cache(_req(dummy=True), 512)
    _Traced(admit=False).prepare_context(_req())
    _Traced(is_draft=True).prepare_context_cache(_req(), 512)
    _Traced(estimating=True).prepare_context(_req())
    assert _trace_lines(lines) == []
    assert len(lines) == 2  # the init lines of the two target managers only


def test_digest_without_a_conversation():
    assert prefix_trace.conversation_digest(_req(conv=None)) == "-"
    assert len(prefix_trace.conversation_digest(_req())) == 10


def test_the_hook_sits_on_the_entry_point_both_admission_paths_use():
    params = list(inspect.signature(KVCacheManagerV2.prepare_context_cache).parameters)
    assert params[:3] == ["self", "req", "reuse_limit"]
    assert "self.prepare_context_cache(" in inspect.getsource(KVCacheManagerV2.prepare_context)
    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2

    pair = inspect.getsource(scheduler_v2.KVCacheV2Scheduler._prepare_context_pair)
    assert "self.kv_cache_manager.prepare_context_cache(" in pair


def test_the_classes_compose_the_trace():
    cls = colocated_class(KVCacheManagerV2)
    assert issubclass(cls, KVCacheManagerV2) and issubclass(cls, KvColocateMixin)
    assert cls.__mro__[1] is prefix_trace.PrefixTraceMixin
    opt = optin.optin_class(KVCacheManagerV2)
    assert opt.__mro__[1:4] == (
        prefix_trace.PrefixTraceMixin, refusal_backoff.RefusalBackoffMixin, async_onboard.AsyncOnboardMixin
    )
    assert opt.__mro__[4] is KVCacheManagerV2
    assert optin.optin_class(KVCacheManagerV2) is opt
    hook = optin.OptInClass()
    assert hook(KVCacheManagerV2, None) is opt

    class Other:
        pass

    assert hook(Other, None) is Other


def test_the_runtime_hooks_install_the_trace_only_when_on(monkeypatch):
    monkeypatch.delenv(prefix_trace.ENV, raising=False)
    monkeypatch.delenv(async_onboard.ENV, raising=False)
    monkeypatch.delenv(refusal_backoff.ENV, raising=False)
    off = runtime.make_runtime_hooks(object(), dispatch.plan_of("adp_context_admission"))
    assert off.kv_cache_manager_class is None and off.context_admission is not None
    assert runtime.make_runtime_hooks(object(), dispatch.NO_PATHS) is None

    monkeypatch.setenv(prefix_trace.ENV, "1")
    on = runtime.make_runtime_hooks(object(), dispatch.plan_of("adp_context_admission"))
    assert isinstance(on.kv_cache_manager_class, optin.OptInClass)
    assert on.context_admission is not None
    alone = runtime.make_runtime_hooks(object(), dispatch.NO_PATHS)
    assert isinstance(alone.kv_cache_manager_class, optin.OptInClass)
    colo = runtime.make_runtime_hooks(object(), dispatch.plan_of("kv_slot_colocate"))
    assert isinstance(colo.kv_cache_manager_class, KvSlotColocate)  # its class already carries the mixin


def test_the_image_sequence_cache_has_the_raw_match_accessor():
    # raw= reads it; the image's hybrid manager calls it on the same class (mamba_cache_manager._PrefixReuseDiagnostics).
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    assert callable(getattr(_KVCache, "_get_num_reusable_tokens_before_pruning", None))
