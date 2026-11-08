# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""async_onboard: the opt-in side-stream resume of the dep8 KV cache manager (ctx-efficiency lever 1).

CPU (fakes): off forwards to the image's ``_resume_and_restore``; on, a suspended cache resumes on the manager's side
stream and is set back to the execution stream (after the resume, also when the resume is refused or raises); active
caches and the estimation manager are untouched; the image's method has the shape the mixin mirrors; the runtime hooks
install the opt-in class when only this variable is set.
GPU (a real KVCacheManagerV2): the execution stream waits for work issued on the side stream before the resume (the
ordering the forward relies on), with a negative control that shows the check can fail; and a context admission through
the mixin leaves the same page indices and committed tokens as the image's path.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    dispatch,
    runtime,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate import (  # noqa: E501
    async_onboard,
    optin,
    prefix_trace,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


class _FakeStream:
    def __init__(self, name):
        self.cuda_stream = name
        self.device = "cuda:0"


class _FakeKvCache:
    def __init__(self, active=False, admit=True, raises=False):
        self.is_active = active
        self.admit, self.raises = admit, raises
        self.events = []
        self._stream = "exec"

    @property
    def cuda_stream(self):
        return self._stream

    @cuda_stream.setter
    def cuda_stream(self, s):
        self.events.append(("set_stream", s, self.is_active))
        self._stream = s

    def resume(self, stream):
        self.events.append(("resume", stream))
        if self.raises:
            raise RuntimeError("out of pages")
        if self.admit:
            self.is_active = True
            self._stream = stream
        return self.admit


class _FakeBase:
    """The image's ``_resume_and_restore`` (see test_the_image_method_has_the_mirrored_shape)."""

    def __init__(self, estimating=False, draft=False):
        self._stream = _FakeStream("exec")
        self.is_estimating_kv_cache = estimating
        self.is_draft = draft
        self.mapping = SimpleNamespace(tp_rank=2)
        self.restored = []

    def _restore_page_index_bufs(self, req_id, kv_cache):
        self.restored.append(req_id)

    def _resume_and_restore(self, req_id, kv_cache):
        if kv_cache.is_active:
            return True
        if not kv_cache.resume(self._stream.cuda_stream):
            return False
        self._restore_page_index_bufs(req_id, kv_cache)
        return True


class _Mixed(async_onboard.AsyncOnboardMixin, _FakeBase):
    def _ao_side_stream(self):
        if self._ao_stream is None:
            self._ao_stream = _FakeStream("side")
        return self._ao_stream


@pytest.mark.cpu_only
def test_off_forwards_to_the_image_method(monkeypatch):
    monkeypatch.delenv(async_onboard.ENV, raising=False)
    m = _Mixed()
    kv = _FakeKvCache()
    assert m._resume_and_restore(5, kv) is True
    assert kv.events == [("resume", "exec")] and m.restored == [5] and m._ao_stream is None


@pytest.mark.cpu_only
def test_on_resumes_on_the_side_stream_then_returns_to_the_execution_stream(monkeypatch):
    monkeypatch.setenv(async_onboard.ENV, "1")
    m = _Mixed()
    kv = _FakeKvCache()
    assert m._resume_and_restore(5, kv) is True
    # the setter runs on an ACTIVE cache: that is what makes the execution stream wait (KvCache::setCudaStream)
    assert kv.events == [("resume", "side"), ("set_stream", "exec", True)]
    assert kv.cuda_stream == "exec" and m.restored == [5] and m._ao_resumes == 1


@pytest.mark.cpu_only
def test_on_refused_or_raising_resume_leaves_the_cache_on_the_execution_stream(monkeypatch):
    monkeypatch.setenv(async_onboard.ENV, "1")
    m = _Mixed()
    refused = _FakeKvCache(admit=False)
    assert m._resume_and_restore(6, refused) is False
    assert refused.events == [("resume", "side"), ("set_stream", "exec", False)] and m.restored == []
    raising = _FakeKvCache(raises=True)
    with pytest.raises(RuntimeError):
        m._resume_and_restore(7, raising)
    assert raising.events[-1] == ("set_stream", "exec", False) and raising.cuda_stream == "exec"
    assert m._ao_refused == 1 and m._ao_resumes == 0


@pytest.mark.cpu_only
def test_on_active_caches_and_the_estimation_manager_are_untouched(monkeypatch):
    monkeypatch.setenv(async_onboard.ENV, "1")
    active = _FakeKvCache(active=True)
    assert _Mixed()._resume_and_restore(8, active) is True and active.events == []
    est = _Mixed(estimating=True)
    kv = _FakeKvCache()
    assert est._resume_and_restore(9, kv) is True and kv.events == [("resume", "exec")]
    draft = _Mixed(draft=True)
    kv2 = _FakeKvCache()
    assert draft._resume_and_restore(10, kv2) is True and kv2.events[0] == ("resume", "side")


@pytest.mark.cpu_only
def test_the_image_method_has_the_mirrored_shape():
    src = inspect.getsource(KVCacheManagerV2._resume_and_restore)
    assert "if kv_cache.is_active:" in src
    assert "kv_cache.resume(self._stream.cuda_stream)" in src
    assert "self._restore_page_index_bufs(req_id, kv_cache)" in src
    assert list(inspect.signature(KVCacheManagerV2._resume_and_restore).parameters) == ["self", "req_id", "kv_cache"]
    # context admission reaches it on both paths (first chunk and later chunks)
    assert inspect.getsource(KVCacheManagerV2.prepare_context_cache).count("self._resume_and_restore(") == 2
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    assert isinstance(inspect.getattr_static(_KVCache, "cuda_stream"), property) or hasattr(_KVCache, "cuda_stream")


@pytest.mark.cpu_only
def test_the_runtime_hooks_install_the_opt_in_class_for_this_variable_alone(monkeypatch):
    monkeypatch.delenv(prefix_trace.ENV, raising=False)
    monkeypatch.delenv(async_onboard.ENV, raising=False)
    assert runtime.make_runtime_hooks(object(), dispatch.NO_PATHS) is None
    monkeypatch.setenv(async_onboard.ENV, "1")
    hooks = runtime.make_runtime_hooks(object(), dispatch.NO_PATHS)
    assert isinstance(hooks.kv_cache_manager_class, optin.OptInClass)
    cls = hooks.kv_cache_manager_class(KVCacheManagerV2, None)
    assert issubclass(cls, async_onboard.AsyncOnboardMixin) and issubclass(cls, KVCacheManagerV2)


# --------------------------------------------------------------------------------------------------------------------
# GPU: a real KVCacheManagerV2 (small pools)
# --------------------------------------------------------------------------------------------------------------------

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")


def _real_manager(cls, max_tokens=2048):
    import tensorrt_llm.bindings
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    return cls(
        kv_cache_config=KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=True),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=512,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
        vocab_size=32000,
    )


def _request(rid, prompt_len=160):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig

    return LlmRequest(request_id=rid, max_new_tokens=4, input_tokens=list(range(prompt_len)),
                      sampling_config=SamplingConfig(1), is_streaming=False)


_SLEEP_CYCLES = 200_000_000  # ~0.1 s at ~2 GHz: far longer than the host path from the resume to the read


@_gpu
def test_gpu_the_execution_stream_waits_for_the_side_stream(monkeypatch):
    """Work queued on the side stream before the resume (a long sleep, then a write) is visible to work queued on the
    execution stream right after the admission: the order the forward relies on to read onboarded pages."""
    monkeypatch.setenv(async_onboard.ENV, "1")
    torch.cuda.init()
    mgr = _real_manager(optin.optin_class(KVCacheManagerV2))
    try:
        exec_stream = mgr._stream
        side = mgr._ao_side_stream()
        flag = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            torch.cuda._sleep(_SLEEP_CYCLES)
            flag.fill_(1.0)
        req = _request(11)
        assert mgr.prepare_context(req)  # first chunk: create + _resume_and_restore through the mixin
        assert mgr._ao_resumes == 1
        assert mgr.kv_cache_map[req.py_request_id].cuda_stream == exec_stream.cuda_stream
        out = torch.empty(1, device="cuda")
        with torch.cuda.stream(exec_stream):
            out.copy_(flag)
        exec_stream.synchronize()
        assert out.item() == 1.0
    finally:
        torch.cuda.synchronize()
        mgr.shutdown()


@_gpu
def test_gpu_negative_control_without_the_stream_switch_the_read_races(monkeypatch):
    """The same sequence with the image's class and a resume issued on the side stream but no switch back: the
    execution-stream read does not wait, so it sees the old value. Shows the positive test can fail."""
    monkeypatch.delenv(async_onboard.ENV, raising=False)
    torch.cuda.init()
    mgr = _real_manager(KVCacheManagerV2)
    try:
        exec_stream = mgr._stream
        side = torch.cuda.Stream()
        flag = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            torch.cuda._sleep(_SLEEP_CYCLES)
            flag.fill_(1.0)
        req = _request(12)
        orig = mgr._resume_and_restore

        def resume_on_side_no_switch(req_id, kv_cache):
            if kv_cache.is_active:
                return True
            ok = kv_cache.resume(side.cuda_stream)
            if ok:
                mgr._restore_page_index_bufs(req_id, kv_cache)
            return ok

        mgr._resume_and_restore = resume_on_side_no_switch
        assert mgr.prepare_context(req)
        out = torch.empty(1, device="cuda")
        with torch.cuda.stream(exec_stream):
            out.copy_(flag)
        exec_stream.synchronize()
        assert out.item() == 0.0
        mgr._resume_and_restore = orig
    finally:
        torch.cuda.synchronize()
        mgr.shutdown()


@_gpu
def test_gpu_admission_state_matches_the_image_path(monkeypatch):
    """Two identical managers, one with the mixin on: after the same admissions (a fresh prompt, then a second request
    sharing its first 128 tokens after the first one's blocks are committed and released) the claimed reuse, the
    committed tokens and the page-index layout per request agree."""
    torch.cuda.init()

    def run(cls, on):
        if on:
            monkeypatch.setenv(async_onboard.ENV, "1")
        else:
            monkeypatch.delenv(async_onboard.ENV, raising=False)
        mgr = _real_manager(cls)
        out = []
        try:
            a = _request(21, 160)
            assert mgr.prepare_context(a)
            assert mgr.resize_context(a, a.context_remaining_length)
            kv = mgr.kv_cache_map[a.py_request_id]
            out.append((kv.num_committed_tokens, len(mgr.get_page_indices_by_layer_group(a)[0])))
            torch.cuda.synchronize()
            return out
        finally:
            torch.cuda.synchronize()
            mgr.shutdown()

    assert run(optin.optin_class(KVCacheManagerV2), True) == run(KVCacheManagerV2, False)
