# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""refusal_backoff: the opt-in mixin that stops re-claiming a page-refused first context chunk every pass.

CPU (fakes): off forwards every call. On, a refused first chunk (allocation or claim) is not claimed again until
another request is freed or suspended, or the safety valve opens. The refused request's own suspension and a free inside
the image's resize do not count as releases. Non-first chunks, dummies, draft and estimation managers are untouched.
The image's methods have the shapes the mixin overrides, and the runtime hooks install the opt-in class when only this
variable is set.
GPU (a real KVCacheManagerV2 with a small pool): a request refused while another holds the pool is skipped, without a
claim, until the holder is freed. It is then admitted with the same committed tokens and page count as on the image's
path.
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
    refusal_backoff,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


class _FakeBase:
    """The image's four methods, recording calls; ``admit`` decides ``resize_context``."""

    def __init__(self, estimating=False, draft=False):
        self.is_estimating_kv_cache = estimating
        self.is_draft = draft
        self.mapping = SimpleNamespace(tp_rank=2)
        self.calls = []
        self.admit = True
        self.claim = 100

    def prepare_context_cache(self, req, reuse_limit=None):
        self.calls.append(("claim", req.py_request_id))
        return self.claim

    def resize_context(self, req, num_tokens):
        self.calls.append(("resize", req.py_request_id))
        return self.admit

    def suspend_request(self, req):
        self.calls.append(("suspend", req.py_request_id))

    def free_resources(self, request, pin_on_release=False):
        self.calls.append(("free", request.py_request_id))


class _Mixed(refusal_backoff.RefusalBackoffMixin, _FakeBase):
    pass


def _req(rid, first=True, dummy=False):
    return SimpleNamespace(py_request_id=rid, is_first_context_chunk=first, is_dummy_request=dummy)


def _refuse(m, req):
    """One image-style refused pass: claim, failed allocation, then the scheduler's own suspension of the request."""
    assert m.prepare_context_cache(req) == 100
    m.admit = False
    assert m.resize_context(req, 64) is False
    m.admit = True
    m.suspend_request(req)


@pytest.mark.cpu_only
def test_off_forwards_every_call(monkeypatch):
    monkeypatch.delenv(refusal_backoff.ENV, raising=False)
    m = _Mixed()
    r = _req(1)
    _refuse(m, r)
    assert m.prepare_context_cache(r) == 100
    assert [c[0] for c in m.calls] == ["claim", "resize", "suspend", "claim"] and m._rb_skips == 0


@pytest.mark.cpu_only
def test_on_skips_the_claim_until_another_request_is_freed(monkeypatch):
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    m = _Mixed()
    r = _req(1)
    _refuse(m, r)
    n = len(m.calls)
    assert m.prepare_context_cache(r) is None and m.prepare_context_cache(r) is None
    assert len(m.calls) == n and m._rb_skips == 2  # no claim reached the image
    m.free_resources(_req(7))
    assert m.prepare_context_cache(r) == 100 and m.calls[-1] == ("claim", 1)
    assert m.resize_context(r, 64) is True and 1 not in m._rb_refused


@pytest.mark.cpu_only
def test_another_requests_suspension_is_a_release_but_a_refused_ones_is_not(monkeypatch):
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    m = _Mixed()
    a, b = _req(1), _req(2)
    _refuse(m, a)
    _refuse(m, b)  # b's claim is not gated (never refused before); its own suspension is not a release
    assert m.prepare_context_cache(a) is None
    m.suspend_request(_req(9, first=False))  # a started request suspended by the scheduler frees its locks
    assert m.prepare_context_cache(a) == 100


@pytest.mark.cpu_only
def test_the_safety_valve_retries_after_max_skips(monkeypatch):
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    monkeypatch.setenv(refusal_backoff.MAX_SKIPS_ENV, "3")
    m = _Mixed()
    r = _req(1)
    _refuse(m, r)
    assert [m.prepare_context_cache(r) for _ in range(3)] == [None, None, None]
    assert m.prepare_context_cache(r) == 100 and m._rb_valve == 1


@pytest.mark.cpu_only
def test_a_refused_claim_is_recorded_and_a_free_inside_resize_is_not_a_release(monkeypatch):
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    m = _Mixed()
    r = _req(1)
    m.claim = None  # the claim itself refused (resume over the utilization bound)
    assert m.prepare_context_cache(r) is None and 1 in m._rb_refused
    m.claim = 100
    assert m.prepare_context_cache(r) is None  # skipped

    class _FreeingBase(_FakeBase):
        def resize_context(self, req, num_tokens):  # the image frees a connector-reserved request inside resize
            self.free_resources(req)
            return False

    class _Freeing(refusal_backoff.RefusalBackoffMixin, _FreeingBase):
        pass

    f = _Freeing()
    q = _req(3)
    assert f.prepare_context_cache(q) == 100 and f.resize_context(q, 64) is False
    assert f.prepare_context_cache(q) is None  # its own free did not reopen it


@pytest.mark.cpu_only
def test_non_first_chunks_dummies_draft_and_estimation_are_untouched(monkeypatch):
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    m = _Mixed()
    later = _req(1, first=False)
    m.admit = False
    assert m.resize_context(later, 64) is False and m._rb_refused == {}
    dummy = _req(2, dummy=True)
    assert m.resize_context(dummy, 64) is False and m._rb_refused == {}
    for kw in ({"draft": True}, {"estimating": True}):
        other = _Mixed(**kw)
        assert other._rb_on is False
        other.admit = False
        r = _req(5)
        other.prepare_context_cache(r)
        other.resize_context(r, 64)
        assert other.prepare_context_cache(r) == 100


@pytest.mark.cpu_only
def test_a_freed_refused_request_leaves_no_state(monkeypatch):
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    m = _Mixed()
    r = _req(1)
    _refuse(m, r)
    m.free_resources(r)
    assert m._rb_refused == {}


@pytest.mark.cpu_only
def test_the_image_methods_have_the_overridden_shapes():
    sig = lambda name: list(inspect.signature(getattr(KVCacheManagerV2, name)).parameters)  # noqa: E731
    assert sig("prepare_context_cache")[:3] == ["self", "req", "reuse_limit"]
    assert sig("resize_context")[:3] == ["self", "req", "num_tokens"]
    assert sig("suspend_request")[:2] == ["self", "req"]
    assert sig("free_resources")[:2] == ["self", "request"]


@pytest.mark.cpu_only
def test_the_runtime_hooks_install_the_opt_in_class_for_this_variable_alone(monkeypatch):
    for env in (prefix_trace.ENV, refusal_backoff.ENV, async_onboard.ENV):
        monkeypatch.delenv(env, raising=False)
    assert runtime.make_runtime_hooks(object(), dispatch.NO_PATHS) is None
    monkeypatch.setenv(refusal_backoff.ENV, "1")
    hooks = runtime.make_runtime_hooks(object(), dispatch.NO_PATHS)
    assert isinstance(hooks.kv_cache_manager_class, optin.OptInClass)
    cls = hooks.kv_cache_manager_class(KVCacheManagerV2, None)
    assert cls.__mro__[1:3] == (prefix_trace.PrefixTraceMixin, refusal_backoff.RefusalBackoffMixin)
    assert issubclass(cls, KVCacheManagerV2)


# --------------------------------------------------------------------------------------------------------------------
# GPU: a real KVCacheManagerV2 (a 64-block pool)
# --------------------------------------------------------------------------------------------------------------------

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")


def _real_manager(cls):
    import tensorrt_llm.bindings
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    return cls(
        kv_cache_config=KvCacheConfig(max_tokens=2048, enable_block_reuse=True),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=8192,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.HALF,
        vocab_size=32000,
    )


def _request(rid, start, prompt_len):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig

    return LlmRequest(request_id=rid, max_new_tokens=4, input_tokens=list(range(start, start + prompt_len)),
                      sampling_config=SamplingConfig(1), is_streaming=False)


def _attempt(mgr, req):
    """One scheduler-style pass for a first chunk: the claim, then the allocation."""
    if not mgr.prepare_context(req):
        return "claim refused"
    return "admitted" if mgr.resize_context(req, req.context_remaining_length) else "allocation refused"


@_gpu
def test_gpu_refused_request_is_skipped_until_the_holder_is_freed_then_admitted_as_on_the_image(monkeypatch):
    """Holders fill the pool (sized from the manager's own storage statistics, each within the per-request page-index
    buffer), so another request is refused on every pass on the image's path. With the mixin, the first refusal is the
    image's and the next passes skip the claim; once the holders are freed, the request is admitted with the same
    committed tokens and page count on both paths."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 as km

    torch.cuda.init()

    def run(cls, on):
        if on:
            monkeypatch.setenv(refusal_backoff.ENV, "1")
        else:
            monkeypatch.delenv(refusal_backoff.ENV, raising=False)
        mgr = _real_manager(cls)

        def free_blocks():
            return min(s.available for s in mgr._get_storage_statistics(km.GPU_LEVEL))

        try:
            holders = []
            while free_blocks() > 12 and len(holders) < 3:
                h = _request(31 + len(holders), 100_000 * (len(holders) + 1), min(free_blocks() - 4, 60) * 32)
                assert _attempt(mgr, h) == "admitted"
                holders.append(h)
            late = _request(39, 1_000_000, 16 * 32)
            trace = [_attempt(mgr, late) for _ in range(3)]  # three passes while the holders keep the pool
            skips = getattr(mgr, "_rb_skips", 0)
            torch.cuda.synchronize()
            for h in holders:
                mgr.free_resources(h)
            assert _attempt(mgr, late) == "admitted"
            kv = mgr.kv_cache_map[late.py_request_id]
            final = (kv.num_committed_tokens, len(mgr.get_page_indices_by_layer_group(late)[0]))
            torch.cuda.synchronize()
            return trace, skips, final
        finally:
            torch.cuda.synchronize()
            mgr.shutdown()

    off_trace, _, off_final = run(KVCacheManagerV2, False)
    on_trace, skips, on_final = run(optin.optin_class(KVCacheManagerV2), True)
    assert "admitted" not in off_trace  # the premise: the image re-claims and is refused on every pass
    assert on_trace[0] == off_trace[0] and on_trace[1:] == ["claim refused", "claim refused"] and skips == 2
    assert on_final == off_final
