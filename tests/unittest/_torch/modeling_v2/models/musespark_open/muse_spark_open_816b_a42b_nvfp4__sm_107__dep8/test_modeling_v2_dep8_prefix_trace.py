# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""prefix_trace: the opt-in per-request prefix-reuse line of the dep8 KV cache manager subclass.

Off (the default) the mixin forwards ``prepare_context`` and logs nothing; on, exactly one line per admitted first
context chunk with the attention-DP rank, a conversation digest, prompt / reused / raw-match tokens; never for later
chunks, dummy requests, refused admissions or draft managers; and the executor's class composes it over the
co-located manager without changing what the class is. No GPU required.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate import (  # noqa: E501
    prefix_trace,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.kv_slot_colocate.manager import (  # noqa: E501
    KvColocateMixin,
    colocated_class,
)

pytestmark = pytest.mark.cpu_only


class _FakeKvCache:
    def __init__(self, raw):
        self._raw = raw

    def _get_num_reusable_tokens_before_pruning(self):
        return self._raw


class _FakeManager:
    """Stands in for KVCacheManagerV2.prepare_context: claims ``reuse`` tokens and settles the cursor."""

    def __init__(self, reuse=4096, raw=9000, admit=True, is_draft=False, tp_rank=3):
        self.calls = 0
        self.reuse, self.raw, self.admit, self.is_draft = reuse, raw, admit, is_draft
        self.mapping = SimpleNamespace(tp_rank=tp_rank)
        self.kv_cache_map = {}

    def prepare_context(self, req):
        self.calls += 1
        if not self.admit:
            return False
        self.kv_cache_map[req.py_request_id] = _FakeKvCache(self.raw)
        req.context_current_position = self.reuse
        req.is_first_context_chunk = False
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


def test_off_by_default_forwards_and_logs_nothing(monkeypatch, lines):
    monkeypatch.delenv(prefix_trace.ENV, raising=False)
    m = _Traced()
    req = _req()
    assert m.prepare_context(req) is True
    assert m.calls == 1 and req.context_current_position == 4096
    assert lines == []


def test_on_logs_one_line_with_the_fields(monkeypatch, lines):
    monkeypatch.setenv(prefix_trace.ENV, "1")
    m = _Traced()
    assert m.prepare_context(_req()) is True
    assert len(lines) == 1
    line = lines[0]
    assert "dep8 prefix_trace rid=7 rank=3" in line
    assert f"conv={prefix_trace.conversation_digest(_req())}" in line
    assert "prompt=20000 reused=4096 raw=9000" in line
    assert "session-a" not in line  # the id itself is never logged


def test_on_skips_later_chunks_dummies_refusals_and_drafts(monkeypatch, lines):
    monkeypatch.setenv(prefix_trace.ENV, "1")
    m = _Traced()
    m.prepare_context(_req(first=False))
    m.prepare_context(_req(dummy=True))
    _Traced(admit=False).prepare_context(_req())
    _Traced(is_draft=True).prepare_context(_req())
    assert lines == []


def test_digest_without_a_conversation(monkeypatch):
    assert prefix_trace.conversation_digest(_req(conv=None)) == "-"
    assert len(prefix_trace.conversation_digest(_req())) == 10


def test_the_executor_class_composes_the_trace_over_the_colocated_manager():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    cls = colocated_class(KVCacheManagerV2)
    assert issubclass(cls, KVCacheManagerV2) and issubclass(cls, KvColocateMixin)
    assert cls.__mro__[1] is prefix_trace.PrefixTraceMixin
    assert colocated_class(KVCacheManagerV2) is cls
