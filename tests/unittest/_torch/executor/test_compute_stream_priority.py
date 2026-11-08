# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TLLM_COMPUTE_STREAM_PRIORITY`` (s8glm R9b; GLM-5.3 c0d9acac18): default priority of new torch streams.

* Unset or empty: ``torch.cuda.Stream`` is untouched.
* Set (e.g. -1): a new ``torch.cuda.Stream()`` (or ``priority=0``) gets it; an explicit nonzero priority, a
  stream wrapping an existing handle (``ExternalStream``, ``current_stream()``) and subclasses keep theirs;
  applying twice does not wrap twice.
* Numerics: a chain of GEMMs / softmax / GELU run eager and replayed from a CUDA graph on a raised-priority
  stream is bitwise the same chain on a default-priority stream.

Each test restores ``torch.cuda.Stream`` (the switch is process-global).
"""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import py_executor_creator as creator

ENV = "TLLM_COMPUTE_STREAM_PRIORITY"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture
def restore_streams(monkeypatch):
    saved = torch.cuda.Stream.__dict__["__new__"]
    yield monkeypatch
    torch.cuda.Stream.__new__ = saved
    for attr in ("_tllm_priority", "_tllm_original_new"):
        if attr in torch.cuda.Stream.__dict__:
            delattr(torch.cuda.Stream, attr)


def test_unset_changes_nothing(restore_streams):
    restore_streams.delenv(ENV, raising=False)
    creator._apply_compute_stream_priority()
    restore_streams.setenv(ENV, "")
    creator._apply_compute_stream_priority()
    assert "_tllm_priority" not in torch.cuda.Stream.__dict__
    assert torch.cuda.Stream().priority == 0


def test_new_streams_take_the_priority_and_others_keep_theirs(restore_streams):
    before = torch.cuda.Stream()  # made before the switch: a handle to wrap later
    _low, high = torch.cuda.Stream.priority_range()
    restore_streams.setenv(ENV, "-1")
    creator._apply_compute_stream_priority()
    assert torch.cuda.Stream().priority == -1
    assert torch.cuda.Stream(priority=0).priority == -1
    assert torch.cuda.Stream(priority=high).priority == high
    assert torch.cuda.ExternalStream(before.cuda_stream).priority == 0
    assert torch.cuda.current_stream().priority == 0
    first_new = torch.cuda.Stream.__dict__["__new__"]
    creator._apply_compute_stream_priority()  # idempotent
    assert torch.cuda.Stream.__dict__["__new__"] is first_new
    assert torch.cuda.Stream().priority == -1


def _chain(x, w1, w2):
    y = torch.nn.functional.gelu(x @ w1)
    y = torch.softmax(y.float(), dim=-1).to(x.dtype)
    return (y @ w2) + x


def test_numerics_are_bitwise_on_a_raised_priority_stream(restore_streams):
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16, generator=g)
    w1 = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16, generator=g) / 64
    w2 = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16, generator=g) / 64
    base = torch.cuda.Stream()
    with torch.cuda.stream(base):
        ref = _chain(x, w1, w2)
    torch.cuda.synchronize()

    restore_streams.setenv(ENV, "-1")
    creator._apply_compute_stream_priority()
    hi = torch.cuda.Stream()
    assert hi.priority == -1
    with torch.cuda.stream(hi):
        eager = _chain(x, w1, w2)
    torch.cuda.synchronize()
    assert torch.equal(eager.view(torch.int16), ref.view(torch.int16))

    static_x = x.clone()
    with torch.cuda.stream(hi):
        _chain(static_x, w1, w2)  # warm-up on the capture stream
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=hi):
            static_out = _chain(static_x, w1, w2)
    for scale in (1.0, -0.5):
        static_x.copy_(x * scale)
        graph.replay()
        torch.cuda.synchronize()
        with torch.cuda.stream(base):
            want = _chain(x * scale, w1, w2)
        torch.cuda.synchronize()
        assert torch.equal(static_out.view(torch.int16), want.view(torch.int16))
