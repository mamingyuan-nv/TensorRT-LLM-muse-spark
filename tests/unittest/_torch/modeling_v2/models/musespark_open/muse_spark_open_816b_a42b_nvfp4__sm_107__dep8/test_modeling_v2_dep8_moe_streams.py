# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``router_pool_overlap`` on a GPU: where the flat MoE chain's steps run, with stand-in steps.

* At 1..128 local rows with the side stream installed, the router and the top-8 run on the side
  stream and the pool + pre-expert norm on the current stream, and the output equals the
  single-stream chain's bit for bit (placement only).
* A step with a zero-token rank, or more than 128 local rows, stays on one stream.
* The overlapped chain captured in a CUDA graph and replayed on new inputs equals eager.

The stand-ins' kernels are torch ops; the real kernels are compared in the lab (DESIGN 6.3).
"""

from __future__ import annotations

import pytest
import torch

__extra_import_path__ = ["."]
from _moe_stand_in import _hidden, _md, _stand_in  # noqa: E402

assert torch.cuda.is_available(), "the stream placement test requires a CUDA device"


def _streams_of(calls, name):
    return [c[-1] for c in calls if c[0] == name]


@pytest.mark.parametrize("rows", [1, 32, 128])
def test_router_and_route_run_on_the_side_stream(rows):
    side = torch.cuda.Stream()
    art = [rows] * 8
    m, calls, _ = _stand_in(art, device="cuda")
    m.__dict__["_d8_overlap"] = side
    out = m.forward(_hidden(rows, device="cuda"), _md(art))
    main = torch.cuda.current_stream()
    assert _streams_of(calls, "router") == [side] and _streams_of(calls, "route") == [side]
    assert _streams_of(calls, "pooler") == [main]
    ref_m, _, _ = _stand_in(art, device="cuda")
    ref = ref_m.forward(_hidden(rows, device="cuda"), _md(art))
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("art, rows", [([4, 0, 4, 4, 4, 4, 4, 4], 4), ([129] * 8, 129)])
def test_padded_or_large_steps_stay_on_one_stream(art, rows):
    side = torch.cuda.Stream()
    m, calls, _ = _stand_in(art, device="cuda")
    m.__dict__["_d8_overlap"] = side
    m.forward(_hidden(rows, device="cuda"), _md(art))
    main = torch.cuda.current_stream()
    assert set(_streams_of(calls, "router")) == {main}
    assert set(_streams_of(calls, "route")) == {main}


def test_the_overlapped_chain_replays_in_a_cuda_graph():
    side = torch.cuda.Stream()
    art = [32] * 8
    m, _, _ = _stand_in(art, device="cuda")
    m.__dict__["_d8_overlap"] = side
    static_in = _hidden(32, value=1.0, device="cuda")
    m.forward(static_in, _md(art))  # eager warm-up, as the engine does before capture
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(graph, stream=capture_stream):
            static_out = m.forward(static_in, _md(art))
    torch.cuda.current_stream().wait_stream(capture_stream)
    for value in (2.0, -3.0):
        static_in.copy_(_hidden(32, value=value, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        eager_m, _, _ = _stand_in(art, device="cuda")
        eager = eager_m.forward(_hidden(32, value=value, device="cuda"), _md(art))
        assert torch.equal(static_out.view(torch.int16), eager.view(torch.int16))
