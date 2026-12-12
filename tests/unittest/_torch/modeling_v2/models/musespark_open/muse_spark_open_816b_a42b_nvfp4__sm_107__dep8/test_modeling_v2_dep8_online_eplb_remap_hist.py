# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Online EPLB's in-step remap + count, ``MUSESPARK_OPEN_DEP8_ONLINE_EPLB_REMAP_HIST=1`` (``_remap_count_hist``) against
the served ``_remap_count``: the same remapped ids (bitwise) and the same counts after repeated calls, at the decode
sizes (1..256 rows x top-8), across the 2,048-id program boundary and at a context size; with padding ids (-1) and ids
past the expert count passed through and not counted. GPU only."""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    online_eplb as oe,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _layer(hist, table):
    layer = oe.LayerEplb(0, table, torch.zeros(oe.NUM_EXPERTS, dtype=torch.int32, device="cuda"))
    layer.hist = hist
    return layer


@pytest.mark.parametrize("rows", [1, 8, 31, 232, 248, 256, 257, 2048])
@pytest.mark.parametrize("skew", [False, True])
def test_the_histogram_remap_is_the_served_one(rows, skew):
    g = torch.Generator(device="cuda").manual_seed(rows)
    table = torch.randperm(oe.NUM_EXPERTS, device="cuda", generator=g).to(torch.int32)
    w = torch.rand(oe.NUM_EXPERTS, device="cuda", generator=g)
    w = w**4 + 1e-3 if skew else torch.ones_like(w)
    ids = torch.multinomial(w.expand(rows, -1), 8, replacement=False, generator=g).to(torch.int32).contiguous()
    flat = ids.view(-1)
    flat[:: 97] = -1
    flat[1:: 131] = oe.NUM_EXPERTS + 3
    served, hist = _layer(False, table), _layer(True, table)
    for _ in range(3):
        a, b = served.ids(ids), hist.ids(ids)
        assert torch.equal(a, b)
    torch.cuda.synchronize()
    assert torch.equal(served.counts, hist.counts)
    ok = (flat >= 0) & (flat < oe.NUM_EXPERTS)
    assert int(hist.counts.sum()) == 3 * int(ok.sum())


def test_the_switch_reads_the_environment(monkeypatch):
    monkeypatch.setenv(oe.REMAP_HIST_ENV, "1")
    assert oe.remap_hist_enabled()
    monkeypatch.setenv(oe.REMAP_HIST_ENV, "0")
    assert not oe.remap_hist_enabled()
    monkeypatch.delenv(oe.REMAP_HIST_ENV)
    assert not oe.remap_hist_enabled()
