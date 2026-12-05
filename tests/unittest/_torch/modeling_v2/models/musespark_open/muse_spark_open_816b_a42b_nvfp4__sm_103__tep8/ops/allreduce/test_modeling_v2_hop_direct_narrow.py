# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The direct hop from 9 rows (``MUSESPARK_OPEN_TEP8_HOP_DIRECT_ROWS`` below 33): host-side rules.

* Unset, the direct rows stay 33..64 (no 9..32-row step is armed) and the 9..32-row producer is the plan's tactic.
* ``scatter_fb_tactic``: the fb-layout scatter producer takes split_k-1 split-K kernels of 64-feature tiles whose
  token tile (16 / 32 / 64) holds the call; anything else falls back to the wide64 tactic.
* ``layers._direct_narrow_refusal``: narrow direct rows need o_proj on a split_k-1 split-K kernel at each of them.

The bits (scatter producer + direct consumer against the plan kernel + the one-shot hop, eight ranks) are a
multi-GPU gate outside this file.
"""

import importlib
import os
from types import SimpleNamespace

import pytest

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
)


def _hw():
    return importlib.import_module(f"{TARGET}.ops.allreduce.post_attn_hop_wide")


def test_defaults_off():
    hw = _hw()
    if os.environ.get("MUSESPARK_OPEN_TEP8_HOP_DIRECT_ROWS") is None:
        assert hw.SERVED_DIRECT_ROWS[0] == 33
    if os.environ.get("MUSESPARK_OPEN_SM103_TEP8_HOP_DIRECT_NARROW_PRODUCER") is None:
        assert hw.DIRECT_NARROW_PRODUCER == "table"


@pytest.mark.parametrize(
    "kernel, rows, expected",
    [
        ("splitk:64,16,1,10", 9, (64, 16, 1, 10)),
        ("splitk:64,16,1,10", 16, (64, 16, 1, 10)),
        ("splitk:64,32,1,9", 17, (64, 32, 1, 9)),
        ("splitk:64,32,1,9", 32, (64, 32, 1, 9)),
        ("splitk:64,64,1,7", 32, (64, 64, 1, 7)),
        ("splitk:64,16,1,10", 17, None),  # the token tile does not hold the call
        ("splitk:128,16,1,6", 16, None),  # 128-feature tiles: not the fb slot layout
        ("splitk:64,16,4,11", 16, None),  # split_k 4 reduces through the mailbox
        ("splitk:64,8,1,12", 8, None),  # 8-token tiles are not served
        ("cublas", 16, None),
        (None, 16, None),
    ],
)
def test_scatter_fb_tactic(kernel, rows, expected):
    assert _hw().scatter_fb_tactic(kernel, rows) == expected


def _dispatcher(o_proj_table):
    plan = SimpleNamespace(wide={} if o_proj_table is None else {"o_proj": o_proj_table})
    return SimpleNamespace(site=SimpleNamespace(plan=plan))


@pytest.mark.parametrize("rows", [(33, 64), (9, 64), (16, 16)])
def test_narrow_refusal(monkeypatch, rows):
    layers = importlib.import_module(f"{TARGET}.layers")
    dense = importlib.import_module(f"{TARGET}.kernels.dense_gemms.dispatcher")
    monkeypatch.setattr(layers._wide, "SERVED_DIRECT_ROWS", rows)
    table = dense.wide_kernels(8)["o_proj"]
    assert layers._direct_narrow_refusal(_dispatcher(table)) is None
    cublas = tuple("cublas" for _ in table)
    refused = layers._direct_narrow_refusal(_dispatcher(cublas))
    missing = layers._direct_narrow_refusal(_dispatcher(None))
    if rows[0] > dense.WIDE_MAX_ROWS:
        assert refused is None and missing is None
    else:
        assert "split_k-1 split-K" in refused and "split_k-1 split-K" in missing
