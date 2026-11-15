# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_MOONCAKE_STORE_LOAD_SPLIT (opt-in, default off): the loader's periodic INFO line carries the per-load split
(ready-wait / get / H2D, ms) when loads reported one, and is unchanged otherwise."""
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as w


def test_split_is_reported_as_per_load_means(monkeypatch):
    monkeypatch.setattr(w, "LOAD_STATS_INTERVAL", 0.0)
    st = w._LoadStats()
    st.add_split(160.0, 90.0, 40.0)
    st.add_split(180.0, 110.0, 60.0)
    report = st.add(10, 1 << 30, 0.01, 0.30)
    assert report is not None
    assert "split over 2 loads (per load, ms): ready-wait 170.0, get 100.0, H2D 50.0" in report
    assert st.split_n == 0 and st.ready_ms == 0.0  # reset with the interval


def test_no_split_keeps_the_line(monkeypatch):
    monkeypatch.setattr(w, "LOAD_STATS_INTERVAL", 0.0)
    st = w._LoadStats()
    report = st.add(10, 1 << 30, 0.01, 0.30)
    assert report is not None and "split over" not in report


def test_env_name_is_stable():
    assert w.LOAD_SPLIT_ENV == "TRTLLM_MOONCAKE_STORE_LOAD_SPLIT"
