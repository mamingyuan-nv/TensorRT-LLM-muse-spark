# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_MUSESPARK_TEP8_FINALIZE_TWO_SHOT_MIN_ROWS: unset (and at TP4) the band's first row count is the one the
install computed before the switch; set, it is the value, which must lie in the TP8 band."""

import importlib

import pytest

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep8"
)


def _install():
    return importlib.import_module(f"{TARGET}.kernels.finalize_two_shot.install")


def test_unset_keeps_the_previous_band(monkeypatch):
    mod = _install()
    monkeypatch.delenv(mod.TP8_MIN_ROWS_ENV, raising=False)
    first, last = mod.band(103, 8)
    assert (first, last) == mod.ROWS_BY_SM_TP[(103, 8)]
    assert mod.tp8_min_rows(8, first, last) is None
    assert mod.tp8_min_rows(4, *mod.band(103, 4)) is None


def test_set_names_the_first_row_count(monkeypatch):
    mod = _install()
    monkeypatch.setenv(mod.TP8_MIN_ROWS_ENV, "48")
    first, last = mod.band(103, 8)
    assert mod.tp8_min_rows(8, first, last) == 48
    # TP4 never reads it
    assert mod.tp8_min_rows(4, *mod.band(103, 4)) is None


@pytest.mark.parametrize("value", ["8", "153", "4x", "-1"])
def test_out_of_band_values_raise(monkeypatch, value):
    mod = _install()
    monkeypatch.setenv(mod.TP8_MIN_ROWS_ENV, value)
    with pytest.raises(ValueError, match=mod.TP8_MIN_ROWS_ENV):
        mod.tp8_min_rows(8, *mod.band(103, 8))
