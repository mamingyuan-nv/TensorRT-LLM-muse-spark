# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cv2b cold-page configuration is accepted for the DEP8 recipe: DFlash k=7 with the VANILLA drafter (private
context arena, no separate draft KV cache manager), block reuse on, FP8 active KV; global_scale fp8_block_amax and
uncompressed_layer_types [sliding_window] parse; a separate draft KV cache is still refused."""

import pytest

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm.llmapi import DFlashDecodingConfig, KvCacheConfig
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

pytestmark = pytest.mark.cpu_only

CV2B = dict(algorithm="quantization_for_cold_page", quant="nvfp4", global_scale="fp8_block_amax",
            uncompressed_layer_types=["sliding_window"])


@pytest.fixture(autouse=True)
def _sm100(monkeypatch):
    monkeypatch.setattr(_util, "is_sm_100f", lambda *a, **k: True)


def test_cv2b_config_parses():
    cfg = ColdPageQuantizationCompressionConfig(**CV2B)
    assert cfg.global_scale == "fp8_block_amax" and cfg.uncompressed_layer_types == ["sliding_window"]
    assert ColdPageQuantizationCompressionConfig().global_scale == "identity"
    assert ColdPageQuantizationCompressionConfig().uncompressed_layer_types == []


def test_dflash_without_draft_kv_cache_is_accepted(monkeypatch):
    monkeypatch.setattr(_util, "should_use_separate_draft_kv_cache", lambda spec: False)
    spec = DFlashDecodingConfig(max_draft_len=7)
    _util.validate_kv_cache_compression_compatibility(
        ColdPageQuantizationCompressionConfig(**CV2B), KvCacheConfig(enable_block_reuse=True, dtype="fp8"), spec)


def test_dflash_with_a_separate_draft_kv_cache_is_refused(monkeypatch):
    monkeypatch.setattr(_util, "should_use_separate_draft_kv_cache", lambda spec: True)
    with pytest.raises(ValueError, match="DFlash without a separate draft KV cache"):
        _util.validate_kv_cache_compression_compatibility(
            ColdPageQuantizationCompressionConfig(**CV2B), KvCacheConfig(enable_block_reuse=True, dtype="fp8"),
            DFlashDecodingConfig(max_draft_len=7))
