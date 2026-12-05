# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multi-instance context FMHA refuses a lazy running maximum (``rescale_tau`` > 0): its P prescale log2(448) maps the
row maximum to E4M3's largest value, so P would saturate."""

import pytest

pytest.importorskip("cutlass")

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_mi_fmha import (  # noqa: E402
    cute_kernel,
)


def test_served_build_constructs():
    kernel = cute_kernel.MultiInstancePagedContextFmha(128, 16, num_inst=4, tile_n=64, kv_stage=12)
    assert kernel.rescale_tau == 0.0


@pytest.mark.parametrize("tau", [0.2, 0.4, 0.8])
def test_lazy_maximum_raises(tau):
    with pytest.raises(ValueError, match="rescale_tau"):
        cute_kernel.MultiInstancePagedContextFmha(128, 16, num_inst=4, tile_n=64, kv_stage=12, rescale_tau=tau)
