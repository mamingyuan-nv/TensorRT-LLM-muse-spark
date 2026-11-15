# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Constants the target keeps at a call site that must equal the op's (or the table's) own.

The call sites (``moe``, ``attention``) do not import the op modules at module level -- the ops
import Triton or the CuTe DSL, and the target imports without a GPU -- so each band they route by
is pinned here against the op it routes to, and the catalog's Muse dep8 cells against the
``expert_tactics`` table they certify. A drifted copy would route rows the op refuses, or leave a
catalog certificate covering a pair the target no longer names.
"""

from __future__ import annotations

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    attention,
    head,
    moe,
)


def test_the_moe_chain_bands_are_the_ops_bands():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
        fast_route,
        router_bf16x3,
    )
    from tensorrt_llm._torch.models import modeling_musespark_open as builtin

    assert moe.ROUTER_SMALL_ROWS == (router_bf16x3.MIN_ROWS, router_bf16x3.MAX_ROWS)
    assert moe.FAST_ROUTE_MAX_ROWS == fast_route.MAX_ROWS
    assert moe.OVERLAP_MAX_ROWS == builtin._PREPARE_OVERLAP_MAX_TOKENS
    assert moe.ROUTER_LARGE_ABOVE == moe.FAST_ROUTE_MAX_ROWS
    assert moe.Dep8MoE._d8_router_large_above == moe.ROUTER_LARGE_ABOVE


def test_the_norm_gate_split_is_both_ops_band_edge():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
        norm_gate_retiled,
        rmsnorm_gate,
    )

    assert attention.NORM_GATE_SPLIT == norm_gate_retiled.MAX_ROWS == rmsnorm_gate.MIN_ROWS - 1


def test_one_vocab_multiple_and_one_set_of_context_route_shapes():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.context_gen_fmha import (  # noqa: E501
        route,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.vocab_parallel_head import (  # noqa: E501
        head as vp_head,
    )
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.attention import (  # noqa: E501
        context_gen_fmha,
    )

    assert vp_head.VOCAB_MULTIPLE is head.VOCAB_MULTIPLE
    assert (route.PAGE, route.HEAD_DIM, route.GROUP) == (
        context_gen_fmha.PAGE,
        context_gen_fmha.HEAD_DIM,
        context_gen_fmha.GROUP,
    )


def test_the_catalog_muse_dep8_cells_name_the_tables_tactics():
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe import fp4_block_scale_moe_runner as catalog
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
        table,
    )

    for bucket, rows, tactic in catalog._MUSE_DEP8_BUCKETS:
        assert rows == 8 * bucket, bucket
        assert table.EXPERT_TACTICS[bucket] == tactic, bucket
    for bucket, tactic, _first, _last in catalog.MUSE_DEP8_DP_UNLISTED:
        assert table.EXPERT_TACTICS[bucket] == tactic, bucket
