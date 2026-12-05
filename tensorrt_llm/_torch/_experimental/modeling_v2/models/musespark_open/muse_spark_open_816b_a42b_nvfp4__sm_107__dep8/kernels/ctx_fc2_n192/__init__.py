# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_fc2_n192`` (ctx lever, needs ``ctx_cute_experts``; GB300 sm103): the tile-256 CuTe chain runs its FC2 at MMA
tile (256, 192) cluster (2, 1) instead of (256, 256).

``ctx_cute_experts`` runs FC2 (``Sm100BlockScaledContiguousGroupedGemmRunner`` in its ``trtllm_gen_n_shuffle`` mode) at
(256, 256): N = 256 leaves no room in tensor memory for a second accumulator, so the epilogue of one tile overlaps the
next tile's mainloop only in part. At N = 192 two accumulators fit. moe_sort, FC1 and every argument are the served
call's; FC2 adds every product of a row in the same K order (the same K = 64 block-scaled MMA, no split-K) and applies
the same ``alpha * acc`` per row, so every local (token, slot) row of its output is the same bits.

Install: every layer whose ``_d8_cute`` is the served call (``kernels.ctx_cute_experts.CtxCuteCall``) gets the same call
on this op; with ``ctx_tile_pick`` installed after it, the pick's tile-256 call is this one.
"""

from __future__ import annotations

from typing import Any, List, Optional

import torch

from ...ops.moe import cute_experts_sm103 as _sm103

#: FC2's tactic: (mma_tiler_mn, cluster_shape_mn).
FC2_TACTIC = ((256, 192), (2, 1))


class CuteExpertsSm103Fc2N192(_sm103.CuteExpertsSm103):
    """``cute_experts_sm103`` with FC2 at (256, 192): the same arguments and outputs."""

    def __call__(self, x_fp4, x_sf, topk_ids, topk_weights, w1, s1, w2, s2, fc1_alpha, fc2_alpha, local_expert_offset,
                 sf_operand=None):
        rows = int(x_fp4.shape[0])
        e = int(w1.shape[0])
        r = _sm103.runners(e, local_expert_offset)
        (t2e, t2lim, e2p, p2e, _padded, nne) = torch.ops.trtllm.moe_sort(
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights.float(),
            num_experts=_sm103.NUM_EXPERTS,
            top_k=_sm103.TOP_K,
            local_expert_offset=int(local_expert_offset),
            local_num_experts=e,
            tile_tokens_dim=_sm103.TILE,
        )
        x = x_fp4.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        xs = x_sf.view(torch.uint8).reshape(-1)[: rows * (_sm103.HIDDEN // 16)].view(rows, -1)
        h, h_sf = r.fc1.forward(
            [x, w1.view(torch.uint8).view(torch.float4_e2m1fn_x2), xs,
             s1.view(torch.uint8).reshape(e, int(w1.shape[1]), -1), fc1_alpha, t2e, t2lim, p2e, nne,
             sf_operand if sf_operand is not None else _sm103.global_sf(x_fp4.device)],
            tactic=_sm103.FC1_TACTIC,
        )
        out = r.fc2.forward(
            [h, w2.view(torch.uint8).view(torch.float4_e2m1fn_x2), h_sf,
             s2.view(torch.uint8).reshape(e, _sm103.HIDDEN, -1), fc2_alpha, t2e, nne],
            tactic=FC2_TACTIC,
        )
        return out, e2p


cute_experts_sm103_fc2_n192 = CuteExpertsSm103Fc2N192()


def install(moes: List[Any], mapping: Any, ep_size: int, emit, device: Optional[torch.device] = None) -> int:
    """Put every layer that runs the served CuTe call on this op (the kernel compiled here); collective (agreed over the
    TP group). Returns how many layers.

    Raises:
        ValueError: on every rank alike when no layer runs the CuTe chain or the kernel does not build.
    """
    from torch.utils._python_dispatch import _disable_current_modes

    from ... import dispatch as _dispatch
    from ..ctx_cute_experts import CtxCuteCall

    def build():
        layers = [(i, m) for i, m in moes if isinstance(getattr(m, "_d8_cute", None), CtxCuteCall)]
        if not layers:
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever ctx_fc2_n192: no layer runs ctx_cute_experts")
        be0 = layers[0][1].experts.backend
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        try:
            with _disable_current_modes():
                cute_experts_sm103_fc2_n192.prepare(dev, int(be0.expert_size_per_partition), int(be0.slot_start))
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception as error:  # noqa: BLE001 - a build failure must reach the agreement
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever ctx_fc2_n192 could not build its kernel: {error!r}") from error
        calls = []
        for index, moe in layers:
            served = moe._d8_cute
            calls.append((moe, CtxCuteCall(moe.experts.backend, ep_size, cute_experts_sm103_fc2_n192, index,
                                           served.counter, dev, emit)))
        return calls

    calls = _dispatch.agreed_install(mapping, build)
    for moe, call in calls:
        moe._d8_cute = call
    return len(calls)
