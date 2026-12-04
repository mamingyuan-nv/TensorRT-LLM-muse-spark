# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_tile_pick`` (ctx lever, needs ``ctx_cute_experts``; GB300 sm103): a CuTe-chain round with few rows per local
expert runs the chain at tile 128.

``ctx_cute_experts`` runs every round of its band on ``ops/moe/cute_experts_sm103`` at tile 256 (moe_sort tile 256,
FC1 (256, 256) cluster (2, 1), FC2 (256, 256) cluster (2, 1)). moe_sort pads every local expert to whole tiles, so a
round with a few hundred rows per expert spends a large share of both GEMMs on padded rows. This lever gives every
flat-chain layer a second call on the same chain at tile 128 (moe_sort tile 128, FC1 (128, 256) cluster (1, 1),
FC2 (128, 256) cluster (1, 1)) and takes it for a round whose rows per local expert, ``tokens x TOP_K /
NUM_EXPERTS`` with ``tokens`` the step's summed per-rank token counts (``all_rank_num_tokens``, host ints agreed over
the ranks), are at most ``PICK_ROWS``; every other round keeps tile 256.

Both tiles add every product of a row in the same K order (the same K = 64 block-scaled MMA, no split-K) and apply
the same SwiGLU / NVFP4 / alpha arithmetic per row, so every local (token, slot) row of FC2's output is the same bits
at either tile; the finalize reads rows only through the call's own index.

The round's token count reaches the call through ``Dep8MoE._d8_chain``: the installer wraps each layer's bound method
so that it records ``sum(all_rank_num_tokens)`` on the layer's pick before running the chain unchanged.

Options (``install``'s arguments, from the ctx lever list):
* ``fc2_n192`` (with ``ctx_fc2_n192``): the tile-128 call runs FC2 at (128, 192) cluster (1, 1) (``FC2_TACTIC_N192``).
* ``tiny`` (ctx lever ``ctx_tile_pick_gen``): a round of at most ``TINY_ROWS`` rows per local expert runs TRTLLM-Gen's runner
  unfinalized at ``TINY_TACTIC`` (routing tile 128, tokens in the MMA's N: ``cute_experts_sm103.reference``) when the runner
  accepts that config for the call's rows, else the tile-128 call. Every (token, slot) row is the same bits on all three.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ...ops.moe import cute_experts_sm103 as _sm103

#: Routing tile and static tactics of the small call: (mma_tiler_mn, cluster_shape_mn[, raster_along_m]).
TILE = 128
FC1_TACTIC = ((128, 256), (1, 1), False)
FC2_TACTIC = ((128, 256), (1, 1))
#: FC2's tactic of the tile-128 call with ``fc2_n192``.
FC2_TACTIC_N192 = ((128, 192), (1, 1))
#: Rows per local expert at or below which a round runs at tile 128.
PICK_ROWS = 384
#: Rows per local expert at or below which a round runs TRTLLM-Gen at ``TINY_TACTIC`` (option ``tiny``): GB300, the chain's
#: rounds (busiest rank >= 2,048 tokens): [128, 4] 0.307 ms against 0.323-0.331 ms for the tile-128 call at 64 rows, even at
#: 78, behind from 94.
TINY_ROWS = 72
#: TRTLLM-Gen's (routing tile, config) of the tiny call.
TINY_TACTIC = (128, 4)

_RUNNERS: Dict[tuple, Any] = {}


def _runners(local_experts: int, local_expert_offset: int):
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

    key = (int(local_experts), int(local_expert_offset))
    r = _RUNNERS.get(key)
    if r is None:
        r = _RUNNERS[key] = (
            ops.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
                _sm103.NUM_EXPERTS, _sm103.TOP_K, key[0], key[1], TILE, trtllm_gen_gated_layout=True),
            ops.Sm100BlockScaledContiguousGroupedGemmRunner(
                _sm103.NUM_EXPERTS, _sm103.TOP_K, key[0], key[1], TILE, torch.bfloat16, trtllm_gen_n_shuffle=True),
        )
    return r


class CuteExpertsSm103Tile128(_sm103.CuteExpertsSm103):
    """``cute_experts_sm103`` at tile 128: the same arguments and outputs (the permuted rows padded to 128)."""

    fc2_tactic = FC2_TACTIC

    def __call__(self, x_fp4, x_sf, topk_ids, topk_weights, w1, s1, w2, s2, fc1_alpha, fc2_alpha, local_expert_offset,
                 sf_operand=None):
        rows = int(x_fp4.shape[0])
        e = int(w1.shape[0])
        fc1, fc2 = _runners(e, local_expert_offset)
        (t2e, t2lim, e2p, p2e, _padded, nne) = torch.ops.trtllm.moe_sort(
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights.float(),
            num_experts=_sm103.NUM_EXPERTS,
            top_k=_sm103.TOP_K,
            local_expert_offset=int(local_expert_offset),
            local_num_experts=e,
            tile_tokens_dim=TILE,
        )
        x = x_fp4.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        xs = x_sf.view(torch.uint8).reshape(-1)[: rows * (_sm103.HIDDEN // 16)].view(rows, -1)
        h, h_sf = fc1.forward(
            [x, w1.view(torch.uint8).view(torch.float4_e2m1fn_x2), xs,
             s1.view(torch.uint8).reshape(e, int(w1.shape[1]), -1), fc1_alpha, t2e, t2lim, p2e, nne,
             sf_operand if sf_operand is not None else _sm103.global_sf(x_fp4.device)],
            tactic=FC1_TACTIC,
        )
        out = fc2.forward(
            [h, w2.view(torch.uint8).view(torch.float4_e2m1fn_x2), h_sf,
             s2.view(torch.uint8).reshape(e, _sm103.HIDDEN, -1), fc2_alpha, t2e, nne],
            tactic=self.fc2_tactic,
        )
        return out, e2p


class CuteExpertsSm103Tile128Fc2N192(CuteExpertsSm103Tile128):
    """The tile-128 call with FC2 at (128, 192)."""

    fc2_tactic = FC2_TACTIC_N192


class TrtllmGenTiny(_sm103.CuteExpertsSm103):
    """TRTLLM-Gen's runner unfinalized at ``TINY_TACTIC`` on the same arguments (``cute_experts_sm103.reference``; its routing
    weights in BF16, which the unfinalized call sorts with the ids and does not apply)."""

    def __call__(self, x_fp4, x_sf, topk_ids, topk_weights, w1, s1, w2, s2, fc1_alpha, fc2_alpha, local_expert_offset,
                 sf_operand=None):
        weights = topk_weights if topk_weights.dtype == torch.bfloat16 else topk_weights.to(torch.bfloat16)
        return self.reference(x_fp4, x_sf, topk_ids, weights, w1, s1, w2, s2, fc1_alpha, fc2_alpha, local_expert_offset,
                              tactic=TINY_TACTIC)


cute_experts_sm103_tile128 = CuteExpertsSm103Tile128()
cute_experts_sm103_tile128_fc2_n192 = CuteExpertsSm103Tile128Fc2N192()
trtllm_gen_tiny = TrtllmGenTiny()


class TinyConfigs:
    """Whether TRTLLM-Gen's runner accepts ``TINY_TACTIC`` for a call's dispatched rows (host query, cached per row count)."""

    def __init__(self, local_experts: int, local_expert_offset: int):
        from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

        self.runner = FP4BlockScaleMoERunner(_sm103.NUM_EXPERTS, _sm103.TOP_K, None, None, _sm103.INTERMEDIATE,
                                             int(local_expert_offset), int(local_experts), None, 1, False, 0,
                                             tune_max_num_tokens=8192, use_dp=True).get_runner()
        self.local_experts = int(local_experts)
        self.ok: Dict[int, bool] = {}

    def __call__(self, rows: int) -> bool:
        hit = self.ok.get(rows)
        if hit is None:
            configs = self.runner.get_valid_configs_for_tile(TINY_TACTIC[0], _sm103.TOP_K, _sm103.HIDDEN,
                                                             _sm103.INTERMEDIATE, self.local_experts, int(rows))
            hit = self.ok[rows] = TINY_TACTIC[1] in [int(c) for c in configs]
        return hit


def picks_small(tokens: Optional[int]) -> bool:
    """Whether a round of ``tokens`` summed tokens runs at tile 128."""
    return tokens is not None and tokens * _sm103.TOP_K <= PICK_ROWS * _sm103.NUM_EXPERTS


def picks_tiny(tokens: Optional[int]) -> bool:
    """Whether a round of ``tokens`` summed tokens runs the tiny call (option ``tiny``)."""
    return tokens is not None and tokens * _sm103.TOP_K <= TINY_ROWS * _sm103.NUM_EXPERTS


class TilePick:
    """One flat-chain layer's ``_d8_cute``: ``forms`` is the tile-256 call's; a call runs the tile-128 call when the
    round's recorded token count picks it, else the tile-256 call."""

    def __init__(self, big: Any, small: Any, tiny: Any = None, tiny_ok: Any = None):
        self.big, self.small = big, small
        #: The TRTLLM-Gen call of option ``tiny`` and its per-row-count config check, or None.
        self.tiny, self.tiny_ok = tiny, tiny_ok
        self.entry = big.entry
        #: ``sum(all_rank_num_tokens)`` of the round in flight (set by the wrapped ``_d8_chain``).
        self.round_tokens: Optional[int] = None
        self.small_calls = 0
        self.big_calls = 0
        self.tiny_calls = 0

    def forms(self, rows: int):
        return self.big.forms(rows)

    def __call__(self, x_fp4, x_sf, ids, scales, forms):
        if (self.tiny is not None and picks_tiny(self.round_tokens) and self.tiny_ok(int(x_fp4.shape[0]))):
            self.tiny_calls += 1
            return self.tiny(x_fp4, x_sf, ids, scales, forms)
        if picks_small(self.round_tokens):
            self.small_calls += 1
            return self.small(x_fp4, x_sf, ids, scales, forms)
        self.big_calls += 1
        return self.big(x_fp4, x_sf, ids, scales, forms)


def _wrap_chain(moe: Any, pick: TilePick) -> None:
    chain = moe._d8_chain  # the bound method

    def _d8_chain(hidden_states, all_rank_num_tokens, _chain=chain, _pick=pick):
        _pick.round_tokens = int(sum(all_rank_num_tokens))
        try:
            return _chain(hidden_states, all_rank_num_tokens)
        finally:
            _pick.round_tokens = None

    moe._d8_chain = _d8_chain


def install(moes: List[Any], mapping: Any, ep_size: int, emit, device: Optional[torch.device] = None,
            fc2_n192: bool = False, tiny: bool = False) -> int:
    """Give every layer that runs ``ctx_cute_experts`` a ``TilePick`` (the tile-128 kernels compiled here, buffers real);
    collective (agreed over the TP group). Returns how many layers. ``fc2_n192`` / ``tiny``: the options above.

    Raises:
        ValueError: on every rank alike when no layer runs the CuTe chain or the tile-128 kernels do not build.
    """
    from torch.utils._python_dispatch import _disable_current_modes

    from ... import dispatch as _dispatch
    from ..ctx_cute_experts import CtxCuteCall

    def build():
        layers = [(i, m) for i, m in moes if isinstance(getattr(m, "_d8_cute", None), CtxCuteCall)]
        if not layers:
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever ctx_tile_pick: no layer runs ctx_cute_experts")
        be0 = layers[0][1].experts.backend
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        small_op = cute_experts_sm103_tile128_fc2_n192 if fc2_n192 else cute_experts_sm103_tile128
        tiny_ok = None
        try:
            with _disable_current_modes():
                small_op.prepare(dev, int(be0.expert_size_per_partition), int(be0.slot_start))
                if tiny:
                    tiny_ok = TinyConfigs(int(be0.expert_size_per_partition), int(be0.slot_start))
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception as error:  # noqa: BLE001 - a build failure must reach the agreement
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever ctx_tile_pick could not build its kernels: {error!r}") from error
        picks = []
        for index, moe in layers:
            big = moe._d8_cute
            small = CtxCuteCall(moe.experts.backend, ep_size, small_op, index, big.counter, dev, emit)
            tiny_call = (CtxCuteCall(moe.experts.backend, ep_size, trtllm_gen_tiny, index, big.counter, dev, emit)
                         if tiny else None)
            picks.append((moe, TilePick(big, small, tiny_call, tiny_ok)))
        return picks

    picks = _dispatch.agreed_install(mapping, build)
    for moe, pick in picks:
        moe._d8_cute = pick
        _wrap_chain(moe, pick)
    return len(picks)
