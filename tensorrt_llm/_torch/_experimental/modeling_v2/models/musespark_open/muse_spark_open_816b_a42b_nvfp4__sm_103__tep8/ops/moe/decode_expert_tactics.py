# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed TRTLLM-gen tactics for the NVFP4 expert call of tep4 decode steps (sm103, sm107).

``trtllm::fp4_block_scale_moe_runner`` takes its ``[tile_n, config]`` tactic from the
autotuner, which profiles one tactic per power-of-two row bucket at warmup, on a dummy
routing, separately on every rank: every row count of 256 to 511 runs the tactic
profiled at 256 rows, where it settles on 64-token tiles.

This table pins the tactic of the stacked expert call (``ring_buddy._nvfp4_call``) per
``(expert window, rows)`` for listed decode row counts of tep4 (8 rows per request at the
DFlash K = 7 verify width), one table per GPU:

* sm107: the 32-token tile the autotuner serves at 128 to 255 rows, for 256 to 384 rows.
  It computes every expert row bitwise as the autotuned tactics whose FC2 has the same
  MMA K; tactics whose FC2 MMA K differs can round a rare row differently in its last
  place (the autotuner picks from both).
* sm103: the 128-token tile the autotuner serves at 512 rows, for 256 to 504 rows. Every
  NVFP4 expert kernel sm103 loads has an MMA K of 64, and every tactic valid at these row
  counts computes every expert row bitwise as the autotuned 64-token tactics.

Row counts and windows not listed, and tuning passes, keep the autotuner. A GPU without a
table is not supported.

The config index is an index into the TRTLLM-gen MoE runner's list of (FC1, FC2) kernel
pairs for one tile N, built from the kernels the running GPU loads, so an entry is only
meaningful for the GPU and kernel library it was measured on; ``fixed_tactic`` also
requires the entry to be a valid config of the call's shape (``get_valid_configs``) and
returns None otherwise.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import torch

#: The 32-token tile the autotuner serves at 128..255 rows (FC1
#: ``t128x32x512u2_s5 … m256x32x128``, FC2 ``t128x32x512_s5 … m256x32x128``), pinned for the
#: 256..384-row decode steps (32 to 48 requests) of the 68-expert ``hot_replicas`` window.
#: Its FC2's MMA K is 128, as is that of the tile-64 tactics the autotuner picks there
#: most, so every expert row is bitwise theirs.
_TILE32_DECODE = (32, 236)

#: ``(local_num_experts, rows) -> (tile_n, config)`` on sm107. Window 68 = the 64 own
#: experts plus 4 hot copies (``hot_replicas``, 33..512 rows).
SM107_TACTICS: Dict[Tuple[int, int], Tuple[int, int]] = {
    (68, rows): _TILE32_DECODE for rows in range(256, 385, 8)
}

#: The 128-token tile the autotuner serves at 512 rows on sm103 (FC1
#: ``t128x128x512_s3x3x3x3x1x3 … m256x128x64``, FC2 ``t128x128x256_s6 … m256x128x64``), pinned
#: for the 256..504-row decode steps (32 to 63 requests) of the 68-expert window.
_SM103_TILE128_DECODE = (128, 4)

#: ``(local_num_experts, rows) -> (tile_n, config)`` on sm103.
SM103_TACTICS: Dict[Tuple[int, int], Tuple[int, int]] = {
    (68, rows): _SM103_TILE128_DECODE for rows in range(256, 505, 8)
}

_TABLES = {(10, 3): SM103_TACTICS, (10, 7): SM107_TACTICS}


def table_for(capability: Tuple[int, int]) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """The table of a device capability: sm103 or sm107; any other GPU is not supported."""
    table = _TABLES.get(tuple(capability))
    if table is None:
        raise NotImplementedError(
            f"decode expert tactics: no table for compute capability {tuple(capability)} "
            "(measured for sm103 and sm107 only)"
        )
    return table


@lru_cache(maxsize=None)
def _valid(act_type: int, top_k: int, hidden: int, intermediate: int, window: int, rows: int):
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    runner = FP4BlockScaleMoERunner.runner_dict.get((act_type,))
    if runner is None:
        runner = torch.classes.trtllm.FP4BlockScaleMoERunner(act_type)
        FP4BlockScaleMoERunner.runner_dict[(act_type,)] = runner
    configs = runner.get_valid_configs(top_k, hidden, intermediate, window, rows)
    return frozenset(tuple(int(v) for v in c) for c in configs)


def fixed_tactic(
    device: torch.device,
    act_type: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    window: int,
    rows: int,
) -> Optional[List[int]]:
    """The pinned ``[tile_n, config]`` of an expert call, or None to leave it to the autotuner.

    None when the ``(window, rows)`` is not listed, the call is not the SwiGLU expert
    (``act_type`` 0), or the listed tactic is not a valid config of the call's shape; a
    device without a table raises (``table_for``).
    """
    if act_type != 0:
        return None
    tactic = table_for(torch.cuda.get_device_capability(device)).get((window, rows))
    if tactic is None:
        return None
    if tactic not in _valid(act_type, top_k, hidden, intermediate, window, rows):
        return None
    return list(tactic)


def run_fixed(
    tactic: List[int],
    inputs: List[Optional[torch.Tensor]],
    num_experts: int,
    top_k: int,
    intermediate: int,
    window: int,
    routing_method_type: int,
    act_type: int,
    tune_max_num_tokens: int,
) -> List[torch.Tensor]:
    """The unfinalized pre-routed expert call on ``tactic``, without the autotuner.

    ``inputs`` are ``FP4BlockScaleMoEInputs``'s 18 tensors in order (``routing_logits``
    None, ``topk_weights`` / ``topk_ids`` the caller's). Returns what
    ``trtllm::fp4_block_scale_moe_runner`` returns for ``do_finalize=False``.
    """
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    runner = FP4BlockScaleMoERunner(
        num_experts,
        top_k,
        None,
        None,
        intermediate,
        0,
        window,
        None,
        routing_method_type,
        False,
        act_type,
        tune_max_num_tokens=tune_max_num_tokens,
    )
    return runner(inputs, tactic=tactic)


#: The ``tep8_expert_pin`` knob, GB300 port of the sm107 TEP8 pin (VR 42cea993c0; t48 swarm 12-02, default off):
#: ``MUSESPARK_OPEN_TEP8_EXPERT_PIN=1`` pins the ``(tile_n, config)`` of the TEP8 F11 two-window (64-expert) NVFP4 expert
#: call at the listed decode row counts to the config the sm103 re-sweep under real MSO routing measured fastest
#: (lanes/t48opt/port_gemm, t48_expert_probe.py). Every sm103 NVFP4 expert kernel has an MMA K of 64, so every valid
#: config of any tile computes every expert row bitwise (the probe re-checks it per row count). A prerouted call
#: (``ring_buddy._tep8_prerouted_call``: 9..128 rows) takes a pin only on its tables' tile (``_prerouted_tile``); the
#: 129..256-row wide-balance stacked call (routed by the runner) takes any tile. Other rows keep the stock config.
#: ``MUSESPARK_OPEN_TEP8_EXPERT_PIN_TABLE="<rows>[-<rows>]:<tile>,<config>;..."`` (only with the knob on) replaces the table, for
#: the in-server A/B of probe candidates. Config indices are per kernel library: an entry that is not a valid config of
#: the call's shape is dropped (``_valid``), never run.
TEP8_PIN_WINDOW = 64
#: Lyris 4004984 (image 289c160a7f, libtensorrt_llm of the MR !179 points; t48_expert_probe.py, real routing,
#: lockstep max over 8 ranks, isolated, no PDL): 128 rows [16, 54] (the served default) 102.4 -> [16, 20] 97.8 us;
#: 248 rows [32, 54] 165.6 -> [32, 6] 128.1 us (the best tile-32 config, the w256 prerouted tables' tile); 64 rows:
#: no config beats the default [8, 75] by more than 0.2 us (not pinned). Every config bitwise (88 / 64 / 142 of 142).
#: Bands of decode rows (multiples of 8 in a band share its pin).
SM103_TEP8_PINS: Dict[int, Tuple[int, int]] = {
    **{rows: (16, 20) for rows in range(65, 129)},
    **{rows: (32, 6) for rows in range(129, 257)},
}
#: Window 40 (``online_replicas``' 32 + R window at R = 8): ``MUSESPARK_OPEN_TEP8_EXPERT_PIN_W40=1`` pins that window's
#: 65..256-row calls (``SM103_TEP8_PINS_W40``; ``MUSESPARK_OPEN_TEP8_EXPERT_PIN_W40_TABLE``, the syntax above, replaces
#: it), independently of the window-64 knob. GB300 isolated sweep of the prerouted op on a 40-expert stack (skewed
#: synthetic routing, CUDA graph of 10 calls, no PDL): at 72 / 96 / 128 / 136 / 192 / 248 rows every config of tiles
#: 8 / 16 / 32 / 64 writes every expert row bitwise the stock default's (224 of 224 each), and the 64-token tile is the
#: fastest (128 rows: stock [32, 54] 32.8 -> [64, 6] 29.3 us; 72 rows: [16, 54] 23.2 -> [64, 4] 15.5 us; 248 rows:
#: stock [64, 7] 31.3 -> [64, 6] 31.1 us). The prerouted tables of a pinned row count are written at the pin's tile
#: (``online_replicas._Layer.meta_tile`` and ``ring_buddy._route_tail_tile``).
TEP8_PIN_W40 = 40
SM103_TEP8_PINS_W40: Dict[int, Tuple[int, int]] = {
    **{rows: (64, 4) for rows in range(65, 97)},
    **{rows: (64, 6) for rows in range(97, 257)},
}
#: window -> (knob, table override, default table)
_TEP8_PIN_KNOBS = {
    TEP8_PIN_WINDOW: ("MUSESPARK_OPEN_TEP8_EXPERT_PIN", "MUSESPARK_OPEN_TEP8_EXPERT_PIN_TABLE", SM103_TEP8_PINS),
    TEP8_PIN_W40: (
        "MUSESPARK_OPEN_TEP8_EXPERT_PIN_W40",
        "MUSESPARK_OPEN_TEP8_EXPERT_PIN_W40_TABLE",
        SM103_TEP8_PINS_W40,
    ),
}


@lru_cache(maxsize=None)
def _tep8_pins(window: int = TEP8_PIN_WINDOW) -> Optional[Dict[int, Tuple[int, int]]]:
    """The pin table of ``window`` when its knob is on (``_TEP8_PIN_KNOBS``: the env table if set, else the default
    table), else None (also for a window without a knob)."""
    import os

    knob = _TEP8_PIN_KNOBS.get(int(window))
    if knob is None or os.environ.get(knob[0], "0").strip() != "1":
        return None
    spec = os.environ.get(knob[1], "").strip()
    if not spec:
        return dict(knob[2])
    table: Dict[int, Tuple[int, int]] = {}
    for item in spec.split(";"):
        if not item.strip():
            continue
        rows, pin = item.split(":")
        tile, config = pin.split(",")
        lo, _, hi = rows.partition("-")
        for r in range(int(lo), int(hi or lo) + 1):
            table[r] = (int(tile), int(config))
    return table


_TEP8_PIN_LOGGED: set = set()


def tep8_pin_tactic(
    device: torch.device,
    act_type: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    window: int,
    rows: int,
    tile: Optional[int] = None,
) -> Optional[Tuple[int, int]]:
    """The pinned ``(tile_n, config)`` of a TEP8 two-window call, or None (the stock config): the window's knob on (the
    64-expert window, or window 40 with ``MUSESPARK_OPEN_TEP8_EXPERT_PIN_W40``), sm103, the SwiGLU expert, a listed row
    count, its tile == ``tile`` when one is required (a prerouted call's tables tile), and a valid config of the
    call's shape. Logs once per (window, rows, pin) on first use."""
    pins = _tep8_pins(int(window))
    if pins is None or act_type != 0:
        return None
    pin = pins.get(int(rows))
    if pin is None or (tile is not None and pin[0] != int(tile)):
        return None
    if tuple(torch.cuda.get_device_capability(device)) != (10, 3):
        return None
    if tuple(pin) not in _valid(act_type, top_k, hidden, intermediate, window, rows):
        return None
    if (int(window), int(rows), tuple(pin)) not in _TEP8_PIN_LOGGED:
        _TEP8_PIN_LOGGED.add((int(window), int(rows), tuple(pin)))
        from tensorrt_llm.logger import logger

        logger.info(
            f"[musespark_open] tep8_expert_pin: {rows}-row window-{window} expert calls run pinned [tile, config] "
            f"{list(pin)}"
            + (" (prerouted tables tile)" if tile is not None else " (routed call)")
        )
    return tuple(pin)
