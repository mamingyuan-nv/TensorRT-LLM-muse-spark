# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The unified KV pool (v6 spec: dep_kvcm/03_design/v6_unified_pool/30_UNIFIED_POOL_SPEC.md, milestone M1).

One owner per object at any time (a full-attention extent of up to 32 blocks, a window snapshot, a rewind tail): the
generation rank's pages while it decodes, a host arena slot once its copy landed and matched the writer's signature,
the context rank's pages only while it prefills. A directory process keeps owners, read counts, versions and ages;
movers on every machine sign, check landings and read back loads; the engines copy with the copy engine straight from
and to arena addresses (this machine over C2C, other machines over NVLink).

Modules (each owns its part; the interfaces between them are `protocol` and `arena.HostArena`):
- `protocol`: the messages and identifiers every process speaks (spec 2.3).
- `layout`: the layout fingerprint and which layer group is full attention / a window.
- `arena`: host arena backends behind one interface (own cuMem arena by default, anonymous memory, Mooncake as an
  allocator); mapping only -- the free lists live in the directory.
- `directory`, `client`, `remote`, `mover`, `ctx_side`, `gen_side`: see their module docs.

Every switch is off by default; `settings()` reads them once per process.
"""

import dataclasses
import os

#: off | copy | unique. `copy`: the pool replaces the store but keeps write-through (the context rank writes new
#: full-attention blocks into the arena, no move at hand-off, no pre-copy) -- an attribution arm only. `unique`: the
#: generation rank's pages are the only copy while it decodes (milestone M1).
POOL_ENV = "TRTLLM_KV_POOL"
DIRECTORY_ENV = "TRTLLM_KV_POOL_DIRECTORY"  # the directory's address file
PRECOPY_GIBPS_ENV = "TRTLLM_KV_POOL_PRECOPY_GIBPS"  # per generation GPU, the same on every rank of an instance
PRECOPY_LEAD_S_ENV = "TRTLLM_KV_POOL_PRECOPY_LEAD_S"
PLACEMENT_ENV = "TRTLLM_KV_POOL_PLACEMENT"  # global | ctx
LOCAL_WEIGHT_ENV = "TRTLLM_KV_POOL_LOCAL_WEIGHT"  # global placement: weight of this generation machine's own arena
READBACK_ENV = "TRTLLM_KV_POOL_READBACK"  # share of every load read back and checked (1.0)
REFERENCE_ENV = "TRTLLM_KV_POOL_REFERENCE"  # gates only: also write through the mainline store, compare every load
ARENA_ENV = "TRTLLM_KV_POOL_ARENA"  # cumem | anon | mooncake: the host arena backend (arena.py)

MODES = ("off", "copy", "unique")
PLACEMENTS = ("global", "ctx")
ARENAS = ("cumem", "anon", "mooncake")


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else float(default)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number") from exc


@dataclasses.dataclass(frozen=True)
class PoolSettings:
    mode: str = "off"
    directory: str = ""
    precopy_gibps: float = 12.0
    precopy_lead_s: float = 1.5
    placement: str = "global"
    local_weight: float = -1.0  # < 0: by capacity share
    readback: float = 1.0
    reference: bool = False
    arena: str = "cumem"

    @property
    def on(self) -> bool:
        return self.mode != "off"

    @property
    def unique(self) -> bool:
        return self.mode == "unique"

    def check(self) -> "PoolSettings":
        if self.mode not in MODES:
            raise ValueError(f"{POOL_ENV}={self.mode!r}: one of {MODES}")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"{PLACEMENT_ENV}={self.placement!r}: one of {PLACEMENTS}")
        if self.arena not in ARENAS:
            raise ValueError(f"{ARENA_ENV}={self.arena!r}: one of {ARENAS}")
        if self.on and not self.directory:
            raise ValueError(f"{POOL_ENV}={self.mode} needs {DIRECTORY_ENV}")
        if not 0.0 <= self.readback <= 1.0:
            raise ValueError(f"{READBACK_ENV}={self.readback}: a share in [0, 1]")
        if self.precopy_gibps <= 0 or self.precopy_lead_s < 0:
            raise ValueError(f"{PRECOPY_GIBPS_ENV} must be > 0 and {PRECOPY_LEAD_S_ENV} >= 0")
        return self


def settings() -> PoolSettings:
    """The process's pool switches (environment, read on every call: callers keep the result)."""
    return PoolSettings(
        mode=os.environ.get(POOL_ENV, "off").strip() or "off",
        directory=os.environ.get(DIRECTORY_ENV, "").strip(),
        precopy_gibps=_float(PRECOPY_GIBPS_ENV, 12.0),
        precopy_lead_s=_float(PRECOPY_LEAD_S_ENV, 1.5),
        placement=os.environ.get(PLACEMENT_ENV, "global").strip() or "global",
        local_weight=_float(LOCAL_WEIGHT_ENV, -1.0),
        readback=_float(READBACK_ENV, 1.0),
        reference=os.environ.get(REFERENCE_ENV, "0").strip() == "1",
        arena=os.environ.get(ARENA_ENV, "cumem").strip() or "cumem",
    ).check()
