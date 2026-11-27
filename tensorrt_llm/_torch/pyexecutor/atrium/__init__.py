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
"""Engine-side seam primitives of the atrium KV cache for the KV cache manager v2 (KVCM v2).

atrium keeps KV of two lifecycles: full-attention (FA) layer groups, where a resumable chain needs every block,
and window layer groups (sliding-window layers, and the speculative drafter's context window when it lives in the same
manager), where a resume point needs only the window before it. This package gives the engine-agnostic atrium core
what it needs from TensorRT-LLM, and nothing else (no policy, no scheduling):

  layout   per layer group: window, page bytes, the GPU pools and their base addresses; the slot ids a request's
           blocks occupy; slot runs merged into byte extents for a copy (``layout.py``)
  keepers  hold a committed chain (FA + windows, optional rewind tail), hold only a window snapshot, allocate fresh
           receive slots to land pulled bytes and publish them into the reuse tree (``keeper.py``)
  fabric   export this rank's GPU pools and host segments as FABRIC handles, map a peer's (``fabric.py``)
  copy     copy-engine copies of slot extents between any two mapped stores (``copier.py``)

Nothing here runs unless ``TRTLLM_ATRIUM=1``; the modules import nothing from the executor.
"""

import os

__all__ = ["enabled"]


def enabled() -> bool:
    """Whether the atrium seam is switched on for this process (``TRTLLM_ATRIUM=1``)."""
    return os.environ.get("TRTLLM_ATRIUM", "0") == "1"
