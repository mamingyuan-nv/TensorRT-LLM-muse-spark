# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The BF16-expert layers' finalize fallback: ``moe.WorkspaceFinalize`` hands a round it cannot finalize in the
workspace (``workspace_round`` 0, or operands the op does not take) to the module's own finalize -- the built-in
``post_expert_norm_combine`` and its two Triton kernels (``modeling_musespark_open``: ``_post_expert_norm_combine_kernel``,
and ``_post_expert_norm_combine_sparse_kernel`` under ``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` from 160 tokens). A
scored run that never takes the fallback never compiles them, so the first fallback while serving would compile one
(the Triton line check's reverse half: the coordinator 11-24, item 13).

* The fallback's record (always on): ``FALLBACK.note`` counts every fallback -- eager and inside a CUDA graph capture
  apart (a graph replay runs what its capture decided and calls nothing here) -- with its reason; the first one logs a
  warning (once per process), and the stats line
  ``<TAG> dep8 finalize_in_workspace fallback: <n> calls since start (<e> eager, <c> in captures); by reason {...}``
  goes out at each of the first ``LINE_FIRST`` fallbacks, then at most every ``LINE_EVERY_S`` seconds (cumulative
  counts: the readout takes the last line before the server's ready line and the last line of the log). Install
  logs ``... fallback counter armed on layers [...]`` (a log without it ran other code). No fallback, no line.

Nothing here touches ``modeling_musespark_open.py`` (a kernel's def line is part of its Triton cache key).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, Optional

#: The stats line: at each of the first LINE_FIRST fallbacks, then at most every LINE_EVERY_S seconds.
LINE_FIRST = 10
LINE_EVERY_S = 60.0


class FallbackRecord:
    """Every fallback of this process (both BF16-expert layers): counts, reasons, the warning and the stats line."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self.total = self.eager = self.captured = 0
        self.reasons: Dict[str, int] = {}
        self._lines = 0
        self._line_at: Optional[float] = None

    def note(self, reason: str, rows: int, layer: Any, capturing: bool, log: Any = None, tag: str = "") -> Optional[str]:
        """One fallback; returns the stats line it logged (None: none this time)."""
        with self._lock:
            self.total += 1
            if capturing:
                self.captured += 1
            else:
                self.eager += 1
            self.reasons[reason] = self.reasons.get(reason, 0) + 1
            first = self.total == 1
            now = self._clock()
            due = self._lines < LINE_FIRST or self._line_at is None or now - self._line_at >= LINE_EVERY_S
            line = None
            if due:
                self._lines += 1
                self._line_at = now
                line = (f"{tag} dep8 finalize_in_workspace fallback: {self.total} calls since start ({self.eager} eager, "
                        f"{self.captured} in captures); by reason {json.dumps(self.reasons, sort_keys=True)}")
        if log is not None:
            if first:
                log.warning_once(
                    f"{tag} dep8 finalize_in_workspace: layer {layer}'s finalize fell back to the module's finalize "
                    f"(the built-in post_expert_norm_combine kernels): {reason}, {rows} rows, "
                    f"{'inside a CUDA graph capture' if capturing else 'eager'}",
                    key="musespark_open.dep8.finalize_in_workspace.fallback")
            if line is not None:
                log.info(line)
        return line


#: The process's record (layers 0 and 61 alike).
FALLBACK = FallbackRecord()
