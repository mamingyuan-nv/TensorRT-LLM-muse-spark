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
"""The pool evictor's LRU clock (eviction.py): when an end was last used, and how much older a small end is ordered.

Pure bookkeeping in the evictor process; nothing here does I/O or runs on a rank.

Decode-end refresh (DECODE_END_REFRESH_ENV=1 on the context ranks and on the disaggregated frontend; default off).
An end's LRU time is its last use. Without the switch that is the moment its prompt end reached the evictor (the end
of prefill, once its saves landed), yet the generation server goes on using the conversation's KV until the response
is finished, and a client's idle time starts there (the scoring harness caps a session's idle at 300 s, counted from
the end of the previous response). With the switch, a context rank's endpoint message names its request (the
disaggregated request id both roles use, `py_request_id`), and the frontend sends the evictor that id when the
generation response has finished (REFRESH_MAGIC; tensorrt_llm/serve/decode_end_refresh.py). The evictor then re-ages
the end and the retained ends on its path, exactly as a save of that end would (`UnitIndex.refresh`), at the time
the message arrives. Nothing runs on a generation rank, and no rank waits for anything.
  * A finish that arrives before its end's endpoint (a decode shorter than the save) needs nothing: the endpoint, when
    it comes, is stamped later still (counted `early`).
  * A finish whose end left the index (the next turn's endpoint GC retired it, or the LRU evicted it during the
    decode) is counted (`gone`) and changes nothing.
  * An end whose finish never comes keeps its save time (`expired`, once its id is forgotten).
  * A refresh never moves an end to an earlier time.
At a fixed pool the refresh buys no residence: every end now stays its decode time longer after its save, so the LRU
horizon counted from the (later) stamp is shorter by about the mean decode time. What changes is the order. Without
it a conversation that idles T seconds keeps its chain iff T + its own decode time < the horizon counted from the
save; with it, iff T < the horizon counted from the end of its response -- every conversation is judged by the same
clock its client uses.

Small-end lead (--demote-small-ratio R, with --demote-small-tokens N). A small end (prompt end under N tokens) is
ordered R x the measured median LRU eviction age older (`EvictionAges`), instead of the fixed --demote-small-s. A
fixed 300 s lead with an eviction age under 300 s (GL10 269 s, GL14 265 s) makes every small end the first to go the
moment it is saved; R = 0.5 lets it live about half the horizon. Until enough evictions are measured the fixed lead
applies.
"""

import json
from collections import OrderedDict, deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "DECODE_END_REFRESH_ENV",
    "REFRESH_MAGIC",
    "DecodeEndRefresh",
    "EvictionAges",
    "refresh_message",
]

#: "1" on the context ranks (an endpoint message carries its request id) and on the disaggregated frontend (a finished
#: generation request's id goes to the evictor). The frontend module (tensorrt_llm/serve/decode_end_refresh.py) keeps
#: its own copy of this name and of REFRESH_MAGIC (it must not import the connector package); a test checks they agree.
DECODE_END_REFRESH_ENV = "TRTLLM_MOONCAKE_STORE_DECODE_END_REFRESH"
#: Frontend -> evictor (the evictor's PULL socket): frames [tag, JSON header {"ids": [request ids]}, b""].
REFRESH_MAGIC = b"mooncake-store-refresh/1"
#: Request ids whose prompt end the evictor remembers until their finish comes (oldest forgotten first), and how long.
REQUEST_ENDS_CAP = 1 << 17
REQUEST_ENDS_TTL_S = 1800.0
#: Finishes that came before their request's endpoint, kept this long only to count them when the endpoint follows.
EARLY_CAP = 1 << 15
EARLY_TTL_S = 300.0


def refresh_message(request_ids: Sequence[int]) -> List[bytes]:
    """The frames of one decode-end refresh: the ids of requests whose generation finished."""
    return [REFRESH_MAGIC, json.dumps({"ids": [int(r) for r in request_ids]}, separators=(",", ":")).encode(), b""]


class DecodeEndRefresh:
    """Request id -> its prompt end, from the endpoint messages; a finished request re-ages that end.

    `index` is the evictor's `UnitIndex` (its `units` and `refresh`); `clock` the evictor's clock.
    """

    def __init__(self, index, *, clock):
        self.index = index
        self._clock = clock
        #: Request id -> (uid of its prompt end, when the endpoint came), oldest first.
        self.ends: "OrderedDict[int, Tuple[bytes, float]]" = OrderedDict()
        #: Request ids whose finish came before their endpoint -> when.
        self.early: "OrderedDict[int, float]" = OrderedDict()
        self.stats: Dict[str, int] = {
            "saved": 0, "refreshed": 0, "gone": 0, "unknown": 0, "early": 0, "expired": 0, "forgotten": 0,
        }
        #: Seconds the refreshes moved their ends' LRU time, summed (refresh time - the end's time before): the decode
        #: time, plus the save's landing, the LRU no longer counts against the end.
        self.moved_s = 0.0

    def saved(self, request_id: int, unit) -> None:
        """An endpoint naming `request_id` was indexed as `unit`."""
        if self.early.pop(request_id, None) is not None:
            # Its generation finished first: the endpoint's own stamp (now) is the later one already.
            self.stats["early"] += 1
            return
        self.ends[request_id] = (unit.uid, self._clock())
        self.ends.move_to_end(request_id)
        self.stats["saved"] += 1
        while len(self.ends) > REQUEST_ENDS_CAP:
            self.ends.popitem(last=False)
            self.stats["forgotten"] += 1

    def finished(self, request_id: int) -> None:
        """The frontend says `request_id`'s generation response has finished: re-age its end."""
        now = self._clock()
        entry = self.ends.pop(request_id, None)
        if entry is None:
            self.stats["unknown"] += 1
            self.early[request_id] = now
            self.early.move_to_end(request_id)
            while len(self.early) > EARLY_CAP:
                self.early.popitem(last=False)
            return
        unit = self.index.units.get(entry[0])
        if unit is None:
            self.stats["gone"] += 1
            return
        before = unit.stamp
        self.index.refresh(unit, now)
        self.moved_s += max(0.0, now - before)
        self.stats["refreshed"] += 1

    def expire(self, now: float) -> None:
        """Forget ends whose finish did not come within REQUEST_ENDS_TTL_S, and early finishes past EARLY_TTL_S."""
        ends = self.ends
        while ends:
            _, at = next(iter(ends.values()))
            if now - at <= REQUEST_ENDS_TTL_S:
                break
            ends.popitem(last=False)
            self.stats["expired"] += 1
        early = self.early
        while early and now - next(iter(early.values())) > EARLY_TTL_S:
            early.popitem(last=False)

    def report(self) -> str:
        s = self.stats
        mean = self.moved_s / s["refreshed"] if s["refreshed"] else 0.0
        return (f"decode-end refresh: ends named {s['saved']}, refreshed {s['refreshed']} (moved {mean:.1f} s on "
                f"average), gone before the finish {s['gone']}, finish before the end {s['early']}, unknown "
                f"{s['unknown']}, never finished {s['expired']}, forgotten {s['forgotten']}, waiting {len(self.ends)}")


class EvictionAges:
    """The median LRU eviction age of ordinary ends (clean, not small): seconds from an end's last use (its save, or
    its decode-end refresh) to its eviction, over the last WINDOW such evictions; recomputed every EVERY additions once
    MIN_SAMPLES are in. The small-end lead (--demote-small-ratio) is a proportion of it."""

    WINDOW = 2048
    EVERY = 128
    MIN_SAMPLES = 256

    def __init__(self):
        self.ages: Deque[float] = deque(maxlen=self.WINDOW)
        self.median: Optional[float] = None
        self.count = 0
        self._since = 0

    def add(self, age: float) -> bool:
        """Record one eviction's age; True when the median was recomputed."""
        self.ages.append(float(age))
        self.count += 1
        self._since += 1
        if len(self.ages) < self.MIN_SAMPLES or (self.median is not None and self._since < self.EVERY):
            return False
        self._since = 0
        ordered = sorted(self.ages)
        self.median = ordered[len(ordered) // 2]
        return True
