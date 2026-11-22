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
"""What every pool process says to every other (spec 2.3): identifiers, owners, grains, and the message catalog.

Wire format: one JSON header per message (`{"op": ..., ...}`) plus an optional binary payload (chain hashes, 16 B
each, concatenated). The directory is a single-threaded event loop; every message is asynchronous and small; a chain
travels once, at lookup, and later messages carry a request id and segment ranges only (about 10-12 per request).

Identifiers
- A **block** is `tokens_per_block` tokens; its key is its chain hash (`HASH_BYTES`).
- A **segment** (FA extent) is up to `SEGMENT_BLOCKS` consecutive blocks of one chain, named by its first block's
  chain hash and its block count; the directory splits a segment where chains fork.
- A **window snapshot** belongs to an end block (its chain hash): the window group's pages ending there.
- An **end unit** is a window snapshot plus the segments only it references; eviction takes whole leaf units.
- A **grain** is `GRAIN_BYTES` of one host arena: (machine, numa, segment, offset, count). A full-attention page is
  2 grains, a window page 7 (3,670,016 B), placed contiguously when the free list allows.
- Every object has a **version**, bumped at every owner change; a report naming an older version is void (I1).

Owners (`Owner.kind`): HOST (an arena grain run), GEN (a generation instance + rank + unique request id: its pages),
CTX (a context rank's pages, M4 only). Other copies are registered as WORKING (a context load target), CLEAN (an
identical copy that may go at once) or IN_FLIGHT; there are no unregistered shadows.
"""

import dataclasses
import json
from typing import Any, Dict, Optional, Tuple

HASH_BYTES = 16
SEGMENT_BLOCKS = 32
GRAIN_BYTES = 512 << 10

# owner kinds
HOST, GEN, CTX = "host", "gen", "ctx"
# copy kinds besides the owner
WORKING, CLEAN, IN_FLIGHT = "working", "clean", "in_flight"
# object states
LANDING, OWNED, LEAVING = "landing", "owned", "leaving"
# grain states (I3, I11)
G_FREE, G_WRITING, G_OWNED, G_READ, G_RELEASED, G_QUARANTINED = (
    "free", "writing", "owned", "read", "released", "quarantined")

#: The message catalog: op -> (sender -> receiver, what it does). Field names are the contract; `directory.py`
#: validates them in debug mode.
MESSAGES: Dict[str, Tuple[str, str]] = {
    "hello": ("rank / mover -> directory", "layout fingerprint, this machine's arena export handles"),
    "lookup": ("ctx lookup-ahead -> directory", "the chain's segment hashes + candidate ends; answer: where each "
               "segment is (host grains / on a gen rank, expected landing time) and its version; refreshes ages; "
               "takes no read count"),
    "bind": ("ctx admission -> directory", "queued by the executor thread, answered to the loader thread: read "
             "counts on the slots to read, move-or-copy per segment (2.2 rule 3), 'wait until t' for landing ones"),
    "load_done": ("ctx loader (copy events complete) -> directory", "read count -1"),
    "verified": ("ctx mover -> ctx engine, directory", "the read-back verdict; a mismatch fails the request and voids "
                 "its unit"),
    "sig": ("ctx mover -> directory", "writer-side signatures of newly computed FA blocks, per request"),
    "win_landed": ("ctx mover -> directory", "a window snapshot / rewind tail landed in this machine's arena, "
                   "signed and scanned"),
    "handoff": ("ctx (release_transfer succeeded) -> directory", "owner becomes the gen rank; moved private "
                "segments release their host slots (I14); copied ones are registered as gen working copies"),
    "drop_ok": ("directory -> ctx", "M3 only: registered, the ctx may drop the chain"),
    "precopy_plan": ("directory -> gen", "which blocks of a request, into which grains, done by when"),
    "copied": ("gen pre-copy (copy events complete) -> directory -> the slot machine's mover", "these grains are "
               "written: check them"),
    "landed": ("slot machine's mover -> directory, gen", "every signature matched and the scan is clean: the owner "
               "becomes the host; the gen may release those pages"),
    "gen_end": ("gen -> directory", "a request ended; which blocks have not landed yet"),
    "lost": ("anyone -> directory", "cancelled, failed, a check that did not match: the whole end unit is void (I13)"),
}


@dataclasses.dataclass(frozen=True)
class Grains:
    """A run of host grains: `count` grains from `offset` in arena segment `segment` of (machine, numa)."""
    machine: str
    numa: int
    segment: int
    offset: int
    count: int

    def as_list(self):
        return [self.machine, self.numa, self.segment, self.offset, self.count]

    @classmethod
    def of(cls, v) -> "Grains":
        return cls(str(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]))


@dataclasses.dataclass(frozen=True)
class Owner:
    """Who holds the one copy: HOST grains (one run per block page, by layer group), a GEN request's pages, or a
    CTX rank's pages (M4)."""
    kind: str
    where: Tuple[Any, ...] = ()  # HOST: grain runs; GEN: (instance, rank, unique_rid); CTX: (instance, rank, rid)


def encode(op: str, payload: bytes = b"", **fields) -> Tuple[bytes, bytes]:
    """(header, payload) of one message; `op` must be in MESSAGES."""
    if op not in MESSAGES:
        raise ValueError(f"unknown pool message {op!r}")
    return json.dumps({"op": op, **fields}, separators=(",", ":")).encode(), payload


def decode(header: bytes) -> Dict[str, Any]:
    msg = json.loads(header)
    if msg.get("op") not in MESSAGES:
        raise ValueError(f"unknown pool message {msg.get('op')!r}")
    return msg


def stale(version_seen: int, version_now: int) -> bool:
    """I1: a report about an object is void unless it names the object's current version."""
    return int(version_seen) != int(version_now)


def grains_for(page_bytes: int, grain_bytes: int = GRAIN_BYTES) -> int:
    """Grains one page takes (a full-attention page 2, a window page 7)."""
    return -(-int(page_bytes) // int(grain_bytes))


def first_hash(hashes: bytes, i: int) -> bytes:
    return hashes[i * HASH_BYTES:(i + 1) * HASH_BYTES]


def optional_float(v) -> Optional[float]:
    return None if v is None else float(v)
