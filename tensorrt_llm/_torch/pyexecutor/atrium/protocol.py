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
"""Wire format between atrium ranks and the directory service, and the chain keys.

Standalone (numpy and msgpack only): the service imports it without ``tensorrt_llm``.

Messages are msgpack maps ``{"t": <type>, ...}``. Arrays travel as raw little-endian bytes (``pack``/``unpack``), so a
4,200-block slot list is one 34 KB binary field, not 4,200 msgpack integers. Per request the ctx sends its chain keys
once (``admit``); every later message names the request and block positions only.

Chain keys. A block's key identifies the whole token prefix up to the end of that block (prefix-chained), so the
directory can binary-search a request's keys for the longest resident prefix. The keys here are atrium's own (only
atrium participants compare them; the generation side never computes them): 128 bits, two independent 64-bit lanes,
each a polynomial hash over mixed per-block hashes, computed vectorised in numpy (~0.2 ms for 4,200 blocks; the KVCM's
SHA-256 chain costs a Python object per block). Accidental collision probability ~2^-128 per pair.
"""

from typing import Dict, Optional, Sequence

import msgpack
import numpy as np

__all__ = [
    "KEY_BYTES",
    "SlotList",
    "chain_keys",
    "decode",
    "encode",
    "pack",
    "split_global_slot",
    "global_slot",
    "unpack",
]

KEY_BYTES = 16
#: Host slot ids are global: (arena index << 32) | slot within the arena's layer group.
ARENA_SHIFT = 32
ARENA_MASK = (1 << ARENA_SHIFT) - 1

# message types, ranks -> service
HELLO = "hello"  # register a participant (GPU rank + its host arena)
ADMIT = "admit"  # ctx: lookup + acquire for a request (keys sent once)
LANDED = "landed"  # ctx: loads of a request landed (or failed): release the lease
PREFILL = "prefill"  # ctx: prefill done: FA blocks + window snapshot are resident here
CTX_FREE = "ctx_free"  # ctx: the request's cache was handed to atrium (request ended on the ctx)
CLAIM = "claim"  # gen: the prompt KV of a request arrived here (FA home -> this gen)
GEN_DONE = "gen_done"  # gen: decode ended, the prompt FA is held here
DONE = "done"  # a move finished (ok) or was given up
FREE = "free"  # free bytes per lifecycle of a GPU location
PEER = "peer"  # ask for a peer's GPU pool export
STATS = "stats"  # ask for the service's counters
BYE = "bye"
CONFIG = "config"  # an operator's runtime switch (any sender): applied by the service, passed on to every rank
PREFETCH = "prefetch"  # ctx ingress rank -> service -> the ctx rank a new request is placed on: look it up now

# service -> ranks
WELCOME = "welcome"
READY = "ready"  # the directory is built: locations, arenas
PLAN = "plan"  # answer to ADMIT
ACK = "ack"  # answer to PREFILL (what the directory recorded)
ORDERS = "orders"  # moves to execute, drops to apply
PEER_EXPORT = "peer_export"
STATS_REPLY = "stats_reply"


def encode(msg: dict) -> bytes:
    return msgpack.packb(msg, use_bin_type=True)


def decode(raw: bytes) -> dict:
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)


def pack(arr, dtype=np.int64) -> bytes:
    """Little-endian raw bytes of an integer array."""
    return np.ascontiguousarray(np.asarray(arr, dtype=dtype)).astype(np.dtype(dtype).newbyteorder("<"), copy=False).tobytes()


def unpack(raw: Optional[bytes], dtype=np.int64) -> np.ndarray:
    if raw is None:
        return np.empty(0, dtype)
    return np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<")).astype(dtype, copy=False)


def global_slot(arena: int, slot) -> np.ndarray:
    return (np.int64(arena) << ARENA_SHIFT) | np.asarray(slot, np.int64)


def split_global_slot(g) -> tuple:
    g = np.asarray(g, np.int64)
    return g >> ARENA_SHIFT, g & ARENA_MASK


# --------------------------------------------------------------------------------------------- chain keys
_M64 = (1 << 64) - 1


def _inv64(a: int) -> int:
    """Inverse of an odd number modulo 2^64 (Newton)."""
    x = a
    for _ in range(6):
        x = (x * (2 - a * x)) & _M64
    assert (a * x) & _M64 == 1
    return x


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: a bijection on uint64 with full avalanche."""
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


class _Lane:
    def __init__(self, seed: int, tpb: int):
        rng = np.random.Generator(np.random.PCG64(seed))
        self.m = (rng.integers(0, 2**63, size=tpb, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)
        r = int(rng.integers(0, 2**62)) * 2 + 1
        self.r = np.uint64(r)
        self.rinv = np.uint64(_inv64(r))
        self.c = np.uint64(int(rng.integers(0, 2**63)) | 1)
        self._pow = np.empty(0, np.uint64)
        self._ipow = np.empty(0, np.uint64)

    def powers(self, n: int):
        if self._pow.size < n:
            m = max(n, 2 * self._pow.size, 1024)
            with np.errstate(over="ignore"):
                self._pow = np.cumprod(np.full(m, self.r, np.uint64)) * self.rinv  # r^0 .. r^(m-1)
                self._ipow = np.cumprod(np.full(m, self.rinv, np.uint64)) * self.r
        return self._pow[:n], self._ipow[:n]


_LANES: Dict[int, tuple] = {}


def _lanes(tpb: int):
    lanes = _LANES.get(tpb)
    if lanes is None:
        lanes = (_Lane(0xA7121A0 + tpb, tpb), _Lane(0x5EED0F1 + 7 * tpb, tpb))
        _LANES[tpb] = lanes
    return lanes


def _salt64(salt: Optional[bytes], lane: int) -> np.uint64:
    if not salt:
        return np.uint64(0x9E3779B97F4A7C15 + lane)
    import hashlib

    return np.uint64(int.from_bytes(hashlib.blake2b(salt, digest_size=8, person=b"atrium%d" % lane).digest(), "little"))


def chain_keys(tokens: Sequence[int], tokens_per_block: int, num_blocks: int, salt: Optional[bytes] = None) -> bytes:
    """Keys of blocks [0, num_blocks) of ``tokens`` as one bytes blob of ``num_blocks * KEY_BYTES``.

    Key i depends on exactly tokens [0, (i + 1) * tokens_per_block) and ``salt`` (reuse scope: LoRA id, cache salt).
    """
    tpb = int(tokens_per_block)
    n = int(num_blocks)
    if n <= 0:
        return b""
    t = np.asarray(tokens[: n * tpb], dtype=np.int64)
    if t.size < n * tpb:
        raise ValueError(f"{t.size} tokens cannot make {n} blocks of {tpb}")
    blocks = t.reshape(n, tpb).astype(np.uint64)
    out = np.empty((n, 2), np.uint64)
    pos = np.arange(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for li, lane in enumerate(_lanes(tpb)):
            g = _mix((blocks * lane.m[None, :]).sum(axis=1, dtype=np.uint64) ^ (lane.c * np.uint64(li + 1)))
            pw, ipw = lane.powers(n)
            # P_i = salt * r^(i+1) + sum_{j<=i} g_j r^(i-j)  (mod 2^64), as r^i * cumsum(g_j r^-j)
            acc = np.cumsum(g * ipw, dtype=np.uint64) * pw + _salt64(salt, li) * pw * lane.r
            out[:, li] = _mix(acc ^ (pos * lane.c))
    return out.astype("<u8", copy=False).tobytes()


def key_list(blob: bytes) -> list:
    """The keys of a blob as a list of bytes objects (the directory's dict keys). numpy's fixed-width bytes drop
    trailing NUL bytes, which keeps distinct keys distinct (all keys have the same width); every key of the
    deployment goes through this function, so the form is the same everywhere."""
    return np.frombuffer(blob, dtype=f"S{KEY_BYTES}").tolist()


class SlotList:
    """A per-block slot list backed by an int64 array: what the directory keeps on a copy. The core only slices and
    concatenates slot lists (``slots[i:j]``, ``x + y``), so an array-backed list keeps every call O(1) in Python
    operations instead of O(blocks); -1 marks a block whose page is not known yet."""

    __slots__ = ("a",)

    def __init__(self, a):
        self.a = np.asarray(a, np.int64)

    def __getitem__(self, k):
        r = self.a[k]
        return SlotList(r) if isinstance(k, slice) else int(r)

    def __add__(self, other):
        o = other.a if isinstance(other, SlotList) else np.asarray(other, np.int64)
        return SlotList(np.concatenate([self.a, o]))

    def __len__(self):
        return int(self.a.size)

    def __iter__(self):
        return iter(self.a.tolist())

    def __array__(self, dtype=None, copy=None):
        return self.a if dtype is None else self.a.astype(dtype)

    def __eq__(self, other):
        return np.array_equal(self.a, np.asarray(other, np.int64))

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return f"SlotList({self.a.tolist()[:8]}{'...' if self.a.size > 8 else ''})"
