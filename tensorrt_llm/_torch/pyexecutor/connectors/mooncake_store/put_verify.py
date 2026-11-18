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
"""DIAGNOSTIC (C8i 2004889): did a page object go bad when it was written, or later, and in whose memory?

C8i found every failing key on 4 of 32 lent-HBM segments. This samples puts on the save thread and answers, per
sampled object:

* put time: right after the put, read the object back (a store get into a registered host buffer) and compare its
  digest with the bytes the put sent (the copy-on-save ring copy, still held). A difference means the write, or the
  read path, already disagrees.
* later: re-read the same object PUT_VERIFY_RECHECK_ENV seconds later (one or more delays). A difference now, when the
  put-time read matched, means the object was overwritten after the put.
* local view: when the object's replica is in this rank's own lent HBM buffer (replica endpoint == this process's
  transfer-engine endpoint, learned from a probe object, and the address inside the lent range), also digest the
  device memory directly (cudaMemcpy of the device address). RDMA view bad + local view good: the transfer or its
  registration reads the wrong memory. Both bad: the memory itself was overwritten.

Every verdict line names key, replica endpoint and address (and segment offset when known). Off unless
PUT_VERIFY_ENV is set (N: sample every Nth put batch, up to PUT_VERIFY_OBJECTS objects of it). Costs a get and a
digest per sampled object.
"""

import ctypes
import hashlib
import os
import threading
import time
from collections import Counter, deque
from typing import Callable, Deque, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

#: Sample every Nth put batch on each save thread (0 or unset: off).
PUT_VERIFY_ENV = "TRTLLM_MOONCAKE_STORE_PUT_VERIFY"
#: Objects verified per sampled batch (default 4).
PUT_VERIFY_OBJECTS_ENV = "TRTLLM_MOONCAKE_STORE_PUT_VERIFY_OBJECTS"
#: Comma-separated recheck delays in seconds (default "30,180").
PUT_VERIFY_RECHECK_ENV = "TRTLLM_MOONCAKE_STORE_PUT_VERIFY_RECHECK_S"
RECHECK_CAPACITY = 2048
REPORT_INTERVAL_S = 60.0
PROBE_PREFIX = "__trtllm_put_verify_probe__"


def put_verify_every() -> int:
    try:
        return max(0, int(os.environ.get(PUT_VERIFY_ENV, "0") or 0))
    except ValueError:
        return 0


def _digest(raw: bytes) -> bytes:
    return hashlib.blake2b(raw, digest_size=16).digest()


def _first_difference(a: bytes, b: bytes) -> Tuple[int, int]:
    """(bytes that differ, first differing offset) of two equal-length byte strings (-1 when equal)."""
    import numpy as np

    x = np.frombuffer(a, dtype=np.uint8)
    y = np.frombuffer(b, dtype=np.uint8)
    n = min(x.size, y.size)
    diff = x[:n] != y[:n]
    count = int(np.count_nonzero(diff)) + abs(x.size - y.size)
    return count, (int(np.argmax(diff)) if count and diff.any() else (n if count else -1))


class PutVerifier:
    """Owned by the worker; `after_put` is called by the save thread(s) after each put batch (module docstring)."""

    def __init__(
        self,
        store,
        rank: int,
        every: int,
        max_object_bytes: int,
        lend_range: Optional[Tuple[int, int]] = None,
        objects: Optional[int] = None,
        delays: Optional[Sequence[float]] = None,
        clock: Callable[[], float] = time.monotonic,
        device_reader: Optional[Callable[[int, int], bytes]] = None,
        hostname: Optional[str] = None,
    ):
        self._store = store
        self._rank = rank
        self._every = max(1, int(every))
        self._objects = int(objects if objects is not None else os.environ.get(PUT_VERIFY_OBJECTS_ENV, "4") or 4)
        if delays is None:
            raw = os.environ.get(PUT_VERIFY_RECHECK_ENV, "30,180")
            delays = [float(x) for x in raw.split(",") if x.strip()]
        self._delays = sorted(float(d) for d in delays)
        self._clock = clock
        self._lend = lend_range
        self._device_reader = device_reader
        self._hostname = hostname
        self._lock = threading.Lock()
        self._batches = 0
        self._slot = (int(max_object_bytes) + 63) // 64 * 64
        self._buffer = None
        self._base = 0
        self._own_endpoint: Optional[str] = None
        self._probed = False
        #: (due, key, size, digest, endpoint, address, put time, remaining delays)
        self._rechecks: Deque[tuple] = deque()
        self.totals: Counter = Counter()
        self.bad_endpoints: Counter = Counter()
        self._report_at = clock() + REPORT_INTERVAL_S

    # -- buffers --

    def _ensure_buffer(self) -> bool:
        if self._buffer is not None:
            return True
        import torch

        size = self._slot * max(1, self._objects)
        buffer = torch.empty(size, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        if self._store.register_buffer(int(buffer.data_ptr()), size) != 0:
            logger.warning(f"mooncake-store rank {self._rank} put-verify: register_buffer refused; off")
            self._every = 1 << 62
            return False
        self._buffer, self._base = buffer, int(buffer.data_ptr())
        return True

    def _read(self, keys: Sequence[str], sizes: Sequence[int]) -> List[Optional[bytes]]:
        """Get `keys` (at most `self._objects`) back into the registered buffer; None for a failed get."""
        addresses = [[self._base + j * self._slot] for j in range(len(keys))]
        try:
            results = list(self._store.batch_get_into_multi_buffers(list(keys), addresses, [[int(z)] for z in sizes]))
        except Exception:  # noqa: BLE001 - diagnostics only
            return [None] * len(keys)
        out = []
        for j, (result, size) in enumerate(zip(results, sizes)):
            ok = isinstance(result, int) and result >= 0
            out.append(ctypes.string_at(addresses[j][0], int(size)) if ok else None)
        return out

    def _places(self, keys: Sequence[str]) -> dict:
        from .store_health import replica_places

        return replica_places(self._store, keys)

    def _learn_own_endpoint(self) -> None:
        """The transfer-engine endpoint replicas in this process's own segments report (a probe put)."""
        self._probed = True
        name = self._hostname or ""
        try:
            from .store_health import replicate_config

            key = f"{PROBE_PREFIX}/{name}/{os.getpid()}"
            config = replicate_config(name)
            args = ([key], [[self._base]], [[8]])
            results = self._store.batch_put_from_multi_buffers(*args, config) if config is not None else (
                self._store.batch_put_from_multi_buffers(*args))
            if results and isinstance(results[0], int) and results[0] >= 0:
                place = self._places([key]).get(key)
                if place is not None and place[0].split(":")[0] == name.split(":")[0]:
                    self._own_endpoint = place[0]
                self._store.remove(key)
        except Exception:  # noqa: BLE001 - local-view checks stay off
            pass
        logger.warning(
            f"mooncake-store rank {self._rank} put-verify on: every {self._every}th put batch, "
            f"{self._objects} objects, rechecks at {self._delays} s; own endpoint {self._own_endpoint}, lent HBM "
            f"{(hex(self._lend[0]), self._lend[1]) if self._lend else None}"
        )

    def _local_view(self, endpoint: str, address: int, size: int) -> Optional[bytes]:
        if self._own_endpoint is None or endpoint != self._own_endpoint:
            return None
        try:
            if self._lend and self._lend[0] <= address < self._lend[0] + self._lend[1]:
                return self._device_reader(address, size) if self._device_reader else None
            return ctypes.string_at(address, size)  # this process's own host segment
        except Exception:  # noqa: BLE001
            return None

    # -- save-thread hook --

    def after_put(self, keys: Sequence[str], addresses: Sequence[int], sizes: Sequence[int]) -> None:
        """`keys` were just put from host `addresses` (still holding the bytes). Samples, verifies and rechecks."""
        with self._lock:
            self._batches += 1
            sample = self._batches % self._every == 0
            if not self._ensure_buffer():
                return
            if not self._probed:
                self._learn_own_endpoint()
            if sample and keys:
                step = max(1, len(keys) // self._objects)
                picked = list(range(0, len(keys), step))[: self._objects]
                self._verify_now([keys[i] for i in picked], [int(addresses[i]) for i in picked],
                                 [int(sizes[i]) for i in picked])
            self._recheck_due()
            self._maybe_report()

    def _verify_now(self, keys, addresses, sizes) -> None:
        sent = [ctypes.string_at(a, z) for a, z in zip(addresses, sizes)]
        back = self._read(keys, sizes)
        places = self._places(keys)
        now = self._clock()
        for key, size, src, got in zip(keys, sizes, sent, back):
            endpoint, address = places.get(key, ("?", 0))
            self.totals["verified"] += 1
            if got is None:
                self.totals["gone_at_put"] += 1
                continue
            if got != src:
                count, first = _first_difference(src, got)
                self.totals["bad_at_put"] += 1
                self.bad_endpoints[endpoint] += 1
                local = self._local_view(endpoint, address, size)
                logger.warning(
                    f"mooncake-store rank {self._rank} put-verify: {key} on {endpoint}@{address:#x} read back WRONG "
                    f"right after the put: {count} of {size} bytes differ, first at {first}"
                    + (f"; local view {'== put' if local == src else '!= put'}" if local is not None else "")
                )
                continue
            if self._delays and len(self._rechecks) < RECHECK_CAPACITY:
                self._rechecks.append((now + self._delays[0], key, size, _digest(src), endpoint, address, now,
                                       tuple(self._delays[1:])))

    def _recheck_due(self) -> None:
        now = self._clock()
        due = []
        while self._rechecks and self._rechecks[0][0] <= now and len(due) < self._objects:
            due.append(self._rechecks.popleft())
        if not due:
            return
        back = self._read([d[1] for d in due], [d[2] for d in due])
        for (when, key, size, digest, endpoint, address, put_at, rest), got in zip(due, back):
            age = now - put_at
            self.totals["rechecked"] += 1
            if got is None:
                self.totals["gone_later"] += 1
                continue
            if _digest(got) != digest:
                self.totals["bad_later"] += 1
                self.bad_endpoints[endpoint] += 1
                local = self._local_view(endpoint, address, size)
                local_text = "" if local is None else (
                    f"; local view {'== put' if _digest(local) == digest else '!= put'}"
                    f"{' (== RDMA view)' if local == got else ''}")
                logger.warning(
                    f"mooncake-store rank {self._rank} put-verify: {key} on {endpoint}@{address:#x} was intact right "
                    f"after the put and is WRONG {age:.0f} s later{local_text}"
                )
                continue
            if rest and len(self._rechecks) < RECHECK_CAPACITY:
                # Keep the order by due time: later delays go to the back.
                self._rechecks.append((put_at + rest[0], key, size, digest, endpoint, address, put_at, rest[1:]))

    def _maybe_report(self) -> None:
        now = self._clock()
        if now < self._report_at:
            return
        self._report_at = now + REPORT_INTERVAL_S
        if not self.totals:
            return
        logger.warning(
            f"mooncake-store rank {self._rank} put-verify: {dict(self.totals)}; bad by endpoint "
            f"{dict(self.bad_endpoints.most_common(8))}; {len(self._rechecks)} rechecks pending"
        )
