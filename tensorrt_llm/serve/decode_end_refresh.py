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
"""Decode-end LRU refresh, frontend side (TRTLLM_MOONCAKE_STORE_DECODE_END_REFRESH=1 on the disaggregated frontend).

When a generation request has finished, its disaggregated request id goes to the Mooncake store's pool evictor, which
re-ages the prompt end the context server saved for that request
(`tensorrt_llm/_torch/pyexecutor/connectors/mooncake_store/lru_rules.py`). The frontend sees every response finish
and is no lockstep rank: nothing runs on the generation ranks for it.

One small non-blocking ZMQ PUSH per finished request, on the event loop that finishes it (about 31 per second over
all of the frontend's workers at 12 nodes). The evictor's address is TRTLLM_MOONCAKE_STORE_EVICTOR as the context
ranks read it: host:port, file:<path> (the file the evictor writes once it listens: "host:port [job id]", read here
without waiting) or env:<NAME>. Until it resolves, or while the evictor cannot take more, a finish is dropped and
counted: a missed refresh leaves an end at its save time, nothing worse.

This module must not import the connector package (that imports the executor), so the switch's name and the message
tag are written out here as well as in lru_rules.py; a unit test checks the two agree.
"""

import json
import os
import time
from typing import Optional

from tensorrt_llm.logger import logger

__all__ = ["DECODE_END_REFRESH_ENV", "DecodeEndRefresher"]

DECODE_END_REFRESH_ENV = "TRTLLM_MOONCAKE_STORE_DECODE_END_REFRESH"
EVICTOR_ENV = "TRTLLM_MOONCAKE_STORE_EVICTOR"
#: = lru_rules.REFRESH_MAGIC: frames [tag, JSON header {"ids": [request ids]}, b""].
REFRESH_MAGIC = b"mooncake-store-refresh/1"
SEND_HWM = 4096
#: Seconds between two attempts to read an unresolved address.
RESOLVE_RETRY_S = 1.0
REPORT_S = 60.0


class DecodeEndRefresher:
    """Sends the evictor the id of every generation request that finished (`finished`), from one thread."""

    def __init__(self, address: str):
        self._spec = address.strip()
        self._socket = None
        self._context = None
        self._retry_at = 0.0
        self.address: Optional[str] = None
        self.sent = 0
        self.dropped = 0
        self.unresolved = 0
        self.unnamed = 0
        self._error_logged = False
        self._report_at = time.monotonic() + REPORT_S

    @staticmethod
    def from_env() -> Optional["DecodeEndRefresher"]:
        """The refresher the environment asks for, or None (the switch is off, or there is no evictor)."""
        if os.environ.get(DECODE_END_REFRESH_ENV, "0") != "1":
            return None
        spec = os.environ.get(EVICTOR_ENV, "").strip()
        if not spec:
            logger.warning(f"{DECODE_END_REFRESH_ENV}=1 but {EVICTOR_ENV} is unset: no decode-end refresh")
            return None
        logger.info(f"decode-end refresh: finished generation requests are named to the pool evictor ({spec})")
        return DecodeEndRefresher(spec)

    def _resolve(self) -> Optional[str]:
        spec = self._spec
        if spec.startswith("env:"):
            return os.environ.get(spec[len("env:"):], "").strip() or None
        if not spec.startswith("file:"):
            return spec or None
        try:
            with open(spec[len("file:"):]) as handle:
                fields = handle.readline().split()
        except OSError:
            return None
        # A file an earlier job of the same deployment left names that job's evictor: not ours.
        job = os.environ.get("SLURM_JOB_ID")
        if not fields or (len(fields) > 1 and job and fields[1] != job):
            return None
        return fields[0]

    def _connected(self) -> bool:
        if self._socket is not None:
            return True
        now = time.monotonic()
        if now < self._retry_at:
            return False
        self._retry_at = now + RESOLVE_RETRY_S
        address = self._resolve()
        if address is None:
            return False
        import zmq

        self._context = zmq.Context()
        socket = self._context.socket(zmq.PUSH)
        socket.setsockopt(zmq.SNDHWM, SEND_HWM)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{address}")
        self._socket, self.address, self._noblock = socket, address, zmq.NOBLOCK
        logger.info(f"decode-end refresh: sending to the pool evictor at {address}")
        return True

    def finished(self, request) -> None:
        """A generation request finished: name it (its disaggregated request id) to the evictor."""
        params = getattr(request, "disaggregated_params", None)
        request_id = None
        if params is not None:
            request_id = getattr(params, "disagg_request_id", None)
            if request_id is None:
                request_id = getattr(params, "ctx_request_id", None)
        if request_id is None:
            self.unnamed += 1
            return
        self.send(int(request_id))

    def send(self, request_id: int) -> None:
        try:
            if not self._connected():
                self.unresolved += 1
            else:
                frames = [REFRESH_MAGIC, json.dumps({"ids": [int(request_id)]}, separators=(",", ":")).encode(), b""]
                self._socket.send_multipart(frames, flags=self._noblock)
                self.sent += 1
        except Exception as exc:  # noqa: BLE001 - zmq.Again (the evictor cannot take more) or a socket error
            # A refresh is advisory: a finish never fails on it.
            self.dropped += 1
            if type(exc).__name__ != "Again" and not self._error_logged:
                self._error_logged = True
                logger.warning(f"decode-end refresh: send failed: {type(exc).__name__}: {exc}")
        now = time.monotonic()
        if now >= self._report_at:
            self._report_at = now + REPORT_S
            logger.info(f"decode-end refresh: sent {self.sent}, dropped {self.dropped}, before the evictor's address "
                        f"was known {self.unresolved}, without a request id {self.unnamed}")

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._context.term()
            self._socket = self._context = None
