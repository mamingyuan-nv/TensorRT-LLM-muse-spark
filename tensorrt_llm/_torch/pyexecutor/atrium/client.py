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
"""The engine's only view of the atrium directory: a message channel to the directory service.

The engine never imports the atrium core. Everything it asks for is a message of ``protocol``; the directory's API as
the core spec names it maps onto them as follows (the service does the core calls):

    lookup + acquire       ADMIT    (keys once; answer PLAN with resume point, sources and their slots)
    release(lease)         LANDED
    publish_fa/_snapshot   PREFILL  (answer ACK: which of the reported pages the directory tracks)
    transfer_home          CLAIM    (by request id, no keys)
    finish                 CTX_FREE / GEN_DONE
    complete / abort       DONE
    report_free            FREE
    tick                   (the service ticks itself; it pushes ORDERS: moves to execute, drops to apply)

Two channels: ``ZmqChannel`` (a DEALER socket to the service's ROUTER) and ``LoopbackChannel`` (in process, for tests).
Both are used from one thread only (the rank's pool thread).
"""

import collections
import os
import time
from typing import Callable, List, Optional

from . import protocol as P

__all__ = ["LoopbackChannel", "LoopbackHub", "ZmqChannel", "resolve_address"]


def resolve_address(spec: str, timeout_s: float = 600.0) -> str:
    """``tcp://host:port`` as is, or the address read from a file the service writes (waits for it)."""
    spec = spec.strip()
    if spec.startswith("tcp://"):
        return spec
    path = spec[5:] if spec.startswith("file:") else spec
    t0 = time.monotonic()
    while True:
        try:
            with open(path) as f:
                addr = f.read().split()[0]
            if addr:
                return addr if addr.startswith("tcp://") else f"tcp://{addr}"
        except (OSError, IndexError):
            pass
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"atrium: no service address in {path} after {timeout_s:.0f} s")
        time.sleep(1.0)


class ZmqChannel:
    def __init__(self, address: str, identity: str):
        import zmq

        self._zmq = zmq
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IDENTITY, identity.encode())
        self.sock.setsockopt(zmq.LINGER, 1000)
        self.sock.setsockopt(zmq.SNDHWM, 0)
        self.sock.setsockopt(zmq.RCVHWM, 0)
        self.sock.connect(address)
        self.poller = zmq.Poller()
        self.poller.register(self.sock, zmq.POLLIN)
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self.poller.register(self._wake_r, zmq.POLLIN)
        self.bytes_out = 0
        self.bytes_in = 0

    def send(self, msg: dict) -> None:
        raw = P.encode(msg)
        self.bytes_out += len(raw)
        self.sock.send(raw)

    def wake(self) -> None:
        """Any thread: end a pending ``poll`` early."""
        try:
            os.write(self._wake_w, b"x")
        except BlockingIOError:
            pass

    def poll(self, timeout_s: float) -> List[dict]:
        zmq = self._zmq
        ev = dict(self.poller.poll(timeout=max(0, int(timeout_s * 1000))))
        if self._wake_r in ev:
            try:
                while os.read(self._wake_r, 4096):
                    pass
            except BlockingIOError:
                pass
        out = []
        while True:
            try:
                raw = self.sock.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            self.bytes_in += len(raw)
            out.append(P.decode(raw))
        return out

    def close(self) -> None:
        try:
            self.sock.close()
        finally:
            os.close(self._wake_r)
            os.close(self._wake_w)


class LoopbackHub:
    """An in-process service and its channels (tests): ``send`` runs the service's handler at once and queues what it
    answers on the addressed channels."""

    def __init__(self, service, clock: Optional[Callable[[], float]] = None):
        self.service = service
        self.clock = clock or time.monotonic
        self.channels = {}
        self.encode = True  # round-trip every message through msgpack, as on the wire

    def channel(self, name: str) -> "LoopbackChannel":
        ch = LoopbackChannel(self, name)
        self.channels[name] = ch
        return ch

    def deliver(self, outs) -> None:
        for name, m in outs:
            ch = self.channels.get(name)
            if ch is not None:
                ch.inbox.append(P.decode(P.encode(m)) if self.encode else m)

    def tick(self) -> None:
        self.deliver(self.service.tick(self.clock()))


class LoopbackChannel:
    def __init__(self, hub: LoopbackHub, name: str):
        self.hub = hub
        self.name = name
        self.inbox = collections.deque()
        self.bytes_out = 0
        self.bytes_in = 0

    def send(self, msg: dict) -> None:
        if self.hub.encode:
            raw = P.encode(msg)
            self.bytes_out += len(raw)
            msg = P.decode(raw)
        self.hub.deliver(self.hub.service.handle(self.name, msg, self.hub.clock()))

    def wake(self) -> None:
        pass

    def poll(self, timeout_s: float) -> List[dict]:
        out = list(self.inbox)
        self.inbox.clear()
        return out

    def close(self) -> None:
        pass
