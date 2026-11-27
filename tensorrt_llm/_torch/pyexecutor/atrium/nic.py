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
"""RDMA over the NICs (NIXL, UCX ``rc``) between this process's memory and a peer process's host arena.

One ``NicAgent`` per process, next to the KV transceiver's NIXL agent: its UCX context is made with its own transport
list (``rc,cuda_copy,self`` on this process's rail), so GPU memory goes over GPUDirect RDMA while the transceiver keeps
the deployment's UCX settings. Registrations stay below 2 GiB (a direct MR of 2^32 bytes or more wraps on these
nodes): a host arena is registered per pool region in slot-aligned pieces (a slot never straddles two registrations,
so a peer needs no split), GPU pools per physical piece (descriptors are split at piece boundaries here).

Transfers are one-sided: the peer's process takes no part (its agent only has to exist and have registered the
arena). Imports nothing from tensorrt_llm or torch.
"""

import importlib
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["NicAgent", "REG_MAX", "nixl_module", "rail_devices"]

#: largest registration (bytes): a direct MR of 2^32 bytes or more wraps on these nodes
REG_MAX = 2 << 30


def nixl_module():
    """NIXL's Python package (``nixl_cu13``, ``nixl_cu12`` or the ``nixl`` meta-package)."""
    for name in ("nixl_cu13", "nixl_cu12", "nixl"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("no NIXL Python package (nixl_cu13 / nixl_cu12 / nixl)")


def rail_devices(device: int) -> str:
    """UCX_NET_DEVICES of this GPU's rail: ``TRTLLM_ATRIUM_NIC_DEVICES`` ({gpu} is replaced), else the RoCE VF of
    rail ``device % 4`` (GB300 NVL72 trays: rails 0, 1 next to GPUs 0, 1; rails 2, 3 next to GPUs 2, 3)."""
    tmpl = os.environ.get("TRTLLM_ATRIUM_NIC_DEVICES", "rdma_vf_rail{gpu}:1")
    return tmpl.replace("{gpu}", str(int(device) % 4))


class NicAgent:
    """A NIXL agent with its own UCX transports. ``post`` starts a one-sided READ or WRITE of (address, bytes) rows
    between this process's registered memory and a connected peer's; ``state`` polls it."""

    def __init__(self, name: str, net_devices: str, tls: Optional[str] = None, gid_index: Optional[str] = None,
                 nixl=None):
        mod = nixl if nixl is not None else nixl_module()
        env = {"UCX_TLS": tls or os.environ.get("TRTLLM_ATRIUM_NIC_TLS", "rc,cuda_copy,self"),
               "UCX_NET_DEVICES": net_devices,
               "UCX_IB_GID_INDEX": gid_index or os.environ.get("TRTLLM_ATRIUM_NIC_GID_INDEX", "3")}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update({k: v for k, v in env.items() if v})
        try:
            self.agent = mod.nixl_agent(name, mod.nixl_agent_config(backends=["UCX"]))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.name = name
        self.env = env
        self.registered: List[Tuple[int, int, str]] = []
        self._vram_bounds = np.empty(0, np.int64)  # sorted starts and ends of VRAM registrations (split points)
        self._peers: Dict[str, Tuple[bytes, object]] = {}

    # ------------------------------------------------------------------ registration
    def register(self, rows: Sequence[Tuple[int, int]], kind: str, device: int = 0) -> None:
        rows = [(int(a), int(n)) for a, n in rows if int(n) > 0]
        big = [n for _, n in rows if n > REG_MAX]
        if big:
            raise ValueError(f"NIC registration of {max(big)} B above {REG_MAX} B")
        if not rows:
            return
        self.agent.register_memory([(a, n, int(device) if kind == "VRAM" else 0, "") for a, n in rows], kind)
        self.registered.extend((a, n, kind) for a, n in rows)
        if kind == "VRAM":
            pts = [a for a, _ in rows] + [a + n for a, n in rows]
            self._vram_bounds = np.unique(np.concatenate([self._vram_bounds, np.asarray(pts, np.int64)]))

    def register_slots(self, base: int, slot_bytes: int, num_slots: int, kind: str, device: int = 0) -> None:
        """A pool region (``num_slots`` slots of ``slot_bytes`` from ``base``) in slot-aligned pieces."""
        per = max(1, REG_MAX // int(slot_bytes))
        self.register([(base + i * slot_bytes, min(per, num_slots - i) * slot_bytes)
                       for i in range(0, int(num_slots), per)], kind, device)

    def registered_bytes(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for _, n, k in self.registered:
            out[k] = out.get(k, 0) + n
        return out

    def metadata(self) -> bytes:
        return bytes(self.agent.get_agent_metadata())

    # ------------------------------------------------------------------ peers
    def connect(self, key: str, meta: bytes):
        """The remote agent of a peer (added once per metadata; a peer that came back with new metadata replaces
        its old one)."""
        ent = self._peers.get(key)
        if ent is not None and ent[0] == meta:
            return ent[1]
        if ent is not None:
            try:
                self.agent.remove_remote_agent(ent[1])
            except Exception:  # noqa: BLE001 - the old one is gone either way
                pass
        name = self.agent.add_remote_agent(bytes(meta))
        try:
            self.agent.make_connection(name)
        except Exception:  # noqa: BLE001 - the first transfer connects
            pass
        self._peers[key] = (bytes(meta), name)
        return name

    # ------------------------------------------------------------------ transfers
    def _split(self, la: np.ndarray, ra: np.ndarray, n: np.ndarray):
        """Rows whose local range crosses a VRAM registration boundary, cut there (both sides alike)."""
        b = self._vram_bounds
        if not b.size:
            return la, ra, n
        i0 = np.searchsorted(b, la, side="right")
        i1 = np.searchsorted(b, la + n - 1, side="right")
        cross = np.flatnonzero(i1 > i0)
        if not cross.size:
            return la, ra, n
        keep = np.ones(la.size, bool)
        keep[cross] = False
        out_l, out_r, out_n = [la[keep]], [ra[keep]], [n[keep]]
        for j in cross.tolist():
            a, r, m = int(la[j]), int(ra[j]), int(n[j])
            cuts = b[(b > a) & (b < a + m)].tolist()
            prev = a
            for c in cuts + [a + m]:
                out_l.append(np.asarray([prev], np.int64))
                out_r.append(np.asarray([r + prev - a], np.int64))
                out_n.append(np.asarray([c - prev], np.int64))
                prev = c
        return np.concatenate(out_l), np.concatenate(out_r), np.concatenate(out_n)

    def post(self, op: str, local: Tuple[np.ndarray, np.ndarray], local_kind: str, local_device: int,
             remote: np.ndarray, remote_kind: str, peer) -> object:
        """Start ``op`` ("READ": remote -> local, "WRITE": local -> remote) of rows: ``local`` = (addresses, bytes),
        ``remote`` = addresses (same bytes). Returns the transfer handle."""
        la = np.asarray(local[0], np.int64)
        n = np.asarray(local[1], np.int64)
        ra = np.asarray(remote, np.int64)
        if local_kind == "VRAM":
            la, ra, n = self._split(la, ra, n)
        ldev = np.full(la.size, int(local_device) if local_kind == "VRAM" else 0, np.int64)
        rdev = np.zeros(ra.size, np.int64)
        ld = self.agent.get_xfer_descs(np.stack([la, n, ldev], 1), local_kind)
        rd = self.agent.get_xfer_descs(np.stack([ra, n, rdev], 1), remote_kind)
        h = self.agent.initialize_xfer(op, ld, rd, peer)
        st = self.agent.transfer(h)
        if st == "ERR":
            self.agent.release_xfer_handle(h)
            raise RuntimeError(f"NIXL {op} of {la.size} rows failed to start")
        return h

    def state(self, h) -> str:
        """"DONE", "PROC" or "ERR" (a finished or failed handle is released)."""
        st = self.agent.check_xfer_state(h)
        if st in ("DONE", "ERR"):
            try:
                self.agent.release_xfer_handle(h)
            except Exception:  # noqa: BLE001 - nothing left to do with it
                pass
        return st
