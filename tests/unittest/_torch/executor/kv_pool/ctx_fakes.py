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
"""Stand-ins for the context side's CPU tests (kv_pool/ctx_side.py): a directory that keeps host copies of blocks
with their writers' xxh3 signatures, read counts per bind, pins and tombstones; a mover link over the real Mover
that reads a task's pages when it runs the task (at the post, or later on a thread) after asking the copy streams
whether a queued copy still writes them; device pages in host memory; and `World`, the whole context rank wired up
(two machines' arenas, the copy streams of dataplane_fakes). Not a test module."""

import ctypes
import threading
import time
from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from dataplane_fakes import StreamOrderedCopies, load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import GroupSpec, PoolLayout, RegionSpec  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

SEG = 16 << 20  # 32 grains
TPB = 4
WIN, FA = 0, 1  # ours: layer group 0 is a window group
WINDOW_TOKENS = 16
#: (bytes, element) per region: small pages (one grain each), two regions per group, a BF16 drafter region
FA_REGIONS = ((24 << 10, "e4m3"), (40 << 10, "e4m3"))
WIN_REGIONS = ((48 << 10, "e4m3"), (16 << 10, "bf16"))
#: this rank's grains of machine m0's segment 1 (the hello reply): signing ring, check area, write lease
RING = [[0, 1, 0, 4]]
CHECK = [[0, 1, 4, 8]]
LEASE = [[0, 1, 12, 20]]


def small_layout() -> PoolLayout:
    win = GroupSpec(WIN, WINDOW_TOKENS, tuple(RegionSpec(n, n, el) for n, el in WIN_REGIONS))
    fa = GroupSpec(FA, None, tuple(RegionSpec(n, n, el) for n, el in FA_REGIONS))
    return PoolLayout(TPB, (win, fa)).check()


def page_data(group: int, seed: int) -> bytes:
    """Finite KV bytes of one page of `group` (e4m3 bytes below 0x7F, BF16 halves of finite floats)."""
    rng = np.random.default_rng(seed)
    out = b""
    for n, element in (FA_REGIONS if group == FA else WIN_REGIONS):
        if element == "e4m3":
            out += rng.integers(0, 0x7F, n, dtype=np.uint8).tobytes()
        else:
            out += (rng.standard_normal(n // 2).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
    return out


def xxh3(data: bytes) -> int:
    import xxhash

    return xxhash.xxh3_64(data).intdigest()


def chain(n: int, seed: int = 0) -> List[bytes]:
    """n distinct 16 B block hashes (a request's chain)."""
    return [bytes([seed & 0xFF, (seed >> 8) & 0xFF]) + i.to_bytes(4, "little") + bytes(10) for i in range(n)]


# ---------------------------------------------------------------------------------------------------------------
# device pages in host memory


class Device:
    """Page i of group g, region r at bases[(g, r)] + i * size (separate pools per region, as a V2 layout has)."""

    def __init__(self, slots: int = 64):
        self.slots = slots
        self._bufs = {}
        for group, regions in ((FA, FA_REGIONS), (WIN, WIN_REGIONS)):
            for r, (n, _el) in enumerate(regions):
                self._bufs[(group, r)] = (ctypes.c_ubyte * (n * slots))()

    def regions(self, group: int, page_index: int) -> List[Tuple[int, int]]:
        if not 0 <= page_index < self.slots:
            raise IndexError(f"page {page_index} of a {self.slots}-slot device")
        sizes = FA_REGIONS if group == FA else WIN_REGIONS
        return [(ctypes.addressof(self._bufs[(group, r)]) + page_index * n, n) for r, (n, _el) in enumerate(sizes)]

    def write(self, group: int, page_index: int, data: bytes) -> None:
        done = 0
        for address, n in self.regions(group, page_index):
            ctypes.memmove(address, data[done:done + n], n)
            done += n

    def read(self, group: int, page_index: int) -> bytes:
        return b"".join(ctypes.string_at(a, n) for a, n in self.regions(group, page_index))


def write_runs(arena, runs, data: bytes) -> None:
    done = 0
    for g in runs:
        n = min(g.count * GRAIN_BYTES, len(data) - done)
        ctypes.memmove(arena.address(g), data[done:done + n], n)
        done += n


def read_runs(arena, runs, nbytes: int) -> bytes:
    out, left = b"", nbytes
    for g in runs:
        n = min(g.count * GRAIN_BYTES, left)
        out += ctypes.string_at(arena.address(g), n)
        left -= n
    return out


# ---------------------------------------------------------------------------------------------------------------
# the directory


class FakeDirectory:
    """The directory as one context rank sees it (DirectoryLink's protocol): blocks' host copies by (group, block
    hash) with their writers' signatures, read counts per bind, move pins until the hand-off, tombstones (I8)."""

    def __init__(self, arenas: Dict[str, object], streams=(), reserved=(("m0", 1), )):
        self.arenas = arenas
        self.streams = list(streams)
        #: every segment of every machine but the rank's own (its ring, check area and lease: segment 1 of m0)
        self.free = {m: kc.GrainAllocator(m, [[0, seg, 0, a.grains_per_segment] for seg in range(a.segments(0))
                                              if (m, seg) not in set(reserved)]) for m, a in arenas.items()}
        self.objects: Dict[Tuple[int, bytes], dict] = {}
        self.reads: Dict[Tuple[int, bytes], int] = defaultdict(int)
        self.binds: Dict[Tuple[int, int], dict] = {}  # (rid, bind) -> {"copy": [keys], "move": [keys]}
        self.chains: Dict[int, List[bytes]] = {}
        self.messages: List[Tuple[str, dict]] = []
        self.lookup_status = "ok"
        self.bind_status = "ok"
        self.move = False  # bind decides "move" for every page (a resumed private segment)
        self.landing: Dict[Tuple[int, bytes], float] = {}  # wall time each lands at
        self.gone = set()  # keys that went since the lookup (a final answer shorter than the lookup's)
        self.tombstones = set()  # (rid, bind)
        self.handoffs: List[dict] = []
        self.void_handoffs: List[dict] = []
        self.lost: List[dict] = []
        self.on_load_done = None  # fn(fields, keys): after a non-final load_done (a test reuses the grains)
        self.freed: List[Tuple[int, bytes]] = []

    def put(self, group: int, block_hash: bytes, data: bytes, machine: str = "m0") -> dict:
        runs = self.free[machine].take(-(-len(data) // GRAIN_BYTES))
        write_runs(self.arenas[machine], runs, data)
        obj = self.objects[(group, block_hash)] = {"runs": runs, "sig": xxh3(data), "data": data, "machine": machine}
        return obj

    # ---- the link (client.py's contract) ----

    def request(self, op, payload=b"", timeout_s=1.0, **fields):
        self.messages.append((op, dict(fields)))
        if op == "lookup":
            if self.lookup_status != "ok":
                return {"status": self.lookup_status, "in_s": 0.0}
            hashes = [bytes(payload[i:i + 16]) for i in range(0, len(payload), 16)]
            self.chains[int(fields["rid"])] = hashes
            fa = 0
            while fa < len(hashes) and ((FA, hashes[fa]) in self.objects or (FA, hashes[fa]) in self.landing):
                fa += 1
            blocks = sorted(b for b, h in enumerate(hashes) if (WIN, h) in self.objects)
            return {"status": "ok", "fa": fa, "windows": {str(WIN): [[b, 1] for b in blocks]}, "version": 1}
        if op == "bind":
            if self.bind_status != "ok":
                return {"status": self.bind_status}
            rid, bind = int(fields["rid"]), int(fields["bind"])
            hashes = self.chains[rid]
            want = [(FA, b) for b in range(int(fields["first"]), int(fields["end"]))]
            want += [(int(g), int(b)) for g, blocks in fields["windows"].items() for b in blocks]
            if fields.get("again"):
                want = [(int(g), b) for g, f, c in fields["waiting"] for b in range(f, f + c)]
            rows, sigs, waiting, absent = [], [], [], []
            entry = self.binds.setdefault((rid, bind), {"copy": [], "move": []})
            now = time.time()
            for group, block in want:
                key = (group, hashes[block])
                if self.landing.get(key, 0.0) > now:
                    waiting.append([group, block, 1, self.landing[key]])
                    continue
                self.landing.pop(key, None)
                if key not in self.objects or key in self.gone:
                    absent.append([group, block, 1])
                    continue
                obj = self.objects[key]
                move = self.move and group == FA
                rows.append([group, block, [g.as_list() for g in obj["runs"]], int(move)])
                sigs.append(obj["sig"])
                self.reads[key] += 1
                entry["move" if move else "copy"].append(key)
            return {"status": "ok", "pages": rows, "waiting": waiting, "absent": absent, "version": 1}, \
                km.pack_sigs(sigs)
        if op == "hello":
            return {"status": "ok", "ring": RING, "check": CHECK, "lease": LEASE}
        raise AssertionError(f"unexpected request {op}")

    def send(self, op, payload=b"", **fields):
        self.messages.append((op, dict(fields)))
        rid, bind = int(fields.get("rid", 0)), int(fields.get("bind", 0) or 0)
        entry = self.binds.get((rid, bind))
        if op == "load_done":
            if entry is None:
                return
            if not fields["final"]:
                keys, entry["copy"] = entry["copy"], []
                for key in keys:
                    self.reads[key] -= 1
                if self.on_load_done is not None:
                    self.on_load_done(fields, keys)
            else:
                self.tombstones.add((rid, bind))
                for key in entry["copy"] + entry["move"]:
                    self.reads[key] -= 1
                entry["copy"], entry["move"] = [], []
        elif op == "handoff":
            if (rid, bind) in self.tombstones:
                self.void_handoffs.append(dict(fields))  # I8: a hand-off after the release is void
                return
            self.handoffs.append(dict(fields))
            if entry is not None:
                for key in entry["copy"] + entry["move"]:
                    self.reads[key] -= 1
                entry["copy"], entry["move"] = [], []
        elif op == "lost":
            self.lost.append(dict(fields))

    def ops(self, op: str) -> List[dict]:
        return [f for o, f in self.messages if o == op]

    def held(self) -> Dict[Tuple[int, bytes], int]:
        """Read counts not given back."""
        return {k: v for k, v in self.reads.items() if v}


# ---------------------------------------------------------------------------------------------------------------
# the mover


class FakeMoverLink:
    """mover.MoverLink over the real Mover of this machine's arena. A task runs when posted (`delay_s` None) or on a
    thread `delay_s` later -- as late as a real mover may. Before it runs, every copy stream is asked whether a
    queued copy still writes the bytes it reads (StreamOrderedCopies.host_read: a violation if so)."""

    def __init__(self, arena, layout, streams, delay_s: Optional[float] = None):
        self.arena = arena
        self.machine = arena.machine
        self.mover = km.Mover(arena, layout, threads=1)
        self.streams = list(streams)
        self.delay_s = delay_s
        self.held: List[tuple] = []  # tasks posted while `holding`, run by `run_held`
        self.holding = False
        self.results: List[Tuple[dict, str, dict, bytes]] = []
        self._ids = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []

    def post(self, header, payload=b"", on_result=None, timeout=5.0):
        with self._lock:
            self._ids += 1
            header = dict(header, task=self._ids, machine=self.machine)
            if self.holding:
                self.held.append((header, payload, on_result))
                return header["task"]
        if self.delay_s is None:
            self._run(header, payload, on_result)
        else:
            def later():
                if not self._stop.wait(self.delay_s):
                    self._run(header, payload, on_result)

            t = threading.Thread(target=later)
            t.start()
            self._threads.append(t)
        return header["task"]

    def run_held(self, count: Optional[int] = None):
        """Run the held tasks (the first `count` of them, still holding the rest; all: stop holding)."""
        with self._lock:
            if count is None:
                held, self.held, self.holding = self.held, [], False
            else:
                held, self.held = self.held[:count], self.held[count:]
        for header, payload, on_result in held:
            self._run(header, payload, on_result)

    def _run(self, header, payload, on_result):
        for page in header["pages"]:
            for numa, seg, off, count in page:
                address = self.arena.address(Grains(self.machine, numa, seg, off, count))
                for st in self.streams:
                    st.host_read(address, count * GRAIN_BYTES)
        op, fields, out = self.mover.run(header, payload, timeout=30)
        with self._lock:
            self.results.append((header, op, fields, out))
        if on_result is not None:
            on_result(op, fields, out)

    def join(self):
        for t in self._threads:
            t.join(10)

    def close(self):
        self._stop.set()
        self.join()
        self.mover.close()


# ---------------------------------------------------------------------------------------------------------------
# a context rank, wired up


class World:
    """Machine m0 (this rank's: the directory's copies in segments 0, 2, 3, the rank's ring / check / lease in 1)
    and m1 (another machine, imported), a FakeDirectory, a FakeMoverLink, a Device, a load and a save copier on
    stream-ordered fake copies, and the CtxPool on top (threads off: the test pumps)."""

    def __init__(self, *, mode="unique", readback=1.0, mover_delay_s=None, tunables=None, slots=64,
                 max_inflight=64, clock=None, check=CHECK, lease=LEASE, threads=False):
        self.layout = small_layout()
        self.m0 = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
        self.m1 = ka.AnonArena.create("m1", {0: SEG}, segment_bytes=SEG, lock=False)
        self.load_stream = StreamOrderedCopies()
        self.save_stream = StreamOrderedCopies()
        self.streams = [self.load_stream, self.save_stream]
        self.arenas = kr.RemoteArenas("m0", device=None, importer=lambda export: self.m1, start=False)
        self.arenas.set_local(self.m0)
        self.arenas.offer({"m1": {"kind": "cumem", "machine": "m1", "pid": 1, "segment_bytes": SEG, "numa": {}}})
        self.arenas.import_pending()
        self.directory = FakeDirectory({"m0": self.m0, "m1": self.m1}, self.streams)
        self.mover = FakeMoverLink(self.m0, self.layout, self.streams, delay_s=mover_delay_s)
        self.device = Device(slots)
        self.load_copier = kr.BatchCopier(1, engine=self.load_stream, events=self.load_stream,
                                          max_inflight=max_inflight)
        self.save_copier = kr.BatchCopier(2, engine=self.save_stream, events=self.save_stream,
                                          max_inflight=max_inflight)
        self.pool = kc.CtxPool(
            directory=kc.DirectoryLink(self.directory, timeout_s=0.05), mover=self.mover, layout=self.layout,
            machine="m0", rank=0, local_arena=self.m0, arenas=self.arenas, device_regions=self.device.regions,
            load_copiers=[self.load_copier], save_copier=self.save_copier, ring=RING, check=check, lease=lease,
            mode=mode, readback=readback, tunables=tunables or kc.CtxTunables(admit_wait_s=0.0), threads=threads,
            clock=clock or time.monotonic)

    def pump(self) -> None:
        for _ in range(8):
            if not (self.pool.pump_lookups() + self.pool.pump_outbox()):
                break

    def violations(self):
        return [v for st in self.streams for v in st.violations]

    def store_chain(self, rid_seed: int, fa_blocks: int, window: Tuple[int, ...] = (), on_m1=()):
        """A chain in the directory: FA blocks [0, fa_blocks) (those in `on_m1` on machine m1), window pages of the
        blocks in `window`; returns (hashes, {(group, block): data})."""
        hashes = chain(fa_blocks + 8, rid_seed)
        data = {}
        for b in range(fa_blocks):
            data[(FA, b)] = page_data(FA, rid_seed * 1000 + b)
            self.directory.put(FA, hashes[b], data[(FA, b)], "m1" if b in on_m1 else "m0")
        for b in window:
            data[(WIN, b)] = page_data(WIN, rid_seed * 1000 + 500 + b)
            self.directory.put(WIN, hashes[b], data[(WIN, b)])
        return hashes, data

    def close(self):
        self.pool.close()
        self.mover.close()
        self.arenas.close()
        self.m0.close()
        self.m1.close()


def request_transfers(rid: int, pages):
    """A RequestTransfers stand-in: request_id and pages of (block_hash, layer_group_id, page_index)."""
    return SimpleNamespace(request_id=rid, pages=[SimpleNamespace(block_hash=h, layer_group_id=g, page_index=i)
                                                  for h, g, i in pages])
