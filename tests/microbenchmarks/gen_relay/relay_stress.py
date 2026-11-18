#!/usr/bin/env python3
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
"""Store churn stress of the gen relay path on a real Mooncake pool (relay_stress.sbatch runs it on one node).

The question it answers before any end-to-end run: does the Mooncake master's allocator stay healthy (no put
failures, no master self-evictions, no growing fragmentation, bounded latency) when the session-aware evictor
removes leased full-attention blocks first and generation ranks put them back at completion, at the production
rate? (The -14 % post-rebase regression was exactly this allocator failing; memory note "Mooncake store
fragmentation".)

Roles (one process each, all in the container, this checkout's mooncake_store package grafted over the image's):

  evictor   the real pool evictor (eviction.main) with --relay-bind: lease bookkeeping, lease-first eviction
  client    a share of the conversation lanes, each one a context rank and a generation rank in turn:
              turn     probe the lane's chain (batch_is_exist), put what is missing from the first hole on (write-
                       through recompute: 1 MiB full-attention pages) and the 64 sliding-window pages of the new end
                       (3.5 MiB, the rebased layout), send the endpoint with a lease from the floor (16k tokens);
                       the previous end's window goes 10 s later (the endpoint GC, gc_end in the message)
              decode   wait a decode time drawn from S1's measured distribution (H1a 1967332, gen first schedule to
                       last token: p50 5.3 s, mean 12.4 s, p99 114 s)
              release  ask the evictor which leased blocks went; put exactly those back (batch put, 256 per call;
                       an existing key counts as landed); report the landing with the failures
              think    wait a think time drawn from S0's measured gaps (same lane: p50 2.5 s, 13 % < 1 s, up to the
                       client's 300 s idle cap), then the next turn
            Conversations grow by a drawn delta per turn (mean ~214 blocks = 0.21 GiB, S0's new blocks per
            request) up to a drawn target size (S1's FA prompt distribution: mean 4.1 GiB, p99 20 GiB), then
            restart. Each client mounts one production-size segment (96 GiB like a context rank; --segment-gib).
            Every page's bytes are a slice of one random registered buffer chosen by the key's hash, so a sampled
            read-back (--verify-every) checks every byte the pool returns.
  monitor   samples the master's metrics every 5 s (allocated, capacity, every counter with put / evict / fail /
            alloc in its name) into monitor.tsv
  summary   merges the clients' JSON, the monitor series, the master log ('insufficient space' put failures and
            EVICT-TRIGGER self-evictions, as tools/store_compare.sh counts them) and the evictor's last lease line
            into SUMMARY.txt with PASS / FAIL gates

Gates (summary): 0 put failures; 0 master self-evictions; 0 wrong bytes on read-back; relay landed failure rate
< 0.1 %; over the measurement window, while the pool has the workload's capacity (not after the clients unmount),
the fill's mean within the evictor's band and no drift between the halves (as fragmentation would force), and no dip
deeper than one evicted end below --low (LRU frees whole ends: the evictor's line names the largest); relay and
context put latency p99 under --p99-ms; the achieved relay rate within 20 % of the target (else the run did not test
what it was meant to; the line says so).
"""

import argparse
import bisect
import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import threading
import time
import traceback
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GIB, MIB = 1 << 30, 1 << 20
PKG = "tensorrt_llm._torch.pyexecutor.connectors.mooncake_store"
TPB = 32
FA_GROUP, WIN_GROUP = 1, 0
FA_BYTES = 1 << 20
WIN_BYTES = 3670016  # 3.5 MiB: the rebased window group (46 SWA FP8 + 5 DFlash bf16 layers)
WIN_PAGES = 64
DATA_BYTES = 1 << 30


def set_sizes(fa_bytes, win_bytes, data_bytes):
    global FA_BYTES, WIN_BYTES, DATA_BYTES
    FA_BYTES, WIN_BYTES, DATA_BYTES = int(fa_bytes), int(win_bytes), int(data_bytes)


def graft_mooncake_store(src):
    """This repository's mooncake_store package in place of the installed one (imported before anything else is)."""
    if PKG in sys.modules:
        raise RuntimeError(f"{PKG} was imported before the graft")
    import tensorrt_llm._torch.pyexecutor.connectors as connectors

    path = Path(src) / "tensorrt_llm" / "_torch" / "pyexecutor" / "connectors" / "mooncake_store"
    spec = importlib.util.spec_from_file_location(PKG, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    connectors.mooncake_store = module
    return path


def q(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * (len(ordered) - 1) + 0.5))]


# ---------------------------------------------------------------------------------------------------------------
# measured distributions


class Empirical:
    def __init__(self, values):
        self.values = sorted(values)

    def draw(self, rng):
        return self.values[rng.randrange(len(self.values))]


def load_s1(path):
    """(decode seconds, FA prompt blocks of 1 MiB) per profiling request of S1's per-request table."""
    decode, prompt = [], []
    with gzip.open(path, "rt") as handle:
        next(handle)
        for line in handle:
            _row, phase, t0, t1, nh, _s_lane, _h, node_bytes = line.rstrip("\n").split("\t")
            if phase != "profiling":
                continue
            decode.append(max(0.05, float(t1) - float(t0)))
            prompt.append(max(1, int((int(nh) - 2) * float(node_bytes) / FA_BYTES)))
    return Empirical(decode), Empirical(prompt)


def fallback_distributions(rng):
    """Lognormal fits to S1 when its table is not at hand (decode p50 5.3 s / mean 12.4 s; prompt p50 2.9 GiB / mean
    4.1 GiB, capped at 29 GiB)."""
    decode = [min(760.0, math.exp(rng.gauss(math.log(5.3), 1.3))) for _ in range(20000)]
    prompt = [min(29 * 1024, max(64, int(math.exp(rng.gauss(math.log(2970), 0.85))))) for _ in range(20000)]
    return Empirical(decode), Empirical(prompt)


def think_time(rng):
    """Same-lane gap from the last token to the next turn's arrival (S0 1.2: P(<0.5 s) 2.6 %, P(<1 s) 15 %, P(<2 s)
    41 %, P(<5 s) 68 %, P(<10 s) 78 %, P(<30 s) 87 %; the client caps idle gaps at 300 s)."""
    u = rng.random()
    knots = [(0.0, 0.3), (0.026, 0.5), (0.15, 1.0), (0.41, 2.0), (0.68, 5.0), (0.78, 10.0), (0.87, 30.0),
             (0.95, 120.0), (1.0, 300.0)]
    for (u0, t0), (u1, t1) in zip(knots, knots[1:]):
        if u <= u1:
            return t0 + (t1 - t0) * (u - u0) / (u1 - u0)
    return 300.0


# ---------------------------------------------------------------------------------------------------------------
# client


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = defaultdict(int)
        self.lat = defaultdict(list)
        self.bytes = defaultdict(int)
        self.errors = defaultdict(int)

    def add(self, key, n=1):
        with self.lock:
            self.counts[key] += n

    def time(self, key, ms):
        with self.lock:
            self.lat[key].append(ms)

    def put_bytes(self, key, n):
        with self.lock:
            self.bytes[key] += n

    def error(self, code):
        with self.lock:
            self.errors[str(code)] += 1

    def snapshot(self, reset_lat=False):
        with self.lock:
            out = {
                "counts": dict(self.counts),
                "bytes": dict(self.bytes),
                "errors": dict(self.errors),
                "lat_ms": {k: {"n": len(v), "p50": q(v, .5), "p90": q(v, .9), "p99": q(v, .99), "max": max(v)}
                           for k, v in self.lat.items() if v},
            }
            if reset_lat:
                self.lat = defaultdict(list)
            return out


class Lane:
    def __init__(self, index, rng):
        self.index = index
        self.rng = rng
        self.chain = []
        self.target = 0
        self.prev_end = 0
        self.conversation = 0


class Client:
    def __init__(self, args, mc, store, lease_base):
        import numpy as np
        import zmq

        self.args = args
        self.mc = mc
        self.store = store
        self.stats = Stats()
        self.rng = random.Random(args.seed * 1000 + args.proc)
        if args.s1 and os.path.exists(args.s1):
            self.decode, self.prompt = load_s1(args.s1)
            self.source = f"S1 table {args.s1}"
        else:
            self.decode, self.prompt = fallback_distributions(self.rng)
            self.source = "lognormal fits to S1"
        # One random registered buffer: a page's bytes are the slice its key's hash picks (any rank computes the same).
        # Plain host memory: registration pins it for RDMA; no GPU is involved on this path.
        generator = np.random.default_rng(1234)  # the same bytes in every process
        self.data = generator.integers(0, 256, DATA_BYTES, dtype=np.uint8)
        self.data_ptr = int(self.data.ctypes.data)
        if store.register_buffer(self.data_ptr, DATA_BYTES) != 0:
            raise RuntimeError("register_buffer failed for the data buffer")
        self.verify = np.zeros(16 * FA_BYTES, dtype=np.uint8)
        self.verify_ptr = int(self.verify.ctypes.data)
        self.verify_lock = threading.Lock()
        if store.register_buffer(self.verify_ptr, 16 * FA_BYTES) != 0:
            raise RuntimeError("register_buffer failed for the verify buffer")
        self.ns = {g: f"{args.namespace}/{args.model_key}/w1r0/lg{g}/t{TPB}b{size}"
                   for g, size in ((FA_GROUP, FA_BYTES), (WIN_GROUP, WIN_BYTES))}
        self.context = zmq.Context()
        self.push = self.context.socket(zmq.PUSH)
        self.push.setsockopt(zmq.SNDHWM, 4096)
        self.push.setsockopt(zmq.LINGER, 0)
        self.push.connect(f"tcp://{args.evictor}")
        self.push_lock = threading.Lock()
        self.relay_address = args.relay
        self.local = threading.local()
        self.lease_base = lease_base
        self.lease_seq = 0
        self.lease_lock = threading.Lock()
        self.gc = []  # (due, keys)
        self.gc_lock = threading.Lock()
        self.stop = threading.Event()

    # ---- bytes and keys ----

    def offset(self, block_hash, size):
        span = (DATA_BYTES - size) // 4096
        return (int.from_bytes(block_hash[:8], "little") % span) * 4096

    def key(self, group, block_hash):
        return f"{self.ns[group]}/{block_hash.hex()}"

    def put(self, kind, group, hashes):
        """Put pages of `hashes` in `group`; returns the indices that did not land (an existing key landed)."""
        size = FA_BYTES if group == FA_GROUP else WIN_BYTES
        failed = []
        batch = self.args.put_batch
        for first in range(0, len(hashes), batch):
            chunk = hashes[first:first + batch]
            keys = [self.key(group, h) for h in chunk]
            addrs = [[self.data_ptr + self.offset(h, size)] for h in chunk]
            started = time.perf_counter()
            results = self.store.batch_put_from_multi_buffers(keys, addrs, [[size]] * len(chunk))
            self.stats.time(f"put_{kind}", (time.perf_counter() - started) * 1e3)
            bad = [i for i, rc in enumerate(results) if not isinstance(rc, int) or rc < 0]
            if bad:
                again = self.store.batch_is_exist([keys[i] for i in bad])
                real = [i for i, status in zip(bad, again) if status != 1]
                self.stats.add(f"put_{kind}_exists", len(bad) - len(real))
                for i in real:
                    self.stats.error(results[i] if i < len(results) else "missing")
                    failed.append(first + i)
                self.stats.add(f"put_{kind}_failed", len(real))
            landed = len(chunk) - len([i for i in failed if first <= i < first + len(chunk)])
            self.stats.put_bytes(kind, landed * size)
            self.stats.add(f"put_{kind}_pages", landed)
        return failed

    def first_missing(self, chain):
        """The first block of `chain` whose full-attention page the pool does not hold (the FA chain resumes there)."""
        step = 4096
        for first in range(0, len(chain), step):
            keys = [self.key(FA_GROUP, h) for h in chain[first:first + step]]
            started = time.perf_counter()
            present = self.store.batch_is_exist(keys)
            self.stats.time("probe", (time.perf_counter() - started) * 1e3)
            for i, status in enumerate(present):
                if status != 1:
                    return first + i
        return len(chain)

    def verify_sample(self, chain, upto, rng):
        if upto <= 0:
            return
        with self.verify_lock:  # one read-back buffer for all lanes
            self._verify_sample(chain, upto, rng)

    def _verify_sample(self, chain, upto, rng):
        picks = sorted(rng.sample(range(upto), min(16, upto)))
        keys = [self.key(FA_GROUP, chain[i]) for i in picks]
        addrs = [[self.verify_ptr + j * FA_BYTES] for j in range(len(picks))]
        results = self.store.batch_get_into_multi_buffers(keys, addrs, [[FA_BYTES]] * len(picks))
        data = self.data
        got = self.verify
        for j, (i, rc) in enumerate(zip(picks, results)):
            if not isinstance(rc, int) or rc < 0:
                self.stats.add("verify_missing")  # evicted between the probe and the read: not an error
                continue
            off = self.offset(chain[i], FA_BYTES)
            if (got[j * FA_BYTES:(j + 1) * FA_BYTES] != data[off:off + FA_BYTES]).any():
                self.stats.add("verify_wrong_bytes")
            else:
                self.stats.add("verify_ok")

    # ---- a lane ----

    def new_conversation(self, lane):
        lane.conversation += 1
        lane.target = max(TPB, min(29 * 1024, int(self.prompt.draw(lane.rng) * 1.15)))
        start = max(4, int(lane.target * lane.rng.uniform(0.25, 0.6)))
        seed = hashlib.blake2b(f"{self.args.proc}/{lane.index}/{lane.conversation}/{self.args.seed}".encode(),
                               digest_size=16).digest()
        lane.chain = []
        self.extend(lane, start, seed)
        lane.prev_end = 0

    def extend(self, lane, blocks, seed=None):
        parent = seed if seed is not None else lane.chain[-1]
        for _ in range(blocks):
            parent = hashlib.blake2b(parent, digest_size=16).digest()
            lane.chain.append(parent)

    def turn(self, lane):
        """One request of the lane: context prefill and endpoint + lease; returns (lease id, end)."""
        if not lane.chain or len(lane.chain) >= lane.target:
            self.new_conversation(lane)
        else:
            delta = max(1, int(math.exp(lane.rng.gauss(math.log(120), 1.1))))
            self.extend(lane, min(delta, max(1, lane.target - len(lane.chain))))
        chain = lane.chain
        end = len(chain)
        started = time.perf_counter()
        resume = self.first_missing(chain)
        self.stats.add("turns")
        self.stats.add("resumed_blocks", resume)
        self.stats.add("computed_blocks", end - resume)
        if lane.rng.random() < 1.0 / max(1, self.args.verify_every):
            self.verify_sample(chain, resume, lane.rng)
        failed = self.put("ctx", FA_GROUP, chain[resume:end]) if resume < end else []
        window = list(range(max(0, end - WIN_PAGES), end))
        failed += self.put("win", WIN_GROUP, [chain[b] for b in window])
        clean = not failed
        self.stats.time("prefill_store", (time.perf_counter() - started) * 1e3)
        with self.lease_lock:
            self.lease_seq += 1
            lease_id = self.lease_base + self.lease_seq
        floor = self.args.floor_tokens // TPB
        frames = self.eviction.endpoint_message(
            end_block=end, resume_block=resume, hashes=chain, unit_blocks={WIN_GROUP: window},
            commit={WIN_GROUP: end - 1}, namespaces=self.ns, bytes_per_page={FA_GROUP: FA_BYTES, WIN_GROUP: WIN_BYTES},
            window_groups=(WIN_GROUP,), tokens_per_block=TPB, clean=clean,
            gc_end=lane.prev_end if 0 < lane.prev_end < end else 0, rank=self.args.proc,
            lease=(lease_id, floor) if end > floor else None,
        )
        with self.push_lock:
            self.push.send_multipart(frames)
        if 0 < lane.prev_end < end:
            # The endpoint GC removes the superseded window (ENDPOINT_GC_DELAY_S=10 in the recipes).
            old = [self.key(WIN_GROUP, chain[b]) for b in range(max(0, lane.prev_end - WIN_PAGES), lane.prev_end)]
            with self.gc_lock:
                self.gc.append((time.monotonic() + 10.0, old))
        lane.prev_end = end
        if end > floor:
            self.stats.add("leases")
        return lease_id if end > floor else None, end

    def link(self):
        link = getattr(self.local, "link", None)
        if link is None:
            link = self.gen_relay.EvictorLink(self.relay_address)
            self.local.link = link
        return link

    def complete(self, lane, lease_id, end):
        """The generation rank finished: release the lease and put back what went."""
        if lease_id is None:
            return
        link = self.link()
        seq = link.next_seq()
        started = time.perf_counter()
        reply = link.request(self.gen_relay.release_frames(lease_id, end, self.args.proc, seq), seq, 5.0)
        self.stats.time("release_rtt", (time.perf_counter() - started) * 1e3)
        if reply is None:
            self.stats.add("release_timeout")
            link.send(self.gen_relay.drop_frames(lease_id, self.args.proc))
            return
        header, blob = reply
        status = header.get("status")
        self.stats.add(f"release_{status}")
        if status != "relay":
            return
        blocks = [b for lo, hi in header["ranges"] for b in range(lo, hi)]
        hashes = [blob[i * 16:(i + 1) * 16] for i in range(len(blocks))]
        # The keys this rank derives must equal the evictor's (a generation rank checks its chain the same way).
        mismatch = sum(1 for b, h in zip(blocks, hashes) if b >= len(lane.chain) or lane.chain[b] != h)
        if mismatch:
            self.stats.add("relay_hash_mismatch", mismatch)
        started = time.perf_counter()
        failed = self.put("relay", FA_GROUP, hashes)
        self.stats.time("relay_put_total", (time.perf_counter() - started) * 1e3)
        self.stats.add("relay_blocks", len(blocks))
        link.send(self.gen_relay.landed_frames(lease_id, self.eviction.runs([blocks[i] for i in failed]),
                                               self.args.proc))

    def run_lane(self, lane, deadline):
        try:
            while not self.stop.is_set() and time.monotonic() < deadline:
                lease_id, end = self.turn(lane)
                decode = self.decode.draw(lane.rng) * self.args.time_scale
                if self._sleep(decode, deadline):
                    break
                self.complete(lane, lease_id, end)
                self.stats.add("completions")
                if self._sleep(think_time(lane.rng) * self.args.time_scale, deadline):
                    break
        except Exception as exc:  # noqa: BLE001 - counted and logged; the lane stops
            self.stats.add("lane_errors")
            print(f"lane {lane.index} failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)

    def _sleep(self, seconds, deadline):
        left = min(seconds, deadline - time.monotonic())
        if left > 0:
            self.stop.wait(left)
        return self.stop.is_set() or time.monotonic() >= deadline

    def heartbeat_loop(self):
        """Say alive like a generation relay (the evictor grants leases only while one is)."""
        link = self.gen_relay.EvictorLink(self.relay_address)
        try:
            while not self.stop.is_set():
                link.send(self.gen_relay.alive_frames(self.args.proc))
                self.stop.wait(self.gen_relay.HEARTBEAT_S)
            link.send(self.gen_relay.alive_frames(self.args.proc, alive=False))
        finally:
            link.close()

    def gc_loop(self):
        while not self.stop.is_set():
            now = time.monotonic()
            due = []
            with self.gc_lock:
                keep = []
                for item in self.gc:
                    (due if item[0] <= now else keep).append(item)
                self.gc = keep
            for _, keys in due:
                self.store.batch_remove(keys, False)
                self.stats.add("gc_removed_keys", len(keys))
            self.stop.wait(1.0)


def open_store(args):
    """A store client mounting a --segment-gib segment, as a context rank does (the connector's own setup path)."""
    import dataclasses
    import importlib

    config_mod = importlib.import_module(f"{PKG}.config")
    worker = importlib.import_module(f"{PKG}.worker")
    config = config_mod.MooncakeStoreConnectorConfig.from_file(args.config)
    config = dataclasses.replace(config, global_segment_size=int(args.segment_gib * GIB),
                                 local_buffer_size=64 * MIB)
    return worker._open_store(config)


def run_client(args):
    if not args.no_graft:
        graft_mooncake_store(args.src)
    import importlib

    eviction = importlib.import_module(f"{PKG}.eviction")
    gen_relay = importlib.import_module(f"{PKG}.gen_relay")
    store, host = open_store(args)
    print(f"client {args.proc}: store on {host}, segment {args.segment_gib} GiB, lanes {args.lanes}", flush=True)
    client = Client(args, None, store, lease_base=(args.proc + 1) << 40)
    client.eviction = eviction
    client.gen_relay = gen_relay
    print(f"client {args.proc}: distributions from {client.source}", flush=True)
    # Let every segment mount and the evictor listen before the clock starts.
    time.sleep(args.warmup_s)
    started = time.monotonic()
    deadline = started + args.seconds
    lanes = [Lane(i, random.Random(args.seed * 7919 + args.proc * 1009 + i)) for i in range(args.lanes)]
    threading.Thread(target=client.gc_loop, daemon=True).start()
    threading.Thread(target=client.heartbeat_loop, daemon=True).start()
    time.sleep(1.0)  # the first "alive" is in before the first lease
    pool = ThreadPoolExecutor(max_workers=args.lanes)
    for i, lane in enumerate(lanes):
        # Stagger the lanes over the first think time so the arrivals are not one burst.
        pool.submit(lambda lane=lane, i=i: (time.sleep(lane.rng.uniform(0, 20)), client.run_lane(lane, deadline)))
    out = Path(args.out)
    series = open(out / f"client{args.proc}.series.jsonl", "a")
    last = time.monotonic()
    prev = client.stats.snapshot()
    while time.monotonic() < deadline:
        time.sleep(min(30.0, max(0.1, deadline - time.monotonic())))
        now = time.monotonic()
        snap = client.stats.snapshot(reset_lat=True)
        snap["t"] = time.time()
        snap["elapsed_s"] = now - started
        snap["interval_s"] = now - last
        rates = {k: (snap["bytes"].get(k, 0) - prev["bytes"].get(k, 0)) / max(1e-9, now - last) / GIB
                 for k in ("ctx", "win", "relay")}
        snap["gib_per_s"] = rates
        series.write(json.dumps(snap) + "\n")
        series.flush()
        print(f"client {args.proc} t={now - started:.0f}s completions {snap['counts'].get('completions', 0)} relay "
              f"{rates['relay']:.2f} GiB/s ctx {rates['ctx']:.2f} win {rates['win']:.2f}; put failures "
              f"{sum(v for k, v in snap['counts'].items() if k.endswith('_failed'))}; lat "
              f"{ {k: round(v['p99'], 1) for k, v in snap['lat_ms'].items()} }", flush=True)
        prev, last = snap, now
    client.stop.set()
    pool.shutdown(wait=True, cancel_futures=True)
    final = client.stats.snapshot()
    final["elapsed_s"] = time.monotonic() - started
    final["lanes"] = args.lanes
    final["source"] = client.source
    with open(out / f"client{args.proc}.final.json", "w") as handle:
        json.dump(final, handle)
    print(f"client {args.proc}: done", flush=True)
    store.close()


# ---------------------------------------------------------------------------------------------------------------
# monitor and summary


INTERESTING = re.compile(r"(put|evict|fail|alloc|capacity|key|remove|segment|lease)", re.IGNORECASE)


def read_metrics(url):
    with urllib.request.urlopen(url, timeout=5) as response:  # nosec B310 - operator-given URL
        text = response.read().decode()
    totals = defaultdict(float)
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if INTERESTING.search(name):
            try:
                totals[name] += float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return dict(totals)


def run_monitor(args):
    out = Path(args.out)
    deadline = time.monotonic() + args.seconds + args.warmup_s + 60
    names = None
    with open(out / "monitor.tsv", "w") as handle:
        while time.monotonic() < deadline:
            try:
                metrics = read_metrics(args.metrics)
            except Exception as exc:  # noqa: BLE001
                print(f"monitor: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(5)
                continue
            if names is None:
                names = sorted(metrics)
                handle.write("t\tfill\t" + "\t".join(names) + "\n")
                with open(out / "metrics_first.txt", "w") as first:
                    first.write(urllib.request.urlopen(args.metrics, timeout=5).read().decode())  # nosec B310
            allocated = metrics.get("master_allocated_bytes", 0.0)
            capacity = metrics.get("master_total_capacity_bytes", 0.0)
            fill = allocated / capacity if capacity else 0.0
            handle.write(f"{time.time():.1f}\t{fill:.5f}\t" + "\t".join(f"{metrics.get(n, 0):.0f}" for n in names)
                         + "\n")
            handle.flush()
            time.sleep(5)
    try:
        with open(out / "metrics_last.txt", "w") as last:
            last.write(urllib.request.urlopen(args.metrics, timeout=5).read().decode())  # nosec B310
    except Exception:  # noqa: BLE001
        pass


def fill_gates(header, rows, *, steady_after_s, high, low, max_end_bytes=None):
    """The fill gates over the monitor's samples: [(name, passed, detail)], plus an INFO line.

    Steady samples: after `steady_after_s` and only while the pool has the workload's capacity (the clients' segments
    mounted; stress 1987532's minimum 0.9017 was a sample after they unmounted, capacity 0.62 -> 0.25 TiB). LRU frees
    whole ends (an end's window commit makes the rest unreachable), so a pass can leave the fill up to one end below
    --low: the dips are judged against the largest end the evictor evicted (its 30-s line), the drift by the mean and
    the halves' medians.
    """
    col = {name: i for i, name in enumerate(header)}
    t0 = float(rows[0][0]) if rows else 0.0
    cap_col = col.get("master_total_capacity_bytes")
    samples = [(float(r[0]) - t0, float(r[1]), float(r[cap_col]) if cap_col is not None else 0.0) for r in rows]
    workload_cap = max((c for _, _, c in samples), default=0.0)
    steady, excluded = [], 0
    for t, fill, cap in samples:
        if t < steady_after_s:
            continue
        if cap_col is not None and cap != workload_cap:
            if steady:
                excluded += 1  # after the workload (teardown) or a segment lost: not the evictor's doing
            continue
        steady.append(fill)
    if not steady:
        return [("fill held in the band (no drift)", False, "no monitor samples in the steady window")], ""
    mean = sum(steady) / len(steady)
    half = len(steady) // 2
    first, second = sorted(steady[:half] or steady), sorted(steady[half:])
    med1, med2 = first[len(first) // 2], second[len(second) // 2]
    lo, hi = min(steady), max(steady)
    gates = [("fill held in the band on average, no drift",
              low - 0.005 <= mean <= high + 0.005 and med2 >= med1 - 0.005 and hi <= 0.995,
              f"mean {mean:.4f} (band {low}-{high}), median first half {med1:.4f} second half {med2:.4f}, "
              f"max {hi:.4f}")]
    end_frac = (max_end_bytes or 0) / workload_cap if workload_cap else 0.0
    floor = low - end_frac - 0.01
    gates.append(("fill dips within one evicted end below --low", lo >= floor,
                  f"min {lo:.4f} >= {floor:.4f} = low {low} - largest evicted end "
                  + (f"{max_end_bytes / GIB:.1f} GiB ({end_frac:.4f})" if max_end_bytes is not None else "unknown (0)")
                  + " - 0.01"))
    info = (f"fill: {len(steady)} steady samples at {workload_cap / (1 << 40):.3f} TiB, {excluded} later samples at "
            f"another capacity excluded; below low {100 * sum(f < low for f in steady) / len(steady):.1f} %, below "
            f"low - 0.01 {100 * sum(f < low - 0.01 for f in steady) / len(steady):.1f} %, min {lo:.4f}")
    return gates, info


def run_summary(args):
    out = Path(args.out)
    finals = [json.load(open(p)) for p in sorted(out.glob("client*.final.json"))]
    lines = []
    ok = True

    def gate(name, passed, detail):
        nonlocal ok
        ok = ok and passed
        lines.append(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")

    counts = defaultdict(int)
    nbytes = defaultdict(int)
    errors = defaultdict(int)
    for final in finals:
        for k, v in final["counts"].items():
            counts[k] += v
        for k, v in final["bytes"].items():
            nbytes[k] += v
        for k, v in final["errors"].items():
            errors[k] += v
    elapsed = max((f["elapsed_s"] for f in finals), default=1.0)
    # Latencies over the measurement: from the 30-s series, steady part (after --steady-after-s).
    lat = defaultdict(list)
    relay_rates, fill_lines = [], []
    for path in sorted(out.glob("client*.series.jsonl")):
        for line in open(path):
            snap = json.loads(line)
            if snap["elapsed_s"] < args.steady_after_s:
                continue
            for k, v in snap["lat_ms"].items():
                lat[k].append(v["p99"])
    steady_relay = defaultdict(float)
    for path in sorted(out.glob("client*.series.jsonl")):
        rows = [json.loads(line) for line in open(path)]
        rows = [r for r in rows if r["elapsed_s"] >= args.steady_after_s]
        if rows:
            steady_relay["relay"] += sum(r["gib_per_s"]["relay"] for r in rows) / len(rows)
            steady_relay["ctx"] += sum(r["gib_per_s"]["ctx"] for r in rows) / len(rows)
            steady_relay["win"] += sum(r["gib_per_s"]["win"] for r in rows) / len(rows)
    monitor_header, monitor_rows = [], []
    monitor = out / "monitor.tsv"
    if monitor.exists():
        rows = [line.rstrip("\n").split("\t") for line in open(monitor)]
        monitor_header, monitor_rows = rows[0], rows[1:]
    master_log = out / "master.log"
    put_fail = evict_trig = 0
    first_fail = ""
    if master_log.exists():
        for line in open(master_log, errors="replace"):
            if "insufficient space" in line:
                put_fail += 1
                if not first_fail:
                    first_fail = line.strip()[:200]
            if "EVICT-TRIGGER" in line:
                evict_trig += 1
    evictor_line = ""
    max_end = None
    evictor_log = out / "evictor.log"
    if evictor_log.exists():
        for line in open(evictor_log, errors="replace"):
            if "leases live" in line:
                evictor_line = line.strip()
            found = re.search(r"largest end evicted [\d.]+ GiB this period, ([\d.]+) GiB in the run", line)
            if found:
                max_end = float(found.group(1)) * GIB
    completions = counts.get("completions", 0)
    lines.append(f"clients {len(finals)}, lanes {sum(f['lanes'] for f in finals)}, {elapsed:.0f} s, distributions "
                 f"{finals[0]['source'] if finals else '-'}")
    lines.append(f"completions {completions} ({completions / elapsed:.2f}/s), leases {counts.get('leases', 0)}, "
                 f"release relay {counts.get('release_relay', 0)} / none {counts.get('release_none', 0)} / unknown "
                 f"{counts.get('release_unknown', 0)} / timeout {counts.get('release_timeout', 0)}")
    lines.append(f"steady GiB/s: relay {steady_relay['relay']:.2f} (target {args.target_relay_gibps:.2f}), context "
                 f"FA {steady_relay['ctx']:.2f}, window {steady_relay['win']:.2f}; totals GiB relay "
                 f"{nbytes['relay'] / GIB:.0f} ctx {nbytes['ctx'] / GIB:.0f} win {nbytes['win'] / GIB:.0f}")
    lines.append(f"objects/s (1 MiB FA + 3.5 MiB window): relay {nbytes['relay'] / FA_BYTES / elapsed:.0f}, ctx "
                 f"{nbytes['ctx'] / FA_BYTES / elapsed:.0f}, win {nbytes['win'] / WIN_BYTES / elapsed:.0f}")
    put_failed = sum(v for k, v in counts.items() if k.endswith("_failed"))
    gate("client put failures", put_failed == 0,
         f"{put_failed} (by code {dict(errors)}); existing keys counted as landed: "
         f"{sum(v for k, v in counts.items() if k.endswith('_exists'))}")
    gate("master put failures ('insufficient space')", put_fail == 0, f"{put_fail} {first_fail}")
    gate("master self-evictions (EVICT-TRIGGER)", evict_trig == 0, f"{evict_trig}")
    gate("read-back bytes", counts.get("verify_wrong_bytes", 0) == 0,
         f"wrong {counts.get('verify_wrong_bytes', 0)}, ok {counts.get('verify_ok', 0)}, gone between probe and read "
         f"{counts.get('verify_missing', 0)}")
    relay_blocks = counts.get("relay_blocks", 0)
    relay_failed = counts.get("put_relay_failed", 0)
    gate("relay landing failures", relay_blocks == 0 or relay_failed / relay_blocks < 1e-3,
         f"{relay_failed} of {relay_blocks} blocks")
    gate("lanes without errors", counts.get("lane_errors", 0) == 0, f"{counts.get('lane_errors', 0)} lane errors")
    low = args.low if args.low is not None else args.high - 0.01
    if args.max_end_gib is not None:
        max_end = args.max_end_gib * GIB
    fill_results, fill_info = fill_gates(monitor_header, monitor_rows, steady_after_s=args.steady_after_s,
                                         high=args.high, low=low, max_end_bytes=max_end)
    for name, passed, detail in fill_results:
        gate(name, passed, detail)
    if fill_info:
        lines.append(f"INFO {fill_info}")
    for key in ("put_relay", "put_ctx", "put_win", "release_rtt", "probe"):
        values = lat.get(key, [])
        if values:
            worst = max(values)
            limit = args.p99_ms if key.startswith("put") else args.p99_ms / 2
            gate(f"{key} p99 (worst 30-s window)", worst <= limit,
                 f"{worst:.1f} ms (median window {q(values, .5):.1f} ms, limit {limit:.0f})")
    target = args.target_relay_gibps
    reached = steady_relay["relay"] >= 0.8 * target
    verdict = ("the run tested the production rate" if reached else
               "BELOW the target: raise lanes or lower the pool, the run did not test the production rate")
    lines.append(f"{'NOTE' if reached else 'WARN'} relay rate {steady_relay['relay']:.2f} GiB/s vs target "
                 f"{target:.2f}: {verdict}")
    lines.append(f"evictor: {evictor_line[-600:]}")
    lines.append(f"OVERALL {'PASS' if ok else 'FAIL'}")
    text = "\n".join(lines) + "\n"
    (out / "SUMMARY.txt").write_text(text)
    print(text, end="")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=("client", "monitor", "summary", "evictor"), required=True)
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[3]), help="repository root")
    ap.add_argument("--out", default=".")
    ap.add_argument("--proc", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=18, help="conversation lanes of this client")
    ap.add_argument("--seconds", type=float, default=2400.0)
    ap.add_argument("--warmup-s", type=float, default=30.0)
    ap.add_argument("--steady-after-s", type=float, default=900.0,
                    help="gates and rates use the time after this (the pool fills first)")
    ap.add_argument("--segment-gib", type=float, default=96.0)
    ap.add_argument("--config", help="Mooncake JSON config (master address, protocol, devices, namespace, model_key)")
    ap.add_argument("--evictor", help="host:port of the evictor's endpoint PULL socket")
    ap.add_argument("--relay", help="host:port of the evictor's relay ROUTER socket")
    ap.add_argument("--metrics", default="http://127.0.0.1:8702/metrics")
    ap.add_argument("--s1", default="", help="S1 per-request table (s1_H1a.req.tsv.gz) for the measured distributions")
    ap.add_argument("--namespace", default="relay-stress")
    ap.add_argument("--model-key", default="stress~Lgenrelay")
    ap.add_argument("--floor-tokens", type=int, default=16384)
    ap.add_argument("--put-batch", type=int, default=256)
    ap.add_argument("--verify-every", type=int, default=20, help="read back 16 pages on one turn in this many")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--high", type=float, default=0.97)
    ap.add_argument("--low", type=float, default=None, help="the evictor's --low (default: --high - 0.01)")
    ap.add_argument("--max-end-gib", type=float, default=None,
                    help="largest end LRU evicted, for runs whose evictor did not log it (default: from evictor.log)")
    ap.add_argument("--p99-ms", type=float, default=2000.0)
    ap.add_argument("--target-relay-gibps", type=float, default=7.3,
                    help="per-node share of the production relay rate (S1: 87.7 GiB/s / 12 nodes)")
    ap.add_argument("--fa-bytes", type=int, default=FA_BYTES, help="full-attention page (1 MiB in production)")
    ap.add_argument("--win-bytes", type=int, default=WIN_BYTES, help="sliding-window page (3.5 MiB rebased)")
    ap.add_argument("--data-mib", type=int, default=DATA_BYTES // MIB, help="random source buffer per client")
    ap.add_argument("--no-graft", action="store_true", help="use the installed mooncake_store package")
    ap.add_argument("--time-scale", type=float, default=1.0, help="decode and think times x this (dry runs only)")
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    args = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    set_sizes(args.fa_bytes, args.win_bytes, args.data_mib * MIB)
    if args.role == "evictor":
        # Everything after `--` goes to the evictor (eviction.main), this checkout's package grafted.
        graft_mooncake_store(args.src)
        import importlib

        eviction = importlib.import_module(f"{PKG}.eviction")
        print(f"evictor module {eviction.__file__}", flush=True)
        eviction.main(rest)
        return 0
    if args.role == "client":
        run_client(args)
        return 0
    if args.role == "monitor":
        run_monitor(args)
        return 0
    return run_summary(args)


if __name__ == "__main__":
    sys.exit(main())
