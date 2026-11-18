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
"""Single-node reproduction: does the gen relay slow the context -> generation KV transfers next to it?

K4R c920 (job 1983972, relay on, unpaced) had transfer p99 10-150 s and 3.2 M refused receive grants where K4 c720
(job 1982403, relay off) had p99 0.1-0.3 s and 38 k. xfer_contention.sbatch runs this on one 4-GPU node:

  gen     GPU 0. A generation rank's receive path as the native transceiver builds it: a 9 GiB receive region with
          just-in-time grants (a writer asks for room; RETRY when the region has none; `_jit_stats` counters as the
          bounce transport keeps them), registered with NIXL/UCX; a grant listener thread (ZMQ ROUTER, Python, like
          the transceiver's); a scatter thread that copies each landed transfer from the region into scattered KV
          pages on a legacy blocking stream and synchronizes (as bounce/impl.py does), then frees the region and
          acks. Next to it the real GenRelay (real CUDA copier, real pinned ring registered with Mooncake, real store
          client putting over RDMA to a donor segment on this node) under an emulated executor loop that finishes
          requests at --relay-gibps (each one 1-4 GiB of full-attention pages above the 16k-token floor). The evictor
          is an in-process link that names every block above the floor (what a lease names under pool pressure):
          the relay's data path is real, the lease bookkeeping is not what this measures.
  ctx     GPUs 1-3, one process each: a context rank's sender thread. Transfers arrive as a Poisson stream
          (--xfer-rate in all), sizes drawn from K4's measured distribution; the sender takes them in order (a
          transfer waits for the ones before it, as on a context rank), asks the generation rank for room (RETRY:
          2 ms back-off), writes with NIXL (UCX, the recipe's transports) into the granted room, and tells the
          generation rank, which scatters and acks. A transfer larger than the region skips the grant and writes
          straight into the KV pages (the transceiver's non-bounce path).
  summary transfer latency (arrival -> scatter done, the generation side's kv_cache_transfer_start..end) per phase.

Phases (--phases, each --phase-s): baseline (no relay), old (the relay as 761be623f2 ran it: 1 GiB copy chunks,
256-page puts, no pacing, no yielding), new (this branch's defaults: paced puts, 256 MiB chunks, 64-page puts, yields
to the receive path), old-copy-only (old, puts skipped: device -> host copies alone), old-put-only (old, copies
skipped: puts alone), baseline again (drift). The component phases say which half interferes, if any.

PASS (summary): in `new`, transfer p99 <= 0.5 s and <= max(1.3 x baseline p99, baseline p99 + 50 ms); the new relay
moves >= 80 % of the offered bytes (it must not pass by not relaying); >= 100 transfers per phase, no transfer errors.
INFO: `old` vs baseline (does the slowdown reproduce on one node?) and the component phases.
"""

import argparse
import collections
import hashlib
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay_functional as rf  # noqa: E402
import relay_stress  # noqa: E402

GIB, MIB = 1 << 30, 1 << 20
TPB, FA, HALF, FA_BYTES = rf.TPB, rf.FA, rf.HALF, rf.FA_BYTES
FLOOR_TOKENS = rf.FLOOR_TOKENS
FLOOR = FLOOR_TOKENS // TPB
ALIGN = 2 * MIB
#: K4 c720 (job 1982403, 84,562 transfers): KV bytes per request a generation rank received, MiB, at the quantiles
#: (measured; perf_metrics kv_cache_size). Drawn piecewise-linearly, capped at --max-transfer-mib.
K4_SIZE_MIB = [(0.0, 256), (0.10, 904), (0.25, 1742), (0.50, 3156), (0.75, 5544), (0.90, 9264), (0.99, 20972),
               (1.0, 24576)]
PHASES = {
    "baseline": None,
    "old": dict(put_batch=256, rate_bytes_per_s=0.0, copy_rate_bytes_per_s=0.0, copy_chunk_bytes=1 << 30,
                yield_max_s=0.0),
    "new": {},
    "old-copy-only": dict(put_batch=256, rate_bytes_per_s=0.0, copy_rate_bytes_per_s=0.0, copy_chunk_bytes=1 << 30,
                          yield_max_s=0.0),
    "old-put-only": dict(put_batch=256, rate_bytes_per_s=0.0, copy_rate_bytes_per_s=0.0, copy_chunk_bytes=1 << 30,
                         yield_max_s=0.0),
}


def nixl_module():
    import importlib

    for name in ("nixl_cu13", "nixl_cu12", "nixl"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("no NIXL Python package (nixl_cu13 / nixl_cu12 / nixl)")


def make_agent(name):
    nixl = nixl_module()
    return nixl.nixl_agent(name, nixl.nixl_agent_config(enable_prog_thread=True, backends=["UCX"], num_threads=1))


def draw_size(rng, cap_mib):
    u = rng.random()
    for (p0, v0), (p1, v1) in zip(K4_SIZE_MIB, K4_SIZE_MIB[1:]):
        if u <= p1:
            mib = v0 + (v1 - v0) * (u - p0) / max(1e-9, p1 - p0)
            break
    return int(min(mib, cap_mib)) // 2 * 2 * MIB  # whole 2 MiB


def blocking_stream(torch):
    """A legacy blocking stream (cudaStreamCreate), as the bounce scatter uses.

    A torch stream if cuda-python is missing (the results say which).
    """
    try:
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart
        err, handle = cudart.cudaStreamCreate()
        if int(err) != 0:
            raise RuntimeError(f"cudaStreamCreate: {err}")
        return torch.cuda.ExternalStream(int(handle)), "legacy blocking (cudaStreamCreate)"
    except Exception as exc:  # noqa: BLE001
        return torch.cuda.Stream(), f"torch stream (cuda-python unavailable: {exc})"


class Region:
    """First-fit allocator over the receive region (2 MiB granules), with the bounce transport's JIT counters."""

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.free = [[0, self.capacity]]
        self.lock = threading.Lock()
        self.stats = {"grants": 0, "retries": 0, "no": 0, "scatters": 0, "inflight_bytes": 0, "inflight_bytes_max": 0}

    def reserve(self, nbytes):
        nbytes = (nbytes + ALIGN - 1) // ALIGN * ALIGN
        with self.lock:
            for i, (offset, size) in enumerate(self.free):
                if size >= nbytes:
                    if size == nbytes:
                        self.free.pop(i)
                    else:
                        self.free[i] = [offset + nbytes, size - nbytes]
                    self.stats["grants"] += 1
                    self.stats["inflight_bytes"] += nbytes
                    self.stats["inflight_bytes_max"] = max(self.stats["inflight_bytes_max"],
                                                           self.stats["inflight_bytes"])
                    return offset, nbytes
            self.stats["retries"] += 1
            return None

    def release(self, offset, nbytes, scattered=True):
        with self.lock:
            self.free.append([offset, nbytes])
            self.free.sort()
            merged = []
            for lo, size in self.free:
                if merged and merged[-1][0] + merged[-1][1] == lo:
                    merged[-1][1] += size
                else:
                    merged.append([lo, size])
            self.free = merged
            self.stats["inflight_bytes"] -= nbytes
            self.stats["scatters" if scattered else "freed"] = self.stats.get(
                "scatters" if scattered else "freed", 0) + 1


class SuffixLink:
    """The evictor's relay socket, in process: every release is answered with every block above the floor."""

    def __init__(self, gen_relay, registry, hashes, prefix, landed):
        self.gen_relay, self.registry, self.hashes = gen_relay, registry, hashes
        self.prefix, self.landed = prefix, landed
        self.seq = 0

    def next_seq(self):
        self.seq += 1
        return self.seq

    def request(self, frames, seq, timeout_s):
        header = json.loads(frames[2])
        seed_index, blocks = self.registry[int(header["id"])]
        width = self.gen_relay.HASH_DIGEST_BYTES
        reply = {"status": "relay", "ranges": [[FLOOR, blocks]], "groups": [FA], "tpb": TPB,
                 "ns": {str(FA): self.prefix}, "bpp": {str(FA): FA_BYTES}, "floor": FLOOR, "seq": seq}
        return reply, self.hashes[seed_index][FLOOR * width:blocks * width]

    def send(self, frames):
        header = json.loads(frames[2])
        if header.get("op") == "landed":
            self.landed.append((int(header["id"]), self.gen_relay.range_blocks(header.get("failed", []))))

    def close(self):
        pass


class NoPutStore:
    """old-copy-only: the puts succeed without moving a byte."""

    def __init__(self, store):
        self._store = store

    def batch_put_from_multi_buffers(self, keys, addresses, sizes):
        return [0] * len(keys)

    def __getattr__(self, name):
        return getattr(self._store, name)


class NoCopy:
    def synchronize(self):
        pass


# ---------------------------------------------------------------------------------------------------------------
# generation rank


def run_gen(args):
    import dataclasses

    import numpy as np
    import torch
    import zmq

    relay_stress.graft_mooncake_store(args.src)
    m = rf.mods()
    out = Path(args.out)
    torch.cuda.set_device(0)
    # KV pages (the relay's source and the scatter's destination) and the receive region.
    slots = int(args.pool_gib * GIB) // FA_BYTES
    k_pool = torch.zeros(slots * HALF, dtype=torch.uint8, device="cuda")
    v_pool = torch.zeros(slots * HALF, dtype=torch.uint8, device="cuda")
    win_pool = torch.zeros(rf.WIN_BYTES, dtype=torch.uint8, device="cuda")
    region_t = torch.zeros(int(args.region_gib * GIB), dtype=torch.uint8, device="cuda")
    region = Region(region_t.numel())
    scatter_rows = torch.randint(0, slots, (int(args.region_gib * GIB) // HALF,), device="cuda")
    layout = rf.layout_for(m, int(k_pool.data_ptr()), int(v_pool.data_ptr()), int(win_pool.data_ptr()), slots)
    addressing = m.addressing.PageAddressing(layout)
    prefixes = rf.prefixes_for(m, layout)
    agent = make_agent("gen")
    agent.register_memory([region_t, k_pool])
    (out / "gen_agent.meta").write_bytes(agent.get_agent_metadata())
    (out / "gen_region.json").write_text(json.dumps({
        "region": [int(region_t.data_ptr()), int(region_t.numel()), 0],
        "direct": [int(k_pool.data_ptr()), int(k_pool.numel()), 0]}))
    stream, stream_kind = blocking_stream(torch)

    # The grant listener and the scatter thread.
    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.bind(f"tcp://127.0.0.1:{args.port}")
    outbox = collections.deque()
    scatters = queue.Queue()
    stop = threading.Event()

    def listener():
        poller = zmq.Poller()
        poller.register(router, zmq.POLLIN)
        while not stop.is_set():
            while outbox:
                router.send_multipart(outbox.popleft())
            if not poller.poll(1):
                continue
            ident, raw = router.recv_multipart()
            msg = json.loads(raw)
            if msg["op"] == "grant":
                got = region.reserve(int(msg["nbytes"]))
                reply = {"op": "grant", "rid": msg["rid"], "verdict": "RETRY" if got is None else "GRANT",
                         "offset": got[0] if got else 0, "nbytes": got[1] if got else 0}
                router.send_multipart([ident, json.dumps(reply).encode()])
            elif msg["op"] == "done":
                scatters.put((ident, msg))
            elif msg["op"] == "free":  # a grant the writer no longer wanted (its ask had timed out)
                region.release(int(msg["offset"]), int(msg["nbytes"]), scattered=False)

    def scatter():
        torch.cuda.set_device(0)
        while not stop.is_set():
            try:
                ident, msg = scatters.get(timeout=0.1)
            except queue.Empty:
                continue
            nbytes = int(msg["nbytes"])
            if not msg.get("direct"):
                offset, rows = int(msg["offset"]), nbytes // HALF
                with torch.cuda.stream(stream):
                    src = region_t[offset:offset + rows * HALF].view(rows, HALF)
                    k_pool.view(slots, HALF).index_copy_(0, scatter_rows[:rows], src)
                stream.synchronize()
                region.release(offset, int(msg["granted"]))
            outbox.append([ident, json.dumps({"op": "ack", "rid": msg["rid"], "t_end": time.monotonic()}).encode()])

    threads = [threading.Thread(target=listener, daemon=True), threading.Thread(target=scatter, daemon=True)]
    for t in threads:
        t.start()

    # The relay's side: store, ring, request hashes.
    config = m.config.MooncakeStoreConnectorConfig.from_file(args.config)
    store, _ = m.worker._open_store(dataclasses.replace(config, global_segment_size=0,
                                                         local_buffer_size=m.gen_relay.RELAY_LOCAL_BUFFER))
    ring = m.staging.HostSnapshotRing(capacity=int(args.ring_gib * GIB), store=store, label="xfer-contention")
    max_blocks = int(args.relay_max_gib * GIB) // FA_BYTES
    tokens = rf.tokens_of("xfer-contention", max_blocks)
    started = time.monotonic()
    seeds = [hashlib.blake2b(f"xc{i}".encode(), digest_size=16).digest() for i in range(args.seeds)]
    hashes = [m.gen_relay.chain_hashes(tokens, TPB, seed, max_blocks) for seed in seeds]
    print(f"gen: {args.seeds} request hash chains in {time.monotonic() - started:.1f} s; scatter stream {stream_kind}",
          flush=True)
    rng = random.Random(11)
    (out / "gen_ready").write_text("ready")
    for k in range(1, args.senders + 1):
        rf.wait_file(out / f"ctx{k}_ready", timeout=600)

    def host_work():
        acc = 0
        for i in range(30000):
            acc += i * i
        return acc

    schedule = []
    rid = [1 << 20]
    for phase_index, name in enumerate(args.phases.split(",")):
        name = name.strip()
        overrides = PHASES[name]
        landed, registry, lifetime = [], {}, collections.Counter()
        relay = None
        if overrides is not None:
            settings = dataclasses.replace(m.gen_relay.RelaySettings(), floor_tokens=FLOOR_TOKENS,
                                           ring_bytes=ring.capacity, ask_timeout_s=1.0, hold_max_s=args.hold_max_s,
                                           put_threads=2, **overrides)
            busy = m.gen_relay.ReceivePressure(region.stats, region.capacity) if settings.yield_max_s > 0 else None
            copier = m.gen_relay._CudaCopier(0) if name != "old-put-only" else (lambda d, s, z: NoCopy())
            relay = m.gen_relay.GenRelay(
                addressing=addressing, fa_groups=[FA], prefixes={FA: prefixes[FA]},
                store=store if name != "old-copy-only" else NoPutStore(store), ring=ring,
                link_factory=lambda registry=registry, landed=landed: SuffixLink(m.gen_relay, registry, hashes,
                                                                                 prefixes[FA], landed),
                copier=copier, scope_seed=lambda r: r.seed, tokens_per_block=TPB, settings=settings, rank=0,
                thread_init=lambda: torch.cuda.set_device(0), busy=busy)
            real_report = relay._report

            def report(now, relay=relay, real_report=real_report, lifetime=lifetime):
                s = relay._stats
                lifetime.update(s.counts)
                lifetime.update({"copy_bytes": s.copy_bytes, "put_bytes": s.put_bytes, "copy_calls": s.copy_calls,
                                 "put_calls": s.put_calls, "pace_ms": int(1e3 * s.pace_s),
                                 "yield_ms": int(1e3 * s.yield_s), "yields": s.yields})
                real_report(now)

            relay._report = report
        jit_before = dict(region.stats)
        t0 = time.monotonic()
        t1 = t0 + args.phase_s
        offered = 0
        next_finish = t0
        held = set()
        steps, step_ms = 0, []
        kv = SimpleNamespace(kv_cache_map={})
        while time.monotonic() < t1 or (relay is not None and relay.holds_pages()
                                        and time.monotonic() < t1 + 2 * args.hold_max_s):
            a = time.perf_counter()
            if relay is not None:
                for request in relay.release_ready():
                    held.discard(request.py_request_id)
                    kv.kv_cache_map.pop(request.py_request_id, None)
                    relay.take(request, kv)  # declined: the executor terminates it
                now = time.monotonic()
                while now >= next_finish and now < t1:
                    blocks = rng.randint(max(FLOOR + 64, max_blocks // 4), max_blocks)
                    rid[0] += 1
                    seed_index = rid[0] % len(seeds)
                    pages = np.asarray(rng.sample(range(slots), blocks), dtype=np.int64)
                    kv.kv_cache_map[rid[0]] = SimpleNamespace(get_base_page_indices=lambda g, beam_id=0, p=pages: p)
                    request = SimpleNamespace(
                        py_request_id=rid[0], is_generation_only_request=True, py_prompt_len=blocks * TPB,
                        py_decoding_iter=5, py_kv_transfer_timed_out=False, seed=seeds[seed_index],
                        is_disagg_generation_transmission_in_progress=False, is_attention_dp_dummy=False,
                        is_dummy_request=False)
                    request.get_tokens = lambda beam, t=tokens, n=blocks * TPB: t[:n]
                    registry[rid[0]] = (seed_index, blocks)
                    if relay.take(request, kv):
                        held.add(rid[0])
                        offered += (blocks - FLOOR) * FA_BYTES
                    next_finish += (blocks - FLOOR) * FA_BYTES / (args.relay_gibps * GIB)
            host_work()
            step_ms.append((time.perf_counter() - a) * 1e3)
            time.sleep(0.044)
            steps += 1
        t_end = time.monotonic()
        if relay is not None:
            relay._report(t_end)
            relay.close(timeout_s=30.0)
        jit = {k: region.stats[k] - jit_before.get(k, 0) for k in ("grants", "retries", "scatters")}
        failed = sum(f for _, f in landed)
        entry = {"phase": name, "index": phase_index, "t0": t0, "t1": t1, "t_end": t_end, "settle_s": args.settle_s,
                 "offered_bytes": offered, "relay": dict(lifetime), "landed": len(landed), "failed_blocks": failed,
                 "jit": jit, "steps": steps, "host_step_ms_p50": relay_stress.q(step_ms, .5),
                 "host_step_ms_p99": relay_stress.q(step_ms, .99), "scatter_stream": stream_kind}
        schedule.append(entry)
        print(f"gen phase {name}: {json.dumps(entry)}", flush=True)
        (out / "schedule.json").write_text(json.dumps(schedule, indent=1))
        time.sleep(args.gap_s)
    (out / "gen_done").write_text("done")
    for k in range(1, args.senders + 1):
        rf.wait_file(out / f"ctx{k}_done", timeout=600)
    stop.set()
    for t in threads:
        t.join(timeout=5)
    ring.close()
    store.close()
    return 0


# ---------------------------------------------------------------------------------------------------------------
# context rank


def run_ctx(args):
    import torch
    import zmq

    out = Path(args.out)
    k = args.sender
    torch.cuda.set_device(k)
    rf.wait_file(out / "gen_ready", timeout=1800)
    cap = int(args.max_transfer_mib) * MIB
    src = torch.ones(cap, dtype=torch.uint8, device="cuda")
    agent = make_agent(f"ctx{k}")
    agent.register_memory([src])
    agent.add_remote_agent((out / "gen_agent.meta").read_bytes())
    remote = "gen"
    target = json.loads((out / "gen_region.json").read_text())
    region_base, region_size, _ = target["region"]
    direct_base, direct_size, _ = target["direct"]
    sock = zmq.Context().socket(zmq.DEALER)
    sock.connect(f"tcp://127.0.0.1:{args.port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    rng = random.Random(100 + k)
    pending_acks = {}
    records = open(out / f"ctx{k}.jsonl", "w")
    errors = [0]

    def write(local_addr, remote_addr, nbytes):
        local = agent.get_xfer_descs([(local_addr, nbytes, k)], "VRAM")
        far = agent.get_xfer_descs([(remote_addr, nbytes, 0)], "VRAM")
        handle = agent.initialize_xfer("WRITE", local, far, remote, b"")
        state = agent.transfer(handle)
        while state in ("PROC", "PENDING", "PROCESSING"):
            time.sleep(0.0002)
            state = agent.check_xfer_state(handle)
        agent.release_xfer_handle(handle)
        if state != "DONE":
            errors[0] += 1
        return state == "DONE"

    asking = {"rid": None}

    def take_message(timeout_ms):
        """One message from the generation rank.

        An ack is filed; the reply to the ask in flight is returned; a grant nobody waits for any more (its ask timed
        out and was asked again) is given back.
        """
        if not poller.poll(timeout_ms):
            return None
        msg = json.loads(sock.recv_multipart()[0])
        if msg["op"] == "ack":
            rec = pending_acks.pop(msg["rid"])
            rec["t_end"] = msg["t_end"]
            records.write(json.dumps(rec) + "\n")
            return None
        if msg["rid"] == asking["rid"]:
            return msg
        if msg["verdict"] == "GRANT":
            sock.send_multipart([json.dumps({"op": "free", "offset": msg["offset"], "nbytes": msg["nbytes"]}).encode()])
        return None

    # A first small write proves the transport before any timing.
    assert write(int(src.data_ptr()), region_base, 64 * MIB), "probe write failed"
    (out / f"ctx{k}_ready").write_text(json.dumps({"remote": str(remote)}))
    arrivals = collections.deque()
    rate = args.xfer_rate / args.senders
    next_arrival = time.monotonic()
    n = 0
    while not (out / "gen_done").exists():
        now = time.monotonic()
        while now >= next_arrival:
            n += 1
            arrivals.append({"rid": f"{k}-{n}", "arr": next_arrival, "nbytes": draw_size(rng, args.max_transfer_mib)})
            next_arrival += rng.expovariate(rate)
        if not arrivals:
            take_message(1)
            continue
        rec = arrivals.popleft()
        rec["t_start"] = time.monotonic()
        nbytes = rec["nbytes"]
        rec["direct"] = nbytes > region_size
        retries = 0
        if rec["direct"]:
            ok = write(int(src.data_ptr()), direct_base, min(nbytes, direct_size))
            granted = offset = 0
        else:
            asking["rid"] = rec["rid"]
            while True:
                sock.send_multipart([json.dumps({"op": "grant", "rid": rec["rid"], "nbytes": nbytes}).encode()])
                reply, deadline = None, time.monotonic() + 0.1  # the transceiver's reply timeout
                while reply is None and time.monotonic() < deadline:
                    reply = take_message(5)
                if reply is not None and reply["verdict"] == "GRANT":
                    offset, granted = int(reply["offset"]), int(reply["nbytes"])
                    break
                retries += 1
                time.sleep(0.002)
            asking["rid"] = None  # a second grant for this ask (an earlier, timed-out one) is given back
            rec["t_granted"] = time.monotonic()
            ok = write(int(src.data_ptr()), region_base + offset, nbytes)
        rec["t_written"] = time.monotonic()
        rec["retries"] = retries
        rec["ok"] = bool(ok)
        pending_acks[rec["rid"]] = rec
        sock.send_multipart([json.dumps({"op": "done", "rid": rec["rid"], "nbytes": nbytes, "offset": offset,
                                         "granted": granted, "direct": rec["direct"]}).encode()])
    deadline = time.monotonic() + 30
    while pending_acks and time.monotonic() < deadline:
        take_message(10)
    records.close()
    (out / f"ctx{k}_done").write_text(json.dumps({"errors": errors[0], "unacked": len(pending_acks)}))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# summary


def run_summary(args):
    out = Path(args.out)
    schedule = json.loads((out / "schedule.json").read_text())
    recs, errors = [], 0
    for path in sorted(out.glob("ctx*.jsonl")):
        recs += [json.loads(line) for line in open(path) if line.strip()]
    for path in sorted(out.glob("ctx*_done")):
        errors += json.loads(path.read_text()).get("errors", 0)
    q = relay_stress.q
    lines, ok = [], True

    def gate(name, passed, detail):
        nonlocal ok
        ok = ok and bool(passed)
        lines.append(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")

    per = {}
    for entry in schedule:
        lo, hi = entry["t0"] + entry["settle_s"], entry["t1"]
        mine = [r for r in recs if lo <= r["arr"] < hi and "t_end" in r]
        lat = [r["t_end"] - r["arr"] for r in mine]
        wait = [r["t_start"] - r["arr"] for r in mine]
        grant = [r["t_granted"] - r["t_start"] for r in mine if "t_granted" in r]
        wire = [(r["t_written"] - r.get("t_granted", r["t_start"])) for r in mine]
        gbps = [r["nbytes"] / max(1e-9, r["t_written"] - r.get("t_granted", r["t_start"])) / 1e9 for r in mine
                if r["nbytes"] >= 256 * MIB]
        relay = entry["relay"]
        span = max(1e-9, entry["t1"] - entry["t0"])
        stats = dict(n=len(lat), p50=q(lat, .5), p90=q(lat, .9), p99=q(lat, .99), max=max(lat, default=0.0),
                     wait_p99=q(wait, .99), grant_p99=q(grant, .99), wire_p50=q(wire, .5), wire_p99=q(wire, .99),
                     gbps_p50=q(gbps, .5), retries=sum(r["retries"] for r in mine),
                     relay_put_gibps=relay.get("put_bytes", 0) / span / GIB,
                     relay_copy_gibps=relay.get("copy_bytes", 0) / span / GIB,
                     offered_gibps=entry["offered_bytes"] / span / GIB)
        per.setdefault(entry["phase"], []).append(stats)
        lines.append(
            f"INFO {entry['phase']:>14}: {stats['n']} transfers, latency p50 {stats['p50']:.3f} p90 {stats['p90']:.3f} "
            f"p99 {stats['p99']:.3f} max {stats['max']:.3f} s (queue p99 {stats['wait_p99']:.3f}, grant p99 "
            f"{stats['grant_p99']:.3f}, write p50 {stats['wire_p50']:.3f} p99 {stats['wire_p99']:.3f} s, "
            f"{stats['gbps_p50']:.0f} GB/s p50 for >= 256 MiB); grant retries {stats['retries']} (gen side "
            f"{entry['jit']['retries']}); relay offered {stats['offered_gibps']:.2f} GiB/s, copied "
            f"{stats['relay_copy_gibps']:.2f}, put {stats['relay_put_gibps']:.2f} GiB/s; relay counts "
            f"{json.dumps({k: v for k, v in relay.items() if not k.endswith('bytes')})}; executor host step p99 "
            f"{entry['host_step_ms_p99']:.1f} ms")
    lines.append(f"INFO scatter stream: {schedule[0]['scatter_stream']}")
    base = per.get("baseline", [])
    gate("transfers without errors", errors == 0, f"{errors} NIXL write errors")
    gate("enough transfers per phase", all(s["n"] >= 100 for v in per.values() for s in v),
         ", ".join(f"{k}: {[s['n'] for s in v]}" for k, v in per.items()))
    if base and "new" in per:
        b99 = max(s["p99"] for s in base)
        n99 = max(s["p99"] for s in per["new"])
        limit = min(0.5, max(1.3 * b99, b99 + 0.05))
        gate("new relay: transfer p99 <= 0.5 s and within 1.3x (or +50 ms) of baseline", n99 <= limit,
             f"p99 {n99:.3f} s vs baseline {b99:.3f} s (limit {limit:.3f} s)")
        new = per["new"][0]
        moved = new["relay_put_gibps"] / max(1e-9, new["offered_gibps"])
        gate("new relay still relays (>= 80 % of the offered bytes put)", moved >= 0.8,
             f"{new['relay_put_gibps']:.2f} of {new['offered_gibps']:.2f} GiB/s ({100 * moved:.0f} %)")
        if "old" in per:
            o99 = max(s["p99"] for s in per["old"])
            lines.append(f"INFO old relay (761be623f2 settings): p99 {o99:.3f} s = {o99 / max(1e-9, b99):.1f}x "
                         f"baseline; " + ("the slowdown REPRODUCES on one node" if o99 > max(1.3 * b99, b99 + 0.05)
                                          else "the slowdown does NOT reproduce on one node: in e2e it needs what one "
                                          "node lacks (puts into other nodes' donors, the MNNVL fabric, many ranks)"))
        for name in ("old-copy-only", "old-put-only"):
            if name in per:
                c99 = max(s["p99"] for s in per[name])
                lines.append(f"INFO {name}: p99 {c99:.3f} s = {c99 / max(1e-9, b99):.1f}x baseline")
    lines.append(f"OVERALL {'PASS' if ok else 'FAIL'}")
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=("gen", "ctx", "summary"), required=True)
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="Mooncake client config (gen)")
    ap.add_argument("--port", type=int, default=8740, help="the generation rank's grant listener")
    ap.add_argument("--sender", type=int, default=1, help="ctx: this sender's GPU")
    ap.add_argument("--senders", type=int, default=3)
    ap.add_argument("--phases", default="baseline,old,new,old-copy-only,old-put-only,baseline")
    ap.add_argument("--phase-s", type=float, default=120.0)
    ap.add_argument("--settle-s", type=float, default=10.0,
                    help="transfers arriving this long after a phase starts are not counted")
    ap.add_argument("--gap-s", type=float, default=10.0)
    ap.add_argument("--xfer-rate", type=float, default=1.5,
                    help="transfers per second into the generation rank, all senders (K4 c720: 1.1-1.9)")
    ap.add_argument("--max-transfer-mib", type=int, default=12288)
    ap.add_argument("--region-gib", type=float, default=9.0, help="receive region (the recipe's 9216 MiB)")
    ap.add_argument("--pool-gib", type=float, default=24.0, help="KV pages on the generation GPU")
    ap.add_argument("--ring-gib", type=float, default=8.0)
    ap.add_argument("--hold-max-s", type=float, default=3.0)
    ap.add_argument("--relay-gibps", type=float, default=2.0,
                    help="bytes above the floor the finished requests offer the relay (K4R c920: up to ~2 GiB/s per "
                         "generation rank in its busiest minutes)")
    ap.add_argument("--relay-max-gib", type=float, default=4.0, help="largest relayed request (drawn from 1/4 of it)")
    ap.add_argument("--seeds", type=int, default=128, help="distinct request hash chains (keys cycle through them)")
    args = ap.parse_args()
    return {"gen": run_gen, "ctx": run_ctx, "summary": run_summary}[args.role](args)


if __name__ == "__main__":
    sys.exit(main())
