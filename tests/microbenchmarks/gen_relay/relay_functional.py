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
"""Two-node functional test of the gen relay: lease -> evict -> relay -> lookup, byte for byte.

relay_functional.sbatch runs it:

  ctx role (node 1, beside the master and the real evictor): a context rank. It mounts a pool segment, stores the
           prompts of the test requests write-through (1 MiB full-attention pages, 3.5 MiB window pages) and sends their
           endpoints with leases, then fills the pool with other conversations until the evictor has removed every
           leased block above the floor (and nothing below it), re-stores part of one leased prompt (a context hit
           during the lease: a recompute writes it back), and after the relays reads every full-attention page of every
           prompt back from the pool and compares it with what it stored.
  gen role (node 0, one GPU): a generation rank. Its KV pool is GPU memory laid out like KVCM v2's (a full-attention
           layer group of two 512 KiB regions per page, K then V, in separate allocations; a sliding-window group), the
           pages of each request at scattered slots, written with the same bytes the context rank stored. It runs the
           real GenRelay (real CUDA copier, real pinned ring registered with Mooncake, real store client and evictor
           link) under an emulated executor loop: each iteration polls `release_ready`, finishes requests through
           `take`, does ~1.5 ms of Python host work and waits ~44 ms on the "GPU" (GIL released). The loop's host work
           is timed in a baseline phase (no relay) and while relaying: the difference is the host time the relay adds
           per decode step through its threads' GIL use, next to the executor-side `take` / `release_ready` time.

Requests: four of 4096 blocks (4 GiB, a typical leased prompt), one of 16384 (16 GiB: more than the 8 GiB ring, so it
is copied chunk by chunk while the put threads drain the ring), one whose lease names a different prompt than the
generation rank holds (an id mix-up: nothing may be put), one the generation rank never finishes (a restart: the
lease must expire). PASS/FAIL lines; OVERALL at the end of each role's log; JSON results in --out.
"""

import argparse
import ctypes
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay_stress  # noqa: E402  (graft helper)

PKG = relay_stress.PKG
GIB, MIB = 1 << 30, 1 << 20
TPB = 32
FA, WIN = 1, 0
HALF = 512 * 1024
FA_BYTES = 2 * HALF
WIN_BYTES = 3670016
WIN_PAGES = 64
FLOOR_TOKENS = 16384
FLOOR = FLOOR_TOKENS // TPB
NS = "relay-func"
MODEL = "relay-func-model"
#: (name, blocks, lease id, kind)
REQUESTS = [
    ("a", 4096, 101, "relay"), ("b", 4096, 102, "relay"), ("c", 4096, 103, "relay"), ("hit", 4096, 104, "hit"),
    ("big", 16384, 105, "relay"), ("mixup", 2048, 106, "mixup"), ("restart", 2048, 107, "restart"),
]
FILLER_BLOCKS = 1024


def tokens_of(name, blocks, salt=""):
    rng = random.Random(f"{name}{salt}")
    return [rng.randrange(1, 200000) for _ in range(blocks * TPB)]


def page_pattern(block_hash: bytes, size: int) -> bytes:
    unit = block_hash + bytes(reversed(block_hash))
    return (unit * (size // len(unit) + 1))[:size]


class Results:
    def __init__(self, path):
        self.path = path
        self.lines = []
        self.ok = True
        self.data = {}

    def gate(self, name, passed, detail):
        self.ok = self.ok and bool(passed)
        line = f"{'PASS' if passed else 'FAIL'} {name}: {detail}"
        self.lines.append(line)
        print(line, flush=True)

    def info(self, line):
        self.lines.append(f"INFO {line}")
        print(f"INFO {line}", flush=True)

    def finish(self):
        self.lines.append(f"OVERALL {'PASS' if self.ok else 'FAIL'}")
        print(self.lines[-1], flush=True)
        Path(self.path).write_text("\n".join(self.lines) + "\n")
        return 0 if self.ok else 1


def wait_file(path, timeout=1800):
    deadline = time.monotonic() + timeout
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.5)
    time.sleep(0.2)
    return Path(path).read_text()


def mods():
    import importlib

    return SimpleNamespace(
        eviction=importlib.import_module(f"{PKG}.eviction"),
        gen_relay=importlib.import_module(f"{PKG}.gen_relay"),
        keys=importlib.import_module(f"{PKG}.keys"),
        config=importlib.import_module(f"{PKG}.config"),
        worker=importlib.import_module(f"{PKG}.worker"),
        staging=importlib.import_module(f"{PKG}.staging"),
        addressing=importlib.import_module(f"{PKG}.addressing"),
    )


def layout_for(m, fa_k=0, fa_v=0, win=0, slots=1):
    """The test's KV cache layout (same structure on both roles, so the same page format digest)."""
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (KvCacheBufferRef,
                                                                           KvCacheLayerGroupLayout,
                                                                           KvCacheLayout, KvCacheRegion)

    fa_layers = tuple(range(3, 62, 4))[:16]
    win_layers = tuple(i for i in range(51) if i not in fa_layers)
    fa_group = KvCacheLayerGroupLayout(
        layer_group_id=FA, layer_ids=fa_layers, window_size=None,
        regions=(KvCacheRegion(fa_k, HALF, HALF, slots, tuple(KvCacheBufferRef(l, "key") for l in fa_layers)),
                 KvCacheRegion(fa_v, HALF, HALF, slots, tuple(KvCacheBufferRef(l, "value") for l in fa_layers))))
    win_group = KvCacheLayerGroupLayout(
        layer_group_id=WIN, layer_ids=win_layers, window_size=2048, num_sink_tokens=0,
        regions=(KvCacheRegion(win, WIN_BYTES, WIN_BYTES, 1,
                               tuple(KvCacheBufferRef(l, "key") for l in win_layers)),))
    return KvCacheLayout(tokens_per_block=TPB, groups=(win_group, fa_group))


def prefixes_for(m, layout):
    model_key = f"{MODEL}~L{m.worker.layout_digest(layout)}"
    return {g: m.keys.KeyNamespace(namespace=NS, model_key=model_key, rank=0, world_size=1, layer_group_id=g,
                                   tokens_per_block=TPB, bytes_per_page=size).prefix
            for g, size in ((FA, FA_BYTES), (WIN, WIN_BYTES))}


def chain(m, tokens):
    c = m.keys.BlockHashChain(TPB, m.keys.ReuseScope())
    c.extend(tokens)
    return list(c.hashes)


# ---------------------------------------------------------------------------------------------------------------
# context rank


def run_ctx(args):
    import dataclasses

    import numpy as np
    import zmq

    relay_stress.graft_mooncake_store(args.src)
    m = mods()
    out = Path(args.out)
    res = Results(out / "ctx_RESULT.txt")
    config = m.config.MooncakeStoreConnectorConfig.from_file(args.config)
    config = dataclasses.replace(config, global_segment_size=int(args.segment_gib * GIB), local_buffer_size=64 * MIB)
    store, host = m.worker._open_store(config)
    layout = layout_for(m)
    ns = prefixes_for(m, layout)
    staging = np.zeros(256 * FA_BYTES + WIN_PAGES * WIN_BYTES, dtype=np.uint8)
    base = int(staging.ctypes.data)
    assert store.register_buffer(base, staging.nbytes) == 0
    lock = threading.Lock()
    context = zmq.Context()
    push = context.socket(zmq.PUSH)
    push.connect(f"tcp://{Path(args.evictor_addr).read_text().split()[0]}")
    link = m.gen_relay.EvictorLink(Path(args.relay_addr).read_text().split()[0])
    lease_ids = [lease for _, _, lease, _ in REQUESTS]

    def describe():
        """The evictor's view of the test leases (read-only: unlike a store probe, it leases no key)."""
        seq = link.next_seq()
        header = {"op": "describe", "ids": lease_ids, "seq": seq}
        reply = link.request([b"", m.gen_relay.RELAY_MAGIC, json.dumps(header).encode()], seq, 10.0)
        return reply[0]["leases"] if reply is not None else {}

    def key(group, h):
        return f"{ns[group]}/{h.hex()}"

    def put_pages(group, hashes):
        size = FA_BYTES if group == FA else WIN_BYTES
        failed = 0
        step = 256 if group == FA else WIN_PAGES
        with lock:
            for first in range(0, len(hashes), step):
                part = hashes[first:first + step]
                view = staging[:len(part) * size].reshape(len(part), size)
                for i, h in enumerate(part):
                    view[i] = np.frombuffer(page_pattern(h, size), dtype=np.uint8)
                rcs = store.batch_put_from_multi_buffers([key(group, h) for h in part],
                                                         [[base + i * size] for i in range(len(part))],
                                                         [[size]] * len(part))
                bad = [i for i, rc in enumerate(rcs) if not isinstance(rc, int) or rc < 0]
                if bad:
                    again = store.batch_is_exist([key(group, part[i]) for i in bad])
                    failed += sum(1 for s in again if s != 1)
        return failed

    def store_prompt(hashes, lease=None):
        end = len(hashes)
        failed = put_pages(FA, hashes) + put_pages(WIN, hashes[end - WIN_PAGES:end])
        window = list(range(end - WIN_PAGES, end))
        frames = m.eviction.endpoint_message(
            end_block=end, resume_block=0, hashes=hashes, unit_blocks={WIN: window}, commit={WIN: end - 1},
            namespaces={g: ns[g] for g in (FA, WIN)}, bytes_per_page={FA: FA_BYTES, WIN: WIN_BYTES},
            window_groups=(WIN,), tokens_per_block=TPB, clean=failed == 0, gc_end=0, rank=0,
            lease=(lease, FLOOR) if lease is not None else None)
        push.send_multipart(frames)
        return failed

    def present(hashes):
        out_ = []
        for first in range(0, len(hashes), 4096):
            out_ += store.batch_is_exist([key(FA, h) for h in hashes[first:first + 4096]])
        return np.asarray(out_) == 1

    (out / "ctx_ready").write_text(host)
    wait_file(out / "gen_ready")
    # Leases are granted only while a generation relay says alive: wait for the generation rank's first heartbeat.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        seq = link.next_seq()
        reply = link.request([b"", m.gen_relay.RELAY_MAGIC,
                              json.dumps({"op": "describe", "ids": [], "seq": seq}).encode()], seq, 10.0)
        if reply is not None and reply[0].get("relays_alive", 0) >= 1:
            break
        time.sleep(0.5)
    res.gate("the generation relay is alive at the evictor", reply is not None and reply[0].get("relays_alive", 0) >= 1,
             f"{reply[0] if reply else 'no answer'}")
    # Older conversations first, so that plain LRU, once every lease is swept, takes them and not a leased end.
    for i in range(args.old_fillers):
        store_prompt(chain(m, tokens_of(f"old{i}", FILLER_BLOCKS)))
    chains = {}
    for name, blocks, lease, kind in REQUESTS:
        chains[name] = chain(m, tokens_of(name, blocks))
        failed = store_prompt(chains[name], lease)
        res.gate(f"stored {name} ({blocks} blocks, lease {lease})", failed == 0, f"{failed} pages failed")
    # The puts leased every page for the master's --default_kv_lease_ttl (and the evictor sweeps no lease younger than
    # --lease-min-age-s): pressure before that would only be refused. Never probe a leased key from here on
    # (batch_is_exist leases it again, job 1982223): progress is read from the evictor (describe).
    time.sleep(args.read_lease_s + 2.0)
    # Pressure: other conversations until every leased block above the floor went (oldest lease first).
    started = time.monotonic()
    fillers = 0
    state = describe()
    while time.monotonic() - started < args.pressure_s:
        state = describe()
        if all(v.get("state") == "live" and v.get("removed") == v.get("leasable") for v in state.values()):
            break
        if any(v.get("state") != "live" for v in state.values()):
            break  # a lease ended (expired?): the gates below say which
        filler = chain(m, tokens_of(f"filler{fillers}", FILLER_BLOCKS))
        store_prompt(filler)
        fillers += 1
        time.sleep(0.3)
    res.info(f"evictor view after pressure: {json.dumps(state)}")
    res.gate("every lease still live when the generation rank finishes", all(v.get("state") == "live"
             for v in state.values()), ", ".join(f"{k}: {v.get('state')}" for k, v in state.items()))
    res.info(f"pressure: {fillers} filler conversations ({fillers * FILLER_BLOCKS / 1024:.0f} GiB) in "
             f"{time.monotonic() - started:.0f} s")
    for name, blocks, _, _ in REQUESTS:
        p = present(chains[name])
        res.gate(f"lease-first eviction of {name}", (~p[FLOOR:]).all() and p[:FLOOR].all(),
                 f"above the floor {int((~p[FLOOR:]).sum())}/{blocks - FLOOR} gone, below the floor "
                 f"{int(p[:FLOOR].sum())}/{FLOOR} kept")
    filler_kept = present(chain(m, tokens_of("filler0", FILLER_BLOCKS))).mean() if fillers else 1.0
    res.info(f"oldest filler conversation still stored: {100 * filler_kept:.0f} % of its blocks (leases go first)")
    # A context hit during the lease: a recompute writes blocks [floor, floor + 256) of "hit" back.
    rewritten = put_pages(FA, chains["hit"][FLOOR:FLOOR + 256])
    res.gate("context hit wrote back part of a leased prompt", rewritten == 0, "256 blocks")
    (out / "evicted.json").write_text(json.dumps({"fillers": fillers}))
    gen = json.loads(wait_file(out / "relayed.json", timeout=args.pressure_s + 1800))
    time.sleep(3)
    # Read every full-attention page back and compare it with what was stored.
    read = np.zeros(256 * FA_BYTES, dtype=np.uint8)
    read_base = int(read.ctypes.data)
    assert store.register_buffer(read_base, read.nbytes) == 0
    for name, blocks, lease, kind in REQUESTS:
        hashes = chains[name]
        p = present(hashes)
        wrong = missing = 0
        for first in range(0, blocks, 256):
            part = hashes[first:first + 256]
            rcs = store.batch_get_into_multi_buffers([key(FA, h) for h in part],
                                                     [[read_base + i * FA_BYTES] for i in range(len(part))],
                                                     [[FA_BYTES]] * len(part))
            for i, (h, rc) in enumerate(zip(part, rcs)):
                if not isinstance(rc, int) or rc < 0:
                    missing += 1
                    continue
                if read[i * FA_BYTES:(i + 1) * FA_BYTES].tobytes() != page_pattern(h, FA_BYTES):
                    wrong += 1
        if kind in ("relay", "hit"):
            res.gate(f"{name}: every page back, byte for byte", wrong == 0 and missing == 0,
                     f"{blocks - missing}/{blocks} present, {wrong} wrong")
        elif kind == "mixup":
            other = chain(m, tokens_of(name, blocks, salt="-gen"))
            stray = int(present(other).sum())
            # Its end was marked unclean (holes nothing fills), so the LRU order may already have taken the rest.
            res.gate(f"{name}: nothing put for a lease naming another prompt", wrong == 0 and stray == 0
                     and missing >= blocks - FLOOR, f"{missing} missing (at least {blocks - FLOOR}), {wrong} wrong, "
                     f"{stray} pages of the generation rank's prompt in the pool")
        else:
            res.gate(f"{name}: never released, nothing put", wrong == 0 and missing == blocks - FLOOR,
                     f"{missing} missing, {wrong} wrong")
    # The lease the generation rank never released expires (--lease-ttl-s); its end is marked unclean.
    import re

    deadline = time.monotonic() + args.lease_ttl_s + 90
    expired, line = 0, ""
    while time.monotonic() < deadline:
        lines = [x for x in open(args.evictor_log, errors="replace") if "leases live" in x]
        found = re.search(r"expired (\d+), relay expired (\d+), broken units (\d+)", lines[-1]) if lines else None
        if found and int(found.group(1)) >= 1:
            expired, line = int(found.group(1)), lines[-1].strip()
            break
        time.sleep(5)
    res.gate("never-released lease expired and its end marked unclean", expired >= 1,
             line[-300:] or "no expiry in the evictor log")
    res.info(f"generation rank: {json.dumps(gen)}")
    (out / "verified.json").write_text(json.dumps({"ok": res.ok}))
    return res.finish()


# ---------------------------------------------------------------------------------------------------------------
# generation rank


def run_gen(args):
    import dataclasses

    import numpy as np
    import torch

    relay_stress.graft_mooncake_store(args.src)
    m = mods()
    out = Path(args.out)
    res = Results(out / "gen_RESULT.txt")
    torch.cuda.set_device(0)
    wait_file(out / "ctx_ready")
    slots = sum(b for _, b, _, _ in REQUESTS) + 1024
    k_pool = torch.empty(slots * HALF, dtype=torch.uint8, device="cuda")
    v_pool = torch.empty(slots * HALF, dtype=torch.uint8, device="cuda")
    win_pool = torch.empty(WIN_BYTES, dtype=torch.uint8, device="cuda")
    layout = layout_for(m, int(k_pool.data_ptr()), int(v_pool.data_ptr()), int(win_pool.data_ptr()), slots)
    addressing = m.addressing.PageAddressing(layout)
    prefixes = prefixes_for(m, layout)
    # Requests' pages at scattered slots, holding the bytes the context rank stored (the transceiver's job).
    rng = random.Random(7)
    free = list(range(slots))
    rng.shuffle(free)
    requests, kv_map = {}, {}
    for name, blocks, lease, kind in REQUESTS:
        tokens = tokens_of(name, blocks, salt="-gen" if kind == "mixup" else "")
        hashes = chain(m, tokens)
        pages = np.asarray([free.pop() for _ in range(blocks)], dtype=np.int32)
        for first in range(0, blocks, 1024):  # 1 GiB at a time
            part = hashes[first:first + 1024]
            host = np.frombuffer(b"".join(page_pattern(h, FA_BYTES) for h in part), dtype=np.uint8)
            dev = torch.from_numpy(host.copy()).view(len(part), FA_BYTES).cuda()
            index = torch.from_numpy(pages[first:first + len(part)].astype(np.int64)).cuda()
            k_pool.view(slots, HALF).index_copy_(0, index, dev[:, :HALF].contiguous())
            v_pool.view(slots, HALF).index_copy_(0, index, dev[:, HALF:].contiguous())
            torch.cuda.synchronize()
            del dev, host
        kv_map[lease] = SimpleNamespace(get_base_page_indices=lambda g, beam_id=0, p=pages: p)
        request = SimpleNamespace(py_request_id=lease, is_generation_only_request=True, py_prompt_len=blocks * TPB,
                                  py_decoding_iter=5, py_kv_transfer_timed_out=False,
                                  is_disagg_generation_transmission_in_progress=False, is_attention_dp_dummy=False,
                                  is_dummy_request=False, lora_task_id=None, cache_salt=None,
                                  multimodal_hashes=None, multimodal_positions=None, multimodal_lengths=None)
        request.get_tokens = lambda beam, t=tokens: list(t)
        requests[name] = request
    kv = SimpleNamespace(kv_cache_map=kv_map)
    config = m.config.MooncakeStoreConnectorConfig.from_file(args.config)
    store, host = m.worker._open_store(dataclasses.replace(config, global_segment_size=0,
                                                            local_buffer_size=m.gen_relay.RELAY_LOCAL_BUFFER))
    settings = m.gen_relay.RelaySettings(floor_tokens=FLOOR_TOKENS, ring_bytes=int(args.ring_gib * GIB),
                                         ask_timeout_s=1.0, hold_max_s=args.hold_max_s, put_batch=256, put_threads=2)
    ring = m.staging.HostSnapshotRing(capacity=settings.ring_bytes, store=store, label="gen-relay test")
    relay_address = Path(args.relay_addr).read_text().split()[0]
    landed = {}
    relay = m.gen_relay.GenRelay(
        addressing=addressing, fa_groups=[FA], prefixes={FA: prefixes[FA]}, store=store, ring=ring,
        link_factory=lambda: m.gen_relay.EvictorLink(relay_address), copier=m.gen_relay._CudaCopier(0),
        scope_seed=lambda r: m.keys.ReuseScope().seed(), tokens_per_block=TPB, settings=settings, rank=0,
        thread_init=lambda: torch.cuda.set_device(0))
    real_send = relay._send_landed

    def record(job, link):
        landed[job.lease_id] = (time.monotonic(), m.gen_relay.merge_ranges(job.failed))
        real_send(job, link)

    relay._send_landed = record
    lifetime = {}
    real_count = relay._count

    def count(key, n=1):  # the 30-s report resets the relay's own counters
        lifetime[key] = lifetime.get(key, 0) + n
        real_count(key, n)

    relay._count = count
    (out / "gen_ready").write_text(host)

    # The executor loop: poll, finish requests, ~1.5 ms of Python host work, ~44 ms on the GPU (GIL released).
    def host_work():
        started = time.perf_counter()
        acc = 0
        for i in range(30000):
            acc += i * i
        return (time.perf_counter() - started) * 1e3

    def loop(seconds, finish=(), every_s=1.0):
        work, call_us, released, steps = [], [], [], 0
        pending = list(finish)
        next_finish = time.monotonic()
        held_since = {}
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            t0 = time.perf_counter()
            for request in relay.release_ready():
                released.append((request.py_request_id, time.monotonic() - held_since.pop(request.py_request_id)))
                assert relay.take(request, kv) is False  # the executor terminates it next; the relay declines
            if pending and time.monotonic() >= next_finish:
                request = pending.pop(0)
                held_since[request.py_request_id] = time.monotonic()
                assert relay.take(request, kv), request.py_request_id
                next_finish = time.monotonic() + every_s
            call_us.append((time.perf_counter() - t0) * 1e6)
            work.append(host_work())
            time.sleep(0.044)
            steps += 1
            if not pending and not relay.holds_pages() and len(landed) >= len(finish) and finish:
                break
        return work, call_us, released, steps

    base_work, base_calls, _, base_steps = loop(args.baseline_s)
    wait_file(out / "evicted.json", timeout=args.pressure_s + 600)
    finish = [requests[n] for n, _, _, kind in REQUESTS if kind != "restart"]
    started = time.monotonic()
    work, calls, released, steps = loop(600, finish)
    wall = time.monotonic() - started
    q = relay_stress.q
    added = [w - q(base_work, 0.5) for w in work]
    res.info(f"baseline: {base_steps} steps, host work p50 {q(base_work, .5):.2f} p99 {q(base_work, .99):.2f} ms")
    res.info(f"relaying: {steps} steps in {wall:.0f} s, host work p50 {q(work, .5):.2f} p99 {q(work, .99):.2f} max "
             f"{max(work):.2f} ms")
    mean_added = sum(w for w in work) / len(work) - sum(base_work) / len(base_work) + sum(calls) / len(calls) / 1e3
    res.gate("host time added per decode step (relay threads' GIL use + take/release_ready)",
             mean_added < 1.0 and max(added) + max(calls) / 1e3 < 10.0,
             f"mean {mean_added:.3f} ms (target < 1), worst step {max(added) + max(calls) / 1e3:.2f} ms (target < 10); "
             f"take+poll per step mean {sum(calls) / len(calls):.0f} us, max {max(calls):.0f} us")
    holds = {rid: hold for rid, hold in released}
    res.gate("every finished request released", len(holds) == len(finish), f"{len(holds)}/{len(finish)}")
    res.gate("every release found its lease (none unknown)", not lifetime.get("release_unknown"),
             f"relay counts: {lifetime}")
    res.info("hold ms by lease: " + ", ".join(f"{rid}: {1e3 * h:.0f}" for rid, h in sorted(holds.items())))
    res.gate("every relayed lease landed", all(r.py_request_id in landed for r in finish),
             f"{len(landed)}/{len(finish)}: " + ", ".join(f"{k}: failed {v[1]}" for k, v in sorted(landed.items())))
    mix = requests["mixup"].py_request_id
    res.gate("id mix-up: nothing relayed", mix in landed and m.gen_relay.range_blocks(landed[mix][1]) ==
             2048 - FLOOR, f"failed ranges {landed.get(mix, (0, None))[1]}")
    clean = [r.py_request_id for r in finish if r.py_request_id != mix]
    res.gate("relayed leases landed without failures", all(not landed.get(i, (0, [1]))[1] for i in clean),
             ", ".join(f"{i}: {landed.get(i, (0, 'none'))[1]}" for i in clean))
    relay._report(time.monotonic())
    (out / "relayed.json").write_text(json.dumps({
        "holds_ms": {str(k): round(1e3 * v, 1) for k, v in holds.items()},
        "mean_added_ms": round(mean_added, 3), "worst_step_ms": round(max(added) + max(calls) / 1e3, 2),
        "take_poll_us_mean": round(sum(calls) / len(calls), 1), "take_poll_us_max": round(max(calls), 1),
    }))
    wait_file(out / "verified.json", timeout=1800)
    relay.close()
    return res.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=("ctx", "gen"), required=True)
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--evictor-addr", help="file the evictor wrote its endpoint address to")
    ap.add_argument("--relay-addr", help="file the evictor wrote its relay address to")
    ap.add_argument("--evictor-log")
    ap.add_argument("--segment-gib", type=float, default=64.0)
    ap.add_argument("--ring-gib", type=float, default=8.0)
    ap.add_argument("--hold-max-s", type=float, default=10.0,
                    help="hold bound (production default 3 s; 10 here so the 16 GiB request lands whole and its "
                         "hold is measured)")
    ap.add_argument("--pressure-s", type=float, default=600.0)
    ap.add_argument("--baseline-s", type=float, default=20.0)
    ap.add_argument("--lease-ttl-s", type=float, default=240.0,
                    help="the evictor's --lease-ttl-s: longer than storing + pressure + relays, shorter than the run")
    ap.add_argument("--read-lease-s", type=float, default=10.0, help="the master's --default_kv_lease_ttl, s")
    ap.add_argument("--old-fillers", type=int, default=6)
    args = ap.parse_args()
    return run_ctx(args) if args.role == "ctx" else run_gen(args)


if __name__ == "__main__":
    sys.exit(main())
